//! Engine registry for managing multiple inference engines.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::RwLock as StdRwLock;
use std::time::Duration;
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock};
use tokio::time::Instant;

use super::InferenceEngine;
use crate::config::ModelRouteConfig;
use crate::room::{self, Room, Rooms};

/// Registry of all available inference engines.
///
/// The registry allows looking up engines by type or finding an engine
/// that can serve a particular model.
pub struct EngineRegistry {
    pub drain: Arc<crate::drain::Drain>,
    engines: RwLock<HashMap<String, Arc<dyn InferenceEngine>>>,
    routes: RwLock<HashMap<String, ModelRouteConfig>>,
    route_aliases: RwLock<HashMap<String, String>>,
    engine_resources: RwLock<HashMap<String, String>>,
    co_resident_models: RwLock<HashMap<String, String>>,
    resource_gates: RwLock<HashMap<String, Arc<ResourceGate>>>,
    min_residency: StdRwLock<Duration>,
    reservations: std::sync::Mutex<HashMap<String, Reservation>>,
    /// Woken when what the runner advertises changes outside a request, so
    /// the gateway hears about it before the next heartbeat.
    pub status_changed: tokio::sync::Notify,
    /// Per engine type: when its last lease was taken or ended.
    last_used: Arc<std::sync::Mutex<HashMap<String, Instant>>>,
    /// Per engine type: unload after this long without a lease.
    idle_unload: StdRwLock<HashMap<String, Duration>>,
    /// Asks for memory where models share the machine with other work.
    rooms: std::sync::OnceLock<Arc<Rooms>>,
}

/// Marks its engine as used when the lease starts and again when it ends.
struct UseMark {
    last_used: Arc<std::sync::Mutex<HashMap<String, Instant>>>,
    engine: String,
}

impl UseMark {
    fn new(last_used: &Arc<std::sync::Mutex<HashMap<String, Instant>>>, engine: &str) -> Self {
        last_used
            .lock()
            .unwrap()
            .insert(engine.to_owned(), Instant::now());
        Self {
            last_used: last_used.clone(),
            engine: engine.to_owned(),
        }
    }
}

impl Drop for UseMark {
    fn drop(&mut self) {
        self.last_used
            .lock()
            .unwrap()
            .insert(std::mem::take(&mut self.engine), Instant::now());
    }
}

/// A peer's hold on a whole resource group. The group's engines are stopped
/// and requests for them fail at once until it is released or expires.
struct Reservation {
    holder: String,
    expires: Instant,
    /// None while the reservation waits for in-flight work to finish.
    guard: Option<OwnedRwLockWriteGuard<()>>,
}

struct ResourceGate {
    lock: Arc<RwLock<()>>,
    owner: StdRwLock<Option<String>>,
    owner_since: StdRwLock<Option<Instant>>,
    batches: std::sync::Mutex<BatchQueue>,
    changed: tokio::sync::Notify,
}

#[derive(Default)]
struct BatchQueue {
    next_id: u64,
    waiting: VecDeque<(u64, String, bool)>,
}

// A reservation stays in the queue through startup AND inference. Dropping a
// waiting caller removes it, while detached external operations retain it.
struct BatchPermit {
    gate: Arc<ResourceGate>,
    id: u64,
}

impl Drop for BatchPermit {
    fn drop(&mut self) {
        self.gate
            .batches
            .lock()
            .unwrap()
            .waiting
            .retain(|entry| entry.0 != self.id);
        self.gate.changed.notify_waiters();
    }
}

enum ResourceAccess {
    Shared(OwnedRwLockReadGuard<()>),
    Exclusive(OwnedRwLockWriteGuard<()>),
}

impl ResourceGate {
    fn new() -> Self {
        Self {
            lock: Arc::new(RwLock::new(())),
            owner: StdRwLock::new(None),
            owner_since: StdRwLock::new(None),
            batches: Default::default(),
            changed: tokio::sync::Notify::new(),
        }
    }

    /// Hold back a request that would evict an owner loaded less than
    /// `min_residency` ago. It stays out of the batch queue meanwhile, so the
    /// owner keeps admitting its own requests instead of freezing for it.
    async fn wait_min_residency(&self, owner_key: &str, min_residency: Duration) {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            let deadline = {
                if self.is_owner(owner_key) {
                    return;
                }
                match *self
                    .owner_since
                    .read()
                    .expect("resource owner lock poisoned")
                {
                    Some(since)
                        if self
                            .owner
                            .read()
                            .expect("resource owner lock poisoned")
                            .is_some() =>
                    {
                        since + min_residency
                    }
                    _ => return,
                }
            };
            if Instant::now() >= deadline {
                return;
            }
            tokio::select! {
                _ = tokio::time::sleep_until(deadline) => return,
                _ = &mut changed => {}
            }
        }
    }

    async fn batch(self: &Arc<Self>, owner_key: &str) -> BatchPermit {
        let id = {
            let mut queue = self.batches.lock().unwrap();
            let id = queue.next_id;
            queue.next_id += 1;
            queue.waiting.push_back((id, owner_key.to_owned(), false));
            id
        };
        let permit = BatchPermit {
            gate: self.clone(),
            id,
        };
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            {
                let mut queue = self.batches.lock().unwrap();
                let active_owner = queue
                    .waiting
                    .iter()
                    .find(|entry| entry.2)
                    .map(|entry| entry.1.clone());
                let can_join = active_owner
                    .as_ref()
                    .is_some_and(|owner| queue.waiting.iter().all(|entry| &entry.1 == owner));
                if active_owner.is_none() || can_join {
                    let owner =
                        active_owner.unwrap_or_else(|| queue.waiting.front().unwrap().1.clone());
                    // Keep continuous batching open until a competing model
                    // queues. Then freeze the cohort so that model gets a turn.
                    for entry in &mut queue.waiting {
                        if entry.1 == owner {
                            entry.2 = true;
                        }
                    }
                    self.changed.notify_waiters();
                }
                if queue.waiting.iter().any(|entry| entry.0 == id && entry.2) {
                    return permit;
                }
            }
            changed.await;
        }
    }

    fn is_owner(&self, owner_key: &str) -> bool {
        self.owner
            .read()
            .expect("resource owner lock poisoned")
            .as_deref()
            == Some(owner_key)
    }

    fn set_owner(&self, owner_key: String) {
        *self
            .owner_since
            .write()
            .expect("resource owner lock poisoned") = Some(Instant::now());
        *self.owner.write().expect("resource owner lock poisoned") = Some(owner_key);
        self.changed.notify_waiters();
    }

    fn clear_owner(&self) {
        *self.owner.write().expect("resource owner lock poisoned") = None;
        *self
            .owner_since
            .write()
            .expect("resource owner lock poisoned") = None;
    }

    async fn acquire(&self, owner_key: &str) -> ResourceAccess {
        loop {
            let changed = self.changed.notified();
            tokio::pin!(changed);
            changed.as_mut().enable();
            if self.is_owner(owner_key) {
                let guard = self.lock.clone().read_owned().await;
                if self.is_owner(owner_key) {
                    return ResourceAccess::Shared(guard);
                }
                drop(guard);
                continue;
            }

            let guard = tokio::select! {
                biased;
                _ = &mut changed => continue,
                guard = self.lock.clone().write_owned() => guard,
            };
            if self.is_owner(owner_key) {
                return ResourceAccess::Shared(OwnedRwLockWriteGuard::downgrade(guard));
            }
            return ResourceAccess::Exclusive(guard);
        }
    }
}

/// Loaded model plus an optional exclusive resource guard. Keep this value
/// alive for the full inference response (including streaming bodies).
pub struct ModelLease {
    pub engine: Arc<dyn InferenceEngine>,
    pub engine_model: String,
    // Before the resource guard: fields drop in order, so the lease's end is
    // recorded before the gate frees and the idle unloader never sees an old
    // timestamp on a free gate.
    _use: UseMark,
    _resource_guard: Option<OwnedRwLockReadGuard<()>>,
    _batch: Option<BatchPermit>,
}

impl EngineRegistry {
    pub fn new() -> Self {
        Self {
            drain: Arc::new(crate::drain::Drain::default()),
            engines: RwLock::new(HashMap::new()),
            routes: RwLock::new(HashMap::new()),
            route_aliases: RwLock::new(HashMap::new()),
            engine_resources: RwLock::new(HashMap::new()),
            co_resident_models: RwLock::new(HashMap::new()),
            resource_gates: RwLock::new(HashMap::new()),
            min_residency: StdRwLock::new(Duration::ZERO),
            reservations: Default::default(),
            status_changed: tokio::sync::Notify::new(),
            last_used: Default::default(),
            idle_unload: Default::default(),
            rooms: Default::default(),
        }
    }

    /// Anti-thrash window: an engine loaded less than this long ago is not
    /// evicted by a request for another model; that request waits instead.
    pub fn set_min_residency(&self, min_residency: Duration) {
        *self
            .min_residency
            .write()
            .expect("min residency lock poisoned") = min_residency;
    }

    pub async fn configure_routes(
        &self,
        routes: HashMap<String, ModelRouteConfig>,
    ) -> Result<(), String> {
        let mut aliases = HashMap::new();
        for (canonical, route) in &routes {
            if canonical.trim().is_empty()
                || route.engine.trim().is_empty()
                || route.engine_model.trim().is_empty()
            {
                return Err(format!("invalid model route for '{canonical}'"));
            }
            for alias in &route.aliases {
                if routes.contains_key(alias)
                    || aliases.insert(alias.clone(), canonical.clone()).is_some()
                {
                    return Err(format!("duplicate model route alias '{alias}'"));
                }
            }
        }
        *self.routes.write().await = routes;
        *self.route_aliases.write().await = aliases;
        Ok(())
    }

    pub async fn resolve_engine_for_model(
        &self,
        model_id: &str,
    ) -> Option<(Arc<dyn InferenceEngine>, String)> {
        let canonical = self
            .route_aliases
            .read()
            .await
            .get(model_id)
            .cloned()
            .unwrap_or_else(|| model_id.to_string());
        if let Some(route) = self.routes.read().await.get(&canonical).cloned() {
            let engine = self.get(&route.engine).await?;
            return engine
                .get_model(&route.engine_model)
                .await
                .ok()
                .flatten()
                .map(|_| (engine, route.engine_model));
        }

        let engines: Vec<Arc<dyn InferenceEngine>> = {
            let guard = self.engines.read().await;
            guard.values().cloned().collect()
        };
        let mut found = None;
        for engine in engines {
            if let Ok(Some(_)) = engine.get_model(model_id).await {
                if found.is_some() {
                    tracing::error!(
                        "model '{}' is claimed by multiple engines; add model_routes",
                        model_id
                    );
                    return None;
                }
                found = Some((engine, model_id.to_string()));
            }
        }
        found
    }

    /// Public names advertised to the gateway mapped directly to the local
    /// engine model. Gateway aliases are single-hop, so aliases cannot point at
    /// the canonical name here.
    pub async fn gateway_model_aliases(&self) -> HashMap<String, String> {
        let routes = self.routes.read().await;
        let mut mappings = HashMap::new();
        for (canonical, route) in routes.iter() {
            mappings.insert(canonical.clone(), route.engine_model.clone());
            for alias in &route.aliases {
                mappings.insert(alias.clone(), route.engine_model.clone());
            }
        }
        mappings
    }

    /// Register a new engine.
    pub async fn register(&self, engine: Arc<dyn InferenceEngine>) {
        let mut engines = self.engines.write().await;
        engines.insert(engine.engine_type().to_string(), engine);
    }

    pub async fn set_engine_resources(&self, resources: HashMap<String, String>) {
        let gates = resources
            .values()
            .map(|group| (group.clone(), Arc::new(ResourceGate::new())))
            .collect();
        *self.engine_resources.write().await = resources;
        *self.resource_gates.write().await = gates;
    }

    /// Configure the single residency cohort. Exact models prevent a different
    /// model in the same engine from bypassing the resource's swap barrier.
    pub async fn set_co_resident_models(
        &self,
        models: HashMap<String, String>,
    ) -> Result<(), String> {
        let resources = self.engine_resources.read().await;
        let mut device = None;
        for (engine, model) in &models {
            let group = resources.get(engine).ok_or_else(|| {
                format!("co-resident engine '{engine}' has no engine_resources entry")
            })?;
            if model.trim().is_empty() || device.is_some_and(|device| device != group) {
                return Err("co-resident models must be nonempty and on one device".into());
            }
            device = Some(group);
        }
        *self.co_resident_models.write().await = models;
        Ok(())
    }

    pub async fn acquire_model(&self, model_id: &str) -> crate::error::Result<ModelLease> {
        self.acquire_model_for_request(model_id, &uuid::Uuid::new_v4().to_string())
            .await
    }

    pub async fn acquire_model_for_request(
        &self,
        model_id: &str,
        request_id: &str,
    ) -> crate::error::Result<ModelLease> {
        self.acquire_model_with_policy(model_id, request_id, true, true)
            .await
    }

    /// Like `acquire_model`, but never served by a stand-in.
    pub async fn acquire_exact_model(&self, model_id: &str) -> crate::error::Result<ModelLease> {
        let request_id = uuid::Uuid::new_v4().to_string();
        self.acquire_model_with_policy(model_id, &request_id, true, false)
            .await
    }

    pub async fn acquire_embedding(
        &self,
        model_id: &str,
        allow_engine_swap: bool,
        request_id: &str,
    ) -> crate::error::Result<ModelLease> {
        self.acquire_model_with_policy(model_id, request_id, allow_engine_swap, true)
            .await
    }

    async fn acquire_model_with_policy(
        &self,
        model_id: &str,
        request_id: &str,
        allow_engine_swap: bool,
        allow_stand_in: bool,
    ) -> crate::error::Result<ModelLease> {
        loop {
            let lease = self
                .try_acquire_model(model_id, request_id, allow_engine_swap, allow_stand_in)
                .await?;
            if let Some(lease) = lease {
                return Ok(lease);
            }
        }
    }

    /// `None` when a stand-in for the model was loaded or stopped while this
    /// request was queued, so it has to queue again for the right model.
    async fn try_acquire_model(
        &self,
        model_id: &str,
        request_id: &str,
        allow_engine_swap: bool,
        allow_stand_in: bool,
    ) -> crate::error::Result<Option<ModelLease>> {
        let (target, requested) = self
            .resolve_engine_for_model(model_id)
            .await
            .ok_or_else(|| crate::error::Error::ModelNotFound(model_id.to_string()))?;
        let engine_model = if allow_stand_in {
            target.serving_model(&requested).await
        } else {
            requested.clone()
        };
        let target_type = target.engine_type().to_string();
        let group = self
            .engine_resources
            .read()
            .await
            .get(&target_type)
            .cloned();
        if let Some(holder) = group.as_deref().and_then(|g| self.reservation_holder(g)) {
            return Err(crate::error::Error::EngineNotAvailable(format!(
                "{model_id}: this machine's {} is reserved by {holder}",
                group.as_deref().unwrap_or_default()
            )));
        }
        let gate = if let Some(group) = &group {
            self.resource_gates.read().await.get(group).cloned()
        } else {
            None
        };
        let co_resident_models = self.co_resident_models.read().await.clone();
        let co_resident = co_resident_models.get(&target_type) == Some(&engine_model);
        let owner_key = if co_resident {
            // This key cannot collide with engine/model keys, which contain NUL.
            "co-resident".to_string()
        } else {
            format!("{}\0{}", target_type, engine_model)
        };
        let resources = self.engine_resources.read().await.clone();
        let engines = self.all().await;
        let owned_target = target.clone();
        let owned_model = engine_model.clone();
        let rooms = self.rooms.get().cloned();
        let room_key = room_key(
            group.as_deref(),
            &target_type,
            &engine_model,
            co_resident_models.contains_key(&target_type),
        );
        let request_id = request_id.to_owned();
        // Queue in the caller's future, not in a detached task. Cancellation
        // before ownership is granted must never start an engine.
        let (batch, access) = if allow_engine_swap {
            if let Some(gate) = &gate {
                let min_residency = *self
                    .min_residency
                    .read()
                    .expect("min residency lock poisoned");
                if !min_residency.is_zero() {
                    gate.wait_min_residency(&owner_key, min_residency).await;
                }
            }
            let batch = match &gate {
                Some(gate) => Some(gate.batch(&owner_key).await),
                None => None,
            };
            let access = match &gate {
                Some(gate) => Some(gate.acquire(&owner_key).await),
                None => None,
            };
            (batch, access)
        } else {
            // Do not queue behind a switch or wait for another engine's lease.
            // Revalidate under the same gate used by normal acquisition: gateway
            // status may have become stale after routing.
            let unavailable = || {
                crate::error::Error::EngineNotAvailable(format!(
                "cannot serve {model_id} without an engine swap; retry or set allow_engine_swap=true for bulk work"))
            };
            tracing::debug!(%request_id, %model_id, "Checking non-evicting embedding admission");
            let gate = gate.as_ref().ok_or_else(unavailable)?;
            if gate
                .batches
                .lock()
                .unwrap()
                .waiting
                .iter()
                .any(|entry| entry.1 != owner_key)
            {
                return Err(unavailable());
            }
            let access = if gate.is_owner(&owner_key) {
                let guard = gate
                    .lock
                    .clone()
                    .try_read_owned()
                    .map_err(|_| unavailable())?;
                if !gate.is_owner(&owner_key) {
                    return Err(unavailable());
                }
                ResourceAccess::Shared(guard)
            } else {
                ResourceAccess::Exclusive(
                    gate.lock
                        .clone()
                        .try_write_owned()
                        .map_err(|_| unavailable())?,
                )
            };
            // With the gate held, a competing request cannot load between this
            // check and inference. Even switching models in one engine is denied.
            for engine in &engines {
                if engine.engine_type() == target_type
                    || group
                        .as_ref()
                        .is_some_and(|g| resources.get(engine.engine_type()) == Some(g))
                {
                    let loaded = engine.health_check().await?.models_loaded;
                    if loaded.iter().any(|model| {
                        engine.engine_type() != target_type
                            || !model.eq_ignore_ascii_case(&engine_model)
                    }) {
                        tracing::warn!(%request_id, %model_id, engine = engine.engine_type(), "Embedding rejected: engine swap prohibited");
                        return Err(unavailable());
                    }
                }
            }
            (None, Some(access))
        };
        if allow_stand_in && target.serving_model(&requested).await != engine_model {
            return Ok(None);
        }
        // An abandoned HTTP/WebSocket task must not release the gate while an
        // external process is still starting or stopping.
        let work = self.drain.track_existing();
        let (resource_guard, batch) = tokio::spawn(async move {
            let batch = batch;
            let _work = work;
            let target = owned_target;
            let engine_model = owned_model;
            // Called with whatever the model replaces already stopped.
            let load = || async {
                let _room = match &rooms {
                    Some(r) => Some(r.wait(room_key.clone(), r.of_model(&engine_model)).await),
                    None => None,
                };
                target.load_model(&engine_model).await
            };
            let guard = match access {
                Some(access) => match access {
                    ResourceAccess::Shared(guard) => {
                        tracing::info!(%request_id, model = %engine_model, engine = %target_type, "Request triggering model load/revalidation");
                        load().await.inspect_err(|error| {
                            tracing::error!(%request_id, model = %engine_model, engine = %target_type, %error, "Model load failed");
                        })?;
                        Some(guard)
                    }
                    ResourceAccess::Exclusive(write_guard) => {
                        // A failed stop/start must not leave a stale shared-owner
                        // shortcut that bypasses cleanup on the next request.
                        let gate = gate.as_ref().unwrap();
                        let previous_owner = gate.owner.read().unwrap().clone();
                        gate.clear_owner();
                        if let Some(group) = group.filter(|_| allow_engine_swap) {
                            for engine in engines {
                                if engine.engine_type() == target_type
                                    || resources.get(engine.engine_type()) != Some(&group)
                                {
                                    continue;
                                }
                                if co_resident {
                                    if let Some(model) = co_resident_models.get(engine.engine_type()) {
                                        let loaded = engine.health_check().await.inspect_err(|error| {
                                            tracing::error!(%request_id, model = %engine_model,
                                                engine = engine.engine_type(), %error,
                                                "Co-resident health check failed");
                                        })?;
                                        // Empty status can hide a dead parent's surviving
                                        // process group. Quiesce it to finish cleanup.
                                        if !loaded.models_loaded.is_empty()
                                            && loaded.models_loaded.iter().all(|loaded| loaded == model) {
                                            continue;
                                        }
                                    }
                                }
                                tracing::info!(%request_id, model = %engine_model, engine = %target_type,
                                    evicted_engine = engine.engine_type(),
                                    evicted_model = previous_owner.as_deref()
                                        .and_then(|owner| owner.split_once('\0'))
                                        .filter(|(kind, _)| *kind == engine.engine_type())
                                        .map(|(_, model)| model),
                                    "Request triggering engine unload");
                                engine.quiesce().await.inspect_err(|error| {
                                    tracing::error!(%request_id, model = %engine_model, engine = engine.engine_type(), %error, "Engine unload failed");
                                })?;
                            }
                        }
                        tracing::info!(%request_id, model = %engine_model, engine = %target_type, "Request triggering model load/revalidation");
                        load().await.inspect_err(|error| {
                            tracing::error!(%request_id, model = %engine_model, engine = %target_type, %error, "Model load failed");
                        })?;
                        tracing::info!(%request_id, model = %engine_model, engine = %target_type,
                            previous_owner = ?previous_owner, "Model resource transition complete");
                        gate.set_owner(owner_key);
                        Some(OwnedRwLockWriteGuard::downgrade(write_guard))
                    }
                },
                None => {
                    tracing::info!(%request_id, model = %engine_model, engine = %target_type, "Request triggering model load/revalidation");
                    load().await.inspect_err(|error| {
                            tracing::error!(%request_id, model = %engine_model, engine = %target_type, %error, "Model load failed");
                        })?;
                    None
                }
            };
            Ok::<_, crate::error::Error>((guard, batch))
        })
        .await
        .map_err(|e| crate::error::Error::Internal(e.to_string()))??;
        let use_mark = UseMark::new(&self.last_used, target.engine_type());
        Ok(Some(ModelLease {
            engine: target,
            engine_model,
            _use: use_mark,
            _resource_guard: resource_guard,
            _batch: batch,
        }))
    }

    /// Unload `engine` once it has gone `after` without a lease. It must have
    /// a resource group: the unload takes the group's gate, so it never cuts
    /// in-flight or queued work short.
    pub fn set_idle_unload(&self, engine: &str, after: Duration) {
        self.idle_unload
            .write()
            .unwrap()
            .insert(engine.to_owned(), after);
    }

    /// Checks every `every` for engines idle past their `set_idle_unload`.
    pub fn spawn_idle_unloader(self: &Arc<Self>, every: Duration) {
        let this = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(every);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(this) = this.upgrade() else { return };
                this.unload_idle_engines().await;
            }
        });
    }

    /// One pass of the idle unloader; returns the engines it stopped.
    pub async fn unload_idle_engines(&self) -> Vec<String> {
        let limits = self.idle_unload.read().unwrap().clone();
        let mut stopped = vec![];
        for (engine_type, after) in limits {
            let idle_since = |this: &Self| {
                *this
                    .last_used
                    .lock()
                    .unwrap()
                    // A model found loaded at startup counts from first sight.
                    .entry(engine_type.clone())
                    .or_insert_with(Instant::now)
            };
            if idle_since(self).elapsed() < after {
                continue;
            }
            let Some(engine) = self.get(&engine_type).await else {
                continue;
            };
            let Some(group) = self
                .engine_resources
                .read()
                .await
                .get(&engine_type)
                .cloned()
            else {
                tracing::warn!(engine = %engine_type, "Idle unload needs a resource group; skipped");
                continue;
            };
            if self.reservation_holder(&group).is_some() {
                continue; // A reservation has already stopped it.
            }
            let Some(gate) = self.resource_gates.read().await.get(&group).cloned() else {
                continue;
            };
            if !gate.batches.lock().unwrap().waiting.is_empty() {
                continue; // Someone is queued for this group.
            }
            // Held leases keep the read side; never wait for them.
            let Ok(guard) = gate.lock.clone().try_write_owned() else {
                continue;
            };
            if idle_since(self).elapsed() < after {
                continue;
            }
            match engine.health_check().await {
                Ok(health) if health.models_loaded.is_empty() => continue,
                Ok(_) => {}
                Err(error) => {
                    tracing::warn!(engine = %engine_type, %error, "Idle unload: health check failed; stopping anyway");
                }
            }
            tracing::info!(engine = %engine_type, idle_secs = after.as_secs(), "Unloading idle engine");
            // Another engine of the group may own it (co-resident models).
            let prefix = format!("{engine_type}\0");
            let owned = gate
                .owner
                .read()
                .expect("resource owner lock poisoned")
                .as_deref()
                .is_none_or(|owner| owner.starts_with(&prefix));
            if owned {
                gate.clear_owner();
            }
            if let Err(error) = engine.quiesce().await {
                tracing::error!(engine = %engine_type, %error, "Idle unload failed");
                continue;
            }
            drop(guard);
            self.last_used.lock().unwrap().remove(&engine_type);
            self.status_changed.notify_one();
            stopped.push(engine_type);
        }
        stopped
    }

    /// Ask for memory before every load from now on, and keep saying what is held.
    pub fn share_memory(self: &Arc<Self>, rooms: Arc<Rooms>) {
        let _ = self.rooms.set(rooms.clone());
        let this = Arc::downgrade(self);
        tokio::spawn(async move {
            loop {
                let Some(registry) = this.upgrade() else {
                    return;
                };
                rooms.found(registry.held_rooms(&rooms).await).await;
                drop(registry);
                tokio::time::sleep(room::REPEAT).await;
            }
        });
    }

    /// The memory held now, by what takes turns in it.
    async fn held_rooms(&self, rooms: &Rooms) -> HashMap<String, Room> {
        let resources = self.engine_resources.read().await.clone();
        let co_resident = self.co_resident_models.read().await.clone();
        // Requests under way: their model is there, however busy its engine.
        let mut busy = std::collections::HashSet::new();
        for (group, gate) in self.resource_gates.read().await.iter() {
            if gate.lock.try_write().is_err() {
                busy.insert(group.clone());
            }
        }
        // What an engine may still have if it cannot say.
        let mut last = rooms.last();
        last.retain(|key, _| {
            busy.contains(key.split('\0').next().unwrap_or(key)) || rooms.seen_lately(key)
        });
        let looks = self.all().await.into_iter().map(|engine| {
            let (resources, co_resident, last) = (&resources, &co_resident, &last);
            async move {
                let kind = engine.engine_type();
                let key = |model: &str| {
                    let group = resources.get(kind).map(String::as_str);
                    room_key(group, kind, model, co_resident.contains_key(kind))
                };
                let look = tokio::time::timeout(Duration::from_secs(5), engine.health_check());
                let mut found = vec![];
                match look.await {
                    Ok(Ok(health)) if health.is_healthy || !health.models_loaded.is_empty() => {
                        for model in health.models_loaded {
                            rooms.saw(&key(&model));
                            found.push((key(&model), rooms.of_model(&model)));
                        }
                    }
                    // Too busy to say, or broken: what it had may still be there.
                    _ => {
                        for (k, room) in last {
                            if *k == key(&room.model)
                                && matches!(engine.get_model(&room.model).await, Ok(Some(_)))
                            {
                                found.push((k.clone(), room.clone()));
                            }
                        }
                    }
                }
                found
            }
        });
        let mut all = HashMap::new();
        for (key, room) in futures_util::future::join_all(looks).await.concat() {
            room::add(&mut all, key, room);
        }
        for group in self.reserved_groups() {
            if let Some(holder) = self.reservation_holder(&group) {
                let room = rooms.of_holder(&group, &holder);
                room::add(&mut all, group, room);
            }
        }
        all
    }

    /// Holder of a live reservation of `group`, granted or still waiting.
    pub fn reservation_holder(&self, group: &str) -> Option<String> {
        let reservations = self.reservations.lock().unwrap();
        reservations
            .get(group)
            .filter(|r| r.expires > Instant::now())
            .map(|r| r.holder.clone())
    }

    /// Groups with a live reservation, granted or still waiting.
    pub fn reserved_groups(&self) -> std::collections::HashSet<String> {
        let now = Instant::now();
        let reservations = self.reservations.lock().unwrap();
        reservations
            .iter()
            .filter(|(_, r)| r.expires > now)
            .map(|(group, _)| group.clone())
            .collect()
    }

    /// Reserve `group` for `holder` until `ttl` from now. New requests for the
    /// group's engines fail at once; the call returns once in-flight ones have
    /// finished and the engines are stopped. Calling again as the same holder
    /// renews it. It ends on release or when not renewed in time.
    pub async fn reserve_resource(
        self: &Arc<Self>,
        group: &str,
        holder: &str,
        ttl: Duration,
    ) -> crate::error::Result<()> {
        use crate::error::Error;
        let gate = self
            .resource_gates
            .read()
            .await
            .get(group)
            .cloned()
            .ok_or_else(|| Error::InvalidRequest(format!("unknown resource group '{group}'")))?;
        {
            let mut reservations = self.reservations.lock().unwrap();
            let now = Instant::now();
            match reservations.get_mut(group) {
                Some(r) if r.holder == holder && r.expires > now => {
                    r.expires = now + ttl;
                    return if r.guard.is_some() {
                        Ok(())
                    } else {
                        Err(Error::EngineNotAvailable(format!(
                            "{group} reservation is waiting for in-flight work"
                        )))
                    };
                }
                Some(r) if r.expires > now => {
                    return Err(Error::EngineNotAvailable(format!(
                        "{group} is reserved by {}",
                        r.holder
                    )));
                }
                _ => {
                    reservations.insert(
                        group.to_owned(),
                        Reservation {
                            holder: holder.to_owned(),
                            expires: now + ttl,
                            guard: None,
                        },
                    );
                }
            }
        }
        tracing::info!(%group, %holder, ttl_secs = ttl.as_secs(), "Resource reservation requested");
        self.status_changed.notify_one();
        self.spawn_reservation_expiry(group, holder);

        // Detached, so an abandoned HTTP call can't leave engines half stopped.
        let this = self.clone();
        let (group, holder) = (group.to_owned(), holder.to_owned());
        tokio::spawn(async move {
            let guard = gate.lock.clone().write_owned().await;
            let still_wanted = |this: &Self| {
                this.reservations
                    .lock()
                    .unwrap()
                    .get(&group)
                    .is_some_and(|r| r.holder == holder && r.guard.is_none())
            };
            if !still_wanted(&this) {
                return Err(Error::EngineNotAvailable(format!(
                    "{group} reservation ended before it was granted"
                )));
            }
            gate.clear_owner();
            let resources = this.engine_resources.read().await.clone();
            for engine in this.all().await {
                if resources.get(engine.engine_type()) != Some(&group) {
                    continue;
                }
                tracing::info!(%group, %holder, engine = engine.engine_type(), "Reservation stopping engine");
                if let Err(error) = engine.quiesce().await {
                    tracing::error!(%group, %holder, engine = engine.engine_type(), %error, "Reservation could not stop engine");
                    this.drop_reservation(&group, &holder);
                    return Err(error);
                }
            }
            // The peer loads as soon as it is told, so the room must be there.
            let _room = match this.rooms.get() {
                Some(r) => Some(r.wait(group.clone(), r.of_holder(&group, &holder)).await),
                None => None,
            };
            gate.set_owner(format!("reserved\0{holder}"));
            let mut reservations = this.reservations.lock().unwrap();
            match reservations.get_mut(&group) {
                Some(r) if r.holder == holder && r.guard.is_none() => {
                    r.guard = Some(guard);
                    tracing::info!(%group, %holder, "Resource reservation granted");
                    Ok(())
                }
                _ => Err(Error::EngineNotAvailable(format!(
                    "{group} reservation ended before it was granted"
                ))),
            }
        })
        .await
        .map_err(|e| Error::Internal(e.to_string()))?
    }

    /// End `holder`'s reservation of `group`. Returns whether it held one.
    pub fn release_resource(&self, group: &str, holder: &str) -> bool {
        let released = self.drop_reservation(group, holder);
        if released {
            tracing::info!(%group, %holder, "Resource reservation released");
        }
        released
    }

    fn drop_reservation(&self, group: &str, holder: &str) -> bool {
        let removed = {
            let mut reservations = self.reservations.lock().unwrap();
            match reservations.get(group) {
                Some(r) if r.holder == holder => reservations.remove(group),
                _ => None,
            }
        };
        // Drop the guard outside the map lock: it wakes queued work.
        let released = removed.is_some();
        drop(removed);
        if released {
            self.status_changed.notify_one();
        }
        released
    }

    fn spawn_reservation_expiry(self: &Arc<Self>, group: &str, holder: &str) {
        let this = Arc::downgrade(self);
        let (group, holder) = (group.to_owned(), holder.to_owned());
        tokio::spawn(async move {
            loop {
                let expires = {
                    let Some(this) = this.upgrade() else { return };
                    let reservations = this.reservations.lock().unwrap();
                    match reservations.get(&group) {
                        Some(r) if r.holder == holder => r.expires,
                        _ => return,
                    }
                };
                tokio::time::sleep_until(expires).await;
                let Some(this) = this.upgrade() else { return };
                let expired = this
                    .reservations
                    .lock()
                    .unwrap()
                    .get(&group)
                    .is_some_and(|r| r.holder == holder && r.expires <= Instant::now());
                if expired && this.drop_reservation(&group, &holder) {
                    tracing::warn!(%group, %holder, "Resource reservation expired without renewal");
                    return;
                }
            }
        });
    }

    /// Get an engine by type (Phase 2 - for targeted engine operations).
    #[allow(dead_code)]
    pub async fn get(&self, engine_type: &str) -> Option<Arc<dyn InferenceEngine>> {
        let engines = self.engines.read().await;
        engines.get(engine_type).cloned()
    }

    /// Get all registered engines.
    pub async fn all(&self) -> Vec<Arc<dyn InferenceEngine>> {
        let engines = self.engines.read().await;
        engines.values().cloned().collect()
    }

    /// Get the first available engine (convenience method for single-engine setups).
    #[allow(dead_code)]
    pub async fn first(&self) -> Option<Arc<dyn InferenceEngine>> {
        let engines = self.engines.read().await;
        engines.values().next().cloned()
    }
}

/// Names the memory a model uses. Models of one group replace each other in it, unless
/// they are co-resident; without a group each has its own.
fn room_key(group: Option<&str>, engine: &str, model: &str, co_resident: bool) -> String {
    match group {
        Some(group) if co_resident => format!("{group}\0{engine}"),
        Some(group) => group.to_owned(),
        None => format!("{engine}\0{model}"),
    }
}

impl Default for EngineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeEngine {
        kind: &'static str,
        loaded: std::sync::atomic::AtomicBool,
        broken: std::sync::atomic::AtomicBool,
        events: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for FakeEngine {
        fn engine_type(&self) -> &'static str {
            self.kind
        }
        async fn health_check(&self) -> crate::error::Result<super::super::EngineHealth> {
            Ok(super::super::EngineHealth {
                is_healthy: !self.broken.load(std::sync::atomic::Ordering::SeqCst),
                version: None,
                models_loaded: if self.loaded.load(std::sync::atomic::Ordering::SeqCst) {
                    vec![self.kind.into()]
                } else {
                    vec![]
                },
            })
        }
        async fn list_models(&self) -> crate::error::Result<Vec<super::super::ModelInfo>> {
            Ok(vec![])
        }
        async fn get_model(
            &self,
            id: &str,
        ) -> crate::error::Result<Option<super::super::ModelInfo>> {
            Ok((id == self.kind).then(|| super::super::ModelInfo {
                id: id.into(),
                name: id.into(),
                revision: None,
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }))
        }
        async fn load_model(&self, _: &str) -> crate::error::Result<()> {
            if !self.loaded.swap(true, std::sync::atomic::Ordering::SeqCst) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("load {}", self.kind));
                tokio::task::yield_now().await;
            }
            Ok(())
        }
        async fn unload_model(&self, _: &str) -> crate::error::Result<()> {
            self.quiesce().await
        }
        async fn quiesce(&self) -> crate::error::Result<()> {
            if self.loaded.swap(false, std::sync::atomic::Ordering::SeqCst) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("unload {}", self.kind));
            }
            Ok(())
        }
        async fn chat_completion(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<simple_ai_common::ChatCompletionResponse> {
            assert!(self.loaded.load(std::sync::atomic::Ordering::SeqCst));
            self.events
                .lock()
                .unwrap()
                .push(format!("serve {}", self.kind));
            Ok(serde_json::from_value(serde_json::json!({
                "id":"fake", "object":"chat.completion", "created":0, "model": self.kind, "choices":[]
            })).unwrap())
        }
        async fn chat_completion_stream(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<super::super::ChatCompletionStream> {
            unimplemented!()
        }
    }

    async fn fake_registry() -> (Arc<EngineRegistry>, Arc<std::sync::Mutex<Vec<String>>>) {
        let registry = Arc::new(EngineRegistry::new());
        let events = Arc::new(std::sync::Mutex::new(vec![]));
        for kind in ["tag", "code"] {
            registry
                .register(Arc::new(FakeEngine {
                    kind,
                    loaded: std::sync::atomic::AtomicBool::new(false),
                    broken: false.into(),
                    events: events.clone(),
                }))
                .await;
        }
        registry
            .set_engine_resources(HashMap::from([
                ("tag".into(), "gpu".into()),
                ("code".into(), "gpu".into()),
            ]))
            .await;
        (registry, events)
    }

    #[tokio::test]
    async fn a_load_waits_for_room_after_the_old_model_is_gone() {
        use crate::room::tests::{fake, rooms};
        use std::sync::atomic::Ordering::SeqCst;
        let (registry, events) = fake_registry().await;
        let (dinonoma, url) = fake().await;
        dinonoma.ready.store(true, SeqCst);
        let rooms = rooms(&url, 60);
        registry.share_memory(rooms.clone());
        drop(registry.acquire_model("tag").await.unwrap());
        rooms.found(registry.held_rooms(&rooms).await).await;
        let last = || dinonoma.told.lock().unwrap().last().unwrap().to_string();
        assert!(last().contains("tag"), "{}", last());

        // The room it has is unlimited, as "tag" has no known size: forget it first.
        drop(registry.acquire_model("tag").await.unwrap());
        registry.get("tag").await.unwrap().quiesce().await.unwrap();
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert_eq!(last(), "[]");
        dinonoma.ready.store(false, SeqCst);
        events.lock().unwrap().clear();
        let r = registry.clone();
        let load = tokio::spawn(async move { r.acquire_model("code").await.map(drop) });
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(events.lock().unwrap().is_empty());
        assert!(last().contains("code"), "{}", last());
        dinonoma.ready.store(true, SeqCst);
        load.await.unwrap().unwrap();
        assert_eq!(*events.lock().unwrap(), ["load code"]);
    }

    /// Says it is broken once its model is gone, as Halogen's does when something else
    /// stops the unit.
    #[tokio::test(start_paused = true)]
    async fn a_model_that_vanished_does_not_hold_room_forever() {
        use crate::room::tests::rooms;
        use std::sync::atomic::Ordering::SeqCst;
        let (registry, _) = fake_registry().await;
        let engine = Arc::new(FakeEngine {
            kind: "code",
            loaded: true.into(),
            broken: false.into(),
            events: Default::default(),
        });
        registry.register(engine.clone()).await;
        let rooms = rooms("http://127.0.0.1:1", 1);
        rooms.found(registry.held_rooms(&rooms).await).await;
        engine.loaded.store(false, SeqCst);
        engine.broken.store(true, SeqCst);
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert_eq!(rooms.last().len(), 1);
        // A request under way keeps it, however long.
        let gate = registry.resource_gates.read().await["gpu"].clone();
        let request = gate.lock.clone().read_owned().await;
        tokio::time::advance(Duration::from_secs(400)).await;
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert_eq!(rooms.last().len(), 1);
        drop(request);
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert!(rooms.last().is_empty());
    }

    #[tokio::test]
    async fn a_peers_reservation_holds_room() {
        use crate::room::tests::{fake, rooms};
        let (registry, _) = fake_registry().await;
        let (dinonoma, url) = fake().await;
        dinonoma
            .ready
            .store(true, std::sync::atomic::Ordering::SeqCst);
        let rooms = rooms(&url, 60);
        registry.share_memory(rooms.clone());
        let ttl = Duration::from_secs(60);
        registry.reserve_resource("gpu", "pair", ttl).await.unwrap();
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert_eq!(
            *dinonoma.told.lock().unwrap().last().unwrap(),
            serde_json::json!([{ "model": "pair", "memory_mib": 90 }])
        );
        registry.release_resource("gpu", "pair");
        rooms.found(registry.held_rooms(&rooms).await).await;
        assert_eq!(
            *dinonoma.told.lock().unwrap().last().unwrap(),
            serde_json::json!([])
        );
    }

    #[tokio::test]
    async fn reservation_stops_the_group_and_refuses_requests_until_released() {
        let (registry, events) = fake_registry().await;
        drop(registry.acquire_model("code").await.unwrap());
        registry
            .reserve_resource("gpu", "peer", Duration::from_secs(60))
            .await
            .unwrap();
        assert!(events.lock().unwrap().contains(&"unload code".to_string()));
        assert_eq!(registry.reservation_holder("gpu").as_deref(), Some("peer"));
        assert!(matches!(
            registry.acquire_model("code").await,
            Err(crate::error::Error::EngineNotAvailable(_))
        ));
        // Renewing as the holder succeeds; anyone else is refused.
        registry
            .reserve_resource("gpu", "peer", Duration::from_secs(60))
            .await
            .unwrap();
        assert!(registry
            .reserve_resource("gpu", "other", Duration::from_secs(60))
            .await
            .is_err());
        assert!(!registry.release_resource("gpu", "other"));
        assert!(registry.release_resource("gpu", "peer"));
        assert!(registry.reserved_groups().is_empty());
        drop(registry.acquire_model("code").await.unwrap());
        assert_eq!(events.lock().unwrap().last().unwrap(), "load code");
    }

    #[tokio::test]
    async fn reservation_waits_for_in_flight_work_and_expires_without_renewal() {
        let (registry, events) = fake_registry().await;
        let lease = registry.acquire_model("tag").await.unwrap();
        let reserving = {
            let registry = registry.clone();
            tokio::spawn(async move {
                registry
                    .reserve_resource("gpu", "peer", Duration::from_millis(300))
                    .await
            })
        };
        // Pending: new work is refused at once, the in-flight lease is kept.
        while registry.reservation_holder("gpu").is_none() {
            tokio::task::yield_now().await;
        }
        assert!(registry.acquire_model("code").await.is_err());
        assert!(!events.lock().unwrap().contains(&"unload tag".to_string()));
        drop(lease);
        reserving.await.unwrap().unwrap();
        assert!(events.lock().unwrap().contains(&"unload tag".to_string()));
        tokio::time::sleep(Duration::from_millis(400)).await;
        assert!(registry.reservation_holder("gpu").is_none());
        drop(registry.acquire_model("code").await.unwrap());
    }

    #[tokio::test]
    async fn idle_unload_waits_for_leases_and_the_idle_time() {
        let (registry, events) = fake_registry().await;
        registry.set_idle_unload("code", Duration::from_millis(200));
        let unloaded = |events: &Arc<std::sync::Mutex<Vec<String>>>| {
            events.lock().unwrap().contains(&"unload code".to_string())
        };
        // In use for longer than the limit: never unloaded under a lease.
        let lease = registry.acquire_model("code").await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(registry.unload_idle_engines().await.is_empty());
        assert!(!unloaded(&events));
        // The limit counts from the lease's end.
        drop(lease);
        assert!(registry.unload_idle_engines().await.is_empty());
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(registry.unload_idle_engines().await, ["code"]);
        assert!(unloaded(&events));
        // Nothing loaded any more: nothing to do, and requests load it again.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(registry.unload_idle_engines().await.is_empty());
        drop(registry.acquire_model("code").await.unwrap());
    }

    #[tokio::test]
    async fn idle_unload_leaves_the_group_to_the_engine_that_took_it() {
        let (registry, events) = fake_registry().await;
        registry.set_idle_unload("code", Duration::from_millis(100));
        drop(registry.acquire_model("code").await.unwrap());
        // tag takes the shared GPU, which stops code.
        drop(registry.acquire_model("tag").await.unwrap());
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(registry.unload_idle_engines().await.is_empty());
        assert!(!events.lock().unwrap().contains(&"unload tag".to_string()));
        let gate = registry.resource_gates.read().await["gpu"].clone();
        let owner = gate.owner.read().unwrap().clone();
        assert!(owner.is_some_and(|owner| owner.starts_with("tag\0")));
    }

    #[tokio::test]
    async fn reserving_an_unknown_group_is_an_error() {
        let (registry, _) = fake_registry().await;
        assert!(matches!(
            registry
                .reserve_resource("npu", "peer", Duration::from_secs(60))
                .await,
            Err(crate::error::Error::InvalidRequest(_))
        ));
    }

    async fn wait_for_queue(registry: &EngineRegistry, count: usize) {
        let gate = registry.resource_gates.read().await["gpu"].clone();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if gate.batches.lock().unwrap().waiting.len() == count {
                    return;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("queue did not reach expected size");
    }

    #[tokio::test]
    async fn co_resident_models_overlap_without_reload_and_third_engine_evicts() {
        let (registry, events) = fake_registry().await;
        registry
            .register(Arc::new(FakeEngine {
                kind: "third",
                loaded: std::sync::atomic::AtomicBool::new(false),
                broken: false.into(),
                events: events.clone(),
            }))
            .await;
        registry
            .set_engine_resources(HashMap::from([
                ("tag".into(), "gpu".into()),
                ("code".into(), "gpu".into()),
                ("third".into(), "gpu".into()),
            ]))
            .await;
        registry
            .set_co_resident_models(HashMap::from([
                ("tag".into(), "tag".into()),
                ("code".into(), "code".into()),
            ]))
            .await
            .unwrap();
        let mut leases = Vec::new();
        for model in ["tag", "code", "tag", "code"] {
            // Holding all previous leases proves overlap, including cold startup
            // of the second provider while the first is serving.
            leases.push(
                tokio::time::timeout(Duration::from_secs(2), registry.acquire_model(model))
                    .await
                    .unwrap()
                    .unwrap(),
            );
        }
        assert_eq!(*events.lock().unwrap(), vec!["load tag", "load code"]);
        let request = serde_json::from_value(serde_json::json!({
            "model": "ignored", "messages": []
        }))
        .unwrap();
        let responses = futures_util::future::join_all(
            leases
                .iter()
                .map(|lease| lease.engine.chat_completion(&lease.engine_model, &request)),
        )
        .await;
        assert!(responses.iter().all(Result::is_ok));
        {
            let mut recorded = events.lock().unwrap();
            assert_eq!(
                recorded
                    .iter()
                    .filter(|event| event.starts_with("serve "))
                    .count(),
                4
            );
            recorded.retain(|event| !event.starts_with("serve "));
            assert_eq!(*recorded, vec!["load tag", "load code"]);
        }
        let other = registry.clone();
        let third = tokio::spawn(async move { other.acquire_model("third").await.unwrap() });
        wait_for_queue(&registry, 5).await;
        let other = registry.clone();
        let later = tokio::spawn(async move { other.acquire_model("tag").await.unwrap() });
        wait_for_queue(&registry, 6).await;
        assert!(!third.is_finished());
        assert!(!later.is_finished());
        drop(leases);
        let third = tokio::time::timeout(Duration::from_secs(2), third)
            .await
            .unwrap()
            .unwrap();
        assert!(!later.is_finished());
        let snapshot = events.lock().unwrap().clone();
        assert_eq!(snapshot.len(), 5);
        assert!(snapshot.contains(&"unload tag".into()));
        assert!(snapshot.contains(&"unload code".into()));
        assert_eq!(snapshot.last().unwrap(), "load third");
        drop(third);
        drop(
            tokio::time::timeout(Duration::from_secs(2), later)
                .await
                .unwrap()
                .unwrap(),
        );
        let snapshot = events.lock().unwrap().clone();
        assert_eq!(&snapshot[5..], ["unload third", "load tag"]);
    }

    // Paused clock: the bounds below are on virtual time, so a loaded host
    // can't break them; only waiting on a timer (or forever) can.
    #[tokio::test(start_paused = true)]
    async fn fresh_engine_is_not_evicted_until_min_residency_passes() {
        let (registry, events) = fake_registry().await;
        registry.set_min_residency(Duration::from_millis(400));
        drop(registry.acquire_model("tag").await.unwrap());
        let started = Instant::now();
        let r = registry.clone();
        let mut minority = tokio::spawn(async move { r.acquire_model("code").await.unwrap() });
        // The waiting minority request neither evicts nor freezes the owner.
        for _ in 0..5 {
            drop(
                tokio::time::timeout(Duration::from_millis(50), registry.acquire_model("tag"))
                    .await
                    .expect("owner must keep admitting its own requests")
                    .unwrap(),
            );
        }
        assert!(!minority.is_finished());
        assert_eq!(*events.lock().unwrap(), ["load tag"]);
        wait_for_queue(&registry, 0).await;
        let lease = tokio::time::timeout(Duration::from_secs(2), &mut minority)
            .await
            .unwrap()
            .unwrap();
        assert!(started.elapsed() >= Duration::from_millis(400));
        assert_eq!(
            *events.lock().unwrap(),
            ["load tag", "unload tag", "load code"]
        );
        // The new owner is fresh: the old one waits its turn in the same way.
        let r = registry.clone();
        let tag = tokio::spawn(async move { r.acquire_model("tag").await.unwrap() });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!tag.is_finished());
        drop(lease);
        drop(
            tokio::time::timeout(Duration::from_secs(2), tag)
                .await
                .unwrap()
                .unwrap(),
        );
    }

    // Paused clock: the bounds below are on virtual time, so a loaded host
    // can't break them; only waiting on a timer (or forever) can.
    #[tokio::test(start_paused = true)]
    async fn long_resident_engine_is_evicted_without_extra_wait() {
        let (registry, events) = fake_registry().await;
        registry.set_min_residency(Duration::from_millis(100));
        drop(registry.acquire_model("tag").await.unwrap());
        tokio::time::sleep(Duration::from_millis(150)).await;
        let started = Instant::now();
        drop(
            tokio::time::timeout(Duration::from_millis(80), registry.acquire_model("code"))
                .await
                .expect("an engine past its residency window must be evictable immediately")
                .unwrap(),
        );
        assert!(started.elapsed() < Duration::from_millis(80));
        assert_eq!(
            *events.lock().unwrap(),
            ["load tag", "unload tag", "load code"]
        );
    }

    // Paused clock: the bounds below are on virtual time, so a loaded host
    // can't break them; only waiting on a timer (or forever) can.
    #[tokio::test(start_paused = true)]
    async fn co_resident_cohort_survives_interleaved_traffic_under_min_residency() {
        let (registry, events) = fake_registry().await;
        registry.set_min_residency(Duration::from_millis(200));
        registry
            .set_co_resident_models(HashMap::from([
                ("tag".into(), "tag".into()),
                ("code".into(), "code".into()),
            ]))
            .await
            .unwrap();
        for model in ["tag", "code", "tag", "code", "code", "tag"] {
            drop(
                tokio::time::timeout(Duration::from_millis(100), registry.acquire_model(model))
                    .await
                    .expect("cohort members must never wait for each other")
                    .unwrap(),
            );
        }
        assert_eq!(*events.lock().unwrap(), ["load tag", "load code"]);
    }

    #[tokio::test]
    async fn co_residency_requires_one_device() {
        let registry = EngineRegistry::new();
        registry
            .set_engine_resources(HashMap::from([
                ("a".into(), "gpu0".into()),
                ("b".into(), "gpu1".into()),
            ]))
            .await;
        assert!(registry
            .set_co_resident_models(HashMap::from([
                ("a".into(), "a".into()),
                ("b".into(), "b".into())
            ]))
            .await
            .is_err());
        assert!(registry
            .set_co_resident_models(HashMap::from([("missing".into(), "a".into())]))
            .await
            .is_err());
    }

    // Paused clock: the bounds below are on virtual time, so a loaded host
    // can't break them; only waiting on a timer (or forever) can.
    #[tokio::test(start_paused = true)]
    async fn same_model_arrivals_join_active_inference() {
        let (registry, _) = fake_registry().await;
        let held = registry.acquire_model("tag").await.unwrap();
        let started = Instant::now();
        let mut callers = Vec::new();
        for _ in 0..64 {
            let registry = registry.clone();
            callers.push(tokio::spawn(async move {
                let _lease = registry.acquire_model("tag").await.unwrap();
                tokio::time::sleep(Duration::from_millis(200)).await;
            }));
        }
        let result = tokio::time::timeout(Duration::from_secs(2), async {
            for caller in &mut callers {
                caller.await.unwrap();
            }
        })
        .await;
        eprintln!(
            "64 delayed requests with an active same-model lease: {:?}",
            started.elapsed()
        );
        for caller in callers {
            caller.abort();
        }
        drop(held);
        result.expect("same-model requests must overlap the active lease");
    }

    #[tokio::test]
    async fn default_embedding_rejects_swap_and_opt_in_permits_it() {
        let (registry, events) = fake_registry().await;
        let tag = registry.acquire_model("tag").await.unwrap();
        // Busy conflicting engine: reject immediately, without queueing.
        let result = registry.acquire_embedding("code", false, "test").await;
        assert!(matches!(
            result,
            Err(crate::error::Error::EngineNotAvailable(_))
        ));
        drop(tag);
        // Even after inference finishes, its resident weights must stay intact.
        assert!(registry
            .acquire_embedding("code", false, "test")
            .await
            .is_err());
        assert_eq!(*events.lock().unwrap(), ["load tag"]);
        let code = registry
            .acquire_embedding("code", true, "test")
            .await
            .unwrap();
        drop(code);
        let warm = registry
            .acquire_embedding("code", false, "test")
            .await
            .unwrap();
        drop(warm);
        assert_eq!(
            *events.lock().unwrap(),
            ["load tag", "unload tag", "load code"]
        );
    }

    #[tokio::test]
    async fn default_embedding_loads_empty_group_without_quiescing_peers() {
        let (registry, events) = fake_registry().await;
        let code = registry
            .acquire_embedding("code", false, "test")
            .await
            .unwrap();
        drop(code);
        assert_eq!(*events.lock().unwrap(), ["load code"]);
        // A different engine wins after the gateway observed a warm embedder.
        drop(registry.acquire_model("tag").await.unwrap());
        assert!(registry
            .acquire_embedding("code", false, "test")
            .await
            .is_err());
        assert_eq!(
            *events.lock().unwrap(),
            ["load code", "unload code", "load tag"]
        );
        // The rejection must not poison ownership or leave a queue entry.
        drop(
            registry
                .acquire_embedding("code", true, "test")
                .await
                .unwrap(),
        );
        assert_eq!(
            registry.resource_gates.read().await["gpu"]
                .batches
                .lock()
                .unwrap()
                .waiting
                .len(),
            0
        );
    }

    #[tokio::test]
    async fn alternating_engines_drain_finite_batches_before_switching() {
        let (registry, events) = fake_registry().await;
        let first = registry.acquire_model("tag").await.unwrap();
        let mut callers = vec![];
        for (index, model) in ["code", "tag", "code", "tag"].into_iter().enumerate() {
            let registry_copy = registry.clone();
            callers.push(tokio::spawn(async move {
                let lease = registry_copy.acquire_model(model).await.unwrap();
                lease
                    .engine
                    .chat_completion(
                        &lease.engine_model,
                        &serde_json::from_value(serde_json::json!({"messages":[]})).unwrap(),
                    )
                    .await
                    .unwrap();
            }));
            wait_for_queue(&registry, index + 2).await;
        }
        drop(first);
        tokio::time::timeout(Duration::from_secs(2), async {
            for caller in callers {
                caller.await.unwrap();
            }
        })
        .await
        .expect("alternating requests must make progress");
        assert_eq!(
            *events.lock().unwrap(),
            [
                "load tag",
                "unload tag",
                "load code",
                "serve code",
                "serve code",
                "unload code",
                "load tag",
                "serve tag",
                "serve tag",
            ]
        );
    }

    #[tokio::test]
    async fn cancelled_waiters_never_load_or_unload_an_engine() {
        let (registry, events) = fake_registry().await;
        let lease = registry.acquire_model("tag").await.unwrap();
        for model in ["code", "code"] {
            let r = registry.clone();
            let caller = tokio::spawn(async move { r.acquire_model(model).await });
            wait_for_queue(&registry, 2).await;
            caller.abort();
            assert!(matches!(caller.await, Err(error) if error.is_cancelled()));
            wait_for_queue(&registry, 1).await;
        }
        drop(lease);
        drop(registry.acquire_model("tag").await.unwrap());
        assert_eq!(*events.lock().unwrap(), ["load tag"]);
    }

    #[tokio::test]
    async fn cancelled_competitor_reopens_same_model_admission() {
        let (registry, _) = fake_registry().await;
        let held = registry.acquire_model("tag").await.unwrap();
        let r = registry.clone();
        let competitor = tokio::spawn(async move { r.acquire_model("code").await });
        wait_for_queue(&registry, 2).await;
        let r = registry.clone();
        let mut same = tokio::spawn(async move { r.acquire_model("tag").await });
        wait_for_queue(&registry, 3).await;
        assert!(tokio::time::timeout(Duration::from_millis(20), &mut same)
            .await
            .is_err());
        competitor.abort();
        let _ = competitor.await;
        let joined = tokio::time::timeout(Duration::from_secs(1), same)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        drop(joined);
        drop(held);
    }

    #[tokio::test]
    async fn disconnected_http_client_and_expired_deadline_remove_waiters() {
        use simple_server::lifecycle::{Lifecycle, ShutdownOptions};
        use tokio::io::AsyncWriteExt;
        let (registry, events) = fake_registry().await;
        let held = registry.acquire_model("tag").await.unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "runner":{"id":"test", "name":"test"}, "api":{}
        }))
        .unwrap();
        let state = Arc::new(crate::state::AppState::new(config, registry.clone(), None));
        let app = crate::api::chat::router().with_state(state);
        let listener = simple_server::http::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let lifecycle = Lifecycle::new(ShutdownOptions {
            grace_period: Duration::from_secs(1),
        });
        let shutdown = lifecycle.shutdown();
        let server = tokio::spawn(simple_server::web::serve(listener, app, shutdown));
        let mut socket = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = r#"{"model":"code","messages":[]}"#;
        socket.write_all(format!("POST /chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}", body.len(), body).as_bytes()).await.unwrap();
        wait_for_queue(&registry, 2).await;
        drop(socket);
        wait_for_queue(&registry, 1).await;
        let response = reqwest::Client::new()
            .post(format!("http://{addr}/chat/completions"))
            .header(
                "x-simple-ai-deadline",
                (chrono::Utc::now().timestamp_millis() + 50).to_string(),
            )
            .json(&serde_json::json!({"model":"code", "messages":[]}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 504);
        wait_for_queue(&registry, 1).await;
        drop(held);
        drop(registry.acquire_model("tag").await.unwrap());
        assert_eq!(*events.lock().unwrap(), ["load tag"]);
        server.abort();
        let _ = server.await;
    }

    struct SlowEngine {
        kind: &'static str,
        quiesced: Arc<std::sync::atomic::AtomicBool>,
        started: Arc<tokio::sync::Notify>,
        finish: Arc<tokio::sync::Notify>,
        loaded: std::sync::atomic::AtomicBool,
    }
    #[async_trait::async_trait]
    impl InferenceEngine for SlowEngine {
        fn engine_type(&self) -> &'static str {
            self.kind
        }
        async fn quiesce(&self) -> crate::error::Result<()> {
            if self.kind == "failing" {
                return Err(crate::error::Error::EngineNotAvailable(
                    "cannot stop".into(),
                ));
            }
            self.quiesced
                .store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
        async fn health_check(&self) -> crate::error::Result<super::super::EngineHealth> {
            Ok(super::super::EngineHealth {
                is_healthy: true,
                version: None,
                models_loaded: vec![],
            })
        }
        async fn list_models(&self) -> crate::error::Result<Vec<super::super::ModelInfo>> {
            Ok(vec![])
        }
        async fn get_model(
            &self,
            _: &str,
        ) -> crate::error::Result<Option<super::super::ModelInfo>> {
            if self.kind != "slow" {
                return Ok(None);
            }
            Ok(Some(super::super::ModelInfo {
                revision: None,
                id: "model".into(),
                name: "model".into(),
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }))
        }
        async fn load_model(&self, _: &str) -> crate::error::Result<()> {
            if !self.loaded.load(std::sync::atomic::Ordering::SeqCst) {
                self.started.notify_one();
                self.finish.notified().await;
                self.loaded.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            Ok(())
        }
        async fn unload_model(&self, _: &str) -> crate::error::Result<()> {
            Ok(())
        }
        async fn chat_completion(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<simple_ai_common::ChatCompletionResponse> {
            Ok(serde_json::from_value(serde_json::json!({
                "id": "mock", "object": "chat.completion", "created": 0, "model": "model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "served"},
                    "finish_reason": "stop"}]
            }))
            .unwrap())
        }
        async fn chat_completion_stream(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<super::super::ChatCompletionStream> {
            unimplemented!()
        }
    }
    #[tokio::test]
    async fn cancelled_load_retains_resource_until_external_startup_finishes() {
        let registry = Arc::new(EngineRegistry::new());
        let engine = Arc::new(SlowEngine {
            kind: "slow",
            quiesced: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            started: Arc::new(tokio::sync::Notify::new()),
            finish: Arc::new(tokio::sync::Notify::new()),
            loaded: std::sync::atomic::AtomicBool::new(false),
        });
        registry.register(engine.clone()).await;
        registry
            .set_engine_resources(HashMap::from([("slow".into(), "gpu".into())]))
            .await;
        let r = registry.clone();
        let caller = tokio::spawn(async move { r.acquire_model("model").await });
        engine.started.notified().await;
        caller.abort();
        let gate = registry.resource_gates.read().await["gpu"].clone();
        assert!(
            tokio::time::timeout(Duration::from_millis(30), gate.lock.clone().write_owned())
                .await
                .is_err()
        );
        engine.finish.notify_one();
        let _guard = tokio::time::timeout(Duration::from_secs(1), gate.lock.clone().write_owned())
            .await
            .unwrap();
        assert!(engine.loaded.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn same_owner_revalidates_after_backend_crash() {
        let registry = Arc::new(EngineRegistry::new());
        let engine = Arc::new(SlowEngine {
            kind: "slow",
            quiesced: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            started: Arc::new(tokio::sync::Notify::new()),
            finish: Arc::new(tokio::sync::Notify::new()),
            loaded: std::sync::atomic::AtomicBool::new(true),
        });
        registry.register(engine.clone()).await;
        registry
            .set_engine_resources(HashMap::from([("slow".into(), "gpu".into())]))
            .await;
        drop(registry.acquire_model("model").await.unwrap());
        engine
            .loaded
            .store(false, std::sync::atomic::Ordering::SeqCst);
        let r = registry.clone();
        let caller = tokio::spawn(async move { r.acquire_model("model").await });
        tokio::time::timeout(Duration::from_secs(1), engine.started.notified())
            .await
            .expect("shared owner must revalidate backend");
        engine.finish.notify_one();
        let lease = caller.await.unwrap().unwrap();
        assert!(engine.loaded.load(std::sync::atomic::Ordering::SeqCst));
        drop(lease);
    }

    #[tokio::test]
    async fn switching_quiesces_engines_without_healthy_loaded_models() {
        let registry = EngineRegistry::new();
        let quiesced = Arc::new(std::sync::atomic::AtomicBool::new(false));
        for kind in ["slow", "warming"] {
            registry
                .register(Arc::new(SlowEngine {
                    kind,
                    quiesced: quiesced.clone(),
                    started: Arc::new(tokio::sync::Notify::new()),
                    finish: Arc::new(tokio::sync::Notify::new()),
                    loaded: std::sync::atomic::AtomicBool::new(true),
                }))
                .await;
        }
        registry
            .set_engine_resources(HashMap::from([
                ("slow".into(), "gpu".into()),
                ("warming".into(), "gpu".into()),
            ]))
            .await;
        let _lease = registry.acquire_model("model").await.unwrap();
        assert!(quiesced.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn failed_switch_clears_owner_so_next_request_cannot_bypass_cleanup() {
        let registry = EngineRegistry::new();
        registry
            .set_engine_resources(HashMap::from([
                ("slow".into(), "gpu".into()),
                ("failing".into(), "gpu".into()),
            ]))
            .await;
        for kind in ["slow", "failing"] {
            registry
                .register(Arc::new(SlowEngine {
                    kind,
                    quiesced: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    started: Arc::new(tokio::sync::Notify::new()),
                    finish: Arc::new(tokio::sync::Notify::new()),
                    loaded: std::sync::atomic::AtomicBool::new(true),
                }))
                .await;
            if kind == "slow" {
                drop(registry.acquire_model("model").await.unwrap());
            }
        }
        assert!(registry.acquire_model("other").await.is_err());
        let gate = registry.resource_gates.read().await["gpu"].clone();
        assert!(!gate.is_owner("slow\0model"));
        assert!(
            registry.acquire_model("model").await.is_err(),
            "must retry cleanup instead of using stale owner"
        );
    }

    #[tokio::test]
    async fn dead_provider_releases_gpu_for_following_model_request() {
        use crate::config::ClassificationEngineConfig;
        let registry = EngineRegistry::new();
        let config = ClassificationEngineConfig {
            command: vec![
                "sh".into(),
                "-c".into(),
                "echo provider-broken >&2; exit 42".into(),
            ],
            models: serde_json::from_value(serde_json::json!([{"id": "broken"}])).unwrap(),
            startup_timeout_secs: 600,
            ..Default::default()
        };
        let classification = Arc::new(super::super::ClassificationEngine::new(config));
        registry.register(classification.clone()).await;
        registry
            .register(Arc::new(SlowEngine {
                kind: "slow",
                quiesced: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                started: Arc::new(tokio::sync::Notify::new()),
                finish: Arc::new(tokio::sync::Notify::new()),
                loaded: std::sync::atomic::AtomicBool::new(true),
            }))
            .await;
        registry
            .set_engine_resources(HashMap::from([
                ("classification".into(), "gpu".into()),
                ("slow".into(), "gpu".into()),
            ]))
            .await;
        registry
            .configure_routes(HashMap::from([
                (
                    "broken".into(),
                    ModelRouteConfig {
                        engine: "classification".into(),
                        engine_model: "broken".into(),
                        aliases: vec![],
                    },
                ),
                (
                    "model".into(),
                    ModelRouteConfig {
                        engine: "slow".into(),
                        engine_model: "model".into(),
                        aliases: vec![],
                    },
                ),
            ]))
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            let error = match registry.acquire_model("broken").await {
                Err(error) => error,
                Ok(_) => panic!("broken provider must fail"),
            };
            assert!(error.to_string().contains("exit status: 42"), "{error}");
            assert!(error.to_string().contains("provider-broken"), "{error}");
            assert!(classification
                .health_check()
                .await
                .unwrap()
                .models_loaded
                .is_empty());
            // A following request acquires the same GPU and its serving model immediately.
            let lease = registry.acquire_model("model").await.unwrap();
            let request = serde_json::from_value(serde_json::json!({
                "model": "model", "messages": [{"role": "user", "content": "hello"}]
            }))
            .unwrap();
            let response = lease
                .engine
                .chat_completion(&lease.engine_model, &request)
                .await
                .unwrap();
            assert_eq!(response.id, "mock");
        })
        .await
        .expect("failed provider must release GPU without the 600s timeout");
    }

    /// Serves `main` and `variant`, which stands in for `main` while loaded.
    #[derive(Default)]
    struct StandInEngine {
        loaded: std::sync::Mutex<Option<String>>,
        loads: std::sync::Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for StandInEngine {
        fn engine_type(&self) -> &'static str {
            "stand-in"
        }
        async fn health_check(&self) -> crate::error::Result<super::super::EngineHealth> {
            Ok(super::super::EngineHealth {
                is_healthy: true,
                version: None,
                models_loaded: self.loaded.lock().unwrap().iter().cloned().collect(),
            })
        }
        async fn list_models(&self) -> crate::error::Result<Vec<super::super::ModelInfo>> {
            Ok(vec![])
        }
        async fn get_model(
            &self,
            id: &str,
        ) -> crate::error::Result<Option<super::super::ModelInfo>> {
            Ok(Some(super::super::ModelInfo {
                id: id.into(),
                name: id.into(),
                revision: None,
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }))
        }
        async fn serving_model(&self, id: &str) -> String {
            match self.loaded.lock().unwrap().as_deref() {
                Some("variant") if id == "main" => "variant".into(),
                _ => id.into(),
            }
        }
        async fn load_model(&self, id: &str) -> crate::error::Result<()> {
            let mut loaded = self.loaded.lock().unwrap();
            if loaded.as_deref() != Some(id) {
                *loaded = Some(id.into());
                self.loads.lock().unwrap().push(id.into());
            }
            Ok(())
        }
        async fn unload_model(&self, _: &str) -> crate::error::Result<()> {
            *self.loaded.lock().unwrap() = None;
            Ok(())
        }
        async fn chat_completion(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<simple_ai_common::ChatCompletionResponse> {
            unimplemented!()
        }
        async fn chat_completion_stream(
            &self,
            _: &str,
            _: &simple_ai_common::ChatCompletionRequest,
        ) -> crate::error::Result<super::super::ChatCompletionStream> {
            unimplemented!()
        }
    }

    async fn stand_in_registry() -> (Arc<EngineRegistry>, Arc<StandInEngine>) {
        let registry = Arc::new(EngineRegistry::new());
        let engine = Arc::new(StandInEngine::default());
        registry.register(engine.clone()).await;
        registry
            .configure_routes(HashMap::from(["main", "variant"].map(|id| {
                (
                    id.to_string(),
                    ModelRouteConfig {
                        engine: "stand-in".into(),
                        engine_model: id.into(),
                        aliases: vec![],
                    },
                )
            })))
            .await
            .unwrap();
        registry
            .set_engine_resources(HashMap::from([("stand-in".into(), "gpu".into())]))
            .await;
        (registry, engine)
    }

    #[tokio::test]
    async fn a_stand_in_serves_the_main_model_without_a_swap_until_unloaded() {
        let (registry, engine) = stand_in_registry().await;
        registry.set_min_residency(Duration::from_secs(3600));
        let named = registry.acquire_model("variant").await.unwrap();
        // Same owner: joins the held lease instead of waiting out the residency.
        let main = tokio::time::timeout(Duration::from_secs(5), registry.acquire_model("main"))
            .await
            .expect("a stand-in must not count as a swap")
            .unwrap();
        assert_eq!(main.engine_model, "variant");
        drop((named, main));

        registry.set_min_residency(Duration::ZERO);
        engine.unload_model("variant").await.unwrap();
        let main = registry.acquire_model("main").await.unwrap();
        assert_eq!(main.engine_model, "main");
        assert_eq!(*engine.loads.lock().unwrap(), ["variant", "main"]);
    }

    #[tokio::test]
    async fn an_exact_request_replaces_the_stand_in() {
        let (registry, engine) = stand_in_registry().await;
        drop(registry.acquire_model("variant").await.unwrap());
        let exact = registry.acquire_exact_model("main").await.unwrap();
        assert_eq!(exact.engine_model, "main");
        assert_eq!(*engine.loads.lock().unwrap(), ["variant", "main"]);
    }

    #[tokio::test]
    async fn a_request_queued_behind_a_stand_in_that_stopped_gets_the_main_model() {
        let (registry, engine) = stand_in_registry().await;
        let held = registry.acquire_model("variant").await.unwrap();
        // Wants the exact main model, so it queues for a swap.
        let exact = tokio::spawn({
            let registry = registry.clone();
            async move { drop(registry.acquire_exact_model("main").await.unwrap()) }
        });
        wait_for_queue(&registry, 1).await;
        let main = tokio::spawn({
            let registry = registry.clone();
            async move {
                registry
                    .acquire_model("main")
                    .await
                    .unwrap()
                    .engine_model
                    .clone()
            }
        });
        tokio::task::yield_now().await;
        drop(held);
        exact.await.unwrap();
        let served = main.await.unwrap();
        let loads = engine.loads.lock().unwrap().clone();
        assert_eq!(Some(&served), loads.last());
        assert_eq!(loads, ["variant", "main"], "the stand-in must not reload");
    }

    fn route(engine_model: &str, aliases: &[&str]) -> ModelRouteConfig {
        ModelRouteConfig {
            engine: "vllm".to_string(),
            engine_model: engine_model.to_string(),
            aliases: aliases.iter().map(|alias| (*alias).to_string()).collect(),
        }
    }

    #[tokio::test]
    async fn gateway_routes_are_advertised_as_single_hop_local_aliases() {
        let registry = EngineRegistry::new();
        registry
            .configure_routes(HashMap::from([(
                "qwen3.8-27b".to_string(),
                route("qwen38-fast", &["qwen3.8-27b-uncensored"]),
            )]))
            .await
            .unwrap();

        let aliases = registry.gateway_model_aliases().await;
        assert_eq!(aliases["qwen3.8-27b"], "qwen38-fast");
        assert_eq!(aliases["qwen3.8-27b-uncensored"], "qwen38-fast");
    }

    #[tokio::test]
    async fn duplicate_route_aliases_are_rejected() {
        let registry = EngineRegistry::new();
        let error = registry
            .configure_routes(HashMap::from([
                ("first".to_string(), route("local-a", &["duplicate"])),
                ("second".to_string(), route("local-b", &["duplicate"])),
            ]))
            .await
            .unwrap_err();

        assert!(error.contains("duplicate model route alias"));
    }

    // Paused clock: the bounds below are on virtual time, so a loaded host
    // can't break them; only waiting on a timer (or forever) can.
    #[tokio::test(start_paused = true)]
    async fn resource_gate_shares_same_model_and_blocks_switches() {
        let gate = Arc::new(ResourceGate::new());
        let first = match gate.acquire("llama_cpp\0gemma").await {
            ResourceAccess::Exclusive(guard) => {
                gate.set_owner("llama_cpp\0gemma".to_string());
                OwnedRwLockWriteGuard::downgrade(guard)
            }
            ResourceAccess::Shared(_) => panic!("first owner must acquire exclusively"),
        };

        let second =
            match tokio::time::timeout(Duration::from_millis(50), gate.acquire("llama_cpp\0gemma"))
                .await
                .expect("same-model lease should not block")
            {
                ResourceAccess::Shared(guard) => guard,
                ResourceAccess::Exclusive(_) => panic!("same owner must share the resource"),
            };

        let switching_gate = gate.clone();
        let mut switch = tokio::spawn(async move { switching_gate.acquire("vllm\0qwen").await });
        assert!(
            tokio::time::timeout(Duration::from_millis(25), &mut switch)
                .await
                .is_err(),
            "different model must wait for active shared leases"
        );

        drop(first);
        drop(second);
        assert!(matches!(
            tokio::time::timeout(Duration::from_millis(100), switch)
                .await
                .expect("switch should proceed after leases drain")
                .expect("switch task should succeed"),
            ResourceAccess::Exclusive(_)
        ));
    }
}
