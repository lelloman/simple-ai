//! Runner registry for tracking connected inference runners.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Serialize;
use tokio::sync::{broadcast, mpsc, RwLock};

use simple_ai_common::{
    Capability, CommandResponse, EngineStatus, GatewayMessage, OcrMode, OcrProviderInfo,
    ReasoningCapabilities, RunnerMetrics, RunnerStatus,
};

use crate::runner_state::RunnerState;

/// How long to keep watching a non-enabled runner after its models are gone,
/// to catch a load that was already in flight when the state changed.
const STATE_ENFORCEMENT_SETTLE: std::time::Duration = std::time::Duration::from_secs(90);

/// Whether a status report carries metric changes the admin UI displays.
fn metrics_changed(old: Option<&RunnerMetrics>, new: Option<&RunnerMetrics>) -> bool {
    match (old, new) {
        (None, None) => false,
        (Some(old), Some(new)) => {
            old.gpu_memory_used != new.gpu_memory_used
                || old.gpu_memory_total != new.gpu_memory_total
                || old.memory_used != new.memory_used
                || old.cpu_usage_percent != new.cpu_usage_percent
        }
        _ => true,
    }
}

/// Event emitted when runner state changes.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunnerEvent {
    /// A runner has connected to the gateway.
    Connected {
        runner_id: String,
        name: String,
        machine_type: Option<String>,
        health: String,
        state: RunnerState,
        loaded_models: Vec<String>,
        available_models: Vec<String>,
        metrics: Option<RunnerMetrics>,
    },
    /// A runner has disconnected from the gateway.
    Disconnected { runner_id: String },
    /// A runner's status has changed (health, metrics or loaded models).
    StatusChanged {
        runner_id: String,
        health: String,
        state: RunnerState,
        loaded_models: Vec<String>,
        available_models: Vec<String>,
        metrics: Option<RunnerMetrics>,
    },
    /// An administrator changed the runner's dispatch state.
    StateChanged {
        runner_id: String,
        state: RunnerState,
    },
    /// A runner completed a gateway command such as load/unload model.
    CommandCompleted {
        runner_id: String,
        request_id: String,
        success: bool,
        error: Option<String>,
    },
}

/// Information about a connected runner.
#[derive(Debug, Clone)]
pub struct ConnectedRunner {
    /// Unique runner identifier.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Machine type for routing decisions.
    pub machine_type: Option<String>,
    /// Current status.
    pub status: RunnerStatus,
    /// When the runner connected.
    pub connected_at: DateTime<Utc>,
    /// Last heartbeat received.
    pub last_heartbeat: DateTime<Utc>,
    /// HTTP base URL for proxying requests (e.g., "http://192.168.1.102:8080").
    pub http_base_url: Option<String>,
    /// Channel to send messages to this runner.
    pub tx: mpsc::Sender<GatewayMessage>,
    /// MAC address for Wake-on-LAN (format: AA:BB:CC:DD:EE:FF).
    pub mac_address: Option<String>,
    /// Model aliases: maps canonical names to local engine names.
    pub model_aliases: HashMap<String, String>,
    /// Number of active requests currently being processed by this runner.
    pub active_requests: Arc<AtomicUsize>,
    /// Active requests per local model name (lowercase), for pressure tracking.
    pub model_requests: Arc<std::sync::Mutex<HashMap<String, usize>>>,
    /// Unique incarnation of this runner connection.
    pub generation: u64,
    /// Persisted administrative state for this runner.
    pub state: RunnerState,
}

/// Non-cloneable ownership token for one active runner request.
#[derive(Debug)]
pub struct CapacityReservation {
    runner_id: String,
    active_requests: Arc<AtomicUsize>,
    model: String,
    model_requests: Arc<std::sync::Mutex<HashMap<String, usize>>>,
}

impl Drop for CapacityReservation {
    fn drop(&mut self) {
        {
            let mut models = self
                .model_requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(count) = models.get_mut(&self.model) {
                *count -= 1;
                if *count == 0 {
                    models.remove(&self.model);
                }
            }
        }
        if self
            .active_requests
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |count| {
                count.checked_sub(1)
            })
            .is_err()
        {
            tracing::error!(
                "Capacity reservation underflow for runner {}",
                self.runner_id
            );
            debug_assert!(false, "capacity reservation underflow");
        }
    }
}

impl ConnectedRunner {
    pub fn model_revision(&self, model: &str) -> Option<String> {
        let local = self.resolve_model_alias(model);
        self.status
            .engines
            .iter()
            .flat_map(|e| &e.available_models)
            .find(|m| self.resolve_model_alias(&m.id).eq_ignore_ascii_case(&local))
            .and_then(|m| m.revision.clone())
    }

    /// Check if the runner is healthy and operational.
    pub fn is_operational(&self) -> bool {
        self.status.health.is_operational()
    }

    /// Whether new requests may be dispatched to this runner.
    pub fn is_dispatchable(&self) -> bool {
        self.state == RunnerState::Enabled && self.is_operational()
    }

    pub fn prompt_cache_accepts_key(&self, resolved_model: &str) -> bool {
        self.status.engines.iter().any(|engine| {
            let matches_model = engine
                .loaded_models
                .iter()
                .any(|model| self.same_model(model, resolved_model))
                || engine
                    .available_models
                    .iter()
                    .any(|model| self.same_model(&model.id, resolved_model));
            matches_model
                && engine
                    .prompt_cache
                    .as_ref()
                    .is_some_and(|capabilities| capabilities.accepts_cache_key)
        })
    }

    pub fn batch_size_for_model(&self, resolved_model: &str) -> u32 {
        let mut matching: Vec<u32> = self
            .status
            .engines
            .iter()
            .filter(|engine| {
                engine
                    .loaded_models
                    .iter()
                    .any(|model| self.same_model(model, resolved_model))
            })
            .map(|engine| engine.batch_size.max(1))
            .collect();
        if matching.is_empty() {
            matching = self
                .status
                .engines
                .iter()
                .filter(|engine| {
                    engine
                        .available_models
                        .iter()
                        .any(|model| self.same_model(&model.id, resolved_model))
                })
                .map(|engine| engine.batch_size.max(1))
                .collect();
        }
        matching.into_iter().min().unwrap_or(1)
    }

    /// Key under which requests for `model` are counted in `model_requests`.
    pub fn model_request_key(&self, model: &str) -> String {
        self.resolve_model_alias(model).to_lowercase()
    }

    /// Capacity of a resident model is independent of other resident engines.
    /// Cold models retain runner-wide accounting until residency is known.
    pub fn active_requests_for_capacity(&self, model: &str) -> usize {
        let total = self.active_requests.load(Ordering::SeqCst);
        if !self.has_model_or_alias(model) {
            return total;
        }
        let key = self.model_request_key(model);
        let independent: usize = self
            .active_requests_by_model()
            .iter()
            .filter(|(other, _)| *other != &key && self.has_model_or_alias(other))
            .map(|(_, count)| count)
            .sum();
        total.saturating_sub(independent)
    }

    /// Snapshot of active requests per local model name.
    pub fn active_requests_by_model(&self) -> HashMap<String, usize> {
        self.model_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Get list of loaded models across all engines.
    pub fn loaded_models(&self) -> Vec<String> {
        self.status
            .engines
            .iter()
            .flat_map(|e| e.loaded_models.clone())
            .collect()
    }

    /// Get list of available models across all engines.
    pub fn available_models(&self) -> Vec<String> {
        self.status
            .engines
            .iter()
            .flat_map(|e| e.available_models.iter().map(|m| m.id.clone()))
            .collect()
    }

    /// Check if a specific model is loaded.
    pub fn has_model(&self, model_id: &str) -> bool {
        self.status
            .engines
            .iter()
            .any(|e| e.loaded_models.iter().any(|m| m == model_id))
    }

    /// Resolve a canonical model name to the local engine name.
    /// Returns the local name if an alias exists, otherwise returns the original name.
    pub fn resolve_model_alias(&self, canonical: &str) -> String {
        self.model_aliases
            .get(canonical)
            .cloned()
            .unwrap_or_else(|| canonical.to_string())
    }

    /// Normalize both sides: older runners may advertise another alias for
    /// the same local model. The wire name is not a unique model identity.
    fn same_model(&self, advertised: &str, requested: &str) -> bool {
        self.resolve_model_alias(advertised)
            .eq_ignore_ascii_case(&self.resolve_model_alias(requested))
    }

    pub fn has_model_or_alias(&self, model_id: &str) -> bool {
        self.loaded_models()
            .iter()
            .any(|m| self.same_model(m, model_id))
    }

    pub fn has_available_model_or_alias(&self, model_id: &str) -> bool {
        self.available_models()
            .iter()
            .any(|m| self.same_model(m, model_id))
    }

    /// Whether loading `model_id` requires evicting a model from another engine
    /// that owns the same exclusive hardware resource.
    pub fn has_resource_conflict_for_model(&self, model_id: &str) -> bool {
        let target_engines: Vec<&EngineStatus> = self
            .status
            .engines
            .iter()
            .filter(|engine| {
                engine
                    .available_models
                    .iter()
                    .any(|model| self.same_model(&model.id, model_id))
            })
            .collect();

        !target_engines.is_empty()
            && target_engines.iter().all(|target| {
                target.resource_group.as_ref().is_some_and(|resource| {
                    self.status.engines.iter().any(|engine| {
                        engine.engine_type != target.engine_type
                            && engine.resource_group.as_ref() == Some(resource)
                            && !engine.loaded_models.is_empty()
                    })
                })
            })
    }

    /// Conservative cold admission, including a different model in the target
    /// engine itself. Missing resource metadata is not proof of independence.
    pub fn can_load_without_eviction(&self, model: &str) -> bool {
        self.status.engines.iter().any(|target| {
            target
                .available_models
                .iter()
                .any(|m| self.same_model(&m.id, model))
                && target.resource_group.as_ref().is_some_and(|group| {
                    self.status.engines.iter().all(|engine| {
                        if engine.engine_type == target.engine_type {
                            engine
                                .loaded_models
                                .iter()
                                .all(|loaded| self.same_model(loaded, model))
                        } else {
                            engine.resource_group.as_ref() != Some(group)
                                || engine.loaded_models.is_empty()
                        }
                    })
                })
        })
    }

    /// Check if a logical runner capability is currently ready.
    pub fn has_ready_capability(&self, capability: Capability) -> bool {
        self.status
            .capabilities
            .iter()
            .any(|c| c.capability == capability && c.status.is_ready())
    }

    /// Check if the runner has OCR ready and supports the requested mode.
    pub fn has_ocr_mode(&self, mode: OcrMode) -> bool {
        self.status.capabilities.iter().any(|c| {
            if c.capability != Capability::Ocr || !c.status.is_ready() {
                return false;
            }
            let Some(metadata) = &c.metadata else {
                return true;
            };
            serde_json::from_value::<OcrProviderInfo>(metadata.clone())
                .map(|info| info.modes.contains(&mode))
                .unwrap_or(false)
        })
    }
}

/// Registry of connected inference runners.
pub struct RunnerRegistry {
    runners: RwLock<HashMap<String, ConnectedRunner>>,
    /// Persisted administrative state, including runners that are offline.
    states: RwLock<HashMap<String, RunnerState>>,
    /// Runner IDs with a background state-enforcement task in flight.
    state_enforcement: tokio::sync::Mutex<std::collections::HashSet<String>>,
    /// Broadcast channel for runner events (connect, disconnect, status changes).
    event_tx: broadcast::Sender<RunnerEvent>,
    next_generation: AtomicU64,
}

impl Default for RunnerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for RunnerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnerRegistry")
            .field("runners", &"<RwLock<...>>")
            .field("states", &"<RwLock<...>>")
            .field("event_tx", &"<broadcast::Sender>")
            .finish()
    }
}

impl RunnerRegistry {
    /// Create a new empty registry.
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(64);
        Self {
            runners: RwLock::new(HashMap::new()),
            states: RwLock::new(HashMap::new()),
            state_enforcement: Default::default(),
            event_tx: tx,
            next_generation: AtomicU64::new(1),
        }
    }

    /// Load a persisted state before the gateway starts serving.
    pub async fn install_state(&self, id: impl Into<String>, state: RunnerState) {
        self.states.write().await.insert(id.into(), state);
    }

    /// Current state for a runner. Unknown runners are enabled by default.
    pub async fn state_of(&self, id: &str) -> RunnerState {
        self.states
            .read()
            .await
            .get(id)
            .copied()
            .unwrap_or_default()
    }

    /// Snapshot of all known runner states.
    pub async fn states(&self) -> HashMap<String, RunnerState> {
        self.states.read().await.clone()
    }

    /// Change a runner's state, updating a live connection and notifying admin
    /// clients. Returns whether the runner was connected.
    pub async fn set_state(&self, id: &str, state: RunnerState) -> bool {
        self.states.write().await.insert(id.to_string(), state);
        let connected = {
            let mut runners = self.runners.write().await;
            match runners.get_mut(id) {
                Some(runner) => {
                    runner.state = state;
                    true
                }
                None => false,
            }
        };
        let _ = self.event_tx.send(RunnerEvent::StateChanged {
            runner_id: id.to_string(),
            state,
        });
        connected
    }

    /// Unload models from a runner that must not keep them loaded. The runner
    /// is watched until its models are gone, it is enabled again, or it
    /// disconnects. At most one task runs per runner.
    pub fn enforce_runner_state(self: &Arc<Self>, runner_id: &str) {
        let registry = self.clone();
        let runner_id = runner_id.to_string();
        tokio::spawn(async move {
            if !registry
                .state_enforcement
                .lock()
                .await
                .insert(runner_id.clone())
            {
                return;
            }
            let mut last_unload: HashMap<String, tokio::time::Instant> = HashMap::new();
            // A model load may already be in flight when the state changes. It
            // can take a while before the model shows up as loaded, so do not
            // stop watching just because the runner is momentarily empty.
            let mut empty_since: Option<tokio::time::Instant> = None;
            loop {
                if registry.state_of(&runner_id).await == RunnerState::Enabled {
                    break;
                }
                let Some(runner) = registry.get(&runner_id).await else {
                    break;
                };
                let loaded = runner.loaded_models();
                if loaded.is_empty() {
                    let since = *empty_since.get_or_insert_with(tokio::time::Instant::now);
                    if since.elapsed() >= STATE_ENFORCEMENT_SETTLE {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    continue;
                }
                empty_since = None;
                if runner.active_requests.load(Ordering::SeqCst) == 0 {
                    for model in loaded {
                        let should_send = last_unload.get(&model).is_none_or(|sent| {
                            sent.elapsed() >= std::time::Duration::from_secs(30)
                        });
                        if !should_send {
                            continue;
                        }
                        let request_id = format!(
                            "state-unload-{}-{}",
                            runner_id,
                            uuid::Uuid::new_v4().simple()
                        );
                        match runner
                            .tx
                            .send(GatewayMessage::UnloadModel {
                                model_id: model.clone(),
                                request_id,
                            })
                            .await
                        {
                            Ok(()) => {
                                tracing::info!(
                                    runner = %runner_id,
                                    model = %model,
                                    "Unloading model from non-enabled runner"
                                );
                                last_unload.insert(model, tokio::time::Instant::now());
                            }
                            Err(error) => {
                                tracing::warn!(
                                    runner = %runner_id,
                                    model = %model,
                                    %error,
                                    "Could not send unload command to non-enabled runner"
                                );
                                break;
                            }
                        }
                    }
                }
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
            }
            // This task follows the runner ID across reconnects; socket cleanup
            // must not remove its marker or allow a second task to start.
            registry.state_enforcement.lock().await.remove(&runner_id);
        });
    }

    /// Subscribe to runner events (connect, disconnect, status changes).
    /// Returns a receiver that will receive RunnerEvent when runner state changes.
    pub fn subscribe_events(&self) -> broadcast::Receiver<RunnerEvent> {
        self.event_tx.subscribe()
    }

    /// Register a new runner and return its unique connection generation.
    #[allow(clippy::too_many_arguments)]
    pub async fn register(
        &self,
        id: String,
        name: String,
        machine_type: Option<String>,
        status: RunnerStatus,
        http_base_url: Option<String>,
        tx: mpsc::Sender<GatewayMessage>,
        mac_address: Option<String>,
    ) -> u64 {
        let now = Utc::now();
        let health = format!("{:?}", status.health);
        let loaded_models: Vec<String> = status
            .engines
            .iter()
            .flat_map(|e| e.loaded_models.clone())
            .collect();
        let available_models: Vec<String> = status
            .engines
            .iter()
            .flat_map(|e| e.available_models.iter().map(|m| m.id.clone()))
            .collect();
        let model_aliases = status.model_aliases.clone();
        let runner_state = self.state_of(&id).await;
        let metrics = status.metrics.clone();

        let generation = self.next_generation.fetch_add(1, Ordering::Relaxed);
        let runner = ConnectedRunner {
            id: id.clone(),
            name: name.clone(),
            machine_type: machine_type.clone(),
            status,
            connected_at: now,
            last_heartbeat: now,
            http_base_url,
            tx,
            mac_address,
            model_aliases,
            active_requests: Arc::new(AtomicUsize::new(0)),
            model_requests: Default::default(),
            generation,
            state: runner_state,
        };
        self.runners.write().await.insert(id.clone(), runner);

        // Notify subscribers that a runner connected
        // Ignore send errors (no active subscribers)
        let _ = self.event_tx.send(RunnerEvent::Connected {
            runner_id: id,
            name,
            machine_type,
            health,
            state: runner_state,
            loaded_models,
            available_models,
            metrics,
        });
        generation
    }

    /// Remove only the connection that owns this generation.
    pub async fn unregister_connection(
        &self,
        id: &str,
        generation: u64,
    ) -> Option<ConnectedRunner> {
        let mut runners = self.runners.write().await;
        if runners.get(id)?.generation != generation {
            return None;
        }
        let removed = runners.remove(id);
        if removed.is_some() {
            // Notify subscribers that a runner disconnected
            let _ = self.event_tx.send(RunnerEvent::Disconnected {
                runner_id: id.to_string(),
            });
        }
        removed
    }

    /// Update status only for the owning connection. False requires reconnecting.
    pub async fn update_connection_status(
        &self,
        id: &str,
        generation: u64,
        status: RunnerStatus,
    ) -> bool {
        let mut runners = self.runners.write().await;
        if let Some(runner) = runners.get_mut(id) {
            if runner.generation != generation {
                return false;
            }
            // Check if health, loaded_models, or available_models changed
            let old_health = format!("{:?}", runner.status.health);
            let new_health = format!("{:?}", status.health);
            let old_models: Vec<String> = runner.loaded_models();
            let new_models: Vec<String> = status
                .engines
                .iter()
                .flat_map(|e| e.loaded_models.clone())
                .collect();
            let old_available: Vec<String> = runner.available_models();
            let new_available_models: Vec<String> = status
                .engines
                .iter()
                .flat_map(|e| e.available_models.iter().map(|m| m.id.clone()))
                .collect();
            let metrics_did_change =
                metrics_changed(runner.status.metrics.as_ref(), status.metrics.as_ref());

            let changed = old_health != new_health
                || old_models != new_models
                || old_available != new_available_models
                || metrics_did_change;

            // Update model aliases from status
            runner.model_aliases = status.model_aliases.clone();
            let metrics = status.metrics.clone();
            let state = runner.state;
            runner.status = status;
            runner.last_heartbeat = Utc::now();

            if changed {
                // Notify subscribers of the status change
                let _ = self.event_tx.send(RunnerEvent::StatusChanged {
                    runner_id: id.to_string(),
                    health: new_health,
                    state,
                    loaded_models: new_models,
                    available_models: new_available_models,
                    metrics,
                });
            }
            return true;
        }
        false
    }

    /// Test helpers for callers that operate on the current registry snapshot.
    #[cfg(test)]
    pub async fn unregister(&self, id: &str) -> Option<ConnectedRunner> {
        let generation = self.get(id).await?.generation;
        self.unregister_connection(id, generation).await
    }

    #[cfg(test)]
    pub async fn update_status(&self, id: &str, status: RunnerStatus) {
        if let Some(runner) = self.get(id).await {
            self.update_connection_status(id, runner.generation, status)
                .await;
        }
    }

    /// Broadcast a command completion event from a runner.
    pub fn emit_command_response(&self, runner_id: &str, response: &CommandResponse) {
        let _ = self.event_tx.send(RunnerEvent::CommandCompleted {
            runner_id: runner_id.to_string(),
            request_id: response.request_id.clone(),
            success: response.success,
            error: response.error.clone(),
        });
    }

    /// Get a runner by ID.
    pub async fn get(&self, id: &str) -> Option<ConnectedRunner> {
        self.runners.read().await.get(id).cloned()
    }

    /// Reserve one active-request slot on a runner only if it is still the
    /// same connection and still enabled. The state is checked and the slot is
    /// taken under the same registry lock, so a concurrent disable cannot be
    /// overtaken by a request that was planned earlier.
    pub async fn reserve_if_dispatchable(
        &self,
        runner_id: &str,
        generation: u64,
        model: Option<&str>,
        require_loaded: bool,
    ) -> Option<(ConnectedRunner, CapacityReservation)> {
        let runners = self.runners.read().await;
        let runner = runners.get(runner_id)?;
        if runner.generation != generation || !runner.is_dispatchable() {
            return None;
        }
        if let Some(model) = model {
            let has_model = if require_loaded {
                runner.has_model_or_alias(model)
            } else {
                runner.has_model_or_alias(model) || runner.has_available_model_or_alias(model)
            };
            if !has_model {
                return None;
            }
        }
        let reservation = self.reserve(runner, model.unwrap_or("ocr"));
        Some((runner.clone(), reservation))
    }

    /// Send a load command only while the runner is still enabled.
    pub(crate) async fn send_load_if_dispatchable(
        &self,
        runner_id: &str,
        generation: u64,
        model: &str,
        message: GatewayMessage,
    ) -> Result<ConnectedRunner, ()> {
        self.send_if_dispatchable(runner_id, generation, Some(model), message)
            .await
    }

    /// Send a command only while the runner is still the same connection and
    /// enabled. When `available_model` is set, the runner must still advertise
    /// that model.
    ///
    /// Channel capacity is waited for *before* taking the registry read lock.
    /// The runner's WebSocket loop is both the consumer of this channel and
    /// the caller that applies status updates under the registry write lock,
    /// so awaiting `send` while holding the read lock would deadlock on a full
    /// queue: the loop could not receive before updating status. Once capacity
    /// is reserved, the state is re-checked and the message is sent
    /// synchronously through the permit.
    pub(crate) async fn send_if_dispatchable(
        &self,
        runner_id: &str,
        generation: u64,
        available_model: Option<&str>,
        message: GatewayMessage,
    ) -> Result<ConnectedRunner, ()> {
        let is_dispatchable = |runner: &ConnectedRunner| {
            runner.generation == generation
                && runner.is_dispatchable()
                && available_model.is_none_or(|model| runner.has_available_model_or_alias(model))
        };
        let tx = {
            let runners = self.runners.read().await;
            let runner = runners.get(runner_id).ok_or(())?;
            if !is_dispatchable(runner) {
                return Err(());
            }
            runner.tx.clone()
        };
        let permit = tx.reserve().await.map_err(|_| ())?;
        // A state change or reconnect may have happened while waiting for
        // queue capacity, so validate again under the registry lock.
        let runners = self.runners.read().await;
        let runner = runners.get(runner_id).ok_or(())?;
        if !is_dispatchable(runner) {
            return Err(());
        }
        permit.send(message);
        Ok(runner.clone())
    }

    /// Reserve one active-request slot for `model` on an already validated runner instance.
    /// The slot is released when the reservation is dropped.
    pub fn reserve(&self, runner: &ConnectedRunner, model: &str) -> CapacityReservation {
        let model = runner.model_request_key(model);
        *runner
            .model_requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(model.clone())
            .or_default() += 1;
        let previous = runner.active_requests.fetch_add(1, Ordering::SeqCst);
        tracing::debug!(
            "Runner {} active requests: {} -> {}",
            runner.id,
            previous,
            previous + 1
        );
        CapacityReservation {
            runner_id: runner.id.clone(),
            active_requests: runner.active_requests.clone(),
            model,
            model_requests: runner.model_requests.clone(),
        }
    }

    /// Increment the active request count for a runner.
    /// Call this before proxying a request to the runner.
    pub async fn increment_requests(&self, runner_id: &str) {
        if let Some(runner) = self.runners.read().await.get(runner_id) {
            let prev = runner.active_requests.fetch_add(1, Ordering::SeqCst);
            tracing::debug!(
                "Runner {} active requests: {} -> {}",
                runner_id,
                prev,
                prev + 1
            );
        }
    }

    /// Decrement the active request count for a runner.
    /// Call this after receiving a response from the runner.
    pub async fn decrement_requests(&self, runner_id: &str) {
        if let Some(runner) = self.runners.read().await.get(runner_id) {
            let prev = runner.active_requests.fetch_sub(1, Ordering::SeqCst);
            tracing::debug!(
                "Runner {} active requests: {} -> {}",
                runner_id,
                prev,
                prev.saturating_sub(1)
            );
        }
    }

    /// Get the current active request count for a runner.
    pub async fn get_active_requests(&self, runner_id: &str) -> usize {
        self.runners
            .read()
            .await
            .get(runner_id)
            .map(|r| r.active_requests.load(Ordering::SeqCst))
            .unwrap_or(0)
    }

    /// Get all connected runners.
    pub async fn all(&self) -> Vec<ConnectedRunner> {
        self.runners.read().await.values().cloned().collect()
    }

    /// Get all dispatchable runners (healthy or degraded, and enabled).
    pub async fn operational(&self) -> Vec<ConnectedRunner> {
        self.runners
            .read()
            .await
            .values()
            .filter(|r| r.is_dispatchable())
            .cloned()
            .collect()
    }

    /// Get runners that have a specific model loaded (or an alias for it).
    pub async fn with_model(&self, model_id: &str) -> Vec<ConnectedRunner> {
        self.runners
            .read()
            .await
            .values()
            .filter(|r| r.is_dispatchable() && r.has_model_or_alias(model_id))
            .cloned()
            .collect()
    }

    /// Get runners that can serve a specific model, whether or not it is currently loaded.
    pub async fn with_available_model(&self, model_id: &str) -> Vec<ConnectedRunner> {
        self.runners
            .read()
            .await
            .values()
            .filter(|r| r.is_dispatchable() && r.has_available_model_or_alias(model_id))
            .cloned()
            .collect()
    }

    /// Get all unique models available across all runners.
    pub async fn all_models(&self) -> Vec<ModelInfo> {
        let runners = self.runners.read().await;
        let mut models: HashMap<String, ModelInfo> = HashMap::new();

        for runner in runners.values() {
            if !runner.is_dispatchable() {
                continue;
            }

            // Collect all loaded model IDs for this runner
            let loaded_ids: std::collections::HashSet<String> =
                runner.loaded_models().into_iter().collect();

            // Get all available models from each engine
            for engine in &runner.status.engines {
                for available_model in &engine.available_models {
                    let model_id = &available_model.id;
                    let is_loaded = loaded_ids.contains(model_id);
                    let already_present = models.contains_key(model_id);

                    let entry = models.entry(model_id.clone()).or_insert_with(|| ModelInfo {
                        id: model_id.clone(),
                        name: available_model.name.clone(),
                        size_bytes: available_model.size_bytes,
                        parameter_count: available_model.parameter_count,
                        context_length: available_model.context_length,
                        quantization: available_model.quantization.clone(),
                        modified_at: available_model.modified_at.clone(),
                        reasoning: available_model.reasoning.clone(),
                        loaded: false,
                        runners: vec![],
                        available_on: vec![],
                    });

                    if already_present {
                        entry.reasoning = intersect_reasoning_capabilities(
                            entry.reasoning.take(),
                            available_model.reasoning.clone(),
                        );
                    }

                    // Track which runners have this model available
                    if !entry.available_on.contains(&runner.id) {
                        entry.available_on.push(runner.id.clone());
                    }

                    if is_loaded && !entry.runners.contains(&runner.id) {
                        entry.runners.push(runner.id.clone());
                    }

                    // Update loaded status if any runner has it loaded
                    if is_loaded {
                        entry.loaded = true;
                    }
                }
            }
        }

        models.into_values().collect()
    }

    /// Count connected runners.
    pub async fn count(&self) -> usize {
        self.runners.read().await.len()
    }

    /// Remove stale runners (no heartbeat within timeout).
    pub async fn remove_stale(&self, timeout_secs: i64) -> Vec<String> {
        let now = Utc::now();
        let mut removed = vec![];
        let mut runners = self.runners.write().await;

        runners.retain(|id, runner| {
            let age = (now - runner.last_heartbeat).num_seconds();
            if age > timeout_secs {
                tracing::warn!("Removing stale runner {} (no heartbeat for {}s)", id, age);
                removed.push(id.clone());
                false
            } else {
                true
            }
        });

        // Drop the lock before sending events to avoid holding it during broadcast
        drop(runners);

        // Notify subscribers of disconnections
        for id in &removed {
            let _ = self.event_tx.send(RunnerEvent::Disconnected {
                runner_id: id.clone(),
            });
        }

        removed
    }
}

/// Information about a model available in the fleet.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    /// Model identifier.
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// Model size in bytes (if known).
    pub size_bytes: Option<u64>,
    /// Parameter count (if known).
    pub parameter_count: Option<u64>,
    /// Maximum context length.
    pub context_length: Option<u32>,
    /// Quantization type (e.g., "Q4_K_M").
    pub quantization: Option<String>,
    /// When the model was last modified.
    pub modified_at: Option<String>,
    /// Controls supported consistently by every runner advertising this model.
    pub reasoning: Option<ReasoningCapabilities>,
    /// Whether this model is currently loaded on any runner.
    pub loaded: bool,
    /// Runner IDs that have this model loaded (in GPU memory).
    pub runners: Vec<String>,
    /// Runner IDs that have this model available (on disk).
    pub available_on: Vec<String>,
}

fn intersect_reasoning_capabilities(
    left: Option<ReasoningCapabilities>,
    right: Option<ReasoningCapabilities>,
) -> Option<ReasoningCapabilities> {
    let (left, right) = (left?, right?);
    let supported_efforts = left
        .supported_efforts
        .into_iter()
        .filter(|effort| right.supported_efforts.contains(effort))
        .collect::<Vec<_>>();
    let supports_thinking_budget = left.supports_thinking_budget && right.supports_thinking_budget;
    let default_effort = (left.default_effort == right.default_effort)
        .then_some(left.default_effort)
        .flatten()
        .filter(|effort| supported_efforts.contains(effort));
    let default_thinking_budget_tokens = (left.default_thinking_budget_tokens
        == right.default_thinking_budget_tokens)
        .then_some(left.default_thinking_budget_tokens)
        .flatten();

    if supported_efforts.is_empty() && !supports_thinking_budget {
        None
    } else {
        Some(ReasoningCapabilities {
            supported_efforts,
            supports_thinking_budget,
            default_effort,
            default_thinking_budget_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use simple_ai_common::{
        EngineStatus, ModelInfo as ProtocolModelInfo, ReasoningEffort, RunnerHealth,
    };

    #[test]
    fn reasoning_capabilities_are_intersected_across_runners() {
        let left = ReasoningCapabilities {
            supported_efforts: vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::Xhigh,
            ],
            supports_thinking_budget: true,
            default_effort: Some(ReasoningEffort::Xhigh),
            default_thinking_budget_tokens: None,
        };
        let right = ReasoningCapabilities {
            supported_efforts: vec![ReasoningEffort::Low, ReasoningEffort::Medium],
            supports_thinking_budget: false,
            default_effort: Some(ReasoningEffort::Medium),
            default_thinking_budget_tokens: None,
        };

        let merged = intersect_reasoning_capabilities(Some(left), Some(right)).unwrap();
        assert_eq!(
            merged.supported_efforts,
            vec![ReasoningEffort::Low, ReasoningEffort::Medium]
        );
        assert!(!merged.supports_thinking_budget);
        assert_eq!(merged.default_effort, None);
    }

    fn create_test_status(models: Vec<String>) -> RunnerStatus {
        RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            engines: vec![EngineStatus {
                engine_type: "test".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: models.clone(),
                available_models: models
                    .into_iter()
                    .map(|id| ProtocolModelInfo {
                        revision: None,
                        id: id.clone(),
                        name: id.clone(),
                        size_bytes: None,
                        parameter_count: None,
                        context_length: None,
                        quantization: None,
                        modified_at: None,
                        reasoning: None,
                    })
                    .collect(),
                error: None,
                batch_size: 1,
                prompt_cache: None,
            }],
            metrics: None,
            model_aliases: std::collections::HashMap::new(),
        }
    }

    #[tokio::test]
    async fn shared_aliases_match_available_loaded_and_batch_capacity() {
        for advertised in ["code:smart", "qwen3.8-flash-next", "local-qwen"] {
            let registry = RunnerRegistry::new();
            let (tx, _rx) = mpsc::channel(32);
            let mut status = create_test_status(vec![advertised.into()]);
            status.model_aliases = HashMap::from([
                ("code:smart".into(), "local-qwen".into()),
                ("qwen3.8-flash-next".into(), "local-qwen".into()),
            ]);
            status.engines[0].batch_size = 4;
            status.engines[0].available_models[0].revision = Some("weight-identity".into());
            registry
                .register(
                    "runner".into(),
                    "Runner".into(),
                    None,
                    status,
                    None,
                    tx,
                    None,
                )
                .await;
            for requested in ["code:smart", "qwen3.8-flash-next", "local-qwen"] {
                assert_eq!(registry.with_model(requested).await.len(), 1);
                assert_eq!(registry.with_available_model(requested).await.len(), 1);
                let mut runner = registry.get("runner").await.unwrap();
                assert_eq!(runner.batch_size_for_model(requested), 4);
                assert_eq!(
                    runner.model_revision(requested).as_deref(),
                    Some("weight-identity")
                );
                runner.status.engines[0].loaded_models.clear();
                assert!(!runner.has_model_or_alias(requested));
                assert!(runner.has_available_model_or_alias(requested));
                assert_eq!(runner.batch_size_for_model(requested), 4);
                assert!(!runner.has_available_model_or_alias("unrelated"));
            }
        }
    }

    #[tokio::test]
    async fn test_register_and_get() {
        let registry = RunnerRegistry::new();
        let (tx, _rx) = mpsc::channel(32);
        let status = create_test_status(vec!["model-a".to_string()]);

        registry
            .register(
                "runner-1".to_string(),
                "Test Runner".to_string(),
                Some("gpu".to_string()),
                status,
                Some("http://localhost:8080".to_string()),
                tx,
                None,
            )
            .await;

        let runner = registry.get("runner-1").await.unwrap();
        assert_eq!(runner.id, "runner-1");
        assert_eq!(runner.name, "Test Runner");
        assert_eq!(runner.machine_type, Some("gpu".to_string()));
    }

    #[tokio::test]
    async fn test_unregister() {
        let registry = RunnerRegistry::new();
        let (tx, _rx) = mpsc::channel(32);
        let status = create_test_status(vec![]);

        registry
            .register(
                "runner-1".to_string(),
                "Test".to_string(),
                None,
                status,
                None,
                tx,
                None,
            )
            .await;

        assert!(registry.get("runner-1").await.is_some());

        let removed = registry.unregister("runner-1").await;
        assert!(removed.is_some());
        assert!(registry.get("runner-1").await.is_none());
    }

    #[tokio::test]
    async fn test_with_model() {
        let registry = RunnerRegistry::new();

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["llama3".to_string()]),
                None,
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status(vec!["gpt4".to_string()]),
                None,
                tx2,
                None,
            )
            .await;

        let with_llama = registry.with_model("llama3").await;
        assert_eq!(with_llama.len(), 1);
        assert_eq!(with_llama[0].id, "runner-1");

        let with_gpt = registry.with_model("gpt4").await;
        assert_eq!(with_gpt.len(), 1);
        assert_eq!(with_gpt[0].id, "runner-2");

        let with_none = registry.with_model("nonexistent").await;
        assert!(with_none.is_empty());
    }

    #[tokio::test]
    async fn test_all_models() {
        let registry = RunnerRegistry::new();

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model-a".to_string(), "model-b".to_string()]),
                None,
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status(vec!["model-a".to_string(), "model-c".to_string()]),
                None,
                tx2,
                None,
            )
            .await;

        let models = registry.all_models().await;
        assert_eq!(models.len(), 3);

        let model_a = models.iter().find(|m| m.id == "model-a").unwrap();
        assert_eq!(model_a.runners.len(), 2);
        assert!(model_a.loaded); // model-a is loaded on both runners
        assert_eq!(model_a.name, "model-a");
    }

    #[tokio::test]
    async fn test_operational_filters_unhealthy() {
        let registry = RunnerRegistry::new();

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        let healthy_status = create_test_status(vec!["model".to_string()]);
        let mut unhealthy_status = create_test_status(vec!["model".to_string()]);
        unhealthy_status.health = RunnerHealth::Unhealthy;

        registry
            .register(
                "healthy".to_string(),
                "Healthy".to_string(),
                None,
                healthy_status,
                None,
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "unhealthy".to_string(),
                "Unhealthy".to_string(),
                None,
                unhealthy_status,
                None,
                tx2,
                None,
            )
            .await;

        let operational = registry.operational().await;
        assert_eq!(operational.len(), 1);
        assert_eq!(operational[0].id, "healthy");
    }

    #[tokio::test]
    async fn test_update_status() {
        let registry = RunnerRegistry::new();
        let (tx, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Test".to_string(),
                None,
                create_test_status(vec![]),
                None,
                tx,
                None,
            )
            .await;

        let new_status = create_test_status(vec!["new-model".to_string()]);
        registry.update_status("runner-1", new_status).await;

        let runner = registry.get("runner-1").await.unwrap();
        assert!(runner.has_model("new-model"));
    }

    #[test]
    fn test_resolve_model_alias_with_alias() {
        let mut aliases = std::collections::HashMap::new();
        aliases.insert("canonical-model".to_string(), "local-model".to_string());

        let runner = ConnectedRunner {
            generation: 1,
            id: "test".to_string(),
            name: "Test".to_string(),
            machine_type: None,
            status: create_test_status(vec!["local-model".to_string()]),
            connected_at: Utc::now(),
            last_heartbeat: Utc::now(),
            http_base_url: None,
            tx: mpsc::channel(1).0,
            mac_address: None,
            model_aliases: aliases,
            active_requests: Arc::new(AtomicUsize::new(0)),
            model_requests: Default::default(),
            state: RunnerState::Enabled,
        };

        assert_eq!(runner.resolve_model_alias("canonical-model"), "local-model");
    }

    #[test]
    fn test_resolve_model_alias_without_alias() {
        let runner = ConnectedRunner {
            generation: 1,
            id: "test".to_string(),
            name: "Test".to_string(),
            machine_type: None,
            status: create_test_status(vec!["some-model".to_string()]),
            connected_at: Utc::now(),
            last_heartbeat: Utc::now(),
            http_base_url: None,
            tx: mpsc::channel(1).0,
            mac_address: None,
            model_aliases: std::collections::HashMap::new(),
            active_requests: Arc::new(AtomicUsize::new(0)),
            model_requests: Default::default(),
            state: RunnerState::Enabled,
        };

        // Should return original name when no alias exists
        assert_eq!(runner.resolve_model_alias("some-model"), "some-model");
    }

    #[test]
    fn test_has_model_or_alias_direct_match() {
        let runner = ConnectedRunner {
            generation: 1,
            id: "test".to_string(),
            name: "Test".to_string(),
            machine_type: None,
            status: create_test_status(vec!["model-a".to_string()]),
            connected_at: Utc::now(),
            last_heartbeat: Utc::now(),
            http_base_url: None,
            tx: mpsc::channel(1).0,
            mac_address: None,
            model_aliases: std::collections::HashMap::new(),
            active_requests: Arc::new(AtomicUsize::new(0)),
            model_requests: Default::default(),
            state: RunnerState::Enabled,
        };

        assert!(runner.has_model_or_alias("model-a"));
        assert!(!runner.has_model_or_alias("model-b"));
    }

    #[test]
    fn test_has_model_or_alias_via_alias() {
        let mut aliases = std::collections::HashMap::new();
        aliases.insert("canonical-name".to_string(), "local-name".to_string());

        let runner = ConnectedRunner {
            generation: 1,
            id: "test".to_string(),
            name: "Test".to_string(),
            machine_type: None,
            status: create_test_status(vec!["local-name".to_string()]),
            connected_at: Utc::now(),
            last_heartbeat: Utc::now(),
            http_base_url: None,
            tx: mpsc::channel(1).0,
            mac_address: None,
            model_aliases: aliases,
            active_requests: Arc::new(AtomicUsize::new(0)),
            model_requests: Default::default(),
            state: RunnerState::Enabled,
        };

        // Should find via alias
        assert!(runner.has_model_or_alias("canonical-name"));
        // Should also find direct match
        assert!(runner.has_model_or_alias("local-name"));
        // Should not find non-existent
        assert!(!runner.has_model_or_alias("other-model"));
    }

    #[tokio::test]
    async fn test_with_model_finds_via_alias() {
        let registry = RunnerRegistry::new();
        let (tx, _) = mpsc::channel(32);

        let mut status = create_test_status(vec!["local-model-name".to_string()]);
        status.model_aliases.insert(
            "canonical-model-name".to_string(),
            "local-model-name".to_string(),
        );

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                status,
                None,
                tx,
                None,
            )
            .await;

        // Should find by canonical name via alias
        let with_canonical = registry.with_model("canonical-model-name").await;
        assert_eq!(with_canonical.len(), 1);
        assert_eq!(with_canonical[0].id, "runner-1");

        // Should also find by local name directly
        let with_local = registry.with_model("local-model-name").await;
        assert_eq!(with_local.len(), 1);
        assert_eq!(with_local[0].id, "runner-1");
    }

    #[tokio::test]
    async fn resident_models_have_independent_capacity() {
        let registry = RunnerRegistry::new();
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".into(),
                "Runner 1".into(),
                None,
                create_test_status(vec!["summary".into(), "tagger".into()]),
                None,
                tx,
                None,
            )
            .await;
        let runner = registry.all().await.pop().unwrap();
        let summary = registry.reserve(&runner, "summary");
        assert_eq!(runner.active_requests_for_capacity("summary"), 1);
        assert_eq!(runner.active_requests_for_capacity("tagger"), 0);
        let tagger = registry.reserve(&runner, "tagger");
        assert_eq!(runner.active_requests_for_capacity("summary"), 1);
        assert_eq!(runner.active_requests_for_capacity("tagger"), 1);
        assert_eq!(runner.active_requests_for_capacity("cold"), 2);
        drop(summary);
        drop(tagger);
        assert_eq!(runner.active_requests_for_capacity("tagger"), 0);
    }

    #[tokio::test]
    async fn test_active_requests_tracking() {
        let registry = RunnerRegistry::new();
        let (tx, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;

        // Initial state
        assert_eq!(registry.get_active_requests("runner-1").await, 0);

        // Increment
        registry.increment_requests("runner-1").await;
        assert_eq!(registry.get_active_requests("runner-1").await, 1);

        registry.increment_requests("runner-1").await;
        assert_eq!(registry.get_active_requests("runner-1").await, 2);

        // Decrement
        registry.decrement_requests("runner-1").await;
        assert_eq!(registry.get_active_requests("runner-1").await, 1);

        registry.decrement_requests("runner-1").await;
        assert_eq!(registry.get_active_requests("runner-1").await, 0);

        // Non-existent runner returns 0
        assert_eq!(registry.get_active_requests("non-existent").await, 0);
    }

    #[tokio::test]
    async fn non_enabled_states_are_not_selected_for_dispatch() {
        let registry = RunnerRegistry::new();
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;

        assert_eq!(registry.operational().await.len(), 1);
        assert_eq!(registry.with_model("model").await.len(), 1);
        assert_eq!(registry.with_available_model("model").await.len(), 1);

        for state in [RunnerState::Draining, RunnerState::Disabled] {
            assert!(registry.set_state("runner-1", state).await);
            assert!(registry.operational().await.is_empty());
            assert!(registry.with_model("model").await.is_empty());
            assert!(registry.with_available_model("model").await.is_empty());
            assert!(registry.all_models().await.is_empty());
            assert!(registry
                .get("runner-1")
                .await
                .is_some_and(|runner| !runner.is_dispatchable()));
        }

        registry.set_state("runner-1", RunnerState::Enabled).await;
        assert_eq!(registry.operational().await.len(), 1);
    }

    #[tokio::test]
    async fn persisted_state_is_applied_to_a_later_registration() {
        let registry = RunnerRegistry::new();
        registry
            .install_state("runner-1", RunnerState::Disabled)
            .await;
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;

        assert_eq!(registry.state_of("runner-1").await, RunnerState::Disabled);
        assert_eq!(
            registry.get("runner-1").await.unwrap().state,
            RunnerState::Disabled
        );
        assert!(registry.operational().await.is_empty());
    }

    #[tokio::test]
    async fn state_change_is_broadcast_to_admin_clients() {
        let registry = RunnerRegistry::new();
        let mut events = registry.subscribe_events();
        registry.set_state("runner-1", RunnerState::Draining).await;

        match events.recv().await.unwrap() {
            RunnerEvent::StateChanged { runner_id, state } => {
                assert_eq!(runner_id, "runner-1");
                assert_eq!(state, RunnerState::Draining);
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[tokio::test]
    async fn enabled_runner_models_are_not_unloaded() {
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, mut rx) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;
        registry.set_state("runner-1", RunnerState::Enabled).await;
        registry.enforce_runner_state("runner-1");

        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(150), rx.recv())
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn draining_waits_for_inflight_work_before_unloading() {
        use simple_ai_common::GatewayMessage;

        let registry = Arc::new(RunnerRegistry::new());
        let (tx, mut rx) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;
        let runner = registry.get("runner-1").await.unwrap();
        let reservation = registry.reserve(&runner, "model");
        registry.set_state("runner-1", RunnerState::Draining).await;
        registry.enforce_runner_state("runner-1");

        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(150), rx.recv())
                .await
                .is_err()
        );
        drop(reservation);

        let message = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("unload command after in-flight work")
            .expect("channel open");
        match message {
            GatewayMessage::UnloadModel { model_id, .. } => assert_eq!(model_id, "model"),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[tokio::test]
    async fn memory_only_status_change_is_broadcast_to_admin_clients() {
        let registry = RunnerRegistry::new();
        let (tx, _rx) = mpsc::channel(32);
        let mut initial = create_test_status(vec!["model".to_string()]);
        initial.metrics = Some(RunnerMetrics {
            requests_processed: 10,
            avg_latency_ms: Some(5.0),
            gpu_memory_used: Some(1024),
            gpu_memory_total: Some(8192),
            cpu_usage_percent: Some(3.0),
            memory_used: Some(2048),
        });
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                initial,
                None,
                tx,
                None,
            )
            .await;
        let mut events = registry.subscribe_events();

        let mut updated = create_test_status(vec!["model".to_string()]);
        updated.metrics = Some(RunnerMetrics {
            requests_processed: 20,
            avg_latency_ms: Some(5.0),
            gpu_memory_used: Some(4096),
            gpu_memory_total: Some(8192),
            cpu_usage_percent: Some(3.0),
            memory_used: Some(2048),
        });
        registry.update_status("runner-1", updated).await;

        let event = tokio::time::timeout(std::time::Duration::from_secs(1), events.recv())
            .await
            .expect("status event")
            .expect("channel open");
        match event {
            RunnerEvent::StatusChanged { metrics, .. } => {
                assert_eq!(metrics.unwrap().gpu_memory_used, Some(4096));
            }
            other => panic!("unexpected event: {other:?}"),
        }
    }

    #[tokio::test]
    async fn late_load_after_disable_is_still_unloaded() {
        use simple_ai_common::GatewayMessage;

        let registry = Arc::new(RunnerRegistry::new());
        let (tx, mut rx) = mpsc::channel(32);
        let mut idle = create_test_status(vec!["model".to_string()]);
        idle.engines[0].loaded_models.clear();
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                idle,
                None,
                tx,
                None,
            )
            .await;
        registry.set_state("runner-1", RunnerState::Disabled).await;
        registry.enforce_runner_state("runner-1");

        // A load that was already in flight lands after enforcement started.
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        registry
            .update_status("runner-1", create_test_status(vec!["model".to_string()]))
            .await;

        let message = tokio::time::timeout(std::time::Duration::from_secs(3), rx.recv())
            .await
            .expect("unload command for late load")
            .expect("channel open");
        match message {
            GatewayMessage::UnloadModel { model_id, .. } => assert_eq!(model_id, "model"),
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[tokio::test]
    async fn full_queue_keeps_registry_responsive_and_rejects_load_after_disable() {
        use simple_ai_common::GatewayMessage;

        let registry = Arc::new(RunnerRegistry::new());
        let (tx, mut rx) = mpsc::channel(1);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;
        let runner = registry.get("runner-1").await.unwrap();
        let generation = runner.generation;
        runner
            .tx
            .try_send(GatewayMessage::UnloadModel {
                model_id: "queued".to_string(),
                request_id: "queued".to_string(),
            })
            .expect("fill the runner queue");

        let sender = {
            let registry = registry.clone();
            tokio::spawn(async move {
                registry
                    .send_load_if_dispatchable(
                        "runner-1",
                        generation,
                        "model",
                        GatewayMessage::LoadModel {
                            model_id: "model".to_string(),
                            request_id: "load".to_string(),
                        },
                    )
                    .await
            })
        };
        // Let the sender reach the wait for queue capacity.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!sender.is_finished(), "load should wait for queue capacity");

        // Status updates and administrative changes must not be blocked by the
        // full queue: the WebSocket loop needs the registry write lock before
        // it can drain the channel.
        let updated = create_test_status(vec!["model".to_string()]);
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.update_status("runner-1", updated),
        )
        .await
        .expect("status update must not block on a full runner queue");
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            registry.set_state("runner-1", RunnerState::Disabled),
        )
        .await
        .expect("disable must not block on a full runner queue");
        let current =
            tokio::time::timeout(std::time::Duration::from_secs(1), registry.get("runner-1"))
                .await
                .expect("registry reads stay responsive")
                .expect("runner still connected");
        assert_eq!(current.state, RunnerState::Disabled);

        // Freeing a slot lets the waiting load proceed, but it must re-check
        // the state and be rejected instead of reaching the disabled runner.
        match rx.recv().await.expect("queued command") {
            GatewayMessage::UnloadModel { model_id, .. } => assert_eq!(model_id, "queued"),
            other => panic!("unexpected command: {other:?}"),
        }
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), sender)
            .await
            .expect("load admission finishes")
            .expect("sender task");
        assert!(result.is_err(), "load must be rejected after disable");
        assert!(
            rx.try_recv().is_err(),
            "no LoadModel may be queued for a disabled runner"
        );
    }

    #[tokio::test]
    async fn disabled_runner_models_are_unloaded_when_idle() {
        use simple_ai_common::GatewayMessage;

        let registry = Arc::new(RunnerRegistry::new());
        let (tx, mut rx) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                None,
                tx,
                None,
            )
            .await;
        registry.set_state("runner-1", RunnerState::Disabled).await;
        registry.enforce_runner_state("runner-1");

        let message = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
            .await
            .expect("unload command")
            .expect("channel open");
        match message {
            GatewayMessage::UnloadModel { model_id, .. } => assert_eq!(model_id, "model"),
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
