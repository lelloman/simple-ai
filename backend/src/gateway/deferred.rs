//! Deferred dispatch for requests that may wait (`X-Simple-AI-Max-Wait`).
//!
//! A deferred request waits in the caller's future, grouped by resolved model,
//! until running it is cheap or it cannot wait any longer:
//!
//! 1. its model is loaded on a dispatchable runner;
//! 2. its group justifies a model swap: enough waiters, or the oldest waited
//!    long enough, or the earliest deadline is within the cold-start estimate;
//! 3. its own deadline minus the cold-start estimate has arrived.
//!
//! Released requests then take the normal dispatch path. At most `chunk_size`
//! released requests per model are in flight at once, so a backlog reaches the
//! runner in chunks and a competing interactive request waits for one chunk at
//! most. A request past its own deadline ignores that limit.
//!
//! Requests without the header never reach this module. Dropping the caller's
//! future (client disconnect) removes the waiter.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::future::BoxFuture;
use serde::Serialize;
use simple_server::web::{
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use tokio::sync::{broadcast, Notify};
use tokio::time::Instant;

use super::{InferenceRouter, RunnerEvent, RunnerRegistry};

/// Request header: how many seconds the caller allows the request to wait.
pub const MAX_WAIT_HEADER: &str = "x-simple-ai-max-wait";
/// Response header: the wait actually applied after clamping (0 when disabled).
pub const MAX_WAIT_APPLIED_HEADER: &str = "x-simple-ai-max-wait-applied";

/// Upper bound between re-checks when no event arrives.
const RECHECK_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Debug, Clone)]
pub struct DeferredQueueConfig {
    pub max_wait: Duration,
    pub chunk_size: usize,
    pub min_swap_tasks: usize,
    pub max_accumulate: Duration,
    pub cold_start: Duration,
}

impl From<&crate::config::DeferredConfig> for DeferredQueueConfig {
    fn from(config: &crate::config::DeferredConfig) -> Self {
        Self {
            max_wait: Duration::from_secs(config.max_sync_wait_secs),
            chunk_size: config.chunk_size.max(1),
            min_swap_tasks: config.min_swap_tasks.max(1),
            max_accumulate: Duration::from_secs(config.max_accumulate_secs),
            cold_start: Duration::from_secs(config.cold_start_secs),
        }
    }
}

/// What a selector means for deferral right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Resolution {
    /// Plannable now; requests are grouped by this model key.
    Key(String),
    /// Only sleeping hosts can serve it. The request waits like a cold model
    /// (grouped by selector), so deferred work alone wakes a host only when
    /// enough of it is waiting or a deadline is near.
    Asleep,
    /// Cannot be served (unknown model, nothing to wake): not deferred, so the
    /// normal path returns its error at once.
    Unservable,
}

/// Where the queue learns model identity and residency. Production uses the
/// router and registry; tests substitute a fake.
pub trait Residency: Send + Sync {
    /// Resolve a selector (`class:fast`, an alias, a model ID).
    fn resolve<'a>(&'a self, selector: &'a str) -> BoxFuture<'a, Resolution>;
    /// Whether `key` is loaded on a runner that may receive requests.
    fn is_resident<'a>(&'a self, key: &'a str) -> BoxFuture<'a, bool>;
    /// Runner state changes, used to re-check promptly when a model loads.
    fn subscribe(&self) -> Option<broadcast::Receiver<RunnerEvent>>;
}

pub struct RouterResidency {
    router: Arc<InferenceRouter>,
    registry: Arc<RunnerRegistry>,
    wake: Option<Arc<crate::wol::WakeService>>,
}

impl RouterResidency {
    pub fn new(router: Arc<InferenceRouter>, registry: Arc<RunnerRegistry>) -> Self {
        Self {
            router,
            registry,
            wake: None,
        }
    }

    /// Let requests for models on sleeping hosts wait instead of waking the
    /// host at once.
    pub fn with_wake_service(mut self, wake: Arc<crate::wol::WakeService>) -> Self {
        self.wake = Some(wake);
        self
    }

    async fn asleep(&self, selector: &str) -> bool {
        let Some(wake) = &self.wake else {
            return false;
        };
        if !wake.is_enabled() {
            return false;
        }
        let request = super::ModelRequest::parse(selector);
        wake.find_wakeable_runners(Some(&request))
            .await
            .is_ok_and(|runners| !runners.is_empty())
    }
}

/// Selector and group key for OCR, which is routed by capability, not model.
pub const OCR_SELECTOR: &str = "capability:ocr";

impl Residency for RouterResidency {
    fn resolve<'a>(&'a self, selector: &'a str) -> BoxFuture<'a, Resolution> {
        Box::pin(async move {
            if selector == OCR_SELECTOR {
                let offered = self.registry.operational().await.iter().any(|runner| {
                    runner
                        .status
                        .capabilities
                        .iter()
                        .any(|c| c.capability == simple_ai_common::Capability::Ocr)
                });
                return if offered {
                    Resolution::Key(OCR_SELECTOR.to_string())
                } else {
                    Resolution::Unservable
                };
            }
            match self.router.plan_request(selector).await {
                Ok(plan) => Resolution::Key(plan.resolved_model),
                Err(_) if self.asleep(selector).await => Resolution::Asleep,
                Err(_) => Resolution::Unservable,
            }
        })
    }

    fn is_resident<'a>(&'a self, key: &'a str) -> BoxFuture<'a, bool> {
        Box::pin(async move {
            if key == OCR_SELECTOR {
                return self
                    .registry
                    .operational()
                    .await
                    .iter()
                    .any(|runner| runner.has_ready_capability(simple_ai_common::Capability::Ocr));
            }
            !self.registry.with_model(key).await.is_empty()
        })
    }

    fn subscribe(&self) -> Option<broadcast::Receiver<RunnerEvent>> {
        Some(self.registry.subscribe_events())
    }
}

#[derive(Debug)]
struct Waiter {
    enqueued: Instant,
    deadline: Instant,
    /// Group epoch at join time; released once the group epoch moves past it.
    epoch: u64,
}

#[derive(Debug, Default)]
struct Group {
    waiters: HashMap<u64, Waiter>,
    epoch: u64,
    in_flight: usize,
}

impl Group {
    /// Whether the waiters currently in the group justify a model swap.
    fn swap_due(&self, config: &DeferredQueueConfig, now: Instant) -> bool {
        let pending = self
            .waiters
            .values()
            .filter(|w| w.epoch == self.epoch)
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return false;
        }
        pending.len() >= config.min_swap_tasks
            || pending
                .iter()
                .any(|w| now.saturating_duration_since(w.enqueued) >= config.max_accumulate)
            || pending
                .iter()
                .any(|w| w.deadline.saturating_duration_since(now) <= config.cold_start)
    }

    /// Next future instant at which a time-based rule could fire for a waiter.
    fn next_timer(&self, config: &DeferredQueueConfig, now: Instant) -> Option<Instant> {
        self.waiters
            .values()
            .flat_map(|w| {
                [
                    w.enqueued + config.max_accumulate,
                    w.deadline
                        .checked_sub(config.cold_start)
                        .unwrap_or(w.deadline),
                    w.deadline,
                ]
            })
            .filter(|at| *at > now)
            .min()
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DeferredGroupStats {
    pub model: String,
    pub waiting: usize,
    pub in_flight: usize,
    pub oldest_age_ms: Option<u64>,
}

pub struct DeferredQueue {
    config: DeferredQueueConfig,
    residency: Box<dyn Residency>,
    groups: Mutex<HashMap<String, Group>>,
    notify: Notify,
    next_id: AtomicU64,
}

/// Held while a released deferred request is in flight; frees a chunk slot on drop.
#[must_use]
pub struct DeferredPermit {
    queue: Arc<DeferredQueue>,
    key: String,
}

impl Drop for DeferredPermit {
    fn drop(&mut self) {
        let mut groups = self.queue.lock();
        if let Some(group) = groups.get_mut(&self.key) {
            group.in_flight = group.in_flight.saturating_sub(1);
            if group.in_flight == 0 && group.waiters.is_empty() {
                groups.remove(&self.key);
            }
        }
        drop(groups);
        self.queue.notify.notify_waiters();
    }
}

/// Removes a waiter whose caller went away before release.
struct WaiterGuard<'a> {
    queue: &'a DeferredQueue,
    key: &'a str,
    id: u64,
    armed: bool,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut groups = self.queue.lock();
        if let Some(group) = groups.get_mut(self.key) {
            group.waiters.remove(&self.id);
            if group.in_flight == 0 && group.waiters.is_empty() {
                groups.remove(self.key);
            }
        }
        drop(groups);
        self.queue.notify.notify_waiters();
    }
}

impl DeferredQueue {
    pub fn new(config: DeferredQueueConfig, residency: Box<dyn Residency>) -> Self {
        Self {
            config,
            residency,
            groups: Mutex::new(HashMap::new()),
            notify: Notify::new(),
            next_id: AtomicU64::new(1),
        }
    }

    pub fn config(&self) -> &DeferredQueueConfig {
        &self.config
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Group>> {
        self.groups
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Wait until `selector` may be dispatched. Returns `None` when the request
    /// is not deferred (no wait requested, or the model cannot be resolved);
    /// otherwise a permit to hold until the response is complete.
    pub async fn wait(
        self: &Arc<Self>,
        selector: &str,
        max_wait: Option<Duration>,
    ) -> Option<DeferredPermit> {
        let max_wait = max_wait?.min(self.config.max_wait);
        if max_wait.is_zero() {
            return None;
        }
        self.wait_until(selector, Instant::now() + max_wait).await
    }

    /// Like [`wait`](Self::wait) with an absolute deadline and no clamp; used
    /// by async jobs, whose deadlines may exceed the sync maximum.
    pub async fn wait_until(
        self: &Arc<Self>,
        selector: &str,
        deadline: Instant,
    ) -> Option<DeferredPermit> {
        // A request for a sleeping host waits under its selector until a group
        // rule releases it (which wakes the host) or the model shows up loaded.
        let (key, asleep) = match self.residency.resolve(selector).await {
            Resolution::Key(key) => (key, false),
            Resolution::Asleep => (format!("asleep:{selector}"), true),
            Resolution::Unservable => return None,
        };
        let mut events = self.residency.subscribe();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let enqueued = Instant::now();
        {
            let mut groups = self.lock();
            let group = groups.entry(key.clone()).or_default();
            let epoch = group.epoch;
            group.waiters.insert(
                id,
                Waiter {
                    enqueued,
                    deadline,
                    epoch,
                },
            );
        }
        let mut guard = WaiterGuard {
            queue: self,
            key: &key,
            id,
            armed: true,
        };
        tracing::debug!(
            model = %key,
            max_wait_secs = deadline.saturating_duration_since(enqueued).as_secs(),
            "Deferred request queued"
        );

        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            let resident = if asleep {
                match self.residency.resolve(selector).await {
                    Resolution::Key(model) => self.residency.is_resident(&model).await,
                    _ => false,
                }
            } else {
                self.residency.is_resident(&key).await
            };
            let next_timer = {
                let mut groups = self.lock();
                let now = Instant::now();
                let group = groups.get_mut(&key).expect("waiter group exists");
                if group.swap_due(&self.config, now) {
                    group.epoch += 1;
                    self.notify.notify_waiters();
                }
                let waiter = &group.waiters[&id];
                let overdue = now >= waiter.deadline;
                let released = resident || waiter.epoch < group.epoch || overdue;
                if released && (group.in_flight < self.config.chunk_size || overdue) {
                    group.in_flight += 1;
                    group.waiters.remove(&id);
                    guard.armed = false;
                    tracing::debug!(
                        model = %key,
                        waited_ms = enqueued.elapsed().as_millis() as u64,
                        resident,
                        overdue,
                        "Deferred request released"
                    );
                    return Some(DeferredPermit {
                        queue: self.clone(),
                        key: key.clone(),
                    });
                }
                group.next_timer(&self.config, now)
            };

            let now = Instant::now();
            let wake_at =
                next_timer.map_or(now + RECHECK_INTERVAL, |at| at.min(now + RECHECK_INTERVAL));
            tokio::select! {
                _ = &mut notified => {}
                _ = tokio::time::sleep_until(wake_at) => {}
                closed = recv_event(&mut events) => {
                    if closed {
                        events = None;
                    }
                }
            }
        }
    }

    pub fn stats(&self) -> Vec<DeferredGroupStats> {
        let now = Instant::now();
        let mut stats: Vec<_> = self
            .lock()
            .iter()
            .map(|(model, group)| DeferredGroupStats {
                model: model.clone(),
                waiting: group.waiters.len(),
                in_flight: group.in_flight,
                oldest_age_ms: group
                    .waiters
                    .values()
                    .map(|w| now.saturating_duration_since(w.enqueued).as_millis() as u64)
                    .max(),
            })
            .collect();
        stats.sort_by(|a, b| a.model.cmp(&b.model));
        stats
    }
}

/// Wait for any runner event. Returns `true` if the channel closed.
async fn recv_event(events: &mut Option<broadcast::Receiver<RunnerEvent>>) -> bool {
    match events {
        Some(rx) => matches!(rx.recv().await, Err(broadcast::error::RecvError::Closed)),
        None => std::future::pending().await,
    }
}

/// Parse the max-wait header. Absent means no deferral.
pub fn max_wait_from_headers(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get(MAX_WAIT_HEADER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

/// How long a sync request may wait in the deferred queue: its
/// `X-Simple-AI-Max-Wait` header (already validated and clamped by
/// [`max_wait_middleware`]; `0` opts out), else the operator's default for its
/// API key, else for its model class (`[deferred]` `key_default_wait_secs`,
/// `class_default_wait_secs`). `None` runs it at once.
pub fn max_wait_for(
    config: &crate::config::Config,
    headers: &HeaderMap,
    api_key_name: Option<&str>,
    model: &str,
) -> Option<Duration> {
    if headers.contains_key(MAX_WAIT_HEADER) {
        return max_wait_from_headers(headers);
    }
    let class = super::ModelRequest::parse(model).effective_class(&config.models);
    config.deferred.default_wait(api_key_name, class)
}

/// Middleware state: the clamp applied to `X-Simple-AI-Max-Wait`, or `None`
/// when deferral is disabled.
#[derive(Debug, Clone, Copy)]
pub struct MaxWaitPolicy {
    pub cap_secs: Option<u64>,
}

/// Validates and clamps `X-Simple-AI-Max-Wait`, rewriting the request header to
/// the applied value and echoing it as `X-Simple-AI-Max-Wait-Applied`.
/// Requests without the header pass through untouched.
pub async fn max_wait_middleware(
    State(policy): State<MaxWaitPolicy>,
    mut request: Request,
    next: Next,
) -> Response {
    let Some(raw) = request.headers().get(MAX_WAIT_HEADER) else {
        return next.run(request).await;
    };
    let Some(requested) = raw
        .to_str()
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
    else {
        return (
            StatusCode::BAD_REQUEST,
            "X-Simple-AI-Max-Wait must be a non-negative integer number of seconds",
        )
            .into_response();
    };
    let applied = policy.cap_secs.map_or(0, |cap| requested.min(cap));
    let value = HeaderValue::from(applied);
    request.headers_mut().insert(MAX_WAIT_HEADER, value.clone());
    let mut response = next.run(request).await;
    response
        .headers_mut()
        .insert(MAX_WAIT_APPLIED_HEADER, value);
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Mutex as StdMutex;

    #[derive(Default)]
    struct FakeResidency {
        resident: StdMutex<HashSet<String>>,
        asleep: StdMutex<HashSet<String>>,
        unresolvable: bool,
    }

    impl Residency for Arc<FakeResidency> {
        fn resolve<'a>(&'a self, selector: &'a str) -> BoxFuture<'a, Resolution> {
            let resolved = if self.unresolvable {
                Resolution::Unservable
            } else if self.asleep.lock().unwrap().contains(selector) {
                Resolution::Asleep
            } else {
                Resolution::Key(selector.to_string())
            };
            Box::pin(async move { resolved })
        }
        fn is_resident<'a>(&'a self, key: &'a str) -> BoxFuture<'a, bool> {
            let resident = self.resident.lock().unwrap().contains(key);
            Box::pin(async move { resident })
        }
        fn subscribe(&self) -> Option<broadcast::Receiver<RunnerEvent>> {
            None
        }
    }

    fn config() -> DeferredQueueConfig {
        DeferredQueueConfig {
            max_wait: Duration::from_secs(600),
            chunk_size: 2,
            min_swap_tasks: 3,
            max_accumulate: Duration::from_secs(120),
            cold_start: Duration::from_secs(30),
        }
    }

    fn queue(residency: &Arc<FakeResidency>, config: DeferredQueueConfig) -> Arc<DeferredQueue> {
        Arc::new(DeferredQueue::new(config, Box::new(residency.clone())))
    }

    async fn settle() {
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test(start_paused = true)]
    async fn no_header_or_zero_wait_is_not_deferred() {
        let residency = Arc::new(FakeResidency::default());
        let q = queue(&residency, config());
        assert!(q.wait("m", None).await.is_none());
        assert!(q.wait("m", Some(Duration::ZERO)).await.is_none());
        assert!(q.stats().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn unresolvable_selector_is_not_deferred() {
        let residency = Arc::new(FakeResidency {
            unresolvable: true,
            ..Default::default()
        });
        let q = queue(&residency, config());
        assert!(q.wait("m", Some(Duration::from_secs(60))).await.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn resident_model_releases_immediately() {
        let residency = Arc::new(FakeResidency::default());
        residency.resident.lock().unwrap().insert("m".into());
        let q = queue(&residency, config());
        let start = Instant::now();
        let permit = q.wait("m", Some(Duration::from_secs(300))).await;
        assert!(permit.is_some());
        assert_eq!(start.elapsed(), Duration::ZERO);
        assert_eq!(q.stats()[0].in_flight, 1);
        drop(permit);
        assert!(q.stats().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn cold_model_waits_until_enough_requests_then_releases_together() {
        let residency = Arc::new(FakeResidency::default());
        let mut cfg = config();
        cfg.chunk_size = 10;
        let q = queue(&residency, cfg);
        let a = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(300))).await }
        });
        let b = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(300))).await }
        });
        settle().await;
        tokio::time::advance(Duration::from_secs(5)).await;
        settle().await;
        assert!(!a.is_finished() && !b.is_finished());
        assert_eq!(q.stats()[0].waiting, 2);

        // Third request reaches min_swap_tasks: all three go together.
        let c = q.wait("m", Some(Duration::from_secs(300))).await;
        assert!(c.is_some());
        settle().await;
        assert!(a.await.unwrap().is_some());
        assert!(b.await.unwrap().is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn cold_model_releases_after_max_accumulate() {
        let residency = Arc::new(FakeResidency::default());
        let q = queue(&residency, config());
        let start = Instant::now();
        let permit = q.wait("m", Some(Duration::from_secs(600))).await;
        assert!(permit.is_some());
        assert_eq!(start.elapsed(), Duration::from_secs(120));
    }

    #[tokio::test(start_paused = true)]
    async fn cold_model_releases_at_deadline_minus_cold_start() {
        let residency = Arc::new(FakeResidency::default());
        let q = queue(&residency, config());
        let start = Instant::now();
        let permit = q.wait("m", Some(Duration::from_secs(60))).await;
        assert!(permit.is_some());
        assert_eq!(start.elapsed(), Duration::from_secs(30));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_is_clamped_to_configured_maximum() {
        let residency = Arc::new(FakeResidency::default());
        let mut cfg = config();
        cfg.max_wait = Duration::from_secs(40);
        cfg.max_accumulate = Duration::from_secs(1000);
        let q = queue(&residency, cfg);
        let start = Instant::now();
        assert!(q.wait("m", Some(Duration::from_secs(600))).await.is_some());
        assert_eq!(start.elapsed(), Duration::from_secs(10));
    }

    #[tokio::test(start_paused = true)]
    async fn model_becoming_resident_releases_waiters() {
        let residency = Arc::new(FakeResidency::default());
        let q = queue(&residency, config());
        let waiter = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(600))).await }
        });
        settle().await;
        tokio::time::advance(Duration::from_secs(3)).await;
        settle().await;
        assert!(!waiter.is_finished());
        residency.resident.lock().unwrap().insert("m".into());
        tokio::time::advance(RECHECK_INTERVAL).await;
        assert!(waiter.await.unwrap().is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn chunk_size_limits_in_flight_until_permits_drop() {
        let residency = Arc::new(FakeResidency::default());
        residency.resident.lock().unwrap().insert("m".into());
        let q = queue(&residency, config());
        let first = q.wait("m", Some(Duration::from_secs(300))).await.unwrap();
        let _second = q.wait("m", Some(Duration::from_secs(300))).await.unwrap();
        let third = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(300))).await }
        });
        settle().await;
        tokio::time::advance(Duration::from_secs(10)).await;
        settle().await;
        assert!(!third.is_finished());
        drop(first);
        settle().await;
        assert!(third.await.unwrap().is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn overdue_request_ignores_chunk_limit() {
        let residency = Arc::new(FakeResidency::default());
        residency.resident.lock().unwrap().insert("m".into());
        let q = queue(&residency, config());
        let _a = q.wait("m", Some(Duration::from_secs(300))).await.unwrap();
        let _b = q.wait("m", Some(Duration::from_secs(300))).await.unwrap();
        let start = Instant::now();
        let c = q.wait("m", Some(Duration::from_secs(20))).await;
        assert!(c.is_some());
        assert_eq!(start.elapsed(), Duration::from_secs(20));
        assert_eq!(q.stats()[0].in_flight, 3);
    }

    #[tokio::test(start_paused = true)]
    async fn dropped_waiter_is_removed() {
        let residency = Arc::new(FakeResidency::default());
        let q = queue(&residency, config());
        let waiter = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(600))).await }
        });
        settle().await;
        assert_eq!(q.stats()[0].waiting, 1);
        waiter.abort();
        let _ = waiter.await;
        assert!(q.stats().is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn waiters_present_at_swap_decision_are_released_together() {
        let residency = Arc::new(FakeResidency::default());
        let mut cfg = config();
        cfg.min_swap_tasks = 100;
        cfg.chunk_size = 10;
        let q = queue(&residency, cfg);
        let early = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(600))).await }
        });
        settle().await;
        tokio::time::advance(Duration::from_secs(100)).await;
        settle().await;
        let late = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(600))).await }
        });
        settle().await;
        // At 120 s the early request's accumulate window fires; both join the swap.
        tokio::time::advance(Duration::from_secs(20)).await;
        settle().await;
        assert!(early.await.unwrap().is_some());
        assert!(late.await.unwrap().is_some());
    }

    #[tokio::test(start_paused = true)]
    async fn sleeping_host_request_waits_for_group_rule_instead_of_waking_at_once() {
        let residency = Arc::new(FakeResidency::default());
        residency.asleep.lock().unwrap().insert("m".into());
        let q = queue(&residency, config());
        let start = Instant::now();
        // Alone, it waits out max_accumulate (120 s) before being released to wake the host.
        assert!(q.wait("m", Some(Duration::from_secs(600))).await.is_some());
        assert_eq!(start.elapsed(), Duration::from_secs(120));
    }

    #[tokio::test(start_paused = true)]
    async fn sleeping_host_request_goes_when_model_appears_loaded() {
        let residency = Arc::new(FakeResidency::default());
        residency.asleep.lock().unwrap().insert("m".into());
        let q = queue(&residency, config());
        let waiter = tokio::spawn({
            let q = q.clone();
            async move { q.wait("m", Some(Duration::from_secs(600))).await }
        });
        settle().await;
        assert_eq!(q.stats()[0].model, "asleep:m");
        tokio::time::advance(Duration::from_secs(5)).await;
        settle().await;
        assert!(!waiter.is_finished());
        // Another caller woke the host and loaded the model.
        residency.asleep.lock().unwrap().clear();
        residency.resident.lock().unwrap().insert("m".into());
        tokio::time::advance(RECHECK_INTERVAL).await;
        assert!(waiter.await.unwrap().is_some());
    }

    #[test]
    fn max_wait_for_prefers_header_then_key_then_class() {
        let mut config = crate::test_util::test_config();
        config.models.vision = vec!["siglip2-base".into()];
        config.deferred.max_sync_wait_secs = 600;
        config
            .deferred
            .key_default_wait_secs
            .insert("sct".into(), 300);
        config
            .deferred
            .class_default_wait_secs
            .insert("vision".into(), 120);
        let secs = |s| Some(Duration::from_secs(s));
        let none = HeaderMap::new();

        // No header: the key's default, else the model class's.
        assert_eq!(
            max_wait_for(&config, &none, Some("ScT"), "llama3"),
            secs(300)
        );
        assert_eq!(
            max_wait_for(&config, &none, Some("ScT"), "siglip2-base"),
            secs(300)
        );
        assert_eq!(
            max_wait_for(&config, &none, Some("other"), "SIGLIP2-BASE"),
            secs(120)
        );
        assert_eq!(
            max_wait_for(&config, &none, None, "class:vision"),
            secs(120)
        );
        // Unlisted key, unlisted class: unchanged behaviour, never deferred.
        assert_eq!(max_wait_for(&config, &none, Some("other"), "llama3"), None);
        assert_eq!(max_wait_for(&config, &none, None, "class:fast"), None);

        // A header always wins; 0 opts out of any default.
        let mut headers = HeaderMap::new();
        headers.insert(MAX_WAIT_HEADER, HeaderValue::from_static("0"));
        assert_eq!(
            max_wait_for(&config, &headers, Some("ScT"), "siglip2-base"),
            secs(0)
        );
        headers.insert(MAX_WAIT_HEADER, HeaderValue::from_static("30"));
        assert_eq!(max_wait_for(&config, &headers, None, "llama3"), secs(30));
    }

    #[test]
    fn header_parsing() {
        let mut headers = HeaderMap::new();
        assert_eq!(max_wait_from_headers(&headers), None);
        headers.insert(MAX_WAIT_HEADER, HeaderValue::from_static("300"));
        assert_eq!(
            max_wait_from_headers(&headers),
            Some(Duration::from_secs(300))
        );
        headers.insert(MAX_WAIT_HEADER, HeaderValue::from_static("soon"));
        assert_eq!(max_wait_from_headers(&headers), None);
    }

    async fn call(
        policy: MaxWaitPolicy,
        header: Option<&str>,
    ) -> (StatusCode, Option<String>, Option<String>) {
        use simple_server::web::{body::Body, routing::post, Router};
        use tower::ServiceExt;

        let app = Router::new()
            .route(
                "/x",
                post(|headers: HeaderMap| async move {
                    headers
                        .get(MAX_WAIT_HEADER)
                        .map(|v| v.to_str().unwrap().to_string())
                        .unwrap_or_default()
                }),
            )
            .layer(simple_server::web::middleware::from_fn_with_state(
                policy,
                max_wait_middleware,
            ));
        let mut request = simple_server::web::http::Request::post("/x");
        if let Some(value) = header {
            request = request.header(MAX_WAIT_HEADER, value);
        }
        let response = app
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let applied = response
            .headers()
            .get(MAX_WAIT_APPLIED_HEADER)
            .map(|v| v.to_str().unwrap().to_string());
        let body = simple_server::web::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let seen = String::from_utf8(body.to_vec()).unwrap();
        (status, applied, (!seen.is_empty()).then_some(seen))
    }

    #[tokio::test]
    async fn middleware_leaves_requests_without_header_untouched() {
        let policy = MaxWaitPolicy {
            cap_secs: Some(600),
        };
        assert_eq!(call(policy, None).await, (StatusCode::OK, None, None));
    }

    #[tokio::test]
    async fn middleware_clamps_and_echoes_applied_wait() {
        let policy = MaxWaitPolicy {
            cap_secs: Some(600),
        };
        let ok = |v: &str| (StatusCode::OK, Some(v.to_string()), Some(v.to_string()));
        assert_eq!(call(policy, Some("300")).await, ok("300"));
        assert_eq!(call(policy, Some("3600")).await, ok("600"));
        assert_eq!(call(policy, Some("0")).await, ok("0"));
    }

    #[tokio::test]
    async fn middleware_applies_zero_when_disabled() {
        let policy = MaxWaitPolicy { cap_secs: None };
        assert_eq!(
            call(policy, Some("300")).await,
            (StatusCode::OK, Some("0".into()), Some("0".into()))
        );
    }

    #[tokio::test]
    async fn middleware_rejects_invalid_values() {
        let policy = MaxWaitPolicy {
            cap_secs: Some(600),
        };
        for value in ["soon", "-5", "1.5"] {
            assert_eq!(call(policy, Some(value)).await.0, StatusCode::BAD_REQUEST);
        }
    }
}
