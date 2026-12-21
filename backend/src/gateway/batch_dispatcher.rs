//! Batch dispatcher for processing queued requests.
//!
//! The dispatcher runs an async loop that monitors the batch queue and
//! dispatches requests to runners when batches are ready.

use std::sync::Arc;
use std::time::Duration;

use tracing::Instrument;

use super::batch_queue::{BatchQueue, BatchedResponse, RequestBatch};
use super::{AffinityDecision, InferenceRouter, RouterError, RouterTelemetry, RunnerRegistry};

/// Batch dispatcher that processes queued requests.
pub struct BatchDispatcher {
    wake_service: Option<Arc<crate::wol::WakeService>>,
    tasks: simple_server::tasks::WorkTracker,
    queue: Arc<BatchQueue>,
    registry: Arc<RunnerRegistry>,
    router: Arc<InferenceRouter>,
    telemetry: Arc<RouterTelemetry>,
}

impl BatchDispatcher {
    /// Create a new batch dispatcher.
    pub fn new(
        queue: Arc<BatchQueue>,
        registry: Arc<RunnerRegistry>,
        router: Arc<InferenceRouter>,
        telemetry: Arc<RouterTelemetry>,
    ) -> Self {
        Self {
            wake_service: None,
            tasks: simple_server::tasks::WorkTracker::new(),
            queue,
            registry,
            router,
            telemetry,
        }
    }

    pub fn with_wake_service(mut self, service: Arc<crate::wol::WakeService>) -> Self {
        self.wake_service = Some(service);
        self
    }

    /// Run the dispatcher loop.
    ///
    /// This method runs indefinitely, processing batches as they become ready.
    pub async fn run(&self) {
        self.run_until_shutdown(simple_server::lifecycle::Shutdown::new())
            .await;
    }

    /// The caller stops dispatch only after HTTP consumers have drained.
    pub async fn run_until_shutdown(&self, stop: simple_server::lifecycle::Shutdown) {
        let notify = self.queue.notifier();
        let check_interval = Duration::from_millis(10);

        loop {
            // Wait for notification or timeout (for periodic timeout-based dispatch)
            tokio::select! {
                biased;
                _ = stop.requested() => break,
                _ = notify.notified() => {
                    // New request added, check all models
                }
                _ = tokio::time::sleep(check_interval) => {
                    // Periodic check for timeout-based dispatch
                }
            }

            // Try to dispatch for all pending models
            if let Err(e) = self.try_dispatch_all().await {
                tracing::warn!("Batch dispatch error: {}", e);
            }
        }
        self.tasks.close();
        self.tasks.wait().await;
    }

    /// Try to dispatch batches for all pending models.
    async fn try_dispatch_all(&self) -> Result<(), RouterError> {
        let models = self.queue.pending_models().await;

        for model in models {
            if let Err(e) = self.try_dispatch(&model).await {
                tracing::warn!("Failed to dispatch batch for model {}: {}", model, e);
            }
        }

        Ok(())
    }

    /// Try to dispatch a batch for a specific model.
    async fn try_dispatch(&self, model: &str) -> Result<(), RouterError> {
        let (batch_size, runners_saturated) = self.get_runner_batch_state(model).await;

        if !self
            .queue
            .should_dispatch(model, batch_size, runners_saturated)
            .await
        {
            return Ok(());
        }

        // Take the batch
        let batch = match self.queue.take_batch(model, batch_size).await {
            Some(b) => b,
            None => return Ok(()),
        };

        tracing::info!(
            "Dispatching batch of {} requests for model {} (max_batch_size={}, runners_saturated={})",
            batch.requests.len(),
            model,
            batch_size,
            runners_saturated
        );

        // Dispatch the batch
        self.dispatch_batch(batch).await
    }

    /// Get the model-specific dispatch cap and whether all compatible runner
    /// capacity is currently occupied.
    async fn get_runner_batch_state(&self, model: &str) -> (u32, bool) {
        let runners = self.registry.with_model(model).await;
        let runners_saturated = !runners.is_empty()
            && runners.iter().all(|runner| {
                let capacity = runner.batch_size_for_model(model).max(1) as usize;
                runner.active_requests_for_capacity(model) >= capacity
            });

        // Status/model discovery can change on any heartbeat, not only reconnect.
        let max_batch_size = runners
            .iter()
            .map(|runner| runner.batch_size_for_model(model))
            .max()
            .unwrap_or(1);
        (max_batch_size, runners_saturated)
    }

    /// Dispatch a batch of queued requests.
    async fn dispatch_batch(&self, batch: RequestBatch) -> Result<(), RouterError> {
        let model = batch.model;
        let mut first_error = None;

        for mut queued in batch.requests {
            if queued.response_tx.is_closed() {
                continue;
            }
            let guard = match self
                .tasks
                .try_acquire(format!("batch:{}", queued.request_id))
            {
                Ok(guard) => guard,
                Err(error) => {
                    let message = format!("batch dispatcher admission closed: {error}");
                    first_error.get_or_insert_with(|| message.clone());
                    let _ = queued
                        .response_tx
                        .send(Err(RouterError::ConnectionFailed(message)));
                    continue;
                }
            };
            let plan = match self
                .router
                .plan_queued_request(
                    &queued.requested_selector,
                    &model,
                    queued.class_hint,
                    queued.affinity.clone(),
                )
                .await
            {
                Ok(plan) => plan,
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err.to_string());
                    }
                    let _ = queued.response_tx.send(Err(err));
                    continue;
                }
            };

            let reserved = match self.router.reserve_plan(plan).await {
                Ok(reserved) => reserved,
                Err(RouterError::StalePlan) => {
                    let retry = self
                        .router
                        .plan_queued_request(
                            &queued.requested_selector,
                            &model,
                            queued.class_hint,
                            queued.affinity.clone(),
                        )
                        .await;
                    match retry {
                        Ok(plan) => match self.router.reserve_plan(plan).await {
                            Ok(reserved) => reserved,
                            Err(error) => {
                                let _ = queued.response_tx.send(Err(error));
                                continue;
                            }
                        },
                        Err(error) => {
                            let _ = queued.response_tx.send(Err(error));
                            continue;
                        }
                    }
                }
                Err(error) => {
                    let _ = queued.response_tx.send(Err(error));
                    continue;
                }
            };
            let runner_id = reserved.plan.runner.id.clone();
            let resolved_model = reserved.plan.resolved_model.clone();

            if !matches!(
                reserved.plan.affinity_decision,
                AffinityDecision::Unkeyed | AffinityDecision::Disabled
            ) {
                self.telemetry
                    .emit(
                        reserved.plan.affinity_decision.as_str(),
                        format!(
                            "Cache affinity decision: {}",
                            reserved.plan.affinity_decision.as_str()
                        ),
                        Some(queued.request_id.clone()),
                        Some(runner_id.clone()),
                        Some(resolved_model.clone()),
                    )
                    .await;
            }

            tracing::info!(
                "Dispatching queued request for model {} to runner {} (loaded={})",
                resolved_model,
                runner_id,
                reserved.plan.runner.has_model_or_alias(&resolved_model)
            );

            let activity = self
                .wake_service
                .as_ref()
                .map(|service| service.keep_runner_awake(runner_id.clone()));
            let router = self.router.clone();
            let span = tracing::info_span!("queued_chat", request_id = %queued.request_id);
            tracing::info!(parent: &span, queue_ms = queued.enqueued_at.elapsed().as_millis() as u64,
                %runner_id, %resolved_model, "Gateway queue dispatch");
            tokio::spawn(async move {
                let _guard = guard;
                let _activity = activity;
                let result = tokio::select! {
                    biased;
                    _ = queued.response_tx.closed() => return,
                    result = router.execute_chat_plan::<_, simple_ai_common::ChatCompletionResponse>(
                        reserved, &queued.request,
                    ) => result,
                };

                let response = match result {
                    Ok(routed) => Ok(BatchedResponse {
                        model_revision: routed.model_revision.clone(),
                        response: routed.response,
                        runner_id: routed.runner_id,
                        resolved_model: routed.resolved_model,
                    }),
                    Err(e) => Err(e),
                };

                // Send response back to caller (ignore if receiver dropped)
                tracing::info!(total_ms = queued.enqueued_at.elapsed().as_millis() as u64,
                    success = response.is_ok(), "Gateway queued response complete");
                let _ = queued.response_tx.send(response);
            }.instrument(span));
        }

        if let Some(error) = first_error {
            return Err(RouterError::ConnectionFailed(error));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::batch_queue::BatchQueueConfig;
    use simple_ai_common::{
        ChatCompletionResponse, ChatMessage, EngineStatus, ModelInfo, RunnerHealth, RunnerStatus,
    };
    use simple_server::web::{extract::State, routing::post, Json, Router};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn test_dispatcher_creation() {
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let router = create_test_router(registry.clone());
        let _dispatcher =
            BatchDispatcher::new(queue, registry, router, Arc::new(RouterTelemetry::new()));
    }

    fn create_test_router(registry: Arc<RunnerRegistry>) -> Arc<InferenceRouter> {
        let test_db_path = ":memory:";
        let audit_logger = Arc::new(crate::audit::AuditLogger::new(test_db_path).unwrap());
        Arc::new(InferenceRouter::new(
            registry,
            crate::config::ModelsConfig::default(),
            crate::config::RoutingConfig::default(),
            audit_logger,
        ))
    }

    fn create_test_request() -> simple_ai_common::ChatCompletionRequest {
        simple_ai_common::ChatCompletionRequest {
            response_format: None,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some("Hello".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
            model: None,
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            tools: None,
            stream: None,
            prompt_cache_key: None,
        }
    }

    fn create_test_status(model: &str, batch_size: u32) -> RunnerStatus {
        create_test_status_with_loaded(model, batch_size, true)
    }

    fn create_test_status_with_loaded(model: &str, batch_size: u32, loaded: bool) -> RunnerStatus {
        RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            engines: vec![EngineStatus {
                engine_type: "test".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: if loaded {
                    vec![model.to_string()]
                } else {
                    vec![]
                },
                available_models: vec![ModelInfo {
                    revision: None,
                    id: model.to_string(),
                    name: model.to_string(),
                    size_bytes: None,
                    parameter_count: None,
                    context_length: None,
                    quantization: None,
                    modified_at: None,
                    reasoning: None,
                }],
                error: None,
                batch_size,
                prompt_cache: None,
            }],
            metrics: None,
            model_aliases: std::collections::HashMap::new(),
        }
    }

    fn create_multi_engine_status() -> RunnerStatus {
        let engine = |engine_type: &str, model: &str, batch_size: u32| EngineStatus {
            engine_type: engine_type.to_string(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec![model.to_string()],
            available_models: vec![ModelInfo {
                revision: None,
                id: model.to_string(),
                name: model.to_string(),
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }],
            error: None,
            batch_size,
            prompt_cache: None,
        };

        RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            engines: vec![
                engine("llama_cpp", "model-a", 4),
                engine("vllm", "model-b", 32),
            ],
            metrics: None,
            model_aliases: std::collections::HashMap::new(),
        }
    }

    #[tokio::test]
    async fn test_batch_state_uses_serving_engine_and_live_saturation() {
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_multi_engine_status(),
                None,
                tx,
                None,
            )
            .await;
        let dispatcher = BatchDispatcher::new(
            queue,
            registry.clone(),
            create_test_router(registry.clone()),
            Arc::new(RouterTelemetry::new()),
        );

        assert_eq!(
            dispatcher.get_runner_batch_state("model-a").await,
            (4, false)
        );
        assert_eq!(
            dispatcher.get_runner_batch_state("model-b").await,
            (32, false)
        );

        for _ in 0..4 {
            registry.increment_requests("runner-1").await;
        }
        assert_eq!(
            dispatcher.get_runner_batch_state("model-a").await,
            (4, true)
        );
        assert_eq!(
            dispatcher.get_runner_batch_state("model-b").await,
            (32, false)
        );
    }

    async fn chat_handler(
        State(counter): State<Arc<AtomicUsize>>,
        Json(_request): Json<serde_json::Value>,
    ) -> Json<ChatCompletionResponse> {
        counter.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        Json(ChatCompletionResponse::new(
            "model-a".to_string(),
            ChatMessage {
                role: "assistant".to_string(),
                content: Some("ok".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Some("stop".to_string()),
        ))
    }

    async fn start_test_runner(counter: Arc<AtomicUsize>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/v1/chat/completions", post(chat_handler))
            .with_state(counter);

        tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });

        format!("http://{}", addr)
    }

    #[tokio::test]
    async fn abandoned_batch_requests_do_not_dispatch_and_cancel_active_proxy() {
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let started = Arc::new(tokio::sync::Notify::new());
        let signal = started.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move || {
                let signal = signal.clone();
                async move {
                    signal.notify_one();
                    std::future::pending::<()>().await;
                    Json(serde_json::json!({}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(simple_server::web::serve(
            listener,
            app,
            simple_server::lifecycle::Shutdown::new(),
        ));
        let (tx, mut commands) = mpsc::channel(32);
        registry
            .register(
                "runner".into(),
                "runner".into(),
                None,
                create_test_status_with_loaded("model-a", 4, false),
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let dispatcher = BatchDispatcher::new(
            queue.clone(),
            registry.clone(),
            create_test_router(registry.clone()),
            Arc::new(RouterTelemetry::new()),
        );
        let abandoned = queue.enqueue("model-a".into(), create_test_request()).await;
        let batch = queue.take_batch("model-a", 4).await.unwrap();
        drop(abandoned);
        dispatcher.dispatch_batch(batch).await.unwrap();
        assert_eq!(registry.get_active_requests("runner").await, 0);
        assert!(
            tokio::time::timeout(Duration::from_millis(10), started.notified())
                .await
                .is_err()
        );

        let active = queue.enqueue("model-a".into(), create_test_request()).await;
        dispatcher
            .dispatch_batch(queue.take_batch("model-a", 4).await.unwrap())
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), started.notified())
            .await
            .unwrap();
        assert_eq!(registry.get_active_requests("runner").await, 1);
        drop(active);
        tokio::time::timeout(Duration::from_secs(2), async {
            while registry.get_active_requests("runner").await != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("abandoned batch must cancel upstream and release capacity");
        assert!(
            commands.try_recv().is_err(),
            "cold HTTP dispatch must not send LoadModel"
        );
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn live_capacity_dispatches_64_requests_concurrently() {
        use simple_server::web::extract::State;
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let dispatcher = Arc::new(BatchDispatcher::new(
            queue.clone(),
            registry.clone(),
            create_test_router(registry.clone()),
            Arc::new(RouterTelemetry::new()),
        ));
        // Query before discovery: fallback capacity must not stick at one.
        assert_eq!(
            dispatcher.get_runner_batch_state("model-a").await,
            (1, false)
        );
        let peak = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        // The runner answers none of them until all 64 are in flight at once,
        // so the requests complete only if the gateway dispatches them
        // concurrently. No wall-clock bound: a slow host only makes it slower.
        let all_in_flight = Arc::new(tokio::sync::Barrier::new(64));
        type RunnerState = (
            Arc<AtomicUsize>,
            Arc<AtomicUsize>,
            Arc<tokio::sync::Barrier>,
        );
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post(
                    |State((active, peak, all_in_flight)): State<RunnerState>| async move {
                        let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(count, Ordering::SeqCst);
                        all_in_flight.wait().await;
                        active.fetch_sub(1, Ordering::SeqCst);
                        Json(ChatCompletionResponse::new(
                            "model-a".into(),
                            ChatMessage {
                                role: "assistant".into(),
                                content: Some("ok".into()),
                                tool_calls: None,
                                tool_call_id: None,
                                reasoning_content: None,
                            },
                            Some("stop".into()),
                        ))
                    },
                ),
            )
            .with_state((active, peak.clone(), all_in_flight));
        let listener = simple_server::http::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = simple_server::lifecycle::Shutdown::new();
        let server = tokio::spawn(simple_server::web::serve(listener, app, stop.clone()));
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner".into(),
                "runner".into(),
                None,
                create_test_status("model-a", 256),
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        assert_eq!(
            dispatcher.get_runner_batch_state("model-a").await,
            (256, false)
        );
        registry
            .update_status("runner", create_test_status("model-a", 128))
            .await;
        assert_eq!(
            dispatcher.get_runner_batch_state("model-a").await,
            (128, false)
        );
        let receivers = futures_util::future::join_all(
            (0..64).map(|_| queue.enqueue("model-a".into(), create_test_request())),
        )
        .await;
        // Model the synchronous audit observer/disk contention present in the
        // production chat handler: the first response write blocks its thread
        // until every gateway request has been answered. A single-thread
        // runtime makes starvation deterministic: were audit I/O on the
        // runtime thread, nothing could be dispatched while it blocks, and it
        // would give up waiting instead of being released.
        let audit = Arc::new(crate::audit::AuditLogger::new(":memory:").unwrap());
        let user = audit.find_or_create_user("audit-load", None).unwrap();
        let request = crate::models::request::Request::new(user.id, "/test".into());
        let request_id = audit.log_request(&request).unwrap();
        let (blocked_tx, blocked_rx) = tokio::sync::oneshot::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let blocked_tx = std::sync::Mutex::new(Some(blocked_tx));
        let release_rx = std::sync::Mutex::new(release_rx);
        let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let released_by_test = released.clone();
        audit.set_response_observer(Box::new(move |_| {
            let Some(blocked) = blocked_tx.lock().unwrap().take() else {
                return;
            };
            let _ = blocked.send(());
            // A hang guard, not a speed bound: only a starved runtime waits it out.
            let answered = release_rx
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(60))
                .is_ok();
            released_by_test.store(answered, Ordering::SeqCst);
        }));
        let audit_task = tokio::spawn(async move {
            futures_util::future::join_all((0..64).map(|_| {
                let audit = audit.clone();
                let request_id = request_id.clone();
                async move {
                    audit
                        .log_response_async(&crate::models::request::Response::new(request_id, 200))
                        .await
                        .unwrap();
                }
            }))
            .await;
        });
        blocked_rx.await.unwrap();
        let dispatch_stop = stop.clone();
        let dispatch_task =
            tokio::spawn(async move { dispatcher.run_until_shutdown(dispatch_stop).await });
        tokio::time::timeout(Duration::from_secs(60), async {
            for receiver in receivers {
                receiver.await.unwrap().unwrap();
            }
        })
        .await
        .expect("gateway must dispatch the 64 HTTP requests concurrently");
        // Fails only if the observer already gave up, which the assert reports.
        let _ = release_tx.send(());
        audit_task.await.unwrap();
        assert!(
            released.load(Ordering::SeqCst),
            "provider responses must be polled while audit I/O blocks its thread"
        );
        assert_eq!(peak.load(Ordering::SeqCst), 64);
        stop.request();
        dispatch_task.await.unwrap();
        server.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn test_dispatch_batch_distributes_across_runners() {
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let runner_1_count = Arc::new(AtomicUsize::new(0));
        let runner_2_count = Arc::new(AtomicUsize::new(0));
        let runner_1_url = start_test_runner(runner_1_count.clone()).await;
        let runner_2_url = start_test_runner(runner_2_count.clone()).await;

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status("model-a", 4),
                Some(runner_1_url),
                tx1,
                None,
            )
            .await;
        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status("model-a", 4),
                Some(runner_2_url),
                tx2,
                None,
            )
            .await;

        let dispatcher = BatchDispatcher::new(
            queue.clone(),
            registry.clone(),
            create_test_router(registry.clone()),
            Arc::new(RouterTelemetry::new()),
        );
        let receivers: Vec<_> = futures_util::future::join_all(
            (0..4).map(|_| queue.enqueue("model-a".to_string(), create_test_request())),
        )
        .await;

        let batch = queue.take_batch("model-a", 4).await.unwrap();
        dispatcher.dispatch_batch(batch).await.unwrap();

        // Shutdown must join already-dispatched requests even before callers
        // start polling their responses (including abandoned HTTP consumers).
        let stop = simple_server::lifecycle::Shutdown::new();
        stop.request();
        tokio::time::timeout(Duration::from_secs(5), dispatcher.run_until_shutdown(stop))
            .await
            .unwrap();
        assert_eq!(runner_1_count.load(Ordering::SeqCst), 2);
        assert_eq!(runner_2_count.load(Ordering::SeqCst), 2);
        assert_eq!(registry.get_active_requests("runner-1").await, 0);
        assert_eq!(registry.get_active_requests("runner-2").await, 0);

        let mut handled_by = Vec::new();
        for receiver in receivers {
            handled_by.push(receiver.await.unwrap().unwrap().runner_id);
        }

        assert_eq!(runner_1_count.load(Ordering::SeqCst), 2);
        assert_eq!(runner_2_count.load(Ordering::SeqCst), 2);
        assert_eq!(registry.get_active_requests("runner-1").await, 0);
        assert_eq!(registry.get_active_requests("runner-2").await, 0);
        assert_eq!(handled_by.iter().filter(|id| *id == "runner-1").count(), 2);
        assert_eq!(handled_by.iter().filter(|id| *id == "runner-2").count(), 2);

        // A stopped dispatcher must reject the caller explicitly without
        // reserving runner capacity or issuing another outbound request.
        let late = queue
            .enqueue("model-a".to_string(), create_test_request())
            .await;
        let batch = queue.take_batch("model-a", 1).await.unwrap();
        assert!(dispatcher.dispatch_batch(batch).await.is_err());
        assert!(matches!(
            late.await.unwrap(),
            Err(RouterError::ConnectionFailed(_))
        ));
        assert_eq!(runner_1_count.load(Ordering::SeqCst), 2);
        assert_eq!(runner_2_count.load(Ordering::SeqCst), 2);
        assert_eq!(registry.get_active_requests("runner-1").await, 0);
        assert_eq!(registry.get_active_requests("runner-2").await, 0);
    }

    #[tokio::test]
    async fn test_single_request_batches_can_run_concurrently_on_compatible_runners() {
        let queue = Arc::new(BatchQueue::new(BatchQueueConfig::default()));
        let registry = Arc::new(RunnerRegistry::new());
        let runner_1_count = Arc::new(AtomicUsize::new(0));
        let runner_2_count = Arc::new(AtomicUsize::new(0));
        let runner_1_url = start_test_runner(runner_1_count.clone()).await;
        let runner_2_url = start_test_runner(runner_2_count.clone()).await;

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status_with_loaded("model-a", 1, true),
                Some(runner_1_url),
                tx1,
                None,
            )
            .await;
        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status_with_loaded("model-a", 1, true),
                Some(runner_2_url),
                tx2,
                None,
            )
            .await;

        let dispatcher = BatchDispatcher::new(
            queue.clone(),
            registry.clone(),
            create_test_router(registry.clone()),
            Arc::new(RouterTelemetry::new()),
        );
        let rx1 = queue
            .enqueue("model-a".to_string(), create_test_request())
            .await;
        let rx2 = queue
            .enqueue("model-a".to_string(), create_test_request())
            .await;

        let batch = queue.take_batch("model-a", 1).await.unwrap();
        dispatcher.dispatch_batch(batch).await.unwrap();
        let batch = queue.take_batch("model-a", 1).await.unwrap();
        dispatcher.dispatch_batch(batch).await.unwrap();

        let runner_1 = rx1.await.unwrap().unwrap().runner_id;
        let runner_2 = rx2.await.unwrap().unwrap().runner_id;

        assert_ne!(runner_1, runner_2);
        assert!(["runner-1", "runner-2"].contains(&runner_1.as_str()));
        assert!(["runner-1", "runner-2"].contains(&runner_2.as_str()));
        assert_eq!(runner_1_count.load(Ordering::SeqCst), 1);
        assert_eq!(runner_2_count.load(Ordering::SeqCst), 1);
        assert_eq!(registry.get_active_requests("runner-1").await, 0);
        assert_eq!(registry.get_active_requests("runner-2").await, 0);
    }
}
