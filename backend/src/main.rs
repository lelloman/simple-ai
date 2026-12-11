mod logging_setup;
use simple_ai_backend::audit::AuditLogger;
use simple_ai_backend::auth::JwksClient;
use simple_ai_backend::circuit_breaker::CircuitBreaker;
use simple_ai_backend::config::Config;
use simple_ai_backend::gateway::{
    ws_handler, BatchDispatcher, BatchQueue, BatchQueueConfig, InferenceRouter, RequestScheduler,
    RouterTelemetry, RunnerEvent, RunnerRegistry, WsState,
};
use simple_ai_backend::llm::OllamaClient;
use simple_ai_backend::wol::WakeService;
use simple_ai_backend::AppState;
use simple_server::web::response::Html;
use simple_server::web::routing::get;
use std::sync::Arc;

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("Service failed: {error}");
        // A timed-out blocking operation must not extend runtime teardown forever.
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    use simple_server::lifecycle::{Lifecycle, Shutdown, ShutdownOptions, Signals};
    let signals = Signals::install()?;
    let mut lifecycle = Lifecycle::new(ShutdownOptions {
        grace_period: std::time::Duration::from_secs(30),
    });
    // Keep request-serving workers alive until HTTP has finished draining.
    let workers_stop = Shutdown::new();
    let config = Config::load()?;

    logging_setup::init(
        tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| config.logging.level.clone().into()),
        false,
        false,
    )
    .map_err(|error| -> Box<dyn std::error::Error> { error })?;

    tracing::info!("Starting SimpleAI API Gateway");

    let jwks_client = JwksClient::new(&config.oidc).await?;
    let ollama_client = OllamaClient::new(&config.ollama.base_url, &config.ollama.model);
    let audit_logger = Arc::new(AuditLogger::open(
        &config.database.url,
        config.database.accounts_url.as_deref(),
    )?);

    let mut lang_detector = fasttext::FastText::default();
    lang_detector
        .load_model(&config.language.model_path)
        .map_err(|e| format!("Failed to load language model: {}", e))?;
    tracing::info!(
        "Loaded language detection model from {}",
        config.language.model_path
    );

    // Initialize gateway components
    let runner_registry = Arc::new(RunnerRegistry::new());
    match audit_logger.get_all_runners() {
        Ok(runners) => {
            for runner in runners {
                runner_registry.install_state(runner.id, runner.state).await;
            }
        }
        Err(error) => tracing::warn!(%error, "Failed to load persisted runner states"),
    }
    // Initialize circuit breaker
    let circuit_breaker = Arc::new(CircuitBreaker::new(
        config.gateway.circuit_breaker_threshold,
        config.gateway.circuit_breaker_recovery_secs,
    ));
    if config.gateway.circuit_breaker_threshold > 0 {
        tracing::info!(
            "Circuit breaker enabled (threshold: {}, recovery: {}s)",
            config.gateway.circuit_breaker_threshold,
            config.gateway.circuit_breaker_recovery_secs,
        );
    }

    let inference_router = Arc::new(
        InferenceRouter::new(
            runner_registry.clone(),
            config.models.clone(),
            config.routing.clone(),
            audit_logger.clone(),
        )
        .with_circuit_breaker(circuit_breaker.clone()),
    );

    {
        let affinity_store = inference_router.affinity_store().clone();
        let registry = runner_registry.clone();
        let mut runner_events = runner_registry.subscribe_events();
        let mut circuit_events = circuit_breaker.subscribe();
        let stop = workers_stop.clone();
        lifecycle.service("affinity-events", async move {
            loop {
                tokio::select! {
                    biased;
                    _ = stop.requested() => break,
                    event = runner_events.recv() => match event {
                        Ok(RunnerEvent::Disconnected { runner_id }) => {
                            let removed = affinity_store.invalidate_runner_id(&runner_id);
                            affinity_store.metrics().record_removals(
                                simple_ai_backend::gateway::AffinityRemovalReason::RunnerDisconnected,
                                removed,
                            );
                        }
                        Ok(RunnerEvent::StatusChanged { runner_id, loaded_models, .. }) => {
                            if let Some(runner) = registry.get(&runner_id).await {
                                if runner.is_dispatchable() {
                                    let removed = affinity_store.invalidate_unloaded_models(
                                        &runner_id,
                                        runner.generation,
                                        &loaded_models,
                                    );
                                    affinity_store.metrics().record_removals(
                                        simple_ai_backend::gateway::AffinityRemovalReason::ModelUnloaded,
                                        removed,
                                    );
                                } else {
                                    let removed = affinity_store.invalidate_runner(&runner_id, runner.generation);
                                    affinity_store.metrics().record_removals(
                                        simple_ai_backend::gateway::AffinityRemovalReason::RunnerUnhealthy,
                                        removed,
                                    );
                                }
                            }
                        }
                        Ok(RunnerEvent::StateChanged { runner_id, .. }) => {
                            if let Some(runner) = registry.get(&runner_id).await {
                                let removed = affinity_store.invalidate_runner(&runner_id, runner.generation);
                                affinity_store.metrics().record_removals(
                                    simple_ai_backend::gateway::AffinityRemovalReason::RunnerDisabled,
                                    removed,
                                );
                            }
                        }
                        Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    },
                    event = circuit_events.recv() => match event {
                        Ok(simple_ai_backend::CircuitEvent::Opened { key }) => {
                            let removed = affinity_store.invalidate_runner_id(&key);
                            affinity_store.metrics().record_removals(
                                simple_ai_backend::gateway::AffinityRemovalReason::CircuitOpen,
                                removed,
                            );
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
            Ok::<(), std::io::Error>(())
        })?;
    }

    // Initialize wake service for on-demand runner waking
    let wake_service = Arc::new(WakeService::new(
        runner_registry.clone(),
        audit_logger.clone(),
        config.gateway.clone(),
        config.wol.clone(),
        config.models.clone(),
        config.routing.clone(),
    ));

    if config.gateway.enabled {
        tracing::info!("Gateway mode enabled - will accept runner connections");
        tracing::info!(
            "Smart routing enabled (queue_weight: {}, latency_weight: {})",
            config.routing.queue_weight,
            config.routing.latency_weight
        );
        if config.gateway.auto_wake_enabled {
            tracing::info!(
                "Auto-wake enabled - will wake runners on demand (timeout: {}s)",
                config.gateway.wake_timeout_secs
            );
            if config.routing.speculative_wake_enabled {
                tracing::info!(
                    "Speculative wake enabled - targets: {:?}",
                    config.routing.speculative_wake_targets
                );
            }
        }
    } else {
        tracing::info!("Gateway mode disabled - using direct Ollama connection");
    }

    // Create broadcast channel for request events (admin dashboard)
    let (request_events_tx, _) = tokio::sync::broadcast::channel(64);
    let router_telemetry = Arc::new(RouterTelemetry::new());

    // Initialize batch queue if batching is enabled
    let (batch_queue, batch_dispatcher) =
        if config.gateway.enabled && config.gateway.batching_enabled {
            let queue_config = BatchQueueConfig::new(
                config.gateway.batch_timeout_ms,
                config.gateway.batch_saturation_timeout_ms,
                config.gateway.min_batch_size,
            );
            let queue = Arc::new(BatchQueue::new(queue_config));

            // Create and spawn batch dispatcher (keep Arc for cache invalidation)
            let dispatcher = Arc::new(
                BatchDispatcher::new(
                    queue.clone(),
                    runner_registry.clone(),
                    inference_router.clone(),
                    router_telemetry.clone(),
                )
                .with_wake_service(wake_service.clone()),
            );
            let dispatcher_clone = dispatcher.clone();
            let stop = workers_stop.clone();
            lifecycle.service("batch-dispatcher", async move {
                dispatcher_clone.run_until_shutdown(stop).await;
                Ok::<(), std::io::Error>(())
            })?;

            tracing::info!(
            "Request batching enabled (timeout={}ms, saturation_timeout={}ms, min_batch_size={})",
            config.gateway.batch_timeout_ms,
            config.gateway.batch_saturation_timeout_ms,
            config.gateway.min_batch_size
        );

            (Some(queue), Some(dispatcher))
        } else {
            (None, None)
        };

    let mut request_scheduler = RequestScheduler::new(
        inference_router.clone(),
        runner_registry.clone(),
        wake_service.clone(),
        router_telemetry.clone(),
        batch_queue.clone(),
        config.routing.clone(),
    );
    let deferred_enabled = config.gateway.enabled && config.deferred.enabled;
    if deferred_enabled {
        let queue_config = simple_ai_backend::gateway::DeferredQueueConfig::from(&config.deferred);
        tracing::info!(?queue_config, "Deferred dispatch enabled");
        let unknown = config.deferred.unknown_default_wait_classes();
        if !unknown.is_empty() {
            tracing::warn!(
                ?unknown,
                "[deferred] class_default_wait_secs names unknown model classes; they are ignored"
            );
        }
        request_scheduler = request_scheduler.with_deferred(Arc::new(
            simple_ai_backend::gateway::DeferredQueue::new(
                queue_config,
                Box::new(
                    simple_ai_backend::gateway::RouterResidency::new(
                        inference_router.clone(),
                        runner_registry.clone(),
                    )
                    .with_wake_service(wake_service.clone()),
                ),
            ),
        ));
    }
    let request_scheduler = Arc::new(request_scheduler);

    // Advisory pressure levels: failures come from logged responses, waits from
    // the registry and router telemetry, sampled once per second.
    let pressure = Arc::new(simple_ai_backend::gateway::PressureTracker::new(
        config.pressure.clone(),
        config.models.clone(),
    ));
    {
        let pressure = pressure.clone();
        audit_logger
            .set_response_observer(Box::new(move |response| pressure.record_response(response)));
    }
    pressure.spawn_sampler(
        runner_registry.clone(),
        router_telemetry.clone(),
        audit_logger.clone(),
    );
    simple_ai_backend::audit::spawn_pruner(
        audit_logger.clone(),
        config.audit.body_retention_hours.clone(),
        config.audit.metadata_retention_days.clone(),
    );

    let jobs = if config.jobs.enabled {
        if !config.gateway.enabled {
            return Err("[jobs] enabled requires [gateway] enabled".into());
        }
        if !deferred_enabled {
            tracing::warn!(
                "Async jobs enabled without [deferred]: tasks run as soon as they are claimed, without grouping by model"
            );
        }
        let jobs = Arc::new(
            simple_ai_backend::jobs::JobService::open(config.jobs.clone())
                .map_err(|e| format!("cannot open job store: {e}"))?,
        );
        tracing::info!(
            database = %config.jobs.database_path,
            output_reserve_bytes = config.jobs.output_reserve_bytes,
            "Async jobs enabled"
        );
        Some(jobs)
    } else {
        None
    };

    let state = Arc::new(AppState {
        lan_local: Default::default(),
        config: config.clone(),
        jwks_client,
        ollama_client,
        audit_logger: audit_logger.clone(),
        lang_detector: tokio::sync::Mutex::new(lang_detector),
        runner_registry: runner_registry.clone(),
        inference_router,
        request_scheduler,
        wol_config: config.wol.clone(),
        wake_service,
        request_events: request_events_tx,
        request_cancellations: Arc::new(simple_ai_backend::RequestCancellationRegistry::new()),
        router_telemetry: router_telemetry.clone(),
        batch_queue,
        batch_dispatcher,
        circuit_breaker,
        pressure: pressure.clone(),
        jobs: jobs.clone(),
    });

    if let Some(jobs) = jobs {
        let state = state.clone();
        let stop = workers_stop.clone();
        lifecycle.service("job-executor", async move {
            simple_ai_backend::jobs::executor::run(state, jobs, stop).await;
            Ok::<(), std::io::Error>(())
        })?;
    }

    let cors = cors_policy();

    // Create WebSocket state for runner connections
    let ws_state = Arc::new(WsState {
        registry: runner_registry.clone(),
        auth_token: config.gateway.auth_token.clone(),
        audit_logger: audit_logger.clone(),
        batch_dispatcher: state.batch_dispatcher.clone(),
        liveness: Default::default(),
    });

    // Static admin UI HTML
    const ADMIN_UI_HTML: &str = include_str!("../static/admin.html");

    // Routes that honour X-Simple-AI-Max-Wait. Others ignore the header, as
    // before, and do not echo an applied wait.
    let deferrable_routes = simple_ai_backend::routes::chat::router(state.clone())
        .merge(simple_ai_backend::routes::responses::router(state.clone()))
        .merge(simple_ai_backend::routes::embeddings::router(state.clone()))
        .merge(simple_ai_backend::routes::summaries::router(state.clone()))
        .merge(simple_ai_backend::routes::extractions::router(
            state.clone(),
        ))
        .merge(simple_ai_backend::routes::translations::router(
            state.clone(),
        ))
        .merge(simple_ai_backend::routes::classifications::router(
            state.clone(),
        ))
        .merge(simple_ai_backend::routes::audio_embeddings::router(
            state.clone(),
        ))
        .merge(simple_ai_backend::routes::speech::router(state.clone()))
        .merge(simple_ai_backend::routes::vision::router(state.clone()))
        .layer(simple_server::web::middleware::from_fn_with_state(
            simple_ai_backend::gateway::deferred::MaxWaitPolicy {
                cap_secs: deferred_enabled.then_some(config.deferred.max_sync_wait_secs),
            },
            simple_ai_backend::gateway::deferred::max_wait_middleware,
        ));

    // Build /v1 routes, optionally with rate limiting
    let v1_routes = deferrable_routes
        .merge(simple_ai_backend::routes::decisions::router(state.clone()))
        .merge(simple_ai_backend::routes::jobs::router(state.clone()))
        .merge(simple_ai_backend::routes::extract::router(state.clone()))
        .merge(simple_ai_backend::routes::language::router(state.clone()))
        .merge(simple_ai_backend::routes::models::router(state.clone()))
        .merge(simple_ai_backend::routes::ocr::router(state.clone()))
        .merge(simple_ai_backend::routes::pressure::router(
            pressure.clone(),
        ))
        .layer(simple_server::web::middleware::from_fn_with_state(
            pressure.clone(),
            simple_ai_backend::routes::pressure::pressure_header_middleware,
        ));

    let v1_routes = if config.gateway.rate_limit_rpm > 0 {
        let limiter = Arc::new(simple_ai_backend::rate_limit::RateLimiter::new(
            config.gateway.rate_limit_rpm,
        ));
        tracing::info!(
            "Rate limiting enabled: {} requests/minute per IP",
            config.gateway.rate_limit_rpm
        );
        v1_routes.layer(simple_server::web::middleware::from_fn_with_state(
            limiter,
            simple_ai_backend::rate_limit::rate_limit_middleware,
        ))
    } else {
        v1_routes
    };

    let app = simple_ai_backend::routes::health::router()
        .merge(simple_ai_backend::routes::gateway_auth::router(
            state.clone(),
        ))
        .nest("/v1", v1_routes)
        .nest(
            "/admin",
            simple_ai_backend::routes::admin::router(state.clone()),
        )
        // Admin UI (public, auth handled in browser)
        .route("/admin-ui", get(|| async { Html(ADMIN_UI_HTML) }))
        // WebSocket endpoint for runner connections
        .route("/ws/runners", get(ws_handler).with_state(ws_state))
        .layer(cors)
        .layer(simple_server::web::middleware::from_fn(
            simple_ai_backend::logging::request_logger,
        ));

    let addr = format!("{}:{}", config.host, config.port);
    tracing::info!("Listening on {}", addr);

    let listener = simple_server::http::bind(&addr).await?;
    let shutdown = lifecycle.shutdown();
    lifecycle.service("http", async move {
        let result = simple_server::web::serve_with_connect_info(listener, app, shutdown).await;
        workers_stop.request();
        result
    })?;
    let report = lifecycle
        .run(signals.wait(), async { Ok::<(), std::io::Error>(()) })
        .await?;
    audit_logger.flush();
    tracing::info!(?report, "Graceful shutdown complete");
    Ok(())
}

fn cors_policy() -> simple_server::cors::CorsLayer {
    simple_server::cors::CorsConfig::default()
        .allow_any_origin()
        .allow_any_method()
        .allow_any_header()
        .expose_headers([
            simple_server::web::http::HeaderName::from_static("x-model-revision"),
            simple_server::web::http::HeaderName::from_static("x-runner-id"),
            simple_server::web::http::HeaderName::from_static(
                simple_ai_backend::routes::pressure::PRESSURE_HEADER,
            ),
            simple_server::web::http::HeaderName::from_static(
                simple_ai_backend::routes::pressure::PRESSURE_GROUP_HEADER,
            ),
            simple_server::web::http::HeaderName::from_static(
                simple_ai_backend::gateway::deferred::MAX_WAIT_APPLIED_HEADER,
            ),
        ])
        .build()
        .expect("static wildcard CORS policy without credentials")
}

#[cfg(test)]
mod cors_tests {
    use super::cors_policy;
    use simple_server::web::{
        body::{to_bytes, Body},
        http::{Request, StatusCode},
        routing::get,
        Router,
    };
    use tower::ServiceExt;

    #[tokio::test]
    async fn production_cors_policy_preserves_preflights_and_error_responses() {
        let app = Router::new()
            .route(
                "/protected",
                get(|| async { (StatusCode::UNAUTHORIZED, "denied") }),
            )
            .layer(cors_policy());
        for origin in ["https://app.example", "https://other.example", "null"] {
            for (method, status, body) in [
                ("GET", StatusCode::UNAUTHORIZED, "denied"),
                ("OPTIONS", StatusCode::OK, ""),
            ] {
                let response = app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method(method)
                            .uri("/protected")
                            .header("origin", origin)
                            .header("access-control-request-method", "POST")
                            .header(
                                "access-control-request-headers",
                                "authorization,content-type",
                            )
                            .body(Body::empty())
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.status(), status);
                assert_eq!(response.headers()["access-control-allow-origin"], "*");
                assert!(!response
                    .headers()
                    .contains_key("access-control-allow-credentials"));
                assert_eq!(
                    response.headers()["vary"],
                    "origin, access-control-request-method, access-control-request-headers"
                );
                if method == "OPTIONS" {
                    assert_eq!(response.headers()["access-control-allow-methods"], "*");
                    assert_eq!(response.headers()["access-control-allow-headers"], "*");
                    assert!(!response
                        .headers()
                        .contains_key("access-control-expose-headers"));
                } else {
                    // Browser clients may read the advisory pressure and applied-wait headers.
                    assert_eq!(
                        response.headers()["access-control-expose-headers"],
                        "x-model-revision,x-runner-id,x-simpleai-pressure,x-simpleai-pressure-group,x-simple-ai-max-wait-applied"
                    );
                }
                assert_eq!(
                    to_bytes(response.into_body(), usize::MAX)
                        .await
                        .unwrap()
                        .as_ref(),
                    body.as_bytes()
                );
            }
        }
    }
}
