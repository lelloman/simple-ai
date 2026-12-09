use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use simple_ai_backend::{
    audit::AuditLogger,
    auth::{AuthError, JwksClient},
    llm::OllamaClient,
    routes, AppState, Config, InferenceRouter, RequestScheduler, RouterTelemetry, RunnerRegistry,
    WakeService,
};
use simple_ai_common::{CommandResponse, EngineStatus, ModelInfo, RunnerHealth, RunnerStatus};
use simple_server::web::{
    http::{Request, StatusCode},
    Body,
};
use std::{
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn create_test_state() -> Result<Arc<AppState>, AuthError> {
    let mut config = Config {
        host: "0.0.0.0".to_string(),
        port: 8080,
        ollama: simple_ai_backend::config::OllamaConfig {
            base_url: "http://localhost:11434".to_string(),
            model: "llama3".to_string(),
        },
        oidc: simple_ai_backend::config::OidcConfig {
            issuer: "https://example.com".to_string(),
            audience: "".to_string(),
            additional_audiences: vec![],
            android_client_id: None,
            role_claim_path: "roles".to_string(),
            admin_role: "admin".to_string(),
            admin_users: vec![],
        },
        database: simple_ai_backend::config::DatabaseConfig {
            url: ":memory:".to_string(),
            accounts_url: None,
        },
        logging: simple_ai_backend::config::LoggingConfig {
            level: "info".to_string(),
        },
        cors: simple_ai_backend::config::CorsConfig {
            origins: "*".to_string(),
        },
        language: simple_ai_backend::config::LanguageConfig {
            model_path: "models/lid.176.bin".to_string(),
        },
        gateway: simple_ai_backend::config::GatewayConfig::default(),
        wol: simple_ai_backend::config::WolConfig::default(),
        models: simple_ai_backend::config::ModelsConfig::default(),
        routing: simple_ai_backend::config::RoutingConfig::default(),
        trusted_proxies: vec![],
        pressure: Default::default(),
        audit: Default::default(),
        deferred: Default::default(),
        jobs: Default::default(),
    };

    let mock_server = MockServer::start().await;

    #[derive(Deserialize, Serialize)]
    struct OidcConfig {
        jwks_uri: String,
    }

    Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path(
            "/.well-known/openid-configuration",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(OidcConfig {
            jwks_uri: format!("{}/.well-known/jwks.json", mock_server.uri()),
        }))
        .mount(&mock_server)
        .await;

    Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/.well-known/jwks.json"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                serde_json::from_str::<serde_json::Value>(include_str!(
                    "fixtures/test-oidc-jwks.json"
                ))
                .unwrap(),
            ),
        )
        .mount(&mock_server)
        .await;

    // Create OIDC config with mock server as issuer
    let mock_oidc_config = simple_ai_backend::config::OidcConfig {
        issuer: format!("{}/", mock_server.uri()),
        audience: "test".to_string(),
        additional_audiences: vec![],
        android_client_id: None,
        role_claim_path: "roles".to_string(),
        admin_role: "admin".to_string(),
        admin_users: vec![],
    };

    let jwks_client = JwksClient::new(&mock_oidc_config).await?;
    config.oidc = mock_oidc_config;
    let ollama_client = OllamaClient::new(&config.ollama.base_url, &config.ollama.model);
    let audit_logger = Arc::new(AuditLogger::new(&config.database.url).unwrap());
    let runner_registry = Arc::new(RunnerRegistry::new());
    let inference_router = Arc::new(InferenceRouter::new(
        runner_registry.clone(),
        config.models.clone(),
        config.routing.clone(),
        audit_logger.clone(),
    ));
    let wol_config = config.wol.clone();
    let wake_service = Arc::new(WakeService::new(
        runner_registry.clone(),
        audit_logger.clone(),
        config.gateway.clone(),
        config.wol.clone(),
        config.models.clone(),
        config.routing.clone(),
    ));
    let router_telemetry = Arc::new(RouterTelemetry::new());
    let request_scheduler = Arc::new(RequestScheduler::new(
        inference_router.clone(),
        runner_registry.clone(),
        wake_service.clone(),
        router_telemetry.clone(),
        None,
        config.routing.clone(),
    ));

    let (request_events_tx, _) = tokio::sync::broadcast::channel(64);

    Ok(Arc::new(AppState {
        lan_local: Default::default(),
        config,
        jwks_client,
        ollama_client,
        audit_logger,
        lang_detector: tokio::sync::Mutex::new(fasttext::FastText::default()),
        runner_registry,
        inference_router,
        request_scheduler,
        wol_config,
        wake_service,
        request_events: request_events_tx,
        request_cancellations: std::sync::Arc::new(
            simple_ai_backend::RequestCancellationRegistry::new(),
        ),
        router_telemetry,
        batch_queue: None,
        batch_dispatcher: None,
        circuit_breaker: std::sync::Arc::new(simple_ai_backend::CircuitBreaker::new(0, 30)),
        pressure: std::sync::Arc::new(simple_ai_backend::gateway::PressureTracker::new(
            Default::default(),
            Default::default(),
        )),
        jobs: None,
    }))
}

fn token(state: &AppState, roles: &[&str], audience: &str) -> String {
    use jsonwebtoken::{encode, Algorithm, EncodingKey, Header};
    let mut header = Header::new(Algorithm::RS256);
    header.kid = Some("test-key".into());
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    encode(
        &header,
        &json!({"sub":"sse-test-user", "iss":state.config.oidc.issuer,
        "aud":audience, "exp":now+600, "iat":now, "roles":roles}),
        &EncodingKey::from_rsa_pem(include_bytes!("fixtures/test-oidc-private.pem")).unwrap(),
    )
    .unwrap()
}
fn status(health: RunnerHealth) -> RunnerStatus {
    RunnerStatus {
        health,
        capabilities: vec![],
        engines: vec![],
        metrics: None,
        model_aliases: Default::default(),
    }
}
fn status_with_available_models(models: &[&str]) -> RunnerStatus {
    RunnerStatus {
        health: RunnerHealth::Healthy,
        capabilities: vec![],
        engines: vec![EngineStatus {
            engine_type: "test".into(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec![],
            available_models: models
                .iter()
                .map(|id| ModelInfo {
                    revision: None,
                    id: (*id).into(),
                    name: (*id).into(),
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
        model_aliases: Default::default(),
    }
}
async fn register(state: &AppState, id: &str) {
    state
        .runner_registry
        .register(
            id.into(),
            "雪\nrunner".into(),
            None,
            status(RunnerHealth::Healthy),
            None,
            tokio::sync::mpsc::channel(4).0,
            None,
        )
        .await;
}

#[tokio::test]
async fn admin_sse_auth_and_named_events_over_real_http() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let state = create_test_state().await.unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = simple_server::lifecycle::Shutdown::new();
        let server = tokio::spawn(simple_server::web::serve(
            listener,
            routes::admin::router(state.clone()),
            stop.clone(),
        ));
        let client = reqwest::Client::new();
        for (credential, expected) in [
            ("invalid".into(), StatusCode::UNAUTHORIZED),
            (token(&state, &["user"], "test"), StatusCode::FORBIDDEN),
            (
                token(&state, &["admin"], "wrong-audience"),
                StatusCode::UNAUTHORIZED,
            ),
        ] {
            let response = client
                .get(format!("http://{addr}/runners/events"))
                .query(&[("token", credential)])
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), expected);
            assert_ne!(
                response.headers().get("content-type").map(|v| v.as_bytes()),
                Some(b"text/event-stream".as_slice())
            );
        }
        let mut response = client
            .get(format!("http://{addr}/runners/events"))
            .query(&[("token", token(&state, &["admin"], "test"))])
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["cache-control"], "no-cache");
        register(&state, "runner-sse").await;
        state
            .runner_registry
            .update_connection_status(
                "runner-sse",
                state
                    .runner_registry
                    .get("runner-sse")
                    .await
                    .unwrap()
                    .generation,
                status(RunnerHealth::Degraded),
            )
            .await;
        state.runner_registry.emit_command_response(
            "runner-sse",
            &CommandResponse {
                request_id: "cmd-1".into(),
                success: false,
                error: Some("雪\nfailed".into()),
                status: None,
            },
        );
        state
            .runner_registry
            .unregister_connection(
                "runner-sse",
                state
                    .runner_registry
                    .get("runner-sse")
                    .await
                    .unwrap()
                    .generation,
            )
            .await;
        let mut bytes = Vec::new();
        while bytes.windows(2).filter(|v| *v == b"\n\n").count() < 4 {
            bytes.extend_from_slice(&response.chunk().await.unwrap().expect("live SSE stream"));
        }
        let text = std::str::from_utf8(&bytes).unwrap();
        let frames: Vec<_> = text.split("\n\n").filter(|v| !v.is_empty()).collect();
        assert_eq!(frames.len(), 4);
        for (frame, (name, kind)) in frames.iter().zip([
            ("runner_connected", "connected"),
            ("runner_status_changed", "status_changed"),
            ("runner_command_completed", "command_completed"),
            ("runner_disconnected", "disconnected"),
        ]) {
            let mut lines = frame.lines();
            assert_eq!(lines.next().unwrap(), format!("event: {name}"));
            let payload: serde_json::Value =
                serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                    .unwrap();
            assert!(lines.next().is_none());
            assert_eq!(payload["type"], kind);
            assert_eq!(payload["runner_id"], "runner-sse");
            if kind == "connected" {
                assert_eq!(payload["name"], "雪\nrunner");
            }
            if kind == "command_completed" {
                assert_eq!(payload["error"], "雪\nfailed");
            }
        }
        drop(response);
        stop.request();
        server.await.unwrap().unwrap();
    })
    .await
    .expect("admin SSE HTTP/disconnect contract timed out");
}

#[tokio::test]
async fn admin_sse_keepalive_and_lagged_broadcast_contract() {
    use futures_util::FutureExt;
    let state = create_test_state().await.unwrap();
    let response = routes::admin::router(state.clone())
        .oneshot(
            Request::builder()
                .uri(format!(
                    "/runners/events?token={}",
                    token(&state, &["admin"], "test")
                ))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body().into_data_stream();
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(14)).await;
    assert!(body.next().now_or_never().is_none());
    tokio::time::advance(Duration::from_secs(1)).await;
    assert_eq!(body.next().await.unwrap().unwrap().as_ref(), b":\n\n");
    // Overflow the bounded registry channel while the body is unpolled.
    // Existing policy skips lag errors and resumes with the retained events.
    for i in 0..70 {
        register(&state, &format!("runner-{i}")).await;
    }
    let bytes = body.next().await.unwrap().unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    assert!(text.starts_with("event: runner_connected\ndata: "));
    assert!(!text.contains("event: error"));
    assert!(text.contains("runner-6"));
    tokio::time::advance(Duration::from_secs(14)).await;
    // Drain the remaining retained events, which continue resetting idle time.
    for _ in 0..63 {
        body.next().await.unwrap().unwrap();
    }
    assert!(body.next().now_or_never().is_none());
    tokio::time::advance(Duration::from_secs(15)).await;
    assert_eq!(body.next().await.unwrap().unwrap().as_ref(), b":\n\n");
    drop(body);
    tokio::time::resume();
}

#[tokio::test]
async fn admin_drain_requires_admin_and_queues_typed_command() {
    let state = create_test_state().await.unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(4);
    state
        .runner_registry
        .register(
            "drain-test".into(),
            "Drain test".into(),
            None,
            status(RunnerHealth::Healthy),
            None,
            tx,
            None,
        )
        .await;
    let app = routes::admin::router(state.clone());
    for (roles, expected) in [
        (&["user"][..], StatusCode::FORBIDDEN),
        (&["admin"][..], StatusCode::ACCEPTED),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/runners/drain-test/drain")
                    .header(
                        "authorization",
                        format!("Bearer {}", token(&state, roles, "test")),
                    )
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"action":"reboot"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
        if expected == StatusCode::FORBIDDEN {
            assert!(rx.try_recv().is_err());
        } else {
            let body = simple_server::web::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
            match rx.recv().await.unwrap() {
                simple_ai_common::GatewayMessage::Drain { action, request_id } => {
                    assert_eq!(action, simple_ai_common::DrainAction::Reboot);
                    assert_eq!(request_id, body["request_id"]);
                }
                other => panic!("Unexpected command: {other:?}"),
            }
        }
    }
    for (id, payload, expected) in [
        ("missing", r#"{"action":"drain"}"#, StatusCode::NOT_FOUND),
        (
            "drain-test",
            r#"{"action":"arbitrary-shell-command"}"#,
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/runners/{id}/drain"))
                    .header(
                        "authorization",
                        format!("Bearer {}", token(&state, &["admin"], "test")),
                    )
                    .header("content-type", "application/json")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
    }
    assert!(rx.try_recv().is_err());
    state
        .runner_registry
        .update_connection_status(
            "drain-test",
            state
                .runner_registry
                .get("drain-test")
                .await
                .unwrap()
                .generation,
            status(RunnerHealth::Draining),
        )
        .await;
    assert!(state.runner_registry.operational().await.is_empty());
}

#[tokio::test]
async fn admin_runner_state_is_persisted_and_controls_dispatch() {
    use simple_ai_backend::runner_state::RunnerState;

    let state = create_test_state().await.unwrap();
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    state
        .runner_registry
        .register(
            "strix-halo-01".into(),
            "Halo 1".into(),
            Some("halo".into()),
            status(RunnerHealth::Healthy),
            None,
            tx,
            Some("AA:BB:CC:DD:EE:01".into()),
        )
        .await;
    state
        .audit_logger
        .upsert_runner(
            "strix-halo-01",
            "Halo 1",
            Some("AA:BB:CC:DD:EE:01"),
            Some("halo"),
            Some(&["fast-model".to_string()]),
        )
        .unwrap();

    let app = routes::admin::router(state.clone());
    for (roles, expected) in [
        (&["user"][..], StatusCode::FORBIDDEN),
        (&["admin"][..], StatusCode::OK),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("PUT")
                    .uri("/runners/strix-halo-01/state")
                    .header(
                        "authorization",
                        format!("Bearer {}", token(&state, roles, "test")),
                    )
                    .header("content-type", "application/json")
                    .body(Body::from(r#"{"state":"disabled"}"#))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected);
        if expected == StatusCode::FORBIDDEN {
            assert_eq!(
                state.runner_registry.state_of("strix-halo-01").await,
                RunnerState::Enabled
            );
        }
    }

    assert_eq!(
        state.runner_registry.state_of("strix-halo-01").await,
        RunnerState::Disabled
    );
    assert!(state.runner_registry.operational().await.is_empty());
    assert_eq!(
        state
            .audit_logger
            .get_runner("strix-halo-01")
            .unwrap()
            .unwrap()
            .state,
        RunnerState::Disabled
    );

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/runners")
                .header(
                    "authorization",
                    format!("Bearer {}", token(&state, &["admin"], "test")),
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = simple_server::web::body::to_bytes(response.into_body(), 8192)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["runners"][0]["state"], "disabled");

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/runners/strix-halo-01/wake")
                .header(
                    "authorization",
                    format!("Bearer {}", token(&state, &["admin"], "test")),
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("PUT")
                .uri("/runners/strix-halo-01/state")
                .header(
                    "authorization",
                    format!("Bearer {}", token(&state, &["admin"], "test")),
                )
                .header("content-type", "application/json")
                .body(Body::from(r#"{"state":"always"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn admin_load_is_rejected_when_state_changes_while_waiting_for_queue_capacity() {
    use simple_ai_backend::runner_state::RunnerState;
    use simple_ai_common::GatewayMessage;

    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state.clone());
    let auth = format!("Bearer {}", token(&state, &["admin"], "test"));

    for (target, target_json, id) in [
        (RunnerState::Draining, "draining", "load-race-draining"),
        (RunnerState::Disabled, "disabled", "load-race-disabled"),
    ] {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        state
            .runner_registry
            .register(
                id.into(),
                id.into(),
                None,
                status_with_available_models(&["large-model"]),
                None,
                tx,
                None,
            )
            .await;
        let runner = state.runner_registry.get(id).await.unwrap();
        runner
            .tx
            .try_send(GatewayMessage::UnloadModel {
                model_id: "queued".into(),
                request_id: "queued".into(),
            })
            .expect("fill the runner queue");

        let pending = {
            let app = app.clone();
            let auth = auth.clone();
            let id = id.to_string();
            tokio::spawn(async move {
                app.oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/runners/{id}/load-model"))
                        .header("authorization", auth)
                        .header("content-type", "application/json")
                        .body(Body::from(r#"{"model_id":"large-model"}"#))
                        .unwrap(),
                )
                .await
                .unwrap()
            })
        };
        // Let the request reach the wait for channel capacity.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !pending.is_finished(),
            "admin load should wait for runner queue capacity"
        );

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("PUT")
                    .uri(format!("/runners/{id}/state"))
                    .header("authorization", auth.clone())
                    .header("content-type", "application/json")
                    .body(Body::from(format!(r#"{{"state":"{target_json}"}}"#)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(state.runner_registry.state_of(id).await, target);

        // Free the queue slot. The waiting load must re-check state and give
        // up instead of sending LoadModel to a non-enabled runner.
        match rx.recv().await.expect("queued command") {
            GatewayMessage::UnloadModel { model_id, .. } => assert_eq!(model_id, "queued"),
            other => panic!("unexpected command: {other:?}"),
        }
        let response = tokio::time::timeout(Duration::from_secs(2), pending)
            .await
            .expect("pending admin load finishes")
            .expect("request task");
        assert_eq!(response.status(), StatusCode::CONFLICT);
        let body = simple_server::web::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["success"], false);
        assert!(
            rx.try_recv().is_err(),
            "no LoadModel may be queued for a {target} runner"
        );
    }
}
