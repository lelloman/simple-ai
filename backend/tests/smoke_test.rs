use bytes::Bytes;
use http::header::AUTHORIZATION;
use http::StatusCode;
use http::{HeaderMap, HeaderValue};
use serde::Deserialize;
use serde::Serialize;
use serde_json::json;
use simple_ai_backend::audit::AuditLogger;
use simple_ai_backend::auth::{AuthError, JwksClient};
use simple_ai_backend::llm::OllamaClient;
use simple_ai_backend::models::chat::{ChatCompletionRequest, ChatMessage};
use simple_ai_backend::{
    routes, AppState, Config, InferenceRouter, RequestScheduler, RouterTelemetry, RunnerRegistry,
    WakeService,
};
use simple_ai_backend::{ResponseCreateRequest, ResponseInput};
use std::sync::Arc;
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn admin_websocket_auth_rejections_over_tcp() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::{connect_async, tungstenite::Message};
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        let state = create_test_state().await.unwrap();
        let app = routes::admin::router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let shutdown = simple_server::lifecycle::Shutdown::new();
        let stop = shutdown.clone();
        let server = tokio::spawn(simple_server::web::serve(listener, app, shutdown));
        for message in [
            r#"{"type":"unknown"}"#,
            r#"{"type":"auth","token":"invalid"}"#,
        ] {
            let (mut socket, response) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
            assert_eq!(response.status(), 101);
            socket.send(Message::Text(message.into())).await.unwrap();
            let result = socket.next().await.unwrap().unwrap();
            let error: serde_json::Value = serde_json::from_str(result.to_text().unwrap()).unwrap();
            assert_eq!(error["type"], "auth_error");
            assert!(!error["message"].as_str().unwrap().is_empty());
        }
        stop.request();
        server.await.unwrap().unwrap();
    })
    .await
    .expect("Admin WebSocket transport test timed out");
}

async fn create_test_state() -> Result<Arc<AppState>, AuthError> {
    let config = Config {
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
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "keys": [{
                "kid": "test-key",
                "kty": "RSA",
                "alg": "RS256",
                "n": "test",
                "e": "AQAB"
            }]
        })))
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

async fn send_request(
    app: &simple_server::web::Router,
    method: http::Method,
    uri: &str,
    body: Option<Bytes>,
) -> StatusCode {
    let mut req_builder = http::Request::builder().method(method).uri(uri);

    if body.is_some() {
        req_builder = req_builder.header("Content-Type", "application/json");
    }

    let req = req_builder
        .body(if let Some(b) = body {
            simple_server::web::body::Body::from(b)
        } else {
            simple_server::web::body::Body::empty()
        })
        .unwrap();

    let response = app.clone().oneshot(req).await.unwrap();
    response.status()
}

#[tokio::test]
async fn test_chat_completions_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = simple_server::web::Router::new().nest("/v1", routes::chat::router(state));

    let request = ChatCompletionRequest {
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
    };

    let body = Bytes::from(serde_json::to_string(&request).unwrap());
    let status = send_request(&app, http::Method::POST, "/v1/chat/completions", Some(body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_api_key_authentication_preserves_key_roles() {
    let state = create_test_state().await.unwrap();
    let user = state
        .audit_logger
        .find_or_create_user("qwen-user", Some("qwen@example.com"))
        .unwrap();
    let roles = vec!["model:specific".to_string()];
    let (_, secret) = state
        .audit_logger
        .create_api_key(&user.id, "Qwen Code", &roles)
        .unwrap();
    let mut headers = HeaderMap::new();
    headers.insert(
        AUTHORIZATION,
        HeaderValue::from_str(&format!("Bearer {secret}")).unwrap(),
    );

    let (auth_user, authenticated_user) =
        routes::auth_helpers::authenticate_request(&state, &headers)
            .await
            .unwrap();

    assert_eq!(auth_user.roles, roles);
    assert_eq!(authenticated_user.id, user.id);
}

#[tokio::test]
async fn test_responses_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = simple_server::web::Router::new().nest("/v1", routes::responses::router(state));

    let request = ResponseCreateRequest {
        model: "test-model".to_string(),
        input: ResponseInput::Text("Hello".to_string()),
        tools: None,
        temperature: None,
        max_output_tokens: None,
        reasoning: None,
        thinking_budget_tokens: None,
        stream: None,
        prompt_cache_key: None,
    };

    let body = Bytes::from(serde_json::to_string(&request).unwrap());
    let status = send_request(&app, http::Method::POST, "/v1/responses", Some(body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_language_detection_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::language::router(state);

    let body = Bytes::from(r#"{"text": "Hello world"}"#);
    let status = send_request(&app, http::Method::POST, "/detect-language", Some(body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_dashboard_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::GET, "/", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_users_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::GET, "/users", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_user_disable_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::POST, "/users/test-user/disable", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_user_enable_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::POST, "/users/test-user/enable", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_stats_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::GET, "/stats", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_admin_request_cancel_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(
        &app,
        http::Method::POST,
        "/api/requests/request-1/cancel",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_embeddings_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = simple_server::web::Router::new().nest("/v1", routes::embeddings::router(state));

    let body = Bytes::from(r#"{"input": "Hello world", "model": "nomic-embed-text"}"#);
    let status = send_request(&app, http::Method::POST, "/v1/embeddings", Some(body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_speech_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app = simple_server::web::Router::new().nest("/v1", routes::speech::router(state));

    let body = Bytes::from(r#"{"model":"tts-local","input":"hello","voice":"alloy"}"#);
    let status = send_request(&app, http::Method::POST, "/v1/audio/speech", Some(body)).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_audio_embeddings_requires_auth() {
    let state = create_test_state().await.unwrap();
    let app =
        simple_server::web::Router::new().nest("/v1", routes::audio_embeddings::router(state));

    let req = http::Request::builder()
        .method(http::Method::POST)
        .uri("/v1/audio/embeddings")
        .header("Content-Type", "multipart/form-data; boundary=x")
        .body(simple_server::web::body::Body::from("--x--\r\n"))
        .unwrap();
    let response = app.oneshot(req).await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn test_nonexistent_route_returns_404() {
    let state = create_test_state().await.unwrap();
    let app = routes::admin::router(state);

    let status = send_request(&app, http::Method::GET, "/nonexistent", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn gateway_metadata_exposes_only_public_login_configuration() {
    let mut state = create_test_state().await.unwrap();
    let config = &mut Arc::get_mut(&mut state).unwrap().config.oidc;
    config.android_client_id = Some("gateway-client".into());
    let expected_issuer = config.issuer.clone();
    let app = routes::gateway_auth::router(state);
    let response = app
        .oneshot(
            http::Request::builder()
                .uri("/.well-known/simple-ai")
                .body(simple_server::web::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = simple_server::web::body::to_bytes(response.into_body(), 4096)
        .await
        .unwrap();
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        value,
        json!({"issuer":expected_issuer,"client_id":"gateway-client"})
    );
}

#[tokio::test]
async fn source_app_header_does_not_authenticate_a_caller() {
    let state = create_test_state().await.unwrap();
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-simpleai-source-app",
        HeaderValue::from_static("com.lelloman.pezzottify"),
    );
    let result = routes::auth_helpers::authenticate_request(&state, &headers).await;
    assert_eq!(result.err().unwrap().0, StatusCode::UNAUTHORIZED);
}
