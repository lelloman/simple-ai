//! `/v1/jobs` end to end: submit over HTTP, the executor runs the tasks on a
//! fake runner through the deferred queue, and results are fetched by polling.
use simple_ai_backend::{
    gateway::{DeferredQueue, DeferredQueueConfig, RouterResidency},
    jobs::JobService,
    test_util, RequestScheduler,
};
use simple_ai_common::{
    Capability, CapabilityInfo, CapabilityStatus, EngineStatus, ModelInfo, RunnerHealth,
    RunnerStatus,
};
use simple_server::web::{routing::post, Json, Router};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{sync::Arc, time::Duration};

fn runner_status() -> RunnerStatus {
    RunnerStatus {
        health: RunnerHealth::Healthy,
        capabilities: vec![CapabilityInfo {
            capability: Capability::Ocr,
            status: CapabilityStatus::Loaded,
            model_id: "fake-ocr".into(),
            active_requests: 0,
            avg_latency_ms: None,
            metadata: Some(serde_json::json!({
                "provider": "fake", "modes": ["document"], "features": []
            })),
        }],
        engines: vec![EngineStatus {
            engine_type: "test".into(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec!["model-a".into()],
            available_models: vec![ModelInfo {
                revision: None,
                id: "model-a".into(),
                name: "model-a".into(),
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }],
            error: None,
            batch_size: 8,
            prompt_cache: None,
        }],
        metrics: None,
        model_aliases: Default::default(),
    }
}

async fn mock_oidc() -> wiremock::MockServer {
    let oidc = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::path(
        "/.well-known/openid-configuration",
    ))
    .respond_with(
        wiremock::ResponseTemplate::new(200)
            .set_body_json(serde_json::json!({"jwks_uri": format!("{}/jwks", oidc.uri())})),
    )
    .mount(&oidc)
    .await;
    wiremock::Mock::given(wiremock::matchers::path("/jwks"))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_json(
                serde_json::from_str::<serde_json::Value>(include_str!(
                    "fixtures/test-oidc-jwks.json"
                ))
                .unwrap(),
            ),
        )
        .mount(&oidc)
        .await;
    oidc
}

struct Harness {
    base: String,
    key: String,
    other_key: String,
    input_dir: std::path::PathBuf,
    ocr_bytes: Arc<AtomicUsize>,
    stop: simple_server::lifecycle::Shutdown,
    _dir: tempfile::TempDir,
    _oidc: wiremock::MockServer,
}

async fn start() -> Harness {
    let oidc = mock_oidc().await;
    let dir = tempfile::tempdir().unwrap();
    let mut config = test_util::test_config();
    config.oidc.issuer = oidc.uri();
    config.database.url = format!("sqlite:{}", dir.path().join("audit.db").display());
    config.gateway.enabled = true;
    config.jobs.enabled = true;
    config.jobs.database_path = dir.path().join("jobs.db").display().to_string();
    config.jobs.input_dir = dir.path().join("in").display().to_string();
    config.jobs.output_dir = dir.path().join("out").display().to_string();
    let input_dir = dir.path().join("in");
    let mut state = test_util::create_test_state_with_config(config.clone()).await;

    let queue = Arc::new(DeferredQueue::new(
        DeferredQueueConfig::from(&config.deferred),
        Box::new(RouterResidency::new(
            state.inference_router.clone(),
            state.runner_registry.clone(),
        )),
    ));
    state.request_scheduler = Arc::new(
        RequestScheduler::new(
            state.inference_router.clone(),
            state.runner_registry.clone(),
            state.wake_service.clone(),
            state.router_telemetry.clone(),
            None,
            state.config.routing.clone(),
        )
        .with_deferred(queue),
    );
    let jobs = Arc::new(JobService::open(config.jobs.clone()).unwrap());
    state.jobs = Some(jobs.clone());

    let audit = state.audit_logger.clone();
    audit.find_or_create_user("owner", None).unwrap();
    audit.find_or_create_user("stranger", None).unwrap();
    let (_, key) = audit
        .create_api_key("owner", "sct", &["model:specific".to_string()])
        .unwrap();
    let (_, other_key) = audit
        .create_api_key("stranger", "other", &["model:specific".to_string()])
        .unwrap();

    let ocr_bytes = Arc::new(AtomicUsize::new(0));
    let runner = Router::new()
        .route(
            "/v1/embeddings",
            post(|| async {
                Json(serde_json::json!({
                    "object": "list",
                    "data": [{"object": "embedding", "embedding": [0.25, 0.5], "index": 0}],
                    "model": "model-a",
                    "usage": {"prompt_tokens": 1, "total_tokens": 1}
                }))
            }),
        )
        .route(
            "/v1/ocr",
            post({
                let ocr_bytes = ocr_bytes.clone();
                move |mut multipart: simple_server::web::extract::Multipart| async move {
                    while let Some(field) = multipart.next_field().await.unwrap() {
                        if field.name() == Some("file") {
                            ocr_bytes.store(field.bytes().await.unwrap().len(), Ordering::SeqCst);
                        }
                    }
                    Json(serde_json::json!({
                        "text": "hello",
                        "pages": [{"page": 1, "text": "hello"}],
                        "metadata": {"provider": "fake", "mode": "document",
                                     "pageCount": 1, "elapsedMs": 1}
                    }))
                }
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|| async {
                (
                    simple_server::web::http::StatusCode::BAD_REQUEST,
                    "unsupported message",
                )
            }),
        );
    let stop = simple_server::lifecycle::Shutdown::new();
    let runner_listener = simple_server::http::bind("127.0.0.1:0").await.unwrap();
    let runner_addr = runner_listener.local_addr().unwrap();
    tokio::spawn(simple_server::web::serve(
        runner_listener,
        runner,
        stop.clone(),
    ));
    let (tx, _rx) = tokio::sync::mpsc::channel(32);
    state
        .runner_registry
        .register(
            "runner".into(),
            "runner".into(),
            None,
            runner_status(),
            Some(format!("http://{runner_addr}")),
            tx,
            None,
        )
        .await;

    let state = Arc::new(state);
    tokio::spawn(simple_ai_backend::jobs::executor::run(
        state.clone(),
        jobs,
        stop.clone(),
    ));
    let app = Router::new().nest("/v1", simple_ai_backend::routes::jobs::router(state));
    let listener = simple_server::http::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(simple_server::web::serve_with_connect_info(
        listener,
        app,
        stop.clone(),
    ));
    Harness {
        base: format!("http://{addr}/v1"),
        key,
        other_key,
        input_dir,
        ocr_bytes,
        stop,
        _dir: dir,
        _oidc: oidc,
    }
}

async fn submit(
    h: &Harness,
    spec: serde_json::Value,
    file: Option<&'static [u8]>,
) -> reqwest::Response {
    let mut form = reqwest::multipart::Form::new().text("spec", spec.to_string());
    if let Some(bytes) = file {
        form = form.part(
            "file",
            reqwest::multipart::Part::bytes(bytes).file_name("photo.png"),
        );
    }
    reqwest::Client::new()
        .post(format!("{}/jobs", h.base))
        .bearer_auth(&h.key)
        .multipart(form)
        .send()
        .await
        .unwrap()
}

async fn wait_finished(h: &Harness, id: &str) -> serde_json::Value {
    for _ in 0..100 {
        let job: serde_json::Value = reqwest::Client::new()
            .get(format!("{}/jobs/{id}", h.base))
            .bearer_auth(&h.key)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if !matches!(job["status"].as_str(), Some("queued" | "running")) {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("job {id} did not finish");
}

#[tokio::test]
async fn job_runs_ocr_and_embeddings_and_results_can_be_polled_and_deleted() {
    let h = start().await;
    let response = submit(
        &h,
        serde_json::json!({
            "deadline_secs": 600,
            "metadata": {"sct_file_id": "f-1"},
            "tasks": [
                {"id": "ocr", "type": "ocr"},
                {"id": "embed", "type": "embeddings",
                 "body": {"model": "model-a", "input": "caption"}}
            ]
        }),
        Some(b"fake-image"),
    )
    .await;
    assert_eq!(response.status(), 202);
    let job: serde_json::Value = response.json().await.unwrap();
    let id = job["id"].as_str().unwrap().to_string();
    assert_eq!(job["metadata"]["sct_file_id"], "f-1");

    let job = wait_finished(&h, &id).await;
    assert_eq!(job["status"], "completed", "{job}");
    assert_eq!(job["deadline_missed"], false);
    assert_eq!(job["tasks"][0]["id"], "ocr");
    assert_eq!(job["tasks"][0]["result"]["text"], "hello");
    assert_eq!(
        job["tasks"][1]["result"]["data"][0]["embedding"],
        serde_json::json!([0.25, 0.5])
    );
    assert_eq!(h.ocr_bytes.load(Ordering::SeqCst), b"fake-image".len());
    // The input is released once every task that needs it is done.
    assert_eq!(std::fs::read_dir(&h.input_dir).unwrap().count(), 0);

    let client = reqwest::Client::new();
    let stranger = client
        .get(format!("{}/jobs/{id}", h.base))
        .bearer_auth(&h.other_key)
        .send()
        .await
        .unwrap();
    assert_eq!(stranger.status(), 404);

    let list: serde_json::Value = client
        .get(format!("{}/jobs", h.base))
        .bearer_auth(&h.key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list["data"][0]["id"], id.as_str());
    assert!(list["data"][0]["tasks"][0].get("result").is_none());

    let deleted = client
        .delete(format!("{}/jobs/{id}", h.base))
        .bearer_auth(&h.key)
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), 200);
    let gone = client
        .get(format!("{}/jobs/{id}", h.base))
        .bearer_auth(&h.key)
        .send()
        .await
        .unwrap();
    assert_eq!(gone.status(), 404);
    h.stop.request();
}

#[tokio::test]
async fn runner_client_error_fails_the_task_without_retry() {
    let h = start().await;
    let response = submit(
        &h,
        serde_json::json!({
            "tasks": [{"type": "chat.completions", "body": {
                "model": "model-a", "messages": [{"role": "user", "content": "hi"}]
            }}]
        }),
        None,
    )
    .await;
    assert_eq!(response.status(), 202);
    let id = response.json::<serde_json::Value>().await.unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let job = wait_finished(&h, &id).await;
    assert_eq!(job["status"], "failed", "{job}");
    assert_eq!(job["tasks"][0]["id"], "t0");
    assert_eq!(job["tasks"][0]["attempts"], 1);
    assert!(job["tasks"][0]["error"]
        .as_str()
        .unwrap()
        .contains("unsupported message"));
    h.stop.request();
}

#[tokio::test]
async fn invalid_specs_are_rejected() {
    let h = start().await;
    for (spec, file, expected) in [
        (
            serde_json::json!({"tasks": [{"type": "ocr"}]}),
            None,
            "needs a file",
        ),
        (
            serde_json::json!({"tasks": [{"type": "chat.completions", "body": {
                "model": "model-a", "stream": true,
                "messages": [{"role": "user", "content": "hi"}]}}]}),
            None,
            "streaming",
        ),
        (
            serde_json::json!({"tasks": [{"type": "faces"}]}),
            None,
            "unknown type",
        ),
        (
            serde_json::json!({"tasks": [{"id": "a", "type": "ocr"}, {"id": "a", "type": "ocr"}]}),
            Some(&b"img"[..]),
            "duplicate task id",
        ),
        (serde_json::json!({"tasks": []}), None, "at least one task"),
    ] {
        let response = submit(&h, spec.clone(), file).await;
        assert_eq!(response.status(), 400, "{spec}");
        let body = response.text().await.unwrap();
        assert!(body.contains(expected), "{spec}: {body}");
    }
    h.stop.request();
}
