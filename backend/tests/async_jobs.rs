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
            "/v1/translations",
            post(|| async {
                Json(serde_json::json!({
                    "data": [{"index": 0, "translation": "hello"}],
                    "model": "model-a"
                }))
            }),
        )
        .route(
            "/v1/images/embeddings",
            post(|| async {
                Json(serde_json::json!({
                    "object": "image.embedding", "model": "model-a",
                    "embedding": [0.6, 0.8], "dim": 2
                }))
            }),
        )
        .route(
            "/v1/images/text-embeddings",
            post(|Json(body): Json<serde_json::Value>| async move {
                let n = body["input"].as_array().map_or(0, |a| a.len());
                Json(serde_json::json!({
                    "object": "list", "model": body["model"], "dim": 2,
                    "data": (0..n).map(|i| serde_json::json!({"index": i, "embedding": [1.0, 0.0]}))
                        .collect::<Vec<_>>()
                }))
            }),
        )
        .route(
            "/v1/faces",
            // Reports the uploaded file's size as the width and echoes max_faces
            // as the number of faces, so tests can see both reached the runner.
            post(
                |mut form: simple_server::web::extract::Multipart| async move {
                    let mut size = 0;
                    let mut max_faces = 1;
                    while let Some(field) = form.next_field().await.unwrap() {
                        match field.name().unwrap_or("") {
                            "file" => size = field.bytes().await.unwrap().len(),
                            "options" => {
                                let options: serde_json::Value =
                                    serde_json::from_str(&field.text().await.unwrap()).unwrap();
                                max_faces = options["max_faces"].as_u64().unwrap_or(1);
                            }
                            _ => {}
                        }
                    }
                    let face = serde_json::json!({
                        "bbox": [1.0, 2.0, 3.0, 4.0], "score": 0.9,
                        "landmarks": [[1.0, 1.0]], "embedding": [0.0, 1.0]
                    });
                    Json(serde_json::json!({
                        "object": "faces", "model": "model-a", "width": size, "height": 1,
                        "dim": 2, "faces": vec![face; max_faces as usize]
                    }))
                },
            ),
        )
        .route(
            "/v1/audio/embeddings",
            post(|| async {
                Json(serde_json::json!({
                    "object": "audio.embedding", "model": "model-a", "namespace": "test.v1",
                    "embedding": [1.0, 0.0], "dim": 2, "dtype": "float32"
                }))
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
    let app = Router::new().nest(
        "/v1",
        simple_ai_backend::routes::jobs::router(state.clone())
            .merge(simple_ai_backend::routes::vision::router(state)),
    );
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
            serde_json::json!({"tasks": [{"type": "image.captions"}]}),
            None,
            "unknown type",
        ),
        (
            serde_json::json!({"tasks": [{"id": "a", "type": "ocr"}, {"id": "a", "type": "ocr"}]}),
            Some(&b"img"[..]),
            "duplicate task id",
        ),
        (serde_json::json!({"tasks": []}), None, "at least one task"),
        (
            serde_json::json!({"tasks": [{"type": "translations", "body": {
                "model": "class:fast", "input": ["ciao"], "target": "en"}}]}),
            None,
            "requires class:translate",
        ),
        (
            serde_json::json!({"tasks": [{"type": "summaries"}]}),
            None,
            "needs a body",
        ),
        (
            serde_json::json!({"tasks": [{"type": "audio.embeddings",
                "options": {"model": "model-a", "namespace": "test.v1"}}]}),
            None,
            "needs a file",
        ),
    ] {
        let response = submit(&h, spec.clone(), file).await;
        assert_eq!(response.status(), 400, "{spec}");
        let body = response.text().await.unwrap();
        assert!(body.contains(expected), "{spec}: {body}");
    }
    h.stop.request();
}

async fn next_json<S, E>(ws: &mut S) -> serde_json::Value
where
    S: futures_util::Stream<Item = Result<tokio_tungstenite::tungstenite::Message, E>> + Unpin,
    E: std::fmt::Debug,
{
    use futures_util::StreamExt;
    loop {
        let message = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .expect("websocket message")
            .unwrap()
            .unwrap();
        if message.is_text() {
            return serde_json::from_str(message.to_text().unwrap()).unwrap();
        }
    }
}

async fn submit_in_session(h: &Harness, spec: serde_json::Value, token: &str) -> reqwest::Response {
    let form = reqwest::multipart::Form::new()
        .text("spec", spec.to_string())
        .part(
            "file",
            reqwest::multipart::Part::bytes(&b"img"[..]).file_name("p.png"),
        );
    reqwest::Client::new()
        .post(format!("{}/jobs", h.base))
        .bearer_auth(&h.key)
        .header("x-simple-ai-session", token)
        .multipart(form)
        .send()
        .await
        .unwrap()
}

fn ocr_embed_spec(file: &str) -> serde_json::Value {
    serde_json::json!({
        "metadata": {"file": file},
        "tasks": [
            {"id": "ocr", "type": "ocr"},
            {"id": "embed", "type": "embeddings",
             "body": {"model": "model-a", "input": "caption"}}
        ]
    })
}

#[tokio::test]
async fn session_collects_jobs_and_streams_events_over_http_and_websocket() {
    use futures_util::SinkExt;
    let h = start().await;
    let client = reqwest::Client::new();

    let first: serde_json::Value = submit(&h, ocr_embed_spec("a"), Some(b"img-a"))
        .await
        .json()
        .await
        .unwrap();
    let token = first["session_token"].as_str().unwrap().to_string();
    let session_id = first["session_id"].as_str().unwrap().to_string();
    assert!(token.starts_with("sat_"));

    let second = submit_in_session(&h, ocr_embed_spec("b"), &token).await;
    assert_eq!(second.status(), 202);
    let second: serde_json::Value = second.json().await.unwrap();
    assert_eq!(second["session_id"], session_id.as_str());
    assert!(second.get("session_token").is_none());
    assert_eq!(
        submit_in_session(&h, ocr_embed_spec("c"), "sat_bogus")
            .await
            .status(),
        400
    );

    // Long-poll with the token alone until both jobs have finished.
    let mut events: Vec<serde_json::Value> = Vec::new();
    let mut after = 0;
    let started = std::time::Instant::now();
    while events
        .iter()
        .filter(|e| e["type"] == "job_finished")
        .count()
        < 2
    {
        assert!(started.elapsed() < Duration::from_secs(10), "{events:?}");
        let page: serde_json::Value = client
            .get(format!(
                "{}/sessions/{session_id}/events?after={after}&wait=5",
                h.base
            ))
            .header("x-simple-ai-session", &token)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        after = page["last_seq"].as_i64().unwrap();
        events.extend(page["data"].as_array().unwrap().iter().cloned());
    }
    let seqs: Vec<i64> = events.iter().map(|e| e["seq"].as_i64().unwrap()).collect();
    assert_eq!(seqs, (1..=seqs.len() as i64).collect::<Vec<_>>());
    let ocr_done = events
        .iter()
        .find(|e| e["type"] == "task_completed" && e["task_id"] == "ocr")
        .unwrap();
    assert_eq!(ocr_done["result"]["text"], "hello");
    assert!(ocr_done["metadata"]["file"].is_string());
    assert!(events
        .iter()
        .filter(|e| e["type"] == "job_finished")
        .all(|e| e["status"] == "completed"));

    // The token reads jobs and the session it covers, nothing else.
    let job_id = first["id"].as_str().unwrap();
    let by_token = client
        .get(format!("{}/jobs/{job_id}", h.base))
        .header("x-simple-ai-session", &token)
        .send()
        .await
        .unwrap();
    assert_eq!(by_token.status(), 200);
    let summary: serde_json::Value = client
        .get(format!("{}/sessions/{session_id}", h.base))
        .header("x-simple-ai-session", &token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(summary["jobs"], 2);
    assert_eq!(summary["tasks"]["completed"], 4);
    assert_eq!(summary["last_seq"], after);
    let other_session = client
        .get(format!("{}/sessions/ses_other", h.base))
        .header("x-simple-ai-session", &token)
        .send()
        .await
        .unwrap();
    assert_eq!(other_session.status(), 404);
    let stranger = client
        .get(format!("{}/sessions/{session_id}", h.base))
        .bearer_auth(&h.other_key)
        .send()
        .await
        .unwrap();
    assert_eq!(stranger.status(), 404);
    let owner = client
        .get(format!("{}/sessions/{session_id}", h.base))
        .bearer_auth(&h.key)
        .send()
        .await
        .unwrap();
    assert_eq!(owner.status(), 200);

    // WebSocket: authenticate with the token message, replay from a cursor.
    let ws_url = format!(
        "{}/sessions/{session_id}/ws?after=1",
        h.base.replacen("http://", "ws://", 1)
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(ws_url).await.unwrap();
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        serde_json::json!({"type": "auth", "token": token}).to_string(),
    ))
    .await
    .unwrap();
    assert_eq!(next_json(&mut ws).await["type"], "auth_ok");
    let replayed = next_json(&mut ws).await;
    assert_eq!(replayed["type"], "event");
    assert_eq!(replayed["seq"], 2);
    assert_eq!(replayed["event"], events[1]["type"]);
    for expected in &events[2..] {
        assert_eq!(next_json(&mut ws).await["seq"], expected["seq"]);
    }
    // A new job in the session arrives live.
    assert_eq!(
        submit_in_session(&h, ocr_embed_spec("d"), &token)
            .await
            .status(),
        202
    );
    let live = next_json(&mut ws).await;
    assert_eq!(live["seq"], after + 1);

    // Deleting the session removes its jobs; the socket is told.
    let deleted: serde_json::Value = client
        .delete(format!("{}/sessions/{session_id}", h.base))
        .header("x-simple-ai-session", &token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(deleted["jobs_deleted"], 3);
    loop {
        let message = next_json(&mut ws).await;
        if message["type"] == "session_deleted" {
            break;
        }
    }
    let gone = client
        .get(format!("{}/sessions/{session_id}", h.base))
        .bearer_auth(&h.key)
        .send()
        .await
        .unwrap();
    assert_eq!(gone.status(), 404);
    h.stop.request();
}

#[tokio::test]
async fn websocket_rejects_a_wrong_token() {
    use futures_util::{SinkExt, StreamExt};
    let h = start().await;
    let first: serde_json::Value = submit(&h, ocr_embed_spec("a"), Some(b"img"))
        .await
        .json()
        .await
        .unwrap();
    let session_id = first["session_id"].as_str().unwrap();
    let ws_url = format!(
        "{}/sessions/{session_id}/ws",
        h.base.replacen("http://", "ws://", 1)
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(ws_url).await.unwrap();
    ws.send(tokio_tungstenite::tungstenite::Message::Text(
        r#"{"type":"auth","token":"sat_wrong"}"#.into(),
    ))
    .await
    .unwrap();
    let reply = ws.next().await.unwrap().unwrap();
    let reply: serde_json::Value = serde_json::from_str(reply.to_text().unwrap()).unwrap();
    assert_eq!(reply["type"], "auth_error");
    h.stop.request();
}

#[tokio::test]
async fn translation_and_audio_embedding_tasks_run() {
    let h = start().await;
    let response = submit(
        &h,
        serde_json::json!({"tasks": [
            {"id": "tr", "type": "translations",
             "body": {"model": "model-a", "input": ["ciao"], "target": "en"}},
            {"id": "audio", "type": "audio.embeddings",
             "options": {"model": "model-a", "namespace": "test.v1"}}
        ]}),
        Some(b"fake-audio"),
    )
    .await;
    assert_eq!(response.status(), 202);
    let id = response.json::<serde_json::Value>().await.unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let job = wait_finished(&h, &id).await;
    assert_eq!(job["status"], "completed", "{job}");
    assert_eq!(job["tasks"][0]["result"]["data"][0]["translation"], "hello");
    assert_eq!(job["tasks"][1]["result"]["dim"], 2);
    h.stop.request();
}

#[tokio::test]
async fn vision_endpoints_and_job_tasks_reach_the_runner() {
    let h = start().await;
    let client = reqwest::Client::new();

    let text: serde_json::Value = client
        .post(format!("{}/images/text-embeddings", h.base))
        .bearer_auth(&h.key)
        .json(&serde_json::json!({"model": "model-a", "input": ["a dog", "a cat"]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(text["data"].as_array().unwrap().len(), 2, "{text}");
    assert_eq!(text["model"], "model-a");

    let form = reqwest::multipart::Form::new()
        .text("options", r#"{"model":"model-a","max_faces":2}"#)
        .part(
            "file",
            reqwest::multipart::Part::bytes(&b"12345"[..]).file_name("p.jpg"),
        );
    let faces: serde_json::Value = client
        .post(format!("{}/faces", h.base))
        .bearer_auth(&h.key)
        .multipart(form)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(faces["width"], 5, "{faces}");
    assert_eq!(faces["faces"].as_array().unwrap().len(), 2);

    let bad = client
        .post(format!("{}/faces", h.base))
        .bearer_auth(&h.key)
        .multipart(
            reqwest::multipart::Form::new()
                .text("options", r#"{"model":"model-a","min_score":3}"#)
                .part(
                    "file",
                    reqwest::multipart::Part::bytes(&b"x"[..]).file_name("p.jpg"),
                ),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);

    let response = submit(
        &h,
        serde_json::json!({"tasks": [
            {"id": "clip", "type": "image.embeddings", "options": {"model": "model-a"}},
            {"id": "faces", "type": "faces", "options": {"model": "model-a", "max_faces": 3}}
        ]}),
        Some(b"photo-bytes"),
    )
    .await;
    assert_eq!(response.status(), 202);
    let id = response.json::<serde_json::Value>().await.unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let job = wait_finished(&h, &id).await;
    assert_eq!(job["status"], "completed", "{job}");
    assert_eq!(job["tasks"][0]["result"]["dim"], 2);
    assert_eq!(job["tasks"][1]["result"]["width"], 11);
    assert_eq!(
        job["tasks"][1]["result"]["faces"].as_array().unwrap().len(),
        3
    );

    let invalid = submit(
        &h,
        serde_json::json!({"tasks": [{"type": "faces", "options": {"model": "model-a"}}]}),
        None,
    )
    .await;
    assert_eq!(invalid.status(), 400);
    h.stop.request();
}
