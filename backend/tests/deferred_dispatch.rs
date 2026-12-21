//! Deferred dispatch against the real router and registry: a request allowed
//! to wait holds while its model is cold and goes as soon as a runner reports
//! the model loaded.
use simple_ai_backend::{
    gateway::{DeferredQueue, DeferredQueueConfig, RouterResidency},
    test_util, RequestScheduler,
};
use simple_ai_common::{EngineStatus, ModelInfo, RunnerHealth, RunnerStatus};
use std::{sync::Arc, time::Duration};

fn runner_status(loaded: bool) -> RunnerStatus {
    RunnerStatus {
        health: RunnerHealth::Healthy,
        capabilities: vec![],
        engines: vec![EngineStatus {
            engine_type: "test".into(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: if loaded {
                vec!["model-a".into()]
            } else {
                vec![]
            },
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
            batch_size: 4,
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

#[tokio::test]
async fn deferred_request_waits_for_cold_model_and_goes_when_it_loads() {
    let oidc = mock_oidc().await;
    let dir = tempfile::tempdir().unwrap();
    let mut config = test_util::test_config();
    config.oidc.issuer = oidc.uri();
    config.database.url = format!("sqlite:{}", dir.path().join("audit.db").display());
    config.gateway.enabled = true;
    let state = test_util::create_test_state_with_config(config).await;
    let queue = Arc::new(DeferredQueue::new(
        DeferredQueueConfig {
            max_wait: Duration::from_secs(600),
            chunk_size: 32,
            min_swap_tasks: 100,
            max_accumulate: Duration::from_secs(600),
            cold_start: Duration::ZERO,
        },
        Box::new(RouterResidency::new(
            state.inference_router.clone(),
            state.runner_registry.clone(),
        )),
    ));
    let scheduler = Arc::new(
        RequestScheduler::new(
            state.inference_router.clone(),
            state.runner_registry.clone(),
            state.wake_service.clone(),
            state.router_telemetry.clone(),
            None,
            state.config.routing.clone(),
        )
        .with_deferred(queue.clone()),
    );

    let (tx, _rx) = tokio::sync::mpsc::channel(8);
    state
        .runner_registry
        .register(
            "runner".into(),
            "runner".into(),
            None,
            runner_status(false),
            Some("http://127.0.0.1:9".into()),
            tx,
            None,
        )
        .await;

    // No max wait: never deferred, even for a cold model.
    assert!(scheduler.defer("model-a", None).await.is_none());

    let waiter = tokio::spawn({
        let scheduler = scheduler.clone();
        async move {
            scheduler
                .defer("model-a", Some(Duration::from_secs(300)))
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!waiter.is_finished(), "cold model must not release yet");
    let stats = queue.stats();
    assert_eq!(stats.len(), 1);
    assert_eq!(stats[0].model, "model-a");
    assert_eq!(stats[0].waiting, 1);

    let generation = state
        .runner_registry
        .get("runner")
        .await
        .unwrap()
        .generation;
    state
        .runner_registry
        .update_connection_status("runner", generation, runner_status(true))
        .await;
    let permit = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("released once the model is loaded")
        .unwrap();
    assert!(permit.is_some());
    assert_eq!(queue.stats()[0].in_flight, 1);
    drop(permit);
    assert!(queue.stats().is_empty());

    // Now resident: a deferred request goes straight through, without waiting
    // for a recheck or a timer. With the clock paused, any timer it waited on
    // would show as elapsed time; a slow host can't.
    tokio::time::pause();
    let started = tokio::time::Instant::now();
    assert!(scheduler
        .defer("model-a", Some(Duration::from_secs(300)))
        .await
        .is_some());
    assert_eq!(started.elapsed(), Duration::ZERO);
    tokio::time::resume();
}
