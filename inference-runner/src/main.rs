//! Simple AI Runner - abstracts local inference engines and exposes OpenAI-compatible API.
mod logging_setup;

use std::env;
use std::sync::Arc;

use simple_server::web::Router;
use tracing_subscriber::EnvFilter;

mod api;
mod capability;
mod config;
mod drain;
mod engine;
mod error;
mod gateway;
mod ocr;
mod room;
mod state;

use config::Config;
use engine::{
    AudioEmbeddingEngine, ClassificationEngine, EngineRegistry, ExtractionEngine, LlamaCppEngine,
    OllamaEngine, TtsEngine, VllmEngine,
};
use gateway::{GatewayClient, StatusCollector};
use ocr::{CliOcrProvider, OcrProvider};
use state::AppState;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const GIT_HASH: &str = env!("GIT_HASH");

fn print_version() {
    println!("simple-ai-runner {} ({})", VERSION, GIT_HASH);
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("Service failed: {error}");
        // A timed-out blocking operation must not extend runtime teardown forever.
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    // Handle --version / -V
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--version" || a == "-V") {
        print_version();
        return Ok(());
    }

    // Initialize tracing
    logging_setup::init(
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        false,
        false,
    )
    .map_err(|error| -> Box<dyn std::error::Error> { error })?;

    use simple_server::lifecycle::{Lifecycle, ShutdownOptions, Signals};
    let signals = Signals::install()?;
    let mut lifecycle = Lifecycle::new(ShutdownOptions {
        grace_period: std::time::Duration::from_secs(30),
    });

    // Load configuration
    let config = Config::load().map_err(|e| {
        format!(
            "Failed to load configuration: {}. \
             Make sure config.toml exists or set RUNNER__RUNNER__ID and RUNNER__RUNNER__NAME environment variables.",
            e
        )
    })?;
    config
        .validate_co_residency()
        .map_err(|e| format!("Invalid co-residency configuration: {e}"))?;
    tracing::info!(
        "Starting simple-ai-runner: {} ({})",
        config.runner.name,
        config.runner.id
    );

    // Create engine registry
    let registry = Arc::new(EngineRegistry::new());
    registry
        .configure_routes(config.model_routes.clone())
        .await
        .map_err(|e| format!("Invalid model_routes configuration: {e}"))?;
    registry
        .set_engine_resources(config.engine_resources.clone())
        .await;
    registry
        .set_co_resident_models(config.co_resident_models.clone())
        .await?;
    registry.set_min_residency(std::time::Duration::from_secs(config.min_residency_secs));
    let ocr_provider = if config.ocr.enabled {
        match CliOcrProvider::new(config.ocr.clone()) {
            Ok(provider) => {
                let provider = Arc::new(provider);
                match provider.health_check().await {
                    Ok(info) => {
                        tracing::info!(
                            "Registered OCR provider {} with modes {:?}",
                            info.provider,
                            info.modes
                        );
                        Some(provider as Arc<dyn ocr::OcrProvider>)
                    }
                    Err(e) => {
                        tracing::warn!("OCR enabled but health check failed: {}", e);
                        None
                    }
                }
            }
            Err(e) => {
                tracing::warn!("OCR enabled but provider config is invalid: {}", e);
                None
            }
        }
    } else {
        None
    };

    // Register enabled engines
    if let Some(halogen) = config.engines.halogen.as_ref().filter(|c| c.enabled) {
        registry
            .register(Arc::new(engine::HalogenEngine::new(halogen.clone())?))
            .await;
        tracing::info!(
            "Registered Halogen engine at {} ({} slots)",
            halogen.base_url,
            halogen.batch_size
        );
    }
    if let Some(ref ollama_config) = config.engines.ollama {
        if ollama_config.enabled {
            let engine = Arc::new(OllamaEngine::with_batch_size(
                &ollama_config.base_url,
                ollama_config.batch_size,
            ));
            registry.register(engine).await;
            tracing::info!(
                "Registered Ollama engine at {} (batch_size={})",
                ollama_config.base_url,
                ollama_config.batch_size
            );
        }
    }

    if let Some(ref llama_config) = config.engines.llama_cpp {
        if llama_config.enabled {
            let engine = Arc::new(LlamaCppEngine::new(llama_config.clone()));
            registry.register(engine).await;
            tracing::info!(
                "Registered llama.cpp engine: model_dir={}, binary={}",
                llama_config.model_dir,
                llama_config.server_binary
            );
        }
    }

    if let Some(ref audio_config) = config.engines.audio_embeddings {
        if audio_config.enabled {
            let engine = Arc::new(AudioEmbeddingEngine::new(audio_config.clone()));
            registry.register(engine).await;
            tracing::info!(
                "Registered audio embedding engine with {} models",
                audio_config.models.len()
            );
        }
    }

    if let Some(ref vision_config) = config.engines.vision {
        if vision_config.enabled {
            let engine = Arc::new(engine::VisionEngine::new(vision_config.clone()));
            registry.register(engine).await;
            tracing::info!(
                "Registered vision engine with {} models",
                vision_config.models.len()
            );
        }
    }

    if let Some(ref tts_config) = config.engines.tts {
        if tts_config.enabled {
            let engine = Arc::new(TtsEngine::new(tts_config.clone()));
            registry.register(engine).await;
            tracing::info!(
                "Registered TTS engine with {} models",
                tts_config.models.len()
            );
        }
    }

    if config.engines.decisions.enabled {
        registry
            .register(Arc::new(engine::DecisionEngine::new(
                config.engines.decisions.clone(),
            )?))
            .await;
        tracing::info!("Registered semantic decisions engine");
    }

    if config.engines.summaries.enabled {
        if !config.engine_resources.contains_key("summaries") {
            return Err("summaries requires the shared CUDA engine resource group".into());
        }
        registry
            .register(Arc::new(engine::SummaryEngine::new(
                config.engines.summaries.clone(),
            )?))
            .await;
        tracing::info!("Registered summaries engine");
    }
    if config.engines.tag.enabled {
        if !config.engine_resources.contains_key("tag") {
            return Err("tag requires the shared CUDA engine resource group".into());
        }
        registry
            .register(Arc::new(engine::TagEngine::new(
                config.engines.tag.clone(),
            )?))
            .await;
        tracing::info!("Registered tag engine");
    }

    if config.engines.tagger.enabled {
        if !config.engine_resources.contains_key("tagger") {
            return Err("tagger requires the shared CUDA engine resource group".into());
        }
        registry
            .register(Arc::new(engine::TagEngine::new_tagger(
                config.engines.tagger.clone(),
            )?))
            .await;
        tracing::info!("Registered tagger engine");
    }

    if config.engines.translation.enabled {
        if config.engines.translation.device != "cpu"
            && !config.engine_resources.contains_key("translation")
        {
            return Err("GPU/auto translation requires engine_resources.translation to name the shared GPU resource group".into());
        }
        registry
            .register(Arc::new(engine::TranslationEngine::new(
                config.engines.translation.clone(),
            )?))
            .await;
        tracing::info!("Registered translation engine");
    }

    if config.engines.text_embeddings.enabled {
        if !config.engine_resources.contains_key("text_embeddings") {
            return Err("text_embeddings requires an engine resource group (shared CUDA or independent CPU)".into());
        }
        registry
            .register(Arc::new(engine::TextEmbeddingEngine::new(
                config.engines.text_embeddings.clone(),
            )?))
            .await;
        tracing::info!("Registered text embedding engine");
    }

    if config.engines.extraction.enabled {
        let engine = Arc::new(ExtractionEngine::new(config.engines.extraction.clone())?);
        registry.register(engine).await;
        tracing::info!("Registered information extraction engine");
    }

    if let Some(ref classification_config) = config.engines.classification {
        if classification_config.enabled {
            let engine = Arc::new(ClassificationEngine::new(classification_config.clone()));
            registry.register(engine).await;
            tracing::info!(
                "Registered classification engine with {} models",
                classification_config.models.len()
            );
        }
    }

    if let Some(ref vllm_config) = config.engines.vllm {
        if vllm_config.enabled {
            let engine = Arc::new(VllmEngine::new(vllm_config.clone())?);
            registry.register(engine).await;
            tracing::info!(
                "Registered managed vLLM engine at {} with {} models",
                vllm_config.base_url,
                vllm_config.models.len()
            );
        }
    }

    // Idle unload goes through the resource gate, so it needs the engine's group.
    for (engine, secs) in &config.engine_idle_unload_secs {
        if !config.engine_resources.contains_key(engine) {
            return Err(format!(
                "engine_idle_unload_secs.{engine} needs an engine_resources entry for {engine}"
            )
            .into());
        }
        registry.set_idle_unload(engine, std::time::Duration::from_secs(*secs));
        tracing::info!("{engine} unloads after {secs} s without a request");
    }
    if !config.engine_idle_unload_secs.is_empty() {
        registry.spawn_idle_unloader(std::time::Duration::from_secs(30));
    }

    if let Some(dinonoma) = &config.dinonoma {
        registry.share_memory(room::Rooms::new(dinonoma.clone())?);
        tracing::info!("Asking {} for room before each load", dinonoma.url);
    }

    // Create shared state
    let state = Arc::new(AppState::new(
        config.clone(),
        registry.clone(),
        ocr_provider.clone(),
    ));

    let drain = registry.drain.clone();

    let drain_worker = drain.clone();
    let drain_stop = lifecycle.shutdown();
    lifecycle.service("drain", async move {
        drain_worker.run(drain_stop).await;
        Ok::<(), std::io::Error>(())
    })?;

    // Start gateway client if configured
    if let Some(ref gateway_config) = config.gateway {
        let status_collector = Arc::new(StatusCollector::new(
            config.clone(),
            registry.clone(),
            ocr_provider.is_some(),
        ));
        let client = GatewayClient::new(
            gateway_config.clone(),
            config.runner.id.clone(),
            config.runner.name.clone(),
            config.runner.machine_type.clone(),
            config.runner.mac_address.clone(),
            config.api.port,
            status_collector,
            registry,
        );

        let stop = lifecycle.shutdown();
        lifecycle.service("gateway", async move {
            client.run_until_shutdown(stop).await;
            Ok::<(), std::io::Error>(())
        })?;
        tracing::info!(
            "Gateway client started, connecting to {}",
            gateway_config.ws_url
        );
    } else {
        tracing::info!("No gateway configured, running in standalone mode");
    }

    // Build router
    let mut app = Router::new().nest("/v1", api::router(state.clone())).route(
        "/health",
        simple_server::web::routing::get(api::health::health),
    );
    // Outside /v1, so a draining runner can still release a reservation.
    if config.reservations.is_some() {
        app = app.merge(api::reservations::router());
        tracing::info!("Resource reservations enabled");
    }
    let app = app.layer(cors_policy()).with_state(state);

    // Start server
    let addr = format!("{}:{}", config.api.host, config.api.port);
    let listener = simple_server::http::bind(&addr).await?;
    // The address bound: with port 0, the one the system picked.
    tracing::info!("Listening on {}", listener.local_addr()?);
    lifecycle.service(
        "http",
        simple_server::web::serve(listener, app, lifecycle.shutdown()),
    )?;
    let report = lifecycle
        .run(
            async {
                tokio::select! {
                    signal = signals.wait() => signal,
                    _ = drain.stopped() => Ok(simple_server::lifecycle::ShutdownReason::Requested),
                }
            },
            async { Ok::<(), std::io::Error>(()) },
        )
        .await?;
    tracing::info!(?report, "Graceful shutdown complete");

    Ok(())
}

fn cors_policy() -> simple_server::cors::CorsLayer {
    simple_server::cors::CorsConfig::default()
        .allow_any_origin()
        .allow_any_method()
        .allow_any_header()
        .expose_any_header()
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
                    assert_eq!(response.headers()["access-control-expose-headers"], "*");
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
