//! Status collection from engines and capabilities.

use std::sync::Arc;

use simple_ai_common::{
    Capability, CapabilityInfo, CapabilityStatus, EngineStatus, ModelInfo, RunnerHealth,
    RunnerStatus,
};

use crate::config::Config;
use crate::engine::EngineRegistry;

/// Collects status from all engines and builds a RunnerStatus.
pub struct StatusCollector {
    config: Config,
    engine_registry: Arc<EngineRegistry>,
    ocr_available: bool,
}

impl StatusCollector {
    pub fn new(config: Config, engine_registry: Arc<EngineRegistry>, ocr_available: bool) -> Self {
        Self {
            config,
            engine_registry,
            ocr_available,
        }
    }

    /// Resolve a local engine model name to its canonical alias name.
    /// If an alias maps to this local name, returns the canonical name.
    /// Otherwise returns the original local name.
    fn resolve_to_canonical(&self, local_name: &str) -> String {
        // Reverse lookup: find alias key where value == local_name
        for (canonical, local) in &self.config.aliases.mappings {
            if local == local_name {
                return canonical.clone();
            }
        }
        local_name.to_string()
    }

    /// Resolve a canonical alias name to the local engine model name.
    /// If a mapping exists for this canonical name, returns the local name.
    /// Otherwise returns the original name unchanged.
    pub fn resolve_to_local(&self, canonical_name: &str) -> String {
        self.config
            .aliases
            .mappings
            .get(canonical_name)
            .cloned()
            .unwrap_or_else(|| canonical_name.to_string())
    }

    /// Collect current status from all engines.
    pub async fn collect(&self) -> RunnerStatus {
        let engines = self.collect_engine_status().await;
        let capabilities = self.collect_capabilities(&engines).await;
        let health = if let Some(health) = self.engine_registry.drain.health() {
            health
        } else if engines.is_empty() && self.ocr_available {
            RunnerHealth::Healthy
        } else {
            Self::compute_health(&engines)
        };

        let mut model_aliases = self.config.aliases.mappings.clone();
        model_aliases.extend(self.engine_registry.gateway_model_aliases().await);
        RunnerStatus {
            health,
            capabilities,
            engines,
            // TODO: Implement actual metrics collection (request counts, latency, GPU/CPU usage)
            metrics: None,
            model_aliases,
        }
    }

    /// Collect status from all registered engines.
    async fn collect_engine_status(&self) -> Vec<EngineStatus> {
        let mut statuses = Vec::new();
        let reserved = self.engine_registry.reserved_groups();

        for engine in self.engine_registry.all().await {
            let group = self.config.engine_resources.get(engine.engine_type());
            if let Some(group) = group.filter(|g| reserved.contains(*g)) {
                // A peer holds this machine's resource: offer nothing on it,
                // so the gateway routes elsewhere instead of getting a 503.
                statuses.push(EngineStatus {
                    engine_type: engine.engine_type().to_string(),
                    resource_group: Some(group.clone()),
                    is_healthy: true,
                    version: None,
                    loaded_models: vec![],
                    available_models: vec![],
                    error: None,
                    batch_size: engine.batch_size(),
                    prompt_cache: None,
                });
                continue;
            }
            let status = match engine.health_check().await {
                Ok(health) => {
                    // Get all available models from this engine
                    // Map local engine names to canonical alias names where configured
                    let available_models = match engine.list_models().await {
                        Ok(models) => models
                            .into_iter()
                            .map(|m| {
                                let canonical_id = self.resolve_to_canonical(&m.id);
                                let canonical_name = self.resolve_to_canonical(&m.name);
                                ModelInfo {
                                    revision: m.revision,
                                    id: canonical_id,
                                    name: canonical_name,
                                    size_bytes: m.size_bytes,
                                    parameter_count: m.parameter_count,
                                    context_length: m.context_length,
                                    quantization: m.quantization,
                                    modified_at: m.modified_at,
                                    reasoning: m.reasoning,
                                }
                            })
                            .collect(),
                        Err(_) => vec![],
                    };

                    // Map loaded model names to canonical aliases too
                    let loaded_models: Vec<String> = health
                        .models_loaded
                        .iter()
                        .map(|m| self.resolve_to_canonical(m))
                        .collect();

                    EngineStatus {
                        engine_type: engine.engine_type().to_string(),
                        resource_group: self
                            .config
                            .engine_resources
                            .get(engine.engine_type())
                            .cloned(),
                        is_healthy: health.is_healthy,
                        version: health.version,
                        loaded_models,
                        available_models,
                        error: None,
                        batch_size: engine.batch_size(),
                        prompt_cache: None,
                    }
                }
                Err(e) => EngineStatus {
                    engine_type: engine.engine_type().to_string(),
                    resource_group: self
                        .config
                        .engine_resources
                        .get(engine.engine_type())
                        .cloned(),
                    is_healthy: false,
                    version: None,
                    loaded_models: vec![],
                    available_models: vec![],
                    error: Some(e.to_string()),
                    batch_size: engine.batch_size(),
                    prompt_cache: None,
                },
            };
            statuses.push(status);
        }

        statuses
    }

    /// Collect capability status based on engine state and config mappings.
    async fn collect_capabilities(&self, engines: &[EngineStatus]) -> Vec<CapabilityInfo> {
        let mut capabilities = Vec::new();
        let loaded_models: Vec<&str> = engines
            .iter()
            .flat_map(|e| e.loaded_models.iter().map(|s| s.as_str()))
            .collect();

        // Check each configured capability mapping
        for (model_id, caps) in &self.config.capabilities.mappings {
            for cap in caps {
                let status = if loaded_models.contains(&model_id.as_str()) {
                    CapabilityStatus::Loaded
                } else {
                    CapabilityStatus::Unloaded
                };

                capabilities.push(CapabilityInfo {
                    capability: *cap,
                    status,
                    model_id: model_id.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: None,
                });
            }
        }

        // Add default capabilities if no mappings configured
        if capabilities.is_empty() {
            // Report all loaded models as capable of large_chat by default
            for engine in engines.iter().filter(|engine| {
                matches!(
                    engine.engine_type.as_str(),
                    "ollama" | "llama_cpp" | "vllm" | "halogen"
                )
            }) {
                for model in &engine.loaded_models {
                    capabilities.push(CapabilityInfo {
                        capability: Capability::LargeChat,
                        status: CapabilityStatus::Loaded,
                        model_id: model.clone(),
                        active_requests: 0,
                        avg_latency_ms: None,
                        metadata: None,
                    });
                }
            }
        }

        for engine in engines
            .iter()
            .filter(|e| e.engine_type == "text_embeddings")
        {
            for model in &engine.available_models {
                if !capabilities
                    .iter()
                    .any(|c| c.capability == Capability::Embeddings && c.model_id == model.id)
                {
                    capabilities.push(CapabilityInfo {
                        capability: Capability::Embeddings,
                        status: if engine.loaded_models.contains(&model.id) {
                            CapabilityStatus::Loaded
                        } else {
                            CapabilityStatus::Unloaded
                        },
                        model_id: model.id.clone(),
                        active_requests: 0,
                        avg_latency_ms: None,
                        metadata: None,
                    });
                }
            }
        }

        for engine in engines
            .iter()
            .filter(|engine| engine.engine_type == "classification")
        {
            for model in &engine.available_models {
                if capabilities.iter().any(|info| {
                    info.capability == Capability::TextClassification && info.model_id == model.id
                }) {
                    continue;
                }
                capabilities.push(CapabilityInfo {
                    capability: Capability::TextClassification,
                    status: if engine.loaded_models.contains(&model.id) {
                        CapabilityStatus::Loaded
                    } else {
                        CapabilityStatus::Unloaded
                    },
                    model_id: model.id.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: None,
                });
            }
        }

        for engine in engines
            .iter()
            .filter(|engine| engine.engine_type == "decisions")
        {
            for model in &engine.available_models {
                capabilities.push(CapabilityInfo {
                    capability: Capability::SemanticDecisions,
                    status: if engine.loaded_models.contains(&model.id) && engine.is_healthy { CapabilityStatus::Loaded }
                        else if !engine.is_healthy { CapabilityStatus::Error { message: "decision runtime unhealthy".into() } }
                        else { CapabilityStatus::Unloaded },
                    model_id: model.id.clone(), active_requests: 0, avg_latency_ms: None,
                    metadata: Some(serde_json::json!({"types":["boolean","choice","rating"],"max_options":16,"max_questions":128,"context":simple_ai_common::DECISION_MAX_TOKENS,"revision":simple_ai_common::DECISION_REVISION})),
                });
            }
        }

        // Chat models that also serve decisions, on the same loaded weights.
        for engine in engines
            .iter()
            .filter(|engine| engine.engine_type == "llama_cpp")
        {
            for model in &engine.available_models {
                let local = self.resolve_to_local(&model.id);
                if !self.config.engines.llama_cpp.as_ref().is_some_and(|c| {
                    c.models
                        .iter()
                        .any(|(id, m)| m.decisions && id.eq_ignore_ascii_case(&local))
                }) {
                    continue;
                }
                capabilities.push(CapabilityInfo {
                    capability: Capability::SemanticDecisions,
                    status: if engine.loaded_models.contains(&model.id) {
                        CapabilityStatus::Loaded
                    } else {
                        CapabilityStatus::Unloaded
                    },
                    model_id: model.id.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: Some(serde_json::json!({
                        "types": ["boolean", "choice", "rating"],
                        "max_options": 16,
                        "max_questions": 128,
                        "context": simple_ai_common::DECISION_MAX_TOKENS,
                        "not_enough_information": true,
                    })),
                });
            }
        }

        for engine in engines
            .iter()
            .filter(|engine| engine.engine_type == "extraction")
        {
            for model in &engine.available_models {
                if capabilities.iter().any(|info| {
                    info.capability == Capability::InformationExtraction
                        && info.model_id == model.id
                }) {
                    continue;
                }
                capabilities.push(CapabilityInfo {
                    capability: Capability::InformationExtraction,
                    status: if engine.loaded_models.contains(&model.id) {
                        CapabilityStatus::Loaded
                    } else {
                        CapabilityStatus::Unloaded
                    },
                    model_id: model.id.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: None,
                });
            }
        }

        for engine in engines
            .iter()
            .filter(|engine| engine.engine_type == "translation")
        {
            for model in &engine.available_models {
                if capabilities.iter().any(|info| {
                    info.capability == Capability::Translation && info.model_id == model.id
                }) {
                    continue;
                }
                capabilities.push(CapabilityInfo {
                    capability: Capability::Translation,
                    status: if engine.loaded_models.contains(&model.id) {
                        CapabilityStatus::Loaded
                    } else {
                        CapabilityStatus::Unloaded
                    },
                    model_id: model.id.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: None,
                });
            }
        }

        if self.ocr_available {
            let provider_info = simple_ai_common::OcrProviderInfo {
                provider: self.config.ocr.provider.clone(),
                provider_version: None,
                modes: self.config.ocr.modes.clone(),
                features: self.config.ocr.features.clone(),
                languages: self.config.ocr.languages.clone(),
            };
            capabilities.push(CapabilityInfo {
                capability: Capability::Ocr,
                status: CapabilityStatus::Loaded,
                model_id: self.config.ocr.provider.clone(),
                active_requests: 0,
                avg_latency_ms: None,
                metadata: serde_json::to_value(provider_info).ok(),
            });
        }

        if let Some(audio_config) = &self.config.engines.audio_embeddings {
            if audio_config.enabled && !audio_config.models.is_empty() {
                let provider_info = simple_ai_common::AudioEmbeddingProviderInfo {
                    provider: audio_config.provider.clone(),
                    provider_version: None,
                    models: audio_config
                        .models
                        .iter()
                        .map(|model| simple_ai_common::AudioEmbeddingModelInfo {
                            id: model.id.clone(),
                            provider: model
                                .provider
                                .clone()
                                .unwrap_or_else(|| audio_config.provider.clone()),
                            provider_version: None,
                            namespaces: model.namespaces.clone(),
                        })
                        .collect(),
                    max_file_bytes: audio_config.max_file_mb * 1024 * 1024,
                };
                capabilities.push(CapabilityInfo {
                    capability: Capability::AudioEmbeddings,
                    status: CapabilityStatus::Loaded,
                    model_id: audio_config.provider.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: serde_json::to_value(provider_info).ok(),
                });
            }
        }

        if let Some(tts_config) = &self.config.engines.tts {
            if tts_config.enabled && !tts_config.models.is_empty() {
                let provider_info = simple_ai_common::SpeechProviderInfo {
                    provider: tts_config.provider.clone(),
                    provider_version: None,
                    models: tts_config
                        .models
                        .iter()
                        .map(|model| simple_ai_common::SpeechModelInfo {
                            id: model.id.clone(),
                            provider: model
                                .provider
                                .clone()
                                .unwrap_or_else(|| tts_config.provider.clone()),
                            provider_version: None,
                            voices: model.voices.clone(),
                            response_formats: model.response_formats.clone(),
                            supports_sse: model.supports_sse,
                        })
                        .collect(),
                    max_input_chars: tts_config.max_input_chars,
                };
                capabilities.push(CapabilityInfo {
                    capability: Capability::Tts,
                    status: CapabilityStatus::Loaded,
                    model_id: tts_config.provider.clone(),
                    active_requests: 0,
                    avg_latency_ms: None,
                    metadata: serde_json::to_value(provider_info).ok(),
                });
            }
        }

        capabilities
    }

    /// Determine overall health based on engine states.
    fn compute_health(engines: &[EngineStatus]) -> RunnerHealth {
        if engines.is_empty() {
            return RunnerHealth::Starting;
        }

        let healthy_count = engines.iter().filter(|e| e.is_healthy).count();

        if healthy_count == engines.len() {
            RunnerHealth::Healthy
        } else if healthy_count > 0 {
            RunnerHealth::Degraded
        } else {
            RunnerHealth::Unhealthy
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        AliasesConfig, ApiConfig, CapabilitiesConfig, Config, EnginesConfig, OcrConfig,
        RunnerConfig,
    };
    use std::collections::HashMap;

    fn test_config() -> Config {
        Config {
            runner: RunnerConfig {
                id: "test".to_string(),
                name: "Test".to_string(),
                machine_type: None,
                mac_address: None,
            },
            api: ApiConfig::default(),
            gateway: None,
            engines: EnginesConfig::default(),
            capabilities: CapabilitiesConfig::default(),
            aliases: AliasesConfig::default(),
            model_routes: Default::default(),
            co_resident_models: Default::default(),
            vram_budget_mib: Default::default(),
            device_vram_mib: Default::default(),
            min_residency_secs: 0,
            engine_resources: Default::default(),
            engine_idle_unload_secs: Default::default(),
            ocr: OcrConfig::default(),
            reservations: None,
            dinonoma: None,
        }
    }

    fn test_config_with_mappings() -> Config {
        let mut config = test_config();
        let mut mappings = HashMap::new();
        mappings.insert("llama3.2:3b".to_string(), vec![Capability::FastChat]);
        mappings.insert("qwen2.5:72b".to_string(), vec![Capability::LargeChat]);
        config.capabilities.mappings = mappings;
        config
    }

    #[tokio::test]
    async fn summaries_advertise_unloaded_model_without_rewriting_it_to_a_class_alias() {
        let config = test_config();
        let registry = Arc::new(EngineRegistry::new());
        registry
            .register(Arc::new(
                crate::engine::SummaryEngine::new(crate::config::SummaryEngineConfig {
                    command: vec!["python3".into()],
                    model_path: "fixture".into(),
                    ..Default::default()
                })
                .unwrap(),
            ))
            .await;
        let status = StatusCollector::new(config, registry, false)
            .collect()
            .await;
        assert_eq!(
            status.engines[0].available_models[0].id,
            simple_ai_common::SUMMARY_MODEL
        );
        assert!(status.engines[0].loaded_models.is_empty());
        assert_eq!(status.engines[0].batch_size, 1);
        assert!(!status.model_aliases.contains_key("class:summarize"));
    }

    #[tokio::test]
    async fn reserved_resource_group_advertises_no_models() {
        let mut config = test_config();
        config
            .engine_resources
            .insert("summaries".into(), "gpu:0".into());
        let registry = Arc::new(EngineRegistry::new());
        registry
            .register(Arc::new(
                crate::engine::SummaryEngine::new(crate::config::SummaryEngineConfig {
                    command: vec!["python3".into()],
                    model_path: "fixture".into(),
                    ..Default::default()
                })
                .unwrap(),
            ))
            .await;
        registry
            .set_engine_resources(config.engine_resources.clone())
            .await;
        let collector = StatusCollector::new(config, registry.clone(), false);
        assert!(!collector.collect().await.engines[0]
            .available_models
            .is_empty());
        registry
            .reserve_resource("gpu:0", "peer", std::time::Duration::from_secs(60))
            .await
            .unwrap();
        let engine = &collector.collect().await.engines[0];
        assert!(engine.available_models.is_empty() && engine.is_healthy);
        registry.release_resource("gpu:0", "peer");
        assert!(!collector.collect().await.engines[0]
            .available_models
            .is_empty());
    }

    #[tokio::test]
    async fn halogen_only_runner_advertises_loaded_chat_capability() {
        let collector = StatusCollector::new(test_config(), Arc::new(EngineRegistry::new()), false);
        let engines = vec![EngineStatus {
            engine_type: "halogen".into(),
            resource_group: Some("gpu:0".into()),
            is_healthy: true,
            version: None,
            loaded_models: vec!["uncensored".into()],
            available_models: vec![],
            error: None,
            batch_size: 4,
            prompt_cache: None,
        }];
        let capabilities = collector.collect_capabilities(&engines).await;
        assert!(capabilities.iter().any(|c| c.model_id == "uncensored"
            && c.capability == Capability::LargeChat
            && c.status == CapabilityStatus::Loaded));
    }

    #[tokio::test]
    async fn test_collect_capabilities_with_mappings() {
        let config = test_config_with_mappings();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);

        let engines = vec![EngineStatus {
            engine_type: "ollama".to_string(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec!["llama3.2:3b".to_string()],
            available_models: vec![],
            error: None,
            batch_size: 1,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;

        // Should have 2 capabilities (one loaded, one unloaded)
        assert_eq!(capabilities.len(), 2);

        let fast_chat = capabilities
            .iter()
            .find(|c| c.capability == Capability::FastChat);
        assert!(fast_chat.is_some());
        assert_eq!(fast_chat.unwrap().status, CapabilityStatus::Loaded);

        let large_chat = capabilities
            .iter()
            .find(|c| c.capability == Capability::LargeChat);
        assert!(large_chat.is_some());
        assert_eq!(large_chat.unwrap().status, CapabilityStatus::Unloaded);
    }

    #[tokio::test]
    async fn test_collect_capabilities_default_behavior() {
        let config = test_config(); // No mappings
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);

        let engines = vec![EngineStatus {
            engine_type: "ollama".to_string(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec!["some-model".to_string()],
            available_models: vec![],
            error: None,
            batch_size: 1,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;

        // Without mappings, loaded models default to LargeChat
        assert_eq!(capabilities.len(), 1);
        assert_eq!(capabilities[0].capability, Capability::LargeChat);
        assert_eq!(capabilities[0].model_id, "some-model");
    }

    #[tokio::test]
    async fn test_collect_capabilities_no_loaded_models() {
        let config = test_config();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);

        let engines = vec![EngineStatus {
            engine_type: "ollama".to_string(),
            resource_group: None,
            is_healthy: true,
            version: None,
            loaded_models: vec![],
            available_models: vec![],
            error: None,
            batch_size: 1,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;

        // No mappings + no loaded models = empty capabilities
        assert!(capabilities.is_empty());
    }

    #[tokio::test]
    async fn test_collect_capabilities_with_ocr_provider() {
        let config = test_config();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, true);

        let capabilities = collector.collect_capabilities(&[]).await;
        let ocr = capabilities
            .iter()
            .find(|c| c.capability == Capability::Ocr)
            .expect("OCR capability should be advertised");

        assert_eq!(ocr.status, CapabilityStatus::Loaded);
        assert_eq!(ocr.model_id, "paddleocr");
        assert!(ocr.metadata.is_some());
    }

    #[tokio::test]
    async fn test_collect_capabilities_with_audio_embedding_engine() {
        let mut config = test_config();
        config.engines.audio_embeddings = Some(crate::config::AudioEmbeddingEngineConfig {
            enabled: true,
            provider: "rustentia-audio".to_string(),
            command: vec!["provider".to_string()],
            models: vec![crate::config::AudioEmbeddingModelConfig {
                id: "musicfm-msd".to_string(),
                name: Some("MusicFM MSD".to_string()),
                provider: None,
                size_bytes: None,
                namespaces: vec![simple_ai_common::AudioEmbeddingNamespaceInfo {
                    namespace: "musicfm.mean.v1".to_string(),
                    dim: 1024,
                    dtype: "float32".to_string(),
                    description: None,
                }],
            }],
            max_loaded_models: 1,
            opportunistic_unload_cooldown_secs: 600,
            max_file_mb: 100,
            startup_timeout_secs: 300,
            shutdown_timeout_secs: 10,
        });
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);

        let capabilities = collector.collect_capabilities(&[]).await;
        let audio = capabilities
            .iter()
            .find(|c| c.capability == Capability::AudioEmbeddings)
            .expect("audio embedding capability");
        assert_eq!(audio.status, CapabilityStatus::Loaded);
        assert!(audio.metadata.is_some());
    }

    #[tokio::test]
    async fn classification_engine_advertises_models_automatically() {
        let config = test_config();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);
        let model_id = "MoritzLaurer/bge-m3-zeroshot-v2.0".to_string();
        let engines = vec![EngineStatus {
            engine_type: "classification".to_string(),
            resource_group: Some("cuda:0".to_string()),
            is_healthy: true,
            version: None,
            loaded_models: vec![model_id.clone()],
            available_models: vec![simple_ai_common::ModelInfo {
                revision: None,
                id: model_id.clone(),
                name: "BGE-M3 Zero-shot".to_string(),
                size_bytes: Some(1_140_000_000),
                parameter_count: Some(568_000_000),
                context_length: Some(8192),
                quantization: Some("F16".to_string()),
                modified_at: None,
                reasoning: None,
            }],
            error: None,
            batch_size: 64,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;
        assert_eq!(capabilities.len(), 1);
        assert_eq!(capabilities[0].capability, Capability::TextClassification);
        assert_eq!(capabilities[0].status, CapabilityStatus::Loaded);
        assert_eq!(capabilities[0].model_id, model_id);
    }

    #[tokio::test]
    async fn extraction_engine_advertises_models_automatically() {
        let config = test_config();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);
        let model_id = "fastino/gliner2.5-multi-v1".to_string();
        let engines = vec![EngineStatus {
            engine_type: "extraction".to_string(),
            resource_group: Some("cuda:0".to_string()),
            is_healthy: true,
            version: None,
            loaded_models: vec![model_id.clone()],
            available_models: vec![simple_ai_common::ModelInfo {
                revision: None,
                id: model_id.clone(),
                name: "BGE-M3 Zero-shot".to_string(),
                size_bytes: Some(1_140_000_000),
                parameter_count: Some(568_000_000),
                context_length: Some(8192),
                quantization: Some("F16".to_string()),
                modified_at: None,
                reasoning: None,
            }],
            error: None,
            batch_size: 64,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;
        assert_eq!(capabilities.len(), 1);
        assert_eq!(
            capabilities[0].capability,
            Capability::InformationExtraction
        );
        assert_eq!(capabilities[0].status, CapabilityStatus::Loaded);
        assert_eq!(capabilities[0].model_id, model_id);
    }

    #[tokio::test]
    async fn translation_engine_advertises_models_automatically() {
        let config = test_config();
        let registry = std::sync::Arc::new(crate::engine::EngineRegistry::new());
        let collector = StatusCollector::new(config, registry, false);
        let model_id = "google/madlad400-3b-mt".to_string();
        let engines = vec![EngineStatus {
            engine_type: "translation".to_string(),
            resource_group: Some("cuda:0".to_string()),
            is_healthy: true,
            version: None,
            loaded_models: vec![model_id.clone()],
            available_models: vec![simple_ai_common::ModelInfo {
                revision: None,
                id: model_id.clone(),
                name: "BGE-M3 Zero-shot".to_string(),
                size_bytes: Some(1_140_000_000),
                parameter_count: Some(568_000_000),
                context_length: Some(8192),
                quantization: Some("F16".to_string()),
                modified_at: None,
                reasoning: None,
            }],
            error: None,
            batch_size: 64,
            prompt_cache: None,
        }];

        let capabilities = collector.collect_capabilities(&engines).await;
        assert_eq!(capabilities.len(), 1);
        assert_eq!(capabilities[0].capability, Capability::Translation);
        assert_eq!(capabilities[0].status, CapabilityStatus::Loaded);
        assert_eq!(capabilities[0].model_id, model_id);
    }

    #[test]
    fn test_compute_health_all_healthy() {
        let engines = vec![
            EngineStatus {
                engine_type: "ollama".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: vec![],
                available_models: vec![],
                error: None,
                batch_size: 1,
                prompt_cache: None,
            },
            EngineStatus {
                engine_type: "llama_cpp".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: vec![],
                available_models: vec![],
                error: None,
                batch_size: 1,
                prompt_cache: None,
            },
        ];
        assert_eq!(
            StatusCollector::compute_health(&engines),
            RunnerHealth::Healthy
        );
    }

    #[test]
    fn test_compute_health_some_unhealthy() {
        let engines = vec![
            EngineStatus {
                engine_type: "ollama".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: vec![],
                available_models: vec![],
                error: None,
                batch_size: 1,
                prompt_cache: None,
            },
            EngineStatus {
                engine_type: "llama_cpp".to_string(),
                resource_group: None,
                is_healthy: false,
                version: None,
                loaded_models: vec![],
                available_models: vec![],
                error: Some("Connection failed".to_string()),
                batch_size: 1,
                prompt_cache: None,
            },
        ];
        assert_eq!(
            StatusCollector::compute_health(&engines),
            RunnerHealth::Degraded
        );
    }

    #[test]
    fn test_compute_health_all_unhealthy() {
        let engines = vec![EngineStatus {
            engine_type: "ollama".to_string(),
            resource_group: None,
            is_healthy: false,
            version: None,
            loaded_models: vec![],
            available_models: vec![],
            error: Some("Down".to_string()),
            batch_size: 1,
            prompt_cache: None,
        }];
        assert_eq!(
            StatusCollector::compute_health(&engines),
            RunnerHealth::Unhealthy
        );
    }

    #[test]
    fn test_compute_health_no_engines() {
        let engines: Vec<EngineStatus> = vec![];
        assert_eq!(
            StatusCollector::compute_health(&engines),
            RunnerHealth::Starting
        );
    }
}
