//! Process-backed image embedding and face analysis engine.
//!
//! Each configured model runs as a long-lived local provider process
//! (`scripts/simple_ai_vision_provider.py`), started on load and stopped on
//! unload, like the audio embedding engine.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use reqwest::Client;
use simple_ai_common::{
    ChatCompletionRequest, ChatCompletionResponse, FaceOptions, FaceResponse,
    ImageEmbeddingOptions, ImageEmbeddingResponse, ImageTextEmbeddingRequest,
    ImageTextEmbeddingResponse,
};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock, Semaphore};

use super::{ChatCompletionStream, EngineHealth, InferenceEngine, ModelInfo};
use crate::config::{VisionEngineConfig, VisionModelConfig, VisionModelKind};
use crate::error::{Error, Result};

struct ProviderProcess {
    port: u16,
    process: Mutex<Option<Child>>,
    last_used: Mutex<Instant>,
}

impl ProviderProcess {
    async fn is_alive(&self) -> bool {
        match self.process.lock().await.as_mut() {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }

    async fn terminate(&self, timeout_secs: u64) {
        let Some(mut child) = self.process.lock().await.take() else {
            return;
        };
        let _ = child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait()).await;
    }
}

/// Least recently used loaded model other than `target`; with `force` false,
/// only one idle for at least `cooldown`.
fn eviction_candidate(
    loaded: &[(String, Instant)],
    target: &str,
    cooldown: Duration,
    force: bool,
    now: Instant,
) -> Option<String> {
    loaded
        .iter()
        .filter(|(id, _)| id != target)
        .filter(|(_, used)| force || now.duration_since(*used) >= cooldown)
        .min_by_key(|(_, used)| *used)
        .map(|(id, _)| id.clone())
}

pub struct VisionEngine {
    revisions: super::revision::Revisions,
    config: VisionEngineConfig,
    http_client: Client,
    servers: RwLock<HashMap<String, Arc<ProviderProcess>>>,
    startup: Semaphore,
}

impl VisionEngine {
    pub fn new(config: VisionEngineConfig) -> Self {
        Self {
            revisions: Default::default(),
            config,
            http_client: Client::new(),
            servers: RwLock::new(HashMap::new()),
            startup: Semaphore::new(1),
        }
    }

    fn model(&self, model_id: &str) -> Option<&VisionModelConfig> {
        self.config.models.iter().find(|m| m.id == model_id)
    }

    fn model_info(&self, model: &VisionModelConfig) -> ModelInfo {
        ModelInfo {
            revision: self.revisions.get(&model.id),
            id: model.id.clone(),
            name: model.name.clone().unwrap_or_else(|| model.id.clone()),
            size_bytes: model.size_bytes,
            parameter_count: None,
            context_length: None,
            quantization: None,
            modified_at: None,
            reasoning: None,
        }
    }

    /// The model, if configured with `kind`.
    fn model_of_kind(&self, model_id: &str, kind: VisionModelKind) -> Result<&VisionModelConfig> {
        let model = self
            .model(model_id)
            .ok_or_else(|| Error::ModelNotFound(model_id.to_string()))?;
        if model.kind != kind {
            return Err(Error::InvalidRequest(format!(
                "{model_id} serves {}, not {}",
                model.kind.as_str(),
                kind.as_str()
            )));
        }
        Ok(model)
    }

    fn check_file(&self, bytes: &[u8]) -> Result<()> {
        let max = self.config.max_file_mb * 1024 * 1024;
        if bytes.is_empty() {
            return Err(Error::InvalidRequest("image file is empty".into()));
        }
        if bytes.len() as u64 > max {
            return Err(Error::InvalidRequest(format!(
                "file exceeds runner image limit of {max} bytes"
            )));
        }
        Ok(())
    }

    fn build_command(&self, model: &VisionModelConfig, port: u16) -> Result<Command> {
        let (program, args) = self.config.command.split_first().ok_or_else(|| {
            Error::InvalidRequest("engines.vision.command is required".to_string())
        })?;
        let mut command = Command::new(program);
        command
            .args(args)
            .arg("--model")
            .arg(&model.id)
            .arg("--port")
            .arg(port.to_string())
            .arg("--kind")
            .arg(model.kind.as_str())
            .args(&model.args);
        Ok(command)
    }

    async fn loaded(&self) -> Vec<(String, Instant)> {
        let servers = self.servers.read().await;
        let mut loaded = Vec::new();
        for (id, server) in servers.iter() {
            if server.is_alive().await {
                loaded.push((id.clone(), *server.last_used.lock().await));
            }
        }
        loaded
    }

    async fn ensure_capacity(&self, target: &str) -> Result<()> {
        if self.config.max_loaded_models == 0 {
            return Err(Error::Internal(
                "engines.vision.max_loaded_models must be at least 1".to_string(),
            ));
        }
        loop {
            let loaded = self.loaded().await;
            if loaded.len() < self.config.max_loaded_models
                || loaded.iter().any(|(id, _)| id == target)
            {
                return Ok(());
            }
            let cooldown = Duration::from_secs(self.config.opportunistic_unload_cooldown_secs);
            let now = Instant::now();
            let victim = eviction_candidate(&loaded, target, cooldown, false, now)
                .or_else(|| eviction_candidate(&loaded, target, cooldown, true, now))
                .ok_or_else(|| {
                    Error::Internal(format!(
                        "cannot make room for vision model {target}: no evictable providers"
                    ))
                })?;
            tracing::info!("Unloading vision model {victim} to load {target}");
            self.unload_model(&victim).await?;
        }
    }

    /// The running provider for a model, marked as used now.
    async fn server(&self, model_id: &str) -> Result<Arc<ProviderProcess>> {
        let server = self
            .servers
            .read()
            .await
            .get(model_id)
            .cloned()
            .ok_or_else(|| Error::ModelNotLoaded(model_id.to_string()))?;
        if !server.is_alive().await {
            return Err(Error::EngineNotAvailable(format!(
                "vision provider for {model_id} is not running"
            )));
        }
        *server.last_used.lock().await = Instant::now();
        Ok(server)
    }

    async fn read_response<T: serde::de::DeserializeOwned>(
        response: reqwest::Response,
    ) -> Result<T> {
        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            // The provider answers 400 for input it cannot use (not an image, ...).
            if status == reqwest::StatusCode::BAD_REQUEST {
                return Err(Error::InvalidRequest(body));
            }
            return Err(Error::InferenceFailed(format!("HTTP {status}: {body}")));
        }
        response
            .json()
            .await
            .map_err(|e| Error::InferenceFailed(e.to_string()))
    }

    async fn post_image<T: serde::de::DeserializeOwned>(
        &self,
        model_id: &str,
        path: &str,
        file_name: String,
        file_bytes: Vec<u8>,
        options_json: String,
    ) -> Result<T> {
        let server = self.server(model_id).await?;
        let form = reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(file_bytes).file_name(file_name),
            )
            .text("options", options_json);
        let response = self
            .http_client
            .post(format!("http://127.0.0.1:{}{path}", server.port))
            .multipart(form)
            .send()
            .await
            .map_err(|e| Error::Communication(e.to_string()))?;
        Self::read_response(response).await
    }

    fn check_routed(requested: &str, routed: &str) -> Result<()> {
        if requested != routed {
            return Err(Error::InvalidRequest(format!(
                "options.model {requested} does not match routed model {routed}"
            )));
        }
        Ok(())
    }
}

#[async_trait]
impl InferenceEngine for VisionEngine {
    fn engine_type(&self) -> &'static str {
        "vision"
    }

    async fn health_check(&self) -> Result<EngineHealth> {
        Ok(EngineHealth {
            is_healthy: true,
            version: None,
            models_loaded: self.loaded().await.into_iter().map(|(id, _)| id).collect(),
        })
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(self
            .config
            .models
            .iter()
            .map(|m| self.model_info(m))
            .collect())
    }

    async fn get_model(&self, model_id: &str) -> Result<Option<ModelInfo>> {
        Ok(self.model(model_id).map(|m| self.model_info(m)))
    }

    async fn load_model(&self, model_id: &str) -> Result<()> {
        let _permit = self
            .startup
            .acquire()
            .await
            .map_err(|e| Error::Internal(e.to_string()))?;
        if let Some(server) = self.servers.read().await.get(model_id) {
            if server.is_alive().await {
                return Ok(());
            }
        }
        let model = self
            .model(model_id)
            .ok_or_else(|| Error::ModelNotFound(model_id.to_string()))?
            .clone();
        // A provider that died leaves a stale entry; drop it before loading again.
        self.unload_model(model_id).await?;
        self.ensure_capacity(model_id).await?;

        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| Error::Internal(e.to_string()))?;
        let port = listener
            .local_addr()
            .map_err(|e| Error::Internal(e.to_string()))?
            .port();
        drop(listener);

        let mut command = self.build_command(&model, port)?;
        let process = super::provider::start(
            &mut command,
            &self.http_client,
            "vision",
            model_id,
            port,
            self.config.startup_timeout_secs,
        )
        .await?;
        self.servers.write().await.insert(
            model_id.to_string(),
            Arc::new(ProviderProcess {
                port,
                process: Mutex::new(Some(process)),
                last_used: Mutex::new(Instant::now()),
            }),
        );
        Ok(())
    }

    async fn unload_model(&self, model_id: &str) -> Result<()> {
        let removed = self.servers.write().await.remove(model_id);
        if let Some(server) = removed {
            server.terminate(self.config.shutdown_timeout_secs).await;
        }
        Ok(())
    }

    async fn chat_completion(
        &self,
        _model_id: &str,
        _request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        Err(Error::NotSupported(
            "vision engine does not support chat".to_string(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        _model_id: &str,
        _request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionStream> {
        Err(Error::NotSupported(
            "vision engine does not support chat".to_string(),
        ))
    }

    async fn image_embedding(
        &self,
        model_id: &str,
        file_name: String,
        file_bytes: Vec<u8>,
        options: &ImageEmbeddingOptions,
    ) -> Result<ImageEmbeddingResponse> {
        Self::check_routed(&options.model, model_id)?;
        self.model_of_kind(model_id, VisionModelKind::ImageEmbedding)?;
        self.check_file(&file_bytes)?;
        let options_json =
            serde_json::to_string(options).map_err(|e| Error::InvalidRequest(e.to_string()))?;
        self.post_image(
            model_id,
            "/v1/images/embeddings",
            file_name,
            file_bytes,
            options_json,
        )
        .await
    }

    async fn image_text_embedding(
        &self,
        model_id: &str,
        request: &ImageTextEmbeddingRequest,
    ) -> Result<ImageTextEmbeddingResponse> {
        Self::check_routed(&request.model, model_id)?;
        self.model_of_kind(model_id, VisionModelKind::ImageEmbedding)?;
        request.validate().map_err(Error::InvalidRequest)?;
        let server = self.server(model_id).await?;
        let response = self
            .http_client
            .post(format!(
                "http://127.0.0.1:{}/v1/images/text-embeddings",
                server.port
            ))
            .json(request)
            .send()
            .await
            .map_err(|e| Error::Communication(e.to_string()))?;
        Self::read_response(response).await
    }

    async fn faces(
        &self,
        model_id: &str,
        file_name: String,
        file_bytes: Vec<u8>,
        options: &FaceOptions,
    ) -> Result<FaceResponse> {
        Self::check_routed(&options.model, model_id)?;
        self.model_of_kind(model_id, VisionModelKind::Faces)?;
        options.validate().map_err(Error::InvalidRequest)?;
        self.check_file(&file_bytes)?;
        let options_json =
            serde_json::to_string(options).map_err(|e| Error::InvalidRequest(e.to_string()))?;
        self.post_image(model_id, "/v1/faces", file_name, file_bytes, options_json)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> VisionEngine {
        let config: VisionEngineConfig = serde_json::from_value(serde_json::json!({
            "enabled": true,
            "command": ["python3", "provider.py"],
            "models": [
                {"id": "siglip", "kind": "image_embedding",
                 "args": ["--open-clip-model", "ViT-B-16-SigLIP2"]},
                {"id": "faces", "kind": "faces"}
            ]
        }))
        .unwrap();
        VisionEngine::new(config)
    }

    #[tokio::test]
    async fn lists_configured_models() {
        let engine = engine();
        let ids: Vec<_> = engine
            .list_models()
            .await
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(ids, ["siglip", "faces"]);
        assert!(engine.get_model("missing").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn rejects_a_model_of_the_wrong_kind_before_inference() {
        let engine = engine();
        let err = engine
            .faces(
                "siglip",
                "a.jpg".into(),
                vec![1],
                &FaceOptions {
                    model: "siglip".into(),
                    min_score: None,
                    max_faces: None,
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidRequest(_)), "{err:?}");
        let err = engine
            .image_embedding(
                "faces",
                "a.jpg".into(),
                vec![1],
                &ImageEmbeddingOptions {
                    model: "faces".into(),
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::InvalidRequest(_)), "{err:?}");
    }

    #[tokio::test]
    async fn not_loaded_and_unknown_models_are_reported() {
        let engine = engine();
        let err = engine
            .image_text_embedding(
                "siglip",
                &ImageTextEmbeddingRequest {
                    model: "siglip".into(),
                    input: vec!["a dog".into()],
                },
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::ModelNotLoaded(_)), "{err:?}");
        assert!(matches!(
            engine.load_model("missing").await.unwrap_err(),
            Error::ModelNotFound(_)
        ));
    }

    #[test]
    fn command_carries_kind_and_model_args() {
        let engine = engine();
        let command = engine
            .build_command(engine.model("siglip").unwrap(), 1234)
            .unwrap();
        let args: Vec<_> = command
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args,
            [
                "provider.py",
                "--model",
                "siglip",
                "--port",
                "1234",
                "--kind",
                "image_embedding",
                "--open-clip-model",
                "ViT-B-16-SigLIP2"
            ]
        );
    }

    #[test]
    fn eviction_prefers_idle_then_least_recent() {
        let now = Instant::now();
        let loaded = vec![
            ("recent".to_string(), now - Duration::from_secs(5)),
            ("old".to_string(), now - Duration::from_secs(50)),
        ];
        let cooldown = Duration::from_secs(600);
        assert_eq!(eviction_candidate(&loaded, "x", cooldown, false, now), None);
        assert_eq!(
            eviction_candidate(&loaded, "x", cooldown, true, now).as_deref(),
            Some("old")
        );
        assert_eq!(
            eviction_candidate(&loaded, "old", cooldown, true, now).as_deref(),
            Some("recent")
        );
    }
}
