//! Managed Qwen embedding process: the provider script (CPU/CUDA/ROCm) or vLLM. Loading/unloading
//! is exclusive with in-flight requests.
use super::{ChatCompletionStream, EngineHealth, InferenceEngine, ModelInfo};
use crate::{
    config::{TextEmbeddingEngineConfig, TextEmbeddingServer},
    error::{Error, Result},
};
use async_trait::async_trait;
use reqwest::Client;
use simple_ai_common::{ChatCompletionRequest, ChatCompletionResponse};
use std::{sync::Arc, time::Duration};
use tokio::{
    net::TcpListener,
    process::{Child, Command},
    sync::{Mutex, RwLock},
};

/// What the model is given of a text. The provider script cuts there too.
const MAX_TOKENS: u32 = 512;
/// How long vLLM has to leave on its own. In a container it must: killing the client that started
/// it leaves the container, and its memory, behind.
const GRACE: Duration = Duration::from_secs(20);

struct Server {
    port: u16,
    process: Mutex<Process>,
}
struct Process {
    child: Child,
    /// Of vLLM, which has an engine process besides the server's.
    group: Option<super::provider::ProcessGroup>,
}
impl Process {
    async fn stop(&mut self) -> std::io::Result<()> {
        #[cfg(unix)]
        if let (Some(_), Some(pid)) = (&self.group, self.child.id()) {
            use nix::{sys::signal, unistd::Pid};
            let _ = signal::kill(Pid::from_raw(pid as i32), signal::Signal::SIGTERM);
            if tokio::time::timeout(GRACE, self.child.wait())
                .await
                .is_err()
            {
                tracing::warn!("vLLM embeddings did not stop when asked; killing them");
            }
        }
        if let Some(group) = &mut self.group {
            group.terminate()?;
            group.0 = None;
        }
        self.child.kill().await
    }
}
pub struct TextEmbeddingEngine {
    revisions: super::revision::Revisions,
    config: TextEmbeddingEngineConfig,
    client: Client,
    server: Arc<RwLock<Option<Server>>>,
}
impl TextEmbeddingEngine {
    pub fn new(config: TextEmbeddingEngineConfig) -> Result<Self> {
        if config.command.is_empty() || config.batch_size == 0 || config.batch_size > 256 {
            return Err(Error::InvalidRequest(
                "embedding command and batch size 1–256 required".into(),
            ));
        }
        if !matches!(config.device.as_str(), "cpu" | "cuda") {
            return Err(Error::InvalidRequest(
                "embedding device must be cpu or cuda".into(),
            ));
        }
        let vllm = config.server == TextEmbeddingServer::Vllm;
        if vllm && (config.model_path.is_none() || config.device != "cuda") {
            return Err(Error::InvalidRequest(
                "vLLM embeddings require model_path and a graphics card".into(),
            ));
        }
        if config.parallel == 0 || config.parallel > if vllm { 16 } else { 1 } {
            return Err(Error::InvalidRequest(
                "embedding parallel must be 1, or 1–16 with vLLM".into(),
            ));
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .map_err(|e| Error::Internal(e.to_string()))?;
        Ok(Self {
            revisions: Default::default(),
            config,
            client,
            server: Arc::new(RwLock::new(None)),
        })
    }
    fn check_model(&self, id: &str) -> Result<()> {
        if id != simple_ai_common::text_embeddings::MODEL_ID {
            return Err(Error::ModelNotFound(id.into()));
        }
        Ok(())
    }
    fn info(&self) -> ModelInfo {
        ModelInfo {
            revision: self
                .revisions
                .get(simple_ai_common::text_embeddings::MODEL_ID)
                .or_else(|| {
                    self.config
                        .model_path
                        .is_none()
                        .then(|| simple_ai_common::text_embeddings::REVISION.into())
                }),
            id: simple_ai_common::text_embeddings::MODEL_ID.to_string(),
            name: "Qwen3 Embedding 0.6B".into(),
            size_bytes: None,
            parameter_count: Some(600_000_000),
            context_length: Some(512),
            quantization: Some(
                if self.config.device == "cpu" {
                    "F32"
                } else {
                    "F16"
                }
                .into(),
            ),
            modified_at: None,
            reasoning: None,
        }
    }
}
#[async_trait]
impl InferenceEngine for TextEmbeddingEngine {
    fn engine_type(&self) -> &'static str {
        "text_embeddings"
    }
    // The Python provider serializes HTTP requests and batches within each request; vLLM batches
    // across them.
    #[allow(clippy::misnamed_getters)]
    fn batch_size(&self) -> u32 {
        self.config.parallel
    }
    async fn health_check(&self) -> Result<EngineHealth> {
        let guard = self.server.read().await;
        let loaded = if let Some(s) = guard.as_ref() {
            matches!(s.process.lock().await.child.try_wait(), Ok(None))
        } else {
            false
        };
        Ok(EngineHealth {
            is_healthy: true,
            version: None,
            models_loaded: if loaded {
                vec![simple_ai_common::text_embeddings::MODEL_ID.to_string()]
            } else {
                vec![]
            },
        })
    }
    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(vec![self.info()])
    }
    async fn get_model(&self, id: &str) -> Result<Option<ModelInfo>> {
        Ok((id == simple_ai_common::text_embeddings::MODEL_ID).then(|| self.info()))
    }
    async fn load_model(&self, id: &str) -> Result<()> {
        self.check_model(id)?;
        // Asked before every request: the write lock would wait for those being served.
        if let Some(s) = self.server.read().await.as_ref() {
            if matches!(s.process.lock().await.child.try_wait(), Ok(None)) {
                return Ok(());
            }
        }
        let mut guard = self.server.write().await;
        if let Some(s) = guard.as_ref() {
            if matches!(s.process.lock().await.child.try_wait(), Ok(None)) {
                return Ok(());
            }
        }
        *guard = None;
        if let Some(path) = &self.config.model_path {
            self.revisions.load(id, std::path::Path::new(path)).await;
        }
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .map_err(|e| Error::Internal(e.to_string()))?;
        let port = listener
            .local_addr()
            .map_err(|e| Error::Internal(e.to_string()))?
            .port();
        drop(listener);
        let mut command = Command::new(&self.config.command[0]);
        let arguments = &self.config.command[1..];
        command.args(
            arguments
                .iter()
                .map(|a| a.replace("{port}", &port.to_string())),
        );
        if self.config.server == TextEmbeddingServer::Vllm {
            // Checked by new(). vLLM wants the model first.
            let path = self.config.model_path.as_deref().unwrap_or_default();
            command.arg(path).args(&self.config.vllm_args);
            command.args(["--served-model-name", id]);
            command.args(["--runner", "pooling", "--dtype", "float16"]);
            command.args(["--max-model-len", &(MAX_TOKENS * 2).to_string()]);
            command.args(["--scheduling-policy", "priority"]);
            // vLLM opens other ports too, on every address: a container keeps them in.
            let published = arguments.iter().any(|a| a.contains("{port}"));
            let host = if published { "0.0.0.0" } else { "127.0.0.1" };
            command.args(["--host", host, "--port", &port.to_string()]);
            let child = super::provider::start(
                &mut command,
                &self.client,
                "vllm_embeddings",
                id,
                port,
                600,
            )
            .await?;
            *guard = Some(Server {
                port,
                process: Mutex::new(Process {
                    group: Some(super::provider::ProcessGroup(child.id())),
                    child,
                }),
            });
            return Ok(());
        }
        command.args([
            "--model",
            id,
            "--revision",
            simple_ai_common::text_embeddings::REVISION,
            "--device",
            &self.config.device,
            "--port",
            &port.to_string(),
            "--batch-size",
            &self.config.batch_size.to_string(),
            "--num-threads",
            "4",
        ]);
        if let Some(path) = &self.config.model_path {
            command.args(["--model-path", path]);
        }
        let child =
            super::provider::start(&mut command, &self.client, "text_embeddings", id, port, 600)
                .await?;
        *guard = Some(Server {
            port,
            process: Mutex::new(Process { child, group: None }),
        });
        Ok(())
    }

    async fn unload_model(&self, id: &str) -> Result<()> {
        self.check_model(id)?;
        if let Some(server) = self.server.write().await.take() {
            server
                .process
                .lock()
                .await
                .stop()
                .await
                .map_err(|e| Error::Internal(e.to_string()))?;
        }
        Ok(())
    }
    async fn embed(&self, id: &str, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        self.check_model(id)?;
        simple_ai_common::text_embeddings::validate(inputs).map_err(Error::InvalidRequest)?;
        let server = self.server.clone();
        let client = self.client.clone();
        let mut request = serde_json::json!({"model": id, "input": inputs});
        if self.config.server == TextEmbeddingServer::Vllm {
            request["truncate_prompt_tokens"] = MAX_TOKENS.into();
            // Lower goes first: a question is not kept behind a batch.
            request["priority"] = inputs.len().into();
        }
        // The guard survives caller cancellation so GPU ownership cannot change mid-inference.
        tokio::spawn(async move {
            let guard = server.read().await;
            let server = guard.as_ref().ok_or_else(|| {
                Error::ModelNotLoaded(simple_ai_common::text_embeddings::MODEL_ID.into())
            })?;
            let response = client
                .post(format!("http://127.0.0.1:{}/v1/embeddings", server.port))
                .json(&request)
                .send()
                .await
                .map_err(|e| Error::Communication(e.to_string()))?;
            if !response.status().is_success() {
                return Err(Error::UpstreamResponse {
                    status: response.status().as_u16(),
                    body: response.text().await.unwrap_or_default(),
                });
            }
            #[derive(serde::Deserialize)]
            struct Item {
                index: usize,
                embedding: Vec<f32>,
            }
            #[derive(serde::Deserialize)]
            struct Reply {
                data: Vec<Item>,
            }
            let reply: Reply = response
                .json()
                .await
                .map_err(|e| Error::Communication(e.to_string()))?;
            let count = request["input"].as_array().unwrap().len();
            if reply.data.len() != count
                || reply.data.iter().enumerate().any(|(i, row)| {
                    let norm = row.embedding.iter().map(|v| v * v).sum::<f32>();
                    row.index != i
                        || row.embedding.len() != 1024
                        || !norm.is_finite()
                        || (norm - 1.0).abs() > 0.002
                })
            {
                return Err(Error::Communication(
                    "invalid embedding provider output".into(),
                ));
            }
            Ok(reply.data.into_iter().map(|row| row.embedding).collect())
        })
        .await
        .map_err(|e| Error::Internal(e.to_string()))?
    }
    async fn chat_completion(
        &self,
        _: &str,
        _: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        Err(Error::NotSupported(
            "embedding engine does not support chat".into(),
        ))
    }
    async fn chat_completion_stream(
        &self,
        _: &str,
        _: &ChatCompletionRequest,
    ) -> Result<ChatCompletionStream> {
        Err(Error::NotSupported(
            "embedding engine does not support chat".into(),
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_metadata_and_device_validation() {
        let config = TextEmbeddingEngineConfig {
            command: vec!["python3".into()],
            device: "cpu".into(),
            ..Default::default()
        };
        assert_eq!(
            TextEmbeddingEngine::new(config.clone())
                .unwrap()
                .info()
                .quantization
                .as_deref(),
            Some("F32")
        );
        let invalid = TextEmbeddingEngineConfig {
            device: "rocm".into(),
            ..config
        };
        assert!(TextEmbeddingEngine::new(invalid).is_err());
    }

    #[tokio::test]
    async fn unload_waits_for_cancelled_caller_and_provider_can_reload() {
        let config = TextEmbeddingEngineConfig {
            command: vec![
                "python3".into(),
                format!(
                    "{}/../tests/fixtures/embedding-provider.py",
                    env!("CARGO_MANIFEST_DIR")
                ),
            ],
            ..Default::default()
        };
        let id = simple_ai_common::text_embeddings::MODEL_ID.to_string();
        let engine = Arc::new(TextEmbeddingEngine::new(config).unwrap());
        engine.load_model(&id).await.unwrap();
        let port = engine.server.read().await.as_ref().unwrap().port;
        let request = vec!["first".to_string(), "second".to_string()];
        let output = engine.embed(&id, &request).await.unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0][0], 1.0);
        assert_eq!(output[1][1], 1.0);
        assert!(engine.embed(&id, &[]).await.is_err());
        assert!(engine.embed(&id, &["bad-dimension".into()]).await.is_err());
        assert!(engine.embed(&id, &["bad-norm".into()]).await.is_err());
        assert!(engine.embed(&id, &["bad-index".into()]).await.is_err());
        let caller_engine = engine.clone();
        let caller_id = id.clone();
        let held = vec!["hold".to_string()];
        let caller = tokio::spawn(async move { caller_engine.embed(&caller_id, &held).await });
        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                let health: serde_json::Value = engine
                    .client
                    .get(format!("http://127.0.0.1:{port}/health"))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                if health["busy"] == true {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        caller.abort();
        // Detached provider request retains its guard after client cancellation.
        // The provider holds it until released, so it is still in flight
        // however late this runs.
        assert!(
            tokio::time::timeout(Duration::from_millis(20), engine.unload_model(&id))
                .await
                .is_err()
        );
        engine
            .client
            .get(format!("http://127.0.0.1:{port}/release"))
            .send()
            .await
            .unwrap();
        engine.unload_model(&id).await.unwrap();
        assert!(engine
            .health_check()
            .await
            .unwrap()
            .models_loaded
            .is_empty());
        engine.load_model(&id).await.unwrap();
        // Simulate a provider crash and ensure a subsequent load recovers.
        engine
            .server
            .read()
            .await
            .as_ref()
            .unwrap()
            .process
            .lock()
            .await
            .child
            .kill()
            .await
            .unwrap();
        assert!(engine
            .health_check()
            .await
            .unwrap()
            .models_loaded
            .is_empty());
        engine.load_model(&id).await.unwrap();
        assert_eq!(
            engine.health_check().await.unwrap().models_loaded,
            vec![id.clone()]
        );
        engine.unload_model(&id).await.unwrap();
    }

    #[tokio::test]
    async fn vllm_serves_requests_together_and_is_asked_to_stop() {
        let dir = tempfile::tempdir().unwrap();
        let stopped = dir.path().join("stopped");
        let config = TextEmbeddingEngineConfig {
            command: vec![
                "python3".into(),
                format!(
                    "{}/../tests/fixtures/embedding-provider.py",
                    env!("CARGO_MANIFEST_DIR")
                ),
                "--published={port}".into(),
                "--stopped-file".into(),
                stopped.display().to_string(),
                "serve".into(),
            ],
            vllm_args: vec!["--max-num-seqs".into(), "64".into()],
            server: TextEmbeddingServer::Vllm,
            model_path: Some(dir.path().display().to_string()),
            parallel: 2,
            ..Default::default()
        };
        for invalid in [
            TextEmbeddingEngineConfig {
                model_path: None,
                ..config.clone()
            },
            TextEmbeddingEngineConfig {
                device: "cpu".into(),
                ..config.clone()
            },
            TextEmbeddingEngineConfig {
                parallel: 17,
                ..config.clone()
            },
            TextEmbeddingEngineConfig {
                server: TextEmbeddingServer::Provider,
                ..config.clone()
            },
        ] {
            assert!(TextEmbeddingEngine::new(invalid).is_err());
        }
        let id = simple_ai_common::text_embeddings::MODEL_ID;
        let engine = Arc::new(TextEmbeddingEngine::new(config).unwrap());
        assert_eq!(engine.batch_size(), 2);
        engine.load_model(id).await.unwrap();
        let held = tokio::spawn({
            let engine = engine.clone();
            async move { engine.embed(id, &["hold".to_string()]).await }
        });
        // Answered while the other is still being served; the fixture checks the fields of vLLM.
        let texts = ["a".to_string(), "b".to_string()];
        // As the registry does before every request.
        tokio::time::timeout(Duration::from_secs(5), engine.load_model(id))
            .await
            .expect("must not wait for the request being served")
            .unwrap();
        assert_eq!(engine.embed(id, &texts).await.unwrap().len(), 2);
        assert!(!held.is_finished());
        let port = engine.server.read().await.as_ref().unwrap().port;
        engine
            .client
            .get(format!("http://127.0.0.1:{port}/release"))
            .send()
            .await
            .unwrap();
        held.await.unwrap().unwrap();
        assert!(!stopped.exists());
        engine.unload_model(id).await.unwrap();
        assert!(stopped.exists(), "it left by itself");
        engine.load_model(id).await.unwrap();
        engine.unload_model(id).await.unwrap();
    }
}
