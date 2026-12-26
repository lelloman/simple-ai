//! Inference engine abstraction layer.
//!
//! This module defines the `InferenceEngine` trait that abstracts different
//! inference backends (Ollama, llama.cpp, etc.) behind a common interface.

mod audio_embeddings;
mod classification;
mod extraction;
mod provider;
mod revision;
mod translation;
pub use translation::TranslationEngine;
mod decisions;
pub use decisions::DecisionEngine;
pub use extraction::ExtractionEngine;
mod halogen;
mod llama_cpp;
mod llama_decisions;
mod ollama;
mod registry;
mod tts;
mod vllm;
pub use halogen::HalogenEngine;

pub use audio_embeddings::AudioEmbeddingEngine;
pub use classification::ClassificationEngine;
pub use llama_cpp::LlamaCppEngine;
pub use ollama::OllamaEngine;
pub use registry::{EngineRegistry, ModelLease};
pub use tts::TtsEngine;
pub use vllm::VllmEngine;

use async_trait::async_trait;
use futures_util::stream::Stream;
use serde::{Deserialize, Serialize};
use simple_ai_common::{
    AudioEmbeddingOptions, AudioEmbeddingResponse, ChatCompletionRequest, ChatCompletionResponse,
    ClassificationRequest, ClassificationResponse, ExtractionRequest, ExtractionResponse,
    ReasoningCapabilities, SpeechRequest,
};
use simple_server::web::body::Bytes;
use std::pin::Pin;

use crate::error::Result;

pub type ChatCompletionStream = Pin<Box<dyn Stream<Item = Result<Bytes>> + Send>>;

/// Information about an available model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    /// Exact weight identity; absent on older runners.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    /// Model identifier (e.g., "llama3.2:3b")
    pub id: String,
    /// Human-readable name
    pub name: String,
    /// Model size in bytes (if known)
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Parameter count (if known)
    #[serde(default)]
    pub parameter_count: Option<u64>,
    /// Maximum context length
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Quantization type (e.g., "Q4_K_M")
    #[serde(default)]
    pub quantization: Option<String>,
    /// When the model was last modified
    #[serde(default)]
    pub modified_at: Option<String>,
    /// Request-time reasoning controls supported by this model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningCapabilities>,
}

/// Health status of an inference engine (used in Phase 2 health endpoint).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
pub struct EngineHealth {
    pub is_healthy: bool,
    #[serde(default)]
    pub version: Option<String>,
    #[serde(default)]
    pub models_loaded: Vec<String>,
}

/// Primary trait for inference engines.
///
/// Each inference engine (Ollama, llama.cpp, etc.) implements this trait
/// to provide a consistent interface for model management and inference.
///
/// Note: Some methods (`health_check`, `load_model`, `unload_model`) are for
/// Phase 2+ features (health endpoint improvements, model lifecycle management).
#[async_trait]
#[allow(dead_code)]
pub trait InferenceEngine: Send + Sync {
    /// Unique identifier for this engine type (e.g., "ollama", "llama_cpp").
    fn engine_type(&self) -> &'static str;

    /// Maximum batch size for concurrent inference (default: 1 = no batching).
    fn batch_size(&self) -> u32 {
        1
    }

    /// Check if the engine is available and responding (Phase 2).
    async fn health_check(&self) -> Result<EngineHealth>;

    /// List all models available through this engine.
    async fn list_models(&self) -> Result<Vec<ModelInfo>>;

    /// Get detailed info about a specific model.
    async fn get_model(&self, model_id: &str) -> Result<Option<ModelInfo>>;

    /// The model that answers requests for `model_id` right now: itself, or a
    /// loaded model standing in for it.
    async fn serving_model(&self, model_id: &str) -> String {
        model_id.to_string()
    }

    /// Load a model into memory for inference (Phase 2).
    ///
    /// Some engines (like Ollama) load models lazily on first request,
    /// but this method can be used to pre-warm the model.
    async fn load_model(&self, model_id: &str) -> Result<()>;

    /// Unload a model from memory (Phase 2).
    async fn unload_model(&self, model_id: &str) -> Result<()>;

    /// Stop all resource users, including externally started processes that
    /// have not become healthy enough to advertise a loaded model yet.
    async fn quiesce(&self) -> Result<()> {
        for model in self.health_check().await?.models_loaded {
            self.unload_model(&model).await?;
        }
        Ok(())
    }

    /// Perform chat completion inference.
    async fn chat_completion(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse>;

    /// Perform streamed chat completion inference, yielding OpenAI-compatible SSE bytes.
    async fn chat_completion_stream(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionStream>;

    /// Generate embeddings for the given input texts.
    ///
    /// Default implementation returns NotSupported.
    async fn embed(&self, _model_id: &str, _input: &[String]) -> Result<Vec<Vec<f32>>> {
        Err(crate::error::Error::NotSupported(format!(
            "Embeddings not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Score text/hypothesis pairs using a zero-shot classification model.
    async fn classify(
        &self,
        _model_id: &str,
        _request: &ClassificationRequest,
    ) -> Result<ClassificationResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Text classification not supported by {} engine",
            self.engine_type()
        )))
    }

    async fn translate(
        &self,
        _model_id: &str,
        _request: &simple_ai_common::TranslationRequest,
    ) -> Result<simple_ai_common::TranslationResponse> {
        Err(crate::error::Error::NotSupported(
            "translation not supported by this engine".into(),
        ))
    }

    async fn summarize(
        &self,
        _model_id: &str,
        _request: &simple_ai_common::SummaryRequest,
    ) -> Result<simple_ai_common::SummaryResponse> {
        Err(crate::error::Error::NotSupported(
            "summarize not supported by this engine".into(),
        ))
    }

    /// Extract entities, records, relations and classification labels.
    async fn extract(
        &self,
        _model_id: &str,
        _request: &ExtractionRequest,
    ) -> Result<ExtractionResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Text extraction not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Whether `decide` works for this model.
    fn supports_decisions(&self, _model_id: &str) -> bool {
        false
    }

    async fn decide(
        &self,
        _model_id: &str,
        _request: &simple_ai_common::DecisionRequest,
    ) -> Result<simple_ai_common::DecisionResponse> {
        Err(crate::error::Error::NotSupported(
            "semantic decisions not supported by this engine".into(),
        ))
    }

    /// Generate one audio embedding for an uploaded audio file.
    async fn audio_embedding(
        &self,
        _model_id: &str,
        _file_name: String,
        _file_bytes: Vec<u8>,
        _options: &AudioEmbeddingOptions,
    ) -> Result<AudioEmbeddingResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Audio embeddings not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Embed one image.
    async fn image_embedding(
        &self,
        _model_id: &str,
        _file_name: String,
        _file_bytes: Vec<u8>,
        _options: &simple_ai_common::ImageEmbeddingOptions,
    ) -> Result<simple_ai_common::ImageEmbeddingResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Image embeddings not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Embed texts into an image embedding model's space.
    async fn image_text_embedding(
        &self,
        _model_id: &str,
        _request: &simple_ai_common::ImageTextEmbeddingRequest,
    ) -> Result<simple_ai_common::ImageTextEmbeddingResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Image text embeddings not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Detect faces in one image and embed each.
    async fn faces(
        &self,
        _model_id: &str,
        _file_name: String,
        _file_bytes: Vec<u8>,
        _options: &simple_ai_common::FaceOptions,
    ) -> Result<simple_ai_common::FaceResponse> {
        Err(crate::error::Error::NotSupported(format!(
            "Face analysis not supported by {} engine",
            self.engine_type()
        )))
    }

    /// Generate speech audio for the given input text.
    async fn speech(&self, _model_id: &str, _request: &SpeechRequest) -> Result<reqwest::Response> {
        Err(crate::error::Error::NotSupported(format!(
            "TTS not supported by {} engine",
            self.engine_type()
        )))
    }
}

mod vision;
pub use vision::VisionEngine;

mod text_embeddings;
pub use text_embeddings::TextEmbeddingEngine;

mod summaries;
pub use summaries::SummaryEngine;

mod tag;
pub use tag::TagEngine;
