//! SimpleAI Common Types
//!
//! Shared types used by both the inference-runner and backend gateway.

pub mod audio_embeddings;
pub mod capability;
pub mod chat;
pub mod classification;
pub mod decision;
pub use decision::*;
pub mod extraction;
pub use extraction::*;
pub mod ocr;
pub mod protocol;
pub mod responses;
pub mod speech;
pub mod translation;
pub use translation::*;
pub mod vision;
pub use vision::{
    Face, FaceOptions, FaceResponse, ImageEmbeddingOptions, ImageEmbeddingResponse,
    ImageTextEmbedding, ImageTextEmbeddingRequest, ImageTextEmbeddingResponse,
};

pub use audio_embeddings::{
    AudioEmbeddingModelInfo, AudioEmbeddingNamespaceInfo, AudioEmbeddingOptions,
    AudioEmbeddingProviderInfo, AudioEmbeddingResponse,
};
pub use capability::{Capability, CapabilityInfo, CapabilityStatus};
pub use chat::{
    format_sse_chunk, format_sse_done, format_sse_metrics, ChatCompletionChunk,
    ChatCompletionDelta, ChatCompletionRequest, ChatCompletionResponse, ChatContent,
    ChatContentPart, ChatMessage, Choice, ChunkChoice, ImageUrl, InferenceMetrics,
    ReasoningCapabilities, ReasoningEffort, ToolCall, ToolFunction, Usage,
};
pub use classification::{
    ClassificationInput, ClassificationLabel, ClassificationRequest, ClassificationResponse,
    ClassificationResult, ClassificationScore, ClassificationUsage,
};
pub use ocr::{
    OcrBlock, OcrFeature, OcrMetadata, OcrMode, OcrOptions, OcrPage, OcrProviderInfo, OcrResponse,
    OcrTable,
};
pub use protocol::{
    CommandResponse, DrainAction, EngineStatus, GatewayMessage, ModelInfo, PromptCacheCapabilities,
    PromptCacheScope, RunnerHealth, RunnerMessage, RunnerMetrics, RunnerRegistration, RunnerStatus,
    PROTOCOL_VERSION,
};
pub use responses::{
    ResponseContent, ResponseContentPart, ResponseCreateRequest, ResponseFunctionCall,
    ResponseInput, ResponseInputItem, ResponseInputMessage, ResponseObject, ResponseOutputContent,
    ResponseOutputItem, ResponseOutputMessage, ResponseReasoning, ResponseTypedInputItem,
    ResponseUsage,
};
pub use speech::{
    SpeechModelInfo, SpeechProviderInfo, SpeechRequest, SpeechResponseFormat, SpeechStreamFormat,
    SpeechVoice,
};

pub mod text_embeddings;

pub mod summaries;
pub use summaries::*;
