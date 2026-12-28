//! Configuration for the inference runner.

use config::{Config as ConfigLoader, ConfigError, Environment, File};
use serde::Deserialize;
use simple_ai_common::{
    AudioEmbeddingNamespaceInfo, Capability, OcrFeature, OcrMode, ReasoningEffort,
    SpeechResponseFormat,
};
use std::collections::HashMap;

/// Model alias configuration for mapping canonical names to local engine names.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct AliasesConfig {
    /// Maps canonical model names to local engine names.
    /// Example: { "gemma-3-4b-it-Q4_K_M" = "google_gemma-3-4b-it-Q4_K_M" }
    #[serde(default)]
    pub mappings: HashMap<String, String>,
}

/// Main configuration structure for the inference runner.
///
/// Note: Some fields are for Phase 2+ features (gateway connection, capability mappings).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct Config {
    pub runner: RunnerConfig,
    pub api: ApiConfig,
    /// Gateway WebSocket connection config (Phase 2)
    #[serde(default)]
    pub gateway: Option<GatewayConfig>,
    #[serde(default)]
    pub engines: EnginesConfig,
    /// Capability-to-model mappings (Phase 2)
    #[serde(default)]
    pub capabilities: CapabilitiesConfig,
    /// Model aliases for mapping canonical names to local engine names.
    #[serde(default)]
    pub aliases: AliasesConfig,
    /// Deterministic public-model to engine/model routes.
    #[serde(default)]
    pub model_routes: HashMap<String, ModelRouteConfig>,
    /// Engine type to exclusive resource group (for example `cuda:0`).
    #[serde(default)]
    pub engine_resources: HashMap<String, String>,
    /// Engine type to seconds without a request before its models unload.
    /// Each engine needs an `engine_resources` entry: the unload takes the
    /// group's gate, so it never cuts in-flight or queued work short.
    /// Unlisted engines stay loaded until something else stops them.
    #[serde(default)]
    pub engine_idle_unload_secs: HashMap<String, u64>,
    /// One exact local model per engine allowed to share a device residency cohort.
    /// Unlisted engines/models retain exclusive swap semantics.
    #[serde(default)]
    pub co_resident_models: HashMap<String, String>,
    /// VRAM budget in MiB of each co-resident engine's model.
    #[serde(default)]
    pub vram_budget_mib: HashMap<String, u64>,
    /// VRAM capacity in MiB per resource group. When set for the group of the
    /// co-resident cohort, startup fails unless the members' budgets fit.
    #[serde(default)]
    pub device_vram_mib: HashMap<String, u64>,
    /// An engine loaded less than this many seconds ago is not evicted by a
    /// request for another model; that request waits instead. Default 0 (off).
    #[serde(default)]
    pub min_residency_secs: u64,
    /// Optional OCR provider configuration.
    #[serde(default)]
    pub ocr: OcrConfig,
    /// Lets a trusted peer reserve a resource group (for example the GPU for
    /// one rank of a model split across two machines). Off unless configured.
    #[serde(default)]
    pub reservations: Option<ReservationsConfig>,
    /// Asks Dinonoma for memory before a model loads, on a machine shared with CI jobs.
    #[serde(default)]
    pub dinonoma: Option<crate::room::RoomConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReservationsConfig {
    /// Bearer token the reserving peer sends. Prefer
    /// RUNNER__RESERVATIONS__TOKEN over writing it in the file.
    pub token: String,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct RunnerConfig {
    pub id: String,
    pub name: String,
    /// Machine type for routing decisions (Phase 2)
    #[serde(default)]
    pub machine_type: Option<String>,
    /// MAC address for Wake-on-LAN (format: AA:BB:CC:DD:EE:FF)
    #[serde(default)]
    pub mac_address: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ApiConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
}

impl Default for ApiConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
        }
    }
}

/// Gateway WebSocket connection configuration (Phase 2).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct GatewayConfig {
    pub ws_url: String,
    pub auth_token: String,
    #[serde(default = "default_reconnect_delay")]
    pub reconnect_delay_secs: u64,
    #[serde(default = "default_heartbeat_interval")]
    pub heartbeat_interval_secs: u64,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct EnginesConfig {
    /// Dedicated, on-demand Halogen or Gufo service for one configured checkpoint.
    pub halogen: Option<HalogenEngineConfig>,
    pub ollama: Option<OllamaEngineConfig>,
    /// llama.cpp engine configuration (Phase 3)
    pub llama_cpp: Option<LlamaCppEngineConfig>,
    /// Process-backed audio embedding engine configuration.
    pub audio_embeddings: Option<AudioEmbeddingEngineConfig>,
    /// Process-backed text-to-speech engine configuration.
    pub tts: Option<TtsEngineConfig>,
    /// Process-backed image embedding and face analysis engine.
    pub vision: Option<VisionEngineConfig>,
    /// Managed OpenAI-compatible vLLM engine.
    pub vllm: Option<VllmEngineConfig>,
    /// Process-backed zero-shot text classification engine.
    pub classification: Option<ClassificationEngineConfig>,
    #[serde(default)]
    pub extraction: ExtractionEngineConfig,
    #[serde(default)]
    pub text_embeddings: TextEmbeddingEngineConfig,
    #[serde(default)]
    pub translation: TranslationEngineConfig,
    #[serde(default)]
    pub summaries: SummaryEngineConfig,
    #[serde(default)]
    pub tag: TagEngineConfig,
    #[serde(default)]
    pub tagger: TagEngineConfig,
    #[serde(default)]
    pub decisions: DecisionEngineConfig,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HalogenEngineConfig {
    /// Which server the unit runs; it decides how reasoning controls are sent.
    #[serde(default)]
    pub api: ManagedServerApi,
    /// Model name reported to the gateway. Defaults to the Flash-Next name.
    #[serde(default)]
    pub display_name: Option<String>,
    /// Host-visible path to the exact served weights, for revision reporting.
    #[serde(default)]
    pub model_path: Option<String>,
    #[serde(default)]
    pub enabled: bool,
    pub base_url: String,
    /// systemd user unit managed by the runner, never enabled at boot independently.
    pub service: String,
    pub model_id: String,
    pub served_model: String,
    pub context_length: u32,
    pub quantization: String,
    /// The service runs with its vision tower (`HALOGEN_VISION_TOWER`), so
    /// requests may carry images.
    #[serde(default)]
    pub images: bool,
    #[serde(default = "default_halogen_slots")]
    pub batch_size: u32,
    #[serde(default = "default_startup_timeout")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_vllm_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
    /// More checkpoints served the same way, one at a time: each has its own
    /// unit, and loading one stops the others. Everything not listed here
    /// (URL, served name, context, timeouts) is shared with the main model.
    #[serde(default)]
    pub variants: Vec<HalogenVariant>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HalogenVariant {
    pub model_id: String,
    pub service: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub model_path: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ManagedServerApi {
    /// Halogen: efforts none/low/medium/xhigh and `max_thinking_tokens`.
    #[default]
    Halogen,
    /// Gufo: every effort level and `reasoning_budget_tokens`.
    Gufo,
}

impl ManagedServerApi {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Halogen => "halogen",
            Self::Gufo => "gufo",
        }
    }
}

fn default_halogen_slots() -> u32 {
    4
}

/// Process-backed Hugging Face NLI classification engine configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct ClassificationEngineConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Command to start the provider. The runner appends model and port arguments.
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub models: Vec<ClassificationModelConfig>,
    #[serde(default = "default_classification_max_loaded_models")]
    pub max_loaded_models: usize,
    #[serde(default = "default_opportunistic_unload_cooldown_secs")]
    pub opportunistic_unload_cooldown_secs: u64,
    #[serde(default = "default_classification_batch_size")]
    pub batch_size: u32,
    #[serde(default = "default_classification_max_length")]
    pub max_length: u32,
    #[serde(default = "default_classification_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_classification_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClassificationModelConfig {
    /// Public model id and Hugging Face repository id.
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub parameter_count: Option<u64>,
    #[serde(default)]
    pub context_length: Option<u32>,
    /// Optional per-model inference batch size override.
    #[serde(default)]
    pub batch_size: Option<u32>,
    /// Optional per-model tokenizer length override.
    #[serde(default)]
    pub max_length: Option<u32>,
}

impl Default for ClassificationEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            command: Vec::new(),
            models: Vec::new(),
            max_loaded_models: default_classification_max_loaded_models(),
            opportunistic_unload_cooldown_secs: default_opportunistic_unload_cooldown_secs(),
            batch_size: default_classification_batch_size(),
            max_length: default_classification_max_length(),
            startup_timeout_secs: default_classification_startup_timeout_secs(),
            shutdown_timeout_secs: default_classification_shutdown_timeout_secs(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelRouteConfig {
    pub engine: String,
    pub engine_model: String,
    #[serde(default)]
    pub aliases: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VllmEngineConfig {
    #[serde(default)]
    pub enabled: bool,
    pub base_url: String,
    pub api_key_file: String,
    pub compose_dir: String,
    #[serde(default = "default_vllm_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_vllm_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
    #[serde(default)]
    pub models: HashMap<String, VllmModelConfig>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VllmModelConfig {
    /// Host-visible path to the exact served weights, for revision reporting.
    #[serde(default)]
    pub model_path: Option<String>,
    pub served_model: String,
    pub profile: String,
    pub env_file: String,
    #[serde(default = "default_vllm_compose_profile")]
    pub compose_profile: String,
    #[serde(default = "default_vllm_compose_service")]
    pub compose_service: String,
    pub context_length: u32,
    #[serde(default)]
    pub quantization: Option<String>,
    #[serde(default)]
    pub reasoning: Option<LlamaCppReasoningControls>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OllamaEngineConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_ollama_url")]
    pub base_url: String,
    /// Maximum batch size for concurrent inference (default: 1 = no batching).
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
}

/// llama.cpp engine configuration (Phase 3).
///
/// This engine manages llama-server subprocesses to provide inference capabilities.
/// Each loaded model runs in its own llama-server process for isolation.
#[derive(Debug, Clone, Deserialize)]
pub struct LlamaCppEngineConfig {
    /// Whether this engine is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Directory containing .gguf model files.
    pub model_dir: String,
    /// Path to the llama-server binary or wrapper command (e.g., "toolbox").
    pub server_binary: String,
    /// Extra arguments inserted BEFORE the model args.
    /// Use this for wrapper commands like toolbox.
    /// Example: `["run", "-c", "llamacpp", "llama-server"]`
    #[serde(default)]
    pub server_args: Vec<String>,
    /// Number of layers to offload to GPU (-ngl flag). 0 = CPU only.
    #[serde(default)]
    pub gpu_layers: Option<u32>,
    /// Context window size (-c flag).
    #[serde(default)]
    pub context_size: Option<u32>,
    /// Base port for server allocation. If not set, OS assigns ports dynamically.
    #[serde(default)]
    pub base_port: Option<u16>,
    /// Maximum number of concurrent model servers (default: 2).
    #[serde(default = "default_max_servers")]
    pub max_servers: usize,
    /// Idle time before a loaded model becomes eligible for opportunistic eviction.
    #[serde(default = "default_opportunistic_unload_cooldown_secs")]
    pub opportunistic_unload_cooldown_secs: u64,
    /// Maximum VRAM available for loading models (in GB).
    /// If not set, falls back to max_servers count-based limiting.
    #[serde(default)]
    pub max_vram_gb: Option<f32>,
    /// Per-model memory overrides (in GB).
    /// Maps model_id to its VRAM footprint. If not specified for a model,
    /// the file size is used as an estimate.
    #[serde(default)]
    pub model_memory_gb: HashMap<String, f32>,
    /// Server startup timeout in seconds (default: 120).
    #[serde(default = "default_startup_timeout")]
    pub startup_timeout_secs: u64,
    /// Server graceful shutdown timeout in seconds (default: 10).
    #[serde(default = "default_shutdown_timeout")]
    pub shutdown_timeout_secs: u64,
    /// Log llama-server stderr output for debugging (default: false).
    #[serde(default)]
    pub log_server_output: bool,
    /// Extra arguments appended AFTER the standard llama-server flags.
    /// Use this for flags like `["--flash-attn", "on", "--no-mmap"]`
    #[serde(default)]
    pub extra_args: Vec<String>,
    /// Typed llama.cpp settings for specific model IDs.
    #[serde(default)]
    pub models: HashMap<String, LlamaCppModelConfig>,
    /// Legacy per-model raw arguments. Prefer `models`; retained so runners can
    /// be upgraded before their host configuration is migrated.
    #[serde(default)]
    pub model_extra_args: HashMap<String, Vec<String>>,
    /// Maximum batch size for concurrent inference (default: 1 = no batching).
    #[serde(default = "default_batch_size")]
    pub batch_size: u32,
}

/// llama.cpp settings that apply to one discovered local model ID.
///
/// Keep commonly used options typed here so model configuration remains
/// readable and conflicting command-line flags are less likely. `extra_args`
/// is retained as an escape hatch for llama.cpp options not represented yet.
#[derive(Debug, Clone, Deserialize, Default)]
pub struct LlamaCppModelConfig {
    /// Model-specific context limit, overriding the engine default and GGUF metadata.
    #[serde(default)]
    pub context_size: Option<u32>,
    /// Model-specific reasoning capabilities and defaults.
    #[serde(default)]
    pub reasoning: Option<LlamaCppReasoningConfig>,
    /// Enable or disable llama.cpp automatic fit behavior.
    #[serde(default)]
    pub fit: Option<bool>,
    /// Number of parallel inference slots.
    #[serde(default)]
    pub parallel: Option<u32>,
    /// Completion limit used when the API request omits `max_tokens`.
    #[serde(default)]
    pub default_max_tokens: Option<u32>,
    /// Optional model-native MTP speculative decoding configuration.
    #[serde(default)]
    pub mtp: Option<LlamaCppMtpConfig>,
    /// Serve `/v1/decisions` with this model by reading the probabilities of
    /// the option tokens. Only for models checked to answer in that format.
    #[serde(default)]
    pub decisions: bool,
    /// While this model is loaded it also answers for this other model of the
    /// engine (and so for its aliases), except for `/v1/decisions`. Only a
    /// request naming this model loads it.
    #[serde(default)]
    pub stands_in_for: Option<String>,
    /// Additional model-specific llama-server arguments.
    #[serde(default)]
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum LlamaCppReasoningConfig {
    /// Backward-compatible startup-only form: `reasoning = true`.
    Enabled(bool),
    /// Capability-aware form used to expose and validate request-time knobs.
    Controls(LlamaCppReasoningControls),
}

impl LlamaCppReasoningConfig {
    pub fn enabled(&self) -> bool {
        match self {
            Self::Enabled(enabled) => *enabled,
            Self::Controls(controls) => controls.enabled,
        }
    }

    pub fn controls(&self) -> Option<&LlamaCppReasoningControls> {
        match self {
            Self::Enabled(_) => None,
            Self::Controls(controls) => Some(controls),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct LlamaCppReasoningControls {
    /// Enable reasoning when llama-server starts.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Exact effort values accepted by this model's chat template.
    #[serde(default)]
    pub supported_efforts: Vec<ReasoningEffort>,
    /// Model-native effort used when the request omits it.
    #[serde(default)]
    pub default_effort: Option<ReasoningEffort>,
    /// Whether per-request hard thinking budgets are supported.
    #[serde(default)]
    pub supports_thinking_budget: bool,
    /// Hard reasoning-token limit used when the request omits it.
    #[serde(default)]
    pub default_thinking_budget_tokens: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LlamaCppMtpConfig {
    /// Maximum number of draft tokens proposed per step.
    #[serde(default = "default_mtp_draft_tokens")]
    pub draft_tokens: u32,
    /// GPU layers used by the MTP draft model.
    #[serde(default)]
    pub gpu_layers: Option<u32>,
}

fn default_mtp_draft_tokens() -> u32 {
    3
}

/// Process-backed audio embedding engine configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct AudioEmbeddingEngineConfig {
    /// Whether the audio embedding engine is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Provider family advertised by this engine.
    #[serde(default = "default_audio_embedding_provider")]
    pub provider: String,
    /// Command to start a provider process. The runner appends --model and --port.
    #[serde(default)]
    pub command: Vec<String>,
    /// Loadable audio embedding models.
    #[serde(default)]
    pub models: Vec<AudioEmbeddingModelConfig>,
    /// Maximum number of audio embedding providers to keep loaded at once.
    #[serde(default = "default_audio_embedding_max_loaded_models")]
    pub max_loaded_models: usize,
    /// Idle time before a loaded provider becomes eligible for opportunistic eviction.
    #[serde(default = "default_opportunistic_unload_cooldown_secs")]
    pub opportunistic_unload_cooldown_secs: u64,
    /// Maximum input file size in MB.
    #[serde(default = "default_audio_embedding_max_file_mb")]
    pub max_file_mb: u64,
    /// Provider startup timeout.
    #[serde(default = "default_audio_embedding_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    /// Provider shutdown timeout.
    #[serde(default = "default_audio_embedding_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AudioEmbeddingModelConfig {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    #[serde(default)]
    pub namespaces: Vec<AudioEmbeddingNamespaceInfo>,
}

/// Process-backed image embedding and face analysis engine configuration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionEngineConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Command to start a provider process. The runner appends
    /// `--model <id> --port <port> --kind <kind>` and the model's `args`.
    #[serde(default)]
    pub command: Vec<String>,
    #[serde(default)]
    pub models: Vec<VisionModelConfig>,
    #[serde(default = "default_vision_max_loaded_models")]
    pub max_loaded_models: usize,
    /// Idle time before a loaded provider becomes eligible for opportunistic eviction.
    #[serde(default = "default_opportunistic_unload_cooldown_secs")]
    pub opportunistic_unload_cooldown_secs: u64,
    #[serde(default = "default_vision_max_file_mb")]
    pub max_file_mb: u64,
    #[serde(default = "default_audio_embedding_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    #[serde(default = "default_audio_embedding_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
}

/// What a vision model does; decides which endpoints accept it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionModelKind {
    /// Image (and text) embeddings in one space, e.g. SigLIP or CLIP.
    ImageEmbedding,
    /// Face detection plus identity embeddings, e.g. InsightFace.
    Faces,
}

impl VisionModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ImageEmbedding => "image_embedding",
            Self::Faces => "faces",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VisionModelConfig {
    pub id: String,
    pub kind: VisionModelKind,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Extra provider arguments for this model.
    #[serde(default)]
    pub args: Vec<String>,
}

fn default_vision_max_loaded_models() -> usize {
    2
}
fn default_vision_max_file_mb() -> u64 {
    50
}

impl Default for AudioEmbeddingEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: default_audio_embedding_provider(),
            command: Vec::new(),
            models: Vec::new(),
            max_loaded_models: default_audio_embedding_max_loaded_models(),
            opportunistic_unload_cooldown_secs: default_opportunistic_unload_cooldown_secs(),
            max_file_mb: default_audio_embedding_max_file_mb(),
            startup_timeout_secs: default_audio_embedding_startup_timeout_secs(),
            shutdown_timeout_secs: default_audio_embedding_shutdown_timeout_secs(),
        }
    }
}

/// Process-backed text-to-speech engine configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct TtsEngineConfig {
    /// Whether the TTS engine is enabled.
    #[serde(default)]
    pub enabled: bool,
    /// Provider family advertised by this engine.
    #[serde(default = "default_tts_provider")]
    pub provider: String,
    /// Command to start a provider process. The runner appends --model and --port.
    #[serde(default)]
    pub command: Vec<String>,
    /// Loadable TTS models.
    #[serde(default)]
    pub models: Vec<TtsModelConfig>,
    /// Maximum number of TTS providers to keep loaded at once.
    #[serde(default = "default_tts_max_loaded_models")]
    pub max_loaded_models: usize,
    /// Idle time before a loaded provider becomes eligible for opportunistic eviction.
    #[serde(default = "default_opportunistic_unload_cooldown_secs")]
    pub opportunistic_unload_cooldown_secs: u64,
    /// Maximum input text size in characters.
    #[serde(default = "default_tts_max_input_chars")]
    pub max_input_chars: usize,
    /// Provider startup timeout.
    #[serde(default = "default_tts_startup_timeout_secs")]
    pub startup_timeout_secs: u64,
    /// Provider shutdown timeout.
    #[serde(default = "default_tts_shutdown_timeout_secs")]
    pub shutdown_timeout_secs: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TtsModelConfig {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    // Optional provider command override for this model. When omitted,
    // engines.tts.command is used.
    #[serde(default)]
    pub command: Option<Vec<String>>,
    #[serde(default)]
    pub size_bytes: Option<u64>,
    /// Supported provider voice ids. Empty means provider default/unchecked.
    #[serde(default)]
    pub voices: Vec<String>,
    /// Supported response formats. Empty means all standard formats are allowed.
    #[serde(default)]
    pub response_formats: Vec<SpeechResponseFormat>,
    /// Whether this model/provider supports stream_format="sse".
    #[serde(default)]
    pub supports_sse: bool,
}

impl Default for TtsEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: default_tts_provider(),
            command: Vec::new(),
            models: Vec::new(),
            max_loaded_models: default_tts_max_loaded_models(),
            opportunistic_unload_cooldown_secs: default_opportunistic_unload_cooldown_secs(),
            max_input_chars: default_tts_max_input_chars(),
            startup_timeout_secs: default_tts_startup_timeout_secs(),
            shutdown_timeout_secs: default_tts_shutdown_timeout_secs(),
        }
    }
}

/// Capability configuration (Phase 2).
#[derive(Debug, Clone, Deserialize, Default)]
#[allow(dead_code)]
pub struct CapabilitiesConfig {
    #[serde(default)]
    pub persistence: PersistenceConfig,
    /// Maps model IDs to capabilities they provide.
    /// Example: { "llama3.2:3b": ["fast_chat"], "qwen2.5:72b": ["large_chat"] }
    #[serde(default)]
    pub mappings: HashMap<String, Vec<Capability>>,
}

/// Model persistence configuration (Phase 2).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct PersistenceConfig {
    /// Models to keep loaded even when idle.
    #[serde(default)]
    pub always_loaded: Vec<String>,
    /// Time before unloading idle models (seconds).
    #[serde(default = "default_idle_timeout")]
    pub idle_timeout_secs: u64,
    /// Maximum number of models to keep loaded simultaneously.
    #[serde(default = "default_max_loaded")]
    pub max_loaded_models: usize,
}

/// OCR provider configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct OcrConfig {
    /// Whether OCR is enabled for this runner.
    #[serde(default)]
    pub enabled: bool,
    /// Provider identifier. Currently "paddleocr" is supported by the CLI provider.
    #[serde(default = "default_ocr_provider")]
    pub provider: String,
    /// Command to execute. The runner appends --input, --options, and --output.
    #[serde(default)]
    pub command: Vec<String>,
    /// Supported output modes advertised by this runner.
    #[serde(default = "default_ocr_modes")]
    pub modes: Vec<OcrMode>,
    /// Supported OCR features advertised by this runner.
    #[serde(default = "default_ocr_features")]
    pub features: Vec<OcrFeature>,
    /// Supported languages. Empty means provider default.
    #[serde(default)]
    pub languages: Vec<String>,
    /// Maximum input file size in MB.
    #[serde(default = "default_ocr_max_file_mb")]
    pub max_file_mb: u64,
    /// Maximum pages to process from paged documents.
    #[serde(default = "default_ocr_max_pages")]
    pub max_pages: u32,
    /// OCR provider timeout.
    #[serde(default = "default_ocr_timeout_secs")]
    pub timeout_secs: u64,
}

impl Default for OcrConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: default_ocr_provider(),
            command: Vec::new(),
            modes: default_ocr_modes(),
            features: default_ocr_features(),
            languages: Vec::new(),
            max_file_mb: default_ocr_max_file_mb(),
            max_pages: default_ocr_max_pages(),
            timeout_secs: default_ocr_timeout_secs(),
        }
    }
}

impl Default for PersistenceConfig {
    fn default() -> Self {
        Self {
            always_loaded: vec![],
            idle_timeout_secs: default_idle_timeout(),
            max_loaded_models: default_max_loaded(),
        }
    }
}

// Default values
fn default_host() -> String {
    "0.0.0.0".to_string()
}
fn default_port() -> u16 {
    8080
}
fn default_reconnect_delay() -> u64 {
    5
}
fn default_heartbeat_interval() -> u64 {
    30
}
fn default_ollama_url() -> String {
    "http://localhost:11434".to_string()
}
fn default_idle_timeout() -> u64 {
    300
}
fn default_max_loaded() -> usize {
    3
}
fn default_true() -> bool {
    true
}
fn default_batch_size() -> u32 {
    1
}
fn default_vllm_startup_timeout_secs() -> u64 {
    900
}
fn default_vllm_shutdown_timeout_secs() -> u64 {
    60
}
fn default_vllm_compose_profile() -> String {
    "single".to_string()
}
fn default_vllm_compose_service() -> String {
    "single".to_string()
}
fn default_max_servers() -> usize {
    2
}
fn default_opportunistic_unload_cooldown_secs() -> u64 {
    600
}
fn default_startup_timeout() -> u64 {
    120
}
fn default_shutdown_timeout() -> u64 {
    10
}
fn default_ocr_provider() -> String {
    "paddleocr".to_string()
}
fn default_ocr_modes() -> Vec<OcrMode> {
    vec![OcrMode::Text, OcrMode::Layout, OcrMode::Document]
}
fn default_ocr_features() -> Vec<OcrFeature> {
    vec![
        OcrFeature::Text,
        OcrFeature::Layout,
        OcrFeature::Tables,
        OcrFeature::Pdf,
    ]
}
fn default_ocr_max_file_mb() -> u64 {
    25
}
fn default_ocr_max_pages() -> u32 {
    10
}
fn default_ocr_timeout_secs() -> u64 {
    120
}
fn default_audio_embedding_provider() -> String {
    "audio-embedding-provider".to_string()
}
fn default_audio_embedding_max_loaded_models() -> usize {
    1
}
fn default_audio_embedding_max_file_mb() -> u64 {
    100
}
fn default_audio_embedding_startup_timeout_secs() -> u64 {
    300
}
fn default_audio_embedding_shutdown_timeout_secs() -> u64 {
    10
}
fn default_tts_provider() -> String {
    "tts-provider".to_string()
}
fn default_tts_max_loaded_models() -> usize {
    1
}
fn default_tts_max_input_chars() -> usize {
    4096
}
fn default_tts_startup_timeout_secs() -> u64 {
    120
}
fn default_tts_shutdown_timeout_secs() -> u64 {
    10
}
fn default_classification_max_loaded_models() -> usize {
    1
}
fn default_classification_batch_size() -> u32 {
    32
}
fn default_classification_max_length() -> u32 {
    512
}
fn default_classification_startup_timeout_secs() -> u64 {
    600
}
fn default_classification_shutdown_timeout_secs() -> u64 {
    10
}

impl Config {
    /// Reject a co-resident cohort whose declared VRAM budgets exceed its device.
    pub fn validate_co_residency(&self) -> Result<(), String> {
        let mut per_device: HashMap<&str, u64> = HashMap::new();
        for engine in self.co_resident_models.keys() {
            let Some(group) = self.engine_resources.get(engine) else {
                continue;
            };
            if !self.device_vram_mib.contains_key(group) {
                continue;
            }
            let budget = self.vram_budget_mib.get(engine).ok_or_else(|| {
                format!("co-resident engine '{engine}' needs vram_budget_mib: device '{group}' declares device_vram_mib")
            })?;
            *per_device.entry(group).or_default() += budget;
        }
        for (group, total) in per_device {
            let capacity = self.device_vram_mib[group];
            if total > capacity {
                return Err(format!(
                    "co-resident VRAM budgets total {total} MiB, over device '{group}' capacity {capacity} MiB"
                ));
            }
        }
        Ok(())
    }

    /// Load configuration from file and environment variables.
    ///
    /// Configuration sources (in order of precedence):
    /// 1. Environment variables (RUNNER__SECTION__KEY format)
    /// 2. config.toml file (if present)
    /// 3. Built-in defaults
    pub fn load() -> Result<Self, ConfigError> {
        let config = ConfigLoader::builder()
            // Set defaults
            .set_default("api.host", default_host())?
            .set_default("api.port", default_port() as i64)?
            .set_default(
                "capabilities.persistence.idle_timeout_secs",
                default_idle_timeout() as i64,
            )?
            .set_default(
                "capabilities.persistence.max_loaded_models",
                default_max_loaded() as i64,
            )?
            .set_default("ocr.enabled", false)?
            .set_default("ocr.provider", default_ocr_provider())?
            .set_default("ocr.max_file_mb", default_ocr_max_file_mb() as i64)?
            .set_default("ocr.max_pages", default_ocr_max_pages() as i64)?
            .set_default("ocr.timeout_secs", default_ocr_timeout_secs() as i64)?
            .set_default("engines.audio_embeddings.enabled", false)?
            .set_default(
                "engines.audio_embeddings.provider",
                default_audio_embedding_provider(),
            )?
            .set_default(
                "engines.audio_embeddings.max_file_mb",
                default_audio_embedding_max_file_mb() as i64,
            )?
            .set_default(
                "engines.audio_embeddings.max_loaded_models",
                default_audio_embedding_max_loaded_models() as i64,
            )?
            .set_default(
                "engines.audio_embeddings.opportunistic_unload_cooldown_secs",
                default_opportunistic_unload_cooldown_secs() as i64,
            )?
            .set_default(
                "engines.audio_embeddings.startup_timeout_secs",
                default_audio_embedding_startup_timeout_secs() as i64,
            )?
            .set_default(
                "engines.audio_embeddings.shutdown_timeout_secs",
                default_audio_embedding_shutdown_timeout_secs() as i64,
            )?
            .set_default("engines.tts.enabled", false)?
            .set_default("engines.tts.provider", default_tts_provider())?
            .set_default(
                "engines.tts.max_loaded_models",
                default_tts_max_loaded_models() as i64,
            )?
            .set_default(
                "engines.tts.opportunistic_unload_cooldown_secs",
                default_opportunistic_unload_cooldown_secs() as i64,
            )?
            .set_default(
                "engines.tts.max_input_chars",
                default_tts_max_input_chars() as i64,
            )?
            .set_default(
                "engines.tts.startup_timeout_secs",
                default_tts_startup_timeout_secs() as i64,
            )?
            .set_default(
                "engines.tts.shutdown_timeout_secs",
                default_tts_shutdown_timeout_secs() as i64,
            )?
            .set_default("engines.classification.enabled", false)?
            .set_default(
                "engines.classification.max_loaded_models",
                default_classification_max_loaded_models() as i64,
            )?
            .set_default(
                "engines.classification.opportunistic_unload_cooldown_secs",
                default_opportunistic_unload_cooldown_secs() as i64,
            )?
            .set_default(
                "engines.classification.batch_size",
                default_classification_batch_size() as i64,
            )?
            .set_default(
                "engines.classification.max_length",
                default_classification_max_length() as i64,
            )?
            .set_default(
                "engines.classification.startup_timeout_secs",
                default_classification_startup_timeout_secs() as i64,
            )?
            .set_default(
                "engines.classification.shutdown_timeout_secs",
                default_classification_shutdown_timeout_secs() as i64,
            )?
            // Load from config.toml if exists
            .add_source(File::with_name("config").required(false))
            // Override with environment variables (RUNNER__SECTION__KEY format)
            .add_source(
                Environment::with_prefix("RUNNER")
                    .separator("__")
                    .try_parsing(true),
            )
            .build()?;

        config.try_deserialize()
    }
}

/// Process-backed GLiNER provider; CPU by default, CUDA opt-in.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ExtractionEngineConfig {
    pub enabled: bool,
    pub command: Vec<String>,
    pub model_id: String,
    pub revision: String,
    pub model_path: Option<String>,
    pub device: String,
    pub batch_size: u32,
    pub num_threads: u32,
    pub startup_timeout_secs: u64,
    pub request_timeout_secs: u64,
}
impl Default for ExtractionEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            command: vec![],
            model_id: "fastino/gliner2.5-multi-v1".into(),
            revision: "235cf92d6d4318da9bfca0d08975c8fa7250d13b".into(),
            model_path: None,
            device: "cpu".into(),
            batch_size: 4,
            num_threads: 8,
            startup_timeout_secs: 600,
            request_timeout_secs: 180,
        }
    }
}

/// Managed JEV runtime, disabled unless explicitly prepared on the runner.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DecisionEngineConfig {
    pub enabled: bool,
    /// Compose CLI, e.g. ["docker", "compose"] or ["podman", "compose"].
    pub compose_command: Vec<String>,
    pub compose_dir: String,
    pub base_url: String,
    pub startup_timeout_secs: u64,
    pub request_timeout_secs: u64,
    pub shutdown_timeout_secs: u64,
}
impl Default for DecisionEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            compose_command: vec!["docker".into(), "compose".into()],
            compose_dir: String::new(),
            base_url: "http://127.0.0.1:18040".into(),
            startup_timeout_secs: 600,
            request_timeout_secs: 180,
            shutdown_timeout_secs: 60,
        }
    }
}
/// Process-backed MADLAD provider with automatic GPU selection.
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct TranslationEngineConfig {
    pub enabled: bool,
    pub command: Vec<String>,
    pub model_path: Option<String>,
    pub device: String,
    pub batch_size: u32,
    pub num_threads: u32,
    pub startup_timeout_secs: u64,
    pub request_timeout_secs: u64,
}
impl Default for TranslationEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            command: vec![],
            model_path: None,
            device: "auto".into(),
            batch_size: 32,
            num_threads: 4,
            startup_timeout_secs: 600,
            request_timeout_secs: 180,
        }
    }
}

/// Dedicated CUDA Qwen embedding process; model semantics are fixed.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TextEmbeddingEngineConfig {
    pub enabled: bool,
    pub command: Vec<String>,
    pub model_path: Option<String>,
    /// Texts in one forward pass; vLLM batches by itself and ignores it.
    pub batch_size: u32,
    pub device: String,
    pub server: TextEmbeddingServer,
    /// Tuning passed on to vLLM. What decides the vectors is fixed by the engine.
    pub vllm_args: Vec<String>,
    /// Requests advertised and served at once. The provider script takes one at a time.
    pub parallel: u32,
}
/// What `command` starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextEmbeddingServer {
    /// scripts/simple_ai_embedding_provider.py.
    #[default]
    Provider,
    /// A command ending in `vllm serve`. In a container with a network of its own, `{port}` in
    /// it is the port to publish on 127.0.0.1.
    Vllm,
}
impl Default for TextEmbeddingEngineConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            command: vec![],
            model_path: None,
            batch_size: 64,
            device: "cuda".into(),
            server: TextEmbeddingServer::Provider,
            vllm_args: vec![],
            parallel: 1,
        }
    }
}

/// Dedicated offline CUDA vLLM site summarizer. Runtime limits are fixed.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SummaryEngineConfig {
    pub enabled: bool,
    pub command: Vec<String>,
    pub model_path: String,
}

/// Async vLLM chat provider, using a configured local checkpoint.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TagEngineConfig {
    /// Replaces provider tuning defaults when present (even when empty).
    pub vllm_args: Option<Vec<String>>,
    pub enabled: bool,
    pub command: Vec<String>,
    pub model_path: String,
    pub model: String,
}
impl Default for TagEngineConfig {
    fn default() -> Self {
        Self {
            vllm_args: None,
            enabled: false,
            command: vec![],
            model_path: String::new(),
            model: "qwen3-4b-tag-w8a8".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use config::FileFormat;

    #[test]
    fn halo_embedding_overlay_is_independent_and_rtx_stays_cuda() {
        let halo: Config = ConfigLoader::builder()
            .add_source(File::from_str(
                include_str!("../../deploy/halogen/halo2.runner.example.toml"),
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/pytorch-embeddings/halo2.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .build()
            .unwrap()
            .try_deserialize()
            .unwrap();
        assert_eq!(halo.engines.text_embeddings.device, "cpu");
        assert_eq!(halo.engines.text_embeddings.batch_size, 8);
        let group = &halo.engine_resources["text_embeddings"];
        for peer in ["halogen", "decisions", "llama_cpp"] {
            assert_ne!(group, &halo.engine_resources[peer]);
        }
        assert_eq!(
            halo.model_routes[&simple_ai_common::text_embeddings::MODEL_ID.to_lowercase()].engine,
            "text_embeddings"
        );
        assert_eq!(TextEmbeddingEngineConfig::default().device, "cuda");
        let vllm: Config = ConfigLoader::builder()
            .add_source(File::from_str(
                include_str!("../../deploy/halogen/halo2.runner.example.toml"),
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/pytorch-embeddings/halo.vllm.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .build()
            .unwrap()
            .try_deserialize()
            .unwrap();
        let embeddings = vllm.engines.text_embeddings;
        assert_eq!(embeddings.command.last().unwrap(), "serve");
        let group = &vllm.engine_resources["text_embeddings"];
        for peer in ["halogen", "decisions", "llama_cpp"] {
            assert_ne!(group, &vllm.engine_resources[peer]);
        }
        crate::engine::TextEmbeddingEngine::new(embeddings).unwrap();
    }

    #[test]
    fn halo_examples_split_deepseek_across_both_machines() {
        let load = |text: &str| -> Config {
            ConfigLoader::builder()
                .add_source(File::from_str(text, FileFormat::Toml))
                .build()
                .unwrap()
                .try_deserialize()
                .unwrap()
        };
        let halo2 = load(include_str!(
            "../../deploy/halogen/halo2.runner.example.toml"
        ));
        let pair = halo2.engines.halogen.as_ref().unwrap();
        assert_eq!(pair.api, ManagedServerApi::Gufo);
        assert_eq!(pair.service, "simple-ai-deepseek@deepseek41-q2.service");
        for engine in ["halogen", "llama_cpp", "decisions"] {
            assert_eq!(halo2.engine_idle_unload_secs[engine], 1800);
            assert!(halo2.engine_resources.contains_key(engine));
        }
        assert_eq!(
            halo2.aliases.mappings["code:smart"],
            halo2.model_routes[&pair.model_id].engine_model
        );
        // The uncensored variant is routed by its own ID and no alias leads to it.
        let [uncensored] = pair.variants.as_slice() else {
            panic!("expected one variant");
        };
        assert_eq!(
            uncensored.service,
            "simple-ai-deepseek@deepseek41-q2-uncensored.service"
        );
        assert_eq!(
            halo2.model_routes[&uncensored.model_id].engine_model,
            uncensored.model_id
        );
        assert!(halo2
            .aliases
            .mappings
            .values()
            .all(|target| !target.eq_ignore_ascii_case(&uncensored.model_id)));
        assert!(halo2.reservations.is_none());
        // Every model it serves has a size; one without would take the whole machine.
        let shared = halo2.dinonoma.as_ref().unwrap();
        for id in [
            "deepseek-v4.1-flash-ud-q2-k-xl",
            &uncensored.model_id,
            "autotrust/JEV-9B",
            "Qwen/Qwen3-Embedding-0.6B",
            "ast-audioset",
            "fastino/gliner2.5-multi-v1",
        ] {
            assert!(shared.size(id).is_some(), "{id}");
        }
        let halo1 = load(include_str!(
            "../../deploy/halogen/halo1.runner.example.toml"
        ));
        assert!(halo1.reservations.is_some());
        assert_eq!(halo1.engine_resources["llama_cpp"], "gpu:0");
        assert_eq!(halo1.engine_idle_unload_secs["llama_cpp"], 1800);
        // Sizes are found whatever the loader did to the names.
        let shared = halo1.dinonoma.unwrap();
        assert_eq!(shared.size("Qwen4-35B-A3B-Q4_K_M"), Some(38912));
        assert_eq!(shared.size("another"), None);
        assert_eq!(shared.reserved_mib["gpu:0"], 114688);
    }

    #[test]
    fn tag_vllm_defaults_are_only_used_when_args_are_absent() {
        let absent: TagEngineConfig = serde_json::from_str("{}").unwrap();
        assert!(absent.vllm_args.is_none());
        let empty: TagEngineConfig = serde_json::from_str(r#"{"vllm_args":[]}"#).unwrap();
        assert_eq!(empty.vllm_args, Some(vec![]));
    }

    #[test]
    fn tag_overlay_shares_rtx_gpu_and_summary_environment() {
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(
                r#"[runner]
id = "gpu-server"
name = "RTX"
[api]
"#,
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/tag/rtx.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .build()
            .unwrap();
        let config: Config = loaded.try_deserialize().unwrap();
        assert!(config.engines.tag.enabled);
        assert_eq!(config.engines.tag.model, "qwen3.6-35b-a3b-tag-awq");
        assert_eq!(config.engines.tag.vllm_args.as_ref().unwrap()[3], "16");
        assert!(config.engines.tag.command[0].contains(".simple-ai-summary/venv"));
        assert_eq!(
            config.engine_resources.get("tag").map(String::as_str),
            Some("cuda:0")
        );
        assert_eq!(config.model_routes["qwen3.6-35b-a3b-tag-awq"].engine, "tag");
    }

    #[test]
    fn tagger_overlay_selects_independent_engine_on_shared_gpu() {
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(
                "[runner]\nid = \"gpu-server\"\nname = \"RTX\"\n[api]\n",
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/tag/rtx.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/tagger/rtx.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .build()
            .unwrap();
        let config: Config = loaded.try_deserialize().unwrap();
        assert!(config.engines.tag.enabled && config.engines.tagger.enabled);
        assert_eq!(config.engines.tag.model, "qwen3.6-35b-a3b-tag-awq");
        assert_eq!(config.engines.tagger.model, "qwen3-06-tagger-w8a8");
        assert_eq!(
            config.engine_resources["tagger"],
            config.engine_resources["tag"]
        );
        assert_eq!(config.model_routes["qwen3-06-tagger-w8a8"].engine, "tagger");
        let args = config.engines.tagger.vllm_args.unwrap();
        assert_eq!(args[3], "256");
        assert!(!args.iter().any(|arg| arg == "--dtype"));
    }

    fn co_residency_config(extra: &str) -> Config {
        ConfigLoader::builder()
            .add_source(File::from_str(
                "[runner]\nid = \"gpu-server\"\nname = \"RTX\"\n[api]\n",
                FileFormat::Toml,
            ))
            .add_source(File::from_str(
                include_str!("../../deploy/co-residency/rtx.runner-overlay.toml"),
                FileFormat::Toml,
            ))
            .add_source(File::from_str(extra, FileFormat::Toml))
            .build()
            .unwrap()
            .try_deserialize()
            .unwrap()
    }

    #[test]
    fn rtx_co_residency_overlay_fits_the_card_and_includes_audio() {
        let config = co_residency_config("");
        assert_eq!(config.co_resident_models["audio_embeddings"], "musicfm-msd");
        assert_eq!(config.engine_resources["audio_embeddings"], "cuda:0");
        assert_eq!(config.min_residency_secs, 30);
        config.validate_co_residency().unwrap();
    }

    #[test]
    fn co_residency_rejects_budgets_over_device_or_missing() {
        let over = co_residency_config("[vram_budget_mib]\naudio_embeddings = 9000\n");
        assert!(over
            .validate_co_residency()
            .unwrap_err()
            .contains("over device"));
        let mut missing = co_residency_config("");
        missing.vram_budget_mib.remove("tagger");
        assert!(missing
            .validate_co_residency()
            .unwrap_err()
            .contains("needs vram_budget_mib"));
        let mut undeclared = co_residency_config("");
        undeclared.device_vram_mib.clear();
        undeclared.validate_co_residency().unwrap();
    }

    #[test]
    fn test_default_api_config() {
        let api = ApiConfig::default();
        assert_eq!(api.host, "0.0.0.0");
        assert_eq!(api.port, 8080);
    }

    #[test]
    fn test_default_persistence_config() {
        let persistence = PersistenceConfig::default();
        assert!(persistence.always_loaded.is_empty());
        assert_eq!(persistence.idle_timeout_secs, 300);
        assert_eq!(persistence.max_loaded_models, 3);
    }

    #[test]
    fn test_llama_cpp_typed_model_profile_deserialization() {
        let source = r#"
            enabled = true
            model_dir = "/models"
            server_binary = "llama-server"

            [models."Qwen3.8-27B-UD-Q4_K_XL"]
            context_size = 8192
            reasoning = { enabled = true, supported_efforts = ["none", "low", "medium", "xhigh"], default_effort = "xhigh", supports_thinking_budget = true, default_thinking_budget_tokens = 2048 }
            fit = false
            parallel = 1
            default_max_tokens = 4096
            mtp = { draft_tokens = 3, gpu_layers = 999 }
            extra_args = ["--reasoning-preserve"]
        "#;
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(source, FileFormat::Toml))
            .build()
            .unwrap();
        let config: LlamaCppEngineConfig = loaded.try_deserialize().unwrap();
        let profile = config
            .models
            .values()
            .next()
            .expect("model profile should deserialize");

        let reasoning = profile.reasoning.as_ref().unwrap().controls().unwrap();
        assert!(reasoning.enabled);
        assert_eq!(
            reasoning.supported_efforts,
            vec![
                ReasoningEffort::None,
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::Xhigh
            ]
        );
        assert_eq!(reasoning.default_effort, Some(ReasoningEffort::Xhigh));
        assert!(reasoning.supports_thinking_budget);
        assert_eq!(reasoning.default_thinking_budget_tokens, Some(2048));
        assert_eq!(profile.fit, Some(false));
        assert_eq!(profile.context_size, Some(8192));
        assert_eq!(profile.parallel, Some(1));
        assert_eq!(profile.default_max_tokens, Some(4096));
        assert_eq!(profile.mtp.as_ref().unwrap().draft_tokens, 3);
        assert_eq!(profile.mtp.as_ref().unwrap().gpu_layers, Some(999));
        assert_eq!(profile.extra_args, vec!["--reasoning-preserve"]);
    }

    #[test]
    fn test_llama_cpp_legacy_reasoning_bool_remains_supported() {
        let source = r#"
            enabled = true
            model_dir = "/models"
            server_binary = "llama-server"

            [models."legacy-model"]
            reasoning = true
        "#;
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(source, FileFormat::Toml))
            .build()
            .unwrap();
        let config: LlamaCppEngineConfig = loaded.try_deserialize().unwrap();
        let reasoning = config.models["legacy-model"].reasoning.as_ref().unwrap();

        assert!(reasoning.enabled());
        assert!(reasoning.controls().is_none());
    }

    #[test]
    fn loader_lowercases_llama_cpp_memory_override_keys() {
        // The llama.cpp engine matches these keys case-insensitively because of this.
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(
                r#"[runner]
id = "rtx"
name = "RTX"
[api]
[engines.llama_cpp]
model_dir = "/models"
server_binary = "llama-server"
[engines.llama_cpp.model_memory_gb]
"Qwen4-35B-A3B-UD-IQ4_XS" = 22.0
"#,
                FileFormat::Toml,
            ))
            .build()
            .unwrap();
        let config: Config = loaded.try_deserialize().unwrap();
        let llama_cpp = config.engines.llama_cpp.expect("llama_cpp section");
        let overrides = &llama_cpp.model_memory_gb;
        assert_eq!(overrides.get("qwen4-35b-a3b-ud-iq4_xs"), Some(&22.0));
        assert!(!overrides.contains_key("Qwen4-35B-A3B-UD-IQ4_XS"));
    }

    #[test]
    fn summary_overlay_uses_rtx_shared_gpu_group() {
        let source = include_str!("../../deploy/summaries/rtx.runner-overlay.toml");
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(
                r#"[runner]
id = "gpu-server-rtx"
name = "RTX"
[api]
"#,
                FileFormat::Toml,
            ))
            .add_source(File::from_str(source, FileFormat::Toml))
            .build()
            .unwrap();
        let config: Config = loaded.try_deserialize().unwrap();
        assert!(config.engines.summaries.enabled);
        assert_eq!(config.engine_resources["summaries"], "cuda:0");
        let id = simple_ai_common::SUMMARY_MODEL;
        assert_eq!(config.model_routes[&id.to_lowercase()].engine, "summaries");
        assert_eq!(config.model_routes[&id.to_lowercase()].aliases, vec![id]);
        assert!(config.aliases.mappings.is_empty());
    }

    #[test]
    fn rtx_deployment_config_deserializes() {
        let source = include_str!("../../deploy/qwen38-rtx3090/runner.example.toml");
        let loaded = ConfigLoader::builder()
            .add_source(File::from_str(source, FileFormat::Toml))
            .build()
            .unwrap();
        let config: Config = loaded.try_deserialize().unwrap();
        let vllm = config.engines.vllm.expect("vLLM must be configured");
        let llama_cpp = config
            .engines
            .llama_cpp
            .expect("llama.cpp must be configured");

        let qwen38 = &vllm.models["qwen38-base"];
        assert_eq!(vllm.batch_size, 32);
        assert_eq!(qwen38.profile, "agent-long");
        assert_eq!(qwen38.env_file, "profiles/agent-long.env");
        assert_eq!(qwen38.compose_profile, "batch");
        assert_eq!(qwen38.compose_service, "batch");
        assert_eq!(qwen38.context_length, 150_000);
        assert_eq!(llama_cpp.batch_size, 10);
        assert_eq!(llama_cpp.models["gemma3-4b"].parallel, Some(10));
        assert_eq!(
            config.engine_resources.get("vllm").map(String::as_str),
            Some("cuda:0")
        );
        assert_eq!(
            config.model_routes["qwen3.8-27b"].engine_model,
            "qwen38-base"
        );
        assert!(config.model_routes["qwen3.8-27b"]
            .aliases
            .contains(&"Qwen3.8-27B-Uncensored-Q4_K_M".to_owned()));
    }
}
