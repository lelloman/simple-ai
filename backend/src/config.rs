use std::collections::HashMap;

use config::{Config as ConfigLoader, ConfigError as ConfigCrateError, Environment, File};
use serde::Deserialize;

/// Application configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    #[serde(default)]
    pub ollama: OllamaConfig,
    pub oidc: OidcConfig,
    #[serde(default)]
    pub database: DatabaseConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub cors: CorsConfig,
    #[serde(default)]
    pub language: LanguageConfig,
    /// Gateway configuration for runner fleet management.
    #[serde(default)]
    pub gateway: GatewayConfig,
    /// Wake-on-LAN configuration.
    #[serde(default)]
    pub wol: WolConfig,
    /// Model classification configuration.
    #[serde(default)]
    pub models: ModelsConfig,
    /// Smart routing configuration.
    #[serde(default)]
    pub routing: RoutingConfig,
    /// Proxy addresses allowed to supply request-origin metadata.
    #[serde(default)]
    pub trusted_proxies: Vec<ipnet::IpNet>,
    /// Advisory load levels reported to clients and the dashboard.
    #[serde(default)]
    pub pressure: PressureConfig,
    /// Audit log settings.
    #[serde(default)]
    pub audit: AuditConfig,
    /// Deferred dispatch for requests that may wait (`X-Simple-AI-Max-Wait`).
    #[serde(default)]
    pub deferred: DeferredConfig,
    /// Async jobs API (`/v1/jobs`).
    #[serde(default)]
    pub jobs: JobsConfig,
}

/// Async jobs: submit input plus tasks, fetch results later. Tasks wait in
/// the deferred queue (when `[deferred]` is enabled) so work for one model runs
/// together. Requires gateway mode.
#[derive(Debug, Clone, Deserialize)]
pub struct JobsConfig {
    #[serde(default)]
    pub enabled: bool,
    /// SQLite file holding jobs and tasks (separate from the audit database).
    #[serde(default = "default_jobs_database_path")]
    pub database_path: String,
    /// Pending input files, content-addressed; deleted once their tasks finish.
    #[serde(default = "default_jobs_input_dir")]
    pub input_dir: String,
    /// Results; a FIFO bounded by `output_reserve_bytes` and `output_max_age_secs`.
    #[serde(default = "default_jobs_output_dir")]
    pub output_dir: String,
    /// Total size of pending inputs; new jobs get 503 above it.
    #[serde(default = "default_jobs_input_max_bytes")]
    pub input_max_bytes: u64,
    /// Largest upload accepted for one job.
    #[serde(default = "default_jobs_max_job_bytes")]
    pub max_job_bytes: u64,
    #[serde(default = "default_jobs_max_tasks_per_job")]
    pub max_tasks_per_job: usize,
    /// Per-user limits on pending work; new jobs get 429 above them.
    #[serde(default = "default_jobs_user_max_queued_bytes")]
    pub user_max_queued_bytes: u64,
    #[serde(default = "default_jobs_user_max_queued_tasks")]
    pub user_max_queued_tasks: u64,
    /// Disk reserved for results; oldest results are evicted beyond it.
    #[serde(default = "default_jobs_output_reserve_bytes")]
    pub output_reserve_bytes: u64,
    /// Results, and finished jobs, are removed after this long.
    #[serde(default = "default_jobs_output_max_age_secs")]
    pub output_max_age_secs: u64,
    /// Deadline used when a job does not give one.
    #[serde(default = "default_jobs_default_deadline_secs")]
    pub default_deadline_secs: u64,
    #[serde(default = "default_jobs_max_deadline_secs")]
    pub max_deadline_secs: u64,
    /// Tasks still queued this long after submission expire.
    #[serde(default = "default_jobs_max_queue_age_secs")]
    pub max_queue_age_secs: u64,
    /// Attempts per task before it fails; client errors fail at once.
    #[serde(default = "default_jobs_max_attempts")]
    pub max_attempts: u32,
    /// Tasks taken from the store at once (waiting or running).
    #[serde(default = "default_jobs_max_running")]
    pub max_running: usize,
    /// Results up to this size are included in session events; larger ones
    /// are fetched with `GET /v1/jobs/{id}`.
    #[serde(default = "default_jobs_inline_result_bytes")]
    pub inline_result_bytes: u64,
}

impl Default for JobsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            database_path: default_jobs_database_path(),
            input_dir: default_jobs_input_dir(),
            output_dir: default_jobs_output_dir(),
            input_max_bytes: default_jobs_input_max_bytes(),
            max_job_bytes: default_jobs_max_job_bytes(),
            max_tasks_per_job: default_jobs_max_tasks_per_job(),
            user_max_queued_bytes: default_jobs_user_max_queued_bytes(),
            user_max_queued_tasks: default_jobs_user_max_queued_tasks(),
            output_reserve_bytes: default_jobs_output_reserve_bytes(),
            output_max_age_secs: default_jobs_output_max_age_secs(),
            default_deadline_secs: default_jobs_default_deadline_secs(),
            max_deadline_secs: default_jobs_max_deadline_secs(),
            max_queue_age_secs: default_jobs_max_queue_age_secs(),
            max_attempts: default_jobs_max_attempts(),
            max_running: default_jobs_max_running(),
            inline_result_bytes: default_jobs_inline_result_bytes(),
        }
    }
}

fn default_jobs_database_path() -> String {
    "./data/jobs.db".into()
}
fn default_jobs_input_dir() -> String {
    "./data/jobs/input".into()
}
fn default_jobs_output_dir() -> String {
    "./data/jobs/output".into()
}
fn default_jobs_input_max_bytes() -> u64 {
    100 * 1024 * 1024 * 1024
}
fn default_jobs_max_job_bytes() -> u64 {
    25 * 1024 * 1024
}
fn default_jobs_max_tasks_per_job() -> usize {
    16
}
fn default_jobs_user_max_queued_bytes() -> u64 {
    20 * 1024 * 1024 * 1024
}
fn default_jobs_user_max_queued_tasks() -> u64 {
    100_000
}
fn default_jobs_output_reserve_bytes() -> u64 {
    2 * 1024 * 1024 * 1024
}
fn default_jobs_output_max_age_secs() -> u64 {
    7 * 24 * 3600
}
fn default_jobs_default_deadline_secs() -> u64 {
    3600
}
fn default_jobs_max_deadline_secs() -> u64 {
    24 * 3600
}
fn default_jobs_max_queue_age_secs() -> u64 {
    24 * 3600
}
fn default_jobs_max_attempts() -> u32 {
    3
}
fn default_jobs_max_running() -> usize {
    256
}
fn default_jobs_inline_result_bytes() -> u64 {
    64 * 1024
}

/// Deferred dispatch: requests carrying `X-Simple-AI-Max-Wait` wait, grouped
/// by model, until their model is loaded or a swap is worthwhile.
/// Requests without the header are never affected.
#[derive(Debug, Clone, Deserialize)]
pub struct DeferredConfig {
    /// Off by default: the header is then accepted, answered with an applied
    /// wait of 0, and the request runs immediately.
    #[serde(default)]
    pub enabled: bool,
    /// Largest wait a sync request may ask for; larger values are clamped.
    #[serde(default = "default_deferred_max_sync_wait_secs")]
    pub max_sync_wait_secs: u64,
    /// Released deferred requests in flight per model at once.
    #[serde(default = "default_deferred_chunk_size")]
    pub chunk_size: usize,
    /// Waiting requests for a model that justify loading it.
    #[serde(default = "default_deferred_min_swap_tasks")]
    pub min_swap_tasks: usize,
    /// Longest a request waits for others before its model is loaded anyway.
    #[serde(default = "default_deferred_max_accumulate_secs")]
    pub max_accumulate_secs: u64,
    /// Estimated model load time; a request is released this long before its
    /// deadline so the load fits inside the wait it allowed.
    #[serde(default = "default_deferred_cold_start_secs")]
    pub cold_start_secs: u64,
    /// Wait applied to sync requests without `X-Simple-AI-Max-Wait`, by
    /// lowercase API key name: bulk clients are deferred without changing
    /// their code. Unlisted keys run at once, as before.
    #[serde(default)]
    pub key_default_wait_secs: HashMap<String, u64>,
    /// Wait applied to sync requests without the header and without a key
    /// default, by model class name (`vision`, `tagger`, ...).
    #[serde(default)]
    pub class_default_wait_secs: HashMap<String, u64>,
}

impl DeferredConfig {
    /// The operator's default wait for a request that sent no
    /// `X-Simple-AI-Max-Wait`: its API key's, else its model class's, clamped
    /// to `max_sync_wait_secs`. `None` when neither is configured.
    pub fn default_wait(
        &self,
        api_key_name: Option<&str>,
        class: Option<crate::gateway::ModelClass>,
    ) -> Option<std::time::Duration> {
        let secs = api_key_name
            .and_then(|name| self.key_default_wait_secs.get(&name.to_lowercase()))
            .or_else(|| class.and_then(|class| self.class_default_wait_secs.get(class.as_str())))?;
        Some(std::time::Duration::from_secs(
            (*secs).min(self.max_sync_wait_secs),
        ))
    }

    /// Names in `class_default_wait_secs` that are not model classes.
    pub fn unknown_default_wait_classes(&self) -> Vec<&str> {
        let mut unknown: Vec<&str> = self
            .class_default_wait_secs
            .keys()
            .map(String::as_str)
            .filter(|name| crate::gateway::ModelClass::from_str(name).is_none())
            .collect();
        unknown.sort_unstable();
        unknown
    }
}

impl Default for DeferredConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            max_sync_wait_secs: default_deferred_max_sync_wait_secs(),
            chunk_size: default_deferred_chunk_size(),
            min_swap_tasks: default_deferred_min_swap_tasks(),
            max_accumulate_secs: default_deferred_max_accumulate_secs(),
            cold_start_secs: default_deferred_cold_start_secs(),
            key_default_wait_secs: HashMap::new(),
            class_default_wait_secs: HashMap::new(),
        }
    }
}

fn default_deferred_max_sync_wait_secs() -> u64 {
    600
}
fn default_deferred_chunk_size() -> usize {
    32
}
fn default_deferred_min_swap_tasks() -> usize {
    64
}
fn default_deferred_max_accumulate_secs() -> u64 {
    120
}
fn default_deferred_cold_start_secs() -> u64 {
    60
}

/// Audit log settings.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AuditConfig {
    /// Hours to keep chat request/response bodies, by lowercase API key name. A listed
    /// key overrides the 2-day default; 0 stores no bodies at all. A value
    /// above the default is capped to it.
    #[serde(default)]
    pub body_retention_hours: HashMap<String, u32>,
    /// Days to keep request/response metadata rows, by lowercase API key name.
    /// A listed key overrides the 365-day default; a value above it is capped.
    #[serde(default)]
    pub metadata_retention_days: HashMap<String, u32>,
}

impl AuditConfig {
    /// False when the named API key is configured to store no bodies. The
    /// config loader lowercases table keys, so names match case-insensitively.
    pub fn keeps_bodies(&self, api_key_name: Option<&str>) -> bool {
        api_key_name.and_then(|name| self.body_retention_hours.get(&name.to_lowercase()))
            != Some(&0)
    }
}

/// Pressure: green when nothing waits, orange when requests wait for a host,
/// red when waiting is prolonged or a host recently failed requests.
#[derive(Debug, Clone, Deserialize)]
pub struct PressureConfig {
    /// Waiting shorter than this is normal dispatch, not pressure.
    #[serde(default = "default_pressure_grace_ms")]
    pub grace_ms: u64,
    /// Waiting this long turns a host red.
    #[serde(default = "default_pressure_red_after_secs")]
    pub red_after_secs: u64,
    /// A failed request keeps its host red for this long.
    #[serde(default = "default_pressure_failure_window_secs")]
    pub failure_window_secs: u64,
    /// Calm time required before a level drops by one step.
    #[serde(default = "default_pressure_cooldown_secs")]
    pub cooldown_secs: u64,
    /// Client-facing feature groups, each a list of model class names.
    #[serde(default = "default_pressure_groups")]
    pub groups: std::collections::BTreeMap<String, Vec<String>>,
}

impl Default for PressureConfig {
    fn default() -> Self {
        Self {
            grace_ms: default_pressure_grace_ms(),
            red_after_secs: default_pressure_red_after_secs(),
            failure_window_secs: default_pressure_failure_window_secs(),
            cooldown_secs: default_pressure_cooldown_secs(),
            groups: default_pressure_groups(),
        }
    }
}

fn default_pressure_grace_ms() -> u64 {
    1000
}
fn default_pressure_red_after_secs() -> u64 {
    10
}
fn default_pressure_failure_window_secs() -> u64 {
    120
}
fn default_pressure_cooldown_secs() -> u64 {
    30
}
fn default_pressure_groups() -> std::collections::BTreeMap<String, Vec<String>> {
    [
        ("fast", &["fast"][..]),
        ("big", &["big"]),
        (
            "embeddings",
            &["embed_small", "embed_large", "audio_embeddings"],
        ),
        ("tts", &["tts"]),
        ("vision", &["vision"]),
        ("decisions", &["semantic_decisions", "text_classification"]),
        ("extraction", &["information_extraction"]),
        ("translation", &["translate"]),
        ("summaries", &["summarize"]),
        ("tag", &["tag"]),
        ("tagger", &["tagger"]),
    ]
    .into_iter()
    .map(|(group, classes)| {
        (
            group.to_string(),
            classes.iter().map(|class| class.to_string()).collect(),
        )
    })
    .collect()
}

#[derive(Debug, Clone, Deserialize)]
pub struct OllamaConfig {
    #[serde(default = "default_ollama_base_url")]
    pub base_url: String,
    #[serde(default = "default_ollama_model")]
    pub model: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OidcConfig {
    pub issuer: String,
    pub audience: String,
    /// Additional trusted client audiences from the same issuer. Empty by default.
    #[serde(default)]
    pub additional_audiences: Vec<String>,
    /// Dedicated public client for the user's Android gateway.
    #[serde(default)]
    pub android_client_id: Option<String>,
    /// Path to roles in JWT claims (e.g., "roles", "realm_access.roles").
    /// Supports dot-separated paths. Default: "roles"
    #[serde(default = "default_role_claim_path")]
    pub role_claim_path: String,
    /// Name of the admin role. Default: "admin"
    #[serde(default = "default_admin_role")]
    pub admin_role: String,
    /// Explicit list of user subject IDs who are always admins.
    /// Useful when OIDC provider doesn't include roles in tokens.
    #[serde(default)]
    pub admin_users: Vec<String>,
}

fn default_role_claim_path() -> String {
    "roles".to_string()
}

fn default_admin_role() -> String {
    "admin".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct DatabaseConfig {
    /// Audit database: request/response logs and metrics.
    #[serde(default = "default_database_url")]
    pub url: String,
    /// Accounts database: users, API keys and runners, the state worth
    /// backing up. Defaults to `accounts.db` beside the audit database.
    #[serde(default)]
    pub accounts_url: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoggingConfig {
    #[serde(default = "default_log_level")]
    pub level: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CorsConfig {
    #[serde(default = "default_cors_origins")]
    pub origins: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LanguageConfig {
    #[serde(default = "default_language_model_path")]
    pub model_path: String,
}

/// Gateway configuration for runner fleet management.
#[derive(Debug, Clone, Deserialize)]
pub struct GatewayConfig {
    /// Whether gateway mode is enabled.
    /// When enabled, requests are routed to connected inference runners.
    /// When disabled, requests go directly to the configured Ollama instance.
    #[serde(default)]
    pub enabled: bool,
    /// Authentication token for runner connections.
    /// Runners must provide this token to connect.
    #[serde(default = "default_gateway_auth_token")]
    pub auth_token: String,
    /// Timeout for stale runner removal (seconds).
    #[serde(default = "default_runner_timeout")]
    pub runner_timeout_secs: u64,
    /// URL of idle-manager service (e.g., "http://idle-manager:8090").
    /// If set, WOL requests are sent to idle-manager instead of direct WOL.
    #[serde(default)]
    pub idle_manager_url: Option<String>,
    /// Timeout for waiting for runners to wake (seconds). Default: 480.
    /// Includes idle-manager wake retries, firmware boot and runner registration.
    #[serde(default = "default_wake_timeout")]
    pub wake_timeout_secs: u64,
    /// Whether to auto-wake runners when no runners available. Default: false
    #[serde(default)]
    pub auto_wake_enabled: bool,
    /// Enable request batching for non-streaming requests.
    #[serde(default)]
    pub batching_enabled: bool,
    /// Maximum time to wait for batch to fill (milliseconds). Default: 50
    #[serde(default = "default_batch_timeout_ms")]
    pub batch_timeout_ms: u64,
    /// Maximum coalescing window while every compatible runner is saturated
    /// (milliseconds). Default: 500
    #[serde(default = "default_batch_saturation_timeout_ms")]
    pub batch_saturation_timeout_ms: u64,
    /// Minimum batch size before sending (if timeout not reached). Default: 1
    #[serde(default = "default_min_batch_size")]
    pub min_batch_size: u32,
    /// Maximum requests per minute per IP. 0 = disabled. Default: 0
    #[serde(default)]
    pub rate_limit_rpm: u32,
    /// Consecutive failures before opening circuit breaker. 0 = disabled. Default: 0
    #[serde(default)]
    pub circuit_breaker_threshold: u32,
    /// Seconds before retrying after circuit opens. Default: 30
    #[serde(default = "default_circuit_breaker_recovery_secs")]
    pub circuit_breaker_recovery_secs: u64,
}

/// Wake-on-LAN configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct WolConfig {
    /// Broadcast address for WOL packets (used when sending directly).
    #[serde(default = "default_wol_broadcast")]
    pub broadcast_address: String,
    /// UDP port for WOL packets (typically 9 or 7).
    #[serde(default = "default_wol_port")]
    pub port: u16,
    /// URL of WOL bouncer service. If set, WOL packets are sent via this service
    /// instead of directly. This is useful when running in Docker.
    #[serde(default)]
    pub bouncer_url: Option<String>,
}

/// Model classification configuration.
///
/// Models are classified into classes for routing and permissions:
/// - `big`: Large models (70B+ parameters) - slower but more capable
/// - `fast`: Smaller models - faster inference
/// - `audio_embeddings`: Audio embedding/label models exposed through `/v1/audio/embeddings`
/// - `tts`: Text-to-speech models exposed through `/v1/audio/speech`
///
/// Models not listed in either list are not available for class-based requests.
#[derive(Debug, Clone, Deserialize, Default)]

pub struct ModelsConfig {
    /// Models classified as "big" (large/capable).
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub big: Vec<String>,
    /// Models classified as "fast" (small/quick).
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub fast: Vec<String>,
    /// Models classified as "embed_small" (small embedding models).
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub embed_small: Vec<String>,
    /// Models classified as "embed_large" (large embedding models).
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub embed_large: Vec<String>,
    /// Models classified as "audio_embeddings".
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub audio_embeddings: Vec<String>,
    /// Models classified as "tts".
    /// Exact model IDs (case-insensitive).
    #[serde(default)]
    pub tts: Vec<String>,
    /// Image embedding and face models, served by runners' vision engine.
    #[serde(default)]
    pub vision: Vec<String>,
    /// Models classified as zero-shot text classifiers.
    #[serde(default)]
    pub text_classification: Vec<String>,
    #[serde(default)]
    pub information_extraction: Vec<String>,
    #[serde(default)]
    pub translate: Vec<String>,
    #[serde(default)]
    pub summarize: Vec<String>,
    #[serde(default)]
    pub tag: Vec<String>,
    #[serde(default)]
    pub tagger: Vec<String>,
    #[serde(default)]
    pub semantic_decisions: Vec<String>,
}

impl ModelsConfig {
    /// Configured model IDs for a class name, or an empty slice for unknown classes.
    pub fn models_for_class(&self, class: &str) -> &[String] {
        match class {
            "translate" => &self.translate,
            "summarize" => &self.summarize,
            "tag" => &self.tag,
            "tagger" => &self.tagger,
            "big" => &self.big,
            "fast" => &self.fast,
            "embed_small" => &self.embed_small,
            "embed_large" => &self.embed_large,
            "audio_embeddings" => &self.audio_embeddings,
            "tts" => &self.tts,
            "vision" => &self.vision,
            "text_classification" => &self.text_classification,
            "information_extraction" => &self.information_extraction,
            "semantic_decisions" => &self.semantic_decisions,
            _ => &[],
        }
    }

    /// Classify a model ID into a class name.
    ///
    /// Returns Some("big") if in the `big` list, Some("fast") if in the `fast` list,
    /// or None if the model is not configured in either list.
    pub fn classify(&self, model_id: &str) -> Option<&'static str> {
        let lower = model_id.to_lowercase();
        if self.tagger.iter().any(|id| id.to_lowercase() == lower) {
            return Some("tagger");
        }
        if self.tag.iter().any(|id| id.to_lowercase() == lower) {
            return Some("tag");
        }
        if self.summarize.iter().any(|id| id.to_lowercase() == lower) {
            return Some("summarize");
        }
        if self.translate.iter().any(|id| id.to_lowercase() == lower) {
            return Some("translate");
        }

        for id in &self.big {
            if lower == id.to_lowercase() {
                return Some("big");
            }
        }

        for id in &self.fast {
            if lower == id.to_lowercase() {
                return Some("fast");
            }
        }

        for id in &self.embed_small {
            if lower == id.to_lowercase() {
                return Some("embed_small");
            }
        }

        for id in &self.embed_large {
            if lower == id.to_lowercase() {
                return Some("embed_large");
            }
        }

        for id in &self.audio_embeddings {
            if lower == id.to_lowercase() {
                return Some("audio_embeddings");
            }
        }

        for id in &self.tts {
            if lower == id.to_lowercase() {
                return Some("tts");
            }
        }

        for id in &self.vision {
            if lower == id.to_lowercase() {
                return Some("vision");
            }
        }

        for id in &self.text_classification {
            if lower == id.to_lowercase() {
                return Some("text_classification");
            }
        }
        for id in &self.semantic_decisions {
            if lower == id.to_lowercase() {
                return Some("semantic_decisions");
            }
        }
        for id in &self.information_extraction {
            if lower == id.to_lowercase() {
                return Some("information_extraction");
            }
        }

        None
    }
}

/// Smart routing configuration.
///
/// Controls how requests are routed to runners, including:
/// - Class-based machine preferences (e.g., `class:fast` prefers gpu-server)
/// - Queue-aware routing (prefer runners with fewer pending requests)
/// - Latency-aware routing (use historical metrics to prefer faster runners)
/// - Speculative wake (wake multiple machines for faster response)
#[derive(Debug, Clone, Deserialize)]
pub struct RoutingConfig {
    /// Prepare JEV on the preferred machine and one fallback, then use first ready.
    #[serde(default)]
    pub decision_ready_race: bool,
    /// Machine preferences by model class.
    /// Key is the class name (e.g., "fast", "big"), value is ordered list of machine types.
    /// First machine type in the list is most preferred.
    #[serde(default)]
    pub class_preferences: HashMap<String, Vec<String>>,
    /// Classes whose first configured model is preferred even when it requires WOL.
    #[serde(default)]
    pub wake_preferred_classes: Vec<String>,
    /// Weight for queue depth in runner scoring (0.0 to 1.0).
    /// Higher values prefer runners with fewer pending requests.
    #[serde(default = "default_queue_weight")]
    pub queue_weight: f64,
    /// Weight for historical latency in runner scoring (0.0 to 1.0).
    /// Higher values prefer runners with lower average latency.
    #[serde(default = "default_latency_weight")]
    pub latency_weight: f64,
    /// Enable speculative wake (wake multiple machines in parallel).
    #[serde(default)]
    pub speculative_wake_enabled: bool,
    /// Speculative wake targets by model class.
    /// Key is the class name, value is list of machine types to wake.
    #[serde(default)]
    pub speculative_wake_targets: HashMap<String, Vec<String>>,
    /// Queue age threshold before allowing a compatible runner to switch models.
    #[serde(default = "default_starvation_queue_age_secs")]
    pub starvation_queue_age_secs: u64,
    /// Pending request threshold before allowing a compatible runner to switch models.
    #[serde(default = "default_starvation_pending_requests")]
    pub starvation_pending_requests: usize,
    /// Timeout when explicitly preparing a model on a connected runner.
    #[serde(default = "default_model_prepare_timeout_secs")]
    pub model_prepare_timeout_secs: u64,
    #[serde(default = "default_prompt_cache_affinity_enabled")]
    pub prompt_cache_affinity_enabled: bool,
    #[serde(default = "default_prompt_cache_affinity_ttl_secs")]
    pub prompt_cache_affinity_ttl_secs: u64,
    #[serde(default = "default_prompt_cache_affinity_max_entries")]
    pub prompt_cache_affinity_max_entries: usize,
    #[serde(default = "default_prompt_cache_affinity_max_extra_wait_ms")]
    pub prompt_cache_affinity_max_extra_wait_ms: u64,
}

fn default_queue_weight() -> f64 {
    0.5
}
fn default_latency_weight() -> f64 {
    0.3
}
fn default_starvation_queue_age_secs() -> u64 {
    10
}
fn default_starvation_pending_requests() -> usize {
    3
}
fn default_model_prepare_timeout_secs() -> u64 {
    60
}
fn default_prompt_cache_affinity_enabled() -> bool {
    true
}
fn default_prompt_cache_affinity_ttl_secs() -> u64 {
    600
}
fn default_prompt_cache_affinity_max_entries() -> usize {
    10_000
}
fn default_prompt_cache_affinity_max_extra_wait_ms() -> u64 {
    2_000
}
fn default_circuit_breaker_recovery_secs() -> u64 {
    30
}
fn default_batch_timeout_ms() -> u64 {
    50
}
fn default_batch_saturation_timeout_ms() -> u64 {
    500
}
fn default_min_batch_size() -> u32 {
    1
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            decision_ready_race: false,
            class_preferences: HashMap::new(),
            wake_preferred_classes: Vec::new(),
            queue_weight: default_queue_weight(),
            latency_weight: default_latency_weight(),
            speculative_wake_enabled: false,
            speculative_wake_targets: HashMap::new(),
            starvation_queue_age_secs: default_starvation_queue_age_secs(),
            starvation_pending_requests: default_starvation_pending_requests(),
            model_prepare_timeout_secs: default_model_prepare_timeout_secs(),
            prompt_cache_affinity_enabled: default_prompt_cache_affinity_enabled(),
            prompt_cache_affinity_ttl_secs: default_prompt_cache_affinity_ttl_secs(),
            prompt_cache_affinity_max_entries: default_prompt_cache_affinity_max_entries(),
            prompt_cache_affinity_max_extra_wait_ms:
                default_prompt_cache_affinity_max_extra_wait_ms(),
        }
    }
}

// Defaults
fn default_host() -> String {
    "0.0.0.0".to_string()
}
fn default_port() -> u16 {
    8080
}
fn default_ollama_base_url() -> String {
    "http://localhost:11434".to_string()
}
fn default_ollama_model() -> String {
    "gpt-oss:20b".to_string()
}
fn default_database_url() -> String {
    "sqlite:./data/audit.db".to_string()
}
fn default_log_level() -> String {
    "info".to_string()
}
fn default_cors_origins() -> String {
    "*".to_string()
}
fn default_language_model_path() -> String {
    "/data/lid.176.ftz".to_string()
}
fn default_gateway_auth_token() -> String {
    "change-me-in-production".to_string()
}
fn default_runner_timeout() -> u64 {
    90
}
fn default_wake_timeout() -> u64 {
    480
}
fn default_wol_broadcast() -> String {
    "255.255.255.255".to_string()
}
fn default_wol_port() -> u16 {
    9
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            base_url: default_ollama_base_url(),
            model: default_ollama_model(),
        }
    }
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            url: default_database_url(),
            accounts_url: None,
        }
    }
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: default_log_level(),
        }
    }
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self {
            origins: default_cors_origins(),
        }
    }
}

impl Default for LanguageConfig {
    fn default() -> Self {
        Self {
            model_path: default_language_model_path(),
        }
    }
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            auth_token: default_gateway_auth_token(),
            runner_timeout_secs: default_runner_timeout(),
            idle_manager_url: None,
            wake_timeout_secs: default_wake_timeout(),
            auto_wake_enabled: false,
            batching_enabled: false,
            batch_timeout_ms: default_batch_timeout_ms(),
            batch_saturation_timeout_ms: default_batch_saturation_timeout_ms(),
            min_batch_size: default_min_batch_size(),
            rate_limit_rpm: 0,
            circuit_breaker_threshold: 0,
            circuit_breaker_recovery_secs: default_circuit_breaker_recovery_secs(),
        }
    }
}

impl Default for WolConfig {
    fn default() -> Self {
        Self {
            broadcast_address: default_wol_broadcast(),
            port: default_wol_port(),
            bouncer_url: None,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("Configuration error: {0}")]
    LoadError(String),
}

impl From<ConfigCrateError> for ConfigError {
    fn from(err: ConfigCrateError) -> Self {
        ConfigError::LoadError(err.to_string())
    }
}

impl Config {
    /// Load configuration from config.toml (if exists) and environment variables.
    /// Environment variables override file settings.
    /// Env var format: SIMPLEAI__SECTION__KEY (e.g., SIMPLEAI__OLLAMA__BASE_URL)
    pub fn load() -> Result<Self, ConfigError> {
        let config = ConfigLoader::builder()
            // Start with defaults
            .set_default("host", default_host())?
            .set_default("port", default_port() as i64)?
            .set_default("ollama.base_url", default_ollama_base_url())?
            .set_default("ollama.model", default_ollama_model())?
            .set_default("database.url", default_database_url())?
            .set_default("logging.level", default_log_level())?
            .set_default("cors.origins", default_cors_origins())?
            .set_default("language.model_path", default_language_model_path())?
            .set_default("gateway.enabled", false)?
            .set_default("gateway.auth_token", default_gateway_auth_token())?
            .set_default(
                "gateway.runner_timeout_secs",
                default_runner_timeout() as i64,
            )?
            .set_default("gateway.wake_timeout_secs", default_wake_timeout() as i64)?
            .set_default("gateway.auto_wake_enabled", false)?
            .set_default("gateway.batching_enabled", false)?
            .set_default(
                "gateway.batch_timeout_ms",
                default_batch_timeout_ms() as i64,
            )?
            .set_default(
                "gateway.batch_saturation_timeout_ms",
                default_batch_saturation_timeout_ms() as i64,
            )?
            .set_default("gateway.min_batch_size", default_min_batch_size() as i64)?
            .set_default("gateway.rate_limit_rpm", 0_i64)?
            .set_default("gateway.circuit_breaker_threshold", 0_i64)?
            .set_default(
                "gateway.circuit_breaker_recovery_secs",
                default_circuit_breaker_recovery_secs() as i64,
            )?
            .set_default("wol.broadcast_address", default_wol_broadcast())?
            .set_default("wol.port", default_wol_port() as i64)?
            .set_default("routing.queue_weight", default_queue_weight())?
            .set_default("routing.latency_weight", default_latency_weight())?
            .set_default("routing.speculative_wake_enabled", false)?
            .set_default(
                "routing.starvation_queue_age_secs",
                default_starvation_queue_age_secs() as i64,
            )?
            .set_default(
                "routing.starvation_pending_requests",
                default_starvation_pending_requests() as i64,
            )?
            .set_default(
                "routing.model_prepare_timeout_secs",
                default_model_prepare_timeout_secs() as i64,
            )?
            .set_default(
                "routing.prompt_cache_affinity_enabled",
                default_prompt_cache_affinity_enabled(),
            )?
            .set_default(
                "routing.prompt_cache_affinity_ttl_secs",
                default_prompt_cache_affinity_ttl_secs() as i64,
            )?
            .set_default(
                "routing.prompt_cache_affinity_max_entries",
                default_prompt_cache_affinity_max_entries() as i64,
            )?
            .set_default(
                "routing.prompt_cache_affinity_max_extra_wait_ms",
                default_prompt_cache_affinity_max_extra_wait_ms() as i64,
            )?
            // Load from config.toml if it exists
            .add_source(File::with_name("config").required(false))
            // Override with environment variables (SIMPLEAI__KEY format)
            .add_source(
                Environment::with_prefix("SIMPLEAI")
                    .separator("__")
                    .try_parsing(true),
            )
            .build()?;

        let config: Self = config.try_deserialize().map_err(ConfigError::from)?;
        if config.routing.prompt_cache_affinity_ttl_secs == 0 {
            return Err(ConfigError::LoadError(
                "routing.prompt_cache_affinity_ttl_secs must be greater than zero".to_string(),
            ));
        }
        if config.routing.prompt_cache_affinity_max_entries == 0 {
            return Err(ConfigError::LoadError(
                "routing.prompt_cache_affinity_max_entries must be greater than zero".to_string(),
            ));
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_host() {
        assert_eq!(default_host(), "0.0.0.0");
    }

    #[test]
    fn test_default_port() {
        assert_eq!(default_port(), 8080);
    }

    #[test]
    fn test_default_ollama_base_url() {
        assert_eq!(default_ollama_base_url(), "http://localhost:11434");
    }

    #[test]
    fn test_default_ollama_model() {
        assert_eq!(default_ollama_model(), "gpt-oss:20b");
    }

    #[test]
    fn test_default_database_url() {
        assert_eq!(default_database_url(), "sqlite:./data/audit.db");
    }

    #[test]
    fn test_default_log_level() {
        assert_eq!(default_log_level(), "info");
    }

    #[test]
    fn test_default_cors_origins() {
        assert_eq!(default_cors_origins(), "*");
    }

    #[test]
    fn test_default_language_model_path() {
        assert_eq!(default_language_model_path(), "/data/lid.176.ftz");
    }

    #[test]
    fn test_oidc_audience_configuration_is_backward_compatible() {
        let mut value =
            serde_json::json!({"issuer":"https://issuer.example", "audience":"simple-ai"});
        let legacy: OidcConfig = serde_json::from_value(value.clone()).unwrap();
        assert!(legacy.additional_audiences.is_empty());
        value["additional_audiences"] = serde_json::json!(["pezzottify"]);
        let extended: OidcConfig = serde_json::from_value(value).unwrap();
        assert_eq!(extended.audience, "simple-ai");
        assert_eq!(extended.additional_audiences, vec!["pezzottify"]);
    }

    #[test]
    fn test_oidc_config_requires_issuer() {
        let config = OidcConfig {
            issuer: "".to_string(),
            audience: "test".to_string(),
            additional_audiences: vec![],
            android_client_id: None,
            role_claim_path: default_role_claim_path(),
            admin_role: default_admin_role(),
            admin_users: vec![],
        };
        assert!(config.issuer.is_empty());
    }

    #[test]
    fn test_oidc_config_with_values() {
        let config = OidcConfig {
            issuer: "https://auth.example.com".to_string(),
            audience: "my-app".to_string(),
            additional_audiences: vec![],
            android_client_id: None,
            role_claim_path: default_role_claim_path(),
            admin_role: default_admin_role(),
            admin_users: vec![],
        };
        assert_eq!(config.issuer, "https://auth.example.com");
        assert_eq!(config.audience, "my-app");
    }

    #[test]
    fn test_oidc_config_defaults() {
        assert_eq!(default_role_claim_path(), "roles");
        assert_eq!(default_admin_role(), "admin");
    }

    #[test]
    fn test_oidc_config_with_admin_users() {
        let config = OidcConfig {
            issuer: "https://auth.example.com".to_string(),
            audience: "my-app".to_string(),
            additional_audiences: vec![],
            android_client_id: None,
            role_claim_path: "realm_access.roles".to_string(),
            admin_role: "super-admin".to_string(),
            admin_users: vec!["user-1".to_string(), "user-2".to_string()],
        };
        assert_eq!(config.role_claim_path, "realm_access.roles");
        assert_eq!(config.admin_role, "super-admin");
        assert_eq!(config.admin_users.len(), 2);
    }

    #[test]
    fn test_ollama_config_defaults() {
        let config = OllamaConfig::default();
        assert_eq!(config.base_url, "http://localhost:11434");
        assert_eq!(config.model, "gpt-oss:20b");
    }

    #[test]
    fn audit_body_retention_hours_is_read_per_key_name() {
        let audit: AuditConfig = ConfigLoader::builder()
            .add_source(File::from_str(
                "[body_retention_hours]\nSanCerchino = 0\n\"batch key\" = 6\n[metadata_retention_days]\nSanCerchino = 7\n",
                config::FileFormat::Toml,
            ))
            .build()
            .unwrap()
            .try_deserialize()
            .unwrap();
        assert!(!audit.keeps_bodies(Some("SanCerchino")));
        assert!(audit.keeps_bodies(Some("batch key")));
        assert!(audit.keeps_bodies(Some("other")));
        assert!(audit.keeps_bodies(None));
        assert!(AuditConfig::default().keeps_bodies(Some("SanCerchino")));
        assert_eq!(audit.metadata_retention_days.get("sancerchino"), Some(&7));
    }

    #[test]
    fn deferred_default_wait_by_key_then_class() {
        use crate::gateway::ModelClass;
        use std::time::Duration;
        let deferred: DeferredConfig = ConfigLoader::builder()
            .add_source(File::from_str(
                "max_sync_wait_secs = 600\n[key_default_wait_secs]\nScT = 300\nGreedy = 9999\n[class_default_wait_secs]\nvision = 120\nnot_a_class = 5\n",
                config::FileFormat::Toml,
            ))
            .build()
            .unwrap()
            .try_deserialize()
            .unwrap();
        // Key names match case-insensitively and win over the class.
        assert_eq!(
            deferred.default_wait(Some("sct"), Some(ModelClass::Vision)),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            deferred.default_wait(Some("SCT"), None),
            Some(Duration::from_secs(300))
        );
        // Clamped to the sync cap.
        assert_eq!(
            deferred.default_wait(Some("greedy"), None),
            Some(Duration::from_secs(600))
        );
        assert_eq!(
            deferred.default_wait(Some("other"), Some(ModelClass::Vision)),
            Some(Duration::from_secs(120))
        );
        assert_eq!(
            deferred.default_wait(None, Some(ModelClass::Vision)),
            Some(Duration::from_secs(120))
        );
        assert_eq!(
            deferred.default_wait(Some("other"), Some(ModelClass::Fast)),
            None
        );
        assert_eq!(deferred.default_wait(None, None), None);
        assert_eq!(deferred.unknown_default_wait_classes(), vec!["not_a_class"]);
        assert_eq!(
            DeferredConfig::default().default_wait(Some("sct"), Some(ModelClass::Vision)),
            None
        );
    }

    #[test]
    fn test_database_config_defaults() {
        let config = DatabaseConfig::default();
        assert_eq!(config.url, "sqlite:./data/audit.db");
        assert_eq!(config.accounts_url, None);
    }

    #[test]
    fn test_logging_config_defaults() {
        let config = LoggingConfig::default();
        assert_eq!(config.level, "info");
    }

    #[test]
    fn test_cors_config_defaults() {
        let config = CorsConfig::default();
        assert_eq!(config.origins, "*");
    }

    #[test]
    fn test_language_config_defaults() {
        let config = LanguageConfig::default();
        assert_eq!(config.model_path, "/data/lid.176.ftz");
    }

    #[test]
    fn test_config_error_load_error() {
        let error = ConfigError::LoadError("test error".to_string());
        assert!(error.to_string().contains("Configuration error"));
    }

    #[test]
    fn test_config_error_from_config_error() {
        let config_err = ConfigCrateError::NotFound("file.toml".to_string());
        let error: ConfigError = config_err.into();
        assert!(error.to_string().contains("Configuration error"));
    }

    #[test]
    fn test_gateway_config_defaults() {
        let config = GatewayConfig::default();
        assert!(!config.enabled);
        assert_eq!(config.auth_token, "change-me-in-production");
        assert_eq!(config.runner_timeout_secs, 90);
        assert_eq!(config.wake_timeout_secs, 480);
        assert!(!config.auto_wake_enabled);
        assert!(config.idle_manager_url.is_none());
        assert!(!config.batching_enabled);
        assert_eq!(config.batch_timeout_ms, 50);
        assert_eq!(config.batch_saturation_timeout_ms, 500);
        assert_eq!(config.min_batch_size, 1);
    }

    #[test]
    fn test_routing_config_defaults() {
        let config = RoutingConfig::default();
        assert!(config.class_preferences.is_empty());
        assert!((config.queue_weight - 0.5).abs() < f64::EPSILON);
        assert!((config.latency_weight - 0.3).abs() < f64::EPSILON);
        assert!(!config.speculative_wake_enabled);
        assert!(config.speculative_wake_targets.is_empty());
    }

    #[test]
    fn test_routing_config_with_preferences() {
        let mut prefs = std::collections::HashMap::new();
        prefs.insert(
            "fast".to_string(),
            vec!["gpu-server".to_string(), "halo".to_string()],
        );
        prefs.insert(
            "big".to_string(),
            vec!["halo".to_string(), "gpu-server".to_string()],
        );

        let config = RoutingConfig {
            class_preferences: prefs.clone(),
            queue_weight: 0.4,
            latency_weight: 0.2,
            speculative_wake_enabled: true,
            speculative_wake_targets: prefs,
            ..Default::default()
        };

        assert_eq!(
            config.class_preferences.get("fast").unwrap()[0],
            "gpu-server"
        );
        assert_eq!(config.class_preferences.get("big").unwrap()[0], "halo");
        assert!(config.speculative_wake_enabled);
    }
}
