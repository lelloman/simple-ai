//! llama.cpp inference engine implementation.
//!
//! This engine manages llama-server subprocesses to provide inference capabilities.
//! Each loaded model runs in its own llama-server process for isolation.

use std::collections::{HashMap, HashSet};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

// Constants for polling intervals
const HEALTH_CHECK_INTERVAL_MS: u64 = 200;
const SERVER_STARTING_POLL_MS: u64 = 100;
const DECISION_TIMEOUT_SECS: u64 = 180;

use async_trait::async_trait;
use futures_util::stream;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use simple_ai_common::{
    format_sse_metrics, ChatCompletionRequest, ChatCompletionResponse, ChatContent, ChatMessage,
    DecisionQuestion, DecisionRequest, DecisionResponse, DecisionTiming, DecisionUsage,
    InferenceMetrics, ReasoningCapabilities, ReasoningEffort, ToolCall, ToolFunction,
    DECISION_MAX_TOKENS,
};
use simple_server::web::body::Bytes;
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore};

use super::{llama_decisions, ChatCompletionStream, EngineHealth, InferenceEngine, ModelInfo};
use crate::config::{LlamaCppEngineConfig, LlamaCppModelConfig};
use crate::error::{Error, Result};

/// State of a llama-server process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServerState {
    /// Server process is not running.
    Stopped,
    /// Server process is starting up.
    Starting,
    /// Server is ready to accept requests.
    Ready,
    /// Server is running but failing health checks.
    Unhealthy,
    /// Server is being shut down.
    ShuttingDown,
}

/// A running llama-server instance for a specific model.
struct ServerInstance {
    model_id: String,
    port: u16,
    /// Estimated VRAM usage in GB for this model.
    memory_gb: f32,
    state: RwLock<ServerState>,
    process: RwLock<Option<Child>>,
    last_used: RwLock<Instant>,
}

impl ServerInstance {
    fn new(model_id: String, port: u16, memory_gb: f32, process: Child) -> Self {
        Self {
            model_id,
            port,
            memory_gb,
            state: RwLock::new(ServerState::Starting),
            process: RwLock::new(Some(process)),
            last_used: RwLock::new(Instant::now()),
        }
    }

    async fn state(&self) -> ServerState {
        *self.state.read().await
    }

    async fn set_state(&self, state: ServerState) {
        *self.state.write().await = state;
    }

    #[cfg(unix)]
    fn signal_process_group(pid: u32, signal: nix::sys::signal::Signal) -> nix::Result<()> {
        use nix::sys::signal::kill;
        use nix::unistd::Pid;

        // The child is spawned as a process-group leader, so a negative pid
        // signals the wrapper and any descendants that stayed in its group.
        kill(Pid::from_raw(-(pid as i32)), signal)
    }

    async fn touch(&self) {
        *self.last_used.write().await = Instant::now();
    }

    /// Check if the server process is still alive.
    async fn is_process_alive(&self) -> bool {
        let mut process = self.process.write().await;
        if let Some(ref mut child) = *process {
            match child.try_wait() {
                Ok(None) => true,     // Still running
                Ok(Some(_)) => false, // Exited
                Err(_) => false,      // Error checking
            }
        } else {
            false
        }
    }

    /// Terminate the server process gracefully.
    async fn terminate(&self, timeout_secs: u64) {
        self.set_state(ServerState::ShuttingDown).await;

        let mut process_guard = self.process.write().await;
        if let Some(mut child) = process_guard.take() {
            let child_pid = child.id();

            // Try SIGTERM first on Unix
            #[cfg(unix)]
            {
                use nix::sys::signal::Signal;

                if let Some(pid) = child_pid {
                    if let Err(e) = Self::signal_process_group(pid, Signal::SIGTERM) {
                        tracing::warn!(
                            "Failed to SIGTERM llama-server process group for {} (pid {}): {}",
                            self.model_id,
                            pid,
                            e
                        );
                    }
                }
            }

            // Wait with timeout
            let wait_result =
                tokio::time::timeout(Duration::from_secs(timeout_secs), child.wait()).await;

            match wait_result {
                Ok(Ok(status)) => {
                    tracing::debug!("llama-server for {} exited with {}", self.model_id, status);
                }
                Ok(Err(e)) => {
                    tracing::warn!("Error waiting for llama-server {}: {}", self.model_id, e);
                }
                Err(_timeout) => {
                    tracing::warn!(
                        "llama-server {} didn't stop gracefully, killing",
                        self.model_id
                    );

                    #[cfg(unix)]
                    {
                        use nix::sys::signal::Signal;

                        if let Some(pid) = child_pid {
                            if let Err(e) = Self::signal_process_group(pid, Signal::SIGKILL) {
                                tracing::warn!(
                                    "Failed to SIGKILL llama-server process group for {} (pid {}): {}",
                                    self.model_id,
                                    pid,
                                    e
                                );
                            }
                        }
                    }

                    let _ = child.kill().await;
                }
            }
        }

        self.set_state(ServerState::Stopped).await;
    }
}

/// llama.cpp inference engine.
///
/// Manages llama-server subprocesses to provide inference capabilities.
/// Each loaded model runs in its own llama-server process.
pub struct LlamaCppEngine {
    revisions: super::revision::Revisions,
    config: LlamaCppEngineConfig,
    http_client: Client,
    /// Map of model_id -> running server instance
    servers: RwLock<HashMap<String, Arc<ServerInstance>>>,
    /// Semaphore to limit concurrent server starts
    startup_semaphore: Semaphore,
    /// Per-model inference limits. llama-server may accept more HTTP requests
    /// than it has slots, but queueing them internally can corrupt prompt
    /// checkpoints in some builds.
    inference_semaphores: RwLock<HashMap<String, Arc<Semaphore>>>,
    /// Cache of discovered model_id -> full file path
    model_paths: RwLock<HashMap<String, PathBuf>>,
}

impl LlamaCppEngine {
    pub fn new(config: LlamaCppEngineConfig) -> Self {
        Self {
            revisions: Default::default(),
            startup_semaphore: Semaphore::new(1), // Only one server startup at a time
            inference_semaphores: RwLock::new(HashMap::new()),
            config,
            http_client: Client::new(),
            servers: RwLock::new(HashMap::new()),
            model_paths: RwLock::new(HashMap::new()),
        }
    }

    async fn inference_semaphore(&self, model_id: &str) -> Arc<Semaphore> {
        let key = model_id.to_ascii_lowercase();
        if let Some(semaphore) = self.inference_semaphores.read().await.get(&key).cloned() {
            return semaphore;
        }

        // A model without an explicit parallel setting is treated as a
        // single-slot server even when another model on this engine supports
        // a larger batch size.
        let model_slots = self
            .model_config(model_id)
            .and_then(|model| model.parallel)
            .unwrap_or(1)
            .max(1);
        let slots = model_slots.min(self.config.batch_size.max(1)) as usize;
        let semaphore = Arc::new(Semaphore::new(slots));
        self.inference_semaphores
            .write()
            .await
            .entry(key)
            .or_insert_with(|| semaphore.clone())
            .clone()
    }

    /// Recursively discover all GGUF model files in the model directory.
    /// Returns a map of model_id -> full path, filtering out non-primary shards.
    fn discover_models(&self) -> HashMap<String, PathBuf> {
        let mut models = HashMap::new();
        let model_dir = PathBuf::from(&self.config.model_dir);

        if !model_dir.exists() {
            return models;
        }

        self.scan_directory_recursive(&model_dir, &mut models);
        models
    }

    /// Recursively scan a directory for GGUF files.
    fn scan_directory_recursive(&self, dir: &PathBuf, models: &mut HashMap<String, PathBuf>) {
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            let path = entry.path();

            if path.is_dir() {
                self.scan_directory_recursive(&path, models);
            } else if path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            {
                let filename = match path.file_name().and_then(|s| s.to_str()) {
                    Some(f) => f,
                    None => continue,
                };

                // Skip non-primary shards (e.g., -00002-of-00003.gguf)
                if Self::is_non_primary_shard(filename) {
                    continue;
                }

                // Create a nice model ID from the filename
                let model_id = Self::create_model_id(filename);
                models.insert(model_id, path);
            }
        }
    }

    /// Check if a filename is a non-primary shard (not the first part of a split model).
    fn is_non_primary_shard(filename: &str) -> bool {
        // Match patterns like -00002-of-00003.gguf, -00003-of-00005.gguf, etc.
        // Primary shards have -00001-of-XXXXX
        if let Some(pos) = filename.find("-of-") {
            // Look backwards from "-of-" to find the shard number
            let prefix = &filename[..pos];
            if let Some(dash_pos) = prefix.rfind('-') {
                let shard_num = &prefix[dash_pos + 1..];
                // If it's not "00001", it's a non-primary shard
                if shard_num.chars().all(|c| c.is_ascii_digit()) && shard_num != "00001" {
                    return true;
                }
            }
        }
        false
    }

    /// Create a nice model ID from a GGUF filename.
    fn create_model_id(filename: &str) -> String {
        let stem = filename.strip_suffix(".gguf").unwrap_or(filename);

        // Remove shard suffix like -00001-of-00002
        let clean = if let Some(pos) = stem.find("-00001-of-") {
            &stem[..pos]
        } else {
            stem
        };

        clean.to_string()
    }

    /// Get the path to a model file from the cache.
    async fn model_path(&self, model_id: &str) -> Option<PathBuf> {
        let paths = self.model_paths.read().await;
        paths.get(model_id).cloned()
    }

    /// Determine the context size to use for a model server.
    ///
    /// Prefer the model profile, then the engine-wide override, then GGUF metadata.
    fn effective_context_size(&self, model_id: &str, model_path: &Path) -> Option<u32> {
        self.model_config(model_id)
            .and_then(|profile| profile.context_size)
            .or(self.config.context_size)
            .or_else(|| Self::read_gguf_context_length(model_path))
    }

    /// Find typed settings for a discovered model ID.
    ///
    /// The config loader can normalize TOML map keys while GGUF-derived IDs
    /// preserve filename casing, so matching is intentionally case-insensitive.
    fn model_config(&self, model_id: &str) -> Option<&LlamaCppModelConfig> {
        self.config.models.get(model_id).or_else(|| {
            self.config
                .models
                .iter()
                .find(|(configured_id, _)| configured_id.eq_ignore_ascii_case(model_id))
                .map(|(_, config)| config)
        })
    }

    fn legacy_model_args(&self, model_id: &str) -> Option<&Vec<String>> {
        self.config.model_extra_args.get(model_id).or_else(|| {
            self.config
                .model_extra_args
                .iter()
                .find(|(configured_id, _)| configured_id.eq_ignore_ascii_case(model_id))
                .map(|(_, args)| args)
        })
    }

    fn supports_images(&self, model_id: &str) -> bool {
        let args: Vec<&str> = self
            .config
            .extra_args
            .iter()
            .chain(
                self.model_config(model_id)
                    .into_iter()
                    .flat_map(|config| &config.extra_args),
            )
            .chain(self.legacy_model_args(model_id).into_iter().flatten())
            .map(String::as_str)
            .collect();
        args.windows(2)
            .any(|pair| pair[0] == "--mmproj" && !pair[1].is_empty() && !pair[1].starts_with('-'))
            || args.iter().any(|arg| {
                arg.strip_prefix("--mmproj=")
                    .is_some_and(|path| !path.is_empty())
            })
    }

    fn request_max_tokens(&self, model_id: &str, request: &ChatCompletionRequest) -> Option<u32> {
        request.max_tokens.or_else(|| {
            self.model_config(model_id)
                .and_then(|config| config.default_max_tokens)
        })
    }

    fn request_reasoning_effort(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Option<ReasoningEffort> {
        request.reasoning_effort.or_else(|| {
            self.reasoning_capabilities(model_id)
                .and_then(|reasoning| reasoning.default_effort)
        })
    }

    fn request_thinking_budget_tokens(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Option<i32> {
        request.thinking_budget_tokens.or_else(|| {
            self.reasoning_capabilities(model_id)
                .and_then(|reasoning| reasoning.default_thinking_budget_tokens)
        })
    }

    fn reasoning_capabilities(&self, model_id: &str) -> Option<ReasoningCapabilities> {
        let controls = self
            .model_config(model_id)
            .and_then(|config| config.reasoning.as_ref())
            .and_then(|reasoning| reasoning.controls())?;
        if controls.supported_efforts.is_empty() && !controls.supports_thinking_budget {
            return None;
        }

        Some(ReasoningCapabilities {
            supported_efforts: controls.supported_efforts.clone(),
            supports_thinking_budget: controls.supports_thinking_budget,
            default_effort: controls
                .default_effort
                .filter(|effort| controls.supported_efforts.contains(effort)),
            default_thinking_budget_tokens: controls
                .default_thinking_budget_tokens
                .filter(|budget| controls.supports_thinking_budget && *budget >= -1),
        })
    }

    fn validate_reasoning_request(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<()> {
        if request.reasoning_effort.is_none() && request.thinking_budget_tokens.is_none() {
            return Ok(());
        }

        let capabilities = self.reasoning_capabilities(model_id).ok_or_else(|| {
            Error::InvalidRequest(format!(
                "model '{model_id}' does not support configurable reasoning"
            ))
        })?;

        if let Some(effort) = request.reasoning_effort {
            if !capabilities.supported_efforts.contains(&effort) {
                return Err(Error::InvalidRequest(format!(
                    "reasoning_effort '{effort}' is not supported by model '{model_id}'; supported values: {}",
                    capabilities
                        .supported_efforts
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }

        if let Some(budget) = request.thinking_budget_tokens {
            if !capabilities.supports_thinking_budget {
                return Err(Error::InvalidRequest(format!(
                    "model '{model_id}' does not support thinking_budget_tokens"
                )));
            }
            if budget < -1 {
                return Err(Error::InvalidRequest(
                    "thinking_budget_tokens must be -1 or greater".to_string(),
                ));
            }
        }

        Ok(())
    }

    fn chat_template_kwargs(
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Option<LlamaChatTemplateKwargs> {
        reasoning_effort.map(|effort| LlamaChatTemplateKwargs {
            enable_thinking: !matches!(effort, ReasoningEffort::None),
            reasoning_effort: (!matches!(effort, ReasoningEffort::None)).then_some(effort),
        })
    }

    /// POST JSON to a model's llama-server and decode the reply.
    async fn post_server<T: serde::de::DeserializeOwned>(
        &self,
        instance: &Arc<ServerInstance>,
        path: &str,
        body: &Value,
    ) -> Result<T> {
        let response = self
            .http_client
            .post(format!("http://127.0.0.1:{}{path}", instance.port))
            .json(body)
            .timeout(Duration::from_secs(DECISION_TIMEOUT_SECS))
            .send()
            .await;
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                if error.is_connect() {
                    tracing::warn!(
                        "Connection failed to llama-server for {}, marking unhealthy",
                        instance.model_id
                    );
                    instance.set_state(ServerState::Unhealthy).await;
                }
                return Err(Error::Communication(error.to_string()));
            }
        };
        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::InferenceFailed(format!("{status}: {body}")));
        }
        response
            .json()
            .await
            .map_err(|e| Error::InferenceFailed(e.to_string()))
    }

    /// Token IDs of the prompt for one decision, ending where the option goes.
    async fn decision_prompt(
        &self,
        instance: &Arc<ServerInstance>,
        state: &Value,
        question: &DecisionQuestion,
    ) -> Result<Vec<u32>> {
        #[derive(Deserialize)]
        struct Rendered {
            prompt: String,
        }
        #[derive(Deserialize)]
        struct Tokens {
            tokens: Vec<u32>,
        }
        let user = llama_decisions::user_message(state, question).map_err(Error::InvalidRequest)?;
        let rendered: Rendered = self
            .post_server(
                instance,
                "/apply-template",
                &serde_json::json!({
                    "messages": [
                        {"role": "system", "content": llama_decisions::SYSTEM},
                        {"role": "user", "content": user},
                    ],
                    "add_generation_prompt": true,
                    "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "off"},
                }),
            )
            .await?;
        let mut prompt: Tokens = self
            .post_server(
                instance,
                "/tokenize",
                &serde_json::json!({"content": rendered.prompt, "add_special": false, "parse_special": true}),
            )
            .await?;
        // Tokenized separately so the reply prefix never merges with the prompt.
        let reply: Tokens = self
            .post_server(
                instance,
                "/tokenize",
                &serde_json::json!({"content": llama_decisions::REPLY_PREFIX, "add_special": false}),
            )
            .await?;
        prompt.tokens.extend(reply.tokens);
        if prompt.tokens.len() > DECISION_MAX_TOKENS {
            return Err(Error::InvalidRequest(format!(
                "question '{}' with its state needs {} tokens; the limit is {DECISION_MAX_TOKENS}",
                question.id(),
                prompt.tokens.len()
            )));
        }
        Ok(prompt.tokens)
    }

    fn apply_model_config(cmd: &mut Command, model_config: &LlamaCppModelConfig) {
        if let Some(reasoning) = &model_config.reasoning {
            cmd.arg("--reasoning")
                .arg(if reasoning.enabled() { "on" } else { "off" });
        }
        if let Some(fit) = model_config.fit {
            cmd.arg("-fit").arg(if fit { "on" } else { "off" });
        }
        if let Some(parallel) = model_config.parallel {
            cmd.arg("--parallel").arg(parallel.to_string());
        }
        if let Some(mtp) = &model_config.mtp {
            cmd.arg("--spec-type")
                .arg("draft-mtp")
                .arg("--spec-draft-n-max")
                .arg(mtp.draft_tokens.to_string());
            if let Some(gpu_layers) = mtp.gpu_layers {
                cmd.arg("--spec-draft-ngl").arg(gpu_layers.to_string());
            }
        }
        for arg in &model_config.extra_args {
            cmd.arg(arg);
        }
    }

    /// Refresh the model paths cache by scanning the model directory.
    async fn refresh_model_cache(&self) {
        let discovered = self.discover_models();
        let mut paths = self.model_paths.write().await;
        *paths = discovered;
    }

    /// Allocate a port for a new server.
    async fn allocate_port(&self) -> Result<u16> {
        if let Some(base) = self.config.base_port {
            // Use sequential ports from base
            // Search range is max_servers or at least 100 to handle edge cases
            let search_range = self.config.max_servers.max(100) as u16;
            let servers = self.servers.read().await;
            let used: HashSet<u16> = servers.values().map(|s| s.port).collect();
            for offset in 0..search_range {
                let port = base.saturating_add(offset);
                if !used.contains(&port) {
                    return Ok(port);
                }
            }
            Err(Error::Internal(format!(
                "No available ports in range {}-{}",
                base,
                base.saturating_add(search_range)
            )))
        } else {
            // Use OS-assigned port
            let listener = TcpListener::bind("127.0.0.1:0").await.map_err(|e| {
                Error::Internal(format!("Failed to bind for port allocation: {}", e))
            })?;
            let port = listener
                .local_addr()
                .map_err(|e| Error::Internal(format!("Failed to get local addr: {}", e)))?
                .port();
            drop(listener);
            Ok(port)
        }
    }

    /// Wait for a server to become ready.
    async fn wait_for_ready(&self, instance: &ServerInstance) -> Result<()> {
        let timeout = Duration::from_secs(self.config.startup_timeout_secs);
        let start = Instant::now();
        let health_url = format!("http://127.0.0.1:{}/health", instance.port);

        loop {
            if start.elapsed() > timeout {
                return Err(Error::LoadFailed(format!(
                    "llama-server startup timeout for {} after {:?}",
                    instance.model_id,
                    start.elapsed()
                )));
            }

            // Check process still alive
            if !instance.is_process_alive().await {
                return Err(Error::LoadFailed(format!(
                    "llama-server process died during startup for {}",
                    instance.model_id
                )));
            }

            // Check health endpoint
            if let Ok(resp) = self.http_client.get(&health_url).send().await {
                if resp.status().is_success() {
                    instance.set_state(ServerState::Ready).await;
                    tracing::info!(
                        "llama-server ready for {} on port {} ({:?})",
                        instance.model_id,
                        instance.port,
                        start.elapsed()
                    );
                    return Ok(());
                }
            }

            tokio::time::sleep(Duration::from_millis(HEALTH_CHECK_INTERVAL_MS)).await;
        }
    }

    /// Get the memory footprint for a model in GB.
    /// Uses config override if available, otherwise estimates from file size.
    async fn get_model_memory_gb(&self, model_id: &str) -> f32 {
        // Check config override first. Like model profiles, the config loader
        // lowercases these keys while model IDs keep the filename's casing.
        let configured = self.config.model_memory_gb.get(model_id).or_else(|| {
            self.config
                .model_memory_gb
                .iter()
                .find(|(configured_id, _)| configured_id.eq_ignore_ascii_case(model_id))
                .map(|(_, memory)| memory)
        });
        if let Some(&memory) = configured {
            return memory;
        }

        // Fall back to file size estimation
        if let Some(path) = self.model_path(model_id).await {
            if let Ok(metadata) = std::fs::metadata(&path) {
                let size_gb = metadata.len() as f32 / (1024.0 * 1024.0 * 1024.0);
                // Add ~10% overhead for runtime allocations
                return size_gb * 1.1;
            }
        }

        // Default fallback if we can't determine size
        4.0
    }

    /// Calculate total VRAM currently used by loaded servers.
    async fn get_used_vram_gb(&self) -> f32 {
        let servers = self.servers.read().await;
        let mut total = 0.0;
        for instance in servers.values() {
            let state = instance.state().await;
            // Count memory for servers that are running or starting
            if state != ServerState::ShuttingDown && state != ServerState::Stopped {
                total += instance.memory_gb;
            }
        }
        total
    }

    /// Find the least recently used server to evict, excluding a specific model.
    /// If `require_cooldown` is true, only models idle longer than the configured
    /// opportunistic unload cooldown are considered.
    async fn find_lru_server(
        &self,
        exclude_model: &str,
        require_cooldown: bool,
    ) -> Option<(String, f32, Duration)> {
        let servers = self.servers.read().await;
        let mut oldest: Option<(String, f32, Instant)> = None;
        let now = Instant::now();
        let cooldown = Duration::from_secs(self.config.opportunistic_unload_cooldown_secs);

        for (model_id, instance) in servers.iter() {
            // Skip the model we're trying to load
            if model_id == exclude_model {
                continue;
            }

            // Skip servers that are not in a state we can evict
            let state = instance.state().await;
            if state == ServerState::ShuttingDown || state == ServerState::Starting {
                continue;
            }

            let last_used = *instance.last_used.read().await;
            if require_cooldown && now.duration_since(last_used) < cooldown {
                continue;
            }

            match &oldest {
                None => oldest = Some((model_id.clone(), instance.memory_gb, last_used)),
                Some((_, _, oldest_time)) if last_used < *oldest_time => {
                    oldest = Some((model_id.clone(), instance.memory_gb, last_used));
                }
                _ => {}
            }
        }

        oldest
            .map(|(model_id, memory, last_used)| (model_id, memory, now.duration_since(last_used)))
    }

    /// Evict servers to make room for a new model based on memory constraints.
    /// Uses max_vram_gb if configured, otherwise falls back to max_servers count.
    async fn ensure_capacity(&self, model_to_load: &str, required_memory_gb: f32) -> Result<()> {
        // If max_vram_gb is configured, use memory-based eviction
        if let Some(max_vram) = self.config.max_vram_gb {
            loop {
                let used_vram = self.get_used_vram_gb().await;
                let available = max_vram - used_vram;

                if available >= required_memory_gb {
                    tracing::debug!(
                        "Memory check passed: need {:.2}GB, available {:.2}GB (used {:.2}GB / max {:.2}GB)",
                        required_memory_gb,
                        available,
                        used_vram,
                        max_vram
                    );
                    return Ok(());
                }

                // Prefer opportunistic eviction of models that have cooled down.
                let mut lru = self.find_lru_server(model_to_load, true).await;
                if lru.is_none() {
                    lru = self.find_lru_server(model_to_load, false).await;
                }

                match lru {
                    Some((model_id, memory, idle_for)) => {
                        let cooldown =
                            Duration::from_secs(self.config.opportunistic_unload_cooldown_secs);
                        if idle_for >= cooldown {
                            tracing::info!(
                                "Opportunistically unloading idle model {} ({:.2}GB, idle {:.1}s) to free memory for {} ({:.2}GB needed, {:.2}GB available)",
                                model_id,
                                memory,
                                idle_for.as_secs_f64(),
                                model_to_load,
                                required_memory_gb,
                                available
                            );
                        } else {
                            tracing::info!(
                                "Force-unloading LRU model {} ({:.2}GB, idle {:.1}s) to free memory for {} ({:.2}GB needed, {:.2}GB available)",
                                model_id,
                                memory,
                                idle_for.as_secs_f64(),
                                model_to_load,
                                required_memory_gb,
                                available
                            );
                        }
                        self.unload_model(&model_id).await?;
                    }
                    None => {
                        // Distinguish between "model too large" and "no models to evict"
                        if required_memory_gb > max_vram {
                            return Err(Error::Internal(format!(
                                "Cannot load model {}: requires {:.2}GB but max_vram_gb is only {:.2}GB",
                                model_to_load,
                                required_memory_gb,
                                max_vram
                            )));
                        }
                        return Err(Error::Internal(format!(
                            "Cannot load model {}: requires {:.2}GB but only {:.2}GB available and no models to evict",
                            model_to_load,
                            required_memory_gb,
                            available
                        )));
                    }
                }
            }
        } else {
            // Fall back to count-based limiting using max_servers
            loop {
                let current_count = {
                    let servers = self.servers.read().await;
                    let mut count = 0;
                    for instance in servers.values() {
                        let state = instance.state().await;
                        if state != ServerState::ShuttingDown && state != ServerState::Stopped {
                            count += 1;
                        }
                    }
                    count
                };

                if current_count < self.config.max_servers {
                    return Ok(());
                }

                // Prefer opportunistic eviction of models that have cooled down.
                let mut lru = self.find_lru_server(model_to_load, true).await;
                if lru.is_none() {
                    lru = self.find_lru_server(model_to_load, false).await;
                }

                match lru {
                    Some((model_id, _, idle_for)) => {
                        let cooldown =
                            Duration::from_secs(self.config.opportunistic_unload_cooldown_secs);
                        if idle_for >= cooldown {
                            tracing::info!(
                                "Opportunistically unloading idle model {} after {:.1}s idle to make room (current: {}, max: {})",
                                model_id,
                                idle_for.as_secs_f64(),
                                current_count,
                                self.config.max_servers
                            );
                        } else {
                            tracing::info!(
                                "Force-unloading LRU model {} after {:.1}s idle to make room because capacity is full (current: {}, max: {})",
                                model_id,
                                idle_for.as_secs_f64(),
                                current_count,
                                self.config.max_servers
                            );
                        }
                        self.unload_model(&model_id).await?;
                    }
                    None => {
                        return Err(Error::Internal(format!(
                            "Cannot make room for model {}: at capacity ({}) with no evictable servers",
                            model_to_load,
                            self.config.max_servers
                        )));
                    }
                }
            }
        }
    }

    /// Start a llama-server process for a model.
    async fn start_server(&self, model_id: &str, memory_gb: f32) -> Result<Arc<ServerInstance>> {
        // Look up model path from cache
        let model_path = self
            .model_path(model_id)
            .await
            .ok_or_else(|| Error::ModelNotFound(format!("Model not found: {}", model_id)))?;

        if !model_path.exists() {
            return Err(Error::ModelNotFound(format!(
                "Model file not found: {}",
                model_path.display()
            )));
        }

        // Allocate port
        let port = self.allocate_port().await?;

        // Build command
        let mut cmd = Command::new(&self.config.server_binary);

        // Prepend wrapper arguments (e.g., toolbox run -c llamacpp llama-server)
        // These must come before the llama-server specific flags
        for arg in &self.config.server_args {
            cmd.arg(arg);
        }
        cmd.arg("-m")
            .arg(&model_path)
            .arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string());

        if let Some(gpu_layers) = self.config.gpu_layers {
            cmd.arg("-ngl").arg(gpu_layers.to_string());
        }

        if let Some(ctx_size) = self.effective_context_size(model_id, &model_path) {
            cmd.arg("-c").arg(ctx_size.to_string());
        }

        // Enable embedding mode for embedding models
        if Self::is_embedding_model(model_id) {
            cmd.arg("--embedding");
        }

        // Append extra llama-server arguments (e.g., --flash-attn on --no-mmap)
        for arg in &self.config.extra_args {
            cmd.arg(arg);
        }

        if let Some(model_config) = self.model_config(model_id) {
            tracing::info!("Applying typed llama.cpp model profile for {}", model_id);
            Self::apply_model_config(&mut cmd, model_config);
        } else if let Some(args) = self.legacy_model_args(model_id) {
            tracing::warn!(
                "Applying legacy model_extra_args for {}; migrate this entry to engines.llama_cpp.models",
                model_id
            );
            cmd.args(args);
        }

        // Configure process I/O
        cmd.stdin(Stdio::null()).kill_on_drop(true);

        #[cfg(unix)]
        {
            // Put wrappers such as toolbox/podman and the llama-server they
            // launch in an isolated group so unload can terminate all of them.
            cmd.process_group(0);
        }

        if self.config.log_server_output {
            // Inherit stdout/stderr for debugging
            cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        } else {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }

        // Spawn process
        self.revisions.load(model_id, &model_path).await;
        let process = cmd.spawn().map_err(|e| {
            Error::LoadFailed(format!(
                "Failed to spawn llama-server for {}: {}. Binary: {}",
                model_id, e, self.config.server_binary
            ))
        })?;

        tracing::info!(
            "Spawned llama-server for {} on port {} (pid: {:?}, memory: {:.2}GB)",
            model_id,
            port,
            process.id(),
            memory_gb
        );

        let instance = Arc::new(ServerInstance::new(
            model_id.to_string(),
            port,
            memory_gb,
            process,
        ));

        // Wait for server to be ready
        if let Err(e) = self.wait_for_ready(&instance).await {
            instance.terminate(self.config.shutdown_timeout_secs).await;
            return Err(e);
        }

        Ok(instance)
    }

    /// Get or start a server for a model.
    async fn ensure_server(&self, model_id: &str) -> Result<Arc<ServerInstance>> {
        // Check if already running and wait for starting servers
        loop {
            let servers = self.servers.read().await;
            if let Some(instance) = servers.get(model_id) {
                let state = instance.state().await;
                if state == ServerState::Ready {
                    instance.touch().await;
                    return Ok(instance.clone());
                } else if state == ServerState::Starting {
                    // Another task is starting this server, wait and retry
                    drop(servers);
                    tokio::time::sleep(Duration::from_millis(SERVER_STARTING_POLL_MS)).await;
                    continue;
                }
                // Server exists but is unhealthy/stopped, will be removed below
            }
            break;
        }

        // Need to start a new server
        // Acquire semaphore to serialize server starts
        let _permit = self
            .startup_semaphore
            .acquire()
            .await
            .map_err(|e| Error::Internal(format!("Semaphore error: {}", e)))?;

        // Double-check after acquiring semaphore
        {
            let servers = self.servers.read().await;
            if let Some(instance) = servers.get(model_id) {
                if instance.state().await == ServerState::Ready {
                    instance.touch().await;
                    return Ok(instance.clone());
                }
            }
        }

        // A failed process still occupies a slot in `servers`. Remove it before
        // capacity planning; otherwise max_servers=1 sees the same model at
        // capacity, excludes it from LRU eviction, and can never recover.
        let stale_instance = {
            let mut servers = self.servers.write().await;
            let stale = match servers.get(model_id) {
                Some(instance) => instance.state().await != ServerState::Ready,
                None => false,
            };
            if stale {
                servers.remove(model_id)
            } else {
                None
            }
        };
        if let Some(instance) = stale_instance {
            tracing::warn!(
                "Removing stale llama-server entry for {} before capacity check",
                model_id
            );
            instance.terminate(self.config.shutdown_timeout_secs).await;
        }

        // Get model memory requirement for capacity planning
        let memory_gb = self.get_model_memory_gb(model_id).await;

        // Ensure we have capacity for a new server (evict LRU if needed)
        self.ensure_capacity(model_id, memory_gb).await?;

        // Start new server
        let instance = self.start_server(model_id, memory_gb).await?;

        // Store in map
        {
            let mut servers = self.servers.write().await;
            servers.insert(model_id.to_string(), instance.clone());
        }

        Ok(instance)
    }

    /// Check if a model is an embedding model based on its name.
    fn is_embedding_model(model_id: &str) -> bool {
        model_id.to_lowercase().contains("embed")
    }

    /// Extract quantization type from filename (e.g., "model-q4_0.gguf" -> "Q4_0").
    fn extract_quantization(filename: &str) -> Option<String> {
        let patterns = [
            "q2_k", "q3_k_s", "q3_k_m", "q3_k_l", "q4_0", "q4_1", "q4_k_s", "q4_k_m", "q5_0",
            "q5_1", "q5_k_s", "q5_k_m", "q6_k", "q8_0", "f16", "f32",
        ];

        let lower = filename.to_lowercase();
        for pattern in patterns {
            if lower.contains(pattern) {
                return Some(pattern.to_uppercase());
            }
        }
        None
    }

    fn read_gguf_context_length(path: &Path) -> Option<u32> {
        match Self::read_gguf_context_length_inner(path) {
            Ok(value) => value,
            Err(e) => {
                tracing::debug!(
                    "Could not read GGUF context length from {}: {}",
                    path.display(),
                    e
                );
                None
            }
        }
    }

    fn read_gguf_context_length_inner(path: &Path) -> io::Result<Option<u32>> {
        let mut file = std::fs::File::open(path)?;

        let mut magic = [0u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Ok(None);
        }

        let _version = read_u32(&mut file)?;
        let _tensor_count = read_u64(&mut file)?;
        let metadata_count = read_u64(&mut file)?;

        for _ in 0..metadata_count {
            let key = read_gguf_string(&mut file)?;
            let value_type = read_u32(&mut file)?;

            if key.ends_with(".context_length") || key == "context_length" {
                return read_gguf_u32_value(&mut file, value_type);
            }

            skip_gguf_value(&mut file, value_type)?;
        }

        Ok(None)
    }
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_i32(reader: &mut impl Read) -> io::Result<i32> {
    let mut bytes = [0u8; 4];
    reader.read_exact(&mut bytes)?;
    Ok(i32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_i64(reader: &mut impl Read) -> io::Result<i64> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(i64::from_le_bytes(bytes))
}

fn read_gguf_string(reader: &mut impl Read) -> io::Result<String> {
    let len = read_u64(reader)? as usize;
    let mut bytes = vec![0u8; len];
    reader.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_gguf_u32_value(reader: &mut impl Read, value_type: u32) -> io::Result<Option<u32>> {
    match value_type {
        4 => Ok(Some(read_u32(reader)?)),
        5 => Ok(u32::try_from(read_i32(reader)?).ok()),
        10 => Ok(u32::try_from(read_u64(reader)?).ok()),
        11 => Ok(u32::try_from(read_i64(reader)?).ok()),
        _ => {
            skip_gguf_value(reader, value_type)?;
            Ok(None)
        }
    }
}

fn skip_gguf_value(reader: &mut impl Read, value_type: u32) -> io::Result<()> {
    match value_type {
        0 | 1 | 7 => skip_exact(reader, 1),
        2 | 3 => skip_exact(reader, 2),
        4..=6 => skip_exact(reader, 4),
        8 => {
            let len = read_u64(reader)?;
            skip_exact(reader, len)
        }
        9 => {
            let item_type = read_u32(reader)?;
            let len = read_u64(reader)?;
            for _ in 0..len {
                skip_gguf_value(reader, item_type)?;
            }
            Ok(())
        }
        10..=12 => skip_exact(reader, 8),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown GGUF metadata value type {}", value_type),
        )),
    }
}

fn skip_exact(reader: &mut impl Read, len: u64) -> io::Result<()> {
    let mut remaining = len;
    let mut buffer = [0u8; 8192];

    while remaining > 0 {
        let chunk_len = remaining.min(buffer.len() as u64) as usize;
        reader.read_exact(&mut buffer[..chunk_len])?;
        remaining -= chunk_len as u64;
    }

    Ok(())
}

fn f64_ms_to_u64(value: Option<f64>) -> Option<u64> {
    value.and_then(|ms| {
        if ms.is_finite() && ms >= 0.0 {
            Some(ms.round() as u64)
        } else {
            None
        }
    })
}

fn parse_llama_stream_usage(event: &str) -> Option<LlamaUsage> {
    let data = event
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim_start))
        .collect::<Vec<_>>()
        .join("\n");

    if data.is_empty() || data == "[DONE]" {
        return None;
    }

    let value: Value = serde_json::from_str(&data).ok()?;
    let usage = value.get("usage")?;
    serde_json::from_value(usage.clone()).ok()
}

// ============================================================================
// llama-server API types (OpenAI-compatible)
// ============================================================================

/// Request body for llama-server /v1/chat/completions endpoint.
#[derive(Debug, Serialize)]
struct LlamaChatRequest {
    model: String,
    messages: Vec<LlamaMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budget_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<LlamaChatTemplateKwargs>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<LlamaStreamOptions>,
}

#[derive(Debug, Serialize)]
struct LlamaChatTemplateKwargs {
    enable_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
}

#[derive(Debug, Serialize)]
struct LlamaStreamOptions {
    include_usage: bool,
}

#[derive(Debug, Serialize)]
struct LlamaMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<ChatContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<LlamaToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct LlamaToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: LlamaToolFunction,
}

#[derive(Debug, Serialize, Deserialize)]
struct LlamaToolFunction {
    name: String,
    arguments: LlamaToolArguments,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
enum LlamaToolArguments {
    Text(String),
    Json(Value),
}

/// Response from llama-server /v1/chat/completions endpoint.
#[derive(Debug, Deserialize)]
struct LlamaChatResponse {
    choices: Vec<LlamaChoice>,
    #[serde(default)]
    usage: Option<LlamaUsage>,
}

#[derive(Debug, Deserialize)]
struct LlamaChoice {
    message: LlamaResponseMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

/// Map llama.cpp's answer and reasoning onto the response message.
///
/// When the model produced an answer, its reasoning is returned beside it in
/// `reasoning_content`. When the answer is empty (a thinking model that spent
/// its whole budget reasoning), the reasoning is returned as the content so
/// clients do not receive an empty reply, as before.
fn split_answer_and_reasoning(
    content: Option<String>,
    reasoning: Option<String>,
) -> (Option<String>, Option<String>) {
    let content = content.filter(|text| !text.is_empty());
    let reasoning = reasoning.filter(|text| !text.is_empty());
    match content {
        Some(content) => (Some(content), reasoning),
        None => (reasoning, None),
    }
}

#[derive(Debug, Deserialize)]
struct LlamaResponseMessage {
    role: String,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<LlamaToolCall>>,
}

#[derive(Debug, Deserialize)]
struct LlamaUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    #[serde(default)]
    prompt_ms: Option<f64>,
    #[serde(default)]
    predicted_ms: Option<f64>,
    #[serde(default)]
    prompt_per_second: Option<f64>,
    #[serde(default)]
    predicted_per_second: Option<f64>,
}

/// Request body for llama-server /v1/embeddings endpoint.
#[derive(Debug, Serialize)]
struct LlamaEmbeddingRequest {
    input: Vec<String>,
}

/// Response from llama-server /v1/embeddings endpoint.
#[derive(Debug, Deserialize)]
struct LlamaEmbeddingResponse {
    data: Vec<LlamaEmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct LlamaEmbeddingData {
    embedding: Vec<f32>,
}

// ============================================================================
// InferenceEngine implementation
// ============================================================================

#[async_trait]
impl InferenceEngine for LlamaCppEngine {
    fn engine_type(&self) -> &'static str {
        "llama_cpp"
    }

    fn batch_size(&self) -> u32 {
        self.config.batch_size.max(1)
    }

    async fn health_check(&self) -> Result<EngineHealth> {
        // Check if model directory exists
        let model_dir = PathBuf::from(&self.config.model_dir);
        if !model_dir.exists() {
            return Err(Error::EngineNotAvailable(format!(
                "Model directory not found: {}",
                self.config.model_dir
            )));
        }

        // Check if server binary exists (only for absolute paths)
        // For relative paths like "toolbox", we assume it's in PATH
        let binary_path = PathBuf::from(&self.config.server_binary);
        if binary_path.is_absolute() && !binary_path.exists() {
            return Err(Error::EngineNotAvailable(format!(
                "llama-server binary not found: {}",
                self.config.server_binary
            )));
        } else if !binary_path.is_absolute() {
            tracing::debug!(
                "Using relative path binary '{}', assuming it's in PATH",
                self.config.server_binary
            );
        }

        // Collect loaded models
        let servers = self.servers.read().await;
        let mut models_loaded = Vec::new();
        for (model_id, instance) in servers.iter() {
            if instance.state().await == ServerState::Ready {
                models_loaded.push(model_id.clone());
            }
        }
        // A loaded stand-in also answers for the model it stands in for.
        for i in 0..models_loaded.len() {
            let stood_in = self
                .model_config(&models_loaded[i])
                .and_then(|config| config.stands_in_for.clone());
            if let Some(id) = stood_in.filter(|id| !models_loaded.contains(id)) {
                models_loaded.push(id);
            }
        }

        Ok(EngineHealth {
            is_healthy: true,
            version: Some("llama.cpp".to_string()),
            models_loaded,
        })
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        // Refresh the model cache
        self.refresh_model_cache().await;

        let paths = self.model_paths.read().await;
        let mut models = Vec::new();

        for (model_id, path) in paths.iter() {
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");

            let size_bytes = std::fs::metadata(path).map(|m| m.len()).ok();
            let quantization = Self::extract_quantization(filename);
            let context_length = self.effective_context_size(model_id, path);

            models.push(ModelInfo {
                revision: self.revisions.get(model_id),
                id: model_id.clone(),
                name: model_id.clone(),
                size_bytes,
                parameter_count: None,
                context_length,
                quantization,
                modified_at: None,
                reasoning: self.reasoning_capabilities(model_id),
            });
        }

        // Sort by name for consistent ordering
        models.sort_by(|a, b| a.name.cmp(&b.name));

        Ok(models)
    }

    async fn get_model(&self, model_id: &str) -> Result<Option<ModelInfo>> {
        let models = self.list_models().await?;
        Ok(models.into_iter().find(|m| m.id == model_id))
    }

    async fn serving_model(&self, model_id: &str) -> String {
        for (loaded, instance) in self.servers.read().await.iter() {
            let stands_in = self
                .model_config(loaded)
                .and_then(|config| config.stands_in_for.as_deref())
                .is_some_and(|id| id.eq_ignore_ascii_case(model_id));
            if stands_in
                && matches!(
                    instance.state().await,
                    ServerState::Ready | ServerState::Starting
                )
            {
                return loaded.clone();
            }
        }
        model_id.to_string()
    }

    async fn load_model(&self, model_id: &str) -> Result<()> {
        // This will start the server if not already running
        self.ensure_server(model_id).await?;
        tracing::info!("Model {} loaded via llama.cpp", model_id);
        Ok(())
    }

    async fn unload_model(&self, model_id: &str) -> Result<()> {
        let instance = {
            let mut servers = self.servers.write().await;
            servers.remove(model_id)
        };

        if let Some(instance) = instance {
            instance.terminate(self.config.shutdown_timeout_secs).await;
            tracing::info!("Model {} unloaded from llama.cpp", model_id);
        }

        Ok(())
    }

    async fn chat_completion(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        if request.has_images() && !self.supports_images(model_id) {
            return Err(Error::NotSupported(
                "image content is not supported by the configured llama.cpp engine".to_string(),
            ));
        }
        self.validate_reasoning_request(model_id, request)?;

        let _inference_permit = self
            .inference_semaphore(model_id)
            .await
            .acquire_owned()
            .await
            .map_err(|e| Error::Internal(format!("Inference semaphore error: {}", e)))?;

        // Ensure server is running
        let instance = self.ensure_server(model_id).await?;

        // Check server is healthy
        if instance.state().await != ServerState::Ready {
            return Err(Error::EngineNotAvailable(format!(
                "llama-server for {} is not ready",
                model_id
            )));
        }

        // Build request
        let messages: Vec<LlamaMessage> = request
            .messages
            .iter()
            .map(|m| LlamaMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                tool_calls: m.tool_calls.as_ref().map(|calls| {
                    calls
                        .iter()
                        .map(|tc| LlamaToolCall {
                            id: tc.id.clone(),
                            call_type: tc.call_type.clone(),
                            function: LlamaToolFunction {
                                name: tc.function.name.clone(),
                                arguments: LlamaToolArguments::Text(tc.function.arguments.clone()),
                            },
                        })
                        .collect()
                }),
                tool_call_id: m.tool_call_id.clone(),
            })
            .collect();

        let reasoning_effort = self.request_reasoning_effort(model_id, request);
        let llama_request = LlamaChatRequest {
            model: model_id.to_string(),
            messages,
            tools: request.tools.clone(),
            temperature: request.temperature,
            max_tokens: self.request_max_tokens(model_id, request),
            reasoning_effort,
            thinking_budget_tokens: self.request_thinking_budget_tokens(model_id, request),
            chat_template_kwargs: Self::chat_template_kwargs(reasoning_effort),
            stream: false,
            stream_options: None,
        };

        let url = format!("http://127.0.0.1:{}/v1/chat/completions", instance.port);
        let context_window = self
            .model_path(model_id)
            .await
            .as_deref()
            .and_then(|path| self.effective_context_size(model_id, path));

        tracing::debug!("Sending chat request to llama-server: {}", url);

        let inference_start = Instant::now();
        let response = self
            .http_client
            .post(&url)
            .json(&llama_request)
            .send()
            .await
            .map_err(|e| {
                // Server might have crashed
                if e.is_connect() {
                    tracing::warn!(
                        "Connection failed to llama-server for {}, marking unhealthy",
                        model_id
                    );
                    // Mark as unhealthy for next request to restart
                    let instance_clone = instance.clone();
                    tokio::spawn(async move {
                        instance_clone.set_state(ServerState::Unhealthy).await;
                    });
                }
                Error::Communication(e.to_string())
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::InferenceFailed(format!("{}: {}", status, body)));
        }

        let llama_response: LlamaChatResponse = response
            .json()
            .await
            .map_err(|e| Error::InferenceFailed(e.to_string()))?;
        let total_inference_ms = inference_start.elapsed().as_millis() as u64;

        let choice = llama_response
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| Error::InferenceFailed("No choices in response".to_string()))?;

        let tool_calls = choice.message.tool_calls.map(|calls| {
            calls
                .into_iter()
                .map(|tc| ToolCall {
                    id: tc.id,
                    call_type: tc.call_type,
                    function: ToolFunction {
                        name: tc.function.name,
                        arguments: match tc.function.arguments {
                            LlamaToolArguments::Text(value) => value,
                            LlamaToolArguments::Json(value) => value.to_string(),
                        },
                    },
                })
                .collect()
        });

        let (response_content, reasoning_content) =
            split_answer_and_reasoning(choice.message.content, choice.message.reasoning_content);

        let message = ChatMessage {
            role: choice.message.role,
            content: response_content.map(Into::into),
            tool_calls,
            tool_call_id: None,
            reasoning_content,
        };

        let mut response =
            ChatCompletionResponse::new(model_id.to_string(), message, choice.finish_reason);

        if let Some(usage) = llama_response.usage {
            response = response.with_usage(usage.prompt_tokens, usage.completion_tokens);
            let prompt_eval_ms = f64_ms_to_u64(usage.prompt_ms);
            let completion_eval_ms = f64_ms_to_u64(usage.predicted_ms);
            let mut metrics = InferenceMetrics {
                cached_prompt_tokens: None,
                resolved_model: Some(model_id.to_string()),
                engine_type: Some(self.engine_type().to_string()),
                context_window,
                prompt_tokens: Some(usage.prompt_tokens),
                completion_tokens: Some(usage.completion_tokens),
                prompt_eval_ms,
                completion_eval_ms,
                total_inference_ms: Some(total_inference_ms),
                prompt_tokens_per_sec: usage.prompt_per_second,
                completion_tokens_per_sec: usage.predicted_per_second,
            }
            .with_computed_rates();
            if metrics.prompt_tokens_per_sec.is_none() {
                metrics.prompt_tokens_per_sec = usage.prompt_per_second;
            }
            if metrics.completion_tokens_per_sec.is_none() {
                metrics.completion_tokens_per_sec = usage.predicted_per_second;
            }
            response = response.with_inference_metrics(metrics);
        } else {
            response = response.with_inference_metrics(InferenceMetrics {
                resolved_model: Some(model_id.to_string()),
                engine_type: Some(self.engine_type().to_string()),
                context_window,
                total_inference_ms: Some(total_inference_ms),
                ..Default::default()
            });
        }

        instance.touch().await;

        Ok(response)
    }

    async fn chat_completion_stream(
        &self,
        model_id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionStream> {
        if request.has_images() && !self.supports_images(model_id) {
            return Err(Error::NotSupported(
                "image content is not supported by the configured llama.cpp engine".to_string(),
            ));
        }
        self.validate_reasoning_request(model_id, request)?;

        let inference_permit = self
            .inference_semaphore(model_id)
            .await
            .acquire_owned()
            .await
            .map_err(|e| Error::Internal(format!("Inference semaphore error: {}", e)))?;

        let instance = self.ensure_server(model_id).await?;

        if instance.state().await != ServerState::Ready {
            return Err(Error::EngineNotAvailable(format!(
                "llama-server for {} is not ready",
                model_id
            )));
        }

        let messages: Vec<LlamaMessage> = request
            .messages
            .iter()
            .map(|m| LlamaMessage {
                role: m.role.clone(),
                content: m.content.clone(),
                tool_calls: m.tool_calls.as_ref().map(|calls| {
                    calls
                        .iter()
                        .map(|tc| LlamaToolCall {
                            id: tc.id.clone(),
                            call_type: tc.call_type.clone(),
                            function: LlamaToolFunction {
                                name: tc.function.name.clone(),
                                arguments: LlamaToolArguments::Text(tc.function.arguments.clone()),
                            },
                        })
                        .collect()
                }),
                tool_call_id: m.tool_call_id.clone(),
            })
            .collect();

        let reasoning_effort = self.request_reasoning_effort(model_id, request);
        let llama_request = LlamaChatRequest {
            model: model_id.to_string(),
            messages,
            tools: request.tools.clone(),
            temperature: request.temperature,
            max_tokens: self.request_max_tokens(model_id, request),
            reasoning_effort,
            thinking_budget_tokens: self.request_thinking_budget_tokens(model_id, request),
            chat_template_kwargs: Self::chat_template_kwargs(reasoning_effort),
            stream: true,
            stream_options: Some(LlamaStreamOptions {
                include_usage: true,
            }),
        };

        let url = format!("http://127.0.0.1:{}/v1/chat/completions", instance.port);
        let context_window = self
            .model_path(model_id)
            .await
            .as_deref()
            .and_then(|path| self.effective_context_size(model_id, path));

        tracing::debug!("Sending streaming chat request to llama-server: {}", url);

        let inference_start = Instant::now();
        let response = self
            .http_client
            .post(&url)
            .json(&llama_request)
            .send()
            .await
            .map_err(|e| {
                if e.is_connect() {
                    tracing::warn!(
                        "Connection failed to llama-server for {}, marking unhealthy",
                        model_id
                    );
                    let instance_clone = instance.clone();
                    tokio::spawn(async move {
                        instance_clone.set_state(ServerState::Unhealthy).await;
                    });
                }
                Error::Communication(e.to_string())
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::InferenceFailed(format!("{}: {}", status, body)));
        }

        struct StreamState {
            _inference_permit: OwnedSemaphorePermit,
            response: reqwest::Response,
            buffer: String,
            emitted_metrics: bool,
            model_id: String,
            context_window: Option<u32>,
            inference_start: Instant,
            prompt_tokens: Option<u32>,
            completion_tokens: Option<u32>,
            prompt_eval_ms: Option<u64>,
            completion_eval_ms: Option<u64>,
            prompt_tokens_per_sec: Option<f64>,
            completion_tokens_per_sec: Option<f64>,
        }

        let state = StreamState {
            _inference_permit: inference_permit,
            response,
            buffer: String::new(),
            emitted_metrics: false,
            model_id: model_id.to_string(),
            context_window,
            inference_start,
            prompt_tokens: None,
            completion_tokens: None,
            prompt_eval_ms: None,
            completion_eval_ms: None,
            prompt_tokens_per_sec: None,
            completion_tokens_per_sec: None,
        };

        let stream = stream::try_unfold(state, |mut state| async move {
            let Some(chunk) = state
                .response
                .chunk()
                .await
                .map_err(|e| Error::Communication(e.to_string()))?
            else {
                if state.emitted_metrics {
                    return Ok(None);
                }
                state.emitted_metrics = true;
                let mut metrics = InferenceMetrics {
                    resolved_model: Some(state.model_id.clone()),
                    engine_type: Some("llama_cpp".to_string()),
                    context_window: state.context_window,
                    prompt_tokens: state.prompt_tokens,
                    completion_tokens: state.completion_tokens,
                    prompt_eval_ms: state.prompt_eval_ms,
                    completion_eval_ms: state.completion_eval_ms,
                    total_inference_ms: Some(state.inference_start.elapsed().as_millis() as u64),
                    prompt_tokens_per_sec: state.prompt_tokens_per_sec,
                    completion_tokens_per_sec: state.completion_tokens_per_sec,
                    ..Default::default()
                }
                .with_computed_rates();
                if metrics.prompt_tokens_per_sec.is_none() {
                    metrics.prompt_tokens_per_sec = state.prompt_tokens_per_sec;
                }
                if metrics.completion_tokens_per_sec.is_none() {
                    metrics.completion_tokens_per_sec = state.completion_tokens_per_sec;
                }
                let payload = format_sse_metrics(&metrics)
                    .map_err(|e| Error::InferenceFailed(e.to_string()))?;
                return Ok(Some((Bytes::from(payload), state)));
            };

            if let Ok(text) = std::str::from_utf8(&chunk) {
                state.buffer.push_str(text);
                while let Some(event_end) = state.buffer.find("\n\n") {
                    let event = state.buffer[..event_end].to_string();
                    state.buffer.drain(..event_end + 2);
                    if let Some(usage) = parse_llama_stream_usage(&event) {
                        state.prompt_tokens = Some(usage.prompt_tokens);
                        state.completion_tokens = Some(usage.completion_tokens);
                        state.prompt_eval_ms = f64_ms_to_u64(usage.prompt_ms);
                        state.completion_eval_ms = f64_ms_to_u64(usage.predicted_ms);
                        state.prompt_tokens_per_sec = usage.prompt_per_second;
                        state.completion_tokens_per_sec = usage.predicted_per_second;
                    }
                }
            }

            Ok(Some((chunk, state)))
        });

        Ok(Box::pin(stream))
    }

    fn supports_decisions(&self, model_id: &str) -> bool {
        self.model_config(model_id)
            .is_some_and(|config| config.decisions)
    }

    async fn decide(&self, model_id: &str, request: &DecisionRequest) -> Result<DecisionResponse> {
        if !self.supports_decisions(model_id) {
            return Err(Error::NotSupported(format!(
                "model '{model_id}' is not configured for semantic decisions"
            )));
        }
        let start = Instant::now();
        let semaphore = self.inference_semaphore(model_id).await;
        let mut answers = Vec::with_capacity(request.questions.len());
        let mut usage = DecisionUsage {
            question_count: request.questions.len(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: None,
        };
        let mut inference = Duration::ZERO;
        for question in &request.questions {
            // One permit per question, so a long list lets chat requests in between.
            let _permit = semaphore
                .clone()
                .acquire_owned()
                .await
                .map_err(|e| Error::Internal(format!("Inference semaphore error: {}", e)))?;
            let instance = self.ensure_server(model_id).await?;
            let prompt = self
                .decision_prompt(&instance, &request.state, question)
                .await?;
            let sent = Instant::now();
            let completion: llama_decisions::Completion = self
                .post_server(
                    &instance,
                    "/completion",
                    &serde_json::json!({
                        "prompt": prompt,
                        "n_predict": 1,
                        "temperature": 0,
                        "n_probs": llama_decisions::TOP_TOKENS,
                        "post_sampling_probs": false,
                        // Questions share the state, which comes first.
                        "cache_prompt": request.questions.len() > 1,
                    }),
                )
                .await?;
            inference += sent.elapsed();
            instance.touch().await;
            let probabilities = llama_decisions::option_probabilities(question, &completion)
                .map_err(Error::InferenceFailed)?;
            answers.push(
                question
                    .answer(&probabilities)
                    .map_err(Error::InferenceFailed)?,
            );
            usage.prompt_tokens += prompt.len() as u64;
            usage.completion_tokens += 1;
            if let Some(cached) = completion.timings.cache_n {
                *usage.cached_tokens.get_or_insert(0) += cached;
            }
        }
        let revision = self
            .revisions
            .get(model_id)
            .unwrap_or_else(|| "unknown".into());
        let total = start.elapsed();
        let response = DecisionResponse {
            request_id: uuid::Uuid::new_v4().to_string(),
            model: request.model.clone(),
            revision: revision.clone(),
            answers,
            usage,
            timing: DecisionTiming {
                prepare_ms: total.saturating_sub(inference).as_secs_f64() * 1000.0,
                inference_ms: inference.as_secs_f64() * 1000.0,
                queue_ms: 0.0,
                total_ms: total.as_secs_f64() * 1000.0,
            },
            calibrated: false,
            upstream_temperature_applied: false,
        };
        response
            .validate_for(request, &revision, false)
            .map_err(Error::InferenceFailed)?;
        Ok(response)
    }

    async fn embed(&self, model_id: &str, input: &[String]) -> Result<Vec<Vec<f32>>> {
        if !Self::is_embedding_model(model_id) {
            return Err(Error::InvalidRequest(format!(
                "Model {} is not an embedding model",
                model_id
            )));
        }

        let _inference_permit = self
            .inference_semaphore(model_id)
            .await
            .acquire_owned()
            .await
            .map_err(|e| Error::Internal(format!("Inference semaphore error: {}", e)))?;

        let instance = self.ensure_server(model_id).await?;

        if instance.state().await != ServerState::Ready {
            return Err(Error::EngineNotAvailable(format!(
                "llama-server for {} is not ready",
                model_id
            )));
        }

        let url = format!("http://127.0.0.1:{}/v1/embeddings", instance.port);

        tracing::debug!("Sending embedding request to llama-server: {}", url);

        let request = LlamaEmbeddingRequest {
            input: input.to_vec(),
        };

        let response = self
            .http_client
            .post(&url)
            .json(&request)
            .send()
            .await
            .map_err(|e| {
                if e.is_connect() {
                    tracing::warn!(
                        "Connection failed to llama-server for {}, marking unhealthy",
                        model_id
                    );
                    let instance_clone = instance.clone();
                    tokio::spawn(async move {
                        instance_clone.set_state(ServerState::Unhealthy).await;
                    });
                }
                Error::Communication(e.to_string())
            })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::InferenceFailed(format!("{}: {}", status, body)));
        }

        let embed_response: LlamaEmbeddingResponse = response
            .json()
            .await
            .map_err(|e| Error::InferenceFailed(e.to_string()))?;

        let embeddings = embed_response
            .data
            .into_iter()
            .map(|d| d.embedding)
            .collect();

        instance.touch().await;

        Ok(embeddings)
    }
}

impl Drop for LlamaCppEngine {
    fn drop(&mut self) {
        // Note: We can't do async cleanup in Drop, so we rely on kill_on_drop(true)
        // set during process spawn to clean up child processes.
        tracing::debug!("LlamaCppEngine dropped, child processes will be cleaned up");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{LlamaCppMtpConfig, LlamaCppReasoningConfig, LlamaCppReasoningControls};

    fn test_config() -> LlamaCppEngineConfig {
        LlamaCppEngineConfig {
            enabled: true,
            model_dir: "/tmp/models".to_string(),
            server_binary: "/usr/bin/llama-server".to_string(),
            server_args: vec![],
            gpu_layers: Some(35),
            context_size: Some(4096),
            base_port: None,
            max_servers: 2,
            opportunistic_unload_cooldown_secs: 600,
            max_vram_gb: None,
            model_memory_gb: HashMap::new(),
            startup_timeout_secs: 120,
            shutdown_timeout_secs: 10,
            log_server_output: false,
            extra_args: vec![],
            models: HashMap::new(),
            model_extra_args: HashMap::new(),
            batch_size: 1,
        }
    }

    /// Stands in for llama-server: answers "1" and records what it was asked.
    async fn fake_llama_server() -> (u16, Arc<std::sync::Mutex<Vec<Value>>>) {
        use simple_server::web::{routing::post, Json, Router};
        let seen: Arc<std::sync::Mutex<Vec<Value>>> = Default::default();
        let log = seen.clone();
        let app = Router::new()
            .route(
                "/apply-template",
                post(|Json(body): Json<Value>| async move {
                    let user = body["messages"][1]["content"].as_str().unwrap().to_string();
                    Json(serde_json::json!({ "prompt": user }))
                }),
            )
            .route(
                "/tokenize",
                post(|Json(body): Json<Value>| async move {
                    let words = body["content"].as_str().unwrap().split(' ').count();
                    Json(serde_json::json!({"tokens": vec![7; words]}))
                }),
            )
            .route(
                "/completion",
                post(move |Json(body): Json<Value>| {
                    log.lock().unwrap().push(body);
                    async {
                        Json(serde_json::json!({"timings": {"cache_n": 3},
                            "completion_probabilities": [{"top_logprobs": [
                                {"id": 16, "token": "1", "logprob": -0.1},
                                {"id": 15, "token": "0", "logprob": -2.5}]}]}))
                    }
                }),
            );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap()
        });
        (port, seen)
    }

    #[tokio::test]
    async fn decisions_read_option_probabilities_without_generating_text() {
        let (port, seen) = fake_llama_server().await;
        let mut config = test_config();
        config.models.insert(
            "qwen4".into(),
            LlamaCppModelConfig {
                decisions: true,
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        assert!(engine.supports_decisions("Qwen4") && !engine.supports_decisions("other"));
        let child = Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        let instance = Arc::new(ServerInstance::new("Qwen4".into(), port, 1.0, child));
        instance.set_state(ServerState::Ready).await;
        engine
            .servers
            .write()
            .await
            .insert("Qwen4".into(), instance);

        let mut request: DecisionRequest = serde_json::from_value(serde_json::json!({
            "model": "Qwen4", "state": "Refund me",
            "questions": [
                {"id": "refund", "type": "boolean", "instruction": "Refund?"},
                {"id": "team", "type": "choice", "instruction": "Team?", "options": [
                    {"id": "tech", "description": "Bugs"}, {"id": "billing", "description": "Money"}]}
            ]
        }))
        .unwrap();
        let response = engine.decide("Qwen4", &request).await.unwrap();
        let json = serde_json::to_value(&response).unwrap();
        assert_eq!(json["answers"][0]["value"], true);
        assert_eq!(json["answers"][1]["selected"], "billing");
        assert_eq!(json["usage"]["completion_tokens"], 2);
        assert_eq!(json["usage"]["cached_tokens"], 6);
        {
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[0]["n_predict"], 1);
            assert_eq!(seen[0]["cache_prompt"], true);
        }

        request.state = Value::String("word ".repeat(DECISION_MAX_TOKENS));
        assert!(matches!(
            engine.decide("Qwen4", &request).await,
            Err(Error::InvalidRequest(_))
        ));
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert!(matches!(
            engine.decide("other", &request).await,
            Err(Error::NotSupported(_))
        ));
    }

    #[test]
    fn test_model_context_overrides_engine_context() {
        let mut config = test_config();
        config.models.insert(
            "glm-4.5v".into(),
            LlamaCppModelConfig {
                context_size: Some(8192),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        let path = Path::new("/unused.gguf");
        assert_eq!(engine.effective_context_size("GLM-4.5V", path), Some(8192));
        assert_eq!(engine.effective_context_size("other", path), Some(4096));
    }

    #[test]
    fn test_vision_requires_projector_for_selected_model() {
        let mut config = test_config();
        config.models.insert(
            "vision".to_string(),
            LlamaCppModelConfig {
                extra_args: vec!["--mmproj".into(), "/tmp/projector.gguf".into()],
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        assert!(engine.supports_images("VISION"));
        assert!(!engine.supports_images("text-only"));
    }

    #[test]
    fn test_llama_message_preserves_image_content() {
        let content = serde_json::json!([
            {"type": "text", "text": "Describe this image"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}
        ]);
        let message = LlamaMessage {
            role: "user".into(),
            content: Some(serde_json::from_value(content.clone()).unwrap()),
            tool_calls: None,
            tool_call_id: None,
        };
        assert_eq!(serde_json::to_value(message).unwrap()["content"], content);
    }

    #[test]
    fn test_engine_type() {
        let engine = LlamaCppEngine::new(test_config());
        assert_eq!(engine.engine_type(), "llama_cpp");
    }

    #[tokio::test]
    async fn test_inference_slots_match_model_parallelism() {
        let mut config = test_config();
        config.batch_size = 4;
        config.models.insert(
            "gemma".to_string(),
            LlamaCppModelConfig {
                parallel: Some(3),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        let semaphore = engine.inference_semaphore("GEMMA").await;

        assert_eq!(engine.batch_size(), 4);
        assert_eq!(semaphore.available_permits(), 3);
    }

    #[tokio::test]
    async fn test_inference_slots_are_capped_by_batch_size() {
        let mut config = test_config();
        config.batch_size = 2;
        config.models.insert(
            "gemma".to_string(),
            LlamaCppModelConfig {
                parallel: Some(4),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        let semaphore = engine.inference_semaphore("gemma").await;

        assert_eq!(engine.batch_size(), 2);
        assert_eq!(semaphore.available_permits(), 2);
    }

    #[tokio::test]
    async fn test_model_without_parallelism_uses_one_slot() {
        let mut config = test_config();
        config.batch_size = 4;
        let engine = LlamaCppEngine::new(config);
        let semaphore = engine.inference_semaphore("unconfigured-model").await;

        assert_eq!(semaphore.available_permits(), 1);
    }

    #[tokio::test]
    async fn a_loaded_stand_in_answers_for_the_other_model_until_it_stops() {
        let mut config = test_config();
        let dir = tempfile::tempdir().unwrap();
        config.model_dir = dir.path().to_string_lossy().into_owned();
        config.server_binary = "llama-server".into();
        config.models.insert(
            "variant".into(),
            LlamaCppModelConfig {
                stands_in_for: Some("Main".into()),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        assert_eq!(engine.serving_model("Main").await, "Main");

        let child = Command::new("true").spawn().unwrap();
        let instance = Arc::new(ServerInstance::new("variant".into(), 12345, 4.0, child));
        instance.set_state(ServerState::Ready).await;
        engine
            .servers
            .write()
            .await
            .insert("variant".into(), instance.clone());
        assert_eq!(engine.serving_model("Main").await, "variant");
        assert_eq!(engine.serving_model("variant").await, "variant");
        assert_eq!(engine.serving_model("other").await, "other");
        assert_eq!(
            engine.health_check().await.unwrap().models_loaded,
            ["variant", "Main"]
        );

        // A crashed stand-in is not brought back by a request for the main model.
        instance.set_state(ServerState::Unhealthy).await;
        assert_eq!(engine.serving_model("Main").await, "Main");
        assert!(engine
            .health_check()
            .await
            .unwrap()
            .models_loaded
            .is_empty());
    }

    #[tokio::test]
    async fn test_stale_same_model_is_removed_before_capacity_check() {
        let mut config = test_config();
        config.max_servers = 1;
        config.shutdown_timeout_secs = 0;
        let engine = LlamaCppEngine::new(config);

        let child = Command::new("true").spawn().unwrap();
        let stale = Arc::new(ServerInstance::new(
            "stale-model".to_string(),
            12345,
            4.0,
            child,
        ));
        stale.set_state(ServerState::Unhealthy).await;
        engine
            .servers
            .write()
            .await
            .insert("stale-model".to_string(), stale);

        let error = match engine.ensure_server("stale-model").await {
            Ok(_) => panic!("stale model unexpectedly started"),
            Err(error) => error,
        };

        assert!(matches!(error, Error::ModelNotFound(_)));
        assert!(!engine.servers.read().await.contains_key("stale-model"));
    }

    #[test]
    fn test_model_profile_defaults_are_case_insensitive_and_request_overrides_win() {
        let mut config = test_config();
        config.models.insert(
            "qwen3.8-27b-ud-q4_k_xl".to_string(),
            LlamaCppModelConfig {
                default_max_tokens: Some(4096),
                reasoning: Some(LlamaCppReasoningConfig::Controls(
                    LlamaCppReasoningControls {
                        enabled: true,
                        supported_efforts: vec![
                            ReasoningEffort::None,
                            ReasoningEffort::Medium,
                            ReasoningEffort::Xhigh,
                        ],
                        default_effort: Some(ReasoningEffort::Medium),
                        supports_thinking_budget: true,
                        default_thinking_budget_tokens: Some(2048),
                    },
                )),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        let request = ChatCompletionRequest {
            response_format: None,
            messages: Vec::new(),
            tools: None,
            model: None,
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            stream: Some(true),
            prompt_cache_key: None,
        };

        assert_eq!(
            engine.request_max_tokens("Qwen3.8-27B-UD-Q4_K_XL", &request),
            Some(4096)
        );
        assert_eq!(
            engine.request_reasoning_effort("Qwen3.8-27B-UD-Q4_K_XL", &request),
            Some(ReasoningEffort::Medium)
        );
        assert_eq!(
            engine.request_thinking_budget_tokens("Qwen3.8-27B-UD-Q4_K_XL", &request),
            Some(2048)
        );

        let request_override = ChatCompletionRequest {
            max_tokens: Some(128),
            reasoning_effort: Some(ReasoningEffort::High),
            thinking_budget_tokens: Some(512),
            ..request
        };
        assert_eq!(
            engine.request_max_tokens("Qwen3.8-27B-UD-Q4_K_XL", &request_override),
            Some(128)
        );
        assert_eq!(
            engine.request_reasoning_effort("Qwen3.8-27B-UD-Q4_K_XL", &request_override),
            Some(ReasoningEffort::High)
        );
        assert_eq!(
            engine.request_thinking_budget_tokens("Qwen3.8-27B-UD-Q4_K_XL", &request_override),
            Some(512)
        );
    }

    #[test]
    fn test_split_answer_and_reasoning() {
        assert_eq!(
            split_answer_and_reasoning(Some("42".into()), Some("thinking".into())),
            (Some("42".to_string()), Some("thinking".to_string()))
        );
        assert_eq!(
            split_answer_and_reasoning(Some("42".into()), Some(String::new())),
            (Some("42".to_string()), None)
        );
        assert_eq!(
            split_answer_and_reasoning(Some(String::new()), Some("thinking".into())),
            (Some("thinking".to_string()), None)
        );
        assert_eq!(split_answer_and_reasoning(None, None), (None, None));
    }

    #[test]
    fn test_llama_request_serializes_reasoning_controls_for_the_chat_template() {
        let effort = Some(ReasoningEffort::High);
        let request = LlamaChatRequest {
            model: "qwen3.8-27b".to_string(),
            messages: Vec::new(),
            tools: None,
            temperature: None,
            max_tokens: Some(4096),
            reasoning_effort: effort,
            thinking_budget_tokens: Some(1024),
            chat_template_kwargs: LlamaCppEngine::chat_template_kwargs(effort),
            stream: true,
            stream_options: None,
        };

        let value = serde_json::to_value(request).unwrap();
        assert_eq!(value["reasoning_effort"], "high");
        assert_eq!(value["thinking_budget_tokens"], 1024);
        assert_eq!(value["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(value["chat_template_kwargs"]["reasoning_effort"], "high");

        let disabled = LlamaCppEngine::chat_template_kwargs(Some(ReasoningEffort::None));
        let disabled = serde_json::to_value(disabled).unwrap();
        assert_eq!(disabled["enable_thinking"], false);
        assert!(disabled.get("reasoning_effort").is_none());
    }

    #[test]
    fn test_reasoning_controls_are_validated_per_model() {
        let mut config = test_config();
        config.models.insert(
            "qwen3.8".to_string(),
            LlamaCppModelConfig {
                reasoning: Some(LlamaCppReasoningConfig::Controls(
                    LlamaCppReasoningControls {
                        enabled: true,
                        supported_efforts: vec![
                            ReasoningEffort::None,
                            ReasoningEffort::Medium,
                            ReasoningEffort::Xhigh,
                        ],
                        default_effort: Some(ReasoningEffort::Xhigh),
                        supports_thinking_budget: true,
                        default_thinking_budget_tokens: None,
                    },
                )),
                ..Default::default()
            },
        );
        let engine = LlamaCppEngine::new(config);
        let base_request = ChatCompletionRequest {
            response_format: None,
            messages: Vec::new(),
            tools: None,
            model: Some("qwen3.8".to_string()),
            temperature: None,
            max_tokens: None,
            reasoning_effort: Some(ReasoningEffort::Medium),
            thinking_budget_tokens: Some(1024),
            stream: None,
            prompt_cache_key: None,
        };

        assert!(engine
            .validate_reasoning_request("qwen3.8", &base_request)
            .is_ok());

        let bad_effort = ChatCompletionRequest {
            reasoning_effort: Some(ReasoningEffort::High),
            ..base_request.clone()
        };
        let error = engine
            .validate_reasoning_request("qwen3.8", &bad_effort)
            .unwrap_err()
            .to_string();
        assert!(error.contains("supported values: none, medium, xhigh"));

        let error = engine
            .validate_reasoning_request("ordinary-model", &base_request)
            .unwrap_err()
            .to_string();
        assert!(error.contains("does not support configurable reasoning"));
    }

    #[test]
    fn test_model_profile_builds_llama_server_arguments() {
        let profile = LlamaCppModelConfig {
            decisions: false,
            stands_in_for: None,
            context_size: None,
            reasoning: Some(LlamaCppReasoningConfig::Controls(
                LlamaCppReasoningControls {
                    enabled: true,
                    supported_efforts: vec![],
                    default_effort: None,
                    supports_thinking_budget: false,
                    default_thinking_budget_tokens: None,
                },
            )),
            fit: Some(false),
            parallel: Some(1),
            default_max_tokens: Some(4096),
            mtp: Some(LlamaCppMtpConfig {
                draft_tokens: 3,
                gpu_layers: Some(999),
            }),
            extra_args: vec!["--reasoning-preserve".to_string()],
        };
        let mut command = Command::new("llama-server");
        LlamaCppEngine::apply_model_config(&mut command, &profile);
        let args = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>();

        assert_eq!(
            args,
            vec![
                "--reasoning",
                "on",
                "-fit",
                "off",
                "--parallel",
                "1",
                "--spec-type",
                "draft-mtp",
                "--spec-draft-n-max",
                "3",
                "--spec-draft-ngl",
                "999",
                "--reasoning-preserve",
            ]
        );
    }

    #[test]
    fn test_legacy_model_args_are_case_insensitive() {
        let mut config = test_config();
        config.model_extra_args.insert(
            "qwen3.8-27b-ud-q4_k_xl".to_string(),
            vec!["--reasoning".to_string(), "on".to_string()],
        );
        let engine = LlamaCppEngine::new(config);

        assert_eq!(
            engine.legacy_model_args("Qwen3.8-27B-UD-Q4_K_XL"),
            Some(&vec!["--reasoning".to_string(), "on".to_string()])
        );
    }

    #[test]
    fn test_read_gguf_context_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        let mut bytes = Vec::new();

        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes()); // version
        bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor count
        bytes.extend_from_slice(&2u64.to_le_bytes()); // metadata count

        write_gguf_string(&mut bytes, "general.name");
        bytes.extend_from_slice(&8u32.to_le_bytes()); // string
        write_gguf_string(&mut bytes, "test-model");

        write_gguf_string(&mut bytes, "llama.context_length");
        bytes.extend_from_slice(&4u32.to_le_bytes()); // uint32
        bytes.extend_from_slice(&32768u32.to_le_bytes());

        std::fs::write(&path, bytes).unwrap();

        assert_eq!(LlamaCppEngine::read_gguf_context_length(&path), Some(32768));
    }

    fn write_gguf_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    #[test]
    fn test_is_non_primary_shard() {
        // Primary shards should return false
        assert!(!LlamaCppEngine::is_non_primary_shard(
            "model-00001-of-00002.gguf"
        ));
        assert!(!LlamaCppEngine::is_non_primary_shard(
            "gpt-oss-120b-Q4_K_M-00001-of-00002.gguf"
        ));

        // Non-primary shards should return true
        assert!(LlamaCppEngine::is_non_primary_shard(
            "model-00002-of-00002.gguf"
        ));
        assert!(LlamaCppEngine::is_non_primary_shard(
            "model-00003-of-00005.gguf"
        ));
        assert!(LlamaCppEngine::is_non_primary_shard(
            "gpt-oss-120b-Q4_K_M-00002-of-00002.gguf"
        ));

        // Non-sharded models should return false
        assert!(!LlamaCppEngine::is_non_primary_shard("model.gguf"));
        assert!(!LlamaCppEngine::is_non_primary_shard("llama-7b-q4_0.gguf"));
    }

    #[test]
    fn test_create_model_id() {
        // Non-sharded models
        assert_eq!(
            LlamaCppEngine::create_model_id("llama-7b-q4_0.gguf"),
            "llama-7b-q4_0"
        );
        assert_eq!(
            LlamaCppEngine::create_model_id("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"),
            "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M"
        );

        // Sharded models - should strip shard suffix
        assert_eq!(
            LlamaCppEngine::create_model_id("gpt-oss-120b-Q4_K_M-00001-of-00002.gguf"),
            "gpt-oss-120b-Q4_K_M"
        );
    }

    #[test]
    fn test_extract_quantization() {
        assert_eq!(
            LlamaCppEngine::extract_quantization("llama-7b-q4_0.gguf"),
            Some("Q4_0".to_string())
        );
        assert_eq!(
            LlamaCppEngine::extract_quantization("model-Q8_0.gguf"),
            Some("Q8_0".to_string())
        );
        assert_eq!(
            LlamaCppEngine::extract_quantization("model-q4_k_m.gguf"),
            Some("Q4_K_M".to_string())
        );
        assert_eq!(
            LlamaCppEngine::extract_quantization("model-f16.gguf"),
            Some("F16".to_string())
        );
        assert_eq!(LlamaCppEngine::extract_quantization("model.gguf"), None);
    }

    #[test]
    fn test_server_state_values() {
        // Verify all server states are distinct
        assert_ne!(ServerState::Stopped, ServerState::Starting);
        assert_ne!(ServerState::Starting, ServerState::Ready);
        assert_ne!(ServerState::Ready, ServerState::Unhealthy);
        assert_ne!(ServerState::Unhealthy, ServerState::ShuttingDown);
    }

    #[tokio::test]
    async fn test_port_allocation_with_base_port() {
        let mut config = test_config();
        config.base_port = Some(9000);
        let engine = LlamaCppEngine::new(config);

        let port = engine.allocate_port().await.unwrap();
        assert_eq!(port, 9000);
    }

    #[tokio::test]
    async fn test_port_allocation_dynamic() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        let port = engine.allocate_port().await.unwrap();
        assert!(port > 0);
    }

    #[tokio::test]
    async fn test_health_check_missing_model_dir() {
        let mut config = test_config();
        config.model_dir = "/nonexistent/path".to_string();
        let engine = LlamaCppEngine::new(config);

        let result = engine.health_check().await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_list_models_missing_dir() {
        let mut config = test_config();
        config.model_dir = "/nonexistent/path".to_string();
        let engine = LlamaCppEngine::new(config);

        let models = engine.list_models().await.unwrap();
        assert!(models.is_empty());
    }

    #[tokio::test]
    async fn test_get_model_not_found() {
        let mut config = test_config();
        config.model_dir = "/nonexistent/path".to_string();
        let engine = LlamaCppEngine::new(config);

        let model = engine.get_model("nonexistent").await.unwrap();
        assert!(model.is_none());
    }

    #[tokio::test]
    async fn test_load_model_file_not_found() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        let result = engine.load_model("nonexistent-model").await;
        assert!(result.is_err());
        match result {
            Err(Error::ModelNotFound(msg)) => {
                assert!(msg.contains("nonexistent-model"));
            }
            _ => panic!("Expected ModelNotFound error"),
        }
    }

    #[tokio::test]
    async fn test_unload_model_not_loaded() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        // Unloading a model that was never loaded should succeed (no-op)
        let result = engine.unload_model("never-loaded").await;
        assert!(result.is_ok());
    }

    #[test]
    fn test_extract_quantization_various_formats() {
        // Test additional quantization patterns
        assert_eq!(
            LlamaCppEngine::extract_quantization("model-Q2_K.gguf"),
            Some("Q2_K".to_string())
        );
        assert_eq!(
            LlamaCppEngine::extract_quantization("llama-Q5_K_S-instruct.gguf"),
            Some("Q5_K_S".to_string())
        );
        assert_eq!(
            LlamaCppEngine::extract_quantization("MODEL-F32.GGUF"),
            Some("F32".to_string())
        );
        // Edge case: no quantization in name
        assert_eq!(
            LlamaCppEngine::extract_quantization("plain-model.gguf"),
            None
        );
    }

    #[tokio::test]
    async fn test_port_allocation_starts_at_base() {
        let mut config = test_config();
        config.base_port = Some(10000);
        let engine = LlamaCppEngine::new(config);

        // First allocation should get base port
        let port1 = engine.allocate_port().await.unwrap();
        assert_eq!(port1, 10000);
    }

    #[tokio::test]
    async fn test_get_model_memory_gb_from_config() {
        let mut config = test_config();
        config.model_memory_gb.insert("test-model".to_string(), 8.5);
        let engine = LlamaCppEngine::new(config);

        let memory = engine.get_model_memory_gb("test-model").await;
        assert!((memory - 8.5).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_get_model_memory_gb_ignores_case_of_loaded_keys() {
        let mut config = test_config();
        // The config loader lowercases map keys; model IDs keep filename casing.
        config
            .model_memory_gb
            .insert("qwen4-35b-a3b-ud-iq4_xs".to_string(), 22.0);
        let engine = LlamaCppEngine::new(config);

        let memory = engine.get_model_memory_gb("Qwen4-35B-A3B-UD-IQ4_XS").await;
        assert!((memory - 22.0).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_get_model_memory_gb_fallback() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        // Model not in config and file doesn't exist, should return default 4.0
        let memory = engine.get_model_memory_gb("nonexistent").await;
        assert!((memory - 4.0).abs() < 0.01);
    }

    #[test]
    fn test_is_embedding_model() {
        assert!(LlamaCppEngine::is_embedding_model(
            "Qwen3-Embedding-8B-Q4_K_M"
        ));
        assert!(LlamaCppEngine::is_embedding_model("qwen3-embedding-0.6b"));
        assert!(LlamaCppEngine::is_embedding_model("nomic-embed-text"));
        assert!(LlamaCppEngine::is_embedding_model("mxbai-embed-large"));
        assert!(!LlamaCppEngine::is_embedding_model("qwen3-4b"));
        assert!(!LlamaCppEngine::is_embedding_model("gpt-oss-120b-Q4_K_M"));
        assert!(!LlamaCppEngine::is_embedding_model("Qwen3-Coder-30B"));
    }

    #[tokio::test]
    async fn test_get_used_vram_empty() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        let used = engine.get_used_vram_gb().await;
        assert!((used - 0.0).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_find_lru_server_empty() {
        let config = test_config();
        let engine = LlamaCppEngine::new(config);

        let lru = engine.find_lru_server("any-model", false).await;
        assert!(lru.is_none());
    }

    #[tokio::test]
    async fn test_ensure_capacity_with_vram_limit_empty() {
        let mut config = test_config();
        config.max_vram_gb = Some(24.0);
        let engine = LlamaCppEngine::new(config);

        // Should succeed when no models loaded and within limit
        let result = engine.ensure_capacity("new-model", 8.0).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_ensure_capacity_model_too_large() {
        let mut config = test_config();
        config.max_vram_gb = Some(8.0);
        let engine = LlamaCppEngine::new(config);

        // Model requires more than max_vram_gb allows
        let result = engine.ensure_capacity("huge-model", 12.0).await;
        assert!(result.is_err());

        // Check error message mentions the size issue
        if let Err(Error::Internal(msg)) = result {
            assert!(msg.contains("max_vram_gb is only"));
        } else {
            panic!("Expected Internal error");
        }
    }

    #[tokio::test]
    async fn test_ensure_capacity_count_based_empty() {
        let mut config = test_config();
        config.max_servers = 2;
        config.max_vram_gb = None; // Use count-based
        let engine = LlamaCppEngine::new(config);

        // Should succeed when no models loaded
        let result = engine.ensure_capacity("new-model", 8.0).await;
        assert!(result.is_ok());
    }
}
