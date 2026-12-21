//! Checkpoints served by on-demand systemd user services running Halogen or
//! Gufo: one at a time, all on the same loopback URL, each with its own unit.
//! A variant is only started by a request naming it; while its unit runs it
//! also answers for the main model (and so for aliases of it, such as
//! code:smart), until something stops it. GPU ownership and in-flight stream
//! leases belong to EngineRegistry.
use super::{ChatCompletionStream, EngineHealth, InferenceEngine, ModelInfo};
use crate::{
    config::{HalogenEngineConfig, ManagedServerApi},
    error::{Error, Result},
};
use async_trait::async_trait;
use futures_util::stream;
use serde_json::{json, Value};
use simple_ai_common::{
    format_sse_metrics, ChatCompletionRequest, ChatCompletionResponse, InferenceMetrics,
    ReasoningCapabilities, ReasoningEffort,
};
use simple_server::web::body::Bytes;
use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use tokio::{process::Command, sync::Mutex};

/// One servable checkpoint: the main model or one of `variants`.
struct Checkpoint {
    model_id: String,
    service: String,
    display_name: Option<String>,
    model_path: Option<String>,
}

pub struct HalogenEngine {
    revisions: super::revision::Revisions,
    config: HalogenEngineConfig,
    checkpoints: Vec<Checkpoint>,
    client: reqwest::Client,
    lifecycle: Mutex<()>,
    expected_running: AtomicBool,
}

impl HalogenEngine {
    pub fn new(config: HalogenEngineConfig) -> Result<Self> {
        let url = reqwest::Url::parse(&config.base_url)
            .map_err(|e| Error::Internal(format!("invalid Halogen URL: {e}")))?;
        if url.scheme() != "http"
            || !matches!(url.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))
        {
            return Err(Error::Internal(
                "Halogen's unauthenticated API must bind to loopback".into(),
            ));
        }
        let checkpoints: Vec<Checkpoint> = std::iter::once(Checkpoint {
            model_id: config.model_id.clone(),
            service: config.service.clone(),
            display_name: config.display_name.clone(),
            model_path: config.model_path.clone(),
        })
        .chain(config.variants.iter().map(|v| Checkpoint {
            model_id: v.model_id.clone(),
            service: v.service.clone(),
            display_name: v.display_name.clone(),
            model_path: v.model_path.clone(),
        }))
        .collect();
        let bad_unit = |s: &str| s.starts_with('-') || !s.ends_with(".service") || s.contains('/');
        let duplicate = checkpoints.iter().enumerate().any(|(i, a)| {
            checkpoints[..i]
                .iter()
                .any(|b| a.model_id.eq_ignore_ascii_case(&b.model_id) || a.service == b.service)
        });
        if checkpoints
            .iter()
            .any(|c| bad_unit(&c.service) || c.model_id.is_empty())
            || duplicate
            || config.served_model.is_empty()
            || config.batch_size == 0
            || config.context_length == 0
        {
            return Err(Error::Internal(
                "invalid Halogen service/model configuration".into(),
            ));
        }
        Ok(Self {
            revisions: Default::default(),
            config,
            checkpoints,
            client: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .build()
                .map_err(|e| Error::Internal(e.to_string()))?,
            lifecycle: Mutex::new(()),
            expected_running: AtomicBool::new(false),
        })
    }

    fn check_model(&self, id: &str) -> Result<&Checkpoint> {
        self.checkpoints
            .iter()
            .find(|c| c.model_id == id)
            .ok_or_else(|| Error::ModelNotFound(id.into()))
    }

    /// The variant whose unit is running or starting, if any.
    async fn running_variant(&self) -> Option<&Checkpoint> {
        for variant in self.checkpoints.iter().skip(1) {
            if matches!(
                self.unit_state(&variant.service).await.as_str(),
                "active" | "activating" | "reloading"
            ) {
                return Some(variant);
            }
        }
        None
    }

    /// The checkpoint that serves `id`: a running variant stands in for the
    /// main model.
    async fn resolve(&self, id: &str) -> Result<&Checkpoint> {
        let checkpoint = self.check_model(id)?;
        if std::ptr::eq(checkpoint, &self.checkpoints[0]) {
            if let Some(variant) = self.running_variant().await {
                return Ok(variant);
            }
        }
        Ok(checkpoint)
    }

    /// Whether `checkpoint` is up and answering. With variants the URL and
    /// served name are shared, so its own unit must be the active one.
    async fn ready(&self, checkpoint: &Checkpoint) -> bool {
        if self.checkpoints.len() > 1 && self.unit_state(&checkpoint.service).await != "active" {
            return false;
        }
        let check = async {
            let health = self
                .client
                .get(format!(
                    "{}/health",
                    self.config.base_url.trim_end_matches('/')
                ))
                .send()
                .await
                .ok()?
                .error_for_status()
                .ok()?;
            drop(health);
            let body: Value = self
                .client
                .get(format!(
                    "{}/v1/models",
                    self.config.base_url.trim_end_matches('/')
                ))
                .send()
                .await
                .ok()?
                .error_for_status()
                .ok()?
                .json()
                .await
                .ok()?;
            Some(
                body["data"]
                    .as_array()?
                    .iter()
                    .any(|m| m["id"].as_str() == Some(&self.config.served_model)),
            )
        };
        matches!(
            tokio::time::timeout(Duration::from_secs(3), check).await,
            Ok(Some(true))
        )
    }

    async fn start_unit(&self, service: &str) -> Result<()> {
        // A failed unit keeps its failed state until reset; clear it first.
        let _ = Command::new("systemctl")
            .args(["--user", "reset-failed", "--", service])
            .kill_on_drop(true)
            .output()
            .await;
        self.control(service, "start", self.config.startup_timeout_secs)
            .await
    }

    /// `systemctl is-active` state: active, activating, deactivating,
    /// inactive, failed, or empty when systemctl can't be run.
    async fn unit_state(&self, service: &str) -> String {
        let output = tokio::time::timeout(
            Duration::from_secs(5),
            Command::new("systemctl")
                .args(["--user", "is-active", "--", service])
                .kill_on_drop(true)
                .output(),
        )
        .await;
        match output {
            Ok(Ok(output)) => String::from_utf8_lossy(&output.stdout).trim().to_owned(),
            _ => String::new(),
        }
    }

    async fn control(&self, service: &str, action: &str, timeout: u64) -> Result<()> {
        let output = tokio::time::timeout(
            Duration::from_secs(timeout),
            Command::new("systemctl")
                .args(["--user", action, "--", service])
                .kill_on_drop(true)
                .output(),
        )
        .await
        .map_err(|_| Error::LoadFailed(format!("Halogen {action} timed out")))?
        .map_err(|e| Error::LoadFailed(format!("Halogen {action}: {e}")))?;
        if !output.status.success() {
            return Err(Error::LoadFailed(format!(
                "Halogen {action}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        Ok(())
    }

    /// Starts the checkpoint serving `id` (see `resolve`), stopping any other,
    /// and returns it once it answers.
    async fn load(&self, id: &str) -> Result<&Checkpoint> {
        let _guard = self.lifecycle.lock().await;
        let checkpoint = self.resolve(id).await?;
        let service = checkpoint.service.as_str();
        if self.ready(checkpoint).await {
            if !self.revisions.attempted(&checkpoint.model_id) {
                if let Some(path) = &checkpoint.model_path {
                    self.revisions
                        .load(&checkpoint.model_id, std::path::Path::new(path))
                        .await;
                }
            }
            self.expected_running.store(true, Ordering::SeqCst);
            return Ok(checkpoint);
        }
        // Variants share the URL and the hardware: stop whichever else runs.
        // The registry has already drained its requests.
        for other in self.checkpoints.iter().filter(|c| c.service != service) {
            if !matches!(
                self.unit_state(&other.service).await.as_str(),
                "inactive" | "failed"
            ) {
                tracing::info!(stopping = %other.service, starting = %service, "Switching managed checkpoint");
                self.control(&other.service, "stop", self.config.shutdown_timeout_secs)
                    .await?;
            }
            self.revisions.clear(&other.model_id);
        }
        if let Some(path) = &checkpoint.model_path {
            self.revisions
                .load(&checkpoint.model_id, std::path::Path::new(path))
                .await;
        }
        self.expected_running.store(true, Ordering::SeqCst);
        // Starting an already active unit preserves its in-flight requests.
        self.start_unit(service).await?;
        let deadline =
            tokio::time::Instant::now() + Duration::from_secs(self.config.startup_timeout_secs);
        // A unit that was active but already dying ignores the start above;
        // start it once more after it stops, and give up if it stops again.
        // A variant standing in for the main model is never restarted: once
        // it stops, the main model is the default again.
        let mut restarts_left = if checkpoint.model_id == id { 1 } else { 0 };
        while tokio::time::Instant::now() < deadline {
            if self.ready(checkpoint).await {
                return Ok(checkpoint);
            }
            if matches!(
                self.unit_state(service).await.as_str(),
                "inactive" | "failed"
            ) {
                if restarts_left == 0 {
                    break;
                }
                restarts_left -= 1;
                tracing::warn!(
                    %service,
                    "Managed service stopped before it was ready; starting it again"
                );
                self.start_unit(service).await?;
                continue;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        self.control(service, "stop", self.config.shutdown_timeout_secs)
            .await?;
        self.expected_running.store(false, Ordering::SeqCst);
        Err(Error::LoadFailed(format!(
            "{service} stopped or missed the startup deadline before it was ready"
        )))
    }

    fn request_body(
        &self,
        id: &str,
        request: &ChatCompletionRequest,
        streaming: bool,
    ) -> Result<Value> {
        self.check_model(id)?;
        if request.has_images() && !self.config.images {
            return Err(Error::InvalidRequest(
                "this Halogen checkpoint is configured for text, not images".into(),
            ));
        }
        if request.thinking_budget_tokens.is_some_and(|n| n < -1) {
            return Err(Error::InvalidRequest(
                "thinking_budget_tokens must be -1 or greater".into(),
            ));
        }
        let mut body =
            serde_json::to_value(request).map_err(|e| Error::InvalidRequest(e.to_string()))?;
        let obj = body.as_object_mut().expect("chat request is an object");
        // Optional null fields are not equivalent to omission for upstream defaults.
        obj.retain(|_, v| !v.is_null());
        // Gufo rejects null message fields such as `tool_calls: null` on a
        // user turn; omitting them means the same to both servers.
        if let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) {
            for message in messages.iter_mut().filter_map(Value::as_object_mut) {
                message.retain(|_, v| !v.is_null());
            }
        }
        obj.insert("model".into(), json!(self.config.served_model));
        obj.insert("stream".into(), json!(streaming));
        if streaming {
            obj.insert("stream_options".into(), json!({"include_usage":true}));
        }
        match self.config.api {
            ManagedServerApi::Halogen => halogen_reasoning(obj, request),
            ManagedServerApi::Gufo => gufo_reasoning(obj, request),
        }
        Ok(body)
    }

    async fn send(
        &self,
        id: &str,
        request: &ChatCompletionRequest,
        streaming: bool,
    ) -> Result<(reqwest::Response, String)> {
        let body = self.request_body(id, request, streaming)?;
        let served = self.load(id).await?.model_id.clone();
        let response = self
            .client
            .post(format!(
                "{}/v1/chat/completions",
                self.config.base_url.trim_end_matches('/')
            ))
            .json(&body)
            .send()
            .await
            .map_err(|e| Error::Communication(e.to_string()))?;
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response
                .text()
                .await
                .map_err(|e| Error::Communication(e.to_string()))?;
            return Err(Error::UpstreamResponse { status, body });
        }
        Ok((response, served))
    }
}

fn halogen_reasoning(obj: &mut serde_json::Map<String, Value>, request: &ChatCompletionRequest) {
    let effort = match request.reasoning_effort.unwrap_or(ReasoningEffort::Xhigh) {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        _ => "xhigh",
    };
    obj.insert(
        "reasoning_effort".into(),
        json!(if request.thinking_budget_tokens == Some(0) {
            "none"
        } else {
            effort
        }),
    );
    // Halogen uses omitted/null for unlimited; simple-ai uses -1.
    obj.remove("thinking_budget_tokens");
    if let Some(budget) = request.thinking_budget_tokens.filter(|n| *n >= 0) {
        obj.insert("max_thinking_tokens".into(), json!(budget));
    }
}

/// Gufo takes every effort level and `reasoning_budget_tokens`, and returns 400
/// when thinking is off and a budget is set, so a zero budget or effort `none`
/// turns thinking off and drops the budget. Without an effort, the server's
/// default applies (DeepSeek V4.1: high).
fn gufo_reasoning(obj: &mut serde_json::Map<String, Value>, request: &ChatCompletionRequest) {
    obj.remove("thinking_budget_tokens");
    obj.remove("reasoning_effort");
    let budget = request.thinking_budget_tokens;
    let effort = match request.reasoning_effort {
        _ if budget == Some(0) => Some("none"),
        None | Some(ReasoningEffort::Default) => None,
        Some(effort) => Some(effort.as_str()),
    };
    if let Some(effort) = effort {
        obj.insert("reasoning_effort".into(), json!(effort));
    }
    if effort != Some("none") {
        if let Some(budget) = budget.filter(|n| *n > 0) {
            obj.insert("reasoning_budget_tokens".into(), json!(budget));
        }
    }
}

#[async_trait]
impl InferenceEngine for HalogenEngine {
    fn engine_type(&self) -> &'static str {
        "halogen"
    }
    fn batch_size(&self) -> u32 {
        self.config.batch_size
    }
    async fn health_check(&self) -> Result<EngineHealth> {
        // A load or stop holds the lock for minutes; /health and heartbeats
        // must not wait for it. Nothing is ready to serve meanwhile.
        let Ok(_guard) = self.lifecycle.try_lock() else {
            return Ok(EngineHealth {
                is_healthy: true,
                version: Some("halogen-managed".into()),
                models_loaded: vec![],
            });
        };
        let mut running = None;
        for checkpoint in &self.checkpoints {
            if self.ready(checkpoint).await {
                running = Some(checkpoint);
                break;
            }
        }
        if let Some(checkpoint) = running {
            if !self.revisions.attempted(&checkpoint.model_id) {
                if let Some(path) = &checkpoint.model_path {
                    self.revisions
                        .load(&checkpoint.model_id, std::path::Path::new(path))
                        .await;
                }
            }
            self.expected_running.store(true, Ordering::SeqCst);
        }
        // A running variant also answers for the main model.
        let mut models_loaded: Vec<String> =
            running.map(|c| c.model_id.clone()).into_iter().collect();
        if running.is_some_and(|c| !std::ptr::eq(c, &self.checkpoints[0])) {
            models_loaded.push(self.checkpoints[0].model_id.clone());
        }
        Ok(EngineHealth {
            is_healthy: running.is_some() || !self.expected_running.load(Ordering::SeqCst),
            version: Some("halogen-managed".into()),
            models_loaded,
        })
    }
    async fn list_models(&self) -> Result<Vec<ModelInfo>> {
        Ok(self
            .checkpoints
            .iter()
            .enumerate()
            .map(|(i, checkpoint)| ModelInfo {
                revision: self.revisions.get(&checkpoint.model_id),
                id: checkpoint.model_id.clone(),
                name: checkpoint.display_name.clone().unwrap_or_else(|| {
                    if i == 0 {
                        "Qwen3.8 Flash Next Uncensored (Halogen)".into()
                    } else {
                        checkpoint.model_id.clone()
                    }
                }),
                size_bytes: None,
                parameter_count: None,
                context_length: Some(self.config.context_length),
                quantization: Some(self.config.quantization.clone()),
                modified_at: None,
                reasoning: Some(match self.config.api {
                    ManagedServerApi::Halogen => ReasoningCapabilities {
                        supported_efforts: vec![
                            ReasoningEffort::None,
                            ReasoningEffort::Low,
                            ReasoningEffort::Medium,
                            ReasoningEffort::Xhigh,
                        ],
                        supports_thinking_budget: true,
                        default_effort: Some(ReasoningEffort::Xhigh),
                        default_thinking_budget_tokens: None,
                    },
                    ManagedServerApi::Gufo => ReasoningCapabilities {
                        supported_efforts: vec![
                            ReasoningEffort::None,
                            ReasoningEffort::Minimal,
                            ReasoningEffort::Low,
                            ReasoningEffort::Medium,
                            ReasoningEffort::High,
                            ReasoningEffort::Xhigh,
                            ReasoningEffort::Max,
                        ],
                        supports_thinking_budget: true,
                        default_effort: Some(ReasoningEffort::High),
                        default_thinking_budget_tokens: None,
                    },
                }),
            })
            .collect())
    }
    async fn get_model(&self, id: &str) -> Result<Option<ModelInfo>> {
        Ok(self.list_models().await?.into_iter().find(|m| m.id == id))
    }
    async fn load_model(&self, id: &str) -> Result<()> {
        self.load(id).await.map(|_| ())
    }
    async fn unload_model(&self, id: &str) -> Result<()> {
        self.check_model(id)?;
        self.quiesce().await
    }
    async fn quiesce(&self) -> Result<()> {
        let _guard = self.lifecycle.lock().await;
        // Stop every unit even before health becomes ready, including after
        // a runner restart.
        for checkpoint in &self.checkpoints {
            self.control(
                &checkpoint.service,
                "stop",
                self.config.shutdown_timeout_secs,
            )
            .await?;
            self.revisions.clear(&checkpoint.model_id);
        }
        self.expected_running.store(false, Ordering::SeqCst);
        Ok(())
    }
    async fn chat_completion(
        &self,
        id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse> {
        let (response, served) = self.send(id, request, false).await?;
        let value: Value = response
            .json()
            .await
            .map_err(|e| Error::Communication(e.to_string()))?;
        let mut metrics = Metrics::new(&served, self.config.context_length, self.config.api);
        metrics.observe(&value);
        let mut response: ChatCompletionResponse =
            serde_json::from_value(value).map_err(|e| Error::Communication(e.to_string()))?;
        response.model = served;
        response.inference_metrics = Some(metrics.0);
        Ok(response)
    }
    async fn chat_completion_stream(
        &self,
        id: &str,
        request: &ChatCompletionRequest,
    ) -> Result<ChatCompletionStream> {
        let (response, served) = self.send(id, request, true).await?;
        let state = StreamState {
            response,
            decoder: Decoder::new(&served, self.config.context_length, self.config.api),
        };
        Ok(Box::pin(stream::try_unfold(
            state,
            |mut state| async move {
                loop {
                    if let Some(event) = state.decoder.pending.pop_front() {
                        return Ok(Some((event, state)));
                    }
                    if state.decoder.done {
                        return Ok(None);
                    }
                    let chunk = state
                        .response
                        .chunk()
                        .await
                        .map_err(|e| Error::Communication(e.to_string()))?
                        .ok_or_else(|| {
                            Error::Communication("Halogen stream ended before [DONE]".into())
                        })?;
                    state.decoder.push(&chunk)?;
                }
            },
        )))
    }
}

struct StreamState {
    response: reqwest::Response,
    decoder: Decoder,
}
struct Metrics(InferenceMetrics);
impl Metrics {
    fn new(id: &str, ctx: u32, api: ManagedServerApi) -> Self {
        Self(InferenceMetrics {
            resolved_model: Some(id.into()),
            engine_type: Some(api.as_str().into()),
            context_window: Some(ctx),
            ..Default::default()
        })
    }
    fn observe(&mut self, v: &Value) {
        let n = |v: &Value| v.as_u64().and_then(|n| u32::try_from(n).ok());
        if let Some(usage) = v.get("usage").filter(|u| u.is_object()) {
            self.0.prompt_tokens = n(&usage["prompt_tokens"]).or(self.0.prompt_tokens);
            self.0.completion_tokens = n(&usage["completion_tokens"]).or(self.0.completion_tokens);
            self.0.cached_prompt_tokens =
                n(&usage["prompt_tokens_details"]["cached_tokens"]).or(self.0.cached_prompt_tokens);
        }
        if let Some(t) = v.get("timings").filter(|t| t.is_object()) {
            self.0.prompt_eval_ms = t["prompt_ms"].as_f64().map(|n| n.max(0.0).round() as u64);
            self.0.completion_eval_ms = t["predicted_ms"]
                .as_f64()
                .map(|n| n.max(0.0).round() as u64);
            self.0.total_inference_ms = self
                .0
                .prompt_eval_ms
                .zip(self.0.completion_eval_ms)
                .map(|(a, b)| a + b);
            // Use the engine's rate over NEW tokens, never cached+new / prefill time.
            self.0.prompt_tokens_per_sec = t["prompt_per_second"].as_f64();
            self.0.completion_tokens_per_sec = t["predicted_per_second"].as_f64();
            self.0.cached_prompt_tokens = n(&t["cache_n"]).or(self.0.cached_prompt_tokens);
        }
    }
}
struct Decoder {
    buffer: Vec<u8>,
    pending: VecDeque<Bytes>,
    done: bool,
    metrics: Metrics,
}
impl Decoder {
    fn new(id: &str, ctx: u32, api: ManagedServerApi) -> Self {
        Self {
            buffer: vec![],
            pending: VecDeque::new(),
            done: false,
            metrics: Metrics::new(id, ctx, api),
        }
    }
    fn push(&mut self, bytes: &[u8]) -> Result<()> {
        self.buffer.extend_from_slice(bytes);
        loop {
            let lf = self
                .buffer
                .windows(2)
                .position(|w| w == b"\n\n")
                .map(|n| (n, 2));
            let crlf = self
                .buffer
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|n| (n, 4));
            let Some((end, delimiter)) = lf.into_iter().chain(crlf).min_by_key(|(n, _)| *n) else {
                break;
            };
            let raw: Vec<u8> = self.buffer.drain(..end + delimiter).collect();
            let event = std::str::from_utf8(&raw[..end])
                .map_err(|e| Error::Communication(e.to_string()))?;
            let data = event
                .lines()
                .filter_map(|l| l.strip_prefix("data:").map(str::trim_start))
                .collect::<Vec<_>>()
                .join("\n");
            if data.is_empty() {
                self.pending.push_back(Bytes::from(raw));
                continue;
            }
            if data == "[DONE]" {
                self.pending.push_back(Bytes::from(
                    format_sse_metrics(&self.metrics.0)
                        .map_err(|e| Error::Internal(e.to_string()))?,
                ));
                self.pending
                    .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                self.done = true;
                self.buffer.clear();
                break;
            }
            let mut value: Value = serde_json::from_str(&data)
                .map_err(|e| Error::Communication(format!("invalid Halogen SSE: {e}")))?;
            if value.get("error").is_some() {
                return Err(Error::InferenceFailed(value["error"].to_string()));
            }
            self.metrics.observe(&value);
            if value.get("model").is_some() {
                value["model"] = json!(self.metrics.0.resolved_model);
            }
            self.pending
                .push_back(Bytes::from(format!("data: {value}\n\n")));
        }
        if self.buffer.len() > 4 * 1024 * 1024 {
            return Err(Error::Communication(
                "Halogen SSE event exceeds 4 MiB".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use wiremock::{
        matchers::{body_partial_json, method, path},
        Mock, MockServer, ResponseTemplate,
    };
    fn config(url: String) -> HalogenEngineConfig {
        HalogenEngineConfig {
            api: ManagedServerApi::Halogen,
            display_name: None,
            enabled: true,
            model_path: None,
            base_url: url,
            service: "simple-ai-halogen.service".into(),
            model_id: "uncensored-iq4xs".into(),
            served_model: "halogen-qwen3.8-flash-next".into(),
            context_length: 262144,
            quantization: "IQ4_XS".into(),
            images: false,
            batch_size: 4,
            startup_timeout_secs: 5,
            shutdown_timeout_secs: 5,
            idle_unload_secs: None,
            variants: vec![],
        }
    }
    fn request(extra: Value) -> ChatCompletionRequest {
        let mut value = json!({"messages":[{"role":"user","content":"hello"}]});
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }
    async fn ready_server() -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/health"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"data":[{"id":"halogen-qwen3.8-flash-next"}]})),
            )
            .mount(&server)
            .await;
        server
    }
    #[test]
    fn reasoning_and_optional_fields_keep_halogen_defaults() {
        let engine = HalogenEngine::new(config("http://127.0.0.1:8731".into())).unwrap();
        let body = engine
            .request_body(
                "uncensored-iq4xs",
                &request(json!({"thinking_budget_tokens":-1})),
                true,
            )
            .unwrap();
        assert_eq!(body["reasoning_effort"], "xhigh");
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("thinking_budget_tokens").is_none());
        assert!(body.get("max_thinking_tokens").is_none());
        let body = engine
            .request_body(
                "uncensored-iq4xs",
                &request(json!({"reasoning_effort":"high","thinking_budget_tokens":64})),
                false,
            )
            .unwrap();
        assert_eq!(body["reasoning_effort"], "xhigh");
        assert_eq!(body["max_thinking_tokens"], 64);
        let body = engine
            .request_body(
                "uncensored-iq4xs",
                &request(json!({"thinking_budget_tokens":0})),
                false,
            )
            .unwrap();
        assert_eq!(body["reasoning_effort"], "none");
        assert!(engine
            .request_body(
                "uncensored-iq4xs",
                &request(json!({"thinking_budget_tokens":-2})),
                false
            )
            .is_err());
    }
    #[test]
    fn gufo_gets_every_effort_and_its_own_budget_field() {
        let mut gufo = config("http://127.0.0.1:8731".into());
        gufo.api = ManagedServerApi::Gufo;
        let engine = HalogenEngine::new(gufo).unwrap();
        let body = |extra| {
            engine
                .request_body("uncensored-iq4xs", &request(extra), false)
                .unwrap()
        };
        // No effort: the server default applies, and -1 is unlimited.
        let b = body(json!({"thinking_budget_tokens":-1}));
        assert!(b.get("reasoning_effort").is_none());
        assert!(b.get("reasoning_budget_tokens").is_none());
        assert!(b.get("thinking_budget_tokens").is_none());
        let b = body(json!({"reasoning_effort":"high","thinking_budget_tokens":64}));
        assert_eq!(b["reasoning_effort"], "high");
        assert_eq!(b["reasoning_budget_tokens"], 64);
        assert!(b.get("max_thinking_tokens").is_none());
        assert_eq!(
            body(json!({"reasoning_effort":"max"}))["reasoning_effort"],
            "max"
        );
        assert_eq!(
            body(json!({"reasoning_effort":"minimal"}))["reasoning_effort"],
            "minimal"
        );
        // Thinking off never carries a budget: Gufo rejects the pair.
        for extra in [
            json!({"thinking_budget_tokens":0,"reasoning_effort":"high"}),
            json!({"reasoning_effort":"none","thinking_budget_tokens":64}),
        ] {
            let b = body(extra);
            assert_eq!(b["reasoning_effort"], "none");
            assert!(b.get("reasoning_budget_tokens").is_none());
        }
    }
    #[tokio::test]
    async fn gufo_reports_its_name_and_efforts() {
        let mut gufo = config("http://127.0.0.1:8731".into());
        gufo.api = ManagedServerApi::Gufo;
        gufo.display_name = Some("DeepSeek V4.1 Flash (Gufo pair)".into());
        let model = HalogenEngine::new(gufo)
            .unwrap()
            .list_models()
            .await
            .unwrap()
            .remove(0);
        assert_eq!(model.name, "DeepSeek V4.1 Flash (Gufo pair)");
        let reasoning = model.reasoning.unwrap();
        assert_eq!(reasoning.default_effort, Some(ReasoningEffort::High));
        assert!(reasoning.supported_efforts.contains(&ReasoningEffort::Max));
    }
    fn with_variant(mut config: HalogenEngineConfig) -> HalogenEngineConfig {
        config.variants = vec![crate::config::HalogenVariant {
            model_id: "uncensored-variant".into(),
            service: "simple-ai-halogen@variant.service".into(),
            display_name: Some("The variant".into()),
            model_path: None,
        }];
        config
    }
    #[tokio::test]
    async fn variants_are_listed_and_served_under_the_shared_name() {
        let engine =
            HalogenEngine::new(with_variant(config("http://127.0.0.1:8731".into()))).unwrap();
        let models = engine.list_models().await.unwrap();
        let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["uncensored-iq4xs", "uncensored-variant"]);
        assert_eq!(models[1].name, "The variant");
        assert_eq!(models[1].context_length, Some(262144));
        let body = engine
            .request_body("uncensored-variant", &request(json!({})), false)
            .unwrap();
        assert_eq!(body["model"], "halogen-qwen3.8-flash-next");
        assert!(matches!(
            engine.request_body("something-else", &request(json!({})), false),
            Err(Error::ModelNotFound(_))
        ));
    }
    #[tokio::test]
    async fn a_variant_is_not_ready_unless_its_own_unit_is_active() {
        // The shared URL answers, but no such unit runs in the test.
        let server = ready_server().await;
        let engine = HalogenEngine::new(with_variant(config(server.uri()))).unwrap();
        assert!(engine
            .health_check()
            .await
            .unwrap()
            .models_loaded
            .is_empty());
        // Without variants the URL alone decides, as before.
        let single = HalogenEngine::new(config(server.uri())).unwrap();
        assert_eq!(
            single.health_check().await.unwrap().models_loaded,
            ["uncensored-iq4xs"]
        );
    }
    #[tokio::test]
    async fn the_main_model_serves_itself_while_no_variant_runs() {
        let engine =
            HalogenEngine::new(with_variant(config("http://127.0.0.1:8731".into()))).unwrap();
        assert_eq!(
            engine.resolve("uncensored-iq4xs").await.unwrap().model_id,
            "uncensored-iq4xs"
        );
        assert_eq!(
            engine.resolve("uncensored-variant").await.unwrap().model_id,
            "uncensored-variant"
        );
    }
    #[tokio::test]
    async fn health_answers_at_once_while_a_load_holds_the_lifecycle() {
        let server = ready_server().await;
        let engine = HalogenEngine::new(config(server.uri())).unwrap();
        let _loading = engine.lifecycle.lock().await;
        let health = tokio::time::timeout(Duration::from_secs(1), engine.health_check())
            .await
            .expect("health_check waited for the lifecycle lock")
            .unwrap();
        assert!(health.is_healthy);
        assert!(health.models_loaded.is_empty());
    }
    #[test]
    fn variants_need_their_own_id_and_unit() {
        let mut same_unit = with_variant(config("http://127.0.0.1:8731".into()));
        same_unit.variants[0].service = "simple-ai-halogen.service".into();
        assert!(HalogenEngine::new(same_unit).is_err());
        let mut same_id = with_variant(config("http://127.0.0.1:8731".into()));
        same_id.variants[0].model_id = "Uncensored-IQ4XS".into();
        assert!(HalogenEngine::new(same_id).is_err());
        let mut bad_unit = with_variant(config("http://127.0.0.1:8731".into()));
        bad_unit.variants[0].service = "-x.service".into();
        assert!(HalogenEngine::new(bad_unit).is_err());
    }
    #[test]
    fn images_pass_only_when_the_service_has_its_vision_tower() {
        let picture = json!([
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
        ]);
        let request: ChatCompletionRequest = serde_json::from_value(
            json!({"messages": [{"role": "user", "content": picture.clone()}]}),
        )
        .unwrap();
        let mut config = config("http://127.0.0.1:8731".into());
        let text_only = HalogenEngine::new(config.clone()).unwrap();
        assert!(text_only
            .request_body("uncensored-iq4xs", &request, true)
            .is_err());
        config.images = true;
        let body = HalogenEngine::new(config)
            .unwrap()
            .request_body("uncensored-iq4xs", &request, true)
            .unwrap();
        assert_eq!(body["messages"][0]["content"], picture);
    }
    #[test]
    fn fragmented_crlf_stream_preserves_tools_and_cached_prefill_rates() {
        let raw=concat!("data: {\"model\":\"upstream\",\"choices\":[{\"delta\":{\"reasoning_content\":\"think\",\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{}\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":24597,\"completion_tokens\":128},\"timings\":{\"prompt_ms\":507.0,\"predicted_ms\":2738.6,\"prompt_per_second\":305.72,\"predicted_per_second\":46.739,\"cache_n\":24442}}\n\n",
            "data: [DONE]\n\n");
        let mut decoder = Decoder::new("public", 262144, ManagedServerApi::Halogen);
        for chunk in raw.as_bytes().chunks(7) {
            decoder.push(chunk).unwrap();
        }
        assert!(decoder.done);
        assert_eq!(decoder.metrics.0.prompt_tokens, Some(24597));
        assert_eq!(decoder.metrics.0.cached_prompt_tokens, Some(24442));
        assert_eq!(decoder.metrics.0.prompt_tokens_per_sec, Some(305.72));
        let output = decoder
            .pending
            .iter()
            .flat_map(|b| b.iter().copied())
            .collect::<Vec<_>>();
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains("\"model\":\"public\""));
        assert!(output.contains("reasoning_content"));
        assert!(output.contains("tool_calls"));
        assert!(output.ends_with("data: [DONE]\n\n"));
        assert!(output.find("simple_ai_metrics").unwrap() < output.find("[DONE]").unwrap());
    }
    #[tokio::test]
    async fn adopts_ready_service_forwards_tools_and_upstream_errors() {
        let server = ready_server().await;
        let engine = HalogenEngine::new(config(server.uri())).unwrap();
        assert_eq!(
            engine.health_check().await.unwrap().models_loaded,
            vec!["uncensored-iq4xs"]
        );
        let req = request(
            json!({"tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],"reasoning_effort":"none"}),
        );
        Mock::given(method("POST")).and(path("/v1/chat/completions"))
            .and(body_partial_json(json!({"model":"halogen-qwen3.8-flash-next","reasoning_effort":"none","tools":req.tools})))
            .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error":{"message":"context too long"}}))).expect(1).mount(&server).await;
        assert!(matches!(
            engine.chat_completion("uncensored-iq4xs", &req).await,
            Err(Error::UpstreamResponse { status: 400, .. })
        ));
        assert!(matches!(
            engine.load_model("unknown").await,
            Err(Error::ModelNotFound(_))
        ));
    }
    #[tokio::test]
    async fn interrupted_upstream_stream_is_not_reported_as_success() {
        let server = ready_server().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_string(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
                ),
            )
            .mount(&server)
            .await;
        let engine = HalogenEngine::new(config(server.uri())).unwrap();
        let mut stream = engine
            .chat_completion_stream("uncensored-iq4xs", &request(json!({})))
            .await
            .unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        assert!(matches!(
            stream.next().await.unwrap(),
            Err(Error::Communication(_))
        ));
    }
}
