//! Inference router for distributing requests to runners.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use reqwest::Client;
use serde::de::DeserializeOwned;
use serde::Serialize;
use thiserror::Error;

use simple_ai_common::{
    AudioEmbeddingOptions, AudioEmbeddingResponse, Capability, OcrOptions, OcrResponse,
    SpeechRequest,
};

use super::affinity::{
    random_affinity_secret, AffinityBinding, AffinityContext, AffinityRemovalReason, AffinityStore,
    PromptCacheKeyError, ValidatedPromptCacheKey,
};
use super::model_class::{classify_model, model_serves_class, ModelClass, ModelRequest};
use super::{CapacityReservation, ConnectedRunner, RunnerRegistry};
use crate::audit::{AuditLogger, RunnerMetricRow};
use crate::circuit_breaker::CircuitBreaker;
use crate::config::{ModelsConfig, RoutingConfig};

/// Errors from the inference router.
#[derive(Debug, Error)]
pub enum RouterError {
    #[error("No runners available")]
    NoRunners,
    #[error("No enabled runner for class {0}")]
    NoEnabledRunner(String),
    #[error("No embedding runner can serve {0} without an engine swap; retry when capacity is available or explicitly set allow_engine_swap=true for bulk work")]
    NoNonEvictingRunner(String),
    #[error("Unknown model: {0}")]
    UnknownModel(String),
    #[error("No runners have model '{0}' loaded")]
    ModelNotLoaded(String),
    #[error("No runners have models of class '{0}'")]
    NoModelsOfClass(String),
    #[error("No runners have ready capability '{0}'")]
    NoRunnersWithCapability(String),
    #[error("Failed to connect to runner: {0}")]
    ConnectionFailed(String),
    /// The runner's host did not accept the connection: it is asleep, off or
    /// gone even though its WebSocket was still registered. The request never
    /// reached it, so the caller may route it again.
    #[error("Failed to connect to runner: {0}")]
    RunnerUnreachable(String),
    #[error("Runner returned HTTP {status}: {body}")]
    RunnerError { status: u16, body: String },
    #[error("Request failed: {0}")]
    RequestFailed(#[from] reqwest::Error),
    #[error("Route plan became stale before dispatch")]
    StalePlan,
}

impl RouterError {
    /// HTTP status suitable for returning to an API client.
    /// Preserve runner-side client errors; keep infrastructure failures server-side.
    pub fn client_status(&self) -> simple_server::web::http::StatusCode {
        match self {
            Self::RunnerError { status, .. } if (400..500).contains(status) => {
                simple_server::web::http::StatusCode::from_u16(*status)
                    .unwrap_or(simple_server::web::http::StatusCode::BAD_REQUEST)
            }
            Self::NoRunners
            | Self::NoModelsOfClass(_)
            | Self::NoEnabledRunner(_)
            | Self::NoNonEvictingRunner(_) => {
                simple_server::web::http::StatusCode::SERVICE_UNAVAILABLE
            }
            _ => simple_server::web::http::StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Strategy for selecting a runner.
#[derive(Debug, Clone, Copy, Default)]
pub enum LoadBalanceStrategy {
    /// Round-robin across available runners.
    #[default]
    RoundRobin,
    /// Random selection.
    Random,
    /// Prefer runners with specific machine type.
    PreferMachineType,
    /// Smart routing with preference, queue, and latency scoring.
    SmartRouting,
}

/// Result of runner selection, includes the resolved model name.
#[derive(Debug)]
struct SelectedRunner {
    runner: ConnectedRunner,
    /// The actual model to use (resolved from class if needed).
    resolved_model: String,
    /// Whether the resolved model is already loaded on the selected runner.
    is_loaded: bool,
}

/// Planning information for a routed request.
#[derive(Debug, Clone)]
pub struct RoutePlan {
    pub runner: ConnectedRunner,
    pub resolved_model: String,
    pub is_loaded: bool,
    pub requested_selector: String,
    pub class_hint: Option<ModelClass>,
    pub affinity: Option<AffinityContext>,
    pub affinity_decision: AffinityDecision,
    observed_binding: Option<AffinityBinding>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AffinityDecision {
    Unkeyed,
    Disabled,
    New,
    Reuse,
    SpilloverOverloaded,
    RebindInvalid,
}

impl AffinityDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unkeyed => "unkeyed",
            Self::Disabled => "disabled",
            Self::New => "new",
            Self::Reuse => "reuse",
            Self::SpilloverOverloaded => "spillover_overloaded",
            Self::RebindInvalid => "rebind_invalid",
        }
    }
}

pub struct ReservedRoute {
    pub plan: RoutePlan,
    _reservation: CapacityReservation,
}

pub struct RoutedStream {
    pub model_revision: Option<String>,
    pub response: reqwest::Response,
    pub runner_id: String,
    pub resolved_model: String,
    pub reservation: CapacityReservation,
}

/// Result of a routed request, includes metadata about routing.
#[derive(Debug)]
pub struct RoutedResponse<T> {
    pub model_revision: Option<String>,
    /// The response from the runner.
    pub response: T,
    /// ID of the runner that handled the request.
    pub runner_id: String,
    /// The resolved model name (may differ from requested if class was used).
    pub resolved_model: String,
}

/// Router for distributing inference requests to runners.
pub struct InferenceRouter {
    registry: Arc<RunnerRegistry>,
    http_client: Client,
    /// Streaming responses must not have a total request timeout: long model
    /// generations can legitimately run for longer than the regular 5-minute
    /// request budget. Dropping the downstream body still cancels the request.
    streaming_http_client: Client,
    strategy: LoadBalanceStrategy,
    round_robin_counter: AtomicUsize,
    models_config: ModelsConfig,
    routing_config: RoutingConfig,
    audit_logger: Arc<AuditLogger>,
    circuit_breaker: Option<Arc<CircuitBreaker>>,
    affinity_secret: [u8; 32],
    affinity_store: Arc<AffinityStore>,
}

impl InferenceRouter {
    /// Create a new router.
    pub fn new(
        registry: Arc<RunnerRegistry>,
        models_config: ModelsConfig,
        routing_config: RoutingConfig,
        audit_logger: Arc<AuditLogger>,
    ) -> Self {
        let affinity_store = Arc::new(AffinityStore::new(
            Duration::from_secs(routing_config.prompt_cache_affinity_ttl_secs),
            routing_config.prompt_cache_affinity_max_entries,
        ));
        Self {
            registry,
            http_client: Client::builder()
                .timeout(std::time::Duration::from_secs(300)) // 5 min for long generations
                .build()
                .expect("Failed to create HTTP client"),
            streaming_http_client: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("Failed to create streaming HTTP client"),
            strategy: LoadBalanceStrategy::SmartRouting,
            round_robin_counter: AtomicUsize::new(0),
            models_config,
            routing_config,
            audit_logger,
            circuit_breaker: None,
            affinity_secret: random_affinity_secret(),
            affinity_store,
        }
    }

    /// Create a router with a specific strategy.
    pub fn with_strategy(
        registry: Arc<RunnerRegistry>,
        strategy: LoadBalanceStrategy,
        models_config: ModelsConfig,
        routing_config: RoutingConfig,
        audit_logger: Arc<AuditLogger>,
    ) -> Self {
        let affinity_store = Arc::new(AffinityStore::new(
            Duration::from_secs(routing_config.prompt_cache_affinity_ttl_secs),
            routing_config.prompt_cache_affinity_max_entries,
        ));
        Self {
            registry,
            http_client: Client::builder()
                .timeout(std::time::Duration::from_secs(300))
                .build()
                .expect("Failed to create HTTP client"),
            streaming_http_client: Client::builder()
                .connect_timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("Failed to create streaming HTTP client"),
            strategy,
            round_robin_counter: AtomicUsize::new(0),
            models_config,
            routing_config,
            audit_logger,
            circuit_breaker: None,
            affinity_secret: random_affinity_secret(),
            affinity_store,
        }
    }

    /// Set the circuit breaker for this router.
    pub fn with_circuit_breaker(mut self, cb: Arc<CircuitBreaker>) -> Self {
        self.circuit_breaker = Some(cb);
        self
    }

    /// Get a reference to the registry.
    pub fn registry(&self) -> &Arc<RunnerRegistry> {
        &self.registry
    }

    pub fn affinity_store(&self) -> &Arc<AffinityStore> {
        &self.affinity_store
    }

    pub fn derive_affinity_context(
        &self,
        user_id: &str,
        requested_selector: &str,
        raw_key: String,
    ) -> Result<AffinityContext, PromptCacheKeyError> {
        let key = ValidatedPromptCacheKey::parse(raw_key)?;
        Ok(AffinityContext::derive(
            &self.affinity_secret,
            user_id,
            requested_selector,
            &key,
        ))
    }

    /// Route an embedding request to an appropriate runner.
    ///
    /// Execute the scheduler's selected embedding plan without re-selecting a host.
    pub async fn embed<Req, Resp>(
        &self,
        plan: RoutePlan,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let selection = plan;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);

        let mut request_value = serde_json::to_value(request)
            .map_err(|e| RouterError::ConnectionFailed(e.to_string()))?;
        if let Some(obj) = request_value.as_object_mut() {
            obj.insert("model".to_string(), serde_json::Value::String(local_model));
        }

        let response = self
            .proxy_request_value(&runner, "/v1/embeddings", request_value)
            .await;

        drop(reservation);

        if let Some(cb) = &self.circuit_breaker {
            match &response {
                Ok(_) => cb.record_success(&runner_id),
                // Capacity/no-swap rejection is not evidence of a broken runner.
                Err(RouterError::RunnerError { status: 503, .. }) => {}
                Err(_) => cb.record_failure(&runner_id),
            }
        }

        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a batch translation request to a model-capable runner.
    pub async fn translation<Req, Resp>(
        &self,
        model: &str,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert("model".to_string(), serde_json::Value::String(local_model));
        }
        let response = self
            .proxy_request_value(&runner, "/v1/translations", request_value)
            .await;
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a batch summarize request to a model-capable runner.
    pub async fn summarize<Req, Resp>(
        &self,
        model: &str,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert("model".to_string(), serde_json::Value::String(local_model));
        }
        let response = self
            .proxy_request_value(&runner, "/v1/summaries", request_value)
            .await;
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a zero-shot text classification request to a model-capable runner.
    pub async fn classification<Req, Resp>(
        &self,
        model: &str,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert("model".to_string(), serde_json::Value::String(local_model));
        }
        let response = self
            .proxy_request_value(&runner, "/v1/classifications", request_value)
            .await;
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a zero-shot text extraction request to a model-capable runner.
    pub async fn extraction<Req, Resp>(
        &self,
        model: &str,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert("model".to_string(), serde_json::Value::String(local_model));
        }
        let response = self
            .proxy_request_value(&runner, "/v1/extractions", request_value)
            .await;
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    pub async fn decision(
        &self,
        plan: &RoutePlan,
        request: &simple_ai_common::DecisionRequest,
    ) -> Result<RoutedResponse<simple_ai_common::DecisionResponse>, RouterError> {
        let selection = plan;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                true,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert("model".to_string(), serde_json::Value::String(local_model));
        }
        let response = self
            .proxy_request_value(&runner, "/v1/decisions", request_value)
            .await;
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route an OCR multipart request to a runner with ready OCR capability.
    pub async fn ocr_multipart(
        &self,
        file_name: String,
        file_bytes: Vec<u8>,
        options_json: String,
    ) -> Result<RoutedResponse<OcrResponse>, RouterError> {
        let options: OcrOptions = serde_json::from_str(&options_json)
            .map_err(|e| RouterError::ConnectionFailed(e.to_string()))?;
        let selected = self.select_runner_for_ocr(options.mode).await?;
        let (runner, reservation) = self
            .reserve_current(&selected.id, selected.generation, None, false)
            .await?;
        let runner_id = runner.id.clone();

        let form = reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(file_bytes).file_name(file_name),
            )
            .text("options", options_json);

        let response = self.proxy_multipart(&runner, "/v1/ocr", form).await;
        drop(reservation);

        if let Some(cb) = &self.circuit_breaker {
            if response.is_ok() {
                cb.record_success(&runner_id);
            } else {
                cb.record_failure(&runner_id);
            }
        }

        Ok(RoutedResponse {
            model_revision: None,
            response: response?,
            runner_id,
            resolved_model: "ocr".to_string(),
        })
    }

    /// Route an audio embedding multipart request to the selected runner.
    pub async fn audio_embedding_multipart(
        &self,
        model: &str,
        file_name: String,
        file_bytes: Vec<u8>,
        options_json: String,
    ) -> Result<RoutedResponse<AudioEmbeddingResponse>, RouterError> {
        let _options: AudioEmbeddingOptions = serde_json::from_str(&options_json)
            .map_err(|e| RouterError::ConnectionFailed(e.to_string()))?;
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();

        let form = reqwest::multipart::Form::new()
            .part(
                "file",
                reqwest::multipart::Part::bytes(file_bytes).file_name(file_name),
            )
            .text("options", options_json);

        let response = self
            .proxy_multipart(&runner, "/v1/audio/embeddings", form)
            .await;
        drop(reservation);

        if let Some(cb) = &self.circuit_breaker {
            if response.is_ok() {
                cb.record_success(&runner_id);
            } else {
                cb.record_failure(&runner_id);
            }
        }

        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a vision request to a runner offering `model`. With a file, the
    /// runner gets multipart `file` + `options`; without, `body` as JSON. The
    /// body's `model` becomes the runner's local name for the model.
    pub async fn vision<Resp: DeserializeOwned>(
        &self,
        model: &str,
        path: &str,
        file: Option<(String, Vec<u8>)>,
        mut body: serde_json::Value,
    ) -> Result<RoutedResponse<Resp>, RouterError> {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        if let Some(object) = body.as_object_mut() {
            object.insert(
                "model".to_string(),
                serde_json::Value::String(runner.resolve_model_alias(&resolved_model)),
            );
        }
        let response = match file {
            Some((file_name, file_bytes)) => {
                let form = reqwest::multipart::Form::new()
                    .part(
                        "file",
                        reqwest::multipart::Part::bytes(file_bytes).file_name(file_name),
                    )
                    .text("options", body.to_string());
                self.proxy_multipart(&runner, path, form).await
            }
            None => self.proxy_request_value(&runner, path, body).await,
        };
        drop(reservation);
        if let Some(breaker) = &self.circuit_breaker {
            if response.is_ok() {
                breaker.record_success(&runner_id);
            } else {
                breaker.record_failure(&runner_id);
            }
        }
        Ok(RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    /// Route a speech request and return the raw audio/SSE response.
    pub async fn speech_raw(
        &self,
        model: &str,
        request: &SpeechRequest,
    ) -> Result<RoutedResponse<reqwest::Response>, RouterError> {
        let selection = self.select_runner_for_model(model).await?;
        let resolved_model = selection.resolved_model.clone();
        let (runner, reservation) = self
            .reserve_current(
                &selection.runner.id,
                selection.runner.generation,
                Some(&resolved_model),
                false,
            )
            .await?;
        let runner_id = runner.id.clone();
        let local_model = runner.resolve_model_alias(&resolved_model);

        let mut request_value = serde_json::to_value(request)
            .map_err(|e| RouterError::ConnectionFailed(e.to_string()))?;
        if let Some(obj) = request_value.as_object_mut() {
            obj.insert("model".to_string(), serde_json::Value::String(local_model));
        }

        let response = self
            .proxy_request_raw_value(&runner, "/v1/audio/speech", request_value)
            .await;
        drop(reservation);

        if let Some(cb) = &self.circuit_breaker {
            if response.is_ok() {
                cb.record_success(&runner_id);
            } else {
                cb.record_failure(&runner_id);
            }
        }

        response.map(|response| RoutedResponse {
            model_revision: runner.model_revision(&resolved_model),
            response,
            runner_id,
            resolved_model,
        })
    }

    /// Get models from all runners.
    pub async fn list_models(&self) -> Result<Vec<ModelEntry>, RouterError> {
        let models = self.registry.all_models().await;
        Ok(models
            .into_iter()
            .map(|m| ModelEntry {
                id: m.id,
                object: "model".to_string(),
                owned_by: "local".to_string(),
                reasoning: m.reasoning,
            })
            .collect())
    }

    /// Get models with full details from all runners.
    pub async fn list_models_with_details(
        &self,
    ) -> Result<Vec<crate::gateway::registry::ModelInfo>, RouterError> {
        Ok(self.registry.all_models().await)
    }

    /// Plan a routed request without executing it.
    pub async fn plan_request(&self, model: &str) -> Result<RoutePlan, RouterError> {
        let selection = self.select_runner_for_model(model).await?;
        Ok(RoutePlan {
            runner: selection.runner,
            resolved_model: selection.resolved_model,
            is_loaded: selection.is_loaded,
            requested_selector: model.to_string(),
            class_hint: ModelRequest::parse(model).effective_class(&self.models_config),
            affinity: None,
            affinity_decision: AffinityDecision::Unkeyed,
            observed_binding: None,
        })
    }

    /// Embeddings default to warm capacity, then a load that cannot evict.
    /// Bulk callers may explicitly prefer GPU throughput even when a swap is needed.
    pub async fn plan_embeddings(
        &self,
        selector: &str,
        allow_engine_swap: bool,
    ) -> Result<RoutePlan, RouterError> {
        let mut plan = self.plan_request(selector).await.map_err(|error| {
            if !allow_engine_swap
                && matches!(
                    error,
                    RouterError::NoRunners | RouterError::NoModelsOfClass(_)
                )
            {
                RouterError::NoNonEvictingRunner(selector.into())
            } else {
                error
            }
        })?;
        let model = &plan.resolved_model;
        let candidates = self.filter_available(self.registry.with_available_model(model).await);
        let has_capacity = |runner: &ConnectedRunner| {
            runner.active_requests_for_capacity(model)
                < runner.batch_size_for_model(model).max(1) as usize
        };
        let mut eligible: Vec<_> = if allow_engine_swap {
            candidates
        } else {
            let warm: Vec<_> = candidates
                .iter()
                .filter(|r| r.has_model_or_alias(model) && has_capacity(r))
                .cloned()
                .collect();
            if warm.is_empty() {
                candidates
                    .into_iter()
                    .filter(|r| has_capacity(r) && r.can_load_without_eviction(model))
                    .collect()
            } else {
                warm
            }
        };
        // Use the existing GPU machine type; no host IDs or application rules.
        let gpu: Vec<_> = eligible
            .iter()
            .filter(|r| r.machine_type.as_deref() == Some("gpu-server"))
            .cloned()
            .collect();
        if !gpu.is_empty() {
            eligible = gpu;
        }
        if eligible.is_empty() {
            return Err(RouterError::NoNonEvictingRunner(selector.into()));
        }
        plan.runner = self.select_from_candidates(&eligible);
        plan.is_loaded = plan.runner.has_model_or_alias(model);
        Ok(plan)
    }

    /// Pin a speculative plan to a live, compatible runner. Used by the readiness
    /// race so preparation and dispatch cannot silently select different hosts.
    pub(crate) async fn speculative_plan_on(
        &self,
        selector: &str,
        runner_id: &str,
        ready_only: bool,
    ) -> Result<RoutePlan, RouterError> {
        let request = ModelRequest::parse(selector);
        let runner = self
            .registry
            .get(runner_id)
            .await
            .ok_or(RouterError::NoRunners)?;
        let resolved_model = match &request {
            ModelRequest::Specific(id) => id.clone(),
            ModelRequest::Class(ModelClass::SemanticDecisions) => self
                .models_config
                .semantic_decisions
                .first()
                .cloned()
                .ok_or(RouterError::NoRunners)?,
            ModelRequest::Class(ModelClass::Fast) => self
                .models_config
                .fast
                .iter()
                .find(|id| runner.has_available_model_or_alias(id))
                .cloned()
                .ok_or(RouterError::NoRunners)?,
            _ => return Err(RouterError::NoRunners),
        };
        let runner = self
            .filter_available(vec![runner])
            .into_iter()
            .next()
            .filter(|r| r.is_dispatchable() && r.has_available_model_or_alias(&resolved_model))
            .ok_or(RouterError::NoRunners)?;
        let local_model = runner.resolve_model_alias(&resolved_model);
        let is_loaded = runner.status.engines.iter().any(|engine| {
            engine.is_healthy
                && engine
                    .loaded_models
                    .iter()
                    .any(|id| id == &resolved_model || id == &local_model)
        });
        if ready_only && !is_loaded {
            return Err(RouterError::NoRunners);
        }
        Ok(RoutePlan {
            runner,
            resolved_model,
            is_loaded,
            requested_selector: selector.into(),
            class_hint: match request {
                ModelRequest::Class(c) => Some(c),
                _ => Some(ModelClass::SemanticDecisions),
            },
            affinity: None,
            affinity_decision: AffinityDecision::Unkeyed,
            observed_binding: None,
        })
    }

    /// Connected runners the class prefers over the one `plan` chose that could
    /// serve the class after loading a model, without evicting anything. Loading
    /// there in the background moves later requests to the preferred machine:
    /// otherwise a fallback that already has the model loaded keeps every request.
    pub(crate) async fn preferred_cold_runners(&self, plan: &RoutePlan) -> Vec<RoutePlan> {
        let Some(class) = plan.class_hint else {
            return Vec::new();
        };
        let Some(preferences) = self.routing_config.class_preferences.get(class.as_str()) else {
            return Vec::new();
        };
        let rank = |machine_type: Option<&String>| {
            machine_type
                .and_then(|machine_type| preferences.iter().position(|p| p == machine_type))
                .unwrap_or(preferences.len())
        };
        let planned = rank(plan.runner.machine_type.as_ref());
        let mut plans = Vec::new();
        for runner in self.filter_available(self.registry.operational().await) {
            if runner.id == plan.runner.id || rank(runner.machine_type.as_ref()) >= planned {
                continue;
            }
            let Some(model) = runner
                .available_models()
                .into_iter()
                .find(|model| model_serves_class(model, class, &self.models_config))
            else {
                continue;
            };
            if runner.has_model_or_alias(&model) || !runner.can_load_without_eviction(&model) {
                continue;
            }
            plans.push(RoutePlan {
                runner,
                resolved_model: model,
                is_loaded: false,
                requested_selector: plan.requested_selector.clone(),
                class_hint: Some(class),
                affinity: None,
                affinity_decision: AffinityDecision::Unkeyed,
                observed_binding: None,
            });
        }
        plans
    }

    pub(crate) async fn ready_decision_plan(&self, selector: &str) -> Option<RoutePlan> {
        let mut ready = Vec::new();
        for runner in self.registry.all().await {
            if let Ok(plan) = self.speculative_plan_on(selector, &runner.id, true).await {
                ready.push(plan);
            }
        }
        let preferences = self
            .routing_config
            .class_preferences
            .get("semantic_decisions");
        ready.sort_by_key(|plan| {
            let rank = preferences
                .and_then(|p| {
                    p.iter()
                        .position(|t| Some(t.as_str()) == plan.runner.machine_type.as_deref())
                })
                .unwrap_or(usize::MAX);
            (
                rank,
                plan.runner.active_requests.load(Ordering::SeqCst),
                plan.runner.id.clone(),
            )
        });
        ready.into_iter().next()
    }

    /// Build an affinity-aware authoritative plan for a chat request.
    pub async fn plan_chat_request(
        &self,
        model: &str,
        affinity: Option<AffinityContext>,
    ) -> Result<RoutePlan, RouterError> {
        let model_request = ModelRequest::parse(model);
        let class_hint = model_request.effective_class(&self.models_config);
        let normal = self.select_runner_for_model(model).await?;
        let Some(affinity_context) = affinity else {
            return Ok(self.route_plan_from_selection(
                model,
                class_hint,
                normal,
                None,
                AffinityDecision::Unkeyed,
                None,
            ));
        };
        if !self.routing_config.prompt_cache_affinity_enabled {
            return Ok(self.route_plan_from_selection(
                model,
                class_hint,
                normal,
                Some(affinity_context),
                AffinityDecision::Disabled,
                None,
            ));
        }

        let key = affinity_context.key();
        let now = Instant::now();
        let Some(binding) = self.affinity_store.lookup(key, now) else {
            return Ok(self.route_plan_from_selection(
                model,
                class_hint,
                normal,
                Some(affinity_context),
                AffinityDecision::New,
                None,
            ));
        };

        let bound_runner = self.valid_bound_runner(&binding, class_hint).await;
        let Some(bound_runner) = bound_runner else {
            if self.affinity_store.invalidate_if(key, binding.revision) {
                self.affinity_store
                    .metrics()
                    .record_removals(AffinityRemovalReason::BindingInvalid, 1);
            }
            return Ok(self.route_plan_from_selection(
                model,
                class_hint,
                normal,
                Some(affinity_context),
                AffinityDecision::RebindInvalid,
                None,
            ));
        };

        let normal_wait = self
            .estimated_wait_ms(&normal.runner, &normal.resolved_model, class_hint)
            .await;
        let affinity_wait = self
            .estimated_wait_ms(&bound_runner, &binding.resolved_model, class_hint)
            .await;
        let extra_wait = affinity_wait.saturating_sub(normal_wait);
        if extra_wait <= self.routing_config.prompt_cache_affinity_max_extra_wait_ms {
            Ok(RoutePlan {
                runner: bound_runner,
                resolved_model: binding.resolved_model.clone(),
                is_loaded: true,
                requested_selector: model.to_string(),
                class_hint,
                affinity: Some(affinity_context),
                affinity_decision: AffinityDecision::Reuse,
                observed_binding: Some(binding),
            })
        } else {
            Ok(self.route_plan_from_selection(
                model,
                class_hint,
                normal,
                Some(affinity_context),
                AffinityDecision::SpilloverOverloaded,
                Some(binding),
            ))
        }
    }

    pub async fn plan_queued_request(
        &self,
        requested_selector: &str,
        resolved_model: &str,
        class_hint: Option<ModelClass>,
        affinity: Option<AffinityContext>,
    ) -> Result<RoutePlan, RouterError> {
        let runner = self.select_runner_for_specific(resolved_model).await?;
        let normal = SelectedRunner {
            is_loaded: runner.has_model_or_alias(resolved_model),
            runner,
            resolved_model: resolved_model.to_string(),
        };
        let Some(context) = affinity else {
            return Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                None,
                AffinityDecision::Unkeyed,
                None,
            ));
        };
        if !self.routing_config.prompt_cache_affinity_enabled {
            return Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                Some(context),
                AffinityDecision::Disabled,
                None,
            ));
        }
        let key = context.key();
        let Some(binding) = self.affinity_store.lookup(key, Instant::now()) else {
            return Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                Some(context),
                AffinityDecision::New,
                None,
            ));
        };
        if binding.resolved_model != resolved_model {
            return Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                Some(context),
                AffinityDecision::SpilloverOverloaded,
                Some(binding),
            ));
        }
        let Some(bound_runner) = self.valid_bound_runner(&binding, class_hint).await else {
            if self.affinity_store.invalidate_if(key, binding.revision) {
                self.affinity_store
                    .metrics()
                    .record_removals(AffinityRemovalReason::BindingInvalid, 1);
            }
            return Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                Some(context),
                AffinityDecision::RebindInvalid,
                None,
            ));
        };
        let normal_wait = self
            .estimated_wait_ms(&normal.runner, resolved_model, class_hint)
            .await;
        let affinity_wait = self
            .estimated_wait_ms(&bound_runner, resolved_model, class_hint)
            .await;
        if affinity_wait.saturating_sub(normal_wait)
            <= self.routing_config.prompt_cache_affinity_max_extra_wait_ms
        {
            Ok(RoutePlan {
                runner: bound_runner,
                resolved_model: resolved_model.to_string(),
                is_loaded: true,
                requested_selector: requested_selector.to_string(),
                class_hint,
                affinity: Some(context),
                affinity_decision: AffinityDecision::Reuse,
                observed_binding: Some(binding),
            })
        } else {
            Ok(self.route_plan_from_selection(
                requested_selector,
                class_hint,
                normal,
                Some(context),
                AffinityDecision::SpilloverOverloaded,
                Some(binding),
            ))
        }
    }

    fn route_plan_from_selection(
        &self,
        requested_selector: &str,
        class_hint: Option<ModelClass>,
        selection: SelectedRunner,
        affinity: Option<AffinityContext>,
        affinity_decision: AffinityDecision,
        observed_binding: Option<AffinityBinding>,
    ) -> RoutePlan {
        RoutePlan {
            runner: selection.runner,
            resolved_model: selection.resolved_model,
            is_loaded: selection.is_loaded,
            requested_selector: requested_selector.to_string(),
            class_hint,
            affinity,
            affinity_decision,
            observed_binding,
        }
    }

    async fn valid_bound_runner(
        &self,
        binding: &AffinityBinding,
        class_hint: Option<ModelClass>,
    ) -> Option<ConnectedRunner> {
        let runner = self.registry.get(&binding.runner_id).await?;
        if runner.generation != binding.runner_generation
            || !runner.is_dispatchable()
            || !runner.has_model_or_alias(&binding.resolved_model)
            || self
                .circuit_breaker
                .as_ref()
                .is_some_and(|breaker| !breaker.is_available(&runner.id))
        {
            return None;
        }
        if let Some(class) = class_hint {
            if classify_model(&binding.resolved_model, &self.models_config) != Some(class) {
                return None;
            }
        }
        Some(runner)
    }

    async fn estimated_wait_ms(
        &self,
        runner: &ConnectedRunner,
        resolved_model: &str,
        class_hint: Option<ModelClass>,
    ) -> u64 {
        let batch_size = u64::from(runner.batch_size_for_model(resolved_model).max(1));
        let active = runner.active_requests.load(Ordering::SeqCst) as u64;
        let class_name = class_hint.or_else(|| classify_model(resolved_model, &self.models_config));
        let audit = self.audit_logger.clone();
        let all_metrics = tokio::task::spawn_blocking(move || audit.get_all_metrics())
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
        let latency_ms = class_name
            .and_then(|class| {
                all_metrics
                    .iter()
                    .find(|metric| {
                        metric.runner_id == runner.id && metric.model_class == class.as_str()
                    })
                    .and_then(|metric| metric.avg_ms())
            })
            .unwrap_or(1000.0)
            .max(0.0) as u64;
        (active / batch_size).saturating_mul(latency_ms)
    }

    /// Atomically re-check that a selected runner is still enabled before
    /// taking capacity. A state change that happened after planning must not
    /// receive new work.
    async fn reserve_current(
        &self,
        runner_id: &str,
        generation: u64,
        model: Option<&str>,
        require_loaded: bool,
    ) -> Result<(ConnectedRunner, CapacityReservation), RouterError> {
        self.registry
            .reserve_if_dispatchable(runner_id, generation, model, require_loaded)
            .await
            .ok_or(RouterError::StalePlan)
    }

    pub async fn reserve_plan(&self, mut plan: RoutePlan) -> Result<ReservedRoute, RouterError> {
        let current = self
            .registry
            .get(&plan.runner.id)
            .await
            .ok_or(RouterError::StalePlan)?;
        if current.generation != plan.runner.generation
            || !current.is_dispatchable()
            || !(current.has_model_or_alias(&plan.resolved_model)
                || current.has_available_model_or_alias(&plan.resolved_model))
            || self
                .circuit_breaker
                .as_ref()
                .is_some_and(|breaker| !breaker.is_available(&current.id))
        {
            return Err(RouterError::StalePlan);
        }

        if let Some(context) = &plan.affinity {
            let key = context.key();
            match plan.affinity_decision {
                AffinityDecision::New | AffinityDecision::RebindInvalid => {
                    let (binding, inserted) = self.affinity_store.bind_if_absent(
                        key,
                        current.id.clone(),
                        current.generation,
                        plan.resolved_model.clone(),
                        Instant::now(),
                    );
                    if !inserted
                        && (binding.runner_id != current.id
                            || binding.runner_generation != current.generation
                            || binding.resolved_model != plan.resolved_model)
                    {
                        return Err(RouterError::StalePlan);
                    }
                    plan.observed_binding = Some(binding);
                }
                AffinityDecision::Reuse => {
                    let binding = plan
                        .observed_binding
                        .as_ref()
                        .ok_or(RouterError::StalePlan)?;
                    if !self
                        .affinity_store
                        .touch_if(key, binding.revision, Instant::now())
                    {
                        return Err(RouterError::StalePlan);
                    }
                }
                AffinityDecision::SpilloverOverloaded => {
                    let binding = plan
                        .observed_binding
                        .as_ref()
                        .ok_or(RouterError::StalePlan)?;
                    if self
                        .affinity_store
                        .lookup(key, Instant::now())
                        .map(|current| current.revision)
                        != Some(binding.revision)
                    {
                        return Err(RouterError::StalePlan);
                    }
                }
                AffinityDecision::Disabled | AffinityDecision::Unkeyed => {}
            }
        }
        let Some((current, reservation)) = self
            .registry
            .reserve_if_dispatchable(
                &current.id,
                current.generation,
                Some(&plan.resolved_model),
                false,
            )
            .await
        else {
            return Err(RouterError::StalePlan);
        };
        if plan.affinity.is_some() && plan.affinity_decision != AffinityDecision::Unkeyed {
            self.affinity_store
                .metrics()
                .record_decision(plan.affinity_decision.as_str());
        }
        plan.runner = current;
        Ok(ReservedRoute {
            plan,
            _reservation: reservation,
        })
    }

    pub async fn execute_chat_plan<Req, Resp>(
        &self,
        reserved: ReservedRoute,
        request: &Req,
    ) -> Result<RoutedResponse<Resp>, RouterError>
    where
        Req: Serialize + Clone,
        Resp: DeserializeOwned,
    {
        let ReservedRoute { plan, _reservation } = reserved;
        let runner_id = plan.runner.id.clone();
        let resolved_model = plan.resolved_model.clone();
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert(
                "model".to_string(),
                serde_json::Value::String(plan.runner.resolve_model_alias(&resolved_model)),
            );
            object.remove("prompt_cache_key");
            if plan.runner.prompt_cache_accepts_key(&resolved_model) {
                if let Some(affinity) = &plan.affinity {
                    object.insert(
                        "prompt_cache_key".to_string(),
                        serde_json::Value::String(affinity.runner_cache_key()),
                    );
                }
            }
        }
        let response = self
            .proxy_request_value(&plan.runner, "/v1/chat/completions", request_value)
            .await;
        self.record_chat_result(&plan, response.is_ok());
        drop(_reservation);
        Ok(RoutedResponse {
            model_revision: plan.runner.model_revision(&resolved_model),
            response: response?,
            runner_id,
            resolved_model,
        })
    }

    pub async fn execute_chat_stream_plan<Req>(
        &self,
        reserved: ReservedRoute,
        request: &Req,
    ) -> Result<RoutedStream, RouterError>
    where
        Req: Serialize + Clone,
    {
        let ReservedRoute { plan, _reservation } = reserved;
        let mut request_value = serde_json::to_value(request)
            .map_err(|error| RouterError::ConnectionFailed(error.to_string()))?;
        if let Some(object) = request_value.as_object_mut() {
            object.insert(
                "model".to_string(),
                serde_json::Value::String(plan.runner.resolve_model_alias(&plan.resolved_model)),
            );
            object.remove("prompt_cache_key");
            if plan.runner.prompt_cache_accepts_key(&plan.resolved_model) {
                if let Some(affinity) = &plan.affinity {
                    object.insert(
                        "prompt_cache_key".to_string(),
                        serde_json::Value::String(affinity.runner_cache_key()),
                    );
                }
            }
        }
        let response = self
            .proxy_request_raw_value(&plan.runner, "/v1/chat/completions", request_value)
            .await;
        self.record_chat_result(&plan, response.is_ok());
        Ok(RoutedStream {
            model_revision: plan.runner.model_revision(&plan.resolved_model),
            response: response?,
            runner_id: plan.runner.id,
            resolved_model: plan.resolved_model,
            reservation: _reservation,
        })
    }

    fn record_chat_result(&self, plan: &RoutePlan, success: bool) {
        if let Some(breaker) = &self.circuit_breaker {
            if success {
                breaker.record_success(&plan.runner.id);
            } else {
                breaker.record_failure(&plan.runner.id);
            }
        }
        if !success {
            if let (Some(context), Some(binding)) = (&plan.affinity, &plan.observed_binding) {
                if self
                    .affinity_store
                    .invalidate_if(context.key(), binding.revision)
                {
                    self.affinity_store
                        .metrics()
                        .record_removals(AffinityRemovalReason::DispatchFailed, 1);
                }
            }
        }
    }

    /// Select a runner for the given model string.
    ///
    /// Handles both specific model requests and class requests.
    async fn select_runner_for_model(&self, model: &str) -> Result<SelectedRunner, RouterError> {
        let model_request = ModelRequest::parse(model);

        match model_request {
            ModelRequest::Specific(model_id) => {
                let runner = self.select_runner_for_specific(&model_id).await?;
                let is_loaded = runner.has_model_or_alias(&model_id);
                Ok(SelectedRunner {
                    runner,
                    resolved_model: model_id,
                    is_loaded,
                })
            }
            ModelRequest::Class(class) => self.select_runner_for_class(class).await,
        }
    }

    /// Filter out runners whose circuit breaker is open.
    fn filter_available(&self, runners: Vec<ConnectedRunner>) -> Vec<ConnectedRunner> {
        if let Some(cb) = &self.circuit_breaker {
            runners
                .into_iter()
                .filter(|r| cb.is_available(&r.id))
                .collect()
        } else {
            runners
        }
    }

    async fn select_runner_for_ocr(
        &self,
        mode: simple_ai_common::OcrMode,
    ) -> Result<ConnectedRunner, RouterError> {
        let candidates: Vec<ConnectedRunner> = self
            .filter_available(self.registry.operational().await)
            .into_iter()
            .filter(|r| r.has_ocr_mode(mode))
            .collect();

        if candidates.is_empty() {
            return Err(RouterError::NoRunnersWithCapability(format!(
                "{}:{:?}",
                Capability::Ocr,
                mode
            )));
        }

        Ok(self.select_from_candidates(&candidates))
    }

    /// Select a runner for a specific model.
    async fn select_runner_for_specific(
        &self,
        model_id: &str,
    ) -> Result<ConnectedRunner, RouterError> {
        let with_model = self.filter_available(self.registry.with_model(model_id).await);
        if with_model.is_empty() {
            let compatible =
                self.filter_available(self.registry.with_available_model(model_id).await);
            if compatible.is_empty() {
                return Err(RouterError::NoRunners);
            }
            return Ok(self.select_from_candidates(&compatible));
        }
        Ok(self.select_from_candidates(&with_model))
    }

    /// Select a runner for a model class.
    ///
    /// Finds runners that have models of the requested class and picks one.
    async fn select_runner_for_class(
        &self,
        class: ModelClass,
    ) -> Result<SelectedRunner, RouterError> {
        if self
            .routing_config
            .wake_preferred_classes
            .iter()
            .any(|configured| configured.eq_ignore_ascii_case(class.as_str()))
        {
            let preferred = match class {
                ModelClass::Big => self.models_config.big.first(),
                ModelClass::Fast => self.models_config.fast.first(),
                ModelClass::EmbedSmall => self.models_config.embed_small.first(),
                ModelClass::EmbedLarge => self.models_config.embed_large.first(),
                ModelClass::AudioEmbeddings => self.models_config.audio_embeddings.first(),
                ModelClass::Tts => self.models_config.tts.first(),
                ModelClass::Vision => self.models_config.vision.first(),
                ModelClass::Translate => self.models_config.translate.first(),
                ModelClass::Summarize => self.models_config.summarize.first(),
                ModelClass::Tag => self.models_config.tag.first(),
                ModelClass::Tagger => self.models_config.tagger.first(),
                ModelClass::TextClassification => self.models_config.text_classification.first(),
                ModelClass::SemanticDecisions => self.models_config.semantic_decisions.first(),
                ModelClass::InformationExtraction => {
                    self.models_config.information_extraction.first()
                }
            };
            if let Some(model_id) = preferred {
                let runner = self.select_runner_for_specific(model_id).await?;
                let is_loaded = runner.has_model_or_alias(model_id);
                return Ok(SelectedRunner {
                    runner,
                    resolved_model: model_id.clone(),
                    is_loaded,
                });
            }
        }
        let operational = self.filter_available(self.registry.operational().await);
        if operational.is_empty() {
            return Err(RouterError::NoRunners);
        }

        // Prefer runners that already have a matching model loaded before considering cold loads.
        let mut loaded_candidates: Vec<(ConnectedRunner, String)> = Vec::new();
        let mut free_candidates: Vec<(ConnectedRunner, String)> = Vec::new();
        let mut eviction_candidates: Vec<(ConnectedRunner, String)> = Vec::new();

        for runner in &operational {
            let models: Vec<_> = runner
                .status
                .engines
                .iter()
                .flat_map(|e| e.available_models.iter())
                .collect();
            for model in models {
                if model_serves_class(&model.id, class, &self.models_config) {
                    let target = if runner.has_model_or_alias(&model.id) {
                        &mut loaded_candidates
                    } else if runner.has_resource_conflict_for_model(&model.id) {
                        &mut eviction_candidates
                    } else {
                        &mut free_candidates
                    };
                    target.push((runner.clone(), model.id.clone()));
                    break; // One model per runner is enough
                }
            }
        }

        let is_loaded = !loaded_candidates.is_empty();
        let candidates_with_models = if is_loaded {
            loaded_candidates
        } else if !free_candidates.is_empty() {
            free_candidates
        } else {
            eviction_candidates
        };

        if candidates_with_models.is_empty() {
            return Err(RouterError::NoModelsOfClass(class.to_string()));
        }

        // Select using load balancing
        let idx = match self.strategy {
            LoadBalanceStrategy::RoundRobin => {
                self.round_robin_counter.fetch_add(1, Ordering::Relaxed)
                    % candidates_with_models.len()
            }
            LoadBalanceStrategy::Random => {
                use std::collections::hash_map::RandomState;
                use std::hash::{BuildHasher, Hasher};
                let hasher = RandomState::new().build_hasher();
                hasher.finish() as usize % candidates_with_models.len()
            }
            LoadBalanceStrategy::PreferMachineType => {
                // Prefer GPU runners for big models
                candidates_with_models
                    .iter()
                    .position(|(r, _)| r.machine_type.as_deref() == Some("gpu-server"))
                    .unwrap_or(0)
            }
            LoadBalanceStrategy::SmartRouting => {
                self.select_smart_routing(&candidates_with_models, class)
                    .await
            }
        };

        let (runner, resolved_model) = candidates_with_models.into_iter().nth(idx).unwrap();
        tracing::info!(
            "Selected runner {} with model {} for class:{} (strategy: {:?})",
            runner.id,
            resolved_model,
            class,
            self.strategy
        );

        Ok(SelectedRunner {
            runner,
            resolved_model,
            is_loaded,
        })
    }

    /// Select runner using smart routing with preference, queue, and latency scoring.
    ///
    /// Score = (pref_weight * preference_score) + (queue_weight * queue_score) + (latency_weight * latency_score)
    /// Lower score is better.
    async fn select_smart_routing(
        &self,
        candidates: &[(ConnectedRunner, String)],
        class: ModelClass,
    ) -> usize {
        let class_name = class.as_str();
        // Get class preferences (ordered list of preferred machine types)
        let preferences = self.routing_config.class_preferences.get(class_name);
        let all_operational = self.registry.operational().await;

        // Collect all runner metrics for scoring
        let audit = self.audit_logger.clone();
        let all_metrics = tokio::task::spawn_blocking(move || audit.get_all_metrics())
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();

        let mut scored: Vec<(usize, f64)> = candidates
            .iter()
            .enumerate()
            .map(|(idx, (runner, resolved_model))| {
                let score = self.score_runner(
                    runner,
                    resolved_model,
                    class_name,
                    preferences,
                    &all_metrics,
                    &all_operational,
                );
                (idx, score)
            })
            .collect();

        // Sort by score (ascending - lower is better)
        scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let (best_idx, best_score) = scored[0];
        let best_runner = &candidates[best_idx].0;
        tracing::info!(
            "SmartRouting selected runner {} with score {:.2} (active_requests: {}, machine_type: {:?})",
            best_runner.id,
            best_score,
            best_runner.active_requests.load(Ordering::SeqCst),
            best_runner.machine_type
        );

        best_idx
    }

    /// Score a runner for smart routing.
    ///
    /// Lower score is better.
    fn score_runner(
        &self,
        runner: &ConnectedRunner,
        resolved_model: &str,
        class_name: &str,
        preferences: Option<&Vec<String>>,
        all_metrics: &[RunnerMetricRow],
        all_operational: &[ConnectedRunner],
    ) -> f64 {
        // Ensure pref_weight is non-negative even if queue_weight + latency_weight > 1.0
        let pref_weight =
            (1.0 - self.routing_config.queue_weight - self.routing_config.latency_weight).max(0.0);
        // 1. Machine preference score (0.0 = first choice, 1.0 = second choice, etc.)
        let pref_score = if let Some(prefs) = preferences {
            if let Some(machine_type) = &runner.machine_type {
                prefs
                    .iter()
                    .position(|p| p == machine_type)
                    .map(|pos| pos as f64)
                    .unwrap_or(prefs.len() as f64) // Not in list = worst preference
            } else {
                prefs.len() as f64 // No machine type = worst preference
            }
        } else {
            0.0 // No preferences configured = neutral
        };

        // 2. Capacity-normalized queue pressure. Comparing raw active-request
        // counts underfills high-parallelism runners and overloads single-slot
        // runners when a model is available on both.
        let active_requests = runner.active_requests_for_capacity(resolved_model) as f64;
        let model_capacity = runner.batch_size_for_model(resolved_model).max(1) as f64;
        let queue_score = active_requests / model_capacity;

        // 3. Latency score (average latency in seconds, or 1.0 if no data)
        let latency_score = all_metrics
            .iter()
            .find(|m| m.runner_id == runner.id && m.model_class == class_name)
            .and_then(|m| m.avg_ms())
            .map(|avg_ms| avg_ms / 1000.0) // Convert to seconds
            .unwrap_or(1.0); // Default to 1.0 if no data

        // 4. Scarcity penalty: preserve runners that uniquely cover other classes/models.
        // An explicit preference for this class outranks that heuristic: otherwise a
        // preferred machine that also serves other classes alone (the RTX) never wins.
        let explicitly_preferred = preferences.is_some_and(|prefs| {
            runner
                .machine_type
                .as_ref()
                .is_some_and(|machine_type| prefs.contains(machine_type))
        });
        let scarcity_penalty = if explicitly_preferred {
            0.0
        } else {
            self.scarcity_penalty(runner, class_name, all_operational)
        };

        // Combined score
        let score = (pref_weight * pref_score)
            + (self.routing_config.queue_weight * queue_score)
            + (self.routing_config.latency_weight * latency_score)
            + scarcity_penalty;

        tracing::debug!(
            "Runner {} score: {:.2} (pref={:.2}*{:.2}, queue_pressure={:.2}*{:.2}, active={}, capacity={}, latency={:.2}*{:.2}, scarcity={:.2})",
            runner.id,
            score,
            pref_weight,
            pref_score,
            self.routing_config.queue_weight,
            queue_score,
            active_requests,
            model_capacity,
            self.routing_config.latency_weight,
            latency_score,
            scarcity_penalty
        );

        score
    }

    fn scarcity_penalty(
        &self,
        runner: &ConnectedRunner,
        requested_class: &str,
        all_operational: &[ConnectedRunner],
    ) -> f64 {
        let mut penalty = 0.0;

        for model_id in runner.available_models() {
            let Some(model_class) = classify_model(&model_id, &self.models_config) else {
                continue;
            };
            if model_class.as_str() == requested_class {
                continue;
            }

            let supported_elsewhere = all_operational.iter().any(|other| {
                other.id != runner.id
                    && other.available_models().iter().any(|other_model| {
                        classify_model(other_model, &self.models_config) == Some(model_class)
                    })
            });

            if !supported_elsewhere {
                penalty += 2.0;
            }
        }

        penalty
    }

    /// Select a runner for the request (legacy method for backward compatibility).
    #[allow(dead_code)]
    async fn select_runner(&self, model: Option<&str>) -> Result<ConnectedRunner, RouterError> {
        let candidates = if let Some(model_id) = model {
            let with_model = self.registry.with_model(model_id).await;
            if with_model.is_empty() {
                let compatible = self.registry.with_available_model(model_id).await;
                if compatible.is_empty() {
                    return Err(RouterError::NoRunners);
                }
                return Ok(self.select_from_candidates(&compatible));
            }
            with_model
        } else {
            let operational = self.registry.operational().await;
            if operational.is_empty() {
                return Err(RouterError::NoRunners);
            }
            operational
        };

        Ok(self.select_from_candidates(&candidates))
    }

    /// Select one runner from candidates based on strategy.
    fn select_from_candidates(&self, candidates: &[ConnectedRunner]) -> ConnectedRunner {
        match self.strategy {
            LoadBalanceStrategy::RoundRobin => {
                let idx = self.round_robin_counter.fetch_add(1, Ordering::Relaxed);
                candidates[idx % candidates.len()].clone()
            }
            LoadBalanceStrategy::Random => {
                use std::collections::hash_map::RandomState;
                use std::hash::{BuildHasher, Hasher};
                let hasher = RandomState::new().build_hasher();
                let idx = hasher.finish() as usize % candidates.len();
                candidates[idx].clone()
            }
            LoadBalanceStrategy::PreferMachineType => {
                // Prefer GPU runners
                candidates
                    .iter()
                    .find(|r| r.machine_type.as_deref() == Some("gpu-server"))
                    .or_else(|| candidates.first())
                    .cloned()
                    .unwrap()
            }
            LoadBalanceStrategy::SmartRouting => {
                // For non-class requests, use queue-based selection
                // Find runner with fewest active requests
                candidates
                    .iter()
                    .min_by_key(|r| r.active_requests.load(Ordering::SeqCst))
                    .cloned()
                    .unwrap()
            }
        }
    }

    fn validate_chat_format(
        runner: &ConnectedRunner,
        path: &str,
        request: &serde_json::Value,
    ) -> Result<(), RouterError> {
        if path != "/v1/chat/completions"
            || request
                .get("response_format")
                .is_none_or(serde_json::Value::is_null)
        {
            return Ok(());
        }
        let model = request
            .get("model")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let engines: Vec<_> = runner
            .status
            .engines
            .iter()
            .filter(|engine| {
                engine
                    .available_models
                    .iter()
                    .any(|m| m.id.eq_ignore_ascii_case(model))
                    || engine
                        .loaded_models
                        .iter()
                        .any(|m| m.eq_ignore_ascii_case(model))
            })
            .collect();
        if engines.is_empty()
            || engines
                .iter()
                .any(|engine| !matches!(engine.engine_type.as_str(), "vllm" | "tag" | "tagger"))
        {
            return Err(RouterError::RunnerError {
                status: 400,
                body: "response_format requires a vLLM-backed chat model".into(),
            });
        }
        Ok(())
    }

    /// Proxy a request with a JSON Value body and deserialize the response.
    /// A connect failure means the host is not there, whatever its WebSocket
    /// says: drop that registration so planning stops choosing it and the wake
    /// path can bring it back. A live runner reconnects on its next heartbeat.
    async fn send_error(&self, runner: &ConnectedRunner, error: reqwest::Error) -> RouterError {
        if !error.is_connect() {
            return RouterError::ConnectionFailed(error.to_string());
        }
        let message = error.to_string();
        tracing::warn!(runner = %runner.id, error = %message, "Runner unreachable; dropping its registration until it reconnects");
        self.registry
            .unregister_connection(&runner.id, runner.generation)
            .await;
        RouterError::RunnerUnreachable(message)
    }

    async fn proxy_request_value<Resp>(
        &self,
        runner: &ConnectedRunner,
        path: &str,
        request: serde_json::Value,
    ) -> Result<Resp, RouterError>
    where
        Resp: DeserializeOwned,
    {
        Self::validate_chat_format(runner, path, &request)?;
        let base_url = runner
            .http_base_url
            .as_ref()
            .ok_or_else(|| RouterError::ConnectionFailed("Runner has no HTTP URL".to_string()))?;

        let url = format!("{}{}", base_url, path);
        tracing::debug!("Proxying request to {} (runner: {})", url, runner.id);

        let proxy_request_id = uuid::Uuid::new_v4().to_string();
        tracing::info!(%proxy_request_id, runner_id = %runner.id, model = ?request.get("model"), "Dispatching runner request");
        let proxy_started = std::time::Instant::now();
        let response = self
            .http_client
            .post(&url)
            .header("x-request-id", &proxy_request_id)
            .header(
                "x-simple-ai-deadline",
                (chrono::Utc::now().timestamp_millis()
                    + if path == "/v1/decisions" {
                        960_000
                    } else {
                        300_000
                    })
                .to_string(),
            )
            .timeout(std::time::Duration::from_secs(if path == "/v1/decisions" {
                960
            } else {
                300
            }))
            .json(&request)
            .send()
            .await;
        let response = match response {
            Ok(response) => response,
            Err(error) => return Err(self.send_error(runner, error).await),
        };

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(RouterError::RunnerError {
                status: status.as_u16(),
                body,
            });
        }

        let result = response.json().await.map_err(RouterError::RequestFailed);
        tracing::info!(%proxy_request_id, elapsed_ms = proxy_started.elapsed().as_millis() as u64,
            success = result.is_ok(), "Gateway runner response complete");
        result
    }

    /// Proxy a request with a JSON Value body and return the raw response (for streaming).
    async fn proxy_request_raw_value(
        &self,
        runner: &ConnectedRunner,
        path: &str,
        request: serde_json::Value,
    ) -> Result<reqwest::Response, RouterError> {
        Self::validate_chat_format(runner, path, &request)?;
        let base_url = runner
            .http_base_url
            .as_ref()
            .ok_or_else(|| RouterError::ConnectionFailed("Runner has no HTTP URL".to_string()))?;

        let url = format!("{}{}", base_url, path);
        tracing::debug!(
            "Proxying streaming request to {} (runner: {})",
            url,
            runner.id
        );

        let proxy_request_id = uuid::Uuid::new_v4().to_string();
        tracing::info!(%proxy_request_id, runner_id = %runner.id, model = ?request.get("model"), "Dispatching runner stream");
        let response = self
            .streaming_http_client
            .post(&url)
            .header("x-request-id", &proxy_request_id)
            .json(&request)
            .send()
            .await;
        let response = match response {
            Ok(response) => response,
            Err(error) => return Err(self.send_error(runner, error).await),
        };

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(RouterError::RunnerError {
                status: status.as_u16(),
                body,
            });
        }

        Ok(response)
    }

    async fn proxy_multipart<Resp>(
        &self,
        runner: &ConnectedRunner,
        path: &str,
        form: reqwest::multipart::Form,
    ) -> Result<Resp, RouterError>
    where
        Resp: DeserializeOwned,
    {
        let base_url = runner
            .http_base_url
            .as_ref()
            .ok_or_else(|| RouterError::ConnectionFailed("Runner has no HTTP URL".to_string()))?;

        let url = format!("{}{}", base_url, path);
        tracing::debug!(
            "Proxying multipart request to {} (runner: {})",
            url,
            runner.id
        );

        let response = self.http_client.post(&url).multipart(form).send().await;
        let response = match response {
            Ok(response) => response,
            Err(error) => return Err(self.send_error(runner, error).await),
        };

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(RouterError::RunnerError {
                status: status.as_u16(),
                body,
            });
        }

        response.json().await.map_err(RouterError::RequestFailed)
    }
}

/// Model entry for /v1/models response.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub object: String,
    pub owned_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<simple_ai_common::ReasoningCapabilities>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use simple_ai_common::{
        ChatCompletionRequest, ChatCompletionResponse, ChatMessage, EngineStatus, ModelInfo,
        PromptCacheCapabilities, PromptCacheScope, RunnerHealth, RunnerStatus,
    };
    use simple_server::web::{extract::State, routing::post, Json, Router};
    use std::sync::Mutex;
    use tokio::sync::mpsc;

    fn create_test_status(models: Vec<String>) -> RunnerStatus {
        create_test_status_with_batch(models, 1)
    }

    fn create_test_status_with_batch(models: Vec<String>, batch_size: u32) -> RunnerStatus {
        RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            engines: vec![EngineStatus {
                engine_type: "test".to_string(),
                resource_group: None,
                is_healthy: true,
                version: None,
                loaded_models: models.clone(),
                available_models: models
                    .into_iter()
                    .map(|id| ModelInfo {
                        revision: None,
                        id: id.clone(),
                        name: id.clone(),
                        size_bytes: None,
                        parameter_count: None,
                        context_length: None,
                        quantization: None,
                        modified_at: None,
                        reasoning: None,
                    })
                    .collect(),
                error: None,
                batch_size,
                prompt_cache: None,
            }],
            metrics: None,
            model_aliases: std::collections::HashMap::new(),
        }
    }

    fn create_test_router(registry: Arc<RunnerRegistry>) -> InferenceRouter {
        let test_db_path = ":memory:";
        let audit_logger = Arc::new(AuditLogger::new(test_db_path).unwrap());
        InferenceRouter::with_strategy(
            registry,
            LoadBalanceStrategy::RoundRobin,
            crate::config::ModelsConfig::default(),
            crate::config::RoutingConfig::default(),
            audit_logger,
        )
    }

    async fn capture_chat_body(
        State(captured): State<Arc<Mutex<Option<serde_json::Value>>>>,
        Json(body): Json<serde_json::Value>,
    ) -> Json<ChatCompletionResponse> {
        *captured.lock().unwrap() = Some(body);
        Json(ChatCompletionResponse::new(
            "model-a".to_string(),
            ChatMessage {
                role: "assistant".to_string(),
                content: Some("ok".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            },
            Some("stop".to_string()),
        ))
    }

    #[tokio::test]
    async fn test_select_runner_no_runners() {
        let registry = Arc::new(RunnerRegistry::new());
        let router = create_test_router(registry);

        let result = router.select_runner(Some("model")).await;
        assert!(matches!(result, Err(RouterError::NoRunners)));
    }

    #[test]
    fn runner_client_error_preserves_http_status() {
        let error = RouterError::RunnerError {
            status: 400,
            body: "context length exceeded".to_string(),
        };
        assert_eq!(
            error.client_status(),
            simple_server::web::http::StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn runner_server_error_remains_internal_server_error() {
        let error = RouterError::RunnerError {
            status: 503,
            body: "unavailable".to_string(),
        };
        assert_eq!(
            error.client_status(),
            simple_server::web::http::StatusCode::INTERNAL_SERVER_ERROR
        );
    }

    #[test]
    fn no_enabled_runner_is_a_service_unavailable() {
        let error = RouterError::NoEnabledRunner("fast".to_string());
        assert_eq!(
            error.client_status(),
            simple_server::web::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert!(error
            .to_string()
            .contains("No enabled runner for class fast"));
        assert_eq!(
            RouterError::NoRunners.client_status(),
            simple_server::web::http::StatusCode::SERVICE_UNAVAILABLE
        );
    }

    #[tokio::test]
    async fn decision_dispatch_rechecks_state_after_planning() {
        use crate::runner_state::RunnerState;

        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model-a".to_string()]),
                Some("http://127.0.0.1:1".to_string()),
                tx,
                None,
            )
            .await;
        let router = create_test_router(registry.clone());
        let plan = router.plan_request("model-a").await.unwrap();

        registry.set_state("runner-1", RunnerState::Disabled).await;
        let request = simple_ai_common::DecisionRequest {
            model: "model-a".to_string(),
            state: serde_json::Value::Null,
            questions: vec![],
        };
        let error = router.decision(&plan, &request).await.unwrap_err();

        assert!(matches!(error, RouterError::StalePlan));
        assert_eq!(registry.get_active_requests("runner-1").await, 0);
    }

    #[tokio::test]
    async fn test_select_runner_with_model() {
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["llama3".to_string()]),
                Some("http://localhost:8080".to_string()),
                tx,
                None,
            )
            .await;

        let router = create_test_router(registry);
        let result = router.select_runner(Some("llama3")).await;

        assert!(result.is_ok());
        assert_eq!(result.unwrap().id, "runner-1");
    }

    #[tokio::test]
    async fn test_select_runner_round_robin() {
        let registry = Arc::new(RunnerRegistry::new());

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                Some("http://host1:8080".to_string()),
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status(vec!["model".to_string()]),
                Some("http://host2:8080".to_string()),
                tx2,
                None,
            )
            .await;

        let router = create_test_router(registry);

        // Round-robin should alternate
        let r1 = router.select_runner(Some("model")).await.unwrap();
        let r2 = router.select_runner(Some("model")).await.unwrap();

        // They should be different (round robin)
        assert_ne!(r1.id, r2.id);
    }

    #[tokio::test]
    async fn test_list_models() {
        let registry = Arc::new(RunnerRegistry::new());

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                None,
                create_test_status(vec!["model-a".to_string(), "model-b".to_string()]),
                None,
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                None,
                create_test_status(vec!["model-a".to_string(), "model-c".to_string()]),
                None,
                tx2,
                None,
            )
            .await;

        let router = create_test_router(registry);
        let models = router.list_models().await.unwrap();

        assert_eq!(models.len(), 3);
        assert!(models.iter().any(|m| m.id == "model-a"));
        assert!(models.iter().any(|m| m.id == "model-b"));
        assert!(models.iter().any(|m| m.id == "model-c"));
    }

    #[tokio::test]
    async fn test_smart_routing_prefers_machine_type() {
        let registry = Arc::new(RunnerRegistry::new());

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        // Register two runners with different machine types
        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                Some("halo".to_string()),
                create_test_status(vec!["llama3:8b".to_string()]),
                Some("http://host1:8080".to_string()),
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                Some("gpu-server".to_string()),
                create_test_status(vec!["llama3:8b".to_string()]),
                Some("http://host2:8080".to_string()),
                tx2,
                None,
            )
            .await;

        // Create routing config that prefers gpu-server for fast models
        let mut class_preferences = std::collections::HashMap::new();
        class_preferences.insert(
            "fast".to_string(),
            vec!["gpu-server".to_string(), "halo".to_string()],
        );

        let routing_config = crate::config::RoutingConfig {
            class_preferences,
            queue_weight: 0.1,
            latency_weight: 0.1,
            speculative_wake_enabled: false,
            speculative_wake_targets: std::collections::HashMap::new(),
            ..Default::default()
        };

        let models_config = crate::config::ModelsConfig {
            fast: vec!["llama3:8b".to_string()],
            ..Default::default()
        };

        let test_db_path = ":memory:";
        let audit_logger = Arc::new(AuditLogger::new(test_db_path).unwrap());
        let router = InferenceRouter::new(registry, models_config, routing_config, audit_logger);

        // Smart routing should prefer gpu-server
        let result = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(result.runner.machine_type, Some("gpu-server".to_string()));
    }

    #[tokio::test]
    async fn test_smart_routing_prefers_free_accelerator_over_machine_type() {
        fn model(id: &str) -> ModelInfo {
            ModelInfo {
                revision: None,
                id: id.to_string(),
                name: id.to_string(),
                size_bytes: None,
                parameter_count: None,
                context_length: None,
                quantization: None,
                modified_at: None,
                reasoning: None,
            }
        }

        let status = |occupied: bool| RunnerStatus {
            health: RunnerHealth::Healthy,
            capabilities: vec![],
            engines: vec![
                EngineStatus {
                    engine_type: "vllm".to_string(),
                    resource_group: Some("cuda:0".to_string()),
                    is_healthy: true,
                    version: None,
                    loaded_models: occupied
                        .then(|| "other-model".to_string())
                        .into_iter()
                        .collect(),
                    available_models: vec![model("other-model")],
                    error: None,
                    batch_size: 1,
                    prompt_cache: None,
                },
                EngineStatus {
                    engine_type: "llama_cpp".to_string(),
                    resource_group: Some("cuda:0".to_string()),
                    is_healthy: true,
                    version: None,
                    loaded_models: vec![],
                    available_models: vec![model("fast-model")],
                    error: None,
                    batch_size: 1,
                    prompt_cache: None,
                },
            ],
            metrics: None,
            model_aliases: std::collections::HashMap::new(),
        };

        let registry = Arc::new(RunnerRegistry::new());
        let (rtx_tx, _) = mpsc::channel(32);
        let (halo_tx, _) = mpsc::channel(32);
        registry
            .register(
                "rtx".to_string(),
                "RTX".to_string(),
                Some("gpu-server".to_string()),
                status(true),
                Some("http://rtx:8080".to_string()),
                rtx_tx,
                None,
            )
            .await;
        registry
            .register(
                "halo".to_string(),
                "Halo".to_string(),
                Some("halo".to_string()),
                status(false),
                Some("http://halo:8080".to_string()),
                halo_tx,
                None,
            )
            .await;

        let routing_config = crate::config::RoutingConfig {
            class_preferences: std::collections::HashMap::from([(
                "fast".to_string(),
                vec!["gpu-server".to_string(), "halo".to_string()],
            )]),
            ..Default::default()
        };
        let models_config = crate::config::ModelsConfig {
            fast: vec!["fast-model".to_string()],
            ..Default::default()
        };
        let test_db_path = ":memory:";
        let router = InferenceRouter::new(
            registry,
            models_config,
            routing_config,
            Arc::new(AuditLogger::new(test_db_path).unwrap()),
        );

        let result = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(result.runner.id, "halo");
    }

    #[tokio::test]
    async fn test_smart_routing_considers_queue_depth() {
        let registry = Arc::new(RunnerRegistry::new());

        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                Some("gpu-server".to_string()),
                create_test_status(vec!["llama3:8b".to_string()]),
                Some("http://host1:8080".to_string()),
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-2".to_string(),
                "Runner 2".to_string(),
                Some("gpu-server".to_string()),
                create_test_status(vec!["llama3:8b".to_string()]),
                Some("http://host2:8080".to_string()),
                tx2,
                None,
            )
            .await;

        // Add 5 active requests to runner-1
        for _ in 0..5 {
            registry.increment_requests("runner-1").await;
        }

        // Create routing config with high queue weight
        let routing_config = crate::config::RoutingConfig {
            class_preferences: std::collections::HashMap::new(),
            queue_weight: 0.8,
            latency_weight: 0.1,
            speculative_wake_enabled: false,
            speculative_wake_targets: std::collections::HashMap::new(),
            ..Default::default()
        };

        let models_config = crate::config::ModelsConfig {
            fast: vec!["llama3:8b".to_string()],
            ..Default::default()
        };

        let test_db_path = ":memory:";
        let audit_logger = Arc::new(AuditLogger::new(test_db_path).unwrap());
        let router = InferenceRouter::new(registry, models_config, routing_config, audit_logger);

        // Smart routing should prefer runner-2 (fewer active requests)
        let result = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(result.runner.id, "runner-2");
    }

    #[tokio::test]
    async fn test_smart_routing_normalizes_queue_depth_by_model_capacity() {
        let registry = Arc::new(RunnerRegistry::new());
        let model = "llama3:8b".to_string();
        let (small_tx, _) = mpsc::channel(32);
        let (large_tx, _) = mpsc::channel(32);

        registry
            .register(
                "small".to_string(),
                "Small runner".to_string(),
                Some("gpu-server".to_string()),
                create_test_status_with_batch(vec![model.clone()], 2),
                Some("http://small:8080".to_string()),
                small_tx,
                None,
            )
            .await;
        registry
            .register(
                "large".to_string(),
                "Large runner".to_string(),
                Some("gpu-server".to_string()),
                create_test_status_with_batch(vec![model.clone()], 32),
                Some("http://large:8080".to_string()),
                large_tx,
                None,
            )
            .await;

        // Raw depth is higher on the large runner, but it is using only 25%
        // of its model capacity versus 50% on the small runner.
        registry.increment_requests("small").await;
        for _ in 0..8 {
            registry.increment_requests("large").await;
        }

        let routing_config = crate::config::RoutingConfig {
            class_preferences: std::collections::HashMap::new(),
            queue_weight: 1.0,
            latency_weight: 0.0,
            speculative_wake_enabled: false,
            speculative_wake_targets: std::collections::HashMap::new(),
            ..Default::default()
        };
        let models_config = crate::config::ModelsConfig {
            fast: vec![model],
            ..Default::default()
        };
        let test_db_path = ":memory:";
        let router = InferenceRouter::new(
            registry,
            models_config,
            routing_config,
            Arc::new(AuditLogger::new(test_db_path).unwrap()),
        );

        let result = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(result.runner.id, "large");
    }

    #[tokio::test]
    async fn test_smart_routing_handles_excessive_weights() {
        // Test that pref_weight is clamped to 0 when queue_weight + latency_weight > 1.0
        let registry = Arc::new(RunnerRegistry::new());
        let (tx1, _) = mpsc::channel(32);

        registry
            .register(
                "runner-1".to_string(),
                "Runner 1".to_string(),
                Some("gpu-server".to_string()),
                create_test_status(vec!["llama3:8b".to_string()]),
                Some("http://host1:8080".to_string()),
                tx1,
                None,
            )
            .await;

        // Create config with weights that exceed 1.0
        let routing_config = crate::config::RoutingConfig {
            class_preferences: std::collections::HashMap::new(),
            queue_weight: 0.8,
            latency_weight: 0.5, // 0.8 + 0.5 = 1.3 > 1.0
            speculative_wake_enabled: false,
            speculative_wake_targets: std::collections::HashMap::new(),
            ..Default::default()
        };

        let models_config = crate::config::ModelsConfig {
            fast: vec!["llama3:8b".to_string()],
            ..Default::default()
        };

        let test_db_path = ":memory:";
        let audit_logger = Arc::new(AuditLogger::new(test_db_path).unwrap());
        let router = InferenceRouter::new(registry, models_config, routing_config, audit_logger);

        // Should not panic and should still work
        let result = router.select_runner_for_class(ModelClass::Fast).await;
        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_smart_routing_preserves_complementary_coverage() {
        let registry = Arc::new(RunnerRegistry::new());
        let (tx1, _) = mpsc::channel(32);
        let (tx2, _) = mpsc::channel(32);

        registry
            .register(
                "runner-a".to_string(),
                "Runner A".to_string(),
                Some("multi".to_string()),
                create_test_status(vec!["model-x".to_string(), "model-y".to_string()]),
                Some("http://host1:8080".to_string()),
                tx1,
                None,
            )
            .await;

        registry
            .register(
                "runner-b".to_string(),
                "Runner B".to_string(),
                Some("single".to_string()),
                create_test_status(vec!["model-x".to_string()]),
                Some("http://host2:8080".to_string()),
                tx2,
                None,
            )
            .await;

        let models_config = crate::config::ModelsConfig {
            fast: vec!["model-x".to_string()],
            big: vec!["model-y".to_string()],
            ..Default::default()
        };

        let test_db_path = ":memory:";
        let audit_logger = Arc::new(AuditLogger::new(test_db_path).unwrap());
        let router = InferenceRouter::new(
            registry,
            models_config,
            crate::config::RoutingConfig::default(),
            audit_logger,
        );

        let result = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(result.runner.id, "runner-b");
    }

    fn engine(kind: &str, group: &str, loaded: &[&str], available: &[&str]) -> EngineStatus {
        let mut status = create_test_status(available.iter().map(|m| m.to_string()).collect());
        let mut engine = status.engines.remove(0);
        engine.engine_type = kind.to_string();
        engine.resource_group = Some(group.to_string());
        engine.loaded_models = loaded.iter().map(|m| m.to_string()).collect();
        engine
    }

    fn runner_status(engines: Vec<EngineStatus>) -> RunnerStatus {
        let mut status = create_test_status(vec![]);
        status.engines = engines;
        status
    }

    fn fast_preferring_router(registry: Arc<RunnerRegistry>) -> InferenceRouter {
        InferenceRouter::new(
            registry,
            crate::config::ModelsConfig {
                fast: vec!["fast-rtx".into(), "fast-halo".into()],
                vision: vec!["vision".into()],
                tts: vec!["tts".into()],
                ..Default::default()
            },
            crate::config::RoutingConfig {
                class_preferences: std::collections::HashMap::from([(
                    "fast".to_string(),
                    vec!["gpu-server".to_string(), "halo".to_string()],
                )]),
                ..Default::default()
            },
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        )
    }

    async fn register(registry: &RunnerRegistry, id: &str, machine: &str, status: RunnerStatus) {
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                id.to_string(),
                id.to_string(),
                Some(machine.to_string()),
                status,
                Some(format!("http://{id}:8080")),
                tx,
                None,
            )
            .await;
    }

    /// The RTX alone serves vision and TTS, which the coverage heuristic would
    /// count against it. The configured class:fast preference still wins.
    #[tokio::test]
    async fn explicit_class_preference_outranks_coverage_heuristic() {
        let registry = Arc::new(RunnerRegistry::new());
        register(
            &registry,
            "rtx",
            "gpu-server",
            runner_status(vec![
                engine("llama_cpp", "gpu:0", &["fast-rtx"], &["fast-rtx"]),
                engine("vision", "gpu:1", &["vision"], &["vision"]),
                engine("tts", "gpu:2", &["tts"], &["tts"]),
            ]),
        )
        .await;
        register(
            &registry,
            "halo",
            "halo",
            runner_status(vec![engine(
                "llama_cpp",
                "vulkan",
                &["fast-halo"],
                &["fast-halo"],
            )]),
        )
        .await;
        let router = fast_preferring_router(registry);
        let selected = router
            .select_runner_for_class(ModelClass::Fast)
            .await
            .unwrap();
        assert_eq!(selected.runner.id, "rtx");
        assert_eq!(selected.resolved_model, "fast-rtx");
    }

    #[tokio::test]
    async fn preferred_cold_runner_is_offered_only_without_eviction() {
        let registry = Arc::new(RunnerRegistry::new());
        register(
            &registry,
            "halo",
            "halo",
            runner_status(vec![engine(
                "llama_cpp",
                "vulkan",
                &["fast-halo"],
                &["fast-halo"],
            )]),
        )
        .await;
        register(
            &registry,
            "rtx",
            "gpu-server",
            runner_status(vec![
                engine("llama_cpp", "gpu:0", &[], &["fast-rtx"]),
                engine("vision", "gpu:1", &["vision"], &["vision"]),
            ]),
        )
        .await;
        let router = fast_preferring_router(registry.clone());
        let plan = router.plan_request("class:fast").await.unwrap();
        assert_eq!(plan.runner.id, "halo", "the loaded fallback serves now");
        let warm = router.preferred_cold_runners(&plan).await;
        assert_eq!(warm.len(), 1);
        assert_eq!(warm[0].runner.id, "rtx");
        assert_eq!(warm[0].resolved_model, "fast-rtx");
        assert!(!warm[0].is_loaded);

        // Loading the fast model would evict vision from the shared GPU.
        registry
            .update_status(
                "rtx",
                runner_status(vec![
                    engine("llama_cpp", "gpu:0", &[], &["fast-rtx"]),
                    engine("vision", "gpu:0", &["vision"], &["vision"]),
                ]),
            )
            .await;
        assert!(router.preferred_cold_runners(&plan).await.is_empty());

        // The same engine holds another model (the RTX's embedding model): a swap.
        registry
            .update_status(
                "rtx",
                runner_status(vec![engine(
                    "llama_cpp",
                    "gpu:0",
                    &["embedding"],
                    &["fast-rtx", "embedding"],
                )]),
            )
            .await;
        assert!(router.preferred_cold_runners(&plan).await.is_empty());

        // A plan already on the preferred machine has nothing to warm.
        let mut on_rtx = plan.clone();
        on_rtx.runner = registry.get("rtx").await.unwrap();
        assert!(router.preferred_cold_runners(&on_rtx).await.is_empty());
    }

    #[tokio::test]
    async fn cache_affinity_reuses_spills_without_rebinding_and_recovers_invalid_binding() {
        let registry = Arc::new(RunnerRegistry::new());
        for id in ["runner-a", "runner-b"] {
            let (tx, _) = mpsc::channel(32);
            registry
                .register(
                    id.to_string(),
                    id.to_string(),
                    None,
                    create_test_status(vec!["model-a".to_string()]),
                    Some(format!("http://{id}:8080")),
                    tx,
                    None,
                )
                .await;
        }

        let test_db_path = ":memory:";
        let router = InferenceRouter::with_strategy(
            registry.clone(),
            LoadBalanceStrategy::SmartRouting,
            crate::config::ModelsConfig::default(),
            crate::config::RoutingConfig::default(),
            Arc::new(AuditLogger::new(test_db_path).unwrap()),
        );
        let affinity = router
            .derive_affinity_context("user-1", "model-a", " conversation ".to_string())
            .unwrap();

        let first = router
            .plan_chat_request("model-a", Some(affinity.clone()))
            .await
            .unwrap();
        assert_eq!(first.affinity_decision, AffinityDecision::New);
        let affine_runner = first.runner.id.clone();
        drop(router.reserve_plan(first).await.unwrap());
        assert_eq!(registry.get_active_requests(&affine_runner).await, 0);

        let reused = router
            .plan_chat_request("model-a", Some(affinity.clone()))
            .await
            .unwrap();
        assert_eq!(reused.affinity_decision, AffinityDecision::Reuse);
        assert_eq!(reused.runner.id, affine_runner);

        registry.increment_requests(&affine_runner).await;
        registry.increment_requests(&affine_runner).await;
        registry.increment_requests(&affine_runner).await;
        let spill = router
            .plan_chat_request("model-a", Some(affinity.clone()))
            .await
            .unwrap();
        assert_eq!(
            spill.affinity_decision,
            AffinityDecision::SpilloverOverloaded
        );
        assert_ne!(spill.runner.id, affine_runner);
        drop(router.reserve_plan(spill).await.unwrap());

        registry.unregister(&affine_runner).await;
        let rebound = router
            .plan_chat_request("model-a", Some(affinity))
            .await
            .unwrap();
        assert_eq!(rebound.affinity_decision, AffinityDecision::RebindInvalid);
        assert_ne!(rebound.runner.id, affine_runner);
        drop(router.reserve_plan(rebound).await.unwrap());
    }

    #[tokio::test]
    async fn streaming_proxy_survives_five_minutes_and_cancels_on_drop() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (release, released) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0; 4096];
            assert_ne!(socket.read(&mut request).await.unwrap(), 0);
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n3\r\none\r\n").await.unwrap();
            released.await.unwrap();
            socket.write_all(b"3\r\ntwo\r\n").await.unwrap();
            // An unfinished upstream body must be cancelled when downstream drops it.
            loop {
                match socket.read(&mut request).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => continue,
                }
            }
        });
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _) = mpsc::channel(4);
        registry
            .register(
                "stream-runner".into(),
                "Stream runner".into(),
                None,
                create_test_status(vec!["model-a".into()]),
                Some(format!("http://{address}")),
                tx,
                None,
            )
            .await;
        let router = create_test_router(registry.clone());
        let runner = registry.get("stream-runner").await.unwrap();
        let mut response = router
            .proxy_request_raw_value(
                &runner,
                "/v1/chat/completions",
                serde_json::json!({"stream": true}),
            )
            .await
            .unwrap();
        assert_eq!(response.chunk().await.unwrap().unwrap(), "one");
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(301)).await;
        tokio::time::resume();
        release.send(()).unwrap();
        assert_eq!(response.chunk().await.unwrap().unwrap(), "two");
        drop(response);
        tokio::time::timeout(Duration::from_secs(2), server)
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn capable_runner_receives_only_scoped_cache_key() {
        let captured = Arc::new(Mutex::new(None));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/v1/chat/completions", post(capture_chat_body))
            .with_state(captured.clone());
        tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap()
        });

        let registry = Arc::new(RunnerRegistry::new());
        let mut status = create_test_status(vec!["model-a".to_string()]);
        status.engines[0].prompt_cache = Some(PromptCacheCapabilities {
            scope: PromptCacheScope::Engine,
            accepts_cache_key: true,
            reports_cached_tokens: false,
        });
        let (tx, _) = mpsc::channel(32);
        registry
            .register(
                "runner-a".to_string(),
                "Runner A".to_string(),
                None,
                status,
                Some(format!("http://{address}")),
                tx,
                None,
            )
            .await;
        let router = create_test_router(registry);
        let raw_key = "DISTINCTIVE-RAW-PRIVATE-CACHE-KEY";
        let affinity = router
            .derive_affinity_context("user-1", "model-a", raw_key.to_string())
            .unwrap();
        let expected_scoped = affinity.runner_cache_key();
        let plan = router
            .plan_chat_request("model-a", Some(affinity))
            .await
            .unwrap();
        let reserved = router.reserve_plan(plan).await.unwrap();
        let request = ChatCompletionRequest {
            response_format: None,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some("hello".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
            model: Some("model-a".to_string()),
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            tools: None,
            stream: None,
            prompt_cache_key: Some(raw_key.to_string()),
        };
        router
            .execute_chat_plan::<_, ChatCompletionResponse>(reserved, &request)
            .await
            .unwrap();

        let body = captured.lock().unwrap().clone().unwrap();
        assert_eq!(body["prompt_cache_key"], expected_scoped);
        assert!(!body.to_string().contains(raw_key));
        assert_eq!(expected_scoped.len(), 64);
    }
    #[tokio::test]
    async fn translation_class_routes_to_translation_endpoint_and_lists_model() {
        use simple_ai_common::{TranslationRequest, TranslationResponse};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/v1/translations",
            post(|Json(body): Json<TranslationRequest>| async move {
                assert_eq!(body.model, "google/madlad400-3b-mt");
                assert_eq!(body.target, "en");
                Json(TranslationResponse {
                    model: body.model,
                    data: body
                        .input
                        .into_iter()
                        .enumerate()
                        .map(|(index, text)| simple_ai_common::TranslationResult {
                            index,
                            translation: format!("translated {text}"),
                        })
                        .collect(),
                })
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "translator".into(),
                "Halo 2".into(),
                Some("halo".into()),
                create_test_status(vec!["google/madlad400-3b-mt".into()]),
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let router = InferenceRouter::new(
            registry.clone(),
            crate::config::ModelsConfig {
                translate: vec!["google/madlad400-3b-mt".into()],
                ..Default::default()
            },
            Default::default(),
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        );
        assert!(router
            .list_models()
            .await
            .unwrap()
            .iter()
            .any(|m| m.id == "google/madlad400-3b-mt"));
        let request = TranslationRequest {
            model: "class:translate".into(),
            input: vec!["uno".into(), "due".into()],
            target: "en".into(),
            source: None,
            max_tokens: None,
        };
        let result = router
            .translation::<_, TranslationResponse>("class:translate", &request)
            .await
            .unwrap();
        assert_eq!(result.runner_id, "translator");
        assert_eq!(result.resolved_model, "google/madlad400-3b-mt");
        assert_eq!(result.response.data[0].translation, "translated uno");
        assert_eq!(result.response.data[1].index, 1);
        assert_eq!(result.response.data[1].translation, "translated due");
        server.abort();
    }
    #[tokio::test]
    async fn summary_class_routes_to_summary_endpoint_and_lists_model() {
        use simple_ai_common::{SummaryRequest, SummaryResponse};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/v1/summaries",
            post(|Json(body): Json<SummaryRequest>| async move {
                assert_eq!(body.model, "Qwen/Qwen3-4B-Instruct-2507");
                Json(SummaryResponse {
                    model: body.model,
                    usage: simple_ai_common::SummaryUsage {
                        prompt_tokens: 2,
                        completion_tokens: 2,
                        total_tokens: 4,
                    },
                    data: body
                        .input
                        .into_iter()
                        .enumerate()
                        .map(|(index, text)| simple_ai_common::SummaryResult {
                            index,
                            summary: format!("summarized {text}"),
                        })
                        .collect(),
                })
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "gpu-server-rtx".into(),
                "RTX".into(),
                Some("rtx".into()),
                create_test_status(vec!["Qwen/Qwen3-4B-Instruct-2507".into()]),
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let router = InferenceRouter::new(
            registry.clone(),
            crate::config::ModelsConfig {
                summarize: vec!["Qwen/Qwen3-4B-Instruct-2507".into()],
                ..Default::default()
            },
            Default::default(),
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        );
        assert!(router
            .list_models()
            .await
            .unwrap()
            .iter()
            .any(|m| m.id == "Qwen/Qwen3-4B-Instruct-2507"));
        let request = SummaryRequest {
            model: "class:summarize".into(),
            input: vec!["uno".into(), "due".into()],
            max_tokens: None,
        };
        let result = router
            .summarize::<_, SummaryResponse>("class:summarize", &request)
            .await
            .unwrap();
        assert_eq!(result.runner_id, "gpu-server-rtx");
        assert_eq!(result.resolved_model, "Qwen/Qwen3-4B-Instruct-2507");
        assert_eq!(result.response.data[0].summary, "summarized uno");
        assert_eq!(result.response.data[1].index, 1);
        assert_eq!(result.response.data[1].summary, "summarized due");
        server.abort();
    }
    #[tokio::test]
    async fn embedding_routing_uses_warm_capacity_then_non_evicting_loads() {
        // Also use an unrelated model ID: this policy must not special-case Qwen.
        for model in [
            simple_ai_common::text_embeddings::MODEL_ID,
            "generic-embedder",
        ] {
            for (gpu_warm, gpu_other, halo_warm, halo_up, gpu_busy, opt_in, expected) in [
                (true, false, false, true, false, false, Some("gpu")),
                (false, true, false, true, false, false, Some("cpu")),
                (true, false, true, true, false, false, Some("gpu")),
                (false, true, true, true, false, true, Some("gpu")),
                (false, true, false, false, false, false, None),
                (false, true, false, false, false, true, Some("gpu")),
                (true, false, true, true, true, false, Some("cpu")),
                (true, false, false, false, true, false, None),
            ] {
                let registry = Arc::new(RunnerRegistry::new());
                let mut receivers = vec![];
                for (id, machine, warm, other, group) in [
                    ("gpu", "gpu-server", gpu_warm, gpu_other, "cuda:0"),
                    ("cpu", "halo", halo_warm, false, "cpu:embeddings"),
                ] {
                    if id == "cpu" && !halo_up {
                        continue;
                    }
                    let (tx, rx) = mpsc::channel(32);
                    receivers.push(rx);
                    let mut status = create_test_status(vec![model.into()]);
                    status.engines[0].resource_group = Some(group.into());
                    if !warm {
                        status.engines[0].loaded_models.clear();
                    }
                    if other {
                        let mut peer = status.engines[0].clone();
                        peer.engine_type = "tag".into();
                        peer.loaded_models = vec!["tag-model".into()];
                        peer.available_models.clear();
                        status.engines.push(peer);
                    }
                    registry
                        .register(
                            id.into(),
                            id.into(),
                            Some(machine.into()),
                            status,
                            None,
                            tx,
                            None,
                        )
                        .await;
                }
                if gpu_busy {
                    registry
                        .get("gpu")
                        .await
                        .unwrap()
                        .active_requests
                        .store(1, Ordering::SeqCst);
                }
                let router = create_test_router(registry.clone());
                let plan = router.plan_embeddings(model, opt_in).await;
                match expected {
                    Some(id) => assert_eq!(plan.unwrap().runner.id, id),
                    None => {
                        let error = plan.unwrap_err();
                        assert!(error.to_string().contains("without an engine swap"));
                        assert_eq!(
                            error.client_status(),
                            simple_server::web::http::StatusCode::SERVICE_UNAVAILABLE
                        );
                    }
                }
                // Planning must never send a load/unload command.
                for receiver in &mut receivers {
                    assert!(receiver.try_recv().is_err());
                }
            }
        }
    }

    #[tokio::test]
    async fn embedding_capacity_rejection_releases_reservation_without_breaking_runner() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/v1/embeddings",
            post(|| async {
                (
                    simple_server::web::http::StatusCode::SERVICE_UNAVAILABLE,
                    "engine swap prohibited",
                )
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "embed".into(),
                "embed".into(),
                None,
                create_test_status(vec!["embedder".into()]),
                Some(url),
                tx,
                None,
            )
            .await;
        let breaker = Arc::new(CircuitBreaker::new(1, 60));
        let router = create_test_router(registry.clone()).with_circuit_breaker(breaker.clone());
        for _ in 0..3 {
            let plan = router.plan_embeddings("embedder", false).await.unwrap();
            let result = router.embed::<_, serde_json::Value>(plan, &serde_json::json!({"model":"embedder", "input":"text", "allow_engine_swap":false})).await;
            assert!(matches!(
                result,
                Err(RouterError::RunnerError { status: 503, .. })
            ));
            assert!(breaker.is_available("embed"));
            let runner = registry.get("embed").await.unwrap();
            assert_eq!(runner.active_requests.load(Ordering::SeqCst), 0);
            assert!(runner.active_requests_by_model().is_empty());
        }
        server.abort();
    }

    #[tokio::test]
    async fn embedding_cold_admission_rejects_unknown_resources_and_same_engine_swap() {
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _rx) = mpsc::channel(32);
        let mut status = create_test_status(vec!["embedder".into()]);
        status.engines[0].loaded_models = vec!["other-model".into()];
        registry
            .register(
                "any".into(),
                "any".into(),
                None,
                status.clone(),
                None,
                tx,
                None,
            )
            .await;
        let router = create_test_router(registry.clone());
        assert!(router.plan_embeddings("embedder", false).await.is_err());
        status.engines[0].resource_group = Some("gpu".into());
        registry.update_status("any", status.clone()).await;
        assert!(router.plan_embeddings("embedder", false).await.is_err());
        status.engines[0].loaded_models.clear();
        registry.update_status("any", status).await;
        assert!(router.plan_embeddings("embedder", false).await.is_ok());
    }

    #[tokio::test]
    async fn qwen_embedding_explicit_id_routes_to_embedding_endpoint_and_lists_model() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = Router::new().route(
            "/v1/embeddings",
            post(|Json(body): Json<serde_json::Value>| async move {
                assert_eq!(body["model"], simple_ai_common::text_embeddings::MODEL_ID);
                assert_eq!(body["input"], serde_json::json!(["uno", "due"]));
                Json(serde_json::json!({"data": [{"index": 0}, {"index": 1}]}))
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "strix-halo-02".into(),
                "Halo 2".into(),
                Some("halo".into()),
                create_test_status(vec!["Qwen/Qwen3-Embedding-0.6B".into()]),
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let router = InferenceRouter::new(
            registry.clone(),
            crate::config::ModelsConfig::default(),
            Default::default(),
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        );
        assert!(router
            .list_models()
            .await
            .unwrap()
            .iter()
            .any(|m| m.id == "Qwen/Qwen3-Embedding-0.6B"));
        let request = serde_json::json!({"model": simple_ai_common::text_embeddings::MODEL_ID, "input": ["uno", "due"]});
        let result = router
            .embed::<_, serde_json::Value>(
                router
                    .plan_embeddings(simple_ai_common::text_embeddings::MODEL_ID, false)
                    .await
                    .unwrap(),
                &request,
            )
            .await
            .unwrap();
        assert_eq!(result.runner_id, "strix-halo-02");
        assert_eq!(
            result.resolved_model,
            simple_ai_common::text_embeddings::MODEL_ID
        );
        assert_eq!(result.response["data"][1]["index"], 1);
        server.abort();
    }
    #[tokio::test]
    async fn tag_class_routes_and_retains_schema_and_rejects_other_engines() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let schema = serde_json::json!({"type":"json_schema", "json_schema":{"name":"tags", "strict":true, "schema":{"type":"object", "properties":{"tag":{"type":"string"}}, "required":["tag"], "additionalProperties":false}}});
        let expected = schema.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let expected = expected.clone();
                async move {
                    assert_eq!(body["response_format"], expected);
                    assert_eq!(body["model"], "qwen3-4b-tag-w8a8");
                    Json(serde_json::json!({"ok":true}))
                }
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let mut status = create_test_status(vec!["qwen3-4b-tag-w8a8".into()]);
        status.engines[0].engine_type = "tag".into();
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "gpu-server".into(),
                "RTX".into(),
                None,
                status,
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let router = InferenceRouter::new(
            registry,
            crate::config::ModelsConfig {
                tag: vec!["qwen3-4b-tag-w8a8".into()],
                ..Default::default()
            },
            Default::default(),
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        );
        assert_eq!(
            ModelRequest::parse("class:tag"),
            ModelRequest::Class(ModelClass::Tag)
        );
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"class:tag", "messages":[{"role":"user","content":"tag this"}], "response_format":schema
        })).unwrap();
        let plan = router.plan_chat_request("class:tag", None).await.unwrap();
        assert_eq!(plan.runner.id, "gpu-server");
        let mut old_runner = plan.runner.clone();
        let body = serde_json::json!({"model":"qwen3-4b-tag-w8a8", "response_format":request.response_format});
        for engine in ["ollama", "llama_cpp", "halogen", "summaries"] {
            old_runner.status.engines[0].engine_type = engine.into();
            let error =
                InferenceRouter::validate_chat_format(&old_runner, "/v1/chat/completions", &body)
                    .unwrap_err();
            assert_eq!(
                error.client_status(),
                simple_server::web::http::StatusCode::BAD_REQUEST
            );
        }
        let reserved = router.reserve_plan(plan).await.unwrap();
        let result = router
            .execute_chat_plan::<_, serde_json::Value>(reserved, &request)
            .await
            .unwrap();
        assert_eq!(result.response["ok"], true);
        server.abort();
    }
    #[tokio::test]
    async fn tagger_class_routes_and_retains_schema_and_rejects_other_engines() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let schema = serde_json::json!({"type":"json_schema", "json_schema":{"name":"tags", "strict":true, "schema":{"type":"object", "properties":{"tag":{"type":"string"}}, "required":["tag"], "additionalProperties":false}}});
        let expected = schema.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let expected = expected.clone();
                async move {
                    assert_eq!(body["response_format"], expected);
                    assert_eq!(body["model"], "qwen3-06-tagger-w8a8");
                    Json(serde_json::json!({"ok":true}))
                }
            }),
        );
        let server = tokio::spawn(async move {
            simple_server::web::serve(listener, app, simple_server::lifecycle::Shutdown::new())
                .await
                .unwrap();
        });
        let registry = Arc::new(RunnerRegistry::new());
        let mut status = create_test_status(vec!["qwen3-06-tagger-w8a8".into()]);
        status.engines[0].engine_type = "tagger".into();
        let (tx, _rx) = mpsc::channel(32);
        registry
            .register(
                "gpu-server".into(),
                "RTX".into(),
                None,
                status,
                Some(format!("http://{addr}")),
                tx,
                None,
            )
            .await;
        let router = InferenceRouter::new(
            registry,
            crate::config::ModelsConfig {
                tagger: vec!["qwen3-06-tagger-w8a8".into()],
                ..Default::default()
            },
            Default::default(),
            Arc::new(AuditLogger::new(":memory:").unwrap()),
        );
        assert_eq!(
            ModelRequest::parse("class:tagger"),
            ModelRequest::Class(ModelClass::Tagger)
        );
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"class:tagger", "messages":[{"role":"user","content":"tag this"}], "response_format":schema
        })).unwrap();
        let plan = router
            .plan_chat_request("class:tagger", None)
            .await
            .unwrap();
        assert_eq!(plan.runner.id, "gpu-server");
        let mut old_runner = plan.runner.clone();
        let body = serde_json::json!({"model":"qwen3-06-tagger-w8a8", "response_format":request.response_format});
        for engine in ["ollama", "llama_cpp", "halogen", "summaries"] {
            old_runner.status.engines[0].engine_type = engine.into();
            let error =
                InferenceRouter::validate_chat_format(&old_runner, "/v1/chat/completions", &body)
                    .unwrap_err();
            assert_eq!(
                error.client_status(),
                simple_server::web::http::StatusCode::BAD_REQUEST
            );
        }
        let reserved = router.reserve_plan(plan).await.unwrap();
        let result = router
            .execute_chat_plan::<_, serde_json::Value>(reserved, &request)
            .await
            .unwrap();
        assert_eq!(result.response["ok"], true);
        server.abort();
    }
}
