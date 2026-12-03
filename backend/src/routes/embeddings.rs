use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use simple_server::web::{
    extract::{ConnectInfo, State},
    http::{HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};

use super::auth_helpers::authenticate_inference_request;
use crate::gateway::{can_request_model, ModelRequest, SchedulerError};
use crate::models::request::{Request, Response};
use crate::{AppState, RequestEvent};

/// OpenAI-compatible embedding request.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EmbeddingRequest {
    /// Text input(s) to embed. Can be a single string or array of strings.
    pub input: EmbeddingInput,
    /// Model to use for embedding.
    pub model: String,
    /// Bulk opt-in: permit loading on a preferred GPU, including engine swaps.
    #[serde(default)]
    pub allow_engine_swap: bool,
}

/// Input can be a single string or an array of strings.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
}

impl EmbeddingInput {
    pub(crate) fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingInput::Single(s) => vec![s],
            EmbeddingInput::Multiple(v) => v,
        }
    }
}

/// OpenAI-compatible embedding response.
#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

/// POST /v1/embeddings - OpenAI-compatible embeddings endpoint
async fn create_embeddings(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Json(mut request): Json<EmbeddingRequest>,
) -> Result<(HeaderMap, Json<EmbeddingResponse>), (StatusCode, String)> {
    let start = Instant::now();

    let (auth_user, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;

    // Parse and validate model request
    let model_request = ModelRequest::parse(&request.model);

    // Check permissions
    if !can_request_model(&auth_user.roles, &model_request) {
        return Err((
            StatusCode::BAD_REQUEST,
            "Permission denied: cannot request specific models. Use class:embed-small or class:embed-large.".to_string(),
        ));
    }

    // Get model string for routing
    let model = match &model_request {
        ModelRequest::Specific(m) => m.clone(),
        ModelRequest::Class(class) => format!("class:{}", class),
    };

    let inputs = request.input.clone().into_vec();

    if model == simple_ai_common::text_embeddings::MODEL_ID {
        simple_ai_common::text_embeddings::validate(&inputs)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    }

    // Log request
    let mut req_log = Request::new(user.id.clone(), "/v1/embeddings".to_string());
    req_log.model = Some(model.clone());
    super::auth_helpers::attribute_request(
        &mut req_log,
        &auth_user,
        &headers,
        connect_info.as_ref().ok().map(|c| c.0),
        &state.config.trusted_proxies,
    );

    let request_id = state
        .audit_logger
        .log_request(&req_log)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Approximate token count for usage reporting
    let prompt_tokens: u32 = inputs
        .iter()
        .map(|s| (s.split_whitespace().count() as u32).max(1))
        .sum();

    // Track routing metadata
    let mut runner_id: Option<String> = None;
    let mut identity_headers = HeaderMap::new();
    let mut wol_sent = false;
    let mut failure_status = StatusCode::INTERNAL_SERVER_ERROR;

    // Forward to appropriate backend (gateway or direct Ollama)
    let result = if state.config.gateway.enabled {
        let _deferred = state
            .request_scheduler
            .defer(
                &model,
                crate::gateway::deferred::max_wait_for(
                    &state.config,
                    &headers,
                    auth_user.api_key_name.as_deref(),
                    &model,
                ),
            )
            .await;
        if _deferred.is_some() {
            // The deferred queue released this request because its model is
            // loaded or enough work is waiting to justify loading it.
            request.allow_engine_swap = true;
        }
        match state
            .request_scheduler
            .embeddings(&req_log.id, &model, &model_request, &request)
            .await
        {
            Ok(scheduled) => {
                identity_headers = super::model_identity::headers(
                    &scheduled.runner_id,
                    scheduled.model_revision.as_deref(),
                );
                runner_id = Some(scheduled.runner_id.clone());
                wol_sent = scheduled.wol_sent;
                state
                    .wake_service
                    .keepalive_runner(scheduled.runner_id.clone());
                state
                    .router_telemetry
                    .emit(
                        "request_dispatched",
                        format!(
                            "Embedding request dispatched to {} using {}",
                            scheduled.runner_id, scheduled.resolved_model
                        ),
                        Some(req_log.id.clone()),
                        Some(scheduled.runner_id.clone()),
                        Some(scheduled.resolved_model.clone()),
                    )
                    .await;
                Ok(scheduled.response)
            }
            Err(SchedulerError::Wake(e)) => Err(format!("Failed to wake inference runners: {}", e)),
            Err(SchedulerError::Router(e)) => {
                failure_status = match &e {
                    crate::gateway::RouterError::RunnerError { status: 503, .. } => {
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                    _ => e.client_status(),
                };
                Err(e.to_string())
            }
        }
    } else {
        // Direct mode has no resource/load state: only explicit opt-in is safe.
        if !request.allow_engine_swap {
            failure_status = StatusCode::SERVICE_UNAVAILABLE;
            Err("Default embeddings require gateway routing to guarantee no engine swap; direct mode requires allow_engine_swap=true".into())
        } else if !state.circuit_breaker.is_available("ollama") {
            Err("Circuit breaker open: Ollama backend is unavailable".to_string())
        } else {
            let result = state.ollama_client.embed(&model, &inputs).await;
            match result {
                Ok(embeddings) => {
                    state.circuit_breaker.record_success("ollama");
                    let data: Vec<EmbeddingData> = embeddings
                        .into_iter()
                        .enumerate()
                        .map(|(i, embedding)| EmbeddingData {
                            object: "embedding".to_string(),
                            embedding,
                            index: i,
                        })
                        .collect();

                    Ok(EmbeddingResponse {
                        object: "list".to_string(),
                        data,
                        model: model.clone(),
                        usage: EmbeddingUsage {
                            prompt_tokens,
                            total_tokens: prompt_tokens,
                        },
                    })
                }
                Err(e) => {
                    state.circuit_breaker.record_failure("ollama");
                    Err(e.to_string())
                }
            }
        }
    };

    // Compute model class for metrics tracking
    let model_class_str = model_request
        .effective_class(&state.config.models)
        .map(|c| c.as_str().to_string());

    let (response, resp_log) = match result {
        Ok(resp) => {
            let mut resp_log = Response::new(request_id, 200);
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.tokens_prompt = Some(prompt_tokens);
            resp_log.runner_id = runner_id.clone();
            resp_log.wol_sent = wol_sent;
            resp_log.model_class = model_class_str.clone();
            state
                .router_telemetry
                .emit(
                    "request_completed",
                    format!(
                        "Embedding request completed with status 200 on {}",
                        runner_id.clone().unwrap_or_else(|| "unknown".to_string())
                    ),
                    Some(req_log.id.clone()),
                    runner_id.clone(),
                    req_log.model.clone(),
                )
                .await;
            (resp, resp_log)
        }
        Err(e) => {
            let mut resp_log = Response::new(request_id, failure_status.as_u16());
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.response_body = e.clone();
            resp_log.runner_id = runner_id.clone();
            resp_log.wol_sent = wol_sent;
            resp_log.model_class = model_class_str.clone();
            let _ = state.audit_logger.log_response(&resp_log);
            state
                .router_telemetry
                .emit(
                    "request_failed",
                    format!("Embedding request failed: {}", e),
                    Some(req_log.id.clone()),
                    runner_id.clone(),
                    req_log.model.clone(),
                )
                .await;

            let _ = state.request_events.send(RequestEvent {
                id: req_log.id.clone(),
                timestamp: req_log.timestamp.to_rfc3339(),
                user_id: req_log.user_id.clone(),
                user_email: auth_user.email.clone(),
                request_path: req_log.request_path.clone(),
                model: req_log.model.clone(),
                client_ip: req_log.client_ip.clone(),
                status: Some(failure_status.as_u16() as i32),
                latency_ms: Some(resp_log.latency_ms as i64),
                tokens_prompt: None,
                tokens_completion: None,
                runner_id,
                wol_sent,
            });

            return Err((failure_status, e));
        }
    };

    let _ = state.audit_logger.log_response(&resp_log);

    let _ = state.request_events.send(RequestEvent {
        id: req_log.id.clone(),
        timestamp: req_log.timestamp.to_rfc3339(),
        user_id: req_log.user_id.clone(),
        user_email: auth_user.email.clone(),
        request_path: req_log.request_path.clone(),
        model: req_log.model.clone(),
        client_ip: req_log.client_ip.clone(),
        status: Some(200),
        latency_ms: Some(resp_log.latency_ms as i64),
        tokens_prompt: Some(prompt_tokens as i64),
        tokens_completion: None,
        runner_id: resp_log.runner_id.clone(),
        wol_sent: resp_log.wol_sent,
    });

    Ok((identity_headers, Json(response)))
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/embeddings", post(create_embeddings))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding_input_single() {
        let json = r#""hello world""#;
        let input: EmbeddingInput = serde_json::from_str(json).unwrap();
        let vec = input.into_vec();
        assert_eq!(vec, vec!["hello world"]);
    }

    #[test]
    fn test_embedding_input_multiple() {
        let json = r#"["hello", "world"]"#;
        let input: EmbeddingInput = serde_json::from_str(json).unwrap();
        let vec = input.into_vec();
        assert_eq!(vec, vec!["hello", "world"]);
    }

    #[test]
    fn test_embedding_request_deserialization() {
        let json = r#"{"input": "test text", "model": "nomic-embed-text"}"#;
        let req: EmbeddingRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "nomic-embed-text");
        assert!(!req.allow_engine_swap);
    }

    #[test]
    fn test_embedding_request_array_input() {
        let json = r#"{"input": ["text one", "text two"], "model": "nomic-embed-text"}"#;
        let req: EmbeddingRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model, "nomic-embed-text");
    }

    #[test]
    fn bulk_embedding_opt_in_is_explicit_and_typed() {
        let request: EmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "any-model", "input": "text", "allow_engine_swap": true
        }))
        .unwrap();
        assert!(request.allow_engine_swap);
        assert!(
            serde_json::from_value::<EmbeddingRequest>(serde_json::json!({
                "model": "any-model", "input": "text", "allow_engine_swap": "true"
            }))
            .is_err()
        );
    }

    #[test]
    fn test_embedding_response_serialization() {
        let response = EmbeddingResponse {
            object: "list".to_string(),
            data: vec![EmbeddingData {
                object: "embedding".to_string(),
                embedding: vec![0.1, 0.2, 0.3],
                index: 0,
            }],
            model: "nomic-embed-text".to_string(),
            usage: EmbeddingUsage {
                prompt_tokens: 5,
                total_tokens: 5,
            },
        };
        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("nomic-embed-text"));
        assert!(json.contains(r#""object":"list""#));
        assert!(json.contains("0.1"));
    }

    #[test]
    fn test_embedding_usage_serialization() {
        let usage = EmbeddingUsage {
            prompt_tokens: 10,
            total_tokens: 10,
        };
        let json = serde_json::to_string(&usage).unwrap();
        assert!(json.contains(r#""prompt_tokens":10"#));
        assert!(json.contains(r#""total_tokens":10"#));
    }
}
