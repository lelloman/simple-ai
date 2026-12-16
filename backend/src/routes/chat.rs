use futures_util::{future::Abortable, stream};
use simple_ai_common::InferenceMetrics;
use simple_server::web::body::{Body, Bytes};
use simple_server::web::http::HeaderMap;
use simple_server::web::{
    extract::{ConnectInfo, State},
    http::{header, HeaderValue, StatusCode},
    response::{IntoResponse, Response as AxumResponse},
    routing::post,
    Json, Router,
};
use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use super::auth_helpers::authenticate_inference_request;
use crate::gateway::{
    can_request_model, CapacityReservation, ModelRequest, RoutedStream, SchedulerError,
};
use crate::models::chat::ChatCompletionRequest;
use crate::models::request::{Request, Response as AuditResponse};
use crate::{AppState, RequestEvent};

struct StreamLogContext {
    state: Arc<AppState>,
    request_id: String,
    req_log: Request,
    user_email: Option<String>,
    start: Instant,
    runner_id: Option<String>,
    wol_sent: bool,
    model_class: Option<String>,
}

struct GatewayStreamState {
    response: reqwest::Response,
    _reservation: CapacityReservation,
    buffer: Vec<u8>,
    pending: VecDeque<Bytes>,
    metrics: Option<InferenceMetrics>,
    log_context: Option<StreamLogContext>,
}

impl Drop for GatewayStreamState {
    fn drop(&mut self) {
        let Some(log_context) = self.log_context.take() else {
            return;
        };
        let metrics = self.metrics.clone();
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(finalize_stream_response(
                log_context,
                metrics,
                StreamOutcome::Interrupted,
            ));
        }
    }
}

#[derive(Clone)]
enum StreamOutcome {
    Completed,
    Interrupted,
    UpstreamFailed { timeout: bool, message: String },
}

impl StreamOutcome {
    fn audit_details(&self) -> (u16, String, &'static str, &'static str) {
        match self {
            Self::Completed => (200, "[stream]".into(), "request_completed", "completed"),
            Self::Interrupted => (
                499,
                "[downstream stream closed before completion]".into(),
                "request_cancelled",
                "cancelled",
            ),
            Self::UpstreamFailed { timeout, message } => (
                if *timeout { 504 } else { 502 },
                format!(
                    "[upstream stream {}] {message}",
                    if *timeout { "timeout" } else { "error" }
                ),
                "request_failed",
                "failed",
            ),
        }
    }
}

fn filter_gateway_stream(routed: RoutedStream, log_context: StreamLogContext) -> Body {
    let state = GatewayStreamState {
        response: routed.response,
        _reservation: routed.reservation,
        buffer: Vec::new(),
        pending: VecDeque::new(),
        metrics: None,
        log_context: Some(log_context),
    };

    let stream = stream::try_unfold(state, |mut state| async move {
        loop {
            if let Some(item) = state.pending.pop_front() {
                return Ok::<_, std::io::Error>(Some((item, state)));
            }

            let chunk = match state.response.chunk().await {
                Ok(chunk) => chunk,
                Err(error) => {
                    // Headers are already sent, so this is an audit status;
                    // terminate the HTTP body with an error for the caller.
                    // Take the context before awaiting so Drop cannot relabel
                    // an upstream failure as a downstream cancellation.
                    if let Some(log_context) = state.log_context.take() {
                        finalize_stream_response(
                            log_context,
                            state.metrics.clone(),
                            StreamOutcome::UpstreamFailed {
                                timeout: error.is_timeout(),
                                message: error.to_string(),
                            },
                        )
                        .await;
                    }
                    return Err(std::io::Error::other(error.to_string()));
                }
            };
            let Some(chunk) = chunk else {
                if !state.buffer.is_empty() {
                    let trailing = Bytes::from(std::mem::take(&mut state.buffer));
                    return Ok(Some((trailing, state)));
                }
                if let Some(log_context) = state.log_context.take() {
                    finalize_stream_response(
                        log_context,
                        state.metrics.clone(),
                        StreamOutcome::Completed,
                    )
                    .await;
                }
                return Ok(None);
            };

            buffer_gateway_chunk(
                &mut state.buffer,
                &mut state.pending,
                &mut state.metrics,
                &chunk,
            );
        }
    });

    Body::from_stream(stream)
}

fn buffer_gateway_chunk(
    buffer: &mut Vec<u8>,
    pending: &mut VecDeque<Bytes>,
    metrics: &mut Option<InferenceMetrics>,
    chunk: &[u8],
) {
    buffer.extend_from_slice(chunk);

    while let Some(event_end) = buffer.windows(2).position(|window| window == b"\n\n") {
        let event_with_delimiter: Vec<u8> = buffer.drain(..event_end + 2).collect();
        let event = &event_with_delimiter[..event_end];

        if let Ok(event) = std::str::from_utf8(event) {
            if let Some(parsed_metrics) = parse_internal_metrics_event(event) {
                *metrics = Some(parsed_metrics);
                continue;
            }
        }

        pending.push_back(Bytes::from(event_with_delimiter));
    }
}

fn parse_internal_metrics_event(event: &str) -> Option<InferenceMetrics> {
    if !event
        .lines()
        .any(|line| line.trim() == "event: simple_ai_metrics")
    {
        return None;
    }

    let data = event
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim_start))
        .collect::<Vec<_>>()
        .join("\n");

    serde_json::from_str(&data).ok()
}

async fn finalize_stream_response(
    log_context: StreamLogContext,
    metrics: Option<InferenceMetrics>,
    outcome: StreamOutcome,
) {
    let (status, response_body, event_name, event_description) = outcome.audit_details();
    let mut resp_log = AuditResponse::new(log_context.request_id, status);
    resp_log.response_body = response_body.to_string();
    resp_log.latency_ms = log_context.start.elapsed().as_millis() as u64;
    resp_log.runner_id = log_context.runner_id.clone();
    resp_log.wol_sent = log_context.wol_sent;
    resp_log.model_class = log_context.model_class;
    resp_log.inference_metrics = metrics.clone();
    if let Some(metrics) = metrics {
        resp_log.tokens_prompt = metrics.prompt_tokens;
        resp_log.tokens_completion = metrics.completion_tokens;
    }

    let _ = log_context
        .state
        .audit_logger
        .log_response_async(&resp_log)
        .await;
    log_context
        .state
        .router_telemetry
        .emit(
            event_name,
            format!(
                "Streaming request {} with status {} on {}",
                event_description,
                status,
                log_context
                    .runner_id
                    .clone()
                    .unwrap_or_else(|| "unknown".to_string())
            ),
            Some(log_context.req_log.id.clone()),
            log_context.runner_id.clone(),
            log_context.req_log.model.clone(),
        )
        .await;

    let _ = log_context.state.request_events.send(RequestEvent {
        id: log_context.req_log.id.clone(),
        timestamp: log_context.req_log.timestamp.to_rfc3339(),
        user_id: log_context.req_log.user_id.clone(),
        user_email: log_context.user_email,
        request_path: log_context.req_log.request_path.clone(),
        model: log_context.req_log.model.clone(),
        client_ip: log_context.req_log.client_ip.clone(),
        status: Some(resp_log.status as i32),
        latency_ms: Some(resp_log.latency_ms as i64),
        tokens_prompt: resp_log.tokens_prompt.map(|v| v as i64),
        tokens_completion: resp_log.tokens_completion.map(|v| v as i64),
        runner_id: resp_log.runner_id.clone(),
        wol_sent: resp_log.wol_sent,
    });
}

/// POST /v1/chat/completions - OpenAI-compatible chat endpoint
async fn chat_completions(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Json(mut request): Json<ChatCompletionRequest>,
) -> Result<AxumResponse, (StatusCode, String)> {
    let start = Instant::now();

    // Authenticate user - try API key first, then fall back to JWT
    let (auth_user, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;

    if request.response_format.is_some() && !state.config.gateway.enabled {
        return Err((
            StatusCode::BAD_REQUEST,
            "response_format requires a vLLM-backed chat model".into(),
        ));
    }

    // Parse and validate model request
    let model_request = match &request.model {
        Some(model_str) => ModelRequest::parse(model_str),
        None => {
            // Default: users without model:specific get class:fast
            // users with model:specific get the configured default model
            if auth_user.has_role("model:specific") {
                ModelRequest::Specific(state.config.ollama.model.clone())
            } else {
                ModelRequest::Class(crate::gateway::ModelClass::Fast)
            }
        }
    };
    crate::routes::pressure::note_class(model_request.effective_class(&state.config.models));

    // Check permissions
    if !can_request_model(&auth_user.roles, &model_request) {
        return Err((
            StatusCode::BAD_REQUEST,
            "Permission denied: cannot request specific models. Use class:fast or class:big."
                .to_string(),
        ));
    }

    // Get model string for routing
    let model = match &model_request {
        ModelRequest::Specific(m) => m.clone(),
        ModelRequest::Class(class) => {
            // For class requests, use a placeholder that the router will interpret
            format!("class:{}", class)
        }
    };

    let affinity = request
        .prompt_cache_key
        .take()
        .map(|raw| {
            state
                .inference_router
                .derive_affinity_context(&user.id, &model, raw)
                .map_err(|error| (StatusCode::BAD_REQUEST, error.to_string()))
        })
        .transpose()?;

    // Log request BEFORE calling Ollama
    let mut req_log = Request::new(user.id.clone(), "/v1/chat/completions".to_string());
    let keep_bodies = state
        .config
        .audit
        .keeps_bodies(auth_user.api_key_name.as_deref());
    if keep_bodies {
        req_log.request_body =
            serde_json::to_string(&request.without_image_data()).unwrap_or_default();
    }
    req_log.model = Some(model.clone());
    // Informational attribution only: never consulted by authentication or authorization.
    req_log.source_app = headers
        .get("x-simpleai-source-app")
        .and_then(|h| h.to_str().ok())
        .filter(|v| {
            !v.is_empty()
                && v.len() <= 255
                && v.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"._,-".contains(&c))
        })
        .map(str::to_owned);
    super::auth_helpers::attribute_request(
        &mut req_log,
        &auth_user,
        &headers,
        connect_info.as_ref().ok().map(|c| c.0),
        &state.config.trusted_proxies,
    );

    let request_id = state
        .audit_logger
        .log_request_async(&req_log)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    // Emit pending request event for admin dashboard
    let _ = state.request_events.send(RequestEvent {
        id: req_log.id.clone(),
        timestamp: req_log.timestamp.to_rfc3339(),
        user_id: req_log.user_id.clone(),
        user_email: auth_user.email.clone(),
        request_path: req_log.request_path.clone(),
        model: req_log.model.clone(),
        client_ip: req_log.client_ip.clone(),
        status: None, // Pending
        latency_ms: None,
        tokens_prompt: None,
        tokens_completion: None,
        runner_id: None,
        wol_sent: false,
    });

    // Track routing metadata
    let mut runner_id: Option<String> = None;
    let mut identity_headers = HeaderMap::new();
    let mut model_revision = None;
    let mut wol_sent = false;
    let is_streaming = request.stream.unwrap_or(false);
    // Check if batching should be used (enabled, non-streaming, has batch queue)
    let use_batching = state.batch_queue.is_some() && !is_streaming;

    // Compute model class for metrics tracking
    let model_class_str = model_request
        .effective_class(&state.config.models)
        .map(|c| c.as_str().to_string());

    if is_streaming {
        let stream_body = if state.config.gateway.enabled {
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
            let scheduled = match state
                .request_scheduler
                .chat_completion_stream(
                    &req_log.id,
                    &model,
                    &model_request,
                    affinity.clone(),
                    &request,
                )
                .await
            {
                Ok(scheduled) => scheduled,
                Err(SchedulerError::Wake(e)) => {
                    let e = crate::llm::OllamaError::ConnectionFailed(format!(
                        "Failed to wake inference runners: {}",
                        e
                    ));
                    let mut resp_log = AuditResponse::new(request_id, 500);
                    resp_log.response_body = e.to_string();
                    resp_log.latency_ms = start.elapsed().as_millis() as u64;
                    resp_log.model_class = model_class_str.clone();
                    let _ = state.audit_logger.log_response_async(&resp_log).await;
                    return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
                }
                Err(SchedulerError::Router(e)) => {
                    let status = e.client_status();
                    let message = e.to_string();
                    let mut resp_log = AuditResponse::new(request_id, status.as_u16());
                    resp_log.response_body = message.clone();
                    resp_log.latency_ms = start.elapsed().as_millis() as u64;
                    resp_log.model_class = model_class_str.clone();
                    let _ = state.audit_logger.log_response_async(&resp_log).await;
                    return Err((status, message));
                }
            };

            state
                .wake_service
                .keepalive_runner(scheduled.runner_id.clone());
            state
                .router_telemetry
                .emit(
                    "request_dispatched",
                    format!(
                        "Streaming request dispatched to {} using {}",
                        scheduled.runner_id, scheduled.resolved_model
                    ),
                    Some(req_log.id.clone()),
                    Some(scheduled.runner_id.clone()),
                    Some(scheduled.resolved_model.clone()),
                )
                .await;

            identity_headers = super::model_identity::headers(
                &scheduled.runner_id,
                scheduled.model_revision.as_deref(),
            );
            filter_gateway_stream(
                scheduled.response,
                StreamLogContext {
                    state: state.clone(),
                    request_id: request_id.clone(),
                    req_log: req_log.clone(),
                    user_email: auth_user.email.clone(),
                    start,
                    runner_id: Some(scheduled.runner_id.clone()),
                    wol_sent: scheduled.wol_sent,
                    model_class: model_class_str.clone(),
                },
            )
        } else if !state.circuit_breaker.is_available("ollama") {
            let e = crate::llm::OllamaError::ConnectionFailed(
                "Circuit breaker open: Ollama backend is unavailable".to_string(),
            );
            let mut resp_log = AuditResponse::new(request_id, 500);
            resp_log.response_body = e.to_string();
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.model_class = model_class_str.clone();
            let _ = state.audit_logger.log_response_async(&resp_log).await;
            return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
        } else {
            let result = state.ollama_client.chat_stream(&request, &model).await;
            if result.is_ok() {
                state.circuit_breaker.record_success("ollama");
            } else {
                state.circuit_breaker.record_failure("ollama");
            }
            match result {
                Ok(stream) => {
                    let mut resp_log = AuditResponse::new(request_id.clone(), 200);
                    resp_log.response_body = "[stream]".to_string();
                    resp_log.latency_ms = start.elapsed().as_millis() as u64;
                    resp_log.runner_id = runner_id.clone();
                    resp_log.wol_sent = wol_sent;
                    resp_log.model_class = model_class_str.clone();
                    let _ = state.audit_logger.log_response_async(&resp_log).await;
                    Body::from_stream(stream)
                }
                Err(e) => {
                    let mut resp_log = AuditResponse::new(request_id, 500);
                    resp_log.response_body = e.to_string();
                    resp_log.latency_ms = start.elapsed().as_millis() as u64;
                    resp_log.model_class = model_class_str.clone();
                    let _ = state.audit_logger.log_response_async(&resp_log).await;
                    return Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string()));
                }
            }
        };

        let stream_body = if keep_bodies {
            crate::audit::capture_response(
                stream_body,
                state.audit_logger.clone(),
                req_log.id.clone(),
            )
        } else {
            stream_body
        };
        let mut response = AxumResponse::new(stream_body);
        *response.status_mut() = StatusCode::OK;
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        simple_server::response_headers::replace(
            response.headers_mut(),
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache"),
        );
        response
            .headers_mut()
            .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        response.headers_mut().extend(identity_headers);
        return Ok(response);
    }

    let mut cancellation = state.request_cancellations.register(&req_log.id);
    let abort_registration = cancellation.take_abort_registration();
    let result = Abortable::new(
        async {
            if state.config.gateway.enabled {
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
                match state
                    .request_scheduler
                    .chat_completion(
                        &req_log.id,
                        &model,
                        &model_request,
                        affinity.clone(),
                        &request,
                        use_batching,
                    )
                    .await
                {
                    Ok(scheduled) => {
                        identity_headers = super::model_identity::headers(
                            &scheduled.runner_id,
                            scheduled.model_revision.as_deref(),
                        );
                        model_revision = scheduled.model_revision.clone();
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
                                    "Request dispatched to {} using {}",
                                    scheduled.runner_id, scheduled.resolved_model
                                ),
                                Some(req_log.id.clone()),
                                Some(scheduled.runner_id.clone()),
                                Some(scheduled.resolved_model.clone()),
                            )
                            .await;
                        Ok(scheduled.response)
                    }
                    Err(SchedulerError::Wake(e)) => Err(crate::llm::OllamaError::ConnectionFailed(
                        format!("Failed to wake inference runners: {}", e),
                    )),
                    Err(SchedulerError::Router(e)) => Err(crate::llm::OllamaError::Upstream {
                        status: e.client_status().as_u16(),
                        message: e.to_string(),
                    }),
                }
            } else if !state.circuit_breaker.is_available("ollama") {
                Err(crate::llm::OllamaError::ConnectionFailed(
                    "Circuit breaker open: Ollama backend is unavailable".to_string(),
                ))
            } else {
                let result = state.ollama_client.chat(&request, &model).await;
                if result.is_ok() {
                    state.circuit_breaker.record_success("ollama");
                } else {
                    state.circuit_breaker.record_failure("ollama");
                }
                result
            }
        },
        abort_registration,
    )
    .await;
    drop(cancellation);

    let result = match result {
        Ok(result) => result,
        Err(_) => {
            let mut resp_log = AuditResponse::new(request_id, 499);
            resp_log.response_body = "Cancelled by administrator".to_string();
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.runner_id = runner_id.clone();
            resp_log.wol_sent = wol_sent;
            resp_log.model_class = model_class_str.clone();
            let _ = state.audit_logger.log_response_async(&resp_log).await;
            state
                .router_telemetry
                .emit(
                    "request_cancelled",
                    "Request cancelled by administrator",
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
                status: Some(499),
                latency_ms: Some(resp_log.latency_ms as i64),
                tokens_prompt: None,
                tokens_completion: None,
                runner_id,
                wol_sent,
            });
            return Err((
                StatusCode::from_u16(499).expect("499 is a valid HTTP status"),
                "Request cancelled by administrator".to_string(),
            ));
        }
    };

    let (response, resp_log) = match result {
        Ok(resp) => {
            let metrics = resp.inference_metrics.clone();
            let client_resp = resp.strip_internal_metrics();
            let mut resp_log = AuditResponse::new(request_id, 200);
            if keep_bodies {
                resp_log.response_body = serde_json::to_string(&client_resp).unwrap_or_default();
            }
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.runner_id = runner_id.clone();
            resp_log.wol_sent = wol_sent;
            resp_log.model_class = model_class_str.clone();
            resp_log.inference_metrics = metrics;
            if let Some(ref usage) = client_resp.usage {
                resp_log.tokens_prompt = Some(usage.prompt_tokens);
                resp_log.tokens_completion = Some(usage.completion_tokens);
            }
            state
                .router_telemetry
                .emit(
                    "request_completed",
                    format!(
                        "Request completed with status 200 on {}",
                        runner_id.clone().unwrap_or_else(|| "unknown".to_string())
                    ),
                    Some(req_log.id.clone()),
                    runner_id.clone(),
                    req_log.model.clone(),
                )
                .await;
            (client_resp, resp_log)
        }
        Err(e) => {
            let status = e.client_status();
            let mut resp_log = AuditResponse::new(request_id, status.as_u16());
            resp_log.response_body = e.to_string();
            resp_log.latency_ms = start.elapsed().as_millis() as u64;
            resp_log.runner_id = runner_id.clone();
            resp_log.wol_sent = wol_sent;
            resp_log.model_class = model_class_str.clone();
            let _ = state.audit_logger.log_response_async(&resp_log).await;
            state
                .router_telemetry
                .emit(
                    "request_failed",
                    format!("Request failed: {}", e),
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
                status: Some(status.as_u16() as i32),
                latency_ms: Some(resp_log.latency_ms as i64),
                tokens_prompt: None,
                tokens_completion: None,
                runner_id,
                wol_sent,
            });
            return Err((status, e.to_string()));
        }
    };

    let _ = state.audit_logger.log_response_async(&resp_log).await;
    let _ = state.request_events.send(RequestEvent {
        id: req_log.id.clone(),
        timestamp: req_log.timestamp.to_rfc3339(),
        user_id: req_log.user_id.clone(),
        user_email: auth_user.email.clone(),
        request_path: req_log.request_path.clone(),
        model: req_log.model.clone(),
        client_ip: req_log.client_ip.clone(),
        status: Some(resp_log.status as i32),
        latency_ms: Some(resp_log.latency_ms as i64),
        tokens_prompt: resp_log.tokens_prompt.map(|v| v as i64),
        tokens_completion: resp_log.tokens_completion.map(|v| v as i64),
        runner_id: resp_log.runner_id.clone(),
        wol_sent: resp_log.wol_sent,
    });

    let mut body = serde_json::to_value(response)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    if let Some(revision) = model_revision {
        body["model_revision"] = revision.into();
    }
    let mut response = Json(body).into_response();
    response.headers_mut().extend(identity_headers);
    Ok(response)
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/chat/completions", post(chat_completions))
        .layer(simple_server::body_limit::BodyLimit::max(
            simple_ai_common::chat::CHAT_BODY_LIMIT,
        ))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::{buffer_gateway_chunk, parse_internal_metrics_event};
    use crate::models::chat::{ChatCompletionRequest, ChatMessage};
    use bytes::Bytes;
    use std::collections::VecDeque;

    #[tokio::test]
    async fn gateway_stream_audit_distinguishes_timeout_upstream_error_and_downstream_drop() {
        use super::*;
        use std::time::Duration;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        for (expected_status, client_timeout, drop_body) in [
            (502, None, false),
            (504, Some(Duration::from_millis(100)), false),
            (499, None, true),
        ] {
            let oidc = wiremock::MockServer::start().await;
            wiremock::Mock::given(wiremock::matchers::path(
                "/.well-known/openid-configuration",
            ))
            .respond_with(
                wiremock::ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"jwks_uri":format!("{}/jwks", oidc.uri())})),
            )
            .mount(&oidc)
            .await;
            wiremock::Mock::given(wiremock::matchers::path("/jwks"))
                .respond_with(
                    wiremock::ResponseTemplate::new(200).set_body_json(
                        serde_json::from_str::<serde_json::Value>(include_str!(
                            "../../tests/fixtures/test-oidc-jwks.json"
                        ))
                        .unwrap(),
                    ),
                )
                .mount(&oidc)
                .await;
            let mut config = crate::test_util::test_config();
            config.oidc.issuer = oidc.uri();
            let state = Arc::new(crate::test_util::create_test_state_with_config(config).await);
            let mut events = state.request_events.subscribe();
            let (tx, _rx) = tokio::sync::mpsc::channel(1);
            let status = serde_json::from_value(serde_json::json!({
                "health":"healthy", "capabilities":[], "engines":[]
            }))
            .unwrap();
            state
                .runner_registry
                .register("test".into(), "test".into(), None, status, None, tx, None)
                .await;
            let runner = state.runner_registry.get("test").await.unwrap();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let (release, released) = tokio::sync::oneshot::channel::<()>();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = [0; 2048];
                assert_ne!(socket.read(&mut request).await.unwrap(), 0);
                socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 999\r\n\r\ndata: {}\n\n").await.unwrap();
                let _ = released.await;
                // Truncate the declared body to simulate an upstream failure.
            });
            let mut builder = reqwest::Client::builder();
            if let Some(timeout) = client_timeout {
                builder = builder.timeout(timeout);
            }
            let response = builder
                .build()
                .unwrap()
                .get(format!("http://{address}"))
                .send()
                .await
                .unwrap();
            let req_log = Request::new("test-user".into(), "/v1/chat/completions".into());
            let context = StreamLogContext {
                state: state.clone(),
                request_id: req_log.id.clone(),
                req_log,
                user_email: None,
                start: Instant::now(),
                runner_id: Some("test".into()),
                wol_sent: false,
                model_class: None,
            };
            let body = filter_gateway_stream(
                RoutedStream {
                    model_revision: None,
                    response,
                    runner_id: "test".into(),
                    resolved_model: "model".into(),
                    reservation: state.runner_registry.reserve(&runner, "model"),
                },
                context,
            );
            let mut release = Some(release);
            if drop_body {
                drop(body);
            } else {
                if client_timeout.is_none() {
                    release.take().unwrap().send(()).unwrap();
                }
                assert!(simple_server::web::body::to_bytes(body, usize::MAX)
                    .await
                    .is_err());
            }
            let event = tokio::time::timeout(Duration::from_secs(2), events.recv())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(event.status, Some(expected_status));
            assert!(
                events.try_recv().is_err(),
                "must finalize the audit exactly once"
            );
            assert_eq!(state.runner_registry.get_active_requests("test").await, 0);
            drop(release);
            server.await.unwrap();
        }
    }

    /// A key with 0 retention stores no request or successful response
    /// bodies, streamed or not; its error responses and other keys are kept.
    #[tokio::test]
    async fn zero_hour_key_stores_no_bodies_but_keeps_error_responses() {
        use super::*;
        use crate::audit::RequestFilters;
        use tower::ServiceExt;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(path("/.well-known/openid-configuration"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    serde_json::json!({"jwks_uri": format!("{}/jwks", server.uri())}),
                ),
            )
            .mount(&server)
            .await;
        Mock::given(path("/jwks"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    serde_json::from_str::<serde_json::Value>(include_str!(
                        "../../tests/fixtures/test-oidc-jwks.json"
                    ))
                    .unwrap(),
                ),
            )
            .mount(&server)
            .await;
        let ollama_ok = ResponseTemplate::new(200).set_body_json(
            crate::test_util::mock_ollama::MockOllamaResponse::simple_text("tagged ok"),
        );
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ollama_ok)
            .up_to_n_times(3)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/api/chat"))
            .respond_with(ResponseTemplate::new(500).set_body_string("model exploded"))
            .mount(&server)
            .await;

        let mut config = crate::test_util::test_config();
        config.oidc.issuer = server.uri();
        config.ollama.base_url = server.uri();
        config.audit.body_retention_hours.insert("bulk".into(), 0);
        let state = Arc::new(crate::test_util::create_test_state_with_config(config).await);
        let user = state.audit_logger.find_or_create_user("u", None).unwrap();
        let mut secrets = std::collections::HashMap::new();
        for name in ["bulk", "normal"] {
            let (_, secret) = state
                .audit_logger
                .create_api_key(&user.id, name, &[])
                .unwrap();
            secrets.insert(name, secret);
        }
        let app = router(state.clone());
        let call = |key: &'static str, stream: bool| {
            let app = app.clone();
            let secret = secrets[key].clone();
            async move {
                let body = serde_json::json!({
                    "model": "class:fast",
                    "stream": stream,
                    "messages": [{"role": "user", "content": "tag this document"}],
                });
                let response = app
                    .oneshot(
                        simple_server::web::http::Request::builder()
                            .method("POST")
                            .uri("/chat/completions")
                            .header("content-type", "application/json")
                            .header("authorization", format!("Bearer {secret}"))
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let status = response.status();
                let _ = simple_server::web::body::to_bytes(response.into_body(), usize::MAX).await;
                status
            }
        };
        assert_eq!(call("bulk", false).await, StatusCode::OK);
        assert_eq!(call("normal", false).await, StatusCode::OK);
        assert_eq!(call("bulk", true).await, StatusCode::OK);
        assert_ne!(call("bulk", false).await, StatusCode::OK);
        state.audit_logger.flush();

        let (rows, _, _) = state
            .audit_logger
            .get_request_history(&RequestFilters::default(), 1, 10)
            .unwrap();
        assert_eq!(rows.len(), 4);
        for row in rows {
            let bodies = state
                .audit_logger
                .get_request_bodies(&row.id)
                .unwrap()
                .unwrap();
            let request = bodies.request_body.unwrap_or_default();
            let response = bodies.response_body.unwrap_or_default();
            match (row.api_key_name.as_deref().unwrap(), row.status.unwrap()) {
                ("bulk", 200) => {
                    assert_eq!(request, "");
                    assert!(response.is_empty() || response == "[stream]", "{response}");
                }
                ("bulk", _) => {
                    assert_eq!(request, "");
                    assert!(response.contains("model exploded"), "{response}");
                }
                ("normal", 200) => {
                    assert!(request.contains("tag this document"));
                    assert!(response.contains("tagged ok"));
                }
                other => panic!("unexpected row {other:?}"),
            }
            assert!(row.latency_ms.is_some(), "metadata row is kept");
        }
    }

    fn create_test_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            response_format: None,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some("Hello".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
            model: None,
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            tools: None,
            stream: None,
            prompt_cache_key: None,
        }
    }

    #[tokio::test]
    async fn test_chat_request_serialization() {
        let req = create_test_request();
        let json = serde_json::to_string(&req).unwrap();
        assert!(json.contains("Hello"));
        assert!(json.contains("user"));
    }

    #[tokio::test]
    async fn test_chat_completion_request_default_values() {
        let req = ChatCompletionRequest {
            response_format: None,
            messages: vec![],
            model: None,
            temperature: None,
            max_tokens: None,
            reasoning_effort: None,
            thinking_budget_tokens: None,
            tools: None,
            stream: None,
            prompt_cache_key: None,
        };
        assert!(req.messages.is_empty());
        assert!(req.model.is_none());
    }

    #[tokio::test]
    async fn test_chat_message_default_content() {
        let msg = ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        };
        assert!(msg.content.is_none());
        assert!(msg.tool_calls.is_none());
    }

    #[tokio::test]
    async fn test_chat_request_with_model_override() {
        let req = ChatCompletionRequest {
            response_format: None,
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some("Hi".into()),
                tool_calls: None,
                tool_call_id: None,
                reasoning_content: None,
            }],
            model: Some("custom-model".to_string()),
            temperature: Some(0.5),
            max_tokens: Some(100),
            reasoning_effort: None,
            thinking_budget_tokens: None,
            tools: None,
            stream: None,
            prompt_cache_key: None,
        };
        assert_eq!(req.model, Some("custom-model".to_string()));
        assert_eq!(req.temperature, Some(0.5));
    }

    #[test]
    fn test_parse_internal_metrics_event() {
        let event = r#"event: simple_ai_metrics
data: {"resolved_model":"model-a","engine_type":"llama_cpp","context_window":8192,"prompt_tokens":10,"completion_tokens":5}
"#;

        let metrics = parse_internal_metrics_event(event).unwrap();
        assert_eq!(metrics.resolved_model, Some("model-a".to_string()));
        assert_eq!(metrics.engine_type, Some("llama_cpp".to_string()));
        assert_eq!(metrics.context_window, Some(8192));
        assert_eq!(metrics.prompt_tokens, Some(10));
        assert_eq!(metrics.completion_tokens, Some(5));
    }

    #[test]
    fn test_gateway_stream_buffers_split_utf8_codepoint() {
        let event = "data: {\"choices\":[{\"delta\":{\"content\":\"città\"}}]}\n\n";
        let bytes = event.as_bytes();
        let split = bytes
            .windows(2)
            .position(|window| window == "à".as_bytes())
            .expect("test event contains a multibyte character")
            + 1;
        let mut buffer = Vec::new();
        let mut pending = VecDeque::<Bytes>::new();
        let mut metrics = None;

        buffer_gateway_chunk(&mut buffer, &mut pending, &mut metrics, &bytes[..split]);
        assert!(pending.is_empty());

        buffer_gateway_chunk(&mut buffer, &mut pending, &mut metrics, &bytes[split..]);
        assert_eq!(pending.pop_front().unwrap().as_ref(), bytes);
        assert!(buffer.is_empty());
    }
}
