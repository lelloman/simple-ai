//! `/v1/jobs` and `/v1/sessions`: submit work to run later, then read results
//! by job, or as a session's event stream (HTTP polling or WebSocket).

use std::net::SocketAddr;
use std::sync::Arc;

use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde::Deserialize;
use simple_ai_common::{ChatCompletionRequest, OcrOptions};
use simple_server::web::{
    extract::{ConnectInfo, Multipart, Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    ws::{Message, WebSocket, WebSocketUpgrade},
    Json, Router,
};

use super::auth_helpers::authenticate_inference_request;
use super::embeddings::EmbeddingRequest;
use crate::auth::AuthUser;
use crate::gateway::{can_request_model, deferred::OCR_SELECTOR, ModelClass, ModelRequest};
use crate::jobs::{
    store::{NewTask, SessionRow},
    valid_task_id, JobService, Submission, SubmitError, TaskKind,
};
use crate::AppState;

const DEFAULT_FILE_NAME: &str = "upload.bin";
/// Room for the spec and multipart framing on top of the input file.
const SPEC_ALLOWANCE: usize = 1024 * 1024;
const DEFAULT_LIST_LIMIT: usize = 100;
const MAX_LIST_LIMIT: usize = 1000;
/// Request header carrying a session token.
pub const SESSION_HEADER: &str = "x-simple-ai-session";
const MAX_POLL_WAIT_SECS: u64 = 30;
const WS_AUTH_TIMEOUT: Duration = Duration::from_secs(10);
const WS_PING_INTERVAL: Duration = Duration::from_secs(30);
const EVENT_BATCH: usize = 100;

pub fn router(state: Arc<AppState>) -> Router {
    let max_body = state
        .jobs
        .as_ref()
        .map_or(0, |jobs| jobs.config().max_job_bytes as usize)
        + SPEC_ALLOWANCE;
    Router::new()
        .route("/jobs", get(list_jobs).post(create_job))
        .route("/jobs/{id}", get(get_job).delete(delete_job))
        .route("/sessions/{id}", get(get_session).delete(delete_session))
        .route("/sessions/{id}/events", get(session_events))
        .route("/sessions/{id}/ws", get(session_ws))
        .layer(simple_server::body_limit::BodyLimit::max(max_body))
        .with_state(state)
}

type ApiError = (StatusCode, String);

fn jobs(state: &AppState) -> Result<&Arc<JobService>, ApiError> {
    state
        .jobs
        .as_ref()
        .ok_or((StatusCode::NOT_FOUND, "async jobs are not enabled".into()))
}

fn session_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(SESSION_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|v| !v.is_empty())
}

fn internal(error: SubmitError) -> ApiError {
    tracing::error!(%error, "Job store error");
    (StatusCode::INTERNAL_SERVER_ERROR, error.to_string())
}

fn session_not_found() -> ApiError {
    (StatusCode::NOT_FOUND, "session not found".into())
}

/// Resolve access to session `id`: its token in `X-Simple-AI-Session`, or the
/// owner's normal credentials.
async fn authorize_session(
    state: &AppState,
    jobs: &JobService,
    headers: &HeaderMap,
    peer: Option<SocketAddr>,
    id: &str,
) -> Result<SessionRow, ApiError> {
    if let Some(token) = session_token(headers) {
        return match jobs.session_for_token(token).map_err(internal)? {
            Some(session) if session.id == id => Ok(session),
            _ => Err(session_not_found()),
        };
    }
    let (_, user) = authenticate_inference_request(state, headers, peer).await?;
    match jobs.session(id).map_err(internal)? {
        Some(session) if session.user_id == user.id => Ok(session),
        _ => Err(session_not_found()),
    }
}

fn submit_error(error: SubmitError) -> Response {
    let message = error.to_string();
    match error {
        SubmitError::Invalid(_) => (StatusCode::BAD_REQUEST, message).into_response(),
        SubmitError::UserQuota { retry_after_secs } => (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, HeaderValue::from(retry_after_secs))],
            message,
        )
            .into_response(),
        SubmitError::InputAreaFull { retry_after_secs } => (
            StatusCode::SERVICE_UNAVAILABLE,
            [(header::RETRY_AFTER, HeaderValue::from(retry_after_secs))],
            message,
        )
            .into_response(),
        SubmitError::Internal(_) => {
            tracing::error!(%message, "Job store error");
            (StatusCode::INTERNAL_SERVER_ERROR, message).into_response()
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct JobSpec {
    #[serde(default)]
    deadline_secs: Option<u64>,
    #[serde(default)]
    metadata: Option<serde_json::Value>,
    tasks: Vec<TaskSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskSpec {
    #[serde(default)]
    id: Option<String>,
    #[serde(rename = "type")]
    kind: String,
    /// Request body for `embeddings` and `chat.completions`.
    #[serde(default)]
    body: Option<serde_json::Value>,
    /// Options for `ocr`.
    #[serde(default)]
    options: Option<serde_json::Value>,
}

fn model_selector(request: &ModelRequest) -> String {
    match request {
        ModelRequest::Specific(model) => model.clone(),
        ModelRequest::Class(class) => format!("class:{class}"),
    }
}

/// Validate one task with the same rules as its sync endpoint.
fn validate_task(
    state: &AppState,
    auth_user: &AuthUser,
    has_input: bool,
    index: usize,
    spec: TaskSpec,
) -> Result<NewTask, String> {
    let task_id = spec.id.unwrap_or_else(|| format!("t{index}"));
    if !valid_task_id(&task_id) {
        return Err(format!(
            "task id {task_id:?} must be 1-64 characters of letters, digits, '_', '.' or '-'"
        ));
    }
    let kind = TaskKind::parse(&spec.kind).ok_or_else(|| {
        let supported: Vec<_> = TaskKind::ALL.iter().map(|k| k.as_str()).collect();
        format!(
            "task {task_id}: unknown type {:?}; supported: {}",
            spec.kind,
            supported.join(", ")
        )
    })?;
    // Parse `body` for a JSON task type; such types take no `options`.
    fn body<T: serde::de::DeserializeOwned>(
        task_id: &str,
        kind: TaskKind,
        body: Option<serde_json::Value>,
        options: &Option<serde_json::Value>,
    ) -> Result<T, String> {
        if options.is_some() {
            return Err(format!(
                "task {task_id}: {} does not take options",
                kind.as_str()
            ));
        }
        serde_json::from_value(
            body.ok_or_else(|| format!("task {task_id}: {} needs a body", kind.as_str()))?,
        )
        .map_err(|e| format!("task {task_id}: invalid body: {e}"))
    }
    // Model rules shared by the class-routed text endpoints.
    let class_model = |model: &str, class: Option<ModelClass>| -> Result<String, String> {
        let model_request = ModelRequest::parse(model);
        if let (Some(required), ModelRequest::Class(class)) = (class, &model_request) {
            if *class != required {
                return Err(format!(
                    "task {task_id}: {} requires class:{required} or a specific model",
                    kind.as_str()
                ));
            }
        }
        if !can_request_model(&auth_user.roles, &model_request) {
            return Err(format!(
                "task {task_id}: permission denied: request a class or use a model:specific role"
            ));
        }
        Ok(model_selector(&model_request))
    };
    if kind.needs_input() && !has_input {
        return Err(format!("task {task_id}: {} needs a file", kind.as_str()));
    }
    let field_error =
        |field: &str| format!("task {task_id}: {} does not take {field}", kind.as_str());
    let (selector, request) = match kind {
        TaskKind::Ocr => {
            if spec.body.is_some() {
                return Err(field_error("body"));
            }
            let options: OcrOptions = match spec.options {
                Some(value) => serde_json::from_value(value)
                    .map_err(|e| format!("task {task_id}: invalid options: {e}"))?,
                None => OcrOptions::default(),
            };
            (
                OCR_SELECTOR.to_string(),
                serde_json::to_string(&options).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::Embeddings => {
            if spec.options.is_some() {
                return Err(field_error("options"));
            }
            let mut request: EmbeddingRequest = serde_json::from_value(
                spec.body
                    .ok_or_else(|| format!("task {task_id}: embeddings needs a body"))?,
            )
            .map_err(|e| format!("task {task_id}: invalid body: {e}"))?;
            let model_request = ModelRequest::parse(&request.model);
            if !can_request_model(&auth_user.roles, &model_request) {
                return Err(format!(
                    "task {task_id}: permission denied: cannot request specific models. Use class:embed-small or class:embed-large."
                ));
            }
            let selector = model_selector(&model_request);
            if selector == simple_ai_common::text_embeddings::MODEL_ID {
                simple_ai_common::text_embeddings::validate(&request.input.clone().into_vec())
                    .map_err(|e| format!("task {task_id}: {e}"))?;
            }
            request.model = selector.clone();
            (
                selector,
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::ChatCompletions => {
            if spec.options.is_some() {
                return Err(field_error("options"));
            }
            let request: ChatCompletionRequest = serde_json::from_value(
                spec.body
                    .ok_or_else(|| format!("task {task_id}: chat.completions needs a body"))?,
            )
            .map_err(|e| format!("task {task_id}: invalid body: {e}"))?;
            if request.stream == Some(true) {
                return Err(format!(
                    "task {task_id}: streaming is not available in jobs"
                ));
            }
            if request.prompt_cache_key.is_some() {
                return Err(format!(
                    "task {task_id}: prompt_cache_key is not available in jobs"
                ));
            }
            let model_request = match &request.model {
                Some(model) => ModelRequest::parse(model),
                None if auth_user.has_role("model:specific") => {
                    ModelRequest::Specific(state.config.ollama.model.clone())
                }
                None => ModelRequest::Class(ModelClass::Fast),
            };
            if !can_request_model(&auth_user.roles, &model_request) {
                return Err(format!(
                    "task {task_id}: permission denied: cannot request specific models. Use class:fast or class:big."
                ));
            }
            (
                model_selector(&model_request),
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::Translations => {
            let request: simple_ai_common::TranslationRequest =
                body(&task_id, kind, spec.body, &spec.options)?;
            request
                .validate()
                .map_err(|e| format!("task {task_id}: {e}"))?;
            let selector = class_model(&request.model, Some(ModelClass::Translate))?;
            (
                selector,
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::Summaries => {
            let request: simple_ai_common::SummaryRequest =
                body(&task_id, kind, spec.body, &spec.options)?;
            request
                .validate()
                .map_err(|e| format!("task {task_id}: {e}"))?;
            let selector = class_model(&request.model, Some(ModelClass::Summarize))?;
            (
                selector,
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::Classifications => {
            let request: simple_ai_common::ClassificationRequest =
                body(&task_id, kind, spec.body, &spec.options)?;
            super::classifications::validate(&request)
                .map_err(|(_, e)| format!("task {task_id}: {e}"))?;
            let selector = class_model(&request.model, None)?;
            (
                selector,
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::Extractions => {
            let request: simple_ai_common::ExtractionRequest =
                body(&task_id, kind, spec.body, &spec.options)?;
            request
                .validate()
                .map_err(|e| format!("task {task_id}: {e}"))?;
            let selector = class_model(&request.model, Some(ModelClass::InformationExtraction))?;
            (
                selector,
                serde_json::to_string(&request).map_err(|e| e.to_string())?,
            )
        }
        TaskKind::ImageEmbeddings | TaskKind::Faces => {
            if spec.body.is_some() {
                return Err(field_error("body"));
            }
            let options = spec
                .options
                .ok_or_else(|| format!("task {task_id}: {} needs options", kind.as_str()))?;
            let model = if kind == TaskKind::Faces {
                let options: simple_ai_common::FaceOptions =
                    serde_json::from_value(options.clone())
                        .map_err(|e| format!("task {task_id}: invalid options: {e}"))?;
                options
                    .validate()
                    .map_err(|e| format!("task {task_id}: {e}"))?;
                options.model
            } else {
                serde_json::from_value::<simple_ai_common::ImageEmbeddingOptions>(options.clone())
                    .map_err(|e| format!("task {task_id}: invalid options: {e}"))?
                    .model
            };
            super::vision::check_vision_model(&auth_user.roles, &model, &state.config.models)
                .map_err(|e| format!("task {task_id}: {e}"))?;
            (model, options.to_string())
        }
        TaskKind::AudioEmbeddings => {
            if spec.body.is_some() {
                return Err(field_error("body"));
            }
            let options: simple_ai_common::AudioEmbeddingOptions = serde_json::from_value(
                spec.options
                    .ok_or_else(|| format!("task {task_id}: audio.embeddings needs options"))?,
            )
            .map_err(|e| format!("task {task_id}: invalid options: {e}"))?;
            let model_request = ModelRequest::parse(&options.model);
            if !matches!(model_request, ModelRequest::Specific(_)) {
                return Err(format!(
                    "task {task_id}: audio.embeddings requires a specific model id"
                ));
            }
            if !super::audio_embeddings::can_request_audio_embedding_model(
                &auth_user.roles,
                &model_request,
                &options.model,
                &state.config.models,
            ) {
                return Err(format!(
                    "task {task_id}: permission denied: configure the model under [models].audio_embeddings or use a model:specific role"
                ));
            }
            (
                options.model.clone(),
                serde_json::to_string(&options).map_err(|e| e.to_string())?,
            )
        }
    };
    Ok(NewTask {
        task_id,
        kind: kind.as_str().to_string(),
        selector,
        request,
    })
}

/// POST /v1/jobs (multipart: `spec` JSON, optional `file`).
async fn create_job(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let (auth_user, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;
    if !state.config.gateway.enabled {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "async jobs require gateway mode".into(),
        ));
    }

    let mut spec: Option<JobSpec> = None;
    let mut input: Option<(String, Vec<u8>)> = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
    {
        match field.name().unwrap_or("") {
            "spec" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                spec = Some(
                    serde_json::from_str(&text)
                        .map_err(|e| (StatusCode::BAD_REQUEST, format!("invalid spec: {e}")))?,
                );
            }
            "file" => {
                let name = field
                    .file_name()
                    .map(str::to_owned)
                    .unwrap_or_else(|| DEFAULT_FILE_NAME.to_string());
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
                input = Some((name, bytes.to_vec()));
            }
            other => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("unexpected multipart field {other:?}; expected spec and file"),
                ))
            }
        }
    }
    let spec = spec.ok_or((
        StatusCode::BAD_REQUEST,
        "missing multipart field spec".to_string(),
    ))?;
    // Joining a session takes its token as well as the owner's credentials.
    let session = match session_token(&headers) {
        Some(token) => match jobs.session_for_token(token).map_err(internal)? {
            Some(session) if session.user_id == user.id => Some(session),
            _ => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "unknown session token for this user".into(),
                ))
            }
        },
        None => None,
    };

    let mut tasks = Vec::with_capacity(spec.tasks.len());
    for (index, task) in spec.tasks.into_iter().enumerate() {
        let task = validate_task(&state, &auth_user, input.is_some(), index, task)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        if tasks.iter().any(|t: &NewTask| t.task_id == task.task_id) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("duplicate task id {}", task.task_id),
            ));
        }
        tasks.push(task);
    }

    let submission = Submission {
        user_id: user.id,
        deadline_secs: spec.deadline_secs,
        metadata: spec.metadata,
        input,
        tasks,
        session,
    };
    Ok(match jobs.submit(submission).await {
        Ok(submitted) => {
            let mut body = serde_json::to_value(&submitted.job)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            if let (Some(token), Some(object)) = (submitted.session_token, body.as_object_mut()) {
                object.insert("session_token".into(), token.into());
            }
            (StatusCode::ACCEPTED, Json(body)).into_response()
        }
        Err(error) => submit_error(error),
    })
}

#[derive(Debug, Deserialize)]
struct ListQuery {
    #[serde(default)]
    after: Option<i64>,
    #[serde(default)]
    limit: Option<usize>,
}

/// GET /v1/jobs?after=<cursor>&limit=<n>: the caller's jobs, oldest first,
/// without results.
async fn list_jobs(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Query(query): Query<ListQuery>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let (_, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;
    let limit = query
        .limit
        .unwrap_or(DEFAULT_LIST_LIMIT)
        .clamp(1, MAX_LIST_LIMIT);
    let data = match jobs.list(&user.id, query.after.unwrap_or(0), limit) {
        Ok(data) => data,
        Err(error) => return Ok(submit_error(error)),
    };
    let next_after = (data.len() == limit)
        .then(|| data.last().map(|job| job.cursor))
        .flatten();
    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data,
        "next_after": next_after,
    }))
    .into_response())
}

/// GET /v1/jobs/{id}: status and results.
async fn get_job(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let found = if let Some(token) = session_token(&headers) {
        match jobs.session_for_token(token).map_err(internal)? {
            Some(session) => jobs.get_in_session(&session.id, &id).await,
            None => Ok(None),
        }
    } else {
        let (_, user) = authenticate_inference_request(
            &state,
            &headers,
            connect_info.as_ref().ok().map(|c| c.0),
        )
        .await?;
        jobs.get(&user.id, &id, true).await
    };
    Ok(match found {
        Ok(Some(view)) => Json(view).into_response(),
        Ok(None) => (StatusCode::NOT_FOUND, "job not found").into_response(),
        Err(error) => submit_error(error),
    })
}

/// DELETE /v1/jobs/{id}: cancel pending tasks and delete the job and results.
async fn delete_job(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let (_, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;
    Ok(match jobs.delete(&user.id, &id).await {
        Ok(true) => {
            Json(serde_json::json!({"id": id, "object": "job", "deleted": true})).into_response()
        }
        Ok(false) => (StatusCode::NOT_FOUND, "job not found").into_response(),
        Err(error) => submit_error(error),
    })
}

/// GET /v1/sessions/{id}: counts and the newest event sequence number.
async fn get_session(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let peer = connect_info.as_ref().ok().map(|c| c.0);
    let session = authorize_session(&state, &jobs, &headers, peer, &id).await?;
    let view = jobs.session_view(&session).map_err(internal)?;
    Ok(Json(view).into_response())
}

/// DELETE /v1/sessions/{id}: cancel and delete all its jobs, then the session.
async fn delete_session(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let peer = connect_info.as_ref().ok().map(|c| c.0);
    let session = authorize_session(&state, &jobs, &headers, peer, &id).await?;
    let deleted = jobs.delete_session(&session).await.map_err(internal)?;
    Ok(Json(serde_json::json!({
        "id": id, "object": "session", "deleted": true, "jobs_deleted": deleted
    }))
    .into_response())
}

#[derive(Debug, Deserialize)]
struct EventsQuery {
    #[serde(default)]
    after: Option<i64>,
    #[serde(default)]
    limit: Option<usize>,
    /// Long-poll: seconds to wait for a new event when none is pending.
    #[serde(default)]
    wait: Option<u64>,
}

/// GET /v1/sessions/{id}/events?after=<seq>&limit=<n>&wait=<secs>
async fn session_events(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<EventsQuery>,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let peer = connect_info.as_ref().ok().map(|c| c.0);
    let session = authorize_session(&state, &jobs, &headers, peer, &id).await?;
    let after = query.after.unwrap_or(0);
    let limit = query
        .limit
        .unwrap_or(DEFAULT_LIST_LIMIT)
        .clamp(1, MAX_LIST_LIMIT);
    let wait = Duration::from_secs(query.wait.unwrap_or(0).min(MAX_POLL_WAIT_SECS));
    let deadline = tokio::time::Instant::now() + wait;
    let mut changes = jobs.subscribe_events();
    let data = loop {
        changes.borrow_and_update();
        let data = jobs
            .events(&session.id, after, limit)
            .await
            .map_err(internal)?;
        if !data.is_empty() {
            break data;
        }
        match tokio::time::timeout_at(deadline, changes.changed()).await {
            Ok(Ok(())) => continue,
            _ => break data,
        }
    };
    let last_seq = data.last().map_or(after, |e| e.seq);
    Ok(Json(serde_json::json!({
        "object": "list",
        "data": data,
        "last_seq": last_seq,
    }))
    .into_response())
}

#[derive(Debug, Deserialize)]
struct WsQuery {
    #[serde(default)]
    after: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WsClientMessage {
    Auth { token: String },
}

/// GET /v1/sessions/{id}/ws?after=<seq>: the session's events after `seq`,
/// then live ones. Authenticate with the owner's credentials or
/// `X-Simple-AI-Session` on the upgrade request, or by sending
/// `{"type":"auth","token":"<session token>"}` first.
async fn session_ws(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<WsQuery>,
    ws: WebSocketUpgrade,
) -> Result<Response, ApiError> {
    let jobs = jobs(&state)?.clone();
    let peer = connect_info.as_ref().ok().map(|c| c.0);
    let pre_authorized =
        if headers.contains_key(header::AUTHORIZATION) || session_token(&headers).is_some() {
            Some(authorize_session(&state, &jobs, &headers, peer, &id).await?)
        } else {
            None
        };
    let after = query.after.unwrap_or(0);
    Ok(ws.on_upgrade(move |socket| async move {
        run_session_ws(socket, jobs, id, pre_authorized, after).await;
    }))
}

async fn send_json(
    tx: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    value: &serde_json::Value,
) -> bool {
    tx.send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

async fn run_session_ws(
    socket: WebSocket,
    jobs: Arc<JobService>,
    id: String,
    pre_authorized: Option<SessionRow>,
    mut after: i64,
) {
    let (mut tx, mut rx) = socket.split();
    let session = match pre_authorized {
        Some(session) => session,
        None => {
            let token = match tokio::time::timeout(WS_AUTH_TIMEOUT, rx.next()).await {
                Ok(Some(Ok(Message::Text(text)))) => {
                    match serde_json::from_str::<WsClientMessage>(&text) {
                        Ok(WsClientMessage::Auth { token }) => token,
                        Err(_) => String::new(),
                    }
                }
                _ => String::new(),
            };
            match jobs.session_for_token(&token) {
                Ok(Some(session)) if !token.is_empty() && session.id == id => session,
                _ => {
                    let _ = send_json(
                        &mut tx,
                        &serde_json::json!({"type": "auth_error", "message": "session not found"}),
                    )
                    .await;
                    let _ = tx.close().await;
                    return;
                }
            }
        }
    };
    if !send_json(
        &mut tx,
        &serde_json::json!({"type": "auth_ok", "session_id": session.id}),
    )
    .await
    {
        return;
    }

    let mut changes = jobs.subscribe_events();
    let mut ping = tokio::time::interval(WS_PING_INTERVAL);
    ping.tick().await;
    loop {
        changes.borrow_and_update();
        let events = match jobs.events(&session.id, after, EVENT_BATCH).await {
            Ok(events) => events,
            Err(error) => {
                tracing::warn!(%error, session_id = %session.id, "Session event read failed");
                break;
            }
        };
        let caught_up = events.len() < EVENT_BATCH;
        for event in events {
            after = event.seq;
            let mut value = serde_json::to_value(&event).unwrap_or_default();
            if let Some(object) = value.as_object_mut() {
                // The event's own `type` (task_completed, ...) moves to `event`.
                if let Some(kind) = object.remove("type") {
                    object.insert("event".into(), kind);
                }
                object.insert("type".into(), "event".into());
            }
            if !send_json(&mut tx, &value).await {
                return;
            }
        }
        if !caught_up {
            continue;
        }
        if matches!(jobs.session(&session.id), Ok(None)) {
            let _ = send_json(&mut tx, &serde_json::json!({"type": "session_deleted"})).await;
            break;
        }
        tokio::select! {
            changed = changes.changed() => {
                if changed.is_err() {
                    break;
                }
            }
            _ = ping.tick() => {
                if tx.send(Message::Ping(Vec::new().into())).await.is_err() {
                    break;
                }
            }
            incoming = rx.next() => match incoming {
                Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                Some(Ok(_)) => {}
            },
        }
    }
    let _ = tx.close().await;
}
