//! `/v1/jobs`: submit work to run later, then poll for results.

use std::net::SocketAddr;
use std::sync::Arc;

use serde::Deserialize;
use simple_ai_common::{ChatCompletionRequest, OcrOptions};
use simple_server::web::{
    extract::{ConnectInfo, Multipart, Path, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};

use super::auth_helpers::authenticate_inference_request;
use super::embeddings::EmbeddingRequest;
use crate::auth::AuthUser;
use crate::gateway::{can_request_model, deferred::OCR_SELECTOR, ModelClass, ModelRequest};
use crate::jobs::{store::NewTask, valid_task_id, JobService, Submission, SubmitError, TaskKind};
use crate::AppState;

const DEFAULT_FILE_NAME: &str = "upload.bin";
/// Room for the spec and multipart framing on top of the input file.
const SPEC_ALLOWANCE: usize = 1024 * 1024;
const DEFAULT_LIST_LIMIT: usize = 100;
const MAX_LIST_LIMIT: usize = 1000;

pub fn router(state: Arc<AppState>) -> Router {
    let max_body = state
        .jobs
        .as_ref()
        .map_or(0, |jobs| jobs.config().max_job_bytes as usize)
        + SPEC_ALLOWANCE;
    Router::new()
        .route("/jobs", get(list_jobs).post(create_job))
        .route("/jobs/{id}", get(get_job).delete(delete_job))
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
        format!(
            "task {task_id}: unknown type {:?}; supported: ocr, embeddings, chat.completions",
            spec.kind
        )
    })?;
    let field_error =
        |field: &str| format!("task {task_id}: {} does not take {field}", kind.as_str());
    let (selector, request) = match kind {
        TaskKind::Ocr => {
            if spec.body.is_some() {
                return Err(field_error("body"));
            }
            if !has_input {
                return Err(format!("task {task_id}: ocr needs a file"));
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
    };
    Ok(match jobs.submit(submission).await {
        Ok(view) => (StatusCode::ACCEPTED, Json(view)).into_response(),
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
    let (_, user) =
        authenticate_inference_request(&state, &headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;
    Ok(match jobs.get(&user.id, &id, true).await {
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
