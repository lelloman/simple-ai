//! Image embeddings (`/v1/images/embeddings`, `/v1/images/text-embeddings`)
//! and face analysis (`/v1/faces`), served by runners' vision engine.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use serde::de::DeserializeOwned;
use serde::Serialize;
use simple_ai_common::{
    FaceOptions, FaceResponse, ImageEmbeddingOptions, ImageEmbeddingResponse,
    ImageTextEmbeddingRequest, ImageTextEmbeddingResponse,
};
use simple_server::web::{
    extract::{ConnectInfo, Multipart, State},
    http::{HeaderMap, StatusCode},
    routing::post,
    Json, Router,
};

use super::auth_helpers::authenticate_inference_request;
use crate::auth::AuthUser;
use crate::config::ModelsConfig;
use crate::gateway::{can_request_model, classify_model, ModelClass, ModelRequest, SchedulerError};
use crate::models::request::{Request, Response};
use crate::{AppState, RequestEvent};

const DEFAULT_FILE_NAME: &str = "upload.bin";
pub(crate) const IMAGE_EMBEDDINGS_PATH: &str = "/v1/images/embeddings";
pub(crate) const IMAGE_TEXT_EMBEDDINGS_PATH: &str = "/v1/images/text-embeddings";
pub(crate) const FACES_PATH: &str = "/v1/faces";

type ApiError = (StatusCode, String);

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/images/embeddings", post(image_embeddings))
        .route("/images/text-embeddings", post(image_text_embeddings))
        .route("/faces", post(faces))
        .layer(simple_server::body_limit::BodyLimit::max(100 * 1024 * 1024))
        .with_state(state)
}

/// Vision models are requested by id. A model listed under `[models].vision`
/// may be requested by any caller; others need `model:specific`.
pub(crate) fn check_vision_model(
    roles: &[String],
    model: &str,
    models_config: &ModelsConfig,
) -> Result<ModelRequest, String> {
    let model_request = ModelRequest::parse(model);
    if !matches!(model_request, ModelRequest::Specific(_)) {
        return Err("vision endpoints require a specific model id".to_string());
    }
    if !can_request_model(roles, &model_request)
        && classify_model(model, models_config) != Some(ModelClass::Vision)
    {
        return Err(
            "Permission denied: configure the model under [models].vision or use a token with model:specific"
                .to_string(),
        );
    }
    Ok(model_request)
}

/// The `file` and parsed `options` parts of a multipart upload.
async fn read_upload<T: DeserializeOwned>(
    mut multipart: Multipart,
) -> Result<(String, Vec<u8>, T), ApiError> {
    let bad = |e: String| (StatusCode::BAD_REQUEST, e);
    let mut file_name = DEFAULT_FILE_NAME.to_string();
    let mut file_bytes = None;
    let mut options = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| bad(e.to_string()))?
    {
        match field.name().unwrap_or("") {
            "file" => {
                if let Some(name) = field.file_name() {
                    file_name = name.to_string();
                }
                file_bytes = Some(
                    field
                        .bytes()
                        .await
                        .map_err(|e| bad(e.to_string()))?
                        .to_vec(),
                );
            }
            "options" => {
                let text = field.text().await.map_err(|e| bad(e.to_string()))?;
                options = Some(
                    serde_json::from_str(&text)
                        .map_err(|e| bad(format!("invalid options: {e}")))?,
                );
            }
            _ => {}
        }
    }
    let file_bytes = file_bytes.ok_or_else(|| bad("missing multipart file".into()))?;
    if file_bytes.is_empty() {
        return Err(bad("file is empty".into()));
    }
    Ok((
        file_name,
        file_bytes,
        options.ok_or_else(|| bad("missing multipart options".into()))?,
    ))
}

async fn image_embeddings(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Json<ImageEmbeddingResponse>, ApiError> {
    let auth = authenticate(&state, &connect_info, &headers).await?;
    let (file_name, file_bytes, options) = read_upload::<ImageEmbeddingOptions>(multipart).await?;
    run(
        &state,
        &connect_info,
        &headers,
        auth,
        IMAGE_EMBEDDINGS_PATH,
        &options.model.clone(),
        Some((file_name, file_bytes)),
        &options,
    )
    .await
}

async fn image_text_embeddings(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    Json(request): Json<ImageTextEmbeddingRequest>,
) -> Result<Json<ImageTextEmbeddingResponse>, ApiError> {
    request
        .validate()
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let auth = authenticate(&state, &connect_info, &headers).await?;
    run(
        &state,
        &connect_info,
        &headers,
        auth,
        IMAGE_TEXT_EMBEDDINGS_PATH,
        &request.model.clone(),
        None,
        &request,
    )
    .await
}

async fn faces(
    State(state): State<Arc<AppState>>,
    connect_info: Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Json<FaceResponse>, ApiError> {
    let auth = authenticate(&state, &connect_info, &headers).await?;
    let (file_name, file_bytes, options) = read_upload::<FaceOptions>(multipart).await?;
    options
        .validate()
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    run(
        &state,
        &connect_info,
        &headers,
        auth,
        FACES_PATH,
        &options.model.clone(),
        Some((file_name, file_bytes)),
        &options,
    )
    .await
}

async fn authenticate(
    state: &AppState,
    connect_info: &Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: &HeaderMap,
) -> Result<(AuthUser, crate::models::user::User), ApiError> {
    let auth =
        authenticate_inference_request(state, headers, connect_info.as_ref().ok().map(|c| c.0))
            .await?;
    if !state.config.gateway.enabled {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "vision endpoints require gateway mode and a runner with the vision engine".to_string(),
        ));
    }
    Ok(auth)
}

/// Check the model, log, wait in the deferred queue if asked, dispatch.
#[allow(clippy::too_many_arguments)]
async fn run<Body: Serialize, Resp: DeserializeOwned>(
    state: &AppState,
    connect_info: &Result<ConnectInfo<SocketAddr>, simple_server::extract::RejectionResponse>,
    headers: &HeaderMap,
    (auth_user, user): (AuthUser, crate::models::user::User),
    path: &str,
    model: &str,
    file: Option<(String, Vec<u8>)>,
    body: &Body,
) -> Result<Json<Resp>, ApiError> {
    let start = Instant::now();
    let model_request = check_vision_model(&auth_user.roles, model, &state.config.models)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let body = serde_json::to_value(body).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let mut req_log = Request::new(user.id.clone(), path.to_string());
    req_log.model = Some(model.to_string());
    super::auth_helpers::attribute_request(
        &mut req_log,
        &auth_user,
        headers,
        connect_info.as_ref().ok().map(|c| c.0),
        &state.config.trusted_proxies,
    );
    req_log.request_body = body.to_string();
    let request_id = state
        .audit_logger
        .log_request(&req_log)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let _deferred = state
        .request_scheduler
        .defer(
            model,
            crate::gateway::deferred::max_wait_for(
                &state.config,
                headers,
                auth_user.api_key_name.as_deref(),
                model,
            ),
        )
        .await;
    let result = state
        .request_scheduler
        .vision::<Resp>(&req_log.id, model, &model_request, path, file, body)
        .await;

    let mut resp_log;
    let mut runner_id = None;
    let mut wol_sent = false;
    let outcome = match result {
        Ok(scheduled) => {
            runner_id = Some(scheduled.runner_id.clone());
            wol_sent = scheduled.wol_sent;
            state
                .wake_service
                .keepalive_runner(scheduled.runner_id.clone());
            resp_log = Response::new(request_id, 200);
            Ok(Json(scheduled.response))
        }
        Err(error) => {
            let status = match &error {
                SchedulerError::Router(e) => e.client_status(),
                SchedulerError::Wake(_) => StatusCode::INTERNAL_SERVER_ERROR,
            };
            let message = match error {
                SchedulerError::Wake(e) => format!("Failed to wake inference runners: {e}"),
                SchedulerError::Router(e) => e.to_string(),
            };
            resp_log = Response::new(request_id, status.as_u16());
            resp_log.response_body = message.clone();
            Err((status, message))
        }
    };
    resp_log.latency_ms = start.elapsed().as_millis() as u64;
    resp_log.runner_id = runner_id.clone();
    resp_log.wol_sent = wol_sent;
    resp_log.model_class = Some(ModelClass::Vision.as_str().to_string());
    let _ = state.audit_logger.log_response(&resp_log);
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
        tokens_prompt: None,
        tokens_completion: None,
        runner_id,
        wol_sent,
    });
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_models_are_requested_by_id_and_configured_ones_are_open() {
        let config = ModelsConfig {
            vision: vec!["siglip2-base".to_string()],
            ..Default::default()
        };
        assert!(check_vision_model(&[], "SIGLIP2-BASE", &config).is_ok());
        assert!(check_vision_model(&[], "other", &config).is_err());
        assert!(check_vision_model(&["model:specific".to_string()], "other", &config).is_ok());
        assert!(
            check_vision_model(&["model:specific".to_string()], "class:vision", &config).is_err()
        );
    }
}
