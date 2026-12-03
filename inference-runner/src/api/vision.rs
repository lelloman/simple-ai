//! Image embedding and face analysis endpoints.

use std::sync::Arc;

use simple_ai_common::{
    FaceOptions, FaceResponse, ImageEmbeddingOptions, ImageEmbeddingResponse,
    ImageTextEmbeddingRequest, ImageTextEmbeddingResponse,
};
use simple_server::web::extract::{Multipart, State};
use simple_server::web::routing::post;
use simple_server::web::{Json, Router};

use crate::error::{Error, Result};
use crate::state::AppState;

const DEFAULT_FILE_NAME: &str = "upload.bin";

pub fn router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/images/embeddings", post(image_embedding))
        .route("/images/text-embeddings", post(image_text_embedding))
        .route("/faces", post(faces))
        .layer(simple_server::body_limit::BodyLimit::max(100 * 1024 * 1024))
}

/// The `file` and parsed `options` parts of a multipart upload.
async fn read_upload<T: serde::de::DeserializeOwned>(
    mut multipart: Multipart,
) -> Result<(String, Vec<u8>, T)> {
    let mut file_name = DEFAULT_FILE_NAME.to_string();
    let mut file_bytes = None;
    let mut options = None;
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| Error::InvalidRequest(e.to_string()))?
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
                        .map_err(|e| Error::InvalidRequest(e.to_string()))?
                        .to_vec(),
                );
            }
            "options" => {
                let text = field
                    .text()
                    .await
                    .map_err(|e| Error::InvalidRequest(e.to_string()))?;
                options = Some(
                    serde_json::from_str(&text)
                        .map_err(|e| Error::InvalidRequest(format!("invalid options: {e}")))?,
                );
            }
            _ => {}
        }
    }
    Ok((
        file_name,
        file_bytes.ok_or_else(|| Error::InvalidRequest("missing multipart file".into()))?,
        options.ok_or_else(|| Error::InvalidRequest("missing multipart options".into()))?,
    ))
}

fn resolve_alias(state: &AppState, model: &str) -> String {
    state
        .config
        .aliases
        .mappings
        .get(model)
        .cloned()
        .unwrap_or_else(|| model.to_string())
}

async fn image_embedding(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Result<Json<ImageEmbeddingResponse>> {
    let (file_name, file_bytes, mut options) =
        read_upload::<ImageEmbeddingOptions>(multipart).await?;
    let lease = state
        .engine_registry
        .acquire_model(&resolve_alias(&state, &options.model))
        .await?;
    options.model = lease.engine_model.clone();
    let response = lease
        .engine
        .image_embedding(&lease.engine_model, file_name, file_bytes, &options)
        .await?;
    Ok(Json(response))
}

async fn image_text_embedding(
    State(state): State<Arc<AppState>>,
    Json(mut request): Json<ImageTextEmbeddingRequest>,
) -> Result<Json<ImageTextEmbeddingResponse>> {
    request.validate().map_err(Error::InvalidRequest)?;
    let lease = state
        .engine_registry
        .acquire_model(&resolve_alias(&state, &request.model))
        .await?;
    request.model = lease.engine_model.clone();
    let response = lease
        .engine
        .image_text_embedding(&lease.engine_model, &request)
        .await?;
    Ok(Json(response))
}

async fn faces(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> Result<Json<FaceResponse>> {
    let (file_name, file_bytes, mut options) = read_upload::<FaceOptions>(multipart).await?;
    options.validate().map_err(Error::InvalidRequest)?;
    let lease = state
        .engine_registry
        .acquire_model(&resolve_alias(&state, &options.model))
        .await?;
    options.model = lease.engine_model.clone();
    let response = lease
        .engine
        .faces(&lease.engine_model, file_name, file_bytes, &options)
        .await?;
    Ok(Json(response))
}
