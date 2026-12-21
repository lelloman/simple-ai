//! Peer reservations of a whole resource group, such as halo1's GPU while it
//! runs one rank of a model split across two machines.
//!
//! `PUT /resource-reservations/{group}` with `{"holder", "ttl_secs"}` returns
//! once the group's engines are stopped; repeat it to renew.
//! `DELETE /resource-reservations/{group}?holder=...` releases it.
//! `GET /resource-reservations/{group}` returns the live holder, or null; the
//! other rank of a split model reads which variant to load from it.
//! Every call needs `Authorization: Bearer <reservations.token>`.

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use simple_server::web::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::put,
    Json, Router,
};

use crate::error::Error;
use crate::state::AppState;

const MIN_TTL_SECS: u64 = 10;
const MAX_TTL_SECS: u64 = 3600;

pub fn router() -> Router<Arc<AppState>> {
    Router::new().route(
        "/resource-reservations/{group}",
        put(reserve).delete(release).get(holder),
    )
}

#[derive(Deserialize)]
struct ReserveBody {
    holder: String,
    ttl_secs: u64,
}

#[derive(Deserialize)]
struct ReleaseQuery {
    holder: String,
}

fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    let Some(expected) = state
        .config
        .reservations
        .as_ref()
        .map(|r| r.token.as_bytes())
    else {
        return false;
    };
    let Some(given) = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::as_bytes)
    else {
        return false;
    };
    // Compare in constant time; an empty configured token never matches.
    !expected.is_empty()
        && given.len() == expected.len()
        && given
            .iter()
            .zip(expected)
            .fold(0u8, |acc, (a, b)| acc | (a ^ b))
            == 0
}

fn denied() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({"error": {"message": "missing or wrong reservation token", "type": "unauthorized"}})),
    )
        .into_response()
}

async fn reserve(
    State(state): State<Arc<AppState>>,
    Path(group): Path<String>,
    headers: HeaderMap,
    Json(body): Json<ReserveBody>,
) -> Response {
    if !authorized(&state, &headers) {
        return denied();
    }
    if body.holder.trim().is_empty() || body.holder.len() > 128 {
        return Error::InvalidRequest("holder must be 1 to 128 characters".into()).into_response();
    }
    if !(MIN_TTL_SECS..=MAX_TTL_SECS).contains(&body.ttl_secs) {
        return Error::InvalidRequest(format!("ttl_secs must be {MIN_TTL_SECS} to {MAX_TTL_SECS}"))
            .into_response();
    }
    match state
        .engine_registry
        .reserve_resource(&group, &body.holder, Duration::from_secs(body.ttl_secs))
        .await
    {
        Ok(()) => Json(json!({"group": group, "holder": body.holder, "ttl_secs": body.ttl_secs}))
            .into_response(),
        Err(error) => error.into_response(),
    }
}

async fn holder(
    State(state): State<Arc<AppState>>,
    Path(group): Path<String>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&state, &headers) {
        return denied();
    }
    let holder = state.engine_registry.reservation_holder(&group);
    Json(json!({"group": group, "holder": holder})).into_response()
}

async fn release(
    State(state): State<Arc<AppState>>,
    Path(group): Path<String>,
    Query(query): Query<ReleaseQuery>,
    headers: HeaderMap,
) -> Response {
    if !authorized(&state, &headers) {
        return denied();
    }
    let released = state
        .engine_registry
        .release_resource(&group, &query.holder);
    Json(json!({"group": group, "released": released})).into_response()
}
