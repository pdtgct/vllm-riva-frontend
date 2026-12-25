// SPDX-License-Identifier: Apache-2.0

//! The NIM operational routes: readiness, liveness, version and metadata.
//!
//! They keep NIM's `v1/...` suffix under the plugin's prefix, so that NIM
//! tooling given the base URL `host:port/plugins/riva` reaches them; the
//! host's own health and version routes are the host's. The routes carry no
//! inference behaviour.

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Value, json};

use super::FrontendSlot;

const RELEASE: &str = env!("CARGO_PKG_VERSION");

pub(super) fn routes() -> Router<FrontendSlot> {
    Router::new()
        .route("/health/ready", get(health_ready))
        .route("/health/live", get(health_live))
        .route("/version", get(version))
        .route("/metadata", get(metadata))
}

fn health(status: &str, message: &str) -> Json<Value> {
    Json(json!({"object": "health.response", "message": message, "status": status}))
}

fn not_ready() -> (StatusCode, Json<Value>) {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        health("not_ready", "not ready"),
    )
}

/// Ready while the frontend serves, nothing drains and no session call has
/// found the engine dead.
// @spec ING-SHIM-009, ING-EP-065
async fn health_ready(State(slot): State<FrontendSlot>) -> (StatusCode, Json<Value>) {
    match slot.get() {
        Some(frontend) if frontend.is_ready() => (StatusCode::OK, health("ready", "ready")),
        _ => not_ready(),
    }
}

/// There is no `not_live` answer.
// @spec ING-SHIM-010
async fn health_live() -> Json<Value> {
    health("live", "live")
}

// @spec ING-SHIM-011
async fn version() -> Json<Value> {
    Json(json!({"release": RELEASE, "api": "v1"}))
}

/// This deployment's own identity in the NIM metadata shape. The provenance
/// is the four validated options and nothing else; the registry fields stay
/// empty.
// @spec ING-SHIM-019, ING-SHIM-012, ING-SHIM-025, ING-SHIM-027
async fn metadata(State(slot): State<FrontendSlot>) -> (StatusCode, Json<Value>) {
    let Some(frontend) = slot.get() else {
        return not_ready();
    };
    let config = frontend.config();
    let body = json!({
        "version": RELEASE,
        "modelInfo": [{"modelUrl": "", "shortName": frontend.served_model()}],
        "repository_override": "",
        "assetInfo": [],
        "licenseInfo": {},
        "provenance": {
            "image": config.deployment_image,
            "pin": config.pin,
            "precision_policy": config.precision_policy,
            "resampler": config.resampler_identifier,
        },
    });
    (StatusCode::OK, Json(body))
}
