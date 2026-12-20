// SPDX-License-Identifier: Apache-2.0

//! The frontend's HTTP routes, all under [`PLUGIN_PREFIX`].
//!
//! A host server merges [`router`] into its own. The routes exist before the
//! frontend does: a host builds its router at startup, and the frontend only
//! once the host's engine is connected, so each handler reads the
//! [`FrontendSlot`] when a request arrives.

mod files;
mod operational;
mod realtime;

use std::sync::{Arc, OnceLock};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use serde_json::json;

use crate::Frontend;
use crate::error::FrontendError;

/// The frontend's namespace; the NIM base URL clients are given.
pub const PLUGIN_BASE: &str = "/plugins/riva";
/// The prefix every frontend route lives under.
// @spec ING-SHIM-023
pub const PLUGIN_PREFIX: &str = "/plugins/riva/v1";

/// Where the routes find the frontend once it serves.
#[derive(Clone, Default)]
pub struct FrontendSlot(Arc<OnceLock<Arc<Frontend>>>);

impl FrontendSlot {
    /// Give the routes the frontend. It is set once; a second call is
    /// ignored.
    pub fn set(&self, frontend: Arc<Frontend>) {
        let _ = self.0.set(frontend);
    }

    fn get(&self) -> Option<&Arc<Frontend>> {
        self.0.get()
    }
}

/// The frontend's HTTP routes.
pub fn router(frontend: FrontendSlot) -> Router {
    Router::new()
        .nest(
            PLUGIN_PREFIX,
            operational::routes().merge(realtime::routes()).merge(files::routes()),
        )
        .with_state(frontend)
}

/// An error in the host's HTTP error shape, at the code's status unless
/// `status` overrides it.
fn error_response(error: &FrontendError, status: Option<u16>) -> Response {
    let status = status.unwrap_or_else(|| error.code.http_status());
    let kind = match status {
        400 => "BadRequestError",
        408 => "RequestTimeoutError",
        409 => "ConflictError",
        413 => "RequestTooLargeError",
        501 => "NotImplementedError",
        503 => "ServiceUnavailableError",
        504 => "GatewayTimeoutError",
        _ => "InternalServerError",
    };
    let param = (!error.fields.is_empty()).then(|| error.fields.join(","));
    let body = json!({"error": {
        "message": error.message(),
        "type": kind,
        "param": param,
        "code": status,
    }});
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(body)).into_response()
}
