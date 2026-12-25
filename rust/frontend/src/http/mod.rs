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

use axum::extract::Request;
use axum::http::{HeaderMap, Method, StatusCode};
use axum::middleware::{Next, from_fn};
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

    /// Whether the frontend serves and is ready, for a host's own readiness
    /// route.
    pub fn is_ready(&self) -> bool {
        self.get().is_some_and(|frontend| frontend.is_ready())
    }
}

/// Whether a request's headers pass the host's authentication.
pub type Authorize = Arc<dyn Fn(&HeaderMap) -> bool + Send + Sync>;

/// The frontend's HTTP routes, each behind `authorize`.
///
/// A host guards its own routes; the frontend's are outside them, so the
/// host passes its check here.
pub fn router(frontend: FrontendSlot, authorize: Authorize) -> Router {
    let guard = from_fn(move |request: Request, next: Next| {
        let authorize = Arc::clone(&authorize);
        authenticate(authorize, request, next)
    });
    Router::new()
        .nest(
            PLUGIN_PREFIX,
            operational::routes().merge(realtime::routes()).merge(files::routes()),
        )
        .with_state(frontend)
        .layer(guard)
}

/// Check every request of the frontend's routes but `OPTIONS`, and answer a
/// refused one, a WebSocket handshake included, in the host's own 401 shape.
// @spec ING-EP-083, ING-EP-084, ING-EP-089
async fn authenticate(authorize: Authorize, request: Request, next: Next) -> Response {
    if request.method() == Method::OPTIONS || authorize(request.headers()) {
        return next.run(request).await;
    }
    let body = Json(json!({"error": "Unauthorized"}));
    (StatusCode::UNAUTHORIZED, body).into_response()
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
