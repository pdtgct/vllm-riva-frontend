// SPDX-License-Identifier: Apache-2.0

//! The frontend's HTTP routes, all under [`PLUGIN_PREFIX`].
//!
//! A host server merges [`router`] into its own. The routes exist before the
//! frontend does: a host builds its router at startup, and the frontend only
//! once the host's engine is connected, so each handler reads the
//! [`FrontendSlot`] when a request arrives.

mod operational;
mod realtime;

use std::sync::{Arc, OnceLock};

use axum::Router;

use crate::Frontend;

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
// TODO: the file route.
pub fn router(frontend: FrontendSlot) -> Router {
    Router::new()
        .nest(
            PLUGIN_PREFIX,
            operational::routes().merge(realtime::routes()),
        )
        .with_state(frontend)
}
