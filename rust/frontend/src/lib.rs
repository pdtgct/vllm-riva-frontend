// SPDX-License-Identifier: Apache-2.0

//! Riva and Speech NIM speech dialects over a streaming session.
//!
//! The crate translates the public Riva protocols to a [`SessionFactory`],
//! and depends on no engine: a binary composes it with a factory that drives
//! one.

pub mod audio;
pub mod config;
pub mod error;
mod files;
pub mod grpc;
pub mod http;
pub mod session;
mod utterances;

use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;

pub use crate::config::FrontendConfig;
use crate::error::{Code, FrontendError};
pub use crate::session::SessionFactory;

/// What every surface shares: the options, the served model, the session
/// factory, the admission limits and the shutdown state.
pub struct Frontend {
    config: FrontendConfig,
    served_model: String,
    factory: Arc<dyn SessionFactory>,
    /// One permit per admitted stream or complete file. Closed when the
    /// drain begins.
    ingress: Arc<Semaphore>,
    /// One permit per complete file that is running.
    files: Arc<Semaphore>,
    /// Cancelled when the drain begins: every stream finalizes as if its
    /// client had half-closed, and nothing new is admitted.
    draining: CancellationToken,
    /// Cancelled when the drain's grace ends: every remaining stream and
    /// file ends with `UNAVAILABLE`.
    stopping: CancellationToken,
    /// The task of every admitted stream, so the listener's end can await
    /// them all.
    streams: TaskTracker,
}

impl Frontend {
    /// `served_model` is the one model name clients may send.
    pub fn new(
        config: FrontendConfig,
        served_model: impl Into<String>,
        factory: Arc<dyn SessionFactory>,
    ) -> Arc<Self> {
        Arc::new(Self {
            ingress: Arc::new(Semaphore::new(config.load_shed_max_sessions)),
            files: Arc::new(Semaphore::new(config.max_concurrent_files)),
            config,
            served_model: served_model.into(),
            factory,
            draining: CancellationToken::new(),
            stopping: CancellationToken::new(),
            streams: TaskTracker::new(),
        })
    }

    pub fn config(&self) -> &FrontendConfig {
        &self.config
    }

    /// The one model name clients may send.
    pub fn served_model(&self) -> &str {
        &self.served_model
    }

    /// Whether the frontend admits new work.
    pub fn is_serving(&self) -> bool {
        !self.draining.is_cancelled()
    }

    /// Admit one stream or complete file, or refuse it at once.
    fn admit(&self) -> Result<OwnedSemaphorePermit, FrontendError> {
        self.ingress.clone().try_acquire_owned().map_err(|error| match error {
            TryAcquireError::Closed => shutting_down(),
            TryAcquireError::NoPermits => FrontendError::load_shed(format!(
                "{} streams and files are being served",
                self.config.load_shed_max_sessions
            )),
        })
    }

    /// Begin the drain: admit nothing new and finalize every stream.
    fn begin_drain(&self) {
        self.ingress.close();
        self.files.close();
        self.draining.cancel();
    }
}

fn shutting_down() -> FrontendError {
    FrontendError::with_detail(Code::ServiceUnavailable, "the server is shutting down")
}
