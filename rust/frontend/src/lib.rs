// SPDX-License-Identifier: Apache-2.0

//! Riva and Speech NIM speech dialects over a streaming session.
//!
//! The crate translates the public Riva protocols to a [`SessionFactory`],
//! and depends on no engine: a binary composes it with a factory that drives
//! one.

pub mod audio;
pub mod config;
pub mod error;
mod fault;
mod files;
pub mod grpc;
pub mod http;
pub mod session;
mod utterances;

use std::sync::Arc;

use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tokio_util::sync::CancellationToken;
use tokio_util::task::TaskTracker;
use tokio_util::task::task_tracker::TaskTrackerToken;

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
    /// Cancelled when a session call finds the engine dead: the frontend is
    /// not ready and admits nothing from then on.
    fault: CancellationToken,
    /// Every admitted stream and file ([`Admission`]), so the drain can await
    /// them all.
    streams: TaskTracker,
}

/// The place of one admitted stream or file, held until it has ended.
struct Admission {
    _permit: OwnedSemaphorePermit,
    _stream: TaskTrackerToken,
}

impl Frontend {
    /// `served_model` is the one model name clients may send.
    pub fn new(
        config: FrontendConfig,
        served_model: impl Into<String>,
        factory: Arc<dyn SessionFactory>,
    ) -> Arc<Self> {
        let fault = CancellationToken::new();
        let factory = Arc::new(fault::Observed {
            factory,
            fault: fault.clone(),
        });
        Arc::new(Self {
            fault,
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

    /// Whether the frontend admits new work: nothing drains and no session
    /// call has found the engine dead.
    // @spec ING-EP-065, ING-EP-111
    pub fn is_ready(&self) -> bool {
        !self.draining.is_cancelled() && !self.fault.is_cancelled()
    }

    /// Record that a stream the host opened outside the frontend, on the
    /// same engine, found the engine dead.
    // @spec ING-EP-111
    pub fn engine_dead(&self) {
        self.fault.cancel();
    }

    /// Completes when a session call finds the engine dead. A host ends the
    /// process then; the frontend only stops admitting.
    // @spec ING-EP-111
    pub async fn faulted(&self) {
        self.fault.cancelled().await;
    }

    /// Admit one stream or complete file, or refuse it at once.
    fn admit(&self) -> Result<Admission, FrontendError> {
        if self.fault.is_cancelled() {
            return Err(engine_dead());
        }
        // Counted before it is admitted: once the drain has closed the
        // admission, it sees everything that was admitted.
        let stream = self.streams.token();
        let permit = self.ingress.clone().try_acquire_owned().map_err(|error| match error {
            TryAcquireError::Closed => shutting_down(),
            TryAcquireError::NoPermits => FrontendError::load_shed(format!(
                "{} streams and files are being served",
                self.config.load_shed_max_sessions
            )),
        })?;
        Ok(Admission {
            _permit: permit,
            _stream: stream,
        })
    }

    /// Begin the drain: admit nothing new and finalize every stream.
    fn begin_drain(&self) {
        self.ingress.close();
        self.files.close();
        self.draining.cancel();
    }
}

fn engine_dead() -> FrontendError {
    FrontendError::with_detail(Code::ServiceUnavailable, "the engine is dead")
}

fn shutting_down() -> FrontendError {
    FrontendError::with_detail(Code::ServiceUnavailable, "the server is shutting down")
}
