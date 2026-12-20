// SPDX-License-Identifier: Apache-2.0

//! The frontend's fault: a session call that found the engine dead.
//!
//! Every session call of every surface passes through [`Observed`], so no
//! surface reports the fault itself.

use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

use crate::session::{
    Capabilities, OpenOptions, SegmentReport, Session, SessionError, SessionFactory, SessionFailure,
};

/// Record the fault when `result` is a call that found the engine dead.
fn observe<T>(
    fault: &CancellationToken,
    result: Result<T, SessionError>,
) -> Result<T, SessionError> {
    if matches!(
        result,
        Err(SessionError::Failed(SessionFailure::EngineDead))
    ) {
        fault.cancel();
    }
    result
}

/// A factory whose calls, and whose sessions' calls, record the fault.
pub(crate) struct Observed {
    pub(crate) factory: Arc<dyn SessionFactory>,
    pub(crate) fault: CancellationToken,
}

#[async_trait]
impl SessionFactory for Observed {
    fn locales(&self) -> &[String] {
        self.factory.locales()
    }

    fn default_locale(&self) -> &str {
        self.factory.default_locale()
    }

    fn capabilities(&self) -> Capabilities {
        self.factory.capabilities()
    }

    async fn open(&self, options: OpenOptions) -> Result<Box<dyn Session>, SessionError> {
        let session = observe(&self.fault, self.factory.open(options).await)?;
        Ok(Box::new(ObservedSession {
            session,
            fault: self.fault.clone(),
        }))
    }

    async fn transcribe(
        &self,
        samples: &[f32],
        options: OpenOptions,
    ) -> Result<Vec<SegmentReport>, SessionError> {
        observe(&self.fault, self.factory.transcribe(samples, options).await)
    }
}

struct ObservedSession {
    session: Box<dyn Session>,
    fault: CancellationToken,
}

#[async_trait]
impl Session for ObservedSession {
    async fn feed(
        &mut self,
        samples: &[f32],
        force_segment: bool,
    ) -> Result<Vec<SegmentReport>, SessionError> {
        observe(&self.fault, self.session.feed(samples, force_segment).await)
    }

    async fn update_locale(&mut self, locale: &str) -> Result<(), SessionError> {
        observe(&self.fault, self.session.update_locale(locale).await)
    }

    async fn finish(self: Box<Self>) -> Result<Vec<SegmentReport>, SessionError> {
        let Self { session, fault } = *self;
        observe(&fault, session.finish().await)
    }
}
