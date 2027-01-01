// SPDX-License-Identifier: Apache-2.0

//! The engine as a session sees it: persistent-state streams.
//!
//! A session reaches vLLM's engine-core client only through [`StreamEngine`],
//! so the session's logic runs in tests against a scripted engine.

use std::collections::VecDeque;

use async_trait::async_trait;
use futures::StreamExt as _;
use vllm_engine_core_client::protocol::output::EngineCoreOutput;
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::{
    EngineCoreClient, EngineCoreOutputStream, EngineCoreStreamInput, Error,
};
use vllm_riva_frontend::session::{SessionError, SessionFailure, SessionRefusal};

/// Opens persistent-state streams on an engine.
#[async_trait]
pub trait StreamEngine: Send + Sync + 'static {
    /// Ask the engine to admit a stream. `admission` carries the stream's
    /// request ID and parameters and no content.
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError>;
}

/// One admitted stream. Dropping it before its last output aborts it.
#[async_trait]
pub trait EngineStream: Send {
    /// Send one input.
    async fn send(&mut self, input: EngineCoreRequest) -> Result<(), SessionFailure>;

    /// Send the close signal: the engine finishes the inputs it holds, then
    /// ends the stream. No input may follow.
    async fn close(&mut self, close: EngineCoreRequest) -> Result<(), SessionFailure>;

    /// The next output, or `None` after the stream's last. Dropped before
    /// it returns, the call loses no output: a caller may wait for an output
    /// and for something else at once.
    async fn next(&mut self) -> Result<Option<EngineCoreOutput>, SessionFailure>;
}

fn failure(error: Error) -> SessionFailure {
    match error {
        Error::EngineCoreDead | Error::EngineDisconnected { .. } => SessionFailure::EngineDead,
        // The client hands one failure to every stream it ends.
        Error::Shared(shared)
            if matches!(
                *shared,
                Error::EngineCoreDead | Error::EngineDisconnected { .. }
            ) =>
        {
            SessionFailure::EngineDead
        }
        error => SessionFailure::Other {
            message: error.to_string(),
        },
    }
}

/// What the engine answers any call with once it is shutting down, the
/// admission of a stream included. The client reports it as a failed call.
const ENGINE_SHUTDOWN_MESSAGE: &str = "Server shutting down";

/// Why the engine did not open a stream.
fn refusal(error: Error) -> SessionError {
    match error {
        // The engine's refusal codes: its stream slots, then its
        // admission limit.
        Error::StreamRefused { reason, .. }
            if matches!(reason.as_str(), "capacity" | "active_limit") =>
        {
            SessionRefusal::Capacity.into()
        }
        Error::StreamRefused { reason, .. } => SessionRefusal::Unavailable {
            message: format!("the engine refused the stream: {reason}"),
        }
        .into(),
        Error::UtilityCallFailed { message, .. } if message == ENGINE_SHUTDOWN_MESSAGE => {
            SessionRefusal::Unavailable {
                message: "the engine is shutting down".to_string(),
            }
            .into()
        }
        error => failure(error).into(),
    }
}

#[async_trait]
impl StreamEngine for EngineCoreClient {
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError> {
        match self.open_stream(admission).await {
            Ok((input, outputs)) => Ok(Box::new(ClientStream {
                input: Some(input),
                outputs,
                delivered: VecDeque::new(),
            })),
            Err(error) => Err(refusal(error)),
        }
    }
}

struct ClientStream {
    /// `None` after the close signal.
    input: Option<EngineCoreStreamInput>,
    outputs: EngineCoreOutputStream,
    /// Outputs the client delivered together, not yet returned.
    delivered: VecDeque<EngineCoreOutput>,
}

fn closed() -> SessionFailure {
    SessionFailure::Other {
        message: "the stream's input is closed".to_string(),
    }
}

#[async_trait]
impl EngineStream for ClientStream {
    async fn send(&mut self, input: EngineCoreRequest) -> Result<(), SessionFailure> {
        let stream = self.input.as_ref().ok_or_else(closed)?;
        stream.send(input).await.map_err(failure)
    }

    async fn close(&mut self, close: EngineCoreRequest) -> Result<(), SessionFailure> {
        let stream = self.input.take().ok_or_else(closed)?;
        stream.close(close).await.map_err(failure)
    }

    async fn next(&mut self) -> Result<Option<EngineCoreOutput>, SessionFailure> {
        loop {
            if let Some(output) = self.delivered.pop_front() {
                return Ok(Some(output));
            }
            match self.outputs.next().await {
                Some(Ok(delivery)) => {
                    self.delivered.extend(delivery.into_iter().map(|output| output.output));
                }
                Some(Err(error)) => return Err(failure(error)),
                None => return Ok(None),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    // The client ends every open stream with one shared failure when the
    // engine dies; a session must still see a dead engine.
    #[test]
    fn a_shared_engine_death_is_a_dead_engine() {
        let shared = Error::Shared(Arc::new(Error::EngineCoreDead));
        assert!(matches!(failure(shared), SessionFailure::EngineDead));
        assert!(matches!(
            failure(Error::EngineCoreDead),
            SessionFailure::EngineDead
        ));
    }

    fn failed_admission(message: &str) -> Error {
        Error::UtilityCallFailed {
            method: "admit_stream".to_string(),
            call_id: Default::default(),
            message: message.to_string(),
        }
    }

    // A client may send a stream refused at shutdown to another replica, so
    // it must not see an internal error; any other failed admission is one.
    #[test]
    fn a_shutdown_answer_to_the_admission_is_a_refusal() {
        assert!(matches!(
            refusal(failed_admission("Server shutting down")),
            SessionError::Refused(SessionRefusal::Unavailable { .. })
        ));
        assert!(matches!(
            refusal(failed_admission("Call failed")),
            SessionError::Failed(SessionFailure::Other { .. })
        ));
    }
}
