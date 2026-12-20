// SPDX-License-Identifier: Apache-2.0

//! Nemotron ASR streaming on vLLM's own `/v1/realtime`.
//!
//! A transcription is one stream at the server's lookahead with endpointing
//! disabled, as the Python frontend's route runs the model: the route passes
//! no endpoint policy.

use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use vllm_riva_frontend::SessionFactory as _;
use vllm_riva_frontend::session::{SegmentReport, Session as _, SessionError, SessionFailure};
use vllm_riva_nemotron::segments::TextOptions;
use vllm_server::{RealtimeEnd, RealtimeError, RealtimeModel, RealtimeText, RealtimeTranscription};

use crate::session::{NemotronFactory, NemotronSession};

/// Called when a transcription finds the engine dead.
pub type EngineDead = Arc<dyn Fn() + Send + Sync>;

/// The model `/v1/realtime` transcribes with, once the factory exists.
///
/// The server takes its realtime model before it connects the engine, and
/// the factory needs the connected engine.
#[derive(Clone, Default)]
pub struct RealtimeSlot(Arc<OnceLock<NemotronRealtime>>);

impl RealtimeSlot {
    /// Give the route the model. It is set once; a second call is ignored.
    pub fn set(&self, model: NemotronRealtime) {
        let _ = self.0.set(model);
    }

    fn get(&self) -> Result<&NemotronRealtime, RealtimeError> {
        self.0.get().ok_or_else(|| RealtimeError::new("the model is not ready"))
    }
}

#[async_trait]
impl RealtimeModel for RealtimeSlot {
    fn validate_language(&self, language: Option<&str>) -> Result<Option<String>, RealtimeError> {
        self.get()?.validate_language(language)
    }

    async fn open(
        &self,
        language: Option<&str>,
        prompt: &str,
    ) -> Result<Box<dyn RealtimeTranscription>, RealtimeError> {
        self.get()?.open(language, prompt).await
    }
}

/// Nemotron ASR streaming as a realtime model.
pub struct NemotronRealtime {
    factory: Arc<NemotronFactory>,
    engine_dead: EngineDead,
}

impl NemotronRealtime {
    pub fn new(factory: Arc<NemotronFactory>, engine_dead: EngineDead) -> Self {
        Self {
            factory,
            engine_dead,
        }
    }
}

fn failed(engine_dead: &EngineDead, error: SessionError) -> RealtimeError {
    if error == SessionError::Failed(SessionFailure::EngineDead) {
        engine_dead();
    }
    RealtimeError::new(error.to_string())
}

#[async_trait]
impl RealtimeModel for NemotronRealtime {
    /// The session's language is the locale it selects. The Python model
    /// accepts any ISO 639-1 language here and fails the commit when the
    /// language has no served locale; this refuses the `session.update`.
    fn validate_language(&self, language: Option<&str>) -> Result<Option<String>, RealtimeError> {
        let locale = language.map(|language| self.factory.language_locale(language));
        locale
            .transpose()
            .map(|locale| locale.map(str::to_owned))
            .map_err(RealtimeError::new)
    }

    async fn open(
        &self,
        language: Option<&str>,
        prompt: &str,
    ) -> Result<Box<dyn RealtimeTranscription>, RealtimeError> {
        if !prompt.is_empty() {
            return Err(RealtimeError::new("prompt is not supported for this model"));
        }
        let locale = language.unwrap_or(self.factory.default_locale());
        let session = self.factory.open_stream(locale, None, TextOptions::default()).await;
        Ok(Box::new(Transcription {
            session: session.map_err(|error| failed(&self.engine_dead, error))?,
            engine_dead: Arc::clone(&self.engine_dead),
            closed: String::new(),
            sent: 0,
        }))
    }
}

struct Transcription {
    session: NemotronSession,
    engine_dead: EngineDead,
    /// The text of the stream's closed segments.
    closed: String,
    /// The bytes of the transcript already returned.
    sent: usize,
}

impl Transcription {
    /// What `reports` add to the transcript returned so far.
    fn added(&mut self, reports: Vec<SegmentReport>) -> Result<RealtimeText, RealtimeError> {
        let mut transcript = None;
        for report in reports {
            let whole = format!("{}{}", self.closed, report.text);
            if report.closed.is_some() {
                self.closed.clone_from(&whole);
            }
            transcript = Some(whole);
        }
        let text = match transcript {
            // Without cleanup a segment's text only grows.
            Some(transcript) => match transcript.get(self.sent..) {
                Some(added) => added.to_owned(),
                None => return Err(RealtimeError::new("the transcript lost text it had")),
            },
            None => String::new(),
        };
        self.sent += text.len();
        Ok(RealtimeText {
            text,
            tokens: self.session.take_tokens(),
        })
    }
}

#[async_trait]
impl RealtimeTranscription for Transcription {
    async fn feed(&mut self, samples: &[f32]) -> Result<RealtimeText, RealtimeError> {
        let reports = self.session.feed(samples, false).await;
        self.added(reports.map_err(|error| failed(&self.engine_dead, error))?)
    }

    async fn finish(mut self: Box<Self>) -> Result<RealtimeEnd, RealtimeError> {
        let reports = self.session.end().await;
        Ok(RealtimeEnd {
            last: self.added(reports.map_err(|error| failed(&self.engine_dead, error))?)?,
            // TODO: confirm against the Python route's usage on a GPU.
            prompt_tokens: NemotronFactory::UNIT_PROMPT_TOKENS,
        })
    }
}
