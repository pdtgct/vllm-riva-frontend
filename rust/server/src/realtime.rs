// SPDX-License-Identifier: Apache-2.0

//! Nemotron ASR streaming on vLLM's own `/v1/realtime`.
//!
//! A transcription is one stream at the server's lookahead with endpointing
//! disabled, as the Python frontend's route runs the model: the route passes
//! no endpoint policy.

use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::task::AbortOnDropHandle;
use vllm_riva_frontend::SessionFactory as _;
use vllm_riva_frontend::session::{SegmentReport, SessionError, SessionFailure};
use vllm_riva_nemotron::segments::TextOptions;
use vllm_server::{
    RealtimeEnd, RealtimeError, RealtimeModel, RealtimeOutput, RealtimeText, RealtimeTranscription,
};

use crate::session::{NemotronFactory, NemotronSession, Step};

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
        let session = session.map_err(|error| failed(&self.engine_dead, error))?;
        let (audio, queued) = mpsc::unbounded_channel();
        let (produced, outputs) = mpsc::unbounded_channel();
        let engine_dead = Arc::clone(&self.engine_dead);
        let stream = tokio::spawn(async move {
            let mut stream = Stream {
                session,
                transcript: Transcript::default(),
                produced,
            };
            if let Err(error) = stream.run(queued).await {
                let _ = stream.produced.send(Err(failed(&engine_dead, error)));
            }
        });
        Ok(Box::new(Transcription {
            audio,
            outputs,
            _stream: AbortOnDropHandle::new(stream),
        }))
    }
}

/// The route's side of a transcription. Its stream runs as a task, which
/// sends the audio the route queues and reports each engine output as it
/// arrives. Neither queue has a bound: the Python route's has none, and the
/// route's contract gives `feed` no way to wait. Dropping the transcription aborts the task and, with the task's
/// session, the engine's stream.
struct Transcription {
    /// The audio the route hands over; `None` ends it. The queue has no
    /// bound, as the Python route's has none.
    audio: mpsc::UnboundedSender<Option<Vec<f32>>>,
    outputs: mpsc::UnboundedReceiver<Result<RealtimeOutput, RealtimeError>>,
    _stream: AbortOnDropHandle<()>,
}

#[async_trait]
impl RealtimeTranscription for Transcription {
    fn feed(&mut self, samples: Vec<f32>) {
        // A stream that has failed takes no audio; its error is an output.
        let _ = self.audio.send(Some(samples));
    }

    fn end(&mut self) {
        let _ = self.audio.send(None);
    }

    async fn next_output(&mut self) -> Result<RealtimeOutput, RealtimeError> {
        match self.outputs.recv().await {
            Some(output) => output,
            None => Err(RealtimeError::new("the transcription has ended")),
        }
    }
}

/// The transcript of a stream as its segment reports build it.
#[derive(Default)]
struct Transcript {
    /// The text of the stream's closed segments.
    closed: String,
    /// The bytes of the transcript already reported.
    sent: usize,
}

impl Transcript {
    /// What `reports` add to the transcript reported so far.
    fn added(&mut self, reports: Vec<SegmentReport>) -> Result<String, SessionError> {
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
                None => {
                    return Err(SessionFailure::Other {
                        message: "the transcript lost text it had".to_string(),
                    }
                    .into());
                }
            },
            None => String::new(),
        };
        self.sent += text.len();
        Ok(text)
    }
}

/// The task's side of a transcription.
struct Stream {
    session: NemotronSession,
    transcript: Transcript,
    produced: mpsc::UnboundedSender<Result<RealtimeOutput, RealtimeError>>,
}

impl Stream {
    /// Send the queued audio as the engine's bound on pending inputs admits
    /// it, and report every engine output as one output, until the stream
    /// ends or the route drops the transcription.
    async fn run(
        &mut self,
        mut queued: mpsc::UnboundedReceiver<Option<Vec<f32>>>,
    ) -> Result<(), SessionError> {
        // The units packed and not yet sent; the final tail is the last.
        let mut units = VecDeque::new();
        let mut ended = false;
        let mut closed = false;
        loop {
            while self.session.admits_input() {
                let Some((unit, frames)) = units.pop_front() else {
                    break;
                };
                self.session.send_unit(unit, frames).await?;
            }
            if ended && units.is_empty() && !closed {
                // The close follows the final tail at once.
                self.session.send_close().await?;
                closed = true;
            }
            tokio::select! {
                // Audio waits in its queue, unpacked, while packed units wait
                // for the engine's bound: a unit is many times its audio.
                audio = queued.recv(), if !ended && units.is_empty() => match audio {
                    Some(Some(samples)) => units.extend(self.session.pack(&samples, false)),
                    Some(None) => {
                        units.push_back(self.session.pack_tail());
                        ended = true;
                    }
                    None => return Ok(()),
                },
                // Also while no unit is outstanding: the engine may expire
                // or fail an idle stream.
                step = self.session.next_step() => match step? {
                    Step::Report(report) => {
                        let added = self.added(report.into_iter().collect())?;
                        let _ = self.produced.send(Ok(RealtimeOutput::Text(added)));
                    }
                    Step::Ended(terminal) => {
                        let last = self.added(vec![terminal])?;
                        let _ = self.produced.send(Ok(RealtimeOutput::End(RealtimeEnd {
                            last,
                            // TODO: confirm against the Python route's
                            // usage on a GPU.
                            prompt_tokens: NemotronFactory::UNIT_PROMPT_TOKENS,
                        })));
                        return Ok(());
                    }
                },
            }
        }
    }

    /// What `reports` add to the transcript, with the tokens the engine
    /// generated since the last call.
    fn added(&mut self, reports: Vec<SegmentReport>) -> Result<RealtimeText, SessionError> {
        Ok(RealtimeText {
            text: self.transcript.added(reports)?,
            tokens: self.session.take_tokens(),
        })
    }
}
