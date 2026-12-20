// SPDX-License-Identifier: Apache-2.0

//! The session interface: what a speech dialect needs of a streaming model.
//!
//! A [`SessionFactory`] opens one [`Session`] per live stream. The dialects in
//! this crate know nothing else of the model or the engine behind it: an
//! engine-backed factory packs samples into engine requests, and a test
//! factory replays a script.

use async_trait::async_trait;

/// The sample rate of every sample a session is fed.
pub const SAMPLE_RATE_HZ: u32 = 16_000;

/// Why a closed segment closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloseReason {
    /// The model detected the end of the utterance.
    Model,
    /// The client forced the end of the utterance.
    Forced,
    /// The stream ended. Every stream has exactly one terminal report, its
    /// last, and that report's text may be empty.
    Terminal,
}

/// One word of a closed segment.
#[derive(Debug, Clone, PartialEq)]
pub struct WordTiming {
    pub word: String,
    pub start_ms: u32,
    pub end_ms: u32,
    pub confidence: f32,
}

/// The session's view of one segment after the model completed a unit.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentReport {
    /// The segment's whole text so far, not the stream's. While the segment
    /// is open a later report may revise any character of it. Every final
    /// after the stream's first keeps its leading space, so the finals
    /// concatenate into the stream's transcript.
    pub text: String,
    /// `None` while the segment is open.
    pub closed: Option<CloseReason>,
    /// The real 16 kHz samples of every unit the model has completed.
    pub processed_samples: u64,
    /// Set on a closed report when the stream asked for word times.
    pub words: Option<Vec<WordTiming>>,
}

impl SegmentReport {
    /// The audio the model has processed, in seconds.
    pub fn processed_seconds(&self) -> f32 {
        // Divided in f64, as the Python frontend does, then narrowed.
        (self.processed_samples as f64 / f64::from(SAMPLE_RATE_HZ)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sample count that f32 cannot hold exactly still divides exactly.
    #[test]
    fn processed_seconds_divides_before_narrowing() {
        let report = SegmentReport {
            text: String::new(),
            closed: None,
            processed_samples: 16_777_219,
            words: None,
        };
        assert_eq!(
            report.processed_seconds(),
            (16_777_219.0_f64 / 16_000.0) as f32
        );
        assert_ne!(report.processed_seconds(), 16_777_219_u64 as f32 / 16_000.0);
    }
}

/// The end-of-utterance options a stream may set. `None` is the model's
/// default.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Endpointing {
    pub start_history_ms: Option<u32>,
    pub start_threshold: Option<f32>,
    pub stop_history_ms: Option<u32>,
    pub stop_threshold: Option<f32>,
    pub early_stop_history_ms: Option<u32>,
    pub early_stop_threshold: Option<f32>,
}

/// What a stream asks of its session.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OpenOptions {
    /// One of [`SessionFactory::locales`].
    pub locale: String,
    /// Requires [`Capabilities::endpointing`].
    pub endpointing: Option<Endpointing>,
    /// Requires [`Capabilities::word_time_offsets`].
    pub word_time_offsets: bool,
    /// Remove punctuation and lowercase the text. Requires
    /// [`Capabilities::strip_punctuation`].
    pub strip_punctuation: bool,
}

/// The optional [`OpenOptions`] a factory serves. A dialect refuses a request
/// for an option the factory lacks, so a factory never receives one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Capabilities {
    pub endpointing: bool,
    pub word_time_offsets: bool,
    pub strip_punctuation: bool,
}

/// Why a factory did not open a stream.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionRefusal {
    #[error("the locale is not served")]
    Locale,
    /// The engine has no free stream slot.
    #[error("the engine has no capacity for the stream")]
    Capacity,
    /// The model does not serve the value a stream set for an endpointing
    /// option.
    #[error("{message}")]
    Endpointing { message: String },
    /// The engine cannot take a stream now, for example while it is paused.
    #[error("{message}")]
    Unavailable { message: String },
}

/// Why an open stream ended abnormally.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionFailure {
    /// The engine ended a stream that received no input for too long.
    #[error("the engine ended an idle stream")]
    Expired,
    #[error("the engine is dead")]
    EngineDead,
    #[error("the session's input limit was exceeded")]
    InputCapacity,
    #[error("the session's output limit was exceeded")]
    OutputCapacity,
    #[error("{message}")]
    Other { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    #[error(transparent)]
    Refused(#[from] SessionRefusal),
    #[error(transparent)]
    Failed(#[from] SessionFailure),
}

/// One live stream on the model.
///
/// Dropping a session aborts its stream and frees its engine slot; only
/// [`Session::finish`] ends it normally. After a call returns an error, or a
/// call's future is dropped before it completes, the session may only be
/// dropped.
#[async_trait]
pub trait Session: Send {
    /// Hand over 16 kHz mono samples; returns the reports of the units the
    /// model completed, in order: one per unit after which the open segment
    /// has text, changed or not, and one per segment the samples close.
    ///
    /// `force_segment` closes the open segment after these samples. It
    /// requires [`Capabilities::endpointing`].
    async fn feed(
        &mut self,
        samples: &[f32],
        force_segment: bool,
    ) -> Result<Vec<SegmentReport>, SessionError>;

    /// Change the locale of the audio fed after this call. A refusal
    /// ([`SessionRefusal::Locale`]) keeps the prior locale and the session.
    async fn update_locale(&mut self, locale: &str) -> Result<(), SessionError>;

    /// Send the final tail and end the stream normally. Returns the reports
    /// the tail produced; the last is the stream's terminal report.
    async fn finish(self: Box<Self>) -> Result<Vec<SegmentReport>, SessionError>;
}

/// Opens streams on one served model.
#[async_trait]
pub trait SessionFactory: Send + Sync + 'static {
    /// The locales the model serves, sorted.
    fn locales(&self) -> &[String];

    /// The locale of a request that names none.
    fn default_locale(&self) -> &str;

    fn capabilities(&self) -> Capabilities;

    async fn open(&self, options: OpenOptions) -> Result<Box<dyn Session>, SessionError>;

    /// Transcribe one complete recording as one stream; returns its closed
    /// reports that have text, in order, ending with the terminal report.
    async fn transcribe(
        &self,
        samples: &[f32],
        options: OpenOptions,
    ) -> Result<Vec<SegmentReport>, SessionError> {
        let mut session = self.open(options).await?;
        let mut finals: Vec<_> = closed(session.feed(samples, false).await?).collect();
        finals.extend(closed(session.finish().await?));
        Ok(finals)
    }
}

/// The reports a dialect sends as finals: every closed report with text, and
/// the terminal report whatever its text.
fn closed(reports: Vec<SegmentReport>) -> impl Iterator<Item = SegmentReport> {
    reports.into_iter().filter(|report| match report.closed {
        None => false,
        Some(CloseReason::Terminal) => true,
        Some(_) => !report.text.trim().is_empty(),
    })
}
