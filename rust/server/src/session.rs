// SPDX-License-Identifier: Apache-2.0

//! Nemotron ASR streaming sessions on a persistent-state stream.
//!
//! A session is one stream on the engine. Each unit the packer completes is
//! one input: a one-token prompt and the unit's audio row. The engine answers
//! every input with a completion report, the labels the model emitted for the
//! unit, which the segmenter turns into a segment report. The engine's
//! terminal output, after the close signal, ends the stream.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::json;
use uuid::Uuid;
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmFeatureSpec, MmField, MmFieldElem, MmKwargValue, MmModality, PlaceholderRange,
};
use vllm_engine_core_client::protocol::output::{EngineCoreFinishReason, EngineCoreOutput};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::sampling::EngineCoreSamplingParams;
use vllm_engine_core_client::protocol::tensor::{WireNdArray, WireTensor};
use vllm_riva_frontend::session::{
    Capabilities, OpenOptions, SegmentReport, Session, SessionError, SessionFactory,
    SessionFailure, SessionRefusal,
};
use vllm_riva_nemotron::card::{Card, MAX_EMISSION_TOKENS};
use vllm_riva_nemotron::options::resolve_window;
use vllm_riva_nemotron::packer::{Packer, Unit};
use vllm_riva_nemotron::segments::{
    LabelValues, ReportRejected, Segmenter, TextOptions, UnitFrames,
};
use vllm_riva_nemotron::timebase::FrameGeometry;
use vllm_riva_nemotron::vocabulary::Vocabulary;

use crate::engine::{EngineStream, StreamEngine};

/// The engine's default bound on a stream's inputs without a completion
/// report (`max_pending_stream_inputs`).
// TODO: read the bound from the engine once its ready response carries it.
pub const DEFAULT_PENDING_INPUTS: usize = 8;

/// The per-label value columns the model declares, in order.
const VALUE_COLUMNS: usize = 2;

/// The served checkpoint cannot back a session factory.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FactoryRefused {
    #[error("the session vocabulary has {labels} labels; the served blank_token_id is {blank}")]
    Vocabulary { labels: u32, blank: u32 },
    #[error(
        "the checkpoint's locale table has several locales and no `auto`, so a request that \
         names no locale has no default"
    )]
    NoDefaultLocale,
    #[error("the encoder frame is not a whole number of milliseconds")]
    FrameDuration,
}

/// Opens Nemotron ASR streaming sessions on one engine.
pub struct NemotronFactory {
    engine: Arc<dyn StreamEngine>,
    card: Card,
    vocabulary: Arc<Vocabulary>,
    geometry: FrameGeometry,
    frame_ms: u32,
    locales: Vec<String>,
    locale_rows: Arc<BTreeMap<String, u32>>,
    default_locale: String,
    pending_inputs: usize,
}

impl NemotronFactory {
    pub fn new(
        engine: Arc<dyn StreamEngine>,
        card: Card,
        vocabulary: Vocabulary,
    ) -> Result<Self, FactoryRefused> {
        if vocabulary.blank() != card.blank {
            return Err(FactoryRefused::Vocabulary {
                labels: vocabulary.blank(),
                blank: card.blank,
            });
        }
        let default_locale =
            card.default_locale().ok_or(FactoryRefused::NoDefaultLocale)?.to_string();
        let geometry = card.geometry();
        Ok(Self {
            engine,
            frame_ms: geometry.frame_ms().ok_or(FactoryRefused::FrameDuration)?,
            geometry,
            locales: card.locales.keys().cloned().collect(),
            locale_rows: Arc::new(card.locales.clone()),
            default_locale,
            vocabulary: Arc::new(vocabulary),
            card,
            pending_inputs: DEFAULT_PENDING_INPUTS,
        })
    }

    /// Bound a stream's inputs without a completion report. It must not
    /// exceed the engine's `max_pending_stream_inputs`.
    pub fn with_pending_inputs(mut self, pending_inputs: usize) -> Self {
        self.pending_inputs = pending_inputs.max(1);
        self
    }

    /// The sampling parameters of every request of a stream.
    // @spec SESS-ENG-001, SESS-ENG-013
    fn sampling_params(&self, window: Option<u32>, words: bool) -> EngineCoreSamplingParams {
        let mut extra_args = HashMap::new();
        if let Some(window_frames) = window {
            extra_args.insert(
                "endpoint_policy".to_string(),
                json!({"mode": "window", "window_frames": window_frames}),
            );
        }
        if words {
            extra_args.insert("label_confidence".to_string(), json!(true));
        }
        // The park token follows the blank; a stream parks on its request's
        // primary EOS.
        let park = self.card.blank + 1;
        EngineCoreSamplingParams {
            temperature: 0.0,
            // The Python session sets no limit, and the model bounds each
            // unit itself. The limit here is that bound, so no unit ends on
            // it; the engine client's default is far below one.
            max_tokens: MAX_EMISSION_TOKENS,
            eos_token_id: Some(park),
            all_stop_token_ids: [park].into(),
            extra_args: (!extra_args.is_empty()).then_some(extra_args),
            ..Default::default()
        }
    }
}

#[async_trait]
impl SessionFactory for NemotronFactory {
    fn locales(&self) -> &[String] {
        &self.locales
    }

    fn default_locale(&self) -> &str {
        &self.default_locale
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            endpointing: true,
            word_time_offsets: true,
            // Strip inserts a bare `▁` separator, so it needs one in the
            // vocabulary.
            strip_punctuation: self.vocabulary.space_id().is_some(),
        }
    }

    // @spec SESS-OPEN-001, SESS-OPEN-004, SESS-EP-002
    async fn open(&self, options: OpenOptions) -> Result<Box<dyn Session>, SessionError> {
        let stop_history_ms = options.endpointing.as_ref().and_then(|e| e.stop_history_ms);
        let window = resolve_window(
            stop_history_ms,
            self.card.default_window_frames,
            self.frame_ms,
        )
        .map_err(|error| SessionRefusal::Endpointing {
            message: error.to_string(),
        })?;
        let text = TextOptions {
            words: options.word_time_offsets,
            // The frontend's own choice, as the Python frontend's: no client
            // field selects it.
            cleanup: true,
            strip: options.strip_punctuation,
            ..TextOptions::default()
        };
        Ok(Box::new(
            self.open_stream(&options.locale, window, text).await?,
        ))
    }
}

impl NemotronFactory {
    /// Open a stream in `locale` with the detector window `window`, or with
    /// endpointing disabled.
    pub(crate) async fn open_stream(
        &self,
        locale: &str,
        window: Option<u32>,
        text: TextOptions,
    ) -> Result<NemotronSession, SessionError> {
        let Some(locale_row) = self.card.locales.get(locale).copied() else {
            return Err(SessionRefusal::Locale.into());
        };
        let segmenter = Segmenter::new(
            Arc::clone(&self.vocabulary),
            self.card.eou_token_id,
            self.frame_ms,
            self.geometry.frame_samples(),
            text,
        );
        let packer = Packer::new(
            self.card.right_context,
            self.card.geometry_index,
            locale_row,
            self.card.narrow_rows,
        )
        .expect("an implemented right context fits the row");
        let stream_id = Uuid::new_v4();
        let template = EngineCoreRequest {
            request_id: format!("riva-{}", stream_id.simple()),
            external_req_id: Some(stream_id.to_string()),
            sampling_params: Some(self.sampling_params(window, text.words)),
            arrival_time: now().as_secs_f64(),
            ..Default::default()
        };
        let stream = self.engine.open(template.clone()).await?;
        Ok(NemotronSession {
            stream,
            template,
            carrier_token_id: self.card.carrier_token_id,
            locales: Arc::clone(&self.locale_rows),
            packer,
            segmenter,
            geometry: self.geometry,
            pending_inputs: self.pending_inputs,
            outstanding: VecDeque::new(),
            tokens: 0,
            closed: false,
        })
    }

    /// The locale a language selects, by the served locale table's rule.
    pub(crate) fn language_locale(&self, language: &str) -> Result<&str, String> {
        self.card.language_locale(language)
    }

    /// The tokens of a stream unit's prompt.
    pub(crate) const UNIT_PROMPT_TOKENS: usize = 1;
}

fn now() -> std::time::Duration {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default()
}

fn abnormal(message: impl Into<String>) -> SessionFailure {
    SessionFailure::Other {
        message: message.into(),
    }
}

/// What an output means for the stream.
enum Taken {
    /// A completion report; the segment report it caused, if any.
    Report(Option<SegmentReport>),
    /// The engine's terminal output.
    Ended(Option<EngineCoreFinishReason>),
}

pub(crate) struct NemotronSession {
    stream: Box<dyn EngineStream>,
    /// The stream's request without content: its ID and parameters.
    template: EngineCoreRequest,
    carrier_token_id: u32,
    locales: Arc<BTreeMap<String, u32>>,
    packer: Packer,
    segmenter: Segmenter,
    geometry: FrameGeometry,
    pending_inputs: usize,
    /// The units sent whose completion reports have not arrived, in order.
    outstanding: VecDeque<UnitFrames>,
    /// The tokens of the completion reports taken since
    /// [`Self::take_tokens`].
    tokens: usize,
    /// The close signal has been sent.
    closed: bool,
}

/// What the engine's next output means for a stream read output by output.
pub(crate) enum Step {
    /// A completion report; the segment report it caused, if any.
    Report(Option<SegmentReport>),
    /// The stream ended normally; its terminal report.
    Ended(SegmentReport),
}

impl NemotronSession {
    /// The tokens the engine generated since the last call.
    pub(crate) fn take_tokens(&mut self) -> usize {
        std::mem::take(&mut self.tokens)
    }

    /// The engine request of one unit: the carrier token as the prompt, and
    /// the unit's row as the audio item at that token.
    // @spec SESS-PACK-003, SESS-ENG-002
    fn unit_request(&self, unit: Unit) -> EngineCoreRequest {
        let identifier = format!("unit-{}", Uuid::new_v4().simple());
        let row = WireTensor::from_f32(vec![unit.row.len()], unit.row)
            .expect("rank-1 shape matches the row");
        let audio = MmFieldElem {
            data: Some(MmKwargValue::Tensor(row)),
            field: MmField::Batched(MmBatchedField { keep_on_cpu: false }),
        };
        EngineCoreRequest {
            prompt_token_ids: Some(vec![self.carrier_token_id].into()),
            mm_features: Some(vec![MmFeatureSpec {
                data: Some(BTreeMap::from([("audio".to_string(), audio)])),
                modality: MmModality::Audio,
                identifier: identifier.clone(),
                mm_position: PlaceholderRange {
                    offset: 0,
                    length: 1,
                    is_embed: None,
                },
                mm_hash: Some(identifier),
                is_metadata_only: false,
            }]),
            ..self.template.clone()
        }
    }

    fn regular_frames(&self, real_samples: usize, padded: bool) -> UnitFrames {
        let real_samples = real_samples as u32;
        UnitFrames {
            n_u: self.geometry.regular(),
            real_samples,
            padded_b: padded.then(|| self.geometry.padded_frames(real_samples)),
            final_tail: false,
        }
    }

    /// Send one unit, first taking reports until the engine's bound on
    /// pending inputs admits it.
    async fn send(
        &mut self,
        unit: Unit,
        frames: UnitFrames,
        reports: &mut Vec<SegmentReport>,
    ) -> Result<(), SessionFailure> {
        while !self.admits_input() {
            self.take_report(reports).await?;
        }
        self.send_unit(unit, frames).await
    }

    /// Take the oldest outstanding unit's completion report.
    async fn take_report(
        &mut self,
        reports: &mut Vec<SegmentReport>,
    ) -> Result<(), SessionFailure> {
        match self.next_step().await? {
            Step::Report(report) => reports.extend(report),
            // Only a closed stream ends normally, and a closed stream sends
            // no unit.
            Step::Ended(_) => return Err(abnormal("the stream ended with a unit to send")),
        }
        Ok(())
    }

    /// Take the engine's next output. Dropped before it returns, the call
    /// loses no output ([`EngineStream::next`]).
    // @spec SESS-ENG-003, SESS-TXT-001
    async fn take(&mut self) -> Result<Taken, SessionFailure> {
        let Some(output) = self.stream.next().await? else {
            return Err(abnormal("the stream ended without a terminal output"));
        };
        if let Some(error) = &output.error {
            return Err(abnormal(format!(
                "the engine failed the stream: {}",
                error.message
            )));
        }
        if output.terminal {
            return Ok(Taken::Ended(output.finish_reason));
        }
        // Every output before the terminal one is a completion report.
        if !matches!(
            output.finish_reason,
            Some(EngineCoreFinishReason::InputComplete | EngineCoreFinishReason::Stop)
        ) {
            return Err(abnormal(format!(
                "an output that is not a completion report: finish reason {:?}",
                output.finish_reason
            )));
        }
        let Some(frames) = self.outstanding.pop_front() else {
            return Err(abnormal("a completion report with no unit outstanding"));
        };
        self.tokens += output.new_token_ids.len();
        let values = label_values(&output)?;
        match self.segmenter.take(&output.new_token_ids, &values, frames) {
            Ok(report) => Ok(Taken::Report(report)),
            Err(ReportRejected::OutputCapacity { .. }) => Err(SessionFailure::OutputCapacity),
            Err(ReportRejected::Abnormal { message }) => Err(abnormal(message)),
        }
    }
}

/// The confidence and frame of each token of a completion report.
fn label_values(output: &EngineCoreOutput) -> Result<Vec<LabelValues>, SessionFailure> {
    let tokens = output.new_token_ids.len();
    let Some(values) = output.new_token_values.as_deref() else {
        return match tokens {
            0 => Ok(Vec::new()),
            _ => Err(abnormal(format!(
                "an output has {tokens} tokens and no token_values rows"
            ))),
        };
    };
    let rows = rows(values).ok_or_else(|| {
        abnormal(format!(
            "token_values is not a float32 array of {VALUE_COLUMNS} columns: {:?} {:?}",
            values.dtype, values.shape
        ))
    })?;
    if rows.len() != tokens {
        return Err(abnormal(format!(
            "an output has {tokens} tokens and {} token_values rows",
            rows.len()
        )));
    }
    Ok(rows)
}

fn rows(values: &WireNdArray) -> Option<Vec<LabelValues>> {
    use vllm_engine_core_client::protocol::dtype::Endianness;

    let decode: fn([u8; 4]) -> f32 = match (values.dtype.scalar, values.dtype.endianness) {
        (TensorDtype::F32, Endianness::Big) => f32::from_be_bytes,
        (TensorDtype::F32, Endianness::Little) => f32::from_le_bytes,
        (TensorDtype::F32, Endianness::Native) => f32::from_ne_bytes,
        _ => return None,
    };
    let [count, VALUE_COLUMNS] = values.shape[..] else {
        return None;
    };
    let bytes = values.data.as_raw_view()?;
    if bytes.len() != count * VALUE_COLUMNS * 4 {
        return None;
    }
    let mut numbers = bytes.chunks_exact(4).map(|chunk| decode(chunk.try_into().expect("4 bytes")));
    Some(
        (0..count)
            .map(|_| LabelValues {
                confidence: numbers.next().expect("two numbers per row"),
                frame: numbers.next().expect("two numbers per row"),
            })
            .collect(),
    )
}

#[async_trait]
impl Session for NemotronSession {
    // @spec SESS-IN-001, SESS-IN-002, SESS-EP-003, SESS-SEG-007
    async fn feed(
        &mut self,
        samples: &[f32],
        force_segment: bool,
    ) -> Result<Vec<SegmentReport>, SessionError> {
        let mut reports = Vec::new();
        self.submit(samples, force_segment, &mut reports).await?;
        while !self.outstanding.is_empty() {
            self.take_report(&mut reports).await?;
        }
        if force_segment {
            reports.push(self.segmenter.force());
        }
        Ok(reports)
    }

    async fn update_locale(&mut self, locale: &str) -> Result<(), SessionError> {
        let Some(row) = self.locales.get(locale) else {
            return Err(SessionRefusal::Locale.into());
        };
        self.packer.set_locale_row(*row);
        Ok(())
    }

    // @spec SESS-FLUSH-001, SESS-FLUSH-002, SESS-SEG-008
    async fn finish(mut self: Box<Self>) -> Result<Vec<SegmentReport>, SessionError> {
        let mut reports = Vec::new();
        self.close_input(&mut reports).await?;
        loop {
            match self.next_step().await? {
                Step::Report(report) => reports.extend(report),
                Step::Ended(terminal) => {
                    reports.push(terminal);
                    return Ok(reports);
                }
            }
        }
    }
}

/// The stream read output by output, for a caller that sends its audio and
/// takes its text independently.
impl NemotronSession {
    /// Pack `samples` into the units they complete. `force_segment` also
    /// packs the remainder, padded with zeros to one ordinary unit.
    pub(crate) fn pack(&mut self, samples: &[f32], force_segment: bool) -> Vec<(Unit, UnitFrames)> {
        let now_ms = now().as_millis() as u64;
        let size = self.packer.unit_samples();
        let mut units: Vec<_> = (self.packer.append(samples, now_ms).into_iter())
            .map(|unit| (unit, self.regular_frames(size, false)))
            .collect();
        if force_segment {
            // A forced end of utterance: the remainder, padded with zeros to
            // one ordinary unit, then the forced boundary.
            let remainder = self.packer.buffered();
            if let Some(padded) = self.packer.pad(now_ms) {
                units.push((padded, self.regular_frames(remainder, true)));
            }
        }
        units
    }

    /// Pack the final tail, the stream's last input. No audio may follow.
    pub(crate) fn pack_tail(&mut self) -> (Unit, UnitFrames) {
        let valid = self.packer.buffered();
        let frames = UnitFrames {
            n_u: self.geometry.final_tail(valid as u32),
            real_samples: valid as u32,
            padded_b: None,
            final_tail: true,
        };
        let packer = std::mem::replace(
            &mut self.packer,
            Packer::new(0, 0, 0, false).expect("the narrowest geometry fits the row"),
        );
        (packer.close(now().as_millis() as u64), frames)
    }

    /// Whether the engine's bound on pending inputs admits one more unit.
    pub(crate) fn admits_input(&self) -> bool {
        self.outstanding.len() < self.pending_inputs
    }

    /// Send one unit that [`Self::admits_input`] admits, without waiting
    /// for a report.
    pub(crate) async fn send_unit(
        &mut self,
        unit: Unit,
        frames: UnitFrames,
    ) -> Result<(), SessionFailure> {
        let request = self.unit_request(unit);
        self.stream.send(request).await?;
        self.outstanding.push_back(frames);
        Ok(())
    }

    /// Send the close signal, after the final tail. No input may follow.
    pub(crate) async fn send_close(&mut self) -> Result<(), SessionFailure> {
        let close = EngineCoreRequest {
            prompt_token_ids: Some(vec![0].into()),
            ..self.template.clone()
        };
        self.stream.close(close).await?;
        self.closed = true;
        Ok(())
    }

    /// Pack `samples` and send the units they complete, without waiting for
    /// their reports. A unit the engine's bound on pending inputs holds back
    /// waits for earlier reports, which go to `reports`.
    async fn submit(
        &mut self,
        samples: &[f32],
        force_segment: bool,
        reports: &mut Vec<SegmentReport>,
    ) -> Result<(), SessionFailure> {
        for (unit, frames) in self.pack(samples, force_segment) {
            self.send(unit, frames, reports).await?;
        }
        Ok(())
    }

    /// Send the final tail and the close signal. No input may follow.
    async fn close_input(
        &mut self,
        reports: &mut Vec<SegmentReport>,
    ) -> Result<(), SessionFailure> {
        let (tail, frames) = self.pack_tail();
        // The final tail is the stream's last input; the close follows it at
        // once.
        self.send(tail, frames, reports).await?;
        self.send_close().await
    }

    /// Take the engine's next output. Dropped before it returns, the call
    /// loses no output.
    // @spec SESS-EXP-001
    pub(crate) async fn next_step(&mut self) -> Result<Step, SessionFailure> {
        match self.take().await? {
            Taken::Report(report) => Ok(Step::Report(report)),
            Taken::Ended(Some(EngineCoreFinishReason::Stop))
                if self.closed && self.outstanding.is_empty() =>
            {
                Ok(Step::Ended(self.segmenter.terminal()))
            }
            Taken::Ended(reason) if self.closed => Err(abnormal(format!(
                "the stream ended with {} of its units unreported: {reason:?}",
                self.outstanding.len()
            ))),
            // The engine ends a stream whose input is open only when it
            // expires or fails it.
            Taken::Ended(Some(EngineCoreFinishReason::Abort)) => Err(SessionFailure::Expired),
            Taken::Ended(reason) => Err(abnormal(format!(
                "the engine ended the stream while its input was open: {reason:?}"
            ))),
        }
    }
}
