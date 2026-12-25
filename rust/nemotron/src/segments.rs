// SPDX-License-Identifier: Apache-2.0

//! Segments, transcript cleanup and words from a stream's labels.
//!
//! The session builds every report from the labels the engine returns, each
//! with the encoder frame of the step that emitted it and its confidence (the
//! engine's per-token values). This module has no engine dependency: the
//! session feeds it one completion report at a time and returns the report it
//! builds.

use std::sync::Arc;

use vllm_riva_frontend::session::{CloseReason, SegmentReport, WordTiming};

use crate::vocabulary::{Kind, Vocabulary};

/// Retained text limit per segment, in UTF-8 bytes (SESS-TXT-004).
pub const SEGMENT_TEXT_LIMIT_BYTES: usize = 1 << 20;
/// Stored labels per segment, text and special-token labels together.
pub const SEGMENT_LABEL_LIMIT: usize = 1 << 20;
/// The smallest positive normal float32, the lower clamp of a word
/// confidence: a reported word confidence is never 0.0.
pub const MIN_CONFIDENCE: f64 = f32::MIN_POSITIVE as f64;

/// Which label of an adjacent punctuation run cleanup keeps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PunctRunKeep {
    #[default]
    First,
    Last,
}

/// The stream's text options, fixed at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextOptions {
    /// Closed reports carry words.
    pub words: bool,
    /// Apply the punctuation and whitespace cleanup rules.
    pub cleanup: bool,
    /// Remove punctuation and lowercase the text. Needs a vocabulary with a
    /// bare `▁` label ([`Vocabulary::space_id`]).
    pub strip: bool,
    /// Every final after the stream's first with text keeps its leading
    /// space, so the finals concatenate into the stream's transcript.
    pub leading_space: bool,
    pub run_keep: PunctRunKeep,
}

impl Default for TextOptions {
    fn default() -> Self {
        Self {
            words: false,
            cleanup: false,
            strip: false,
            leading_space: true,
            run_keep: PunctRunKeep::default(),
        }
    }
}

/// The per-label values of a completion report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LabelValues {
    pub confidence: f32,
    /// The index, within its unit, of the encoder frame whose step emitted
    /// the label.
    pub frame: f32,
}

/// What the session knows of the unit a completion report answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitFrames {
    /// Encoder frames the unit commits: a text label's frame is in
    /// `[0, n_u)`.
    pub n_u: u32,
    /// Real samples the unit carries.
    pub real_samples: u32,
    /// `b` for a padded unit (labels with `frame >= b` are dropped); `None`
    /// for an unpadded unit.
    pub padded_b: Option<u32>,
    pub final_tail: bool,
}

/// A completion report breaks the label contract, or a segment exceeds a
/// limit.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ReportRejected {
    #[error("{message}")]
    Abnormal { message: String },
    #[error("{message}")]
    OutputCapacity { message: String },
}

fn abnormal(message: String) -> ReportRejected {
    ReportRejected::Abnormal { message }
}

/// The open segment's stored labels, in arrival order.
///
/// `ids`, `frames` (stream frames) and `confs` are parallel; text and
/// special-token labels are both stored, special-token labels only for the
/// frame move of the word rules.
#[derive(Debug, Default)]
struct Segment {
    ids: Vec<u32>,
    frames: Vec<i64>,
    /// `None` for a label that carries no confidence (a separator).
    confs: Vec<Option<f64>>,
    /// Positions of stored text labels.
    text_positions: Vec<usize>,
    text_bytes: usize,
    /// A content label has arrived: C-LEAD has nothing more to remove.
    has_content: bool,
    /// A punctuation run is open: since its first mark only marks and `▁`
    /// labels arrived (C-RUN).
    in_run: bool,
    /// Index in `text_positions` of the run's kept mark.
    run_mark: Option<usize>,
    /// Strip removed a `▁`-initial mark; the next kept text label that does
    /// not begin with `▁` gets a separator before it.
    separator_pending: bool,
}

/// Turns a stream's completion reports into segment reports.
#[derive(Debug)]
pub struct Segmenter {
    vocabulary: Arc<Vocabulary>,
    /// The model's end-of-utterance token.
    eou: u32,
    /// `d`: the encoder frame duration.
    frame_ms: u32,
    /// `s`: 16 kHz samples per encoder frame.
    frame_samples: u32,
    options: TextOptions,
    text_limit: usize,
    label_limit: usize,
    /// 0-based index of the open segment in the stream.
    generation: u32,
    /// `O`: 0 at open; advanced by each unit's real samples (`n_u · s` for a
    /// regular unpadded unit, `m` for a padded one, never its padding); never
    /// reset.
    processed_samples: u64,
    segment: Segment,
    /// The stream has returned a closed report with non-empty text.
    spoken: bool,
    /// W2's carry: with cleanup, an earlier non-terminal closed report
    /// dropped trailing `▁` labels, and no segment has closed with non-empty
    /// text since; the open segment's reports begin with one U+0020.
    carry: bool,
    /// Stream frame, after the frame move, of the stream's last text label
    /// that is not `▁` in a closed segment.
    last_frame: Option<i64>,
}

impl Segmenter {
    /// # Panics
    ///
    /// If `options.strip` is set and the vocabulary has no bare `▁` label.
    pub fn new(
        vocabulary: Arc<Vocabulary>,
        eou: u32,
        frame_ms: u32,
        frame_samples: u32,
        options: TextOptions,
    ) -> Self {
        assert!(
            !options.strip || vocabulary.space_id().is_some(),
            "strip needs a vocabulary with a bare ▁ label"
        );
        Self {
            vocabulary,
            eou,
            frame_ms,
            frame_samples,
            options,
            text_limit: SEGMENT_TEXT_LIMIT_BYTES,
            label_limit: SEGMENT_LABEL_LIMIT,
            generation: 0,
            processed_samples: 0,
            segment: Segment::default(),
            spoken: false,
            carry: false,
            last_frame: None,
        }
    }

    /// Lower the per-segment limits.
    pub fn with_limits(mut self, text_bytes: usize, labels: usize) -> Self {
        self.text_limit = text_bytes;
        self.label_limit = labels;
        self
    }

    /// 0-based index of the open segment in the stream.
    pub fn generation(&self) -> u32 {
        self.generation
    }

    /// The real 16 kHz samples of every unit applied.
    pub fn processed_samples(&self) -> u64 {
        self.processed_samples
    }

    /// Apply one completion report; return the report it causes, if any.
    ///
    /// A report whose last label-or-EOU token is the EOU token closes the open
    /// segment, unless the segment is empty (the boundary is then dropped) or
    /// the unit is padded or the final tail (the token is ignored). Control
    /// tokens after it do not count; a label after it breaks the report
    /// contract.
    // @spec SESS-SEG-002, SESS-SEG-004, SESS-SEG-005, SESS-SEG-013
    pub fn take(
        &mut self,
        token_ids: &[u32],
        values: &[LabelValues],
        unit: UnitFrames,
    ) -> Result<Option<SegmentReport>, ReportRejected> {
        if values.len() != token_ids.len() {
            return Err(abnormal(format!(
                "a completion report has {} tokens and {} token_values rows",
                token_ids.len(),
                values.len()
            )));
        }
        let base = (self.processed_samples / u64::from(self.frame_samples)) as i64;
        let mut boundary = false;
        for (token, values) in token_ids.iter().copied().zip(values) {
            let Some(kind) = self.vocabulary.kind(token) else {
                boundary |= token == self.eou;
                continue;
            };
            if boundary {
                return Err(abnormal(format!(
                    "label {token} follows the end-of-utterance token"
                )));
            }
            let mut frame = f64::from(values.frame);
            if kind != Kind::Special {
                if !(frame.is_finite()
                    && frame == frame.floor()
                    && (0.0..f64::from(unit.n_u)).contains(&frame))
                {
                    return Err(abnormal(format!(
                        "label {token} has frame {frame:?}, not an integer in [0, {})",
                        unit.n_u
                    )));
                }
            } else if !frame.is_finite() {
                frame = 0.0;
            }
            if unit.padded_b.is_some_and(|b| frame >= f64::from(b)) {
                continue;
            }
            self.arrive(
                token,
                kind,
                base + frame as i64,
                f64::from(values.confidence),
            )?;
        }
        // A regular unpadded unit carries `n_u · s` samples; a padded unit its
        // `m` real samples; the final tail its valid samples.
        self.processed_samples += u64::from(unit.real_samples);
        if boundary && unit.padded_b.is_none() && !unit.final_tail && !self.is_empty() {
            return Ok(Some(self.close(CloseReason::Model)));
        }
        // An empty segment's model boundary is dropped; its labels stay.
        if unit.final_tail {
            return Ok(None);
        }
        Ok(self.open_report())
    }

    /// Close the open segment at a forced end of utterance.
    // @spec SESS-SEG-007
    pub fn force(&mut self) -> SegmentReport {
        self.close(CloseReason::Forced)
    }

    /// Close the open segment at the stream's normal close.
    // @spec SESS-SEG-008
    pub fn terminal(&mut self) -> SegmentReport {
        self.close(CloseReason::Terminal)
    }

    fn kind_at(&self, position: usize) -> Kind {
        (self.vocabulary.kind(self.segment.ids[position])).expect("stored labels are below blank")
    }

    fn last_kept_is_space(&self) -> bool {
        (self.segment.text_positions.last())
            .is_some_and(|position| self.kind_at(*position) == Kind::Space)
    }

    /// Store one kept label, applying strip, C-RUN and C-LEAD as the stream's
    /// options say.
    // @spec SESS-SEG-009, SESS-SEG-010, SESS-SEG-014, SESS-SEG-015
    fn arrive(
        &mut self,
        token: u32,
        kind: Kind,
        frame: i64,
        confidence: f64,
    ) -> Result<(), ReportRejected> {
        if kind == Kind::Special {
            return self.store(token, frame, Some(confidence), false);
        }
        let starts_with_space = self.vocabulary.starts_with_space(token);
        if self.options.strip && kind == Kind::Punct {
            // Strip: every punctuation label goes. A `▁`-initial mark leaves
            // a pending separator unless a `▁` label already ends the kept
            // text.
            if starts_with_space && !self.last_kept_is_space() {
                self.segment.separator_pending = true;
            }
            return Ok(());
        }
        if std::mem::take(&mut self.segment.separator_pending) && !starts_with_space {
            let space = self.vocabulary.space_id().expect("strip needs a bare ▁ label");
            self.store(space, frame, None, true)?;
        }
        if self.options.cleanup && kind == Kind::Punct {
            if !self.segment.has_content {
                // C-LEAD: no segment begins with punctuation. Before the first
                // content label every stored text label is a `▁` label, and
                // each goes with the removed mark; special-token labels stay.
                while !self.segment.text_positions.is_empty() {
                    self.remove_text(self.segment.text_positions.len() - 1);
                }
                return Ok(());
            }
            if self.segment.in_run {
                // C-RUN: a run keeps one mark and all its `▁` labels.
                if self.options.run_keep == PunctRunKeep::First {
                    return Ok(());
                }
                if let Some(mark) = self.segment.run_mark {
                    self.remove_text(mark);
                }
            }
            self.store(token, frame, Some(confidence), true)?;
            self.segment.in_run = true;
            self.segment.run_mark = Some(self.segment.text_positions.len() - 1);
            return Ok(());
        }
        self.store(token, frame, Some(confidence), true)?;
        if kind == Kind::Content {
            self.segment.has_content = true;
            self.segment.in_run = false;
            self.segment.run_mark = None;
        }
        Ok(())
    }

    fn store(
        &mut self,
        token: u32,
        frame: i64,
        confidence: Option<f64>,
        text: bool,
    ) -> Result<(), ReportRejected> {
        let segment = &mut self.segment;
        if segment.ids.len() >= self.label_limit {
            return Err(ReportRejected::OutputCapacity {
                message: format!("a segment holds more than {} labels", self.label_limit),
            });
        }
        if text {
            let size = self.vocabulary.follow(token).len();
            if segment.text_bytes + size > self.text_limit {
                return Err(ReportRejected::OutputCapacity {
                    message: format!("a segment's text exceeds {} bytes", self.text_limit),
                });
            }
            segment.text_bytes += size;
            segment.text_positions.push(segment.ids.len());
        }
        segment.ids.push(token);
        segment.frames.push(frame);
        segment.confs.push(confidence);
        Ok(())
    }

    /// Remove the `index`-th stored text label.
    fn remove_text(&mut self, index: usize) {
        let segment = &mut self.segment;
        let position = segment.text_positions.remove(index);
        let token = segment.ids.remove(position);
        segment.frames.remove(position);
        segment.confs.remove(position);
        segment.text_bytes -= self.vocabulary.follow(token).len();
        for later in &mut segment.text_positions[index..] {
            *later -= 1;
        }
    }

    /// The texts of the stored text labels, each as after another label.
    fn pieces(&self) -> impl DoubleEndedIterator<Item = &str> + ExactSizeIterator {
        (self.segment.text_positions.iter())
            .map(|position| self.vocabulary.follow(self.segment.ids[*position]))
    }

    /// The segment's text with the leading `▁` of its first label kept as
    /// U+0020.
    fn raw(&self) -> String {
        self.pieces().collect()
    }

    fn is_empty(&self) -> bool {
        self.pieces().all(|piece| piece.trim().is_empty())
    }

    /// The number of `▁` labels that end the segment's text labels.
    fn trailing_spaces(&self) -> usize {
        (self.segment.text_positions.iter().rev())
            .take_while(|position| self.kind_at(**position) == Kind::Space)
            .count()
    }

    fn first_content_is_cjk(&self) -> bool {
        (self.segment.text_positions.iter())
            .map(|position| self.segment.ids[*position])
            .find(|token| self.vocabulary.kind(*token) == Some(Kind::Content))
            .is_some_and(|token| self.vocabulary.is_cjk(token))
    }

    // @spec SESS-SEG-012, SESS-SEG-017
    fn text(&self, closed: bool) -> String {
        let Some(first) = self.segment.text_positions.first() else {
            return String::new();
        };
        let text = if self.options.cleanup {
            self.cleaned_text(closed)
        } else if !self.options.leading_space {
            self.raw().trim_start_matches(' ').to_string()
        } else if self.spoken {
            self.raw()
        } else {
            // The stream's first final, and its interims, lose the leading
            // space of the first label: its decoding as the first label.
            let lead = self.vocabulary.lead(self.segment.ids[*first]);
            std::iter::once(lead).chain(self.pieces().skip(1)).collect()
        };
        if self.options.strip {
            text.to_lowercase()
        } else {
            text
        }
    }

    /// The text of a report with cleanup on: W1, then W2 on a closed report,
    /// then the leading space per N3, W2's carry, `leading_space` and W3. W2's
    /// labels are dropped before W1 collapses the spaces; no text label but
    /// `▁` decodes to a trailing space, so the order does not change the text.
    fn cleaned_text(&self, closed: bool) -> String {
        // W2: a closed report drops its trailing `▁` labels.
        let dropped = if closed { self.trailing_spaces() } else { 0 };
        let kept = self.segment.text_positions.len() - dropped;
        // W1: a run of two or more U+0020 collapses to one.
        let mut text = String::new();
        for char in self.pieces().take(kept).flat_map(str::chars) {
            if !(char == ' ' && text.ends_with(' ')) {
                text.push(char);
            }
        }
        if self.carry {
            text = format!(" {}", text.trim_start_matches(' '));
        }
        // After W1 a text has at most one leading space. N3's first final,
        // `leading_space=False` and W3 remove it, and win over the carry.
        if !(self.spoken && self.options.leading_space) || self.first_content_is_cjk() {
            text = text.trim_start_matches(' ').to_string();
        }
        text
    }

    // @spec SESS-SEG-002
    fn open_report(&self) -> Option<SegmentReport> {
        (!self.is_empty()).then(|| SegmentReport {
            text: self.text(false),
            closed: None,
            processed_samples: self.processed_samples,
            words: None,
        })
    }

    // @spec SESS-SEG-017
    fn close(&mut self, reason: CloseReason) -> SegmentReport {
        let empty = self.is_empty();
        let words = (self.options.words).then(|| if empty { Vec::new() } else { self.words() });
        let report = SegmentReport {
            text: if empty {
                String::new()
            } else {
                self.text(true)
            },
            closed: Some(reason),
            processed_samples: self.processed_samples,
            words,
        };
        if !empty {
            self.spoken = true;
            self.carry = false;
        }
        if self.options.cleanup && reason != CloseReason::Terminal && self.trailing_spaces() > 0 {
            // W2: the next segment's reports begin with the dropped space.
            self.carry = true;
        }
        self.generation += 1;
        self.segment = Segment::default();
        report
    }

    /// NeMo's move of punctuation and special-token frames, applied to the
    /// segment's labels with special-token labels present.
    // @spec SESS-WORD-001, SESS-WORD-002
    fn moved_frames(&self) -> Vec<i64> {
        let segment = &self.segment;
        let kinds: Vec<Kind> =
            (0..segment.ids.len()).map(|position| self.kind_at(position)).collect();
        let mut frames = segment.frames.clone();
        let moves = |kind: Kind| kind != Kind::Content;
        if kinds.iter().all(|kind| moves(*kind)) {
            return frames;
        }
        let mut i = 0;
        while i < kinds.len() {
            if !moves(kinds[i]) {
                i += 1;
                continue;
            }
            let start = i;
            let mut last_move = None;
            while i < kinds.len() && moves(kinds[i]) {
                if kinds[i] != Kind::Space {
                    last_move = Some(i);
                }
                i += 1;
            }
            let Some(last_move) = last_move else {
                continue;
            };
            let left = match start.checked_sub(1) {
                Some(before) => frames[before],
                None => self.last_frame.unwrap_or(0),
            };
            frames[start..=last_move].fill(left);
        }
        frames
    }

    /// Group the closed segment's text labels into words.
    // @spec SESS-WORD-003, SESS-WORD-004, SESS-WORD-005
    fn words(&mut self) -> Vec<WordTiming> {
        let frames = self.moved_frames();
        let segment = &self.segment;
        let vocabulary = &self.vocabulary;
        // Token, moved frame, confidence and kind of each text label.
        let labels: Vec<(u32, i64, Option<f64>, Kind)> = (segment.text_positions.iter())
            .map(|position| {
                let token = segment.ids[*position];
                let kind = vocabulary.kind(token).expect("stored labels are below blank");
                (token, frames[*position], segment.confs[*position], kind)
            })
            .collect();
        if let Some((_, frame, ..)) = labels.iter().rev().find(|label| label.3 != Kind::Space) {
            self.last_frame = Some(*frame);
        }
        // The next label that is not `▁`, for each position.
        let mut next_non_space = vec![None; labels.len()];
        let mut upcoming = None;
        for (i, label) in labels.iter().enumerate().rev() {
            next_non_space[i] = upcoming;
            if label.3 != Kind::Space {
                upcoming = Some(label.3);
            }
        }

        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut current: Option<Vec<usize>> = None;
        for (i, (token, _, _, kind)) in labels.iter().copied().enumerate() {
            if kind == Kind::Punct {
                match (&mut current, groups.last_mut()) {
                    (Some(current), _) => current.push(i),
                    (None, Some(previous)) => previous.push(i),
                    (None, None) => current = Some(vec![i]),
                }
                continue;
            }
            if vocabulary.is_cjk(token) {
                groups.extend(current.take());
                groups.push(vec![i]);
                continue;
            }
            let starts = vocabulary.starts_with_space(token)
                && !(kind == Kind::Space && next_non_space[i] == Some(Kind::Punct));
            if !starts
                && current.is_none()
                && kind == Kind::Space
                && let Some(previous) = groups.last_mut()
            {
                // A `▁` before a mark, with no word being built: it goes with
                // the mark, which joins the previous word.
                previous.push(i);
                continue;
            }
            match &mut current {
                Some(current) if !starts => current.push(i),
                _ => {
                    groups.extend(current.take());
                    current = Some(vec![i]);
                }
            }
        }
        groups.extend(current);

        let strip = self.options.strip;
        let frame_ms = i64::from(self.frame_ms);
        let ms = |frame: i64| u32::try_from(frame * frame_ms).unwrap_or(0);
        (groups.iter())
            .filter_map(|group| {
                let text: String = (group.iter())
                    .flat_map(|i| vocabulary.follow(labels[*i].0).chars())
                    .filter(|char| !char.is_whitespace())
                    .collect();
                if text.is_empty() {
                    return None;
                }
                let values: Vec<f64> = group.iter().filter_map(|i| labels[*i].2).collect();
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                // Also the mean of no values, which is NaN.
                let mean = if mean >= MIN_CONFIDENCE {
                    mean
                } else {
                    MIN_CONFIDENCE
                };
                Some(WordTiming {
                    word: if strip { text.to_lowercase() } else { text },
                    start_ms: ms(labels[group[0]].1),
                    end_ms: ms(labels[*group.last().expect("groups are not empty")].1),
                    confidence: mean.min(1.0) as f32,
                })
            })
            .collect()
    }
}
