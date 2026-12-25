// SPDX-License-Identifier: Apache-2.0

//! Complete files: what `Recognize` and the file route share.
//!
//! Both decode one recording to 16 kHz samples within the frontend's bounds
//! before they wait for a file permit, then run the recording as one stream
//! behind the gate of `max_concurrent_files`.

use tokio::time::{Instant, sleep_until, timeout};

use crate::audio::{Decoder, Format, FormatError, Sniff, sniff_riff};
use crate::config::{FrontendConfig, seconds};
use crate::error::{Code, FrontendError};
use crate::session::{OpenOptions, SAMPLE_RATE_HZ, SegmentReport};
use crate::{Frontend, engine_dead, shutting_down};

/// The dialect's names for what a complete recording's errors point at.
#[derive(Clone, Copy)]
pub(crate) struct AudioFields {
    /// The field that carries the recording.
    pub(crate) audio: &'static str,
    /// The field at fault when the recording ends inside its header.
    pub(crate) header: &'static str,
    /// How the dialect names the fields of a format error.
    pub(crate) format_error: fn(FormatError) -> FrontendError,
}

/// One complete recording's transcript.
#[derive(Debug)]
pub(crate) struct Transcript {
    /// The closed segments that have text, in order.
    pub(crate) finals: Vec<SegmentReport>,
    /// The 16 kHz samples the model processed.
    pub(crate) processed_samples: usize,
}

impl Transcript {
    /// Every utterance's text.
    pub(crate) fn text(&self) -> String {
        self.finals.iter().map(|report| report.text.as_str()).collect()
    }

    pub(crate) fn seconds(&self) -> f64 {
        audio_seconds(self.processed_samples)
    }
}

pub(crate) fn audio_seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(SAMPLE_RATE_HZ)
}

fn too_large(field: &'static str, detail: String) -> FrontendError {
    FrontendError::with_detail(Code::RequestTooLarge, detail).with_fields([field])
}

/// Resolve, validate and strip a complete recording's RIFF/WAVE header.
pub(crate) fn strip_header(
    audio: &[u8],
    max_header_bytes: usize,
    declared_rate: u32,
    declared_channels: u32,
    fields: AudioFields,
) -> Result<(Format, &[u8]), FrontendError> {
    let header = match sniff_riff(audio, max_header_bytes).map_err(fields.format_error)? {
        Sniff::Header(header) => header,
        Sniff::Incomplete => {
            return Err(FrontendError::with_detail(
                Code::UnsupportedFormat,
                "the request ends inside its RIFF/WAVE header",
            )
            .with_fields([fields.header]));
        }
    };
    let format = header.cell(declared_rate, declared_channels).map_err(fields.format_error)?;
    let mut payload = &audio[header.data_offset..];
    if let Some(length) = header.data_length {
        if payload.len() < length {
            return Err(FrontendError::with_detail(
                Code::InvalidAudio,
                format!(
                    "the RIFF data chunk declares {length} bytes and the request carries {}",
                    payload.len()
                ),
            )
            .with_fields([fields.audio]));
        }
        payload = &payload[..length];
    }
    Ok((format, payload))
}

/// The 16 kHz samples of a complete recording's payload.
///
/// The duration is checked on the fixed-width cell before anything is
/// decoded, so decoding never makes an unbounded copy.
pub(crate) fn decode(
    config: &FrontendConfig,
    format: Format,
    payload: &[u8],
    field: &'static str,
) -> Result<Vec<f32>, FrontendError> {
    let duration = format.duration_seconds(payload.len());
    let maximum = config.unary_max_decoded_duration_seconds;
    if duration > maximum {
        return Err(too_large(
            field,
            format!("the audio lasts {duration:.3} s; the limit is {maximum} s"),
        ));
    }
    // The same decoder as a stream's, so a clip decodes to the same
    // samples on either RPC.
    let mut decoder = Decoder::new(format);
    let input_samples = payload.len() / format.encoding.bytes_per_sample();
    let ratio = (SAMPLE_RATE_HZ / format.sample_rate.hz()) as usize;
    let mut samples = Vec::with_capacity(input_samples * ratio);
    for piece in decoder.decode(payload, config.pre_submit_max_samples) {
        samples.extend(piece);
    }
    samples.extend(decoder.drain());
    Ok(samples)
}

/// Refuse a recording above `unary_max_encoded_audio_bytes`.
pub(crate) fn check_encoded_size(
    config: &FrontendConfig,
    audio: &[u8],
    field: &'static str,
) -> Result<(), FrontendError> {
    let limit = config.unary_max_encoded_audio_bytes;
    if audio.len() > limit {
        return Err(too_large(
            field,
            format!("the encoded audio is {} bytes; limit {limit}", audio.len()),
        ));
    }
    Ok(())
}

impl Frontend {
    /// Wait for the recording's turn, then run it as one stream.
    ///
    /// `deadline` bounds the run once the permit is held; passing it is
    /// `request_timeout`. Dropping the returned future, as a server does
    /// when its client leaves, ends the stream.
    pub(crate) async fn transcribe_file(
        &self,
        samples: &[f32],
        options: OpenOptions,
        deadline: Option<Instant>,
    ) -> Result<Transcript, FrontendError> {
        let wait = seconds(self.config.file_gate_wait_timeout);
        let gate = async {
            tokio::select! {
                biased;
                () = self.fault.cancelled() => None,
                permit = self.files.clone().acquire_owned() => Some(permit),
            }
        };
        let _permit = match timeout(wait, gate).await {
            Ok(None) => return Err(engine_dead()),
            Ok(Some(Ok(permit))) => permit,
            Ok(Some(Err(_closed))) => return Err(shutting_down()),
            Err(_) => {
                return Err(FrontendError::load_shed(format!(
                    "{} complete files are running",
                    self.config.max_concurrent_files
                )));
            }
        };
        let expired = async {
            match deadline {
                Some(deadline) => sleep_until(deadline).await,
                None => std::future::pending().await,
            }
        };
        let mut finals = tokio::select! {
            biased;
            () = self.stopping.cancelled() => return Err(shutting_down()),
            () = expired => {
                return Err(FrontendError::with_detail(
                    Code::RequestTimeout,
                    "the request's deadline expired",
                ));
            }
            finals = self.factory.transcribe(samples, options) => finals?,
        };
        let processed_samples =
            finals.last().map_or(samples.len(), |last| last.processed_samples as usize);
        finals.retain(|report| !report.text.trim().is_empty());
        Ok(Transcript {
            finals,
            processed_samples,
        })
    }
}
