// SPDX-License-Identifier: Apache-2.0

//! `Recognize`: one complete recording as one stream.

use tokio::time::{Instant, timeout};
use vllm_riva_proto::asr::{
    RecognizeRequest, RecognizeResponse, SpeechRecognitionAlternative, SpeechRecognitionResult,
    WordInfo,
};

use super::stream::at;
use super::validate::{self, DeclaredFormat, Rpc};
use crate::audio::{Decoder, Format, Sniff, sniff_riff};
use crate::config::seconds;
use crate::error::{Code, FrontendError};
use crate::session::{OpenOptions, SAMPLE_RATE_HZ};
use crate::{Frontend, shutting_down};

impl Frontend {
    /// Validate and decode a complete request, wait for its turn, then run
    /// it as one stream.
    ///
    /// Every validation and the encoded-size and decoded-duration bounds
    /// finish before the request waits for a file permit. Dropping the
    /// returned future, as tonic does when the client cancels, ends the
    /// stream.
    pub(crate) async fn recognize(
        &self,
        request: RecognizeRequest,
        deadline: Option<Instant>,
    ) -> Result<RecognizeResponse, FrontendError> {
        let _admission = self.admit()?;
        let (samples, options) = self.prepare(&request)?;
        drop(request);

        let wait = seconds(self.config.file_gate_wait_timeout);
        let _permit = match timeout(wait, self.files.clone().acquire_owned()).await {
            Ok(Ok(permit)) => permit,
            Ok(Err(_closed)) => return Err(shutting_down()),
            Err(_) => {
                return Err(FrontendError::load_shed(format!(
                    "{} complete files are running",
                    self.config.max_concurrent_files
                )));
            }
        };
        let finals = tokio::select! {
            biased;
            () = self.stopping.cancelled() => return Err(shutting_down()),
            () = at(deadline) => {
                return Err(FrontendError::with_detail(
                    Code::RequestTimeout,
                    "the RPC deadline expired",
                ));
            }
            finals = self.factory.transcribe(&samples, options) => finals?,
        };

        let mut alternative = SpeechRecognitionAlternative::default();
        for report in finals {
            alternative.transcript.push_str(&report.text);
            alternative
                .words
                .extend(
                    report.words.unwrap_or_default().into_iter().map(|word| WordInfo {
                        word: word.word,
                        start_time: word.start_ms as i32,
                        end_time: word.end_ms as i32,
                        confidence: word.confidence,
                        ..WordInfo::default()
                    }),
                );
        }
        Ok(RecognizeResponse {
            results: vec![SpeechRecognitionResult {
                alternatives: vec![alternative],
                audio_processed: samples.len() as f32 / SAMPLE_RATE_HZ as f32,
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    /// The 16 kHz samples and the session options of one request.
    ///
    /// Sizes are checked on the encoded bytes and the fixed-width cell
    /// before anything is decoded, so decoding never makes an unbounded copy.
    fn prepare(
        &self,
        request: &RecognizeRequest,
    ) -> Result<(Vec<f32>, OpenOptions), FrontendError> {
        let config = &self.config;
        let validated = validate::recognition_config(
            &request.config.clone().unwrap_or_default(),
            &self.served_model,
            &*self.factory,
            Rpc::Recognize,
        )?;
        let mut audio = request.audio.as_slice();
        let limit = config.unary_max_encoded_audio_bytes;
        if audio.len() > limit {
            return Err(too_large(format!(
                "the encoded audio is {} bytes; limit {limit}",
                audio.len()
            )));
        }
        let format = match validated.format {
            DeclaredFormat::Cell(format) => format,
            DeclaredFormat::Header {
                sample_rate_hz,
                channels,
            } => {
                let (format, payload) = complete_header(
                    audio,
                    config.max_riff_header_bytes,
                    sample_rate_hz,
                    channels,
                )?;
                audio = payload;
                format
            }
        };
        let duration = format.duration_seconds(audio.len());
        let maximum = config.unary_max_decoded_duration_seconds;
        if duration > maximum {
            return Err(too_large(format!(
                "the audio lasts {duration:.3} s; the limit is {maximum} s"
            )));
        }

        // The same decoder as a stream's, so a clip decodes to the same
        // samples on either RPC.
        let mut decoder = Decoder::new(format);
        let input_samples = audio.len() / format.encoding.bytes_per_sample();
        let ratio = (SAMPLE_RATE_HZ / format.sample_rate.hz()) as usize;
        let mut samples = Vec::with_capacity(input_samples * ratio);
        for piece in decoder.decode(audio, config.pre_submit_max_samples) {
            samples.extend(piece);
        }
        samples.extend(decoder.drain());
        Ok((samples, validated.options))
    }
}

fn too_large(detail: String) -> FrontendError {
    FrontendError::with_detail(Code::RequestTooLarge, detail).with_fields(["audio"])
}

/// Resolve, validate and strip a complete request's RIFF/WAVE header.
fn complete_header(
    audio: &[u8],
    max_header_bytes: usize,
    declared_rate: u32,
    declared_channels: u32,
) -> Result<(Format, &[u8]), FrontendError> {
    let header = match sniff_riff(audio, max_header_bytes).map_err(validate::format_error)? {
        Sniff::Header(header) => header,
        Sniff::Incomplete => {
            return Err(FrontendError::with_detail(
                Code::UnsupportedFormat,
                "the request ends inside its RIFF/WAVE header",
            )
            .with_fields(["encoding"]));
        }
    };
    let format = validate::header_format(&header, declared_rate, declared_channels)?;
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
            .with_fields(["audio"]));
        }
        payload = &payload[..length];
    }
    Ok((format, payload))
}
