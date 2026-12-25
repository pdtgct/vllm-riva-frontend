// SPDX-License-Identifier: Apache-2.0

//! `Recognize`: one complete recording as one stream.

use tokio::time::Instant;
use vllm_riva_proto::asr::{
    RecognizeRequest, RecognizeResponse, SpeechRecognitionAlternative, SpeechRecognitionResult,
    WordInfo,
};

use super::validate::{self, DeclaredFormat, Rpc};
use crate::Frontend;
use crate::error::FrontendError;
use crate::files::{self, AudioFields, audio_seconds};
use crate::session::OpenOptions;

const FIELDS: AudioFields = AudioFields {
    audio: "audio",
    header: "encoding",
    format_error: validate::format_error,
};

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

        let transcript = self.transcribe_file(&samples, options, deadline).await?;

        // One result per utterance, as streaming finals are projected; a
        // recording with no text answers one empty result over all of it.
        // @spec ING-FILE-096
        let mut results: Vec<_> = (transcript.finals.into_iter())
            .map(|report| SpeechRecognitionResult {
                audio_processed: audio_seconds(report.processed_samples as usize) as f32,
                alternatives: vec![SpeechRecognitionAlternative {
                    transcript: report.text,
                    words: (report.words.unwrap_or_default().into_iter())
                        .map(|word| WordInfo {
                            word: word.word,
                            start_time: word.start_ms as i32,
                            end_time: word.end_ms as i32,
                            confidence: word.confidence,
                            ..WordInfo::default()
                        })
                        .collect(),
                    ..Default::default()
                }],
                ..Default::default()
            })
            .collect();
        if results.is_empty() {
            results.push(SpeechRecognitionResult {
                alternatives: vec![SpeechRecognitionAlternative::default()],
                audio_processed: audio_seconds(transcript.processed_samples) as f32,
                ..Default::default()
            });
        }
        Ok(RecognizeResponse {
            results,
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
            None,
        )?;
        let mut audio = request.audio.as_slice();
        files::check_encoded_size(config, audio, FIELDS.audio)?;
        let format = match validated.format {
            DeclaredFormat::Cell(format) => format,
            DeclaredFormat::Header {
                sample_rate_hz,
                channels,
            } => {
                let (format, payload) = files::strip_header(
                    audio,
                    config.max_riff_header_bytes,
                    sample_rate_hz,
                    channels,
                    FIELDS,
                )?;
                audio = payload;
                format
            }
        };
        let samples = files::decode(config, format, audio, FIELDS.audio)?;
        Ok((samples, validated.options))
    }
}
