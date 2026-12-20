// SPDX-License-Identifier: Apache-2.0

//! One `StreamingRecognize` call.

use std::future::Future;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::time::{Instant, timeout};
use tonic::{Status, Streaming};
use vllm_riva_proto::asr::streaming_recognize_request::StreamingRequest;
use vllm_riva_proto::asr::{
    SpeechRecognitionAlternative, StreamingRecognitionResult, StreamingRecognizeRequest,
    StreamingRecognizeResponse, WordInfo,
};

use super::validate::{self, DeclaredFormat, Rpc};
use crate::audio::{Decoder, Sniff, sniff_riff};
use crate::config::seconds;
use crate::error::{Code, FrontendError};
use crate::session::{CloseReason, SegmentReport, Session};
use crate::{Frontend, shutting_down};

/// The responses of one stream, as tonic reads them.
pub(crate) type Responses = mpsc::Sender<Result<StreamingRecognizeResponse, Status>>;

/// The stream's audio before and after its format is known.
enum Audio {
    /// `ENCODING_UNSPECIFIED`: the bytes so far of a RIFF/WAVE header.
    Header {
        buffered: Vec<u8>,
        sample_rate_hz: u32,
        channels: u32,
    },
    Decoding {
        decoder: Decoder,
        /// Bytes left of a header's declared `data` length.
        remaining: Option<usize>,
    },
}

/// Turns the session's reports into the responses to send.
///
/// An open report with text is an interim, sent when the client asked for
/// interims and it is the last report of its audio message. A closed report
/// with text is a final carrying its own segment's text; an empty one adds
/// no result, except the terminal report, which always adds one.
struct Projection {
    interim_results: bool,
}

impl Projection {
    /// One response for the reports of one audio message, or of the finish:
    /// the finals in order, then the last report as one interim when it is
    /// open with text and the client asked for interims. The response has no
    /// results when neither applies, and is sent all the same: NVIDIA's
    /// public streaming client (nvidia-riva/cpp-clients) pairs response i
    /// with audio message i.
    // @spec ING-GRPC-002, ING-GRPC-005, ING-GRPC-026
    fn response(&self, reports: Vec<SegmentReport>) -> StreamingRecognizeResponse {
        let last = reports.len().saturating_sub(1);
        let results = reports
            .into_iter()
            .enumerate()
            .filter_map(|(index, report)| self.result(report, index == last))
            .collect();
        StreamingRecognizeResponse {
            results,
            ..Default::default()
        }
    }

    fn result(&self, report: SegmentReport, last: bool) -> Option<StreamingRecognitionResult> {
        let empty = report.text.trim().is_empty();
        let audio_processed = report.processed_seconds();
        let (is_final, confidence) = match report.closed {
            None if empty || !last || !self.interim_results => return None,
            None => (false, 1.0),
            Some(CloseReason::Terminal) => (true, if empty { 0.0 } else { 1.0 }),
            Some(_) if empty => return None,
            Some(_) => (true, 1.0),
        };
        let words = report.words.unwrap_or_default().into_iter().map(|word| WordInfo {
            word: word.word,
            start_time: word.start_ms as i32,
            end_time: word.end_ms as i32,
            confidence: word.confidence,
            ..WordInfo::default()
        });
        Some(StreamingRecognitionResult {
            alternatives: vec![SpeechRecognitionAlternative {
                transcript: report.text,
                confidence,
                words: if is_final {
                    words.collect()
                } else {
                    Vec::new()
                },
                ..Default::default()
            }],
            is_final,
            audio_processed,
            ..Default::default()
        })
    }
}

/// The absolute deadline a client set with `grpc-timeout`, read once at entry.
pub(crate) fn rpc_deadline(metadata: &tonic::metadata::MetadataMap) -> Option<Instant> {
    let value = metadata.get("grpc-timeout")?.to_str().ok()?;
    let (digits, unit) = value.split_at(value.len().checked_sub(1)?);
    let amount: u64 = digits.parse().ok()?;
    let duration = match unit {
        "H" => Duration::from_secs(amount.saturating_mul(3600)),
        "M" => Duration::from_secs(amount.saturating_mul(60)),
        "S" => Duration::from_secs(amount),
        "m" => Duration::from_millis(amount),
        "u" => Duration::from_micros(amount),
        "n" => Duration::from_nanos(amount),
        _ => return None,
    };
    Instant::now().checked_add(duration)
}

/// Resolves at `deadline`, or never when there is none.
pub(crate) async fn at(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => std::future::pending().await,
    }
}

impl Frontend {
    /// Serve one admitted stream to its end.
    ///
    /// Every terminal outcome but success is one status. Whatever ends the
    /// stream early (the client's cancellation, the RPC deadline, the end of
    /// the drain's grace) drops the session, which aborts its engine stream.
    pub(crate) async fn serve_stream(
        &self,
        requests: Streaming<StreamingRecognizeRequest>,
        responses: Responses,
        deadline: Option<Instant>,
    ) {
        let longest = self.config.max_session_duration.map(|limit| Instant::now() + seconds(limit));
        let outcome = tokio::select! {
            biased;
            // The client is gone: no response is produced.
            () = responses.closed() => return,
            () = self.stopping.cancelled() => Err(shutting_down().to_status()),
            () = at(deadline) => Err(FrontendError::with_detail(
                Code::RequestTimeout,
                "the RPC deadline expired",
            )
            .to_status()),
            () = at(longest) => Err(FrontendError::with_detail(
                Code::RequestTimeout,
                "the stream reached max_session_duration",
            )
            .to_status()),
            outcome = self.stream(requests, &responses) => outcome,
        };
        if let Err(status) = outcome {
            // A status is terminal: it gets one attempt, bounded like a response.
            let _ = self.send(&responses, Err(status)).await;
        }
    }

    /// Send one response, waiting at most `response_send_timeout` for the
    /// client to take it. A client that does not is treated as gone.
    async fn send(
        &self,
        responses: &Responses,
        response: Result<StreamingRecognizeResponse, Status>,
    ) -> Result<(), Status> {
        match timeout(
            seconds(self.config.response_send_timeout),
            responses.send(response),
        )
        .await
        {
            Ok(Ok(())) => Ok(()),
            _ => Err(Status::cancelled("the client stopped reading responses")),
        }
    }

    /// One session call under its bound.
    async fn bounded<T>(
        &self,
        limit: f64,
        code: Code,
        call: impl Future<Output = Result<T, crate::session::SessionError>>,
    ) -> Result<T, Status> {
        match timeout(seconds(limit), call).await {
            Ok(result) => result.map_err(|error| FrontendError::from(error).to_status()),
            Err(_) => Err(FrontendError::new(code).to_status()),
        }
    }

    async fn stream(
        &self,
        mut requests: Streaming<StreamingRecognizeRequest>,
        responses: &Responses,
    ) -> Result<(), Status> {
        let config = &self.config;
        let first = timeout(seconds(config.preconfiguration_timeout), requests.message())
            .await
            .map_err(|_| FrontendError::new(Code::ConfigurationTimeout).to_status())??;
        let Some(StreamingRecognizeRequest {
            streaming_request: Some(StreamingRequest::StreamingConfig(streaming)),
            runtime_config,
            ..
        }) = first
        else {
            return Err(FrontendError::with_detail(
                Code::ProtocolOrder,
                "the first message must carry streaming_config",
            )
            .to_status());
        };
        let rider = (!runtime_config.is_empty()).then(|| {
            FrontendError::field(
                Code::InvalidConfigField,
                "runtime_config",
                "the request-level rider is not supported",
            )
        });
        let validated = validate::recognition_config(
            &streaming.config.unwrap_or_default(),
            &self.served_model,
            &*self.factory,
            Rpc::StreamingRecognize,
            rider,
        )
        .map_err(|error| error.to_status())?;
        let projection = Projection {
            interim_results: streaming.interim_results,
        };
        let mut audio = match validated.format {
            DeclaredFormat::Cell(format) => Audio::Decoding {
                decoder: Decoder::new(format),
                remaining: None,
            },
            DeclaredFormat::Header {
                sample_rate_hz,
                channels,
            } => Audio::Header {
                buffered: Vec::new(),
                sample_rate_hz,
                channels,
            },
        };
        let can_force = self.factory.capabilities().endpointing;
        let mut session = self
            .bounded(
                config.session_call_timeout,
                Code::RequestTimeout,
                self.factory.open(validated.options),
            )
            .await?;

        // The bound on the next message: the first audio, then the idle bound.
        let mut idle = seconds(config.first_audio_timeout);
        loop {
            let message = tokio::select! {
                biased;
                // The drain finalizes the stream as a half-close does; a
                // message already read is fed to its end first.
                () = self.draining.cancelled() => break,
                message = timeout(idle, requests.message()) => message
                    .map_err(|_| FrontendError::new(Code::IdleTimeout).to_status())??,
            };
            let Some(message) = message else { break };
            let data = match message.streaming_request {
                Some(StreamingRequest::StreamingConfig(_)) => {
                    return Err(FrontendError::with_detail(
                        Code::ProtocolOrder,
                        "streaming_config is allowed only as the first message",
                    )
                    .to_status());
                }
                Some(StreamingRequest::AudioContent(data)) => data,
                None => Vec::new(),
            };
            let force = force_eou(&message.runtime_config).map_err(|error| error.to_status())?;
            if !data.is_empty() {
                idle = seconds(config.session_idle_timeout);
            }
            // One response per audio message, written once every feed for
            // it has returned; a message that feeds nothing is answered at
            // once, and one on which the stream fails gets none.
            let reports = self.feed(&mut audio, &mut session, &data, force && can_force).await?;
            self.send(responses, Ok(projection.response(reports))).await?;
        }

        let decoder = match &mut audio {
            Audio::Decoding { decoder, .. } => decoder,
            Audio::Header { buffered, .. } if buffered.is_empty() => {
                // No audio at all: there is nothing to decode or to flush.
                return self.finish(session, Vec::new(), responses).await;
            }
            Audio::Header { .. } => {
                return Err(FrontendError::with_detail(
                    Code::UnsupportedFormat,
                    "the stream ended inside its RIFF/WAVE header",
                )
                .with_fields(["encoding"])
                .to_status());
            }
        };
        let tail = decoder.drain();
        self.finish(session, tail, responses).await
    }

    /// Decode one message in bounded pieces and feed each in turn; reads
    /// stay paused meanwhile, which is the stream's backpressure. Returns
    /// the reports of every feed, in order.
    // @spec ING-CORE-019
    async fn feed(
        &self,
        audio: &mut Audio,
        session: &mut Box<dyn Session>,
        mut data: &[u8],
        force: bool,
    ) -> Result<Vec<SegmentReport>, Status> {
        let joined;
        if let Audio::Header {
            buffered,
            sample_rate_hz,
            channels,
        } = audio
        {
            buffered.extend_from_slice(data);
            let header = match sniff_riff(buffered, self.config.max_riff_header_bytes)
                .map_err(|error| validate::format_error(error).to_status())?
            {
                Sniff::Incomplete => return Ok(Vec::new()),
                Sniff::Header(header) => header,
            };
            let format = validate::header_format(&header, *sample_rate_hz, *channels)
                .map_err(|error| error.to_status())?;
            joined = std::mem::take(buffered);
            data = &joined[header.data_offset..];
            *audio = Audio::Decoding {
                decoder: Decoder::new(format),
                remaining: header.data_length,
            };
        }
        let Audio::Decoding { decoder, remaining } = audio else {
            unreachable!("the header was resolved above");
        };
        if let Some(remaining) = remaining {
            data = &data[..data.len().min(*remaining)];
            *remaining -= data.len();
        }
        let mut reports = Vec::new();
        for piece in decoder.decode(data, self.config.pre_submit_max_samples) {
            let call = session.feed(&piece, false);
            reports.extend(
                self.bounded(self.config.session_call_timeout, Code::RequestTimeout, call)
                    .await?,
            );
        }
        if force {
            // The forced segment holds every sample the client sent: the
            // resampler's lookahead is flushed into it.
            let tail = decoder.end_segment();
            let call = session.feed(&tail, true);
            reports.extend(
                self.bounded(self.config.session_call_timeout, Code::RequestTimeout, call)
                    .await?,
            );
        }
        Ok(reports)
    }

    /// Feed the finalization tail, end the session and send its finals.
    // @spec ING-LIFE-002
    async fn finish(
        &self,
        mut session: Box<dyn Session>,
        tail: Vec<f32>,
        responses: &Responses,
    ) -> Result<(), Status> {
        let limit = self.config.session_finalization_timeout;
        let reports = self
            .bounded(limit, Code::FinalizationTimeout, async {
                let mut reports = if tail.is_empty() {
                    Vec::new()
                } else {
                    session.feed(&tail, false).await?
                };
                reports.extend(session.finish().await?);
                Ok(reports)
            })
            .await?;
        // A stream that is finalizing sends finals only, in one response:
        // the tail's finals and the terminal final.
        let finals = Projection {
            interim_results: false,
        };
        self.send(responses, Ok(finals.response(reports))).await
    }
}

/// Whether a message's `runtime_config` forces an end-of-utterance.
///
/// The one accepted key is `force_eou`: `"true"` forces and `"false"` forces
/// nothing.
fn force_eou(
    runtime_config: &std::collections::HashMap<String, String>,
) -> Result<bool, FrontendError> {
    let mut force = false;
    for (key, value) in runtime_config {
        let detail = match (key.as_str(), value.as_str()) {
            ("force_eou", "true") => {
                force = true;
                continue;
            }
            ("force_eou", "false") => continue,
            ("force_eou", _) => "force_eou accepts only \"true\" or \"false\"".to_owned(),
            _ => format!("{key:?} is not a supported runtime_config key"),
        };
        return Err(FrontendError::field(
            Code::InvalidConfigField,
            "runtime_config",
            detail,
        ));
    }
    Ok(force)
}
