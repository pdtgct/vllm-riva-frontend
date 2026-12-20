// SPDX-License-Identifier: Apache-2.0

//! The disposition of every `RecognitionConfig` field.
//!
//! A field is honoured, model-intrinsic (`verbatim_transcripts`: either
//! value is accepted and the output follows the checkpoint), or refused when
//! set: nothing a client sets is silently ignored.

use vllm_riva_proto::AudioEncoding;
use vllm_riva_proto::asr::{EndpointingConfig, RecognitionConfig};

use crate::audio::{Encoding, Format, FormatError, FormatField, RiffHeader};
use crate::error::{Code, FrontendError};
use crate::session::{Capabilities, Endpointing, OpenOptions, SessionFactory};

/// Which RPC a configuration belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rpc {
    StreamingRecognize,
    Recognize,
}

/// What a validated configuration says of the audio's format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DeclaredFormat {
    /// A concrete cell of the accept-matrix.
    Cell(Format),
    /// `ENCODING_UNSPECIFIED`: the audio begins with a RIFF/WAVE header,
    /// which must match a non-zero declared rate or channel count.
    Header { sample_rate_hz: u32, channels: u32 },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Validated {
    pub format: DeclaredFormat,
    pub options: OpenOptions,
}

/// The Riva name of a neutral format field.
fn riva_field(field: FormatField) -> &'static str {
    match field {
        FormatField::Encoding => "encoding",
        FormatField::SampleRate => "sample_rate_hertz",
        FormatField::Channels => "audio_channel_count",
    }
}

pub(crate) fn format_error(error: FormatError) -> FrontendError {
    let mut fields: Vec<&'static str> = Vec::new();
    for field in error.fields.into_iter().map(riva_field) {
        if !fields.contains(&field) {
            fields.push(field);
        }
    }
    FrontendError::with_detail(Code::UnsupportedFormat, error.detail).with_fields(fields)
}

/// One error for every rejection of one message.
///
/// The first rejection's code leads; every field rejected with that code is
/// named, and the rest are listed in the detail, so nothing is silent.
fn primary(rejections: Vec<FrontendError>) -> FrontendError {
    let code = rejections[0].code;
    let (same, others): (Vec<_>, Vec<_>) = rejections.into_iter().partition(|e| e.code == code);
    let mut fields: Vec<&'static str> = Vec::new();
    for field in same.iter().flat_map(|e| &e.fields) {
        if !fields.contains(field) {
            fields.push(field);
        }
    }
    let mut detail = same.iter().map(|e| e.detail.as_str()).collect::<Vec<_>>().join("; ");
    if !others.is_empty() {
        let listed: Vec<String> = others
            .iter()
            .map(|e| {
                if e.fields.is_empty() {
                    e.code.as_str().to_owned()
                } else {
                    format!("{} ({})", e.code.as_str(), e.fields.join(", "))
                }
            })
            .collect();
        detail = format!("{detail}; also rejected: {}", listed.join(", "));
    }
    FrontendError::with_detail(code, detail).with_fields(fields)
}

fn encoding_of(config: &RecognitionConfig) -> Option<Result<Encoding, String>> {
    match AudioEncoding::try_from(config.encoding) {
        Ok(AudioEncoding::EncodingUnspecified) => None,
        Ok(AudioEncoding::LinearPcm) => Some(Ok(Encoding::LinearPcm)),
        Ok(AudioEncoding::Mulaw) => Some(Ok(Encoding::Mulaw)),
        Ok(AudioEncoding::Alaw) => Some(Ok(Encoding::Alaw)),
        Ok(other) => Some(Err(other.as_str_name().to_owned())),
        Err(_) => Some(Err(format!("encoding {}", config.encoding))),
    }
}

/// The end-of-utterance options of a stream.
///
/// Only `stop_history` acts: zero or absent is the model's default, whatever
/// the other fields hold, and a positive number of milliseconds is passed to
/// the session, which rounds it to whole frames. The other five fields are
/// accepted and ignored.
fn endpointing(
    section: Option<&EndpointingConfig>,
    capabilities: Capabilities,
    rpc: Rpc,
) -> Result<Option<Endpointing>, FrontendError> {
    let Some(section) = section else {
        return Ok(None);
    };
    if rpc == Rpc::Recognize {
        let set = [
            section.start_history,
            section.stop_history,
            section.stop_history_eou,
        ]
        .iter()
        .any(|v| v.is_some_and(|v| v != 0))
            || [
                section.start_threshold,
                section.stop_threshold,
                section.stop_threshold_eou,
            ]
            .iter()
            .any(|v| v.is_some_and(|v| v != 0.0));
        return if set {
            Err(FrontendError::field(
                Code::UnsupportedCapability,
                "endpointing_config",
                "endpointing applies to streams only",
            ))
        } else {
            Ok(None)
        };
    }
    match section.stop_history {
        None | Some(0) => Ok(None),
        Some(stop) if stop < 0 => Err(FrontendError::field(
            Code::InvalidConfigField,
            "stop_history",
            "must be a positive whole number of milliseconds within int32",
        )),
        Some(_) if !capabilities.endpointing => Err(FrontendError::field(
            Code::UnsupportedCapability,
            "endpointing_config",
            "end-of-utterance endpointing is not supported for this model",
        )),
        Some(stop) => Ok(Some(Endpointing {
            stop_history_ms: Some(stop.unsigned_abs()),
            ..Endpointing::default()
        })),
    }
}

/// Validate one `RecognitionConfig` completely.
///
/// Zero `audio_channel_count` and `max_alternatives` are unset (1). Under
/// `ENCODING_UNSPECIFIED` a zero rate or channel count is unconstrained and a
/// non-zero one is a constraint the header must match later; under a concrete
/// encoding they are the cell itself.
pub(crate) fn recognition_config(
    config: &RecognitionConfig,
    served_model: &str,
    factory: &dyn SessionFactory,
    rpc: Rpc,
) -> Result<Validated, FrontendError> {
    let capabilities = factory.capabilities();
    let mut rejections = Vec::new();

    let rate = u32::try_from(config.sample_rate_hertz).unwrap_or(u32::MAX);
    let declared_channels = u32::try_from(config.audio_channel_count).unwrap_or(u32::MAX);
    let channels = if declared_channels == 0 {
        1
    } else {
        declared_channels
    };
    let format = match encoding_of(config) {
        None => {
            if ![0, 8_000, 16_000].contains(&rate) {
                rejections.push(
                    FrontendError::with_detail(
                        Code::UnsupportedFormat,
                        format!("no accepted cell has a sample rate of {rate} Hz"),
                    )
                    .with_fields(["sample_rate_hertz"]),
                );
            }
            if channels != 1 {
                rejections.push(
                    FrontendError::with_detail(
                        Code::UnsupportedFormat,
                        "only mono audio is accepted",
                    )
                    .with_fields(["audio_channel_count"]),
                );
            }
            Some(DeclaredFormat::Header {
                sample_rate_hz: rate,
                channels: declared_channels,
            })
        }
        Some(encoding) => {
            let encoding = encoding.as_ref().map(|e| *e).map_err(String::as_str);
            match Format::validate(encoding, rate, channels) {
                Ok(cell) => Some(DeclaredFormat::Cell(cell)),
                Err(error) => {
                    rejections.push(format_error(error));
                    None
                }
            }
        }
    };

    let locales = factory.locales();
    if !config.language_code.is_empty() && !locales.contains(&config.language_code) {
        rejections.push(
            FrontendError::with_detail(
                Code::UnknownLocale,
                format!(
                    "{:?} is not one of {}",
                    config.language_code,
                    locales.join(", ")
                ),
            )
            .with_fields(["language_code"]),
        );
    }
    if config.max_alternatives > 1 {
        rejections.push(FrontendError::field(
            Code::InvalidConfigField,
            "max_alternatives",
            "greedy decoding has one hypothesis",
        ));
    }
    let refused_when_true = [
        ("profanity_filter", config.profanity_filter),
        (
            "enable_word_time_offsets",
            config.enable_word_time_offsets && !capabilities.word_time_offsets,
        ),
        (
            "enable_separate_recognition_per_channel",
            config.enable_separate_recognition_per_channel,
        ),
    ];
    for (name, set) in refused_when_true {
        if set {
            rejections.push(FrontendError::field(
                Code::InvalidConfigField,
                name,
                "is not supported when true",
            ));
        }
    }
    if !config.model.is_empty() && config.model != served_model {
        rejections.push(FrontendError::field(
            Code::InvalidConfigField,
            "model",
            format_args!("this server serves {served_model:?}"),
        ));
    }
    if !config.speech_contexts.is_empty() {
        rejections.push(FrontendError::field(
            Code::UnsupportedCapability,
            "speech_contexts",
            "word boosting",
        ));
    }
    if config.diarization_config.is_some_and(|d| d != Default::default()) {
        rejections.push(FrontendError::field(
            Code::UnsupportedCapability,
            "diarization_config",
            "speaker diarization",
        ));
    }
    if !config.custom_configuration.is_empty() {
        rejections.push(FrontendError::field(
            Code::InvalidConfigField,
            "custom_configuration",
            "no custom configuration key is accepted",
        ));
    }
    let endpointing = endpointing(config.endpointing_config.as_ref(), capabilities, rpc)
        .unwrap_or_else(|error| {
            rejections.push(error);
            None
        });

    match format {
        Some(format) if rejections.is_empty() => Ok(Validated {
            format,
            options: OpenOptions {
                locale: if config.language_code.is_empty() {
                    factory.default_locale().to_owned()
                } else {
                    config.language_code.clone()
                },
                endpointing,
                word_time_offsets: config.enable_word_time_offsets,
                // On a stream, `enable_automatic_punctuation=false` (the
                // default) removes punctuation where the model supports it.
                strip_punctuation: rpc == Rpc::StreamingRecognize
                    && !config.enable_automatic_punctuation
                    && capabilities.strip_punctuation,
            },
        }),
        _ => Err(primary(rejections)),
    }
}

/// Resolve a parsed header against what the configuration declared.
///
/// A declared non-zero rate or channel count is a constraint the header must
/// match; the header's cell must be on the accept-matrix.
pub(crate) fn header_format(
    header: &RiffHeader,
    declared_rate: u32,
    declared_channels: u32,
) -> Result<Format, FrontendError> {
    let mut fields = Vec::new();
    let mut details = Vec::new();
    if declared_rate != 0 && header.sample_rate_hz != declared_rate {
        fields.push(FormatField::SampleRate);
        details.push(format!(
            "the header's {} Hz is not the declared {declared_rate} Hz",
            header.sample_rate_hz
        ));
    }
    if declared_channels != 0 && header.channels != declared_channels {
        fields.push(FormatField::Channels);
        details.push(format!(
            "the header's {} channels are not the declared {declared_channels}",
            header.channels
        ));
    }
    let encoding = header.encoding.as_ref().map(|e| *e).map_err(String::as_str);
    let cell = Format::validate(encoding, header.sample_rate_hz, header.channels);
    if let Err(error) = &cell {
        fields.extend(&error.fields);
        details.push(error.detail.clone());
    }
    match cell {
        Ok(cell) if fields.is_empty() => Ok(cell),
        _ => Err(format_error(FormatError {
            fields,
            detail: details.join("; "),
        })),
    }
}
