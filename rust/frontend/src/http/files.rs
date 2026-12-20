// SPDX-License-Identifier: Apache-2.0

//! The file route: `POST /plugins/riva/v1/audio/transcriptions`.
//!
//! It takes the multipart form of the host's own transcription route and
//! answers in that route's shapes, and runs the recording as one stream of
//! the session factory behind the gate `Recognize` shares.
//!
//! The steps run in a fixed order: admission, content type, body read,
//! field validation, audio decode, gate permit, transcription. Everything
//! before the permit refuses without touching the engine.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::multipart::{Multipart, MultipartError};
use axum::extract::{DefaultBodyLimit, FromRequest as _, Request, State};
use axum::http::header::{CONTENT_LENGTH, CONTENT_TYPE};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use http_body_util::Limited;
use serde_json::{Value, json};
use tokio::time::{Instant, timeout};
use uuid::Uuid;

use super::{FrontendSlot, error_response};
use crate::audio::FormatError;
use crate::config::{FrontendConfig, seconds};
use crate::error::{Code, FrontendError};
use crate::files::{self, AudioFields, Transcript, audio_seconds};
use crate::session::{OpenOptions, SessionFactory};
use crate::{Frontend, shutting_down};

const FILE: &str = "file";
const XARGS: &str = "vllm_xargs";

/// The names and aliases of the fields of the host's transcription request.
/// An explicit list, so a field the host adds is refused until it is
/// reviewed.
const TEXT_FIELDS: [&str; 26] = [
    "model",
    "language",
    "hotwords",
    "prompt",
    "response_format",
    "timestamp_granularities",
    "timestamp_granularities[]",
    "stream",
    "stream_include_usage",
    "stream_continuous_usage_stats",
    XARGS,
    "to_language",
    "use_beam_search",
    "n",
    "length_penalty",
    "include_stop_str_in_output",
    "temperature",
    "watermarking",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "frequency_penalty",
    "repetition_penalty",
    "presence_penalty",
    "max_completion_tokens",
];
const GRANULARITIES: [&str; 2] = ["timestamp_granularities", "timestamp_granularities[]"];
const BOOLEANS: [&str; 5] = [
    "stream",
    "stream_include_usage",
    "stream_continuous_usage_stats",
    "use_beam_search",
    "include_stop_str_in_output",
];
/// The sampling fields and the fields the host accepts but ignores, each
/// with the host's default. `None`: any explicit value is non-default.
const GREEDY_DEFAULTS: [(&str, Option<f64>); 11] = [
    ("temperature", Some(0.0)),
    ("top_p", Some(1.0)),
    ("top_k", Some(0.0)),
    ("min_p", Some(0.0)),
    ("frequency_penalty", Some(0.0)),
    ("presence_penalty", Some(0.0)),
    ("repetition_penalty", Some(1.0)),
    ("seed", None),
    ("watermarking", None),
    ("n", Some(1.0)),
    ("length_penalty", Some(1.0)),
];
/// The response formats the host's request type names; this route builds
/// the first three.
const RESPONSE_FORMATS: [&str; 5] = ["json", "text", "verbose_json", "srt", "vtt"];

const FIELDS: AudioFields = AudioFields {
    audio: FILE,
    header: FILE,
    format_error,
};

fn format_error(error: FormatError) -> FrontendError {
    FrontendError::with_detail(Code::UnsupportedFormat, error.detail).with_fields([FILE])
}

pub(super) fn routes() -> Router<FrontendSlot> {
    // The body is bounded by `http_multipart_envelope_max_bytes` instead.
    Router::new()
        .route("/audio/transcriptions", post(transcriptions))
        .layer(DefaultBodyLimit::disable())
}

// @spec ING-FILE-083, ING-FILE-082, ING-EP-095
async fn transcriptions(State(slot): State<FrontendSlot>, request: Request) -> Response {
    let Some(frontend) = slot.get() else {
        let refusal =
            FrontendError::with_detail(Code::ServiceUnavailable, "the frontend is not ready");
        return error_response(&refusal, None);
    };
    let _admission = match frontend.admit() {
        Ok(admission) => admission,
        Err(refusal) => return error_response(&refusal, None),
    };
    let serving = serve(frontend, request);
    match frontend.streams.track_future(serving).await {
        Ok(response) => response,
        Err((error, status)) => error_response(&error, status),
    }
}

/// A refusal and, where it is not the code's own, its HTTP status.
type Refusal = (FrontendError, Option<u16>);

async fn serve(frontend: &Frontend, request: Request) -> Result<Response, Refusal> {
    let config = &frontend.config;
    let form = match timeout(
        seconds(config.http_body_read_timeout),
        ingest(config, request),
    )
    .await
    {
        Ok(form) => form.map_err(|error| (error, None))?,
        Err(_) => {
            let late = FrontendError::with_detail(
                Code::RequestTimeout,
                "the request body was not received within http_body_read_timeout",
            );
            return Err((late, None));
        }
    };
    let asked = asked(&form.fields, &frontend.served_model, &*frontend.factory)
        .map_err(|error| (error, None))?;
    let samples = {
        // TODO: containers and codecs beyond RIFF/WAVE on the accept-matrix,
        // which the Python frontend decodes with the host's audio loader.
        let (format, payload) =
            files::strip_header(&form.file, config.max_riff_header_bytes, 0, 0, FIELDS)
                .map_err(|error| (error, None))?;
        files::decode(config, format, payload, FILE).map_err(|error| (error, None))?
    };
    drop(form);
    let options = OpenOptions {
        locale: asked.locale.clone(),
        endpointing: None,
        word_time_offsets: asked.words,
        // Punctuation follows the checkpoint on files.
        strip_punctuation: false,
    };
    let deadline = Instant::now() + config.file_execution_bound();
    let transcript = frontend
        .transcribe_file(&samples, options, Some(deadline))
        .await
        // The execution bound is the gateway's timeout, not the client's.
        .map_err(|error| {
            let status = (error.code == Code::RequestTimeout).then_some(504);
            (error, status)
        })?;
    if frontend.stopping.is_cancelled() {
        return Err((shutting_down(), None));
    }
    Ok(response(&asked, &transcript))
}

// ---------------------------------------------------------------- ingest

struct Form {
    /// The text parts, in order.
    fields: Vec<(String, String)>,
    file: Vec<u8>,
}

fn malformed(detail: impl Into<String>) -> FrontendError {
    FrontendError::with_detail(Code::MalformedRequest, detail)
}

fn too_large(detail: String) -> FrontendError {
    FrontendError::with_detail(Code::RequestTooLarge, detail)
}

/// Read the multipart body within the route's byte bounds.
// TODO: bounds on the boundary token and on one part's headers.
async fn ingest(config: &FrontendConfig, request: Request) -> Result<Form, FrontendError> {
    let envelope = config.http_multipart_envelope_max_bytes;
    let body_too_large = || too_large(format!("the request body is above {envelope} bytes"));
    let headers = request.headers();
    let mut types = headers.get_all(CONTENT_TYPE).iter();
    let (Some(content_type), None) = (types.next(), types.next()) else {
        return Err(malformed(
            "the request needs one multipart/form-data Content-Type",
        ));
    };
    if content_type.len() > config.http_content_type_max_bytes {
        return Err(too_large(format!(
            "the Content-Type is above {} bytes",
            config.http_content_type_max_bytes
        )));
    }
    let mut lengths = headers.get_all(CONTENT_LENGTH).iter();
    if let Some(length) = lengths.next() {
        if lengths.any(|other| other != length) {
            return Err(malformed("conflicting Content-Length headers"));
        }
        let digits = length
            .to_str()
            .ok()
            .filter(|text| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit()));
        let Some(digits) = digits else {
            return Err(malformed("invalid Content-Length"));
        };
        if digits.parse::<usize>().is_ok_and(|length| length <= envelope) {
        } else {
            return Err(body_too_large());
        }
    }
    let part_error = |error: MultipartError| {
        if error.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
            body_too_large()
        } else {
            malformed(format!("malformed multipart body: {}", error.body_text()))
        }
    };
    let request = request.map(|body| Body::new(Limited::new(body, envelope)));
    let mut multipart = Multipart::from_request(request, &())
        .await
        .map_err(|rejection| malformed(rejection.body_text()))?;
    let mut form = Form {
        fields: Vec::new(),
        file: Vec::new(),
    };
    let (mut parts, mut has_file) = (0, false);
    while let Some(mut part) = multipart.next_field().await.map_err(part_error)? {
        parts += 1;
        if parts > config.http_multipart_max_parts {
            return Err(too_large(format!(
                "the request has more than {} parts",
                config.http_multipart_max_parts
            )));
        }
        let name = part.name().unwrap_or_default().to_owned();
        let is_file = name == FILE;
        let limit = if is_file {
            config.unary_max_encoded_audio_bytes
        } else {
            config.http_text_field_max_bytes
        };
        let mut value = Vec::new();
        while let Some(chunk) = part.chunk().await.map_err(part_error)? {
            if value.len() + chunk.len() > limit {
                let what = if is_file {
                    "the file part".to_owned()
                } else {
                    format!("the text part {name:?}")
                };
                return Err(too_large(format!("{what} is above {limit} bytes")).with_fields([name]));
            }
            value.extend_from_slice(&chunk);
        }
        if !is_file {
            let Ok(text) = String::from_utf8(value) else {
                return Err(
                    malformed(format!("the text part {name:?} is not UTF-8")).with_fields([name])
                );
            };
            form.fields.push((name, text));
        } else if std::mem::replace(&mut has_file, true) {
            return Err(malformed("the field \"file\" is repeated").with_fields([FILE]));
        } else {
            form.file = value;
        }
    }
    if !has_file {
        return Err(malformed("the request has no file part").with_fields([FILE]));
    }
    Ok(form)
}

// ------------------------------------------------------------ the request

/// What a request asks of the route.
#[derive(Debug, PartialEq)]
struct Asked {
    locale: String,
    language: String,
    response_format: String,
    words: bool,
    stream: bool,
    include_usage: bool,
    continuous_usage: bool,
    model: String,
}

fn refusal(name: &str, detail: impl Into<String>) -> FrontendError {
    FrontendError::with_detail(Code::InvalidConfigField, detail).with_fields([name.to_owned()])
}

/// A locale's language, or `None` when it has none.
///
/// The language is the lowercase letters before the first `-` or uppercase
/// letter, when there are two or three of them: `en-US` and `enGB` are
/// `en`, `haw-US` is `haw`; `auto` has none.
// @spec ING-FILE-013
fn locale_language(locale: &str) -> Option<&str> {
    let end = locale
        .find(|c: char| c == '-' || c.is_ascii_uppercase())
        .unwrap_or(locale.len());
    let prefix = &locale[..end];
    let lowercase = prefix.bytes().all(|byte| byte.is_ascii_lowercase());
    ((2..=3).contains(&prefix.len()) && lowercase).then_some(prefix)
}

/// The served locale a `language` names when no locale is given: the
/// default locale when it has that language, else the one served locale
/// with it.
fn locale_for<'a>(language: &str, factory: &'a dyn SessionFactory) -> Option<&'a str> {
    let default = factory.default_locale();
    if locale_language(default) == Some(language) {
        return Some(default);
    }
    let mut matches = (factory.locales().iter())
        .map(String::as_str)
        .filter(|locale| locale_language(locale) == Some(language));
    match (matches.next(), matches.next()) {
        (Some(only), None) => Some(only),
        _ => None,
    }
}

fn boolean(name: &str, value: &str) -> Result<bool, FrontendError> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" => Ok(true),
        "false" | "0" | "off" | "no" => Ok(false),
        _ => Err(refusal(name, format!("{name} must be a boolean"))),
    }
}

/// Check a request's text parts, in the order the Python route does: the
/// field names, each value's type, `vllm_xargs`, what greedy decoding of one
/// stream cannot honour, then what this model's sessions serve.
///
/// An omitted field and an explicit value equal to the host's default are
/// accepted; an explicit non-default value of a field the route cannot
/// honour is refused.
// @spec ING-FILE-010, ING-FILE-020, ING-FILE-021, ING-FILE-022, ING-FILE-024
// @spec ING-FILE-093
fn asked(
    parts: &[(String, String)],
    served_model: &str,
    factory: &dyn SessionFactory,
) -> Result<Asked, FrontendError> {
    let mut fields: BTreeMap<&str, &str> = BTreeMap::new();
    let mut granularities: Vec<&str> = Vec::new();
    for (name, value) in parts {
        let name = name.as_str();
        if !TEXT_FIELDS.contains(&name) {
            return Err(refusal(
                name,
                format!("{name:?} is not a field of the transcription request"),
            ));
        }
        if GRANULARITIES.contains(&name) {
            granularities.push(value);
        } else if fields.insert(name, value).is_some() {
            return Err(
                malformed(format!("the field {name:?} is repeated")).with_fields([name.to_owned()])
            );
        }
    }
    let get = |name: &str| fields.get(name).copied();
    let set = |name: &str| get(name).filter(|value| !value.is_empty());
    let flag = |name: &'static str| get(name).map_or(Ok(false), |value| boolean(name, value));

    for name in BOOLEANS {
        flag(name)?;
    }
    let mut numbers: BTreeMap<&str, f64> = BTreeMap::new();
    for (name, _) in GREEDY_DEFAULTS {
        if let Some(value) = get(name) {
            let number = value.parse::<f64>().ok().or_else(|| {
                // `watermarking` is the one boolean among them.
                boolean(name, value).ok().map(|set| f64::from(u8::from(set)))
            });
            let Some(number) = number else {
                return Err(refusal(name, format!("{name} must be a number")));
            };
            numbers.insert(name, number);
        }
    }
    let response_format = get("response_format").unwrap_or("json");
    if !RESPONSE_FORMATS.contains(&response_format) {
        return Err(refusal(
            "response_format",
            format!(
                "response_format must be one of {}",
                RESPONSE_FORMATS.join(", ")
            ),
        ));
    }
    if granularities.iter().any(|value| !["word", "segment"].contains(value)) {
        return Err(refusal(
            "timestamp_granularities",
            "timestamp_granularities accepts word and segment",
        ));
    }
    let xargs = match get(XARGS) {
        None => None,
        Some(text) => match serde_json::from_str(text) {
            Ok(Value::Object(xargs)) => Some(xargs),
            Ok(Value::Null) => None,
            _ => return Err(refusal(XARGS, "vllm_xargs must be a JSON object")),
        },
    };

    let mut named: Option<&str> = None;
    if let Some(xargs) = &xargs {
        if xargs.len() != 1 || !xargs.contains_key("locale") {
            return Err(refusal(XARGS, "vllm_xargs accepts only the key 'locale'"));
        }
        let locale = xargs["locale"].as_str();
        named = locale.filter(|locale| factory.locales().iter().any(|served| served == locale));
        if named.is_none() {
            return Err(FrontendError::with_detail(
                Code::UnknownLocale,
                format!("locale {} is not served", xargs["locale"]),
            )
            .with_fields([XARGS]));
        }
    }

    if flag("use_beam_search")? {
        return Err(refusal(
            "use_beam_search",
            "beam search is not supported for complete files",
        ));
    }
    if get("max_completion_tokens").is_some() {
        return Err(refusal(
            "max_completion_tokens",
            "a completion limit is not supported for complete files",
        ));
    }
    let greedy = |name: &str| format!("{name} must keep its default; the model decodes greedily");
    for (name, default) in GREEDY_DEFAULTS {
        if numbers.get(name).is_some_and(|value| Some(*value) != default) {
            return Err(refusal(name, greedy(name)));
        }
    }
    if flag("include_stop_str_in_output")? {
        let name = "include_stop_str_in_output";
        return Err(refusal(name, greedy(name)));
    }

    let model = set("model");
    if let Some(model) = model.filter(|model| *model != served_model) {
        return Err(refusal(
            "model",
            format!("the model {model:?} is not served"),
        ));
    }
    let language = set("language");
    let from_language = named.is_none();
    if let (None, Some(language)) = (named, language) {
        named = locale_for(language, factory);
    }
    let locale = named.unwrap_or(factory.default_locale());
    if locale.is_empty() {
        return Err(refusal(
            XARGS,
            "no locale was named and the model has no default",
        ));
    }
    let spoken = locale_language(locale).unwrap_or_default();
    if let Some(language) = language.filter(|language| *language != spoken) {
        let mut detail = format!("language {language:?} does not match the locale {locale:?}");
        if from_language {
            detail += "; set vllm_xargs.locale to choose a served locale";
        }
        return Err(refusal("language", detail));
    }
    for name in ["prompt", "hotwords", "to_language"] {
        if set(name).is_some() {
            return Err(refusal(
                name,
                format!("{name} is not supported for this model"),
            ));
        }
    }
    if ["srt", "vtt"].contains(&response_format) {
        return Err(refusal(
            "response_format",
            format!("response_format {response_format:?} is not supported for this model"),
        ));
    }
    let words = granularities.contains(&"word");
    if !granularities.is_empty() && response_format != "verbose_json" {
        return Err(refusal(
            "timestamp_granularities",
            "timestamp_granularities needs response_format verbose_json",
        ));
    }
    if words && !factory.capabilities().word_time_offsets {
        return Err(refusal(
            "timestamp_granularities",
            "word timestamps are not supported for this model",
        ));
    }
    let stream = flag("stream")?;
    if stream && response_format == "verbose_json" {
        return Err(refusal(
            "stream",
            "verbose_json format doesn't support streaming",
        ));
    }
    let include_usage = flag("stream_include_usage")?;
    Ok(Asked {
        locale: locale.to_owned(),
        language: spoken.to_owned(),
        response_format: response_format.to_owned(),
        words,
        stream,
        include_usage,
        continuous_usage: include_usage && flag("stream_continuous_usage_stats")?,
        model: model.unwrap_or(served_model).to_owned(),
    })
}

// ----------------------------------------------------------- the response

/// The length of `text` over the length of its zlib compression, as the
/// host's verbose segments report it.
fn compression_ratio(text: &str) -> f64 {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    let compressed = encoder
        .write_all(text.as_bytes())
        .and_then(|()| encoder.finish())
        .expect("writing to memory does not fail");
    text.len() as f64 / compressed.len() as f64
}

/// One verbose segment per final, in the host's segment shape.
///
/// A segment runs from the previous final's end to its own; `seek` is its
/// start in whole seconds, as the host's own segments count it. The fields
/// with no source on this path carry fixed values: `avg_logprob` 0.0,
/// `temperature` 0.0 (the request is held at that default), `tokens` empty
/// (the finals carry no token IDs) and `no_speech_prob` `null`.
fn segments(transcript: &Transcript) -> Vec<Value> {
    let mut start = 0.0;
    (transcript.finals.iter().enumerate())
        .map(|(id, report)| {
            let end = audio_seconds(report.processed_samples as usize);
            let segment = json!({
                "id": id,
                "seek": start as u64,
                "start": start,
                "end": end,
                "text": report.text,
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": compression_ratio(&report.text),
                "no_speech_prob": null,
            });
            start = end;
            segment
        })
        .collect()
}

/// The route's response for a transcript, in the host's shapes.
///
/// `json` and `text` answer the `{"text", "usage"}` object; `verbose_json`
/// answers the verbose object with one segment per final and, when asked,
/// the words; `stream=true` answers one event with the whole text, then
/// usage when asked, then `[DONE]`. Token counts are not computed on this
/// path: usage reports them as 0.
// @spec ING-FILE-095
fn response(asked: &Asked, transcript: &Transcript) -> Response {
    let text = transcript.text();
    if asked.stream {
        return event_stream(asked, &text);
    }
    if asked.response_format != "verbose_json" {
        let usage = json!({"type": "duration", "seconds": transcript.seconds().ceil() as u64});
        return axum::Json(json!({"text": text, "usage": usage})).into_response();
    }
    let words = asked.words.then(|| {
        let words = transcript.finals.iter().flat_map(|report| report.words.iter().flatten());
        words
            .map(|word| {
                json!({
                    "word": word.word,
                    "start": f64::from(word.start_ms) / 1000.0,
                    "end": f64::from(word.end_ms) / 1000.0,
                })
            })
            .collect::<Vec<_>>()
    });
    axum::Json(json!({
        "duration": transcript.seconds(),
        "language": asked.language,
        "text": text,
        "segments": segments(transcript),
        "words": words,
    }))
    .into_response()
}

fn event_stream(asked: &Asked, text: &str) -> Response {
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |since| since.as_secs());
    let base = json!({
        "id": format!("trsc-{}", Uuid::new_v4().simple()),
        "object": "transcription.chunk",
        "created": created,
        "model": asked.model,
    });
    let usage = json!({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0});
    let mut chunk = base.clone();
    chunk["choices"] =
        json!([{"delta": {"content": text}, "finish_reason": "stop", "stop_reason": null}]);
    if asked.continuous_usage {
        chunk["usage"] = usage.clone();
    }
    let mut body = format!("data: {chunk}\n\n");
    if asked.include_usage {
        let mut last = base;
        last["choices"] = json!([]);
        last["usage"] = usage;
        body += &format!("data: {last}\n\n");
    }
    body += "data: [DONE]\n\n";
    ([(CONTENT_TYPE, "text/event-stream")], body).into_response()
}
