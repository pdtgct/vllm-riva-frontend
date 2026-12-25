// SPDX-License-Identifier: Apache-2.0

//! The session object of `transcription_session.update`: its structure, its
//! field-by-field disposition and the settings a later update is compared by.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde_json::{Map, Value, json};

use crate::audio::{Encoding, Format, FormatError, FormatField};
use crate::error::{Code, FrontendError};
use crate::session::SessionFactory;

/// The stock file-mode client's declaration of raw container bytes.
pub(super) const DEFERRED: &str = "none";

const ECHO_KEYS: [&str; 4] = ["id", "object", "client_secret", "provenance"];
const SECTIONS: [(&str, &[&str]); 6] = [
    ("input_audio_params", &["sample_rate_hz", "num_channels"]),
    (
        "input_audio_transcription",
        &["language", "model", "prompt"],
    ),
    (
        "recognition_config",
        &[
            "max_alternatives",
            "enable_automatic_punctuation",
            "enable_verbatim_transcripts",
            "enable_word_time_offsets",
            "enable_profanity_filter",
        ],
    ),
    (
        "speaker_diarization",
        &["enable_speaker_diarization", "max_speaker_count"],
    ),
    (
        "word_boosting",
        &["enable_word_boosting", "word_boosting_list"],
    ),
    (
        "endpointing_config",
        &[
            "start_history",
            "start_threshold",
            "stop_history",
            "stop_threshold",
            "stop_history_eou",
            "stop_threshold_eou",
        ],
    ),
];
const TOP_LEVEL: [&str; 3] = ["modalities", "input_audio_format", "custom_configuration"];
const CAPABILITY_SECTIONS: [&str; 2] = ["speaker_diarization", "word_boosting"];

/// The proto carries `stop_history` as an `int32`.
const INT32_MAX: f64 = 2_147_483_647.0;

static EMPTY: LazyLock<Map<String, Value>> = LazyLock::new(Map::new);

fn is_int(value: &Value) -> bool {
    value.is_i64() || value.is_u64()
}

/// Whether a JSON value is set, as the reference client's language reads it:
/// `null`, `false`, zero and the empty string, array and object are not.
fn is_set(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(set) => *set,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

fn field_set(section: &Map<String, Value>, key: &str) -> bool {
    section.get(key).is_some_and(is_set)
}

/// Whether a known field inside a section has its JSON type.
fn has_field_type(key: &str, value: &Value) -> bool {
    match key {
        "sample_rate_hz" | "num_channels" | "max_alternatives" | "max_speaker_count" => {
            is_int(value)
        }
        "language" | "model" | "prompt" => value.is_string(),
        "word_boosting_list" => value.is_array(),
        // Endpointing values of any JSON type pass here: the five ignored
        // fields are ignored whatever their value, and `stop_history` is
        // dispositioned as a configuration field.
        "start_history" | "start_threshold" | "stop_history" | "stop_threshold"
        | "stop_history_eou" | "stop_threshold_eou" => true,
        _ => value.is_boolean(),
    }
}

/// Known session fields whose JSON type is wrong (`invalid_event`).
pub(super) fn structure_errors(session: &Map<String, Value>) -> Vec<String> {
    let mut wrong: Vec<String> = Vec::new();
    let mut add = |name: &str| {
        if !wrong.iter().any(|seen| seen == name) {
            wrong.push(name.to_owned());
        }
    };
    let strings =
        |value: &Value| value.as_array().is_some_and(|items| items.iter().all(Value::is_string));
    if !session.get("modalities").is_none_or(strings) {
        add("modalities");
    }
    if !session.get("input_audio_format").is_none_or(Value::is_string) {
        add("input_audio_format");
    }
    if !session.get("custom_configuration").is_none_or(Value::is_object) {
        add("custom_configuration");
    }
    for (name, known) in SECTIONS {
        match session.get(name) {
            None => {}
            Some(Value::Object(section)) => {
                for (key, item) in section {
                    if known.contains(&key.as_str()) && !has_field_type(key, item) {
                        add(key);
                    }
                }
            }
            Some(_) => add(name),
        }
    }
    wrong
}

pub(super) fn section<'a>(session: &'a Map<String, Value>, name: &str) -> &'a Map<String, Value> {
    session.get(name).and_then(Value::as_object).unwrap_or(&*EMPTY)
}

fn rejection(code: Code, field: &str, detail: impl Into<String>) -> FrontendError {
    FrontendError::with_detail(code, detail).with_fields([field.to_owned()])
}

/// The `stop_history` of one `endpointing_config`, in milliseconds.
///
/// Only `stop_history` acts: zero or absent is the model's default, whatever
/// the other five fields hold; a positive whole number of milliseconds
/// within the protocol's `int32` range is passed to the session; any other
/// value is `invalid_config_field`.
// @spec ING-EOU-008, ING-NIMWS-022
pub(super) fn stop_history(section: &Map<String, Value>) -> Result<Option<u32>, FrontendError> {
    let Some(stop) = section.get("stop_history") else {
        return Ok(None);
    };
    match stop.as_f64() {
        Some(0.0) => Ok(None),
        Some(number) if number > 0.0 && number <= INT32_MAX && number.fract() == 0.0 => {
            Ok(Some(number as u32))
        }
        _ => Err(FrontendError::field(
            Code::InvalidConfigField,
            "stop_history",
            "must be a positive whole number of milliseconds within int32",
        )),
    }
}

/// The end-of-utterance setting, comparable across updates and echoed.
///
/// Only a non-zero `stop_history` counts. The other five fields are accepted
/// and ignored whatever their value, so they are neither echoed nor
/// compared.
pub(super) fn endpointing_echo(section: &Map<String, Value>) -> Map<String, Value> {
    let mut echo = Map::new();
    if let Some(stop) = section.get("stop_history").filter(|stop| is_set(stop)) {
        // A well-formed value is a whole number of milliseconds; echo it as
        // one, so `800.0` is echoed as the `800` that was opened.
        let whole = stop.as_f64().filter(|n| stop.is_f64() && n.fract() == 0.0);
        let value = whole.map_or_else(|| stop.clone(), |n| json!(n as i64));
        echo.insert("stop_history".to_owned(), value);
    }
    echo
}

/// The Realtime name of a neutral format field.
fn realtime_field(field: FormatField) -> &'static str {
    match field {
        FormatField::Encoding => "input_audio_format",
        FormatField::SampleRate => "sample_rate_hz",
        FormatField::Channels => "num_channels",
    }
}

pub(super) fn format_error(error: FormatError) -> FrontendError {
    let mut fields: Vec<&'static str> = Vec::new();
    for field in error.fields.into_iter().map(realtime_field) {
        if !fields.contains(&field) {
            fields.push(field);
        }
    }
    FrontendError::with_detail(Code::UnsupportedFormat, error.detail).with_fields(fields)
}

/// What a session object declares of its audio: the format's name, the rate
/// and the channel count, each with the bootstrap's default.
pub(super) fn declared_format(session: &Map<String, Value>) -> (&str, u32, u32) {
    let params = section(session, "input_audio_params");
    let number = |key: &str, default: u32| match params.get(key) {
        None => default,
        Some(value) => value.as_u64().and_then(|n| u32::try_from(n).ok()).unwrap_or(u32::MAX),
    };
    (
        session.get("input_audio_format").and_then(Value::as_str).unwrap_or("pcm16"),
        number("sample_rate_hz", 16_000),
        number("num_channels", 1),
    )
}

/// The accepted cell a Realtime format name and rate declare.
pub(super) fn cell(name: &str, rate: u32, channels: u32) -> Result<Format, FormatError> {
    let encoding = match name {
        "pcm16" => Ok(Encoding::LinearPcm),
        "g711_ulaw" => Ok(Encoding::Mulaw),
        "g711_alaw" => Ok(Encoding::Alaw),
        other => Err(other),
    };
    Format::validate(encoding, rate, if channels == 0 { 1 } else { channels })
}

/// The joint format check of `input_audio_format` and its params.
fn format_rejections(session: &Map<String, Value>) -> Vec<FrontendError> {
    let (name, rate, channels) = declared_format(session);
    if name != DEFERRED {
        return cell(name, rate, channels).err().map(format_error).into_iter().collect();
    }
    let mut found = Vec::new();
    if ![0, 8_000, 16_000].contains(&rate) {
        found.push(rejection(
            Code::UnsupportedFormat,
            "sample_rate_hz",
            format!("no accepted cell has a sample rate of {rate} Hz"),
        ));
    }
    if ![0, 1].contains(&channels) {
        found.push(rejection(
            Code::UnsupportedFormat,
            "num_channels",
            "only mono audio is accepted",
        ));
    }
    found
}

/// Whether a capability section is non-default.
fn section_set(name: &str, section: &Map<String, Value>) -> bool {
    if name == "speaker_diarization" {
        field_set(section, "enable_speaker_diarization") || field_set(section, "max_speaker_count")
    } else {
        field_set(section, "enable_word_boosting") || field_set(section, "word_boosting_list")
    }
}

/// Every rejection of one session object, each naming the dialect field.
///
/// An unknown key is `invalid_config_field` on any update, and a named
/// locale and the syntax of `stop_history` are checked on any update. The
/// first update also dispositions the format, `model`, `prompt`,
/// `modalities` and every section field for field like the gRPC table; later
/// updates leave changed fields to [`settings`] (`config_change_rejected`).
/// `id`, `object`, `client_secret` and `provenance` are echo keys.
// @spec ING-NIMWS-007, ING-NIMWS-009, ING-NIMWS-013, ING-NIMWS-014
// @spec ING-NIMWS-022, ING-EP-026
pub(super) fn validate(
    update: &Map<String, Value>,
    served_model: &str,
    factory: &dyn SessionFactory,
    first: bool,
) -> Vec<FrontendError> {
    let capabilities = factory.capabilities();
    let mut found = Vec::new();
    for key in update.keys() {
        let known = TOP_LEVEL.contains(&key.as_str())
            || ECHO_KEYS.contains(&key.as_str())
            || SECTIONS.iter().any(|(name, _)| name == key);
        if !known {
            found.push(rejection(
                Code::InvalidConfigField,
                key,
                format!("{key} is not a session field"),
            ));
        }
    }
    for (name, known) in SECTIONS {
        for key in section(update, name).keys() {
            if !known.contains(&key.as_str()) {
                found.push(rejection(
                    Code::InvalidConfigField,
                    key,
                    format!("{key} is not a field of {name}"),
                ));
            }
        }
    }
    let transcription = section(update, "input_audio_transcription");
    let text = |key: &str| transcription.get(key).and_then(Value::as_str).unwrap_or("");
    let language = text("language");
    let locales = factory.locales();
    if !language.is_empty() && !locales.iter().any(|served| served == language) {
        found.push(rejection(
            Code::UnknownLocale,
            "language",
            format!("{language:?} is not one of {}", locales.join(", ")),
        ));
    }
    let endpointing = section(update, "endpointing_config");
    let stop = stop_history(endpointing);
    if !first {
        // The syntax rule holds on every update; a well-formed change is
        // left to `config_change_rejected`.
        found.extend(stop.err());
        return found;
    }
    found.extend(format_rejections(update));
    if update
        .get("modalities")
        .is_some_and(|modalities| *modalities != json!(["text"]))
    {
        found.push(rejection(
            Code::InvalidConfigField,
            "modalities",
            "only [\"text\"] is served",
        ));
    }
    let model = text("model");
    if !model.is_empty() && model != served_model {
        found.push(rejection(
            Code::InvalidConfigField,
            "model",
            format!("this server serves {served_model:?}"),
        ));
    }
    if !text("prompt").is_empty() {
        found.push(rejection(
            Code::InvalidConfigField,
            "prompt",
            "a prompt is not supported",
        ));
    }
    let recognition = section(update, "recognition_config");
    if recognition
        .get("max_alternatives")
        .and_then(Value::as_i64)
        .is_some_and(|n| n > 1)
    {
        found.push(rejection(
            Code::InvalidConfigField,
            "max_alternatives",
            "greedy decoding has one hypothesis",
        ));
    }
    let refused_when_true = [
        ("enable_profanity_filter", true),
        ("enable_word_time_offsets", !capabilities.word_time_offsets),
    ];
    for (key, refused) in refused_when_true {
        if refused && recognition.get(key) == Some(&Value::Bool(true)) {
            found.push(rejection(
                Code::InvalidConfigField,
                key,
                format!("{key} is not supported"),
            ));
        }
    }
    for name in CAPABILITY_SECTIONS {
        if section_set(name, section(update, name)) {
            found.push(rejection(
                Code::UnsupportedCapability,
                name,
                format!("{} is not available", name.replace('_', " ")),
            ));
        }
    }
    match stop {
        Err(error) => found.push(error),
        Ok(Some(_)) if !capabilities.endpointing => found.push(FrontendError::field(
            Code::UnsupportedCapability,
            "endpointing_config",
            "end-of-utterance endpointing is not supported for this model",
        )),
        Ok(_) => {}
    }
    if update.get("custom_configuration").is_some_and(is_set) {
        found.push(rejection(
            Code::InvalidConfigField,
            "custom_configuration",
            "no custom configuration key is accepted",
        ));
    }
    found
}

/// The comparable value of every non-locale field present in `session`.
///
/// A later update is compared field by field with the configured session; a
/// field absent from the update is unchanged.
pub(super) fn settings(
    session: &Map<String, Value>,
    served_model: &str,
) -> BTreeMap<&'static str, Value> {
    let mut values = BTreeMap::new();
    if let Some(modalities) = session.get("modalities") {
        let listed = if modalities.is_null() {
            json!([])
        } else {
            modalities.clone()
        };
        values.insert("modalities", listed);
    }
    if let Some(format) = session.get("input_audio_format") {
        values.insert("input_audio_format", format.clone());
    }
    let params = section(session, "input_audio_params");
    for key in ["sample_rate_hz", "num_channels"] {
        if let Some(value) = params.get(key) {
            values.insert(key, value.clone());
        }
    }
    let transcription = section(session, "input_audio_transcription");
    if let Some(model) = transcription.get("model") {
        let model = if is_set(model) {
            model.clone()
        } else {
            json!(served_model)
        };
        values.insert("model", model);
    }
    if let Some(prompt) = transcription.get("prompt") {
        values.insert("prompt", prompt.clone());
    }
    let recognition = section(session, "recognition_config");
    for key in SECTIONS[2].1 {
        if let Some(value) = recognition.get(*key) {
            let unset_alternatives = *key == "max_alternatives" && !is_set(value);
            values.insert(
                key,
                if unset_alternatives {
                    json!(1)
                } else {
                    value.clone()
                },
            );
        }
    }
    for name in CAPABILITY_SECTIONS {
        if session.contains_key(name) {
            values.insert(name, json!(section_set(name, section(session, name))));
        }
    }
    let endpointing = section(session, "endpointing_config");
    if endpointing.contains_key("stop_history") {
        // Only `stop_history` is configuration; a section that holds only
        // ignored fields leaves it unchanged.
        values.insert(
            "endpointing_config",
            Value::Object(endpointing_echo(endpointing)),
        );
    }
    if let Some(custom) = session.get("custom_configuration") {
        values.insert("custom_configuration", json!(is_set(custom)));
    }
    values
}

/// The settings of a session that sets nothing.
pub(super) fn default_settings(served_model: &str) -> BTreeMap<&'static str, Value> {
    let defaults = json!({
        "modalities": ["text"],
        "input_audio_format": "pcm16",
        "input_audio_params": {"sample_rate_hz": 16_000, "num_channels": 1},
        "input_audio_transcription": {"model": "", "prompt": ""},
        "recognition_config": {
            "max_alternatives": 1,
            "enable_automatic_punctuation": false,
            "enable_verbatim_transcripts": false,
            "enable_word_time_offsets": false,
            "enable_profanity_filter": false,
        },
        "speaker_diarization": {},
        "word_boosting": {},
        "endpointing_config": {"stop_history": 0},
        "custom_configuration": {},
    });
    settings(
        defaults.as_object().expect("an object literal"),
        served_model,
    )
}

/// The default transcription-session object of the public reference.
///
/// The stock client posts `{}` to the bootstrap route and echoes this back
/// as its first update.
// @spec ING-NIMWS-025, ING-NIMWS-013, ING-NIMWS-020
pub(super) fn bootstrap_session(id: String, model: &str, locale: &str) -> Value {
    json!({
        "id": id,
        "object": "realtime.transcription_session",
        "modalities": ["text"],
        "input_audio_format": "pcm16",
        "input_audio_params": {"sample_rate_hz": 16_000, "num_channels": 1},
        "input_audio_transcription": {"model": model, "language": locale},
        "recognition_config": {"max_alternatives": 1},
        "speaker_diarization": {"enable_speaker_diarization": false},
        "word_boosting": {"enable_word_boosting": false, "word_boosting_list": []},
        "endpointing_config": {},
        "client_secret": null,
    })
}
