// SPDX-License-Identifier: Apache-2.0

//! The file route, as a host's router serves it.

mod support;

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::Request;
use http_body_util::BodyExt as _;
use serde_json::Value;
use tower::ServiceExt as _;
use vllm_riva_frontend::http::{FrontendSlot, router};
use vllm_riva_frontend::session::Capabilities;
use vllm_riva_frontend::{Frontend, FrontendConfig};

use crate::support::{Scripted, ScriptedFactory, wav};

const ROUTE: &str = "/plugins/riva/v1/audio/transcriptions";
const BOUNDARY: &str = "boundary";

fn serving(config: FrontendConfig, model: Scripted) -> (FrontendSlot, Arc<Scripted>) {
    let model = Arc::new(model);
    let slot = FrontendSlot::default();
    slot.set(Frontend::new(
        config,
        "parakeet",
        Arc::new(ScriptedFactory(Arc::clone(&model))),
    ));
    (slot, model)
}

/// A multipart body of text parts and, unless `file` is empty, a file part.
fn form(fields: &[(&str, &str)], file: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend(
            format!(
                "--{BOUNDARY}\r\ncontent-disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .bytes(),
        );
    }
    if !file.is_empty() {
        body.extend(
            format!(
                "--{BOUNDARY}\r\ncontent-disposition: form-data; name=\"file\"; \
                 filename=\"a.wav\"\r\n\r\n"
            )
            .bytes(),
        );
        body.extend(file);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{BOUNDARY}--\r\n").bytes());
    body
}

/// The status and body of one request.
async fn send(slot: &FrontendSlot, content_type: Option<&str>, body: Vec<u8>) -> (u16, String) {
    let mut request = Request::post(ROUTE);
    if let Some(content_type) = content_type {
        request = request.header("content-type", content_type);
    }
    let request = request.body(Body::from(body)).unwrap();
    let response = router(slot.clone(), Arc::new(|_| true)).oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8_lossy(&body).into_owned())
}

async fn post(slot: &FrontendSlot, fields: &[(&str, &str)], file: &[u8]) -> (u16, String) {
    let content_type = format!("multipart/form-data; boundary={BOUNDARY}");
    send(slot, Some(&content_type), form(fields, file)).await
}

/// A refusal as its status, the field it names and its message.
fn refusal((status, body): (u16, String)) -> String {
    let body: Value = serde_json::from_str(&body).unwrap_or(Value::String(body));
    let error = &body["error"];
    assert_eq!(error["code"], status, "{body}");
    format!(
        "{status} {} [{}] {}",
        error["type"].as_str().unwrap_or_default(),
        error["param"].as_str().unwrap_or_default(),
        error["message"].as_str().unwrap_or_default()
    )
}

/// Two seconds of 16 kHz PCM16 silence in a RIFF/WAVE file.
fn two_seconds() -> Vec<u8> {
    wav(1, 16_000, 16, &[0; 64_000])
}

#[tokio::test]
async fn a_file_is_answered_in_each_response_format() {
    let (slot, model) = serving(FrontendConfig::default(), Scripted::new());
    let file = two_seconds();
    let mut answers = Vec::new();
    for fields in [
        &[][..],
        &[
            ("response_format", "text"),
            ("model", "parakeet"),
            ("language", "en"),
        ],
        &[
            ("response_format", "verbose_json"),
            ("vllm_xargs", r#"{"locale": "de-DE"}"#),
        ],
        // Explicit values equal to the host's defaults are accepted.
        &[
            ("temperature", "0.0"),
            ("top_p", "1"),
            ("n", "1"),
            ("use_beam_search", "false"),
        ],
    ] {
        answers.push(post(&slot, fields, &file).await);
    }
    expect_test::expect![[r#"
        [
            (
                200,
                "{\"text\":\"one one\",\"usage\":{\"seconds\":2,\"type\":\"duration\"}}",
            ),
            (
                200,
                "{\"text\":\"one one\",\"usage\":{\"seconds\":2,\"type\":\"duration\"}}",
            ),
            (
                200,
                "{\"duration\":2.0,\"language\":\"de\",\"segments\":[{\"avg_logprob\":0.0,\"compression_ratio\":0.4666666666666667,\"end\":2.0,\"id\":0,\"no_speech_prob\":null,\"seek\":0,\"start\":0.0,\"temperature\":0.0,\"text\":\"one one\",\"tokens\":[]}],\"text\":\"one one\",\"words\":null}",
            ),
            (
                200,
                "{\"text\":\"one one\",\"usage\":{\"seconds\":2,\"type\":\"duration\"}}",
            ),
        ]
    "#]].assert_debug_eq(&answers);

    let (status, events) = post(
        &slot,
        &[("stream", "true"), ("stream_include_usage", "true")],
        &file,
    )
    .await;
    let events: Vec<_> = events
        .split("\n\n")
        .filter(|event| !event.is_empty())
        .map(
            |event| match serde_json::from_str::<Value>(&event["data: ".len()..]) {
                Ok(mut chunk) => {
                    assert!(chunk["id"].as_str().unwrap().starts_with("trsc-"));
                    chunk["id"] = "<id>".into();
                    chunk["created"] = 0.into();
                    chunk.to_string()
                }
                Err(_) => event.to_owned(),
            },
        )
        .collect();
    expect_test::expect![[r#"
        (
            200,
            [
                "{\"choices\":[{\"delta\":{\"content\":\"one one\"},\"finish_reason\":\"stop\",\"stop_reason\":null}],\"created\":0,\"id\":\"<id>\",\"model\":\"parakeet\",\"object\":\"transcription.chunk\"}",
                "{\"choices\":[],\"created\":0,\"id\":\"<id>\",\"model\":\"parakeet\",\"object\":\"transcription.chunk\",\"usage\":{\"completion_tokens\":0,\"prompt_tokens\":0,\"total_tokens\":0}}",
                "data: [DONE]",
            ],
        )
    "#]].assert_debug_eq(&(status, events));

    let records = model.records();
    let locales: Vec<_> = records.iter().map(|record| record.options.locale.as_str()).collect();
    assert_eq!(locales, ["en-US", "en-US", "de-DE", "en-US", "en-US"]);
    assert!(records.iter().all(|record| record.samples == 32_000));
}

#[tokio::test]
async fn a_request_the_route_cannot_honour_is_refused_before_the_engine() {
    let (slot, model) = serving(
        FrontendConfig {
            http_text_field_max_bytes: 64,
            http_multipart_max_parts: 4,
            http_multipart_envelope_max_bytes: 200_000,
            unary_max_decoded_duration_seconds: 3.0,
            ..FrontendConfig::default()
        },
        Scripted::new(),
    );
    let file = two_seconds();
    let mut refusals = Vec::new();
    for fields in [
        &[("voice", "alloy")][..],
        &[("model", "a"), ("model", "b")],
        &[("stream", "maybe")],
        &[("temperature", "warm")],
        &[("response_format", "yaml")],
        &[("timestamp_granularities[]", "phrase")],
        &[("vllm_xargs", "[]")],
        &[("vllm_xargs", r#"{"locale": "en-US", "beam": 4}"#)],
        &[("vllm_xargs", r#"{"locale": "fr-FR"}"#)],
        &[("use_beam_search", "true")],
        &[("max_completion_tokens", "16")],
        &[("temperature", "0.2")],
        &[("seed", "7")],
        &[("include_stop_str_in_output", "true")],
        &[("model", "other")],
        &[("language", "fr")],
        &[("language", "de"), ("vllm_xargs", r#"{"locale": "en-US"}"#)],
        &[("prompt", "names")],
        &[("response_format", "srt")],
        &[("timestamp_granularities", "segment")],
        &[
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
        ],
        &[("response_format", "verbose_json"), ("stream", "true")],
        &[("prompt", &"x".repeat(65))],
        &[("n", "1"), ("top_k", "0"), ("top_p", "1"), ("min_p", "0")],
    ] {
        refusals.push(refusal(post(&slot, fields, &file).await));
    }
    let multipart = format!("multipart/form-data; boundary={BOUNDARY}");
    for (content_type, body) in [
        (None, form(&[], &file)),
        (Some("application/json"), b"{}".to_vec()),
        (
            Some(multipart.as_str()),
            form(&[("model", "parakeet")], &[]),
        ),
        (Some(multipart.as_str()), b"not multipart".to_vec()),
        (Some(multipart.as_str()), form(&[], b"ID3 not a wave file")),
        (
            Some(multipart.as_str()),
            form(&[], &wav(1, 44_100, 16, &[0; 64])),
        ),
        (
            Some(multipart.as_str()),
            form(&[], &wav(1, 16_000, 16, &[0; 128_000])),
        ),
        (Some(multipart.as_str()), form(&[], &vec![0; 300_000])),
    ] {
        refusals.push(refusal(send(&slot, content_type, body).await));
    }
    expect_test::expect![[r#"
        [
            "400 BadRequestError [voice] invalid_config_field: \"voice\" is not a field of the transcription request",
            "400 BadRequestError [model] malformed_request: the field \"model\" is repeated",
            "400 BadRequestError [stream] invalid_config_field: stream must be a boolean",
            "400 BadRequestError [temperature] invalid_config_field: temperature must be a number",
            "400 BadRequestError [response_format] invalid_config_field: response_format must be one of json, text, verbose_json, srt, vtt",
            "400 BadRequestError [timestamp_granularities] invalid_config_field: timestamp_granularities accepts word and segment",
            "400 BadRequestError [vllm_xargs] invalid_config_field: vllm_xargs must be a JSON object",
            "400 BadRequestError [vllm_xargs] invalid_config_field: vllm_xargs accepts only the key 'locale'",
            "400 BadRequestError [vllm_xargs] unknown_locale: locale \"fr-FR\" is not served",
            "400 BadRequestError [use_beam_search] invalid_config_field: beam search is not supported for complete files",
            "400 BadRequestError [max_completion_tokens] invalid_config_field: a completion limit is not supported for complete files",
            "400 BadRequestError [temperature] invalid_config_field: temperature must keep its default; the model decodes greedily",
            "400 BadRequestError [seed] invalid_config_field: seed must keep its default; the model decodes greedily",
            "400 BadRequestError [include_stop_str_in_output] invalid_config_field: include_stop_str_in_output must keep its default; the model decodes greedily",
            "400 BadRequestError [model] invalid_config_field: the model \"other\" is not served",
            "400 BadRequestError [language] invalid_config_field: language \"fr\" does not match the locale \"en-US\"; set vllm_xargs.locale to choose a served locale",
            "400 BadRequestError [language] invalid_config_field: language \"de\" does not match the locale \"en-US\"",
            "400 BadRequestError [prompt] invalid_config_field: prompt is not supported for this model",
            "400 BadRequestError [response_format] invalid_config_field: response_format \"srt\" is not supported for this model",
            "400 BadRequestError [timestamp_granularities] invalid_config_field: timestamp_granularities needs response_format verbose_json",
            "400 BadRequestError [timestamp_granularities] invalid_config_field: word timestamps are not supported for this model",
            "400 BadRequestError [stream] invalid_config_field: verbose_json format doesn't support streaming",
            "413 RequestTooLargeError [prompt] request_too_large: the text part \"prompt\" is above 64 bytes",
            "413 RequestTooLargeError [] request_too_large: the request has more than 4 parts",
            "400 BadRequestError [] malformed_request: the request needs one multipart/form-data Content-Type",
            "400 BadRequestError [] malformed_request: Invalid `boundary` for `multipart/form-data` request",
            "400 BadRequestError [file] malformed_request: the request has no file part",
            "400 BadRequestError [] malformed_request: malformed multipart body: incomplete multipart stream",
            "400 BadRequestError [file] unsupported_format: the audio does not begin with a RIFF/WAVE header",
            "400 BadRequestError [file] unsupported_format: (LINEAR_PCM, 44100 Hz, 1 channels) is outside the mono accept-matrix LINEAR_PCM 16000/8000, MULAW 8000, ALAW 8000",
            "413 RequestTooLargeError [file] request_too_large: the audio lasts 4.000 s; the limit is 3 s",
            "413 RequestTooLargeError [] request_too_large: the request body is above 200000 bytes",
        ]
    "#]].assert_debug_eq(&refusals);
    assert!(model.records().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_file_waits_for_its_turn_and_runs_within_its_bound() {
    let (slot, _model) = serving(
        FrontendConfig {
            file_gate_wait_timeout: 5.0,
            file_execution_timeout: Some(20.0),
            ..FrontendConfig::default()
        },
        Scripted {
            stall: true,
            ..Scripted::new()
        },
    );
    let file = two_seconds();
    // The first file holds the one permit until its execution bound; the
    // second gives up waiting for it.
    let (first, second) = tokio::join!(post(&slot, &[], &file), async {
        tokio::time::sleep(Duration::from_secs(1)).await;
        post(&slot, &[], &file).await
    });
    expect_test::expect![[r#"
        [
            "504 GatewayTimeoutError [] request_timeout: the request's deadline expired",
            "503 ServiceUnavailableError [] busy: authority: load_shed; 1 complete files are running",
        ]
    "#]].assert_debug_eq(&[refusal(first), refusal(second)]);
}

// @spec ING-EP-065, ING-EP-111
#[tokio::test]
async fn a_dead_engine_ends_readiness_and_admission() {
    let model = Arc::new(Scripted {
        engine_dead: true,
        ..Scripted::new()
    });
    let frontend = Frontend::new(
        FrontendConfig::default(),
        "parakeet",
        Arc::new(ScriptedFactory(Arc::clone(&model))),
    );
    let slot = FrontendSlot::default();
    slot.set(Arc::clone(&frontend));
    let file = two_seconds();
    assert!(slot.is_ready());

    // The file that finds the engine dead is answered as its stream failed;
    // the next is refused before it opens a stream.
    let found = refusal(post(&slot, &[], &file).await);
    frontend.faulted().await;
    assert!(!slot.is_ready());
    let refused = refusal(post(&slot, &[], &file).await);
    expect_test::expect![[r#"
        [
            "503 ServiceUnavailableError [] service_unavailable: the engine is dead",
            "503 ServiceUnavailableError [] service_unavailable: the engine is dead",
        ]
    "#]]
    .assert_debug_eq(&[found, refused]);
    assert_eq!(model.records().len(), 1);

    let request = Request::get("/plugins/riva/v1/health/ready").body(Body::empty()).unwrap();
    let response = router(slot, Arc::new(|_| true)).oneshot(request).await.unwrap();
    assert_eq!(response.status(), 503);
}

#[tokio::test]
async fn words_are_answered_when_the_model_times_them() {
    let (slot, _model) = serving(
        FrontendConfig::default(),
        Scripted {
            capabilities: Capabilities {
                word_time_offsets: true,
                ..Capabilities::default()
            },
            ..Scripted::new()
        },
    );
    let fields = [
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
    ];
    let (status, body) = post(&slot, &fields, &two_seconds()).await;
    let body: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(status, 200);
    expect_test::expect![[r#"
        "[]"
    "#]]
    .assert_debug_eq(&body["words"].to_string());
}
