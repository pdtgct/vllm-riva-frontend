// SPDX-License-Identifier: Apache-2.0

//! The Realtime WebSocket surface, driven as the public client drives it.

mod support;

use base64::Engine as _;
use futures::{SinkExt as _, StreamExt as _};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async};
use vllm_riva_frontend::FrontendConfig;
use vllm_riva_frontend::session::Capabilities;

use crate::support::{End, Scripted, Served};

/// One connection, and the generated IDs it has seen, in order.
struct Client {
    socket: WebSocketStream<MaybeTlsStream<TcpStream>>,
    ids: Vec<String>,
}

impl Client {
    async fn connect(served: &Served) -> Self {
        let url = format!(
            "ws://{}/plugins/riva/v1/realtime?intent=transcription",
            served.http
        );
        let (socket, _) = connect_async(url).await.unwrap();
        Self {
            socket,
            ids: Vec::new(),
        }
    }

    async fn send(&mut self, event: Value) {
        self.socket.send(Message::text(event.to_string())).await.unwrap();
    }

    async fn update(&mut self, session: Value) {
        self.send(json!({"type": "transcription_session.update", "session": session}))
            .await;
    }

    /// Append `seconds` of 16 kHz PCM16 silence.
    async fn append(&mut self, seconds: f64, runtime_config: Option<Value>) {
        let audio = vec![0u8; (seconds * 32_000.0) as usize];
        let mut event = json!({
            "type": "input_audio_buffer.append",
            "audio": base64::engine::general_purpose::STANDARD.encode(audio),
        });
        if let Some(runtime_config) = runtime_config {
            event["runtime_config"] = runtime_config;
        }
        self.send(event).await;
    }

    async fn event(&mut self, kind: &str) {
        self.send(json!({"type": kind})).await;
    }

    /// Replace each generated ID by its kind and the order it first appeared
    /// in, so a snapshot shows which events share an ID.
    fn name_ids(&mut self, value: &mut Value) {
        match value {
            Value::String(text) => {
                let generated = text.split_once('_').is_some_and(|(kind, hex)| {
                    ["event", "sess", "item", "conv"].contains(&kind) && hex.len() == 32
                });
                if generated {
                    let index = self.ids.iter().position(|id| id == text).unwrap_or_else(|| {
                        self.ids.push(text.clone());
                        self.ids.len() - 1
                    });
                    let kind = text.split('_').next().unwrap();
                    let same_kind = self.ids[..index].iter().filter(|id| id.starts_with(kind));
                    *text = format!("<{kind} {}>", same_kind.count() + 1);
                }
            }
            Value::Array(items) => items.iter_mut().for_each(|item| self.name_ids(item)),
            Value::Object(fields) => fields.values_mut().for_each(|item| self.name_ids(item)),
            _ => {}
        }
    }

    /// The next server event without its `event_id`, or the close.
    async fn next(&mut self) -> String {
        match self.socket.next().await {
            Some(Ok(Message::Text(text))) => {
                let mut event: Value = serde_json::from_str(&text).unwrap();
                assert!(event["event_id"].as_str().unwrap().starts_with("event_"));
                event.as_object_mut().unwrap().remove("event_id");
                self.name_ids(&mut event);
                event.to_string()
            }
            Some(Ok(Message::Close(frame))) => {
                format!(
                    "close {}",
                    frame.map_or(1005, |frame| u16::from(frame.code))
                )
            }
            other => format!("{other:?}"),
        }
    }

    /// Every remaining event, to the close.
    async fn rest(&mut self) -> Vec<String> {
        let mut events = Vec::new();
        loop {
            events.push(self.next().await);
            if events.last().unwrap().starts_with("close") {
                return events;
            }
        }
    }

    /// The next `count` events.
    async fn take(&mut self, count: usize) -> Vec<String> {
        let mut events = Vec::new();
        for _ in 0..count {
            events.push(self.next().await);
        }
        events
    }
}

fn endpointing() -> Scripted {
    Scripted {
        capabilities: Capabilities {
            endpointing: true,
            ..Capabilities::default()
        },
        ..Scripted::new()
    }
}

#[tokio::test]
async fn a_session_streams_deltas_and_ends_with_the_cumulative_transcript() {
    let served = Served::start(FrontendConfig::default(), endpointing()).await;
    let mut client = Client::connect(&served).await;
    client.update(json!({})).await;
    // Audio before the first commit is held; the commit starts the session.
    client.append(1.0, None).await;
    client.event("input_audio_buffer.commit").await;
    client.append(1.0, Some(json!({"force_eou": "true"}))).await;
    client.append(1.0, None).await;
    client.event("input_audio_buffer.commit").await;
    client.event("input_audio_buffer.done").await;

    expect_test::expect![[r#"
        [
            "{\"conversation\":{\"id\":\"<conv 1>\",\"object\":\"realtime.conversation\"},\"type\":\"conversation.created\"}",
            "{\"session\":{\"client_secret\":null,\"endpointing_config\":{},\"id\":\"<sess 1>\",\"input_audio_format\":\"pcm16\",\"input_audio_params\":{\"num_channels\":1,\"sample_rate_hz\":16000},\"input_audio_transcription\":{\"language\":\"en-US\",\"model\":\"parakeet\"},\"modalities\":[\"text\"],\"object\":\"realtime.transcription_session\",\"recognition_config\":{\"max_alternatives\":1},\"speaker_diarization\":{\"enable_speaker_diarization\":false},\"word_boosting\":{\"enable_word_boosting\":false,\"word_boosting_list\":[]}},\"type\":\"transcription_session.updated\"}",
            "{\"item_id\":\"<item 1>\",\"type\":\"input_audio_buffer.committed\"}",
            "{\"content_index\":0,\"delta\":\"one\",\"item_id\":\"<item 1>\",\"type\":\"conversation.item.input_audio_transcription.delta\"}",
            "{\"content_index\":0,\"delta\":\"one one\",\"item_id\":\"<item 1>\",\"type\":\"conversation.item.input_audio_transcription.delta\"}",
            "{\"content_index\":0,\"is_last_result\":false,\"item_id\":\"<item 1>\",\"transcript\":\"one one\",\"type\":\"conversation.item.input_audio_transcription.completed\",\"usage\":{\"seconds\":2.0,\"type\":\"duration\"}}",
            "{\"content_index\":0,\"delta\":\"one one one\",\"item_id\":\"<item 2>\",\"type\":\"conversation.item.input_audio_transcription.delta\"}",
            "{\"item_id\":\"<item 2>\",\"type\":\"input_audio_buffer.committed\"}",
            "{\"content_index\":0,\"is_last_result\":false,\"item_id\":\"<item 2>\",\"transcript\":\"one one one\",\"type\":\"conversation.item.input_audio_transcription.completed\",\"usage\":{\"seconds\":3.0,\"type\":\"duration\"}}",
            "{\"content_index\":0,\"is_last_result\":true,\"item_id\":\"<item 3>\",\"transcript\":\"one oneone one one\",\"type\":\"conversation.item.input_audio_transcription.completed\",\"usage\":{\"seconds\":3.0,\"type\":\"duration\"}}",
            "close 1000",
        ]
    "#]]
    .assert_debug_eq(&client.rest().await);
    let records = served.records(1).await;
    assert_eq!(
        (
            records[0].samples,
            records[0].forced_segments,
            &records[0].end
        ),
        (48_000, 1, &End::Finished)
    );
}

#[tokio::test]
async fn a_rejected_update_leaves_the_session_open_for_a_corrected_one() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let mut client = Client::connect(&served).await;
    client
        .update(json!({
            "voice": "alloy",
            "modalities": ["text", "audio"],
            "input_audio_format": "g711_ulaw",
            "input_audio_transcription": {"language": "fr-FR", "model": "other", "accent": 1},
            "recognition_config": {"max_alternatives": 3, "enable_word_time_offsets": true},
            "speaker_diarization": {"enable_speaker_diarization": true},
            "endpointing_config": {"stop_history": 1.5, "start_threshold": "ignored"},
        }))
        .await;
    client
        .update(json!({
            "input_audio_format": "g711_ulaw",
            "input_audio_params": {"sample_rate_hz": 8000},
            "input_audio_transcription": {"language": "de-DE"},
            "endpointing_config": {"stop_history": 0, "start_threshold": "ignored"},
        }))
        .await;
    // Only the locale may change after configuration.
    client
        .update(json!({
            "input_audio_params": {"sample_rate_hz": 16000},
            "input_audio_transcription": {"language": "en-US"},
            "recognition_config": {"enable_automatic_punctuation": true},
        }))
        .await;
    client.update(json!({"input_audio_transcription": {"language": "fr-FR"}})).await;
    client.event("input_audio_buffer.done").await;

    expect_test::expect![[r#"
        [
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: voice is not a session field\",\"param\":\"voice\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: accent is not a field of input_audio_transcription\",\"param\":\"accent\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"unknown_locale\",\"message\":\"unknown_locale: \\\"fr-FR\\\" is not one of de-DE, en-US\",\"param\":\"language\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"unsupported_format\",\"message\":\"unsupported_format: (MULAW, 16000 Hz, 1 channels) is outside the mono accept-matrix LINEAR_PCM 16000/8000, MULAW 8000, ALAW 8000\",\"param\":\"sample_rate_hz\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: only [\\\"text\\\"] is served\",\"param\":\"modalities\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: this server serves \\\"parakeet\\\"\",\"param\":\"model\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: greedy decoding has one hypothesis\",\"param\":\"max_alternatives\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: enable_word_time_offsets is not supported\",\"param\":\"enable_word_time_offsets\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"unsupported_capability\",\"message\":\"unsupported_capability: speaker diarization is not available\",\"param\":\"speaker_diarization\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: stop_history: must be a positive whole number of milliseconds within int32\",\"param\":\"stop_history\"},\"type\":\"error\"}",
            "{\"session\":{\"client_secret\":null,\"endpointing_config\":{},\"id\":\"<sess 1>\",\"input_audio_format\":\"g711_ulaw\",\"input_audio_params\":{\"num_channels\":1,\"sample_rate_hz\":8000},\"input_audio_transcription\":{\"language\":\"de-DE\",\"model\":\"parakeet\"},\"modalities\":[\"text\"],\"object\":\"realtime.transcription_session\",\"recognition_config\":{\"max_alternatives\":1},\"speaker_diarization\":{\"enable_speaker_diarization\":false},\"word_boosting\":{\"enable_word_boosting\":false,\"word_boosting_list\":[]}},\"type\":\"transcription_session.updated\"}",
            "{\"error\":{\"code\":\"config_change_rejected\",\"message\":\"config_change_rejected: enable_automatic_punctuation cannot change after configuration\",\"param\":\"enable_automatic_punctuation\"},\"type\":\"error\"}",
            "{\"error\":{\"code\":\"config_change_rejected\",\"message\":\"config_change_rejected: sample_rate_hz cannot change after configuration\",\"param\":\"sample_rate_hz\"},\"type\":\"error\"}",
            "{\"session\":{\"client_secret\":null,\"endpointing_config\":{},\"id\":\"<sess 1>\",\"input_audio_format\":\"g711_ulaw\",\"input_audio_params\":{\"num_channels\":1,\"sample_rate_hz\":8000},\"input_audio_transcription\":{\"language\":\"en-US\",\"model\":\"parakeet\"},\"modalities\":[\"text\"],\"object\":\"realtime.transcription_session\",\"recognition_config\":{\"max_alternatives\":1},\"speaker_diarization\":{\"enable_speaker_diarization\":false},\"word_boosting\":{\"enable_word_boosting\":false,\"word_boosting_list\":[]}},\"type\":\"transcription_session.updated\"}",
            "{\"error\":{\"code\":\"unknown_locale\",\"message\":\"unknown_locale: \\\"fr-FR\\\" is not one of de-DE, en-US\",\"param\":\"language\"},\"type\":\"error\"}",
            "{\"session\":{\"client_secret\":null,\"endpointing_config\":{},\"id\":\"<sess 1>\",\"input_audio_format\":\"g711_ulaw\",\"input_audio_params\":{\"num_channels\":1,\"sample_rate_hz\":8000},\"input_audio_transcription\":{\"language\":\"en-US\",\"model\":\"parakeet\"},\"modalities\":[\"text\"],\"object\":\"realtime.transcription_session\",\"recognition_config\":{\"max_alternatives\":1},\"speaker_diarization\":{\"enable_speaker_diarization\":false},\"word_boosting\":{\"enable_word_boosting\":false,\"word_boosting_list\":[]}},\"type\":\"transcription_session.updated\"}",
            "close 1000",
        ]
    "#]].assert_debug_eq(&client.rest().await.split_off(1));
    let records = served.records(1).await;
    assert_eq!(
        (records[0].options.locale.as_str(), &records[0].end),
        ("en-US", &End::Aborted)
    );
}

#[tokio::test]
async fn a_connection_that_breaks_the_protocol_ends_with_its_error_and_close() {
    let served = Served::start(
        FrontendConfig {
            ws_event_envelope_max_bytes: 4_096,
            ws_receive_max_bytes: 8_192,
            ..FrontendConfig::default()
        },
        Scripted::new(),
    )
    .await;
    let mut endings = Vec::new();

    // Any event before the first update.
    let mut client = Client::connect(&served).await;
    client.event("input_audio_buffer.commit").await;
    endings.push(client.rest().await.split_off(1));

    // Malformed events.
    for event in [
        json!([1]),
        json!({"type": "response.create"}),
        json!({"type": "input_audio_buffer.append", "audio": 1}),
        json!({"type": "transcription_session.update", "session": {"modalities": "text",
            "input_audio_params": {"sample_rate_hz": "16k"}, "word_boosting": []}}),
    ] {
        let mut client = Client::connect(&served).await;
        client.send(event).await;
        endings.push(client.rest().await.split_off(1));
    }

    // An event past the envelope limit, and a message past the transport's.
    for size in [5_000, 9_000] {
        let mut client = Client::connect(&served).await;
        client.send(json!({"type": "x", "pad": "x".repeat(size)})).await;
        endings.push(client.rest().await.split_off(1));
    }

    // Audio that is not base64, and more audio than may be held uncommitted.
    let served = Served::start(
        FrontendConfig {
            realtime_precommit_max_samples: 16_000,
            ..FrontendConfig::default()
        },
        Scripted {
            stall_finish: true,
            ..Scripted::new()
        },
    )
    .await;
    let mut client = Client::connect(&served).await;
    client.update(json!({})).await;
    client.send(json!({"type": "input_audio_buffer.append", "audio": "!"})).await;
    endings.push(client.rest().await.split_off(2));
    let mut client = Client::connect(&served).await;
    client.update(json!({})).await;
    client.append(0.5, Some(json!({"force_eou": "yes", "other": 1}))).await;
    client.append(0.5, None).await;
    client.append(0.6, None).await;
    endings.push(client.rest().await.split_off(2));

    // A message after `done`, while the session finalizes.
    let mut client = Client::connect(&served).await;
    client.update(json!({})).await;
    client.append(0.5, None).await;
    client.event("input_audio_buffer.commit").await;
    client.event("input_audio_buffer.done").await;
    client.event("input_audio_buffer.clear").await;
    endings.push(client.rest().await.split_off(3));

    expect_test::expect![[r#"
        [
            [
                "{\"error\":{\"code\":\"protocol_order\",\"message\":\"protocol_order: the first event must be transcription_session.update\"},\"type\":\"error\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"invalid_event\",\"message\":\"invalid_event: the message is not a JSON object\"},\"type\":\"error\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"invalid_event\",\"message\":\"invalid_event: unknown event type \\\"response.create\\\"\",\"param\":\"type\"},\"type\":\"error\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"invalid_event\",\"message\":\"invalid_event: audio must be a base64 string\",\"param\":\"audio\"},\"type\":\"error\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"invalid_event\",\"message\":\"invalid_event: session fields have the wrong JSON type\",\"param\":\"modalities,sample_rate_hz,word_boosting\"},\"type\":\"error\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"request_too_large\",\"message\":\"request_too_large: a 5021-byte message exceeds ws_event_envelope_max_bytes (4096)\"},\"type\":\"error\"}",
                "close 1009",
            ],
            [
                "{\"error\":{\"code\":\"request_too_large\",\"message\":\"request_too_large: a message exceeds ws_receive_max_bytes\"},\"type\":\"error\"}",
                "close 1009",
            ],
            [
                "{\"content_index\":0,\"error\":{\"code\":\"invalid_audio\",\"message\":\"invalid_audio: the audio is not valid base64\",\"param\":\"audio\"},\"item_id\":\"<item 1>\",\"type\":\"conversation.item.input_audio_transcription.failed\"}",
                "close 1008",
            ],
            [
                "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: runtime_config: \\\"other\\\" is not a supported runtime_config key\",\"param\":\"runtime_config\"},\"type\":\"error\"}",
                "{\"error\":{\"code\":\"invalid_config_field\",\"message\":\"invalid_config_field: runtime_config: force_eou accepts only \\\"true\\\" or \\\"false\\\"\",\"param\":\"runtime_config\"},\"type\":\"error\"}",
                "{\"error\":{\"code\":\"buffer_overflow\",\"message\":\"buffer_overflow: more than 16000 samples arrived before the first input_audio_buffer.commit\"},\"type\":\"error\"}",
                "close 1011",
            ],
            [
                "{\"error\":{\"code\":\"session_terminal\",\"message\":\"session_terminal: input_audio_buffer.clear arrived after input_audio_buffer.done\"},\"type\":\"error\"}",
                "close 1008",
            ],
        ]
    "#]].assert_debug_eq(&endings);
}

#[tokio::test]
async fn a_connection_that_is_not_admitted_is_refused_without_a_session() {
    let served = Served::start(
        FrontendConfig {
            load_shed_max_sessions: 1,
            ..FrontendConfig::default()
        },
        Scripted {
            refuse: true,
            ..Scripted::new()
        },
    )
    .await;
    // Any other query is refused before the upgrade.
    let other = format!(
        "ws://{}/plugins/riva/v1/realtime?intent=conversation",
        served.http
    );
    let refused = connect_async(other).await.unwrap_err();
    assert!(refused.to_string().contains("403"), "{refused}");

    let mut first = Client::connect(&served).await;
    first.next().await;
    let mut second = Client::connect(&served).await;
    let shed = second.rest().await;
    // The engine refuses the first connection's session.
    first.update(json!({})).await;
    let engine = first.rest().await;

    expect_test::expect![[r#"
        [
            [
                "{\"error\":{\"authority\":\"load_shed\",\"code\":\"busy\",\"message\":\"busy: authority: load_shed; 1 streams and files are being served\"},\"type\":\"error\"}",
                "close 1013",
            ],
            [
                "{\"error\":{\"authority\":\"provider\",\"code\":\"busy\",\"message\":\"busy: authority: provider; the engine refused the stream\"},\"type\":\"error\"}",
                "close 1013",
            ],
        ]
    "#]].assert_debug_eq(&[shed, engine]);
    assert!(served.model.records().is_empty());
}

#[tokio::test]
async fn the_drain_finalizes_a_started_session_and_closes_going_away() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let mut started = Client::connect(&served).await;
    started.update(json!({"input_audio_params": {"sample_rate_hz": 8000}})).await;
    started.append(1.0, None).await;
    started.event("input_audio_buffer.commit").await;
    let mut uncommitted = Client::connect(&served).await;
    uncommitted.update(json!({})).await;
    uncommitted.append(1.0, None).await;
    let mut unconfigured = Client::connect(&served).await;
    // One second of bytes at 8 kHz is two seconds of audio; the
    // finalization flushes the resampler's lookahead.
    started.take(4).await;
    uncommitted.take(2).await;
    unconfigured.take(1).await;
    served.shutdown.cancel();

    expect_test::expect![[r#"
        [
            [
                "{\"content_index\":0,\"is_last_result\":false,\"item_id\":\"<item 1>\",\"transcript\":\"one one\",\"type\":\"conversation.item.input_audio_transcription.completed\",\"usage\":{\"seconds\":2.0,\"type\":\"duration\"}}",
                "{\"content_index\":0,\"is_last_result\":true,\"item_id\":\"<item 2>\",\"transcript\":\"one one\",\"type\":\"conversation.item.input_audio_transcription.completed\",\"usage\":{\"seconds\":2.0,\"type\":\"duration\"}}",
                "close 1001",
            ],
            [
                "close 1001",
            ],
            [
                "{\"error\":{\"code\":\"service_unavailable\",\"message\":\"service_unavailable: the server is shutting down\"},\"type\":\"error\"}",
                "close 1012",
            ],
        ]
    "#]].assert_debug_eq(&[
        started.rest().await,
        uncommitted.rest().await,
        unconfigured.rest().await,
    ]);
    let bootstrap = reqwest_free_post(&served).await;
    assert!(
        bootstrap.contains("\"object\":\"realtime.transcription_session\""),
        "{bootstrap}"
    );
}

// The gRPC listener has no call and finishes at once; the grace still ends
// the HTTP session that the model stalls.
#[tokio::test]
async fn the_grace_bounds_a_session_when_no_grpc_call_is_open() {
    let stalled = Scripted {
        stall: true,
        ..Scripted::new()
    };
    let grace = std::time::Duration::from_millis(50);
    let served = Served::start_with_grace(FrontendConfig::default(), stalled, grace).await;
    let mut client = Client::connect(&served).await;
    client.update(json!({})).await;
    client.append(1.0, None).await;
    client.event("input_audio_buffer.commit").await;
    client.take(2).await;

    served.shutdown.cancel();
    let listener = tokio::time::timeout(std::time::Duration::from_secs(10), served.listener);
    listener.await.expect("the drain ended within its grace").unwrap().unwrap();
}

/// `POST` the bootstrap route over a plain TCP connection.
async fn reqwest_free_post(served: &Served) -> String {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let mut stream = TcpStream::connect(served.http).await.unwrap();
    let request = "POST /plugins/riva/v1/realtime/transcription_sessions HTTP/1.1\r\n\
                   host: test\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}";
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).await.unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    response
}
