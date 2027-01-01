// SPDX-License-Identifier: Apache-2.0

//! The Riva gRPC surface, observed through a gRPC client.

mod support;

use std::time::{Duration, Instant};

use expect_test::expect;
use support::{End, Scripted, Served, held_link, slow_link, wav};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Code;
use tonic_health::pb::HealthCheckRequest;
use tonic_health::pb::health_client::HealthClient;
use vllm_riva_frontend::FrontendConfig;
use vllm_riva_frontend::session::Capabilities;
use vllm_riva_proto::AudioEncoding;
use vllm_riva_proto::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use vllm_riva_proto::asr::streaming_recognize_request::StreamingRequest;
use vllm_riva_proto::asr::{
    EndpointingConfig, RecognitionConfig, RecognizeRequest, RivaSpeechRecognitionConfigRequest,
    SpeakerDiarizationConfig, SpeechContext, StreamingRecognitionConfig, StreamingRecognizeRequest,
    StreamingRecognizeResponse,
};

fn pcm16(encoding: AudioEncoding, sample_rate_hertz: i32) -> RecognitionConfig {
    RecognitionConfig {
        encoding: encoding.into(),
        sample_rate_hertz,
        ..RecognitionConfig::default()
    }
}

fn configure(config: RecognitionConfig, interim_results: bool) -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::StreamingConfig(
            StreamingRecognitionConfig {
                config: Some(config),
                interim_results,
            },
        )),
        ..Default::default()
    }
}

fn audio(bytes: Vec<u8>) -> StreamingRecognizeRequest {
    StreamingRecognizeRequest {
        streaming_request: Some(StreamingRequest::AudioContent(bytes)),
        ..Default::default()
    }
}

/// Each response as `transcript [final] @seconds`.
fn lines(responses: &[StreamingRecognizeResponse]) -> Vec<String> {
    responses
        .iter()
        .flat_map(|response| &response.results)
        .map(|result| {
            let alternative = &result.alternatives[0];
            format!(
                "{:?}{} @{} confidence {}",
                alternative.transcript,
                if result.is_final { " final" } else { "" },
                result.audio_processed,
                alternative.confidence,
            )
        })
        .collect()
}

/// Run one stream of `messages` to its end.
async fn stream(
    served: &Served,
    messages: Vec<StreamingRecognizeRequest>,
) -> Result<Vec<StreamingRecognizeResponse>, tonic::Status> {
    let mut responses = served
        .client()
        .await
        .streaming_recognize(tokio_stream::iter(messages))
        .await?
        .into_inner();
    let mut received = Vec::new();
    while let Some(response) = responses.message().await? {
        received.push(response);
    }
    Ok(received)
}

#[tokio::test]
async fn a_stream_gets_interims_then_one_final() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let messages = vec![
        configure(pcm16(AudioEncoding::LinearPcm, 16_000), true),
        audio(vec![0; 16_000]),
        audio(vec![0; 32_000]),
        audio(vec![0; 16_001]),
    ];
    let responses = stream(&served, messages).await.unwrap();
    expect![[r#"
        [
            "\"one\" @1.5 confidence 1",
            "\"one one\" @2 confidence 1",
            "\"one one\" final @2 confidence 1",
        ]
    "#]]
    .assert_debug_eq(&lines(&responses));

    let record = &served.records(1).await[0];
    assert_eq!((record.samples, &record.end), (32_000, &End::Finished));
    assert_eq!(record.options.locale, "en-US");
}

/// NVIDIA's public streaming client (nvidia-riva/cpp-clients) pairs response
/// i with audio message i, and reports latency only when the counts agree.
// @spec ING-GRPC-002, ING-GRPC-005, ING-LIFE-002
#[tokio::test]
async fn each_audio_message_gets_one_response_and_the_finish_one_more() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    for interim_results in [true, false] {
        let messages = vec![
            configure(pcm16(AudioEncoding::LinearPcm, 16_000), interim_results),
            audio(vec![0; 16_000]),
            audio(Vec::new()),
            audio(vec![0; 32_000]),
            audio(vec![0; 16_001]),
        ];
        let responses = stream(&served, messages).await.unwrap();
        let results: Vec<usize> = responses.iter().map(|r| r.results.len()).collect();
        // Four audio messages and the finish. A message that brings no text,
        // the empty message and, without interims, every audio message get a
        // response with no results.
        let per_message = if interim_results {
            [0, 0, 1, 1]
        } else {
            [0, 0, 0, 0]
        };
        assert_eq!(
            results[..4],
            per_message,
            "interim_results={interim_results}"
        );
        assert_eq!(results[4..], [1]);
        assert!(responses[4].results[0].is_final);
    }
}

// @spec ING-GRPC-023
#[tokio::test]
async fn sections_that_ask_for_nothing_are_accepted() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    // What NVIDIA's public streaming client always sends.
    let config = RecognitionConfig {
        speech_contexts: vec![SpeechContext {
            phrases: Vec::new(),
            boost: 10.0,
        }],
        diarization_config: Some(SpeakerDiarizationConfig {
            enable_speaker_diarization: false,
            max_speaker_count: 4,
        }),
        ..pcm16(AudioEncoding::LinearPcm, 16_000)
    };
    let messages = vec![configure(config.clone(), false), audio(vec![0; 64_000])];
    let responses = stream(&served, messages).await.unwrap();
    assert_eq!(lines(&responses), ["\"one one\" final @2 confidence 1"]);

    let asking = RecognitionConfig {
        speech_contexts: vec![SpeechContext {
            phrases: vec!["vLLM".to_owned()],
            boost: 10.0,
        }],
        diarization_config: Some(SpeakerDiarizationConfig {
            enable_speaker_diarization: true,
            max_speaker_count: 4,
        }),
        ..config
    };
    let status = stream(&served, vec![configure(asking, false)]).await.unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented, "{}", status.message());
    assert!(
        status.message().contains("speech_contexts"),
        "{}",
        status.message()
    );
    assert!(
        status.message().contains("diarization_config"),
        "{}",
        status.message()
    );

    // A rider on the first message is rejected with the configuration, not
    // ahead of it: the configuration's first rejection still leads.
    let mut first = configure(
        RecognitionConfig {
            speech_contexts: vec![SpeechContext {
                phrases: vec!["vLLM".to_owned()],
                boost: 10.0,
            }],
            ..pcm16(AudioEncoding::LinearPcm, 16_000)
        },
        false,
    );
    first.runtime_config.insert("force_eou".to_owned(), "true".to_owned());
    let status = stream(&served, vec![first]).await.unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented, "{}", status.message());
    assert!(
        status.message().contains("invalid_config_field (runtime_config)"),
        "{}",
        status.message()
    );
}

#[tokio::test]
async fn a_stream_without_interim_results_gets_only_its_final() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let messages = vec![
        configure(pcm16(AudioEncoding::LinearPcm, 16_000), false),
        audio(vec![0; 64_000]),
    ];
    let responses = stream(&served, messages).await.unwrap();
    assert_eq!(lines(&responses), ["\"one one\" final @2 confidence 1"]);
}

#[tokio::test]
async fn a_stream_with_no_audio_gets_an_empty_final() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let messages = vec![configure(pcm16(AudioEncoding::LinearPcm, 16_000), true)];
    let responses = stream(&served, messages).await.unwrap();
    assert_eq!(lines(&responses), ["\"\" final @0 confidence 0"]);
}

#[tokio::test]
async fn telephony_audio_is_resampled_and_fed_in_bounded_pieces() {
    let config = FrontendConfig {
        pre_submit_max_samples: 1_000,
        ..FrontendConfig::default()
    };
    let served = Served::start(config, Scripted::new()).await;
    let messages = vec![
        configure(pcm16(AudioEncoding::Mulaw, 8_000), false),
        audio(vec![0xFF; 8_000]),
    ];
    let responses = stream(&served, messages).await.unwrap();
    assert_eq!(lines(&responses), ["\"one\" final @1 confidence 1"]);
    let record = &served.records(1).await[0];
    assert_eq!((record.samples, record.largest_feed), (16_000, 1_000));
}

#[tokio::test]
async fn an_unspecified_encoding_is_read_from_a_wav_header_split_across_messages() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let file = wav(6, 8_000, 8, &[0xD5; 8_000]);
    let messages = vec![
        configure(RecognitionConfig::default(), false),
        audio(file[..10].to_vec()),
        audio(file[10..50].to_vec()),
        audio(file[50..].to_vec()),
        // Past the header's declared data length: not audio.
        audio(vec![0; 4_000]),
    ];
    let responses = stream(&served, messages).await.unwrap();
    assert_eq!(lines(&responses), ["\"one\" final @1 confidence 1"]);

    let flac = vec![
        configure(RecognitionConfig::default(), false),
        audio(b"fLaC\0\0\0\x22".to_vec()),
    ];
    let status = stream(&served, flac).await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::InvalidArgument,
            "unsupported_format: the audio does not begin with a RIFF/WAVE header (fields: \
             encoding)"
        )
    );
}

#[tokio::test]
async fn every_rejected_field_of_a_configuration_is_named() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let config = RecognitionConfig {
        model: "whisper".to_owned(),
        language_code: "fr-FR".to_owned(),
        max_alternatives: 3,
        enable_word_time_offsets: true,
        endpointing_config: Some(EndpointingConfig {
            stop_history: Some(800),
            ..Default::default()
        }),
        ..pcm16(AudioEncoding::Flac, 44_100)
    };
    let status = stream(&served, vec![configure(config, true)]).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    expect![[r#"
        "unsupported_format: (FLAC, 44100 Hz, 1 channels) is outside the mono accept-matrix LINEAR_PCM 16000/8000, MULAW 8000, ALAW 8000; also rejected: unknown_locale (language_code), invalid_config_field (max_alternatives), invalid_config_field (enable_word_time_offsets), invalid_config_field (model), unsupported_capability (endpointing_config) (fields: encoding)"
    "#]]
    .assert_debug_eq(&status.message());
    assert!(
        served.model.records().is_empty(),
        "a refused stream opens no session"
    );
}

#[tokio::test]
async fn a_model_that_supports_an_option_receives_it() {
    let model = Scripted {
        capabilities: Capabilities {
            endpointing: true,
            word_time_offsets: true,
            strip_punctuation: true,
        },
        ..Scripted::new()
    };
    let served = Served::start(FrontendConfig::default(), model).await;
    let config = RecognitionConfig {
        language_code: "de-DE".to_owned(),
        enable_word_time_offsets: true,
        endpointing_config: Some(EndpointingConfig {
            stop_history: Some(800),
            ..Default::default()
        }),
        ..pcm16(AudioEncoding::LinearPcm, 16_000)
    };
    let mut forced = audio(vec![0; 32_000]);
    forced.runtime_config.insert("force_eou".to_owned(), "true".to_owned());
    let messages = vec![configure(config, false), forced, audio(vec![0; 32_000])];
    let responses = stream(&served, messages).await.unwrap();
    // The forced end-of-utterance closes a segment of its own.
    assert_eq!(
        lines(&responses),
        [
            "\"one\" final @1 confidence 1",
            "\"one one\" final @2 confidence 1"
        ]
    );
    let record = &served.records(1).await[0];
    expect![[r#"
        OpenOptions {
            locale: "de-DE",
            endpointing: Some(
                Endpointing {
                    start_history_ms: None,
                    start_threshold: None,
                    stop_history_ms: Some(
                        800,
                    ),
                    stop_threshold: None,
                    early_stop_history_ms: None,
                    early_stop_threshold: None,
                },
            ),
            word_time_offsets: true,
            strip_punctuation: true,
        }
    "#]]
    .assert_debug_eq(&record.options);
    assert_eq!(record.forced_segments, 1);
}

#[tokio::test]
async fn the_first_message_must_be_the_configuration() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let status = stream(&served, vec![audio(vec![0; 320])]).await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::FailedPrecondition,
            "protocol_order: the first message must carry streaming_config"
        )
    );

    let config = pcm16(AudioEncoding::LinearPcm, 16_000);
    let twice = vec![configure(config.clone(), true), configure(config, true)];
    let status = stream(&served, twice).await.unwrap_err();
    assert_eq!(
        status.message(),
        "protocol_order: streaming_config is allowed only as the first message"
    );
    assert_eq!(served.records(1).await[0].end, End::Aborted);
}

#[tokio::test]
async fn a_stream_past_the_ingress_cap_is_shed() {
    let config = FrontendConfig {
        load_shed_max_sessions: 1,
        ..FrontendConfig::default()
    };
    let served = Served::start(config, Scripted::new()).await;
    let (first, requests) = mpsc::channel(4);
    first
        .send(configure(pcm16(AudioEncoding::LinearPcm, 16_000), true))
        .await
        .unwrap();
    let mut client = served.client().await;
    let mut open = client
        .streaming_recognize(ReceiverStream::new(requests))
        .await
        .unwrap()
        .into_inner();

    let shed = stream(&served, vec![configure(RecognitionConfig::default(), true)]).await;
    let status = shed.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::ResourceExhausted,
            "busy: authority: load_shed; 1 streams and files are being served"
        )
    );

    // The first stream's end frees its place.
    drop(first);
    while open.message().await.unwrap().is_some() {}
    served.records(1).await;
    let again = vec![configure(pcm16(AudioEncoding::LinearPcm, 16_000), true)];
    assert!(stream(&served, again).await.is_ok());
}

#[tokio::test]
async fn an_engine_refusal_names_the_provider() {
    let model = Scripted {
        refuse: true,
        ..Scripted::new()
    };
    let served = Served::start(FrontendConfig::default(), model).await;
    let messages = vec![configure(pcm16(AudioEncoding::LinearPcm, 16_000), true)];
    let status = stream(&served, messages).await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::ResourceExhausted,
            "busy: authority: provider; the engine refused the stream"
        )
    );
}

#[tokio::test]
async fn a_silent_client_and_a_stalled_session_are_timed_out() {
    let config = FrontendConfig {
        first_audio_timeout: 0.05,
        session_call_timeout: 0.05,
        ..FrontendConfig::default()
    };
    let served = Served::start(config.clone(), Scripted::new()).await;
    let (requests, receiver) = mpsc::channel(4);
    requests
        .send(configure(pcm16(AudioEncoding::LinearPcm, 16_000), true))
        .await
        .unwrap();
    let mut responses = served
        .client()
        .await
        .streaming_recognize(ReceiverStream::new(receiver))
        .await
        .unwrap()
        .into_inner();
    let status = responses.message().await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::Aborted,
            "idle_timeout: no audio was accepted within the idle bound"
        )
    );
    assert_eq!(served.records(1).await[0].end, End::Aborted);

    let stalled = Scripted {
        stall: true,
        ..Scripted::new()
    };
    let served = Served::start(config, stalled).await;
    let messages = vec![
        configure(pcm16(AudioEncoding::LinearPcm, 16_000), true),
        audio(vec![0; 320]),
    ];
    let status = stream(&served, messages).await.unwrap_err();
    assert_eq!(status.code(), Code::DeadlineExceeded);
    assert_eq!(served.records(1).await[0].end, End::Aborted);
}

#[tokio::test]
async fn a_client_that_cancels_aborts_its_session() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let (requests, receiver) = mpsc::channel(4);
    requests
        .send(configure(pcm16(AudioEncoding::LinearPcm, 16_000), true))
        .await
        .unwrap();
    requests.send(audio(vec![0; 64_000])).await.unwrap();
    let mut responses = served
        .client()
        .await
        .streaming_recognize(ReceiverStream::new(receiver))
        .await
        .unwrap()
        .into_inner();
    assert!(responses.message().await.unwrap().is_some());
    drop(responses);
    drop(requests);

    let record = &served.records(1).await[0];
    assert_eq!((record.samples, &record.end), (32_000, &End::Aborted));
}

#[tokio::test]
async fn shutdown_finalizes_open_streams_and_refuses_new_ones() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let (requests, receiver) = mpsc::channel(4);
    requests
        .send(configure(pcm16(AudioEncoding::LinearPcm, 16_000), false))
        .await
        .unwrap();
    requests.send(audio(vec![0; 32_000])).await.unwrap();
    let mut client = served.client().await;
    let mut responses = client
        .streaming_recognize(ReceiverStream::new(receiver))
        .await
        .unwrap()
        .into_inner();
    // The stream has consumed its audio, and its client says no more.
    served.fed(16_000).await;

    served.shutdown.cancel();
    // The audio message's own response, which has no results.
    assert!(responses.message().await.unwrap().unwrap().results.is_empty());
    let last = responses.message().await.unwrap().unwrap();
    assert_eq!(lines(&[last]), ["\"one\" final @1 confidence 1"]);
    assert!(responses.message().await.unwrap().is_none());
    assert_eq!(served.records(1).await[0].end, End::Finished);

    let refused = client
        .streaming_recognize(tokio_stream::iter(vec![configure(
            RecognitionConfig::default(),
            true,
        )]))
        .await;
    if let Ok(response) = refused {
        let status = response.into_inner().message().await.unwrap_err();
        assert_eq!(status.code(), Code::Unavailable);
    }
    drop((client, requests));
    served.listener.await.unwrap().unwrap();
}

/// One client keeps sending audio until its stream ends; returns whether its
/// last reply, of 1 MiB over a slow link, arrived.
async fn last_reply_arrives_while_sending() -> bool {
    let model = Scripted {
        padding: 1 << 20,
        ..Scripted::new()
    };
    let served = Served::start(FrontendConfig::default(), model).await;
    let address = slow_link(served.address).await;
    let mut client =
        RivaSpeechRecognitionClient::connect(format!("http://{address}")).await.unwrap();
    let config = configure(pcm16(AudioEncoding::LinearPcm, 16_000), false);
    let requests = tokio_stream::once(config).chain(
        tokio_stream::iter(std::iter::repeat_with(|| audio(vec![0; 3_200])))
            .throttle(Duration::from_millis(5)),
    );
    let mut responses = client.streaming_recognize(requests).await.unwrap().into_inner();
    served.fed(8_000).await;

    served.shutdown.cancel();
    let mut finals = Vec::new();
    let ended = loop {
        match responses.message().await {
            Ok(Some(response)) => {
                finals.extend(response.results.into_iter().filter(|result| result.is_final));
            }
            ended => break ended,
        }
    };
    served.listener.await.unwrap().unwrap();
    // The stream's status follows its last reply on the connection.
    ended.is_ok() && finals.len() == 1 && finals[0].alternatives[0].transcript.len() >= 1 << 20
}

#[tokio::test]
async fn shutdown_loses_no_reply_while_the_client_still_sends() {
    let clients = (0..8).map(|_| last_reply_arrives_while_sending());
    let arrived = futures::future::join_all(clients).await;
    assert_eq!(arrived, [true; 8]);
}

/// How long a drain with `grace` takes when a client whose stream has ended
/// never closes its side of the connection.
async fn drain_with_a_held_connection(grace: Duration) -> Duration {
    let served = Served::start_with_grace(FrontendConfig::default(), Scripted::new(), grace).await;
    let (address, held) = held_link(served.address).await;
    let mut client =
        RivaSpeechRecognitionClient::connect(format!("http://{address}")).await.unwrap();
    let config = configure(pcm16(AudioEncoding::LinearPcm, 16_000), false);
    let requests = tokio_stream::iter(vec![config, audio(vec![0; 32_000])]);
    let mut responses = client.streaming_recognize(requests).await.unwrap().into_inner();
    while responses.message().await.unwrap().is_some() {}

    let start = Instant::now();
    served.shutdown.cancel();
    served.listener.await.unwrap().unwrap();
    let drained = start.elapsed();
    let closed = tokio::time::timeout(Duration::from_secs(2), held).await;
    closed.expect("the connection is closed with the listener").unwrap();
    drained
}

/// A connection without a stream that the client keeps open: one that has sent
/// nothing, and one with a health `Watch`.
#[tokio::test]
async fn idle_connections_hold_the_drain_for_five_seconds_at_most() {
    let grace = Duration::from_secs(20);
    let served = Served::start_with_grace(FrontendConfig::default(), Scripted::new(), grace).await;
    let silent = TcpStream::connect(served.address).await.unwrap();
    let mut health = HealthClient::new(served.channel().await);
    let mut watch = health.watch(HealthCheckRequest::default()).await.unwrap().into_inner();
    watch.message().await.unwrap().unwrap();

    let start = Instant::now();
    served.shutdown.cancel();
    served.listener.await.unwrap().unwrap();
    let drained = start.elapsed();
    assert!((5.0..10.0).contains(&drained.as_secs_f64()), "{drained:?}");
    drop((silent, watch));
}

/// A file that runs for longer than idle connections may stay keeps its
/// connection until it has been answered.
#[tokio::test]
async fn a_file_keeps_its_connection_for_the_whole_grace() {
    let stalled = Scripted {
        stall: true,
        ..Scripted::new()
    };
    let grace = Duration::from_secs(6);
    let served = Served::start_with_grace(FrontendConfig::default(), stalled, grace).await;
    let mut client = served.client().await;
    let request = RecognizeRequest {
        config: Some(pcm16(AudioEncoding::LinearPcm, 16_000)),
        audio: vec![0; 32_000],
        ..Default::default()
    };
    let call = tokio::spawn(async move { client.recognize(request).await });
    tokio::time::sleep(Duration::from_millis(200)).await;
    let start = Instant::now();
    served.shutdown.cancel();
    let status = call.await.unwrap().unwrap_err();
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(
        status.message(),
        "service_unavailable: the server is shutting down"
    );
    assert!(start.elapsed() >= grace, "{:?}", start.elapsed());
    served.listener.await.unwrap().unwrap();
}

/// Outside a drain a connection closes at once, as without the wrapper.
#[tokio::test]
async fn a_connection_that_fails_before_a_drain_does_not_wait_for_its_client() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let mut client = TcpStream::connect(served.address).await.unwrap();
    // HTTP/2's preface and an empty SETTINGS frame, then a DATA frame on
    // stream 0, which is a connection error.
    client.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n").await.unwrap();
    client.write_all(&[0, 0, 0, 4, 0, 0, 0, 0, 0]).await.unwrap();
    client.write_all(&[0, 0, 0, 0, 1, 0, 0, 0, 0]).await.unwrap();
    let _ = client.read_to_end(&mut Vec::new()).await;
    // The server has shut its side down. A closed connection refuses more.
    let refused = async {
        while client.write_all(&[0]).await.is_ok() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    };
    (tokio::time::timeout(Duration::from_secs(3), refused).await)
        .expect("the server closed the connection");
    served.shutdown.cancel();
    served.listener.await.unwrap().unwrap();
}

#[tokio::test]
async fn a_client_that_never_closes_holds_the_drain_for_five_seconds_at_most() {
    let drained = drain_with_a_held_connection(Duration::from_secs(20)).await;
    assert!((5.0..10.0).contains(&drained.as_secs_f64()), "{drained:?}");
}

#[tokio::test]
async fn a_client_that_never_closes_does_not_hold_the_drain_past_its_grace() {
    let drained = drain_with_a_held_connection(Duration::from_secs(1)).await;
    assert!((1.0..4.0).contains(&drained.as_secs_f64()), "{drained:?}");
}

#[tokio::test]
async fn a_stream_that_outlasts_the_grace_ends_unavailable() {
    let stalled = Scripted {
        stall: true,
        ..Scripted::new()
    };
    let grace = Duration::from_millis(50);
    let served = Served::start_with_grace(FrontendConfig::default(), stalled, grace).await;
    let (requests, receiver) = mpsc::channel(4);
    requests
        .send(configure(pcm16(AudioEncoding::LinearPcm, 16_000), false))
        .await
        .unwrap();
    requests.send(audio(vec![0; 32_000])).await.unwrap();
    let mut responses = served
        .client()
        .await
        .streaming_recognize(ReceiverStream::new(receiver))
        .await
        .unwrap()
        .into_inner();

    served.shutdown.cancel();
    let status = responses.message().await.unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::Unavailable,
            "service_unavailable: the server is shutting down"
        )
    );
    assert_eq!(served.records(1).await[0].end, End::Aborted);
}

#[tokio::test]
async fn recognize_transcribes_a_complete_recording() {
    let config = FrontendConfig {
        unary_max_decoded_duration_seconds: 3.0,
        ..FrontendConfig::default()
    };
    let served = Served::start(config, Scripted::new()).await;
    let mut client = served.client().await;

    let response = client
        .recognize(RecognizeRequest {
            config: Some(RecognitionConfig::default()),
            audio: wav(1, 8_000, 16, &[0; 32_000]),
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    let result = &response.results[0];
    assert_eq!(
        (
            result.alternatives[0].transcript.as_str(),
            result.audio_processed
        ),
        ("one one", 2.0)
    );
    assert_eq!(served.records(1).await[0].samples, 32_000);

    let status = client
        .recognize(RecognizeRequest {
            config: Some(pcm16(AudioEncoding::LinearPcm, 16_000)),
            audio: vec![0; 100_000],
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(
        (status.code(), status.message()),
        (
            Code::ResourceExhausted,
            "request_too_large: the audio lasts 3.125 s; the limit is 3 s (fields: audio)"
        )
    );
}

#[tokio::test]
async fn the_listener_describes_itself() {
    let served = Served::start(FrontendConfig::default(), Scripted::new()).await;
    let description = served
        .client()
        .await
        .get_riva_speech_recognition_config(RivaSpeechRecognitionConfigRequest::default())
        .await
        .unwrap()
        .into_inner();
    let entries: Vec<_> = description
        .model_config
        .iter()
        .map(|entry| {
            format!(
                "{} {} {}",
                entry.model_name, entry.parameters["type"], entry.parameters["language_code"]
            )
        })
        .collect();
    assert_eq!(
        entries,
        [
            "parakeet online de-DE",
            "parakeet online en-US",
            "parakeet offline de-DE",
            "parakeet offline en-US"
        ]
    );

    let mut health = HealthClient::new(served.channel().await);
    let status = health
        .check(tonic_health::pb::HealthCheckRequest {
            service: vllm_riva_proto::ASR_SERVICE_NAME.to_owned(),
        })
        .await
        .unwrap()
        .into_inner()
        .status;
    assert_eq!(
        status,
        tonic_health::pb::health_check_response::ServingStatus::Serving as i32
    );
}
