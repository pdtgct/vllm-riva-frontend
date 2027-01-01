// SPDX-License-Identifier: Apache-2.0

//! The binary's shutdown with a Riva connection still open.

use std::fs::File;
use std::net::SocketAddr;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use rmpv::Value;
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::mock_engine::{MockEngineConfig, connect_to_bootstrapped_frontend};
use vllm_engine_core_client::protocol::output::{EngineCoreOutputs, UtilityCallOutput};
use vllm_engine_core_client::protocol::utility::{UtilityOutput, UtilityResultEnvelope};
use vllm_riva_proto::asr::RivaSpeechRecognitionConfigRequest;
use vllm_riva_proto::asr::riva_speech_recognition_client::RivaSpeechRecognitionClient;
use zeromq::ZmqMessage;
use zeromq::prelude::{SocketRecv, SocketSend};

fn write_checkpoint(directory: &Path) {
    let files = [
        (
            "config.json",
            json!({
                "model_type": "nemotron3_5_asr",
                "blank_token_id": 3,
                "vocab_size": 4,
                "num_lookahead_tokens": 0,
            }),
        ),
        (
            "processor_config.json",
            json!({"prompt_dictionary": {"en-US": 2}}),
        ),
        (
            "tokenizer.json",
            json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {"<unk>": 0, "▁a": 1, "▁b": 2, "<blank>": 3},
                    "unk_token": "<unk>",
                },
            }),
        ),
    ];
    for (name, value) in files {
        std::fs::write(directory.join(name), value.to_string()).unwrap();
    }
}

/// An engine that answers the calls of a server without requests.
async fn idle_engine(input: String, output: String) {
    let config = MockEngineConfig {
        connect_timeout: Duration::from_secs(60),
        ..MockEngineConfig::default()
    };
    let engine = EngineId::from_engine_index(0);
    let (mut dealer, mut push) =
        connect_to_bootstrapped_frontend(&input, &output, engine, config).await.unwrap();
    while let Ok(message) = dealer.recv().await {
        let frames = message.into_vec();
        assert_eq!(frames[0].as_ref(), &[0x03], "only utility calls");
        let Value::Array(call) = rmpv::decode::read_value(&mut frames[1].as_ref()).unwrap() else {
            panic!("a utility call is an array");
        };
        let result = match call[2].as_str().unwrap() {
            "get_supported_tasks" => rmpv::ext::to_value(["generate", "transcription"]),
            _ => rmpv::ext::to_value(None::<&str>),
        };
        let answer: EngineCoreOutputs = UtilityCallOutput {
            engine_index: 0,
            timestamp: 0.0,
            output: UtilityOutput {
                call_id: call[1].as_u64().unwrap().into(),
                failure_message: None,
                result: Some(UtilityResultEnvelope::without_type_info(result.unwrap())),
            },
        }
        .into();
        let answer = ZmqMessage::from(rmp_serde::to_vec_named(&answer).unwrap());
        push.send(answer).await.unwrap();
    }
}

/// A relay to `server` that never closes its side of the server's connection.
async fn held_link(server: SocketAddr) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (client, _) = listener.accept().await.unwrap();
        let server = TcpStream::connect(server).await.unwrap();
        let (mut from_client, mut to_client) = client.into_split();
        let (mut from_server, mut to_server) = server.into_split();
        let _ = tokio::join!(
            async {
                let _ = tokio::io::copy(&mut from_server, &mut to_client).await;
                drop(to_client);
            },
            tokio::io::copy(&mut from_client, &mut to_server),
        );
        std::future::pending::<()>().await;
    });
    address
}

/// The process, killed when the test ends before it does.
struct Running(Child);

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The process waits for the Riva listener to drain when no session is left,
/// as when the last reply is still on its way, and ends before its shutdown
/// timeout although the client never closes its side.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_process_ends_after_the_riva_drain_and_within_its_shutdown_timeout() {
    let directory = tempfile::tempdir().unwrap();
    write_checkpoint(directory.path());
    let bind = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let riva = bind().local_addr().unwrap();
    let config = directory.path().join("riva.json");
    std::fs::write(&config, json!({"grpc_bind": riva}).to_string()).unwrap();

    // The listeners the launcher would pass: HTTP, and the engine's two.
    let listeners = [bind(), bind(), bind()];
    for listener in &listeners {
        // SAFETY: the descriptor is open, and the call only lets the process
        // below inherit it.
        assert_eq!(
            unsafe { libc::fcntl(listener.as_raw_fd(), libc::F_SETFD, 0) },
            0
        );
    }
    let [http, input, output] = listeners.each_ref().map(|one| one.local_addr().unwrap());
    let fds = listeners.each_ref().map(|one| one.as_raw_fd().to_string());
    let args = json!({
        "model_tag": directory.path(),
        "served_model_name": ["nemotron-asr"],
        "host": "127.0.0.1",
        "port": http.port(),
        "config_format": "nemotron_asr_streaming",
        "tokenizer_mode": "nemotron_asr_streaming",
        "max_num_seqs": 4,
        // The grace of the Riva drain is three seconds less.
        "shutdown_timeout": 6,
        "model_capabilities": ["transcription", "persistent_state"],
    });
    let log = directory.path().join("server.log");
    let output_file = File::create(&log).unwrap();
    let server = Command::new(env!("CARGO_BIN_EXE_vllm-riva-rs"))
        .args(["frontend", "--listen-fd", &fds[0]])
        .args(["--input-listener-fd", &fds[1]])
        .args(["--output-listener-fd", &fds[2]])
        .args(["--engine-start-index", "0", "--engine-count", "1"])
        .args(["--data-parallel-size", "1"])
        .args(["--args-json", &args.to_string()])
        .env("VLLM_RIVA_CONFIG", &config)
        .stdout(Stdio::from(output_file.try_clone().unwrap()))
        .stderr(Stdio::from(output_file))
        .spawn()
        .unwrap();
    let Running(server) = &mut Running(server);
    drop(listeners);
    let engine = tokio::spawn(idle_engine(
        format!("tcp://{input}"),
        format!("tcp://{output}"),
    ));

    let started = Instant::now();
    while TcpStream::connect(riva).await.is_err() {
        let log = || std::fs::read_to_string(&log).unwrap();
        assert!(server.try_wait().unwrap().is_none(), "{}", log());
        assert!(started.elapsed() < Duration::from_secs(60), "{}", log());
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let address = held_link(riva).await;
    let mut client =
        RivaSpeechRecognitionClient::connect(format!("http://{address}")).await.unwrap();
    let request = RivaSpeechRecognitionConfigRequest::default();
    // The port accepts connections before the surface serves.
    let answered = client.get_riva_speech_recognition_config(request);
    tokio::time::timeout(Duration::from_secs(60), answered).await.unwrap().unwrap();

    let stopped = Instant::now();
    // SAFETY: the process is this test's child and has not been waited for.
    assert_eq!(unsafe { libc::kill(server.id() as i32, libc::SIGTERM) }, 0);
    let status = loop {
        if let Some(status) = server.try_wait().unwrap() {
            break status;
        }
        if stopped.elapsed() > Duration::from_secs(20) {
            server.kill().unwrap();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let elapsed = stopped.elapsed();
    engine.abort();
    let log = std::fs::read_to_string(&log).unwrap();
    assert!(status.success(), "{status}\n{log}");
    assert!(
        (3.0..6.0).contains(&elapsed.as_secs_f64()),
        "{elapsed:?}\n{log}"
    );
}
