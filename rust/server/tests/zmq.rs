// SPDX-License-Identifier: Apache-2.0

//! A session through vLLM's engine-core client and its ZMQ transport,
//! against a mock engine that speaks the engine's wire protocol.

use std::sync::Arc;
use std::time::Duration;

use rmpv::Value;
use serde_json::json;
use tokio::sync::mpsc;
use vllm_engine_core_client::protocol::multimodal::MmKwargValue;
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
    UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::{UtilityOutput, UtilityResultEnvelope};
use vllm_engine_core_client::test_utils::{
    IpcNamespace, decode_add_request, spawn_mock_engine_task,
};
use vllm_engine_core_client::{EngineCoreClient, EngineCoreClientConfig, TransportMode};
use vllm_riva_frontend::session::{OpenOptions, SessionFactory};
use vllm_riva_nemotron::card::Card;
use vllm_riva_nemotron::vocabulary::Vocabulary;
use vllm_riva_server::session::NemotronFactory;
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{PushSocket, ZmqMessage};

const PIECES: [&str; 8] = ["<unk>", "▁", "▁he", "llo", "▁wor", "ld", ".", "▁a"];
const BLANK: u32 = PIECES.len() as u32;

async fn send(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    push.send(ZmqMessage::from(rmp_serde::to_vec_named(&outputs).unwrap()))
        .await
        .unwrap();
}

/// One unit's labels, each with a confidence, at frame 0.
fn report(request_id: &str, labels: &[u32]) -> EngineCoreOutputs {
    let values = labels.iter().flat_map(|_| [0.5, 0.0]).collect();
    RequestBatchOutputs {
        outputs: vec![EngineCoreOutput {
            request_id: request_id.to_string(),
            new_token_ids: labels.to_vec(),
            new_token_values: (!labels.is_empty())
                .then(|| Box::new(WireNdArray::from_f32(vec![labels.len(), 2], values).unwrap())),
            finish_reason: Some(EngineCoreFinishReason::InputComplete),
            ..Default::default()
        }],
        ..Default::default()
    }
    .into()
}

/// What the mock engine read of one message of the stream.
fn describe(frames: usize, request: &EngineCoreRequest) -> String {
    let prompt = request.prompt_token_ids.as_ref().map(|ids| ids.to_u32_vec().unwrap());
    let Some([feature]) = request.mm_features.as_deref() else {
        return format!(
            "frames {frames} prompt {prompt:?} resumable {}",
            request.resumable
        );
    };
    let Some(MmKwargValue::Tensor(row)) = &feature.data.as_ref().unwrap()["audio"].data else {
        panic!("the audio item is a tensor");
    };
    let bytes = row.data.as_raw_view().unwrap();
    let value =
        |index: usize| f32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
    let header: Vec<_> = (0..6).map(|slot| value(slot) as u32).collect();
    format!(
        "frames {frames} prompt {prompt:?} resumable {} row {:?} header {header:?} first sample {}",
        request.resumable,
        row.shape,
        value(7),
    )
}

/// The session's admission, units and close cross the engine client's ZMQ
/// transport, the audio in auxiliary frames, and the engine's outputs come
/// back as segment reports.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_session_runs_over_the_engine_clients_transport() {
    let ipc = IpcNamespace::new().unwrap();
    let (seen_tx, mut seen_rx) = mpsc::unbounded_channel();
    let (shutdown, engine) = spawn_mock_engine_task(
        ipc.handshake_endpoint(),
        b"engine-riva".to_vec(),
        move |dealer, push| {
            Box::pin(async move {
                let utility = dealer.recv().await.unwrap().into_vec();
                assert_eq!(utility[0].as_ref(), &[0x03]);
                let Value::Array(call) =
                    rmpv::decode::read_value(&mut utility[1].as_ref()).unwrap()
                else {
                    panic!("a utility call is an array");
                };
                assert_eq!(call[2], Value::from("admit_stream"));
                seen_tx.send("admit_stream".to_string()).unwrap();
                let granted = rmpv::ext::to_value(None::<&str>).unwrap();
                send(
                    push,
                    UtilityCallOutput {
                        engine_index: 0,
                        timestamp: 0.0,
                        output: UtilityOutput {
                            call_id: call[1].as_u64().unwrap().into(),
                            failure_message: None,
                            result: Some(UtilityResultEnvelope::without_type_info(granted)),
                        },
                    }
                    .into(),
                )
                .await;

                let mut answers = [vec![2, 3], vec![4, 5], vec![]].into_iter();
                loop {
                    let add = dealer.recv().await.unwrap().into_vec();
                    assert_eq!(add[0].as_ref(), &[0x00]);
                    let request = decode_add_request(&add);
                    seen_tx.send(describe(add.len(), &request)).unwrap();
                    if request.mm_features.is_some() {
                        send(push, report(&request.request_id, &answers.next().unwrap())).await;
                        continue;
                    }
                    let end = EngineCoreOutput {
                        request_id: request.request_id.clone(),
                        finish_reason: Some(EngineCoreFinishReason::Stop),
                        terminal: true,
                        ..Default::default()
                    };
                    let batch = RequestBatchOutputs {
                        outputs: vec![end],
                        ..Default::default()
                    };
                    send(push, batch.into()).await;
                    break;
                }
            })
        },
    );

    let client = EngineCoreClient::connect(EngineCoreClientConfig {
        transport_mode: TransportMode::HandshakeOwner {
            handshake_address: ipc.handshake_endpoint(),
            advertised_host: "127.0.0.1".to_string(),
            engine_start_index: 0,
            engine_count: 1,
            data_parallel_size: 1,
            ready_timeout: Duration::from_secs(5),
            local_input_address: Some(ipc.input_endpoint()),
            local_output_address: Some(ipc.output_endpoint()),
        },
        coordinator_mode: None,
        model_name: "test-model".to_string(),
        client_index: 0,
        engine_stats_enabled: false,
        assign_kv_event_addresses: false,
    })
    .await
    .unwrap();

    let pieces: Vec<String> = PIECES.iter().map(|piece| piece.to_string()).collect();
    let card = Card::read(
        &json!({
            "blank_token_id": BLANK,
            "num_lookahead_tokens": 0,
            "prompt_dictionary": {"auto": 0, "en-US": 3},
        }),
        None,
    )
    .unwrap();
    let vocabulary = Vocabulary::from_pieces(&pieces, &[0]).unwrap();
    let factory = NemotronFactory::new(Arc::new(client), card, vocabulary).unwrap();

    let mut session = (factory.open(OpenOptions {
        locale: "en-US".to_string(),
        ..OpenOptions::default()
    }))
    .await
    .unwrap();
    let samples: Vec<f32> = (0..2560).map(|index| index as f32).collect();
    let mut reports = session.feed(&samples, false).await.unwrap();
    reports.extend(session.finish().await.unwrap());
    let texts: Vec<_> = (reports.iter())
        .map(|report| {
            format!(
                "{:?} {:?} at {}",
                report.text, report.closed, report.processed_samples
            )
        })
        .collect();
    expect_test::expect![[r#"
        [
            "\"hello\" None at 1280",
            "\"hello world\" None at 2560",
            "\"hello world\" Some(Terminal) at 2560",
        ]
    "#]]
    .assert_debug_eq(&texts);

    let mut seen = Vec::new();
    while let Ok(line) = seen_rx.try_recv() {
        seen.push(line);
    }
    expect_test::expect![[r#"
        [
            "admit_stream",
            "frames 3 prompt Some([10]) resumable true row [17927] header [3, 1280, 0, 0, 3, 0] first sample 0",
            "frames 3 prompt Some([10]) resumable true row [17927] header [3, 1280, 0, 0, 3, 0] first sample 1280",
            "frames 3 prompt Some([10]) resumable true row [17927] header [3, 0, 0, 1, 3, 0] first sample 0",
            "frames 2 prompt Some([0]) resumable false",
        ]
    "#]].assert_debug_eq(&seen);

    shutdown.send(()).unwrap();
    engine.await.unwrap();
}
