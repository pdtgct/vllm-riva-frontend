// SPDX-License-Identifier: Apache-2.0

//! A stand-in for the engine process, for measuring the frontend's CPU
//! without a GPU.
//!
//! It joins a supervised frontend's input and output sockets as the engine
//! does, grants every stream, and answers each unit of audio at its next
//! step with a report: one label on every second unit of a stream, or none. A step sends
//! the reports of all units that arrived since the last one in one batch, as
//! the engine's step does. The labels are not a transcript.
//!
//! `standin_engine <input address> <output address> [step ms] [vocabulary]`

use std::collections::HashMap;
use std::time::Duration;

use rmpv::Value;
use vllm_engine_core_client::EngineId;
use vllm_engine_core_client::mock_engine::{MockEngineConfig, connect_to_bootstrapped_frontend};
use vllm_engine_core_client::protocol::multimodal::MmKwargValue;
use vllm_engine_core_client::protocol::output::{
    EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
    UtilityCallOutput,
};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_engine_core_client::protocol::utility::{UtilityOutput, UtilityResultEnvelope};
use zeromq::prelude::{SocketRecv, SocketSend};
use zeromq::{PushSocket, ZmqMessage};

async fn send(push: &mut PushSocket, outputs: EngineCoreOutputs) {
    let message = ZmqMessage::from(rmp_serde::to_vec_named(&outputs).expect("outputs encode"));
    push.send(message).await.expect("the frontend reads outputs");
}

/// The audio samples of a unit, from its row's header; 0 for a unit without
/// audio and for the message that closes the stream.
fn samples(request: &EngineCoreRequest) -> u32 {
    let Some([feature]) = request.mm_features.as_deref() else {
        return 0;
    };
    let Some(MmKwargValue::Tensor(row)) =
        feature.data.as_ref().and_then(|data| data["audio"].data.as_ref())
    else {
        return 0;
    };
    let bytes = row.data.as_raw_view().expect("the row is inline");
    // The first row's width, for a run that checks the frontend's packing.
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| eprintln!("first row: {:?}", row.shape));
    f32::from_ne_bytes(bytes[4..8].try_into().expect("four bytes")) as u32
}

fn utility(call: &[Value]) -> EngineCoreOutputs {
    let result = match call[2].as_str().unwrap_or_default() {
        "get_supported_tasks" => rmpv::ext::to_value(["generate", "transcription"]),
        "is_sleeping" => rmpv::ext::to_value(false),
        "is_inference_ready" | "reset_prefix_cache" | "wake_up" => rmpv::ext::to_value(true),
        "check_health_generate" => rmpv::ext::to_value("ok"),
        // `admit_stream` grants with no refusal reason.
        _ => rmpv::ext::to_value(None::<&str>),
    }
    .expect("a utility result encodes");
    UtilityCallOutput {
        engine_index: 0,
        timestamp: 0.0,
        output: UtilityOutput {
            call_id: call[1].as_u64().expect("a call id").into(),
            failure_message: None,
            result: Some(UtilityResultEnvelope::without_type_info(result)),
        },
    }
    .into()
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut args = std::env::args().skip(1);
    let input = args.next().expect("the frontend's input address");
    let output = args.next().expect("the frontend's output address");
    let step = Duration::from_millis(args.next().map_or(20, |ms| ms.parse().expect("step ms")));
    let labels: u32 = args.next().map_or(8, |n| n.parse().expect("vocabulary size"));
    assert!(labels >= 4, "the vocabulary holds at least four labels");

    let config = MockEngineConfig {
        connect_timeout: Duration::from_secs(60),
        ..MockEngineConfig::default()
    };
    let (mut dealer, mut push) =
        connect_to_bootstrapped_frontend(&input, &output, EngineId::from_engine_index(0), config)
            .await
            .expect("the frontend's sockets accept the engine");
    eprintln!("stand-in engine connected, step {step:?}");

    let mut ticker = tokio::time::interval(step);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut pending: Vec<EngineCoreOutput> = Vec::new();
    // The units with audio each stream has sent.
    let mut heard: HashMap<String, u64> = HashMap::new();
    loop {
        tokio::select! {
            message = dealer.recv() => {
                let Ok(message) = message else { break };
                let frames = message.into_vec();
                match frames[0].as_ref() {
                    [0x00] => {
                        let request = EngineCoreRequest::from_frames(&frames[1..])
                            .expect("an add request decodes");
                        let unit = request.mm_features.is_some();
                        let audio = samples(&request) > 0;
                        let units = heard.entry(request.request_id.clone()).or_insert(0u64);
                        *units += u64::from(audio);
                        let units = *units;
                        if !unit {
                            heard.remove(&request.request_id);
                        }
                        // One label on every second unit that carries
                        // audio, never the blank.
                        let new_token_ids = if audio && units.is_multiple_of(2) {
                            vec![2 + (units / 2 % u64::from(labels - 3)) as u32]
                        } else {
                            Vec::new()
                        };
                        let values = new_token_ids.iter().flat_map(|_| [0.9, 0.0]).collect();
                        pending.push(EngineCoreOutput {
                            request_id: request.request_id,
                            new_token_values: (!new_token_ids.is_empty()).then(|| {
                                Box::new(
                                    WireNdArray::from_f32(vec![new_token_ids.len(), 2], values)
                                        .expect("token values"),
                                )
                            }),
                            new_token_ids,
                            finish_reason: Some(if unit {
                                EngineCoreFinishReason::InputComplete
                            } else {
                                EngineCoreFinishReason::Stop
                            }),
                            terminal: !unit,
                            ..Default::default()
                        });
                    }
                    [0x03] => {
                        let Value::Array(call) =
                            rmpv::decode::read_value(&mut frames[1].as_ref()).expect("a utility call")
                        else {
                            panic!("a utility call is an array");
                        };
                        send(&mut push, utility(&call)).await;
                    }
                    [0x01] => {
                        let ids: Vec<String> =
                            rmp_serde::from_slice(frames[1].as_ref()).expect("an abort's ids");
                        for id in ids {
                            heard.remove(&id);
                        }
                    }
                    _ => {}
                }
            }
            _ = ticker.tick() => {
                if !pending.is_empty() {
                    let batch = RequestBatchOutputs {
                        outputs: std::mem::take(&mut pending),
                        ..Default::default()
                    };
                    send(&mut push, batch.into()).await;
                }
            }
        }
    }
}
