// SPDX-License-Identifier: Apache-2.0

//! What vLLM's Python engine reads of the requests a session sends.

use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::json;
use vllm_engine_core_client::protocol::encode_msgpack;
use vllm_engine_core_client::protocol::output::{EngineCoreFinishReason, EngineCoreOutput};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_riva_frontend::session::{
    Endpointing, OpenOptions, SessionError, SessionFactory, SessionFailure,
};
use vllm_riva_nemotron::card::Card;
use vllm_riva_nemotron::vocabulary::Vocabulary;
use vllm_riva_server::engine::{EngineStream, StreamEngine};
use vllm_riva_server::session::NemotronFactory;

/// An engine that keeps every request of a stream and answers each input
/// with an empty report.
#[derive(Clone, Default)]
struct Recorder(Arc<Mutex<Vec<EngineCoreRequest>>>);

struct Recording {
    requests: Recorder,
    ready: Vec<EngineCoreOutput>,
}

#[async_trait]
impl StreamEngine for Recorder {
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError> {
        self.0.lock().unwrap().push(admission);
        Ok(Box::new(Recording {
            requests: self.clone(),
            ready: Vec::new(),
        }))
    }
}

#[async_trait]
impl EngineStream for Recording {
    async fn send(&mut self, input: EngineCoreRequest) -> Result<(), SessionFailure> {
        self.requests.0.lock().unwrap().push(input);
        self.ready.push(EngineCoreOutput {
            finish_reason: Some(EngineCoreFinishReason::InputComplete),
            ..Default::default()
        });
        Ok(())
    }

    async fn close(&mut self, close: EngineCoreRequest) -> Result<(), SessionFailure> {
        self.requests.0.lock().unwrap().push(close);
        self.ready.push(EngineCoreOutput {
            finish_reason: Some(EngineCoreFinishReason::Stop),
            terminal: true,
            ..Default::default()
        });
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<EngineCoreOutput>, SessionFailure> {
        Ok((!self.ready.is_empty()).then(|| self.ready.remove(0)))
    }
}

/// The admission, one unit and the close of a stream, each encoded as the
/// engine client encodes an add request with its arrays in line, decode with
/// vLLM's `MsgpackDecoder(EngineCoreRequest)`.
///
/// The requests are the session's, before the engine client marks them as
/// a stream's, so `resumable` is not set here.
///
/// Run it with `VLLM_PYTHON` naming an interpreter that has vLLM's
/// dependencies and `VLLM_SOURCE` naming a checkout of the vLLM branch the
/// binary is built against.
#[tokio::test]
#[ignore = "needs a Python environment with vLLM (VLLM_PYTHON, VLLM_SOURCE)"]
async fn the_python_engine_decodes_a_streams_requests() {
    let decoded = decoded(false).await;
    DECODED.assert_debug_eq(&decoded);
}

/// With narrow rows the Python engine decodes the same requests, the unit's
/// row holding the header and one unit of the geometry.
#[tokio::test]
#[ignore = "needs a Python environment with vLLM (VLLM_PYTHON, VLLM_SOURCE)"]
async fn the_python_engine_decodes_narrow_rows() {
    let wide = decoded(false).await;
    let narrow = decoded(true).await;
    assert!(wide[1].contains("\"shape\": [17927]"), "{}", wide[1]);
    assert_eq!(
        narrow[1],
        wide[1].replace("\"shape\": [17927]", "\"shape\": [1287]")
    );
    assert_eq!((&narrow[0], &narrow[2]), (&wide[0], &wide[2]));
}

/// The admission, the first unit and the close of one stream, as the Python
/// engine decodes them.
async fn decoded(narrow_rows: bool) -> Vec<String> {
    let python = std::env::var("VLLM_PYTHON").expect("VLLM_PYTHON names a Python interpreter");
    let source = std::env::var("VLLM_SOURCE").expect("VLLM_SOURCE names a vLLM checkout");

    let recorder = Recorder::default();
    let pieces: Vec<String> = ["<unk>", "▁", "▁he", "llo"].map(str::to_owned).to_vec();
    let card = Card::read(
        &json!({
            "blank_token_id": pieces.len(),
            "num_lookahead_tokens": 0,
            "prompt_dictionary": {"auto": 0, "en-US": 3},
            "experimental_narrow_rows": narrow_rows,
        }),
        None,
    )
    .unwrap();
    let vocabulary = Vocabulary::from_pieces(&pieces, &[0]).unwrap();
    let factory = NemotronFactory::new(Arc::new(recorder.clone()), card, vocabulary).unwrap();
    let mut session = factory
        .open(OpenOptions {
            locale: "en-US".to_owned(),
            word_time_offsets: true,
            endpointing: Some(Endpointing {
                stop_history_ms: Some(240),
                ..Endpointing::default()
            }),
            ..OpenOptions::default()
        })
        .await
        .unwrap();
    session.feed(&vec![0.25; 16_000], false).await.unwrap();
    session.finish().await.unwrap();

    let directory = tempfile::tempdir().unwrap();
    let requests = std::mem::take(&mut *recorder.0.lock().unwrap());
    let (first, last) = (0, requests.len() - 1);
    let mut paths = Vec::new();
    // The admission, the first unit and the close: every unit has one shape.
    for index in [first, first + 1, last] {
        let path = directory.path().join(format!("request-{index}.msgpack"));
        std::fs::write(&path, encode_msgpack(&requests[index]).unwrap()).unwrap();
        paths.push(path);
    }
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/decode_requests.py");
    let output = Command::new(python)
        .arg(script)
        .args(paths)
        .env("PYTHONPATH", source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().lines().map(str::to_owned).collect()
}

const DECODED: expect_test::Expect = expect_test::expect![[r#"
        [
            "{\"id\": \"riva\", \"prompt\": null, \"sampling\": {\"eos\": 5, \"extra_args\": {\"endpoint_policy\": {\"mode\": \"window\", \"window_frames\": 3}, \"label_confidence\": true}, \"max_tokens\": 141, \"output_kind\": \"CUMULATIVE\", \"stop_token_ids\": [], \"temperature\": 0.0}}",
            "{\"features\": [{\"dtype\": \"torch.float32\", \"fields\": [\"audio\"], \"hash_is_identifier\": true, \"header\": [3, 1280, 0, 0, 3, 0], \"identifier\": \"unit\", \"modality\": \"audio\", \"position\": [0, 1], \"shape\": [17927]}], \"id\": \"riva\", \"prompt\": [6], \"sampling\": {\"eos\": 5, \"extra_args\": {\"endpoint_policy\": {\"mode\": \"window\", \"window_frames\": 3}, \"label_confidence\": true}, \"max_tokens\": 141, \"output_kind\": \"CUMULATIVE\", \"stop_token_ids\": [], \"temperature\": 0.0}}",
            "{\"id\": \"riva\", \"prompt\": [0], \"sampling\": {\"eos\": 5, \"extra_args\": {\"endpoint_policy\": {\"mode\": \"window\", \"window_frames\": 3}, \"label_confidence\": true}, \"max_tokens\": 141, \"output_kind\": \"CUMULATIVE\", \"stop_token_ids\": [], \"temperature\": 0.0}}",
        ]
    "#]];
