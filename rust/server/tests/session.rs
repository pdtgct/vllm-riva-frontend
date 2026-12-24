// SPDX-License-Identifier: Apache-2.0

//! Sessions against a scripted engine: what a session sends for a stream,
//! and what it makes of the engine's outputs.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::json;
use vllm_engine_core_client::protocol::multimodal::MmKwargValue;
use vllm_engine_core_client::protocol::output::{EngineCoreFinishReason, EngineCoreOutput};
use vllm_engine_core_client::protocol::request::EngineCoreRequest;
use vllm_engine_core_client::protocol::tensor::WireNdArray;
use vllm_riva_frontend::session::{
    Endpointing, OpenOptions, SegmentReport, Session, SessionError, SessionFactory, SessionFailure,
    SessionRefusal,
};
use vllm_riva_nemotron::card::Card;
use vllm_riva_nemotron::vocabulary::Vocabulary;
use vllm_riva_server::engine::{EngineStream, StreamEngine};
use vllm_riva_server::realtime::NemotronRealtime;
use vllm_riva_server::session::NemotronFactory;
use vllm_server::{RealtimeModel as _, RealtimeOutput};

const PIECES: [&str; 8] = ["<unk>", "▁", "▁he", "llo", "▁wor", "ld", ".", "▁a"];
const BLANK: u32 = PIECES.len() as u32;
const EOU: u32 = BLANK + 3;

/// What the engine does with a stream, and what it saw of it.
#[derive(Default)]
struct Script {
    refusal: Option<&'static str>,
    /// The engine's answer to each input, in order.
    answers: VecDeque<EngineCoreOutput>,
    /// The terminal output's finish reason.
    terminal: Option<EngineCoreFinishReason>,
    /// Outputs the engine sends a stream unasked, once it is open.
    unsolicited: VecDeque<EngineCoreOutput>,
    /// Whether a stream with no output waits, as the engine's does, or ends.
    idle_waits: bool,
    log: Vec<String>,
}

#[derive(Clone, Default)]
struct ScriptedEngine(Arc<Mutex<Script>>);

struct ScriptedStream {
    script: Arc<Mutex<Script>>,
    ready: VecDeque<EngineCoreOutput>,
}

fn sampling(request: &EngineCoreRequest) -> String {
    let params = request.sampling_params.as_ref().unwrap();
    let mut extra: Vec<_> = (params.extra_args.iter().flatten())
        .map(|(key, value)| format!("{key}={value}"))
        .collect();
    extra.sort();
    format!(
        "temperature {} eos {:?} extra [{}]",
        params.temperature,
        params.eos_token_id,
        extra.join(" ")
    )
}

#[async_trait]
impl StreamEngine for ScriptedEngine {
    async fn open(
        &self,
        admission: EngineCoreRequest,
    ) -> Result<Box<dyn EngineStream>, SessionError> {
        let mut script = self.0.lock().unwrap();
        assert!(admission.request_id.starts_with("riva-"));
        assert!(admission.prompt_token_ids.is_none() && admission.mm_features.is_none());
        let line = format!("admit: {}", sampling(&admission));
        script.log.push(line);
        match script.refusal {
            Some("capacity") => Err(SessionRefusal::Capacity.into()),
            Some(message) => Err(SessionRefusal::Unavailable {
                message: message.to_string(),
            }
            .into()),
            None => Ok(Box::new(ScriptedStream {
                script: Arc::clone(&self.0),
                ready: std::mem::take(&mut script.unsolicited),
            })),
        }
    }
}

#[async_trait]
impl EngineStream for ScriptedStream {
    async fn send(&mut self, input: EngineCoreRequest) -> Result<(), SessionFailure> {
        let mut script = self.script.lock().unwrap();
        let [feature] = &input.mm_features.as_ref().unwrap()[..] else {
            panic!("one audio item per unit");
        };
        assert!(feature.identifier.starts_with("unit-"));
        assert_eq!(feature.mm_hash.as_ref(), Some(&feature.identifier));
        assert_eq!(
            (feature.mm_position.offset, feature.mm_position.length),
            (0, 1)
        );
        let data = feature.data.as_ref().unwrap();
        let Some(MmKwargValue::Tensor(row)) = &data["audio"].data else {
            panic!("the audio item is a tensor");
        };
        let bytes = row.data.as_raw_view().unwrap();
        let value =
            |index: usize| f32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap());
        // Version, valid samples, geometry, final tail, locale row, reserved.
        let header: Vec<_> = (0..6).map(|slot| value(slot) as u32).collect();
        script.log.push(format!(
            "input: prompt {:?} row {:?} header {header:?} first sample {}",
            input.prompt_token_ids.as_ref().unwrap().to_u32_vec().unwrap(),
            row.shape,
            value(7),
        ));
        let answer = script.answers.pop_front().expect("an answer is scripted for the input");
        self.ready.push_back(answer);
        Ok(())
    }

    async fn close(&mut self, close: EngineCoreRequest) -> Result<(), SessionFailure> {
        let mut script = self.script.lock().unwrap();
        assert!(close.mm_features.is_none());
        script.log.push("close".to_string());
        self.ready.push_back(EngineCoreOutput {
            finish_reason: script.terminal.or(Some(EngineCoreFinishReason::Stop)),
            terminal: true,
            ..Default::default()
        });
        Ok(())
    }

    async fn next(&mut self) -> Result<Option<EngineCoreOutput>, SessionFailure> {
        if self.ready.is_empty() && self.script.lock().unwrap().idle_waits {
            return std::future::pending().await;
        }
        self.script.lock().unwrap().log.push("output".to_string());
        Ok(self.ready.pop_front())
    }
}

/// A completion report: each label with its confidence, at frame 0.
fn report(labels: &[(u32, f32)]) -> EngineCoreOutput {
    let values: Vec<f32> = labels.iter().flat_map(|(_, confidence)| [*confidence, 0.0]).collect();
    EngineCoreOutput {
        new_token_ids: labels.iter().map(|(label, _)| *label).collect(),
        new_token_values: (!labels.is_empty())
            .then(|| Box::new(WireNdArray::from_f32(vec![labels.len(), 2], values).unwrap())),
        finish_reason: Some(EngineCoreFinishReason::InputComplete),
        ..Default::default()
    }
}

fn factory(engine: &ScriptedEngine) -> NemotronFactory {
    factory_with(engine, false)
}

fn factory_with(engine: &ScriptedEngine, narrow_rows: bool) -> NemotronFactory {
    let pieces: Vec<String> = PIECES.iter().map(|piece| piece.to_string()).collect();
    let card = Card::read(
        &json!({
            "blank_token_id": BLANK,
            "num_lookahead_tokens": 0,
            "prompt_dictionary": {"auto": 0, "en-US": 3},
            "experimental_narrow_rows": narrow_rows,
        }),
        None,
    )
    .unwrap();
    let vocabulary = Vocabulary::from_pieces(&pieces, &[0]).unwrap();
    NemotronFactory::new(Arc::new(engine.clone()), card, vocabulary).unwrap()
}

fn scripted(answers: impl IntoIterator<Item = EngineCoreOutput>) -> ScriptedEngine {
    let engine = ScriptedEngine::default();
    engine.0.lock().unwrap().answers = answers.into_iter().collect();
    engine
}

fn options(locale: &str) -> OpenOptions {
    OpenOptions {
        locale: locale.to_string(),
        ..OpenOptions::default()
    }
}

fn texts(reports: &[SegmentReport]) -> Vec<String> {
    (reports.iter())
        .map(|report| {
            format!(
                "{:?} {:?} at {}",
                report.text, report.closed, report.processed_samples
            )
        })
        .collect()
}

fn log(engine: &ScriptedEngine) -> Vec<String> {
    std::mem::take(&mut engine.0.lock().unwrap().log)
}

async fn open(engine: &ScriptedEngine, options: OpenOptions) -> Box<dyn Session> {
    factory(engine).open(options).await.unwrap()
}

#[tokio::test]
async fn a_stream_sends_each_unit_and_reports_its_segments() {
    let engine = scripted([
        report(&[(2, 0.9), (3, 0.8)]),
        report(&[(4, 0.5), (5, 0.7), (EOU, 0.0)]),
        report(&[(7, 0.6)]),
    ]);
    let mut session = open(
        &engine,
        OpenOptions {
            word_time_offsets: true,
            endpointing: Some(Endpointing {
                stop_history_ms: Some(240),
                ..Endpointing::default()
            }),
            ..options("en-US")
        },
    )
    .await;

    let samples: Vec<f32> = (0..3000).map(|index| index as f32).collect();
    let mut reports = session.feed(&samples[..100], false).await.unwrap();
    assert!(reports.is_empty());
    reports.extend(session.feed(&samples[100..], false).await.unwrap());
    let words = reports[1].words.clone();
    reports.extend(session.finish().await.unwrap());

    expect_test::expect![[r#"
        [
            "\"hello\" None at 1280",
            "\"hello world\" Some(Model) at 2560",
            "\" a\" Some(Terminal) at 3000",
        ]
    "#]]
    .assert_debug_eq(&texts(&reports));
    expect_test::expect![[r#"
        Some(
            [
                WordTiming {
                    word: "hello",
                    start_ms: 0,
                    end_ms: 0,
                    confidence: 0.85,
                },
                WordTiming {
                    word: "world",
                    start_ms: 80,
                    end_ms: 80,
                    confidence: 0.6,
                },
            ],
        )
    "#]]
    .assert_debug_eq(&words);
    expect_test::expect![[r#"
        [
            "admit: temperature 0 eos Some(9) extra [endpoint_policy={\"mode\":\"window\",\"window_frames\":3} label_confidence=true]",
            "input: prompt [10] row [17927] header [3, 1280, 0, 0, 3, 0] first sample 0",
            "input: prompt [10] row [17927] header [3, 1280, 0, 0, 3, 0] first sample 1280",
            "output",
            "output",
            "input: prompt [10] row [17927] header [3, 440, 0, 1, 3, 0] first sample 2560",
            "close",
            "output",
            "output",
        ]
    "#]]
    .assert_debug_eq(&log(&engine));
}

// The frontend's own choice, as the Python frontend's: every Riva stream is
// opened with the cleanup rules, so no segment begins with punctuation.
#[tokio::test]
async fn a_stream_applies_the_cleanup_rules() {
    let engine = scripted([report(&[(6, 0.9), (2, 0.9), (3, 0.8)]), report(&[])]);
    let mut session = open(&engine, options("en-US")).await;
    let mut reports = session.feed(&vec![0.25; 1280], false).await.unwrap();
    reports.extend(session.finish().await.unwrap());
    expect_test::expect![[r#"
        [
            "\"hello\" None at 1280",
            "\"hello\" Some(Terminal) at 1280",
        ]
    "#]]
    .assert_debug_eq(&texts(&reports));
}

#[tokio::test]
async fn a_forced_boundary_pads_the_remainder_and_closes_the_segment() {
    let engine = scripted([report(&[(2, 0.9), (3, 0.8)]), report(&[])]);
    let mut session = open(&engine, options("auto")).await;
    let reports = session.feed(&[0.5; 700], true).await.unwrap();
    // Nothing is buffered, so a second boundary sends nothing.
    let again = session.feed(&[], true).await.unwrap();
    let last = session.finish().await.unwrap();

    expect_test::expect![[r#"
        [
            "\"hello\" None at 700",
            "\"hello\" Some(Forced) at 700",
            "\"\" Some(Forced) at 700",
            "\"\" Some(Terminal) at 700",
        ]
    "#]]
    .assert_debug_eq(&texts(&[reports, again, last].concat()));
    expect_test::expect![[r#"
        [
            "admit: temperature 0 eos Some(9) extra [endpoint_policy={\"mode\":\"window\",\"window_frames\":10}]",
            "input: prompt [10] row [17927] header [3, 1280, 0, 0, 0, 0] first sample 0.5",
            "output",
            "input: prompt [10] row [17927] header [3, 0, 0, 1, 0, 0] first sample 0",
            "close",
            "output",
            "output",
        ]
    "#]]
    .assert_debug_eq(&log(&engine));
}

/// With narrow rows every row of a stream, the padded unit and the final
/// tail included, holds the header and one unit of the server's geometry;
/// the reports are those of the fixed rows.
#[tokio::test]
async fn narrow_rows_send_one_unit_per_row() {
    let engine = scripted([report(&[(2, 0.9), (3, 0.8)]), report(&[])]);
    let mut session = factory_with(&engine, true).open(options("auto")).await.unwrap();
    let reports = session.feed(&[0.5; 700], true).await.unwrap();
    let last = session.finish().await.unwrap();

    expect_test::expect![[r#"
        [
            "\"hello\" None at 700",
            "\"hello\" Some(Forced) at 700",
            "\"\" Some(Terminal) at 700",
        ]
    "#]]
    .assert_debug_eq(&texts(&[reports, last].concat()));
    expect_test::expect![[r#"
        [
            "admit: temperature 0 eos Some(9) extra [endpoint_policy={\"mode\":\"window\",\"window_frames\":10}]",
            "input: prompt [10] row [1287] header [3, 1280, 0, 0, 0, 0] first sample 0.5",
            "output",
            "input: prompt [10] row [1287] header [3, 0, 0, 1, 0, 0] first sample 0",
            "close",
            "output",
            "output",
        ]
    "#]]
    .assert_debug_eq(&log(&engine));
}

#[tokio::test]
async fn inputs_wait_for_reports_at_the_engines_bound() {
    let engine = scripted((0..5).map(|_| report(&[])));
    let mut session =
        (factory(&engine).with_pending_inputs(2)).open(options("auto")).await.unwrap();
    session.feed(&[0.0; 1280 * 5], false).await.unwrap();
    let events: Vec<_> = (log(&engine).iter().skip(1))
        .map(|line| line.split(':').next().unwrap().to_string())
        .collect();
    assert_eq!(
        events.join(" "),
        "input input output input output input output input output output"
    );
}

#[tokio::test]
async fn a_request_the_model_cannot_serve_is_refused_before_the_engine_sees_it() {
    let engine = scripted([]);
    let factory = factory(&engine);
    let refused = |options| async { factory.open(options).await.err().unwrap() };

    let locale = refused(options("fr-FR")).await;
    assert_eq!(locale, SessionRefusal::Locale.into());
    let window = refused(OpenOptions {
        endpointing: Some(Endpointing {
            stop_history_ms: Some(6000),
            ..Endpointing::default()
        }),
        ..options("auto")
    })
    .await;
    expect_test::expect!["endpointing stop_history_ms 6000 is not supported for this model; the window holds at most 64 frames (5159 ms)"]
        .assert_eq(&window.to_string());
    assert!(log(&engine).is_empty());

    engine.0.lock().unwrap().refusal = Some("capacity");
    assert_eq!(
        refused(options("auto")).await,
        SessionRefusal::Capacity.into()
    );
}

#[tokio::test]
async fn an_engine_that_ends_or_breaks_the_stream_fails_the_session() {
    // The engine expires an idle stream with an aborted terminal output.
    let expired = EngineCoreOutput {
        finish_reason: Some(EngineCoreFinishReason::Abort),
        terminal: true,
        ..Default::default()
    };
    let mut session = open(&scripted([expired]), options("auto")).await;
    let failure = session.feed(&[0.0; 1280], false).await.unwrap_err();
    assert_eq!(failure, SessionFailure::Expired.into());

    // A label without its values breaks the report contract.
    let unvalued = EngineCoreOutput {
        new_token_values: None,
        ..report(&[(2, 0.9)])
    };
    let mut session = open(&scripted([unvalued]), options("auto")).await;
    let failure = session.feed(&[0.0; 1280], false).await.unwrap_err();
    expect_test::expect!["an output has 1 tokens and no token_values rows"]
        .assert_eq(&failure.to_string());

    // A label at a frame the unit does not have.
    let mut misplaced = report(&[(2, 0.9)]);
    misplaced.new_token_values = Some(Box::new(
        WireNdArray::from_f32(vec![1, 2], vec![0.9, 4.0]).unwrap(),
    ));
    let mut session = open(&scripted([misplaced]), options("auto")).await;
    let failure = session.feed(&[0.0; 1280], false).await.unwrap_err();
    expect_test::expect!["label 2 has frame 4.0, not an integer in [0, 1)"]
        .assert_eq(&failure.to_string());

    // The stream ends before the final tail's report.
    let engine = scripted([report(&[])]);
    engine.0.lock().unwrap().terminal = Some(EngineCoreFinishReason::Abort);
    let session = open(&engine, options("auto")).await;
    let failure = session.finish().await.unwrap_err();
    expect_test::expect!["the stream ended with 0 of its units unreported: Some(Abort)"]
        .assert_eq(&failure.to_string());
}

// @spec SESS-RT-001
#[tokio::test]
async fn a_realtime_transcription_returns_what_each_call_adds() {
    let engine = scripted([
        report(&[(2, 0.9), (3, 0.8)]),
        report(&[(4, 0.5), (5, 0.7), (6, 0.6)]),
        report(&[]),
    ]);
    engine.0.lock().unwrap().idle_waits = true;
    let dead = Arc::new(Mutex::new(false));
    let seen = Arc::clone(&dead);
    let model = NemotronRealtime::new(
        Arc::new(factory(&engine)),
        Arc::new(move || *seen.lock().unwrap() = true),
    );
    let languages: Vec<_> = [None, Some("en"), Some("en-US"), Some("de")]
        .map(|language| model.validate_language(language))
        .into();
    let refused = model.open(None, "names").await.err();
    let mut transcription = model.open(Some("en-US"), "").await.unwrap();
    let unit = vec![0.25; 1280];
    // Each engine output is one output of the transcription, while the
    // audio's end is still to come.
    let mut added = Vec::new();
    for _ in 0..2 {
        transcription.feed(unit.clone());
        added.push(transcription.next_output().await.unwrap());
    }
    transcription.end();
    let end = loop {
        match transcription.next_output().await.unwrap() {
            RealtimeOutput::End(end) => break end,
            text => added.push(text),
        }
    };
    let after = transcription.next_output().await.unwrap_err();
    expect_test::expect![[r#"
        (
            [
                Ok(
                    None,
                ),
                Ok(
                    Some(
                        "en-US",
                    ),
                ),
                Ok(
                    Some(
                        "en-US",
                    ),
                ),
                Err(
                    RealtimeError {
                        message: "language \"de\" has no locale in the served locale table",
                    },
                ),
            ],
            Some(
                RealtimeError {
                    message: "prompt is not supported for this model",
                },
            ),
            [
                Text(
                    RealtimeText {
                        text: "hello",
                        tokens: 2,
                    },
                ),
                Text(
                    RealtimeText {
                        text: " world.",
                        tokens: 3,
                    },
                ),
                Text(
                    RealtimeText {
                        text: "",
                        tokens: 0,
                    },
                ),
            ],
            RealtimeEnd {
                last: RealtimeText {
                    text: "",
                    tokens: 0,
                },
                prompt_tokens: 1,
            },
            RealtimeError {
                message: "the transcription has ended",
            },
            [
                "admit: temperature 0 eos Some(9) extra []",
                "input: prompt [10] row [17927] header [3, 1280, 0, 0, 3, 0] first sample 0.25",
                "output",
                "input: prompt [10] row [17927] header [3, 1280, 0, 0, 3, 0] first sample 0.25",
                "output",
                "input: prompt [10] row [17927] header [3, 0, 0, 1, 3, 0] first sample 0",
                "close",
                "output",
                "output",
            ],
        )
    "#]]
    .assert_debug_eq(&(languages, refused, added, end, after, log(&engine)));
    assert!(!*dead.lock().unwrap());
}

/// The outputs of a transcription until it ends or fails, as lines.
async fn outputs(transcription: &mut Box<dyn vllm_server::RealtimeTranscription>) -> Vec<String> {
    let mut lines = Vec::new();
    loop {
        match transcription.next_output().await {
            Ok(RealtimeOutput::Text(text)) => lines.push(format!("text {text:?}")),
            Ok(RealtimeOutput::End(end)) => {
                lines.push(format!("end {end:?}"));
                return lines;
            }
            Err(error) => {
                lines.push(format!("error {}", error.message));
                return lines;
            }
        }
    }
}

// One append that brings more units than the engine's bound on pending inputs
// admits still gives one output for each engine output.
#[tokio::test]
async fn a_realtime_transcription_reports_each_engine_output_at_the_bound() {
    let engine = scripted([
        report(&[(2, 0.9)]),
        report(&[]),
        report(&[(3, 0.8), (4, 0.5)]),
        report(&[]),
    ]);
    engine.0.lock().unwrap().idle_waits = true;
    let factory = factory(&engine).with_pending_inputs(1);
    let model = NemotronRealtime::new(Arc::new(factory), Arc::new(|| {}));
    let mut transcription = model.open(None, "").await.unwrap();
    transcription.feed(vec![0.25; 3 * 1280]);
    transcription.end();
    expect_test::expect![[r#"
        [
            "text RealtimeText { text: \"he\", tokens: 1 }",
            "text RealtimeText { text: \"\", tokens: 0 }",
            "text RealtimeText { text: \"llo wor\", tokens: 2 }",
            "text RealtimeText { text: \"\", tokens: 0 }",
            "end RealtimeEnd { last: RealtimeText { text: \"\", tokens: 0 }, prompt_tokens: 1 }",
        ]
    "#]]
    .assert_debug_eq(&outputs(&mut transcription).await);
}

// The engine expires a stream that waits for audio; the transcription reports
// it without more audio.
#[tokio::test]
async fn a_realtime_transcription_reports_an_idle_streams_end() {
    let engine = scripted([]);
    {
        let mut script = engine.0.lock().unwrap();
        script.idle_waits = true;
        script.unsolicited.push_back(EngineCoreOutput {
            finish_reason: Some(EngineCoreFinishReason::Abort),
            terminal: true,
            ..Default::default()
        });
    }
    let model = NemotronRealtime::new(Arc::new(factory(&engine)), Arc::new(|| {}));
    let mut transcription = model.open(None, "").await.unwrap();
    let ended = outputs(&mut transcription).await;
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert!(ended[0].starts_with("error "), "{ended:?}");
}
