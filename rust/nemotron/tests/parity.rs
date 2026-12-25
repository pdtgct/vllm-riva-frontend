// SPDX-License-Identifier: Apache-2.0

//! Replays `data/segments.json`, which `data/generate_segments.py` records
//! from the model plugin's Python session modules, and requires the same
//! vocabulary, frame counts and segment reports.

use std::sync::Arc;

use serde::Deserialize;
use vllm_riva_frontend::session::{CloseReason, SegmentReport};
use vllm_riva_nemotron::segments::{
    LabelValues, PunctRunKeep, ReportRejected, Segmenter, TextOptions, UnitFrames,
};
use vllm_riva_nemotron::timebase::FrameGeometry;
use vllm_riva_nemotron::vocabulary::{Kind, Vocabulary};

#[derive(Deserialize)]
struct Fixture {
    pieces: Vec<String>,
    special_ids: Vec<u32>,
    eou: u32,
    vocabulary: ExpectedVocabulary,
    kind_names: std::collections::HashMap<String, String>,
    geometries: Vec<ExpectedGeometry>,
    scenarios: Vec<Scenario>,
}

#[derive(Deserialize)]
struct ExpectedVocabulary {
    kinds: Vec<u32>,
    lead: Vec<String>,
    follow: Vec<String>,
    marks: String,
    space_id: Option<u32>,
    cjk: Vec<bool>,
}

#[derive(Deserialize)]
struct ExpectedGeometry {
    right_context: u32,
    prefix_frames: u32,
    frame_ms: u32,
    cadence_frames: u32,
    unit_samples: u32,
    regular: u32,
    final_tail: Vec<(u32, u32)>,
    padded_frames: Vec<(u32, u32)>,
}

#[derive(Deserialize)]
struct Scenario {
    options: Options,
    limits: Limits,
    steps: Vec<Step>,
}

#[derive(Deserialize)]
struct Options {
    words: bool,
    cleanup: bool,
    strip: bool,
    leading_space: bool,
    run_keep: String,
}

#[derive(Deserialize)]
struct Limits {
    text: usize,
    labels: usize,
}

#[derive(Deserialize)]
struct Step {
    op: String,
    #[serde(default)]
    ids: Vec<u32>,
    /// Confidence and frame; a `null` frame is NaN.
    #[serde(default)]
    values: Vec<(f32, Option<f32>)>,
    unit: Option<Unit>,
    report: Option<ExpectedReport>,
    error: Option<ExpectedError>,
}

#[derive(Deserialize)]
struct Unit {
    n_u: u32,
    real_samples: u32,
    padded_b: Option<u32>,
    final_tail: bool,
}

#[derive(Deserialize)]
struct ExpectedReport {
    generation: u32,
    text: String,
    reason: Option<String>,
    processed_samples: u64,
    words: Option<Vec<ExpectedWord>>,
}

#[derive(Deserialize)]
struct ExpectedWord {
    word: String,
    start_ms: u32,
    end_ms: u32,
    confidence: f64,
}

#[derive(Deserialize)]
struct ExpectedError {
    reason: String,
    message: String,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("data/segments.json")).unwrap()
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Content => "content",
        Kind::Space => "space",
        Kind::Punct => "punct",
        Kind::Special => "special",
    }
}

#[test]
fn the_vocabulary_matches_the_python_session() {
    let fixture = fixture();
    let vocabulary = Vocabulary::from_pieces(&fixture.pieces, &fixture.special_ids).unwrap();
    let expected = &fixture.vocabulary;
    assert_eq!(vocabulary.blank() as usize, expected.kinds.len());
    for id in 0..vocabulary.blank() {
        let index = id as usize;
        let kind = kind_name(vocabulary.kind(id).unwrap());
        assert_eq!(
            kind,
            fixture.kind_names[&expected.kinds[index].to_string()],
            "kind of {id}"
        );
        assert_eq!(vocabulary.lead(id), expected.lead[index], "lead of {id}");
        assert_eq!(
            vocabulary.follow(id),
            expected.follow[index],
            "follow of {id}"
        );
        assert_eq!(vocabulary.is_cjk(id), expected.cjk[index], "cjk of {id}");
    }
    assert_eq!(
        vocabulary.marks().iter().collect::<String>(),
        expected.marks
    );
    assert_eq!(vocabulary.space_id(), expected.space_id);
}

#[test]
fn frame_counts_match_the_python_session() {
    for expected in fixture().geometries {
        let geometry = FrameGeometry::new(expected.right_context, expected.prefix_frames);
        assert_eq!(geometry.frame_ms(), Some(expected.frame_ms));
        assert_eq!(geometry.cadence_frames(), expected.cadence_frames);
        assert_eq!(geometry.unit_samples(), expected.unit_samples);
        assert_eq!(geometry.regular(), expected.regular);
        for (valid, frames) in expected.final_tail {
            assert_eq!(geometry.final_tail(valid), frames, "final tail of {valid}");
        }
        for (real, frames) in expected.padded_frames {
            assert_eq!(
                geometry.padded_frames(real),
                frames,
                "padded frames of {real}"
            );
        }
    }
}

fn check_report(actual: &SegmentReport, generation: u32, expected: &ExpectedReport, at: &str) {
    assert_eq!(generation, expected.generation, "generation at {at}");
    assert_eq!(actual.text, expected.text, "text at {at}");
    let reason = actual.closed.map(|reason| match reason {
        CloseReason::Model => "model",
        CloseReason::Forced => "forced",
        CloseReason::Terminal => "terminal",
    });
    assert_eq!(reason, expected.reason.as_deref(), "reason at {at}");
    assert_eq!(
        actual.processed_samples, expected.processed_samples,
        "samples at {at}"
    );
    assert_eq!(
        actual.words.is_some(),
        expected.words.is_some(),
        "words at {at}"
    );
    let (Some(actual), Some(expected)) = (&actual.words, &expected.words) else {
        return;
    };
    assert_eq!(actual.len(), expected.len(), "word count at {at}");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.word, expected.word, "word at {at}");
        assert_eq!(
            actual.start_ms, expected.start_ms,
            "start of {} at {at}",
            actual.word
        );
        assert_eq!(
            actual.end_ms, expected.end_ms,
            "end of {} at {at}",
            actual.word
        );
        assert_eq!(
            actual.confidence, expected.confidence as f32,
            "confidence of {} at {at}",
            actual.word
        );
    }
}

#[test]
fn segment_reports_match_the_python_session() {
    let fixture = fixture();
    let vocabulary =
        Arc::new(Vocabulary::from_pieces(&fixture.pieces, &fixture.special_ids).unwrap());
    let mut reports = 0;
    for (index, scenario) in fixture.scenarios.iter().enumerate() {
        let options = TextOptions {
            words: scenario.options.words,
            cleanup: scenario.options.cleanup,
            strip: scenario.options.strip,
            leading_space: scenario.options.leading_space,
            run_keep: match scenario.options.run_keep.as_str() {
                "first" => PunctRunKeep::First,
                "last" => PunctRunKeep::Last,
                other => panic!("run_keep {other}"),
            },
        };
        let mut segmenter = Segmenter::new(vocabulary.clone(), fixture.eou, 80, 1280, options)
            .with_limits(scenario.limits.text, scenario.limits.labels);
        for (number, step) in scenario.steps.iter().enumerate() {
            let at = format!("scenario {index} step {number}");
            let generation = segmenter.generation();
            let actual = match step.op.as_str() {
                "force" => Ok(Some(segmenter.force())),
                "terminal" => Ok(Some(segmenter.terminal())),
                "take" => {
                    let unit = step.unit.as_ref().unwrap();
                    let values: Vec<LabelValues> = (step.values.iter())
                        .map(|(confidence, frame)| LabelValues {
                            confidence: *confidence,
                            frame: frame.unwrap_or(f32::NAN),
                        })
                        .collect();
                    segmenter.take(
                        &step.ids,
                        &values,
                        UnitFrames {
                            n_u: unit.n_u,
                            real_samples: unit.real_samples,
                            padded_b: unit.padded_b,
                            final_tail: unit.final_tail,
                        },
                    )
                }
                other => panic!("op {other}"),
            };
            match (actual, &step.error) {
                (Err(rejected), Some(expected)) => {
                    let (reason, message) = match &rejected {
                        ReportRejected::Abnormal { message } => ("abnormal_end", message),
                        ReportRejected::OutputCapacity { message } => ("output_capacity", message),
                    };
                    assert_eq!(reason, expected.reason, "reason at {at}");
                    assert_eq!(message, &expected.message, "message at {at}");
                }
                (Ok(actual), None) => {
                    assert_eq!(actual.is_some(), step.report.is_some(), "report at {at}");
                    if let (Some(actual), Some(expected)) = (&actual, &step.report) {
                        check_report(actual, generation, expected, &at);
                        reports += 1;
                    }
                }
                (Err(rejected), None) => panic!("unexpected {rejected:?} at {at}"),
                (Ok(_), Some(expected)) => panic!("expected {} at {at}", expected.message),
            }
        }
    }
    assert!(reports > 500, "the fixture exercises {reports} reports");
}
