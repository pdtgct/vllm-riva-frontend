// SPDX-License-Identifier: Apache-2.0

//! What a session reads of the served checkpoint.
//!
//! The facts come from the checkpoint's `config.json`, after the server's
//! `--hf-overrides`, and its `processor_config.json`. Both the published card
//! and a configuration already translated for serving are read: the card
//! names the blank label and its default lookahead, and the model's control
//! tokens follow the blank.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::options::{DEFAULT_STOP_HISTORY_MS, MAX_WINDOW_FRAMES};
use crate::packer::NARROW_ROWS_KEY;
use crate::timebase::FrameGeometry;

/// The right contexts the model implements, in geometry-index order. The
/// geometry index is the position in this table and the value a unit's
/// header carries.
pub const RIGHT_CONTEXTS: [u32; 5] = [0, 1, 3, 6, 13];

/// The most labels one encoder frame emits.
const MAX_SYMBOLS_PER_STEP: u32 = 10;
/// The model's row bound: the most tokens one unit emits in any geometry,
/// which is the widest geometry's `right_context + 1` encoder frames of at
/// most [`MAX_SYMBOLS_PER_STEP`] labels each and one optional
/// end-of-utterance token. The model emits no park token.
pub const MAX_EMISSION_TOKENS: u32 = (RIGHT_CONTEXTS[4] + 1) * MAX_SYMBOLS_PER_STEP + 1;

/// The stream chunk carrier's offset from the blank label.
const CARRIER_OFFSET: u32 = 2;
/// The end-of-utterance token's offset from the blank label.
const EOU_OFFSET: u32 = 3;

/// The pre-encode prefix width `P` of the geometry with this right context.
fn prefix_frames(right_context: u32) -> u32 {
    if right_context == 0 { 8 } else { 9 }
}

/// The checkpoint cannot be served by this session.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct CardRefused {
    pub message: String,
}

fn refused<T>(message: impl Into<String>) -> Result<T, CardRefused> {
    Err(CardRefused {
        message: message.into(),
    })
}

/// The served checkpoint's facts, read once at startup.
#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    /// The first control token: every ID below it is a label.
    pub blank: u32,
    /// The one-token prompt of a stream unit.
    pub carrier_token_id: u32,
    pub eou_token_id: u32,
    /// The server's one lookahead, in encoder frames.
    pub right_context: u32,
    /// The value a unit's header carries for the server's geometry.
    pub geometry_index: u32,
    /// Locale names to rows of the model's prompt table. Several names may
    /// share a row.
    pub locales: BTreeMap<String, u32>,
    /// The server's detector window `T` in frames, or `None`: endpointing is
    /// disabled unless a stream sets a window.
    pub default_window_frames: Option<u32>,
    /// Whether a row holds one unit of the server's geometry, not the widest
    /// unit (`experimental_narrow_rows`, off unless the configuration sets
    /// it).
    pub narrow_rows: bool,
}

fn as_u32(value: &Value) -> Option<u32> {
    value.as_u64().and_then(|value| u32::try_from(value).ok())
}

impl Card {
    /// Read the facts from `config` (`config.json` with the server's
    /// overrides applied) and `processor` (`processor_config.json`).
    pub fn read(config: &Value, processor: Option<&Value>) -> Result<Self, CardRefused> {
        let Some(blank) = config.get("blank_token_id").and_then(as_u32) else {
            return refused("config.json has no integer blank_token_id");
        };
        let control = |name: &str, offset: u32| match config.get(name) {
            None => Ok(blank + offset),
            Some(value) if as_u32(value) == Some(blank + offset) => Ok(blank + offset),
            Some(value) => refused(format!(
                "{name} must be blank + {offset} = {}, got {value}",
                blank + offset
            )),
        };
        let right_context = Self::right_context(config)?;
        let geometry_index = (RIGHT_CONTEXTS.iter())
            .position(|right| *right == right_context)
            .expect("the lookahead is an implemented right context")
            as u32;
        let card = Self {
            blank,
            carrier_token_id: control("audio_chunk_token_id", CARRIER_OFFSET)?,
            eou_token_id: control("eou_token_id", EOU_OFFSET)?,
            right_context,
            geometry_index,
            locales: Self::locales(config, processor)?,
            default_window_frames: None,
            narrow_rows: match config.get(NARROW_ROWS_KEY) {
                None => false,
                Some(Value::Bool(narrow)) => *narrow,
                Some(value) => {
                    return refused(format!(
                        "{NARROW_ROWS_KEY} must be true or false, got {value}"
                    ));
                }
            },
        };
        let Some(frame_ms) = card.geometry().frame_ms() else {
            return refused("the encoder frame is not a whole number of milliseconds");
        };
        Ok(Self {
            default_window_frames: default_window(
                config.get("endpoint_stop_history_ms"),
                frame_ms,
            )?,
            ..card
        })
    }

    /// The server's one lookahead: `num_lookahead_tokens` when the
    /// configuration has it, the card's default otherwise. A present value is
    /// used as it stands.
    fn right_context(config: &Value) -> Result<u32, CardRefused> {
        let implemented =
            || RIGHT_CONTEXTS.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
        let candidates = [
            ("num_lookahead_tokens", config.get("num_lookahead_tokens")),
            (
                "card_default_num_lookahead_tokens",
                config.get("card_default_num_lookahead_tokens"),
            ),
            (
                "encoder_config.default_num_lookahead_tokens",
                config.pointer("/encoder_config/default_num_lookahead_tokens"),
            ),
        ];
        for (field, value) in candidates {
            let Some(value) = value else {
                continue;
            };
            return match as_u32(value).filter(|right| RIGHT_CONTEXTS.contains(right)) {
                Some(right) => Ok(right),
                None => refused(format!(
                    "{field} {value} is not an implemented right context (one of {})",
                    implemented()
                )),
            };
        }
        refused(format!(
            "the server's lookahead is not set: the configuration has neither \
             num_lookahead_tokens nor a card default. Set it with --hf-overrides \
             '{{\"num_lookahead_tokens\": <N>}}', N one of {}",
            implemented()
        ))
    }

    fn locales(
        config: &Value,
        processor: Option<&Value>,
    ) -> Result<BTreeMap<String, u32>, CardRefused> {
        let stored = config.get("prompt_dictionary");
        let published = processor.and_then(|processor| processor.get("prompt_dictionary"));
        if let (Some(stored), Some(published)) = (stored, published)
            && stored != published
        {
            return refused(
                "prompt_dictionary stored in the configuration differs from \
                 processor_config.json",
            );
        }
        let Some(table) = stored.or(published).and_then(Value::as_object) else {
            return refused("the checkpoint has no prompt_dictionary locale table");
        };
        if table.is_empty() {
            return refused("prompt_dictionary must be a non-empty locale table");
        }
        (table.iter())
            .map(|(locale, row)| match as_u32(row) {
                Some(row) if !locale.is_empty() => Ok((locale.clone(), row)),
                _ => refused(format!(
                    "prompt_dictionary row of {locale:?} must be a non-negative integer, got {row}"
                )),
            })
            .collect()
    }

    /// The front end and subsampling of the server's geometry.
    pub fn geometry(&self) -> FrameGeometry {
        FrameGeometry::new(self.right_context, prefix_frames(self.right_context))
    }

    /// The locale of a request that names none: `auto` when the table has it,
    /// else its only locale.
    /// The locale a request's language selects: the locale of that name,
    /// else the language's locales when they share one row of the prompt
    /// table.
    pub fn language_locale(&self, language: &str) -> Result<&str, String> {
        if let Some((name, _)) = self.locales.get_key_value(language) {
            return Ok(name);
        }
        let mut candidates =
            self.locales.iter().filter(|(name, _)| locale_language(name) == Some(language));
        let Some((first, row)) = candidates.next() else {
            return Err(format!(
                "language {language:?} has no locale in the served locale table"
            ));
        };
        if candidates.any(|(_, other)| other != row) {
            return Err(format!(
                "language {language:?} has locales on several prompt rows and no locale named \
                 for it"
            ));
        }
        Ok(first)
    }

    pub fn default_locale(&self) -> Option<&str> {
        if self.locales.contains_key("auto") {
            return Some("auto");
        }
        match self.locales.len() {
            1 => self.locales.keys().next().map(String::as_str),
            _ => None,
        }
    }
}

/// The language of a locale name: the lowercase letters before the first `-`
/// or uppercase letter, when there are two or three of them. `auto` has none.
fn locale_language(name: &str) -> Option<&str> {
    let end = name.find(|c: char| c == '-' || c.is_uppercase()).unwrap_or(name.len());
    let letters = &name[..end];
    let lowercase = letters.bytes().all(|byte| byte.is_ascii_lowercase());
    ((2..=3).contains(&letters.len()) && lowercase).then_some(letters)
}

/// The server's `stop_history` setting: a positive number of milliseconds
/// whose window fits the model, or `"disabled"`. Returns `T`, or `None` for
/// endpointing disabled.
fn default_window(value: Option<&Value>, frame_ms: u32) -> Result<Option<u32>, CardRefused> {
    let milliseconds = match value {
        None | Some(Value::Null) => f64::from(DEFAULT_STOP_HISTORY_MS),
        Some(Value::String(text)) if text.trim().eq_ignore_ascii_case("disabled") => {
            return Ok(None);
        }
        Some(value) => {
            let number = match value {
                Value::Number(number) => number.as_f64(),
                Value::String(text) => text.trim().parse().ok(),
                _ => None,
            };
            match number.filter(|number| number.is_finite() && *number > 0.0) {
                Some(number) => number,
                None => {
                    return refused(format!(
                        "the default stop_history must be a positive number of milliseconds \
                         or \"disabled\", not {value}"
                    ));
                }
            }
        }
    };
    // Halves round up, as `window_frames` does for whole milliseconds.
    let frames = ((milliseconds / f64::from(frame_ms) + 0.5).floor() as u32).max(1);
    if frames > MAX_WINDOW_FRAMES {
        return refused(format!(
            "the default stop_history {milliseconds} ms needs a window of {frames} frames; the \
             model holds at most {MAX_WINDOW_FRAMES}"
        ));
    }
    Ok(Some(frames))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn published() -> (Value, Value) {
        (
            json!({
                "blank_token_id": 13087,
                "vocab_size": 13088,
                "encoder_config": {"default_num_lookahead_tokens": 6},
            }),
            json!({"prompt_dictionary": {"auto": 0, "en-US": 1, "en": 1}}),
        )
    }

    #[test]
    fn the_published_card_gives_the_control_tokens_and_the_default_geometry() {
        let (config, processor) = published();
        let card = Card::read(&config, Some(&processor)).unwrap();
        expect_test::expect![[r#"
            Card {
                blank: 13087,
                carrier_token_id: 13089,
                eou_token_id: 13090,
                right_context: 6,
                geometry_index: 3,
                locales: {
                    "auto": 0,
                    "en": 1,
                    "en-US": 1,
                },
                default_window_frames: Some(
                    10,
                ),
                narrow_rows: false,
            }
        "#]]
        .assert_debug_eq(&card);
        assert_eq!(card.default_locale(), Some("auto"));
        assert_eq!(card.geometry().unit_samples(), 8960);
    }

    #[test]
    fn overrides_select_the_lookahead_and_the_default_window() {
        let (mut config, processor) = published();
        config["num_lookahead_tokens"] = json!(0);
        config["endpoint_stop_history_ms"] = json!("disabled");
        let card = Card::read(&config, Some(&processor)).unwrap();
        assert_eq!((card.right_context, card.geometry_index), (0, 0));
        assert_eq!(card.geometry().prefix_frames, 8);
        assert_eq!(card.default_window_frames, None);

        config["endpoint_stop_history_ms"] = json!(4500);
        assert_eq!(
            Card::read(&config, Some(&processor)).unwrap().default_window_frames,
            Some(56)
        );
    }

    #[test]
    fn narrow_rows_are_off_unless_the_configuration_sets_them() {
        let read = |value: Option<Value>| {
            let (mut config, processor) = published();
            if let Some(value) = value {
                config["experimental_narrow_rows"] = value;
            }
            Card::read(&config, Some(&processor)).map(|card| card.narrow_rows)
        };
        assert_eq!(read(None), Ok(false));
        assert_eq!(read(Some(json!(false))), Ok(false));
        assert_eq!(read(Some(json!(true))), Ok(true));
        assert_eq!(
            read(Some(json!(1))).unwrap_err().message,
            "experimental_narrow_rows must be true or false, got 1"
        );
    }

    #[test]
    fn a_checkpoint_the_session_cannot_serve_is_refused() {
        let refusal = |edit: &dyn Fn(&mut Value, &mut Value)| {
            let (mut config, mut processor) = published();
            edit(&mut config, &mut processor);
            Card::read(&config, Some(&processor)).unwrap_err().message
        };
        expect_test::expect![[r#"
            [
                "config.json has no integer blank_token_id",
                "num_lookahead_tokens 2 is not an implemented right context (one of 0, 1, 3, 6, 13)",
                "the server's lookahead is not set: the configuration has neither num_lookahead_tokens nor a card default. Set it with --hf-overrides '{\"num_lookahead_tokens\": <N>}', N one of 0, 1, 3, 6, 13",
                "eou_token_id must be blank + 3 = 13090, got 7",
                "prompt_dictionary stored in the configuration differs from processor_config.json",
                "the checkpoint has no prompt_dictionary locale table",
                "the default stop_history must be a positive number of milliseconds or \"disabled\", not 0",
                "the default stop_history 5160 ms needs a window of 65 frames; the model holds at most 64",
            ]
        "#]]
        .assert_debug_eq(&[
            refusal(&|config, _| config["blank_token_id"] = json!("x")),
            refusal(&|config, _| config["num_lookahead_tokens"] = json!(2)),
            refusal(&|config, _| config["encoder_config"] = json!({})),
            refusal(&|config, _| config["eou_token_id"] = json!(7)),
            refusal(&|config, _| config["prompt_dictionary"] = json!({"en": 3})),
            refusal(&|_, processor| *processor = json!({})),
            refusal(&|config, _| config["endpoint_stop_history_ms"] = json!(0)),
            refusal(&|config, _| config["endpoint_stop_history_ms"] = json!(5160)),
        ]);
    }
}
