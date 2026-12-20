// SPDX-License-Identifier: Apache-2.0

//! The served checkpoint's files as a session needs them.

use std::cell::RefCell;
use std::path::Path;

use anyhow::{Context as _, Result, bail};
use serde_json::Value;
use vllm_riva_nemotron::card::Card;
use vllm_riva_nemotron::vocabulary::Vocabulary;
use vllm_server::ServerConfig;
use vllm_text::backend::hf::{ModelFileSources, ModelSource, ResolvedModelFiles, TokenizerSource};
use vllm_tokenizer::{HuggingFaceTokenizer, Tokenizer as _, parse_checkpoint_json};

/// What a session factory reads of the checkpoint, once at startup.
#[derive(Debug)]
pub struct Checkpoint {
    pub card: Card,
    pub vocabulary: Vocabulary,
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    parse_checkpoint_json(&text).with_context(|| format!("failed to parse {}", path.display()))
}

impl Checkpoint {
    /// Resolve the files of the model the server serves, as the server
    /// resolves them, and read them. The tokenizer is read whether or not
    /// the server itself loads one.
    pub async fn resolve(config: &ServerConfig) -> Result<Self> {
        let mut files = ResolvedModelFiles::from_sources(&ModelFileSources {
            model: ModelSource {
                id: config.model.clone(),
                revision: config.revision.clone(),
            },
            tokenizer: config.tokenizer.clone(),
            hf_config: config.hf_config.clone(),
            skip_tokenizer_init: false,
            hf_token: config.hf_token.clone(),
        })
        .await
        .context("failed to resolve the checkpoint's files")?;
        files.apply_overrides(&config.hf_overrides)?;
        let Some(config_path) = &files.config_path else {
            bail!("the checkpoint has no config.json");
        };
        let Some(TokenizerSource::HuggingFace(tokenizer_path)) = &files.tokenizer else {
            bail!("the checkpoint has no tokenizer.json");
        };
        Self::read(
            config_path,
            files.processor_config_path.as_deref(),
            tokenizer_path,
        )
    }

    /// Read `config.json` (with the server's overrides applied),
    /// `processor_config.json` and `tokenizer.json`.
    pub fn read(config: &Path, processor: Option<&Path>, tokenizer: &Path) -> Result<Self> {
        let processor = processor.map(read_json).transpose()?;
        let card = Card::read(&read_json(config)?, processor.as_ref())?;
        // The plain `tokenizers` backend: its decoding is the one the
        // session's label texts are defined by.
        let tokenizer = HuggingFaceTokenizer::new_hf(tokenizer)
            .with_context(|| format!("failed to load {}", tokenizer.display()))?;
        let pieces: Vec<String> = (0..card.blank)
            .map(|id| tokenizer.id_to_token(id).unwrap_or_default())
            .collect();
        let special: Vec<u32> = (0..card.blank).filter(|id| tokenizer.is_special_id(*id)).collect();
        let decode_error = RefCell::new(None);
        let vocabulary = Vocabulary::build(card.blank as usize, &pieces, &special, |ids| {
            tokenizer.decode(ids, false).unwrap_or_else(|error| {
                decode_error.borrow_mut().get_or_insert(error);
                String::new()
            })
        });
        if let Some(error) = decode_error.into_inner() {
            return Err(error).context("the tokenizer failed to decode a label");
        }
        Ok(Self {
            card,
            vocabulary: vocabulary?,
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn write(directory: &Path, name: &str, value: Value) -> std::path::PathBuf {
        let path = directory.join(name);
        std::fs::write(&path, value.to_string()).unwrap();
        path
    }

    fn tokenizer(pieces: &[&str]) -> Value {
        let metaspace = json!({
            "type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true,
        });
        let vocab: serde_json::Map<_, _> = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| (piece.to_string(), json!(id)))
            .collect();
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": 0, "content": "<unk>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true,
            }],
            "normalizer": null,
            "pre_tokenizer": metaspace,
            "post_processor": null,
            "decoder": metaspace,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
        })
    }

    #[test]
    fn a_checkpoint_directory_gives_the_card_and_the_label_texts() {
        let directory = tempfile::tempdir().unwrap();
        let pieces = ["<unk>", "▁", "▁he", "llo", ",", "<blank>"];
        let config = write(
            directory.path(),
            "config.json",
            json!({
                "blank_token_id": 5,
                "vocab_size": 6,
                "time_step_limit": [0.0, 1.0],
                "encoder_config": {"default_num_lookahead_tokens": 1},
            }),
        );
        let processor = write(
            directory.path(),
            "processor_config.json",
            json!({"prompt_dictionary": {"en-US": 2}}),
        );
        let tokenizer = write(directory.path(), "tokenizer.json", tokenizer(&pieces));

        let checkpoint = Checkpoint::read(&config, Some(&processor), &tokenizer).unwrap();
        assert_eq!(checkpoint.card.right_context, 1);
        assert_eq!(checkpoint.card.default_locale(), Some("en-US"));
        let vocabulary = &checkpoint.vocabulary;
        let texts: Vec<_> = (0..vocabulary.blank())
            .map(|id| {
                (
                    vocabulary.kind(id).unwrap(),
                    vocabulary.lead(id),
                    vocabulary.follow(id),
                )
            })
            .collect();
        expect_test::expect![[r#"
            [
                (
                    Special,
                    "",
                    "",
                ),
                (
                    Space,
                    "",
                    " ",
                ),
                (
                    Content,
                    "he",
                    " he",
                ),
                (
                    Content,
                    "llo",
                    "llo",
                ),
                (
                    Punct,
                    ",",
                    ",",
                ),
            ]
        "#]]
        .assert_debug_eq(&texts);
    }

    #[test]
    fn a_checkpoint_without_its_locale_table_is_refused() {
        let directory = tempfile::tempdir().unwrap();
        let config = write(
            directory.path(),
            "config.json",
            json!({"blank_token_id": 2, "num_lookahead_tokens": 0}),
        );
        let tokenizer = write(
            directory.path(),
            "tokenizer.json",
            tokenizer(&["<unk>", "a"]),
        );
        let error = Checkpoint::read(&config, None, &tokenizer).unwrap_err();
        expect_test::expect!["the checkpoint has no prompt_dictionary locale table"]
            .assert_eq(&error.to_string());
    }
}
