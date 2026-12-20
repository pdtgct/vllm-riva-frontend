// SPDX-License-Identifier: Apache-2.0

//! The served tokenizer as the session reads labels: kinds, text and checks.
//!
//! The session decodes each segment's text from its own labels, so it needs,
//! for every label ID below `blank`, the label's kind and the text the
//! tokenizer decodes for it. This module reads both once, when the factory is
//! built, and checks the tokenizer precondition: no piece may split a
//! character, so every piece decodes to whole characters and a segment's text
//! is the concatenation of its pieces' texts.

use std::collections::BTreeSet;

use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory as _};

/// The word-start marker of a Metaspace (SentencePiece) vocabulary.
pub const WORD_START: char = '▁';

/// Label kinds, over IDs below `blank`. Every ID at or above `blank` is a
/// control token of the model (`blank` to `blank + 5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Content,
    Space,
    Punct,
    Special,
}

/// The served tokenizer fails the session's precondition.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerRefused {
    #[error("the tokenizer has {pieces} pieces below blank {blank}")]
    TooFewPieces { pieces: usize, blank: usize },
    #[error(
        "a tokenizer with byte-fallback pieces is not supported for this model: piece {piece:?} \
         at ID {id}"
    )]
    BytePiece { piece: String, id: usize },
    #[error(
        "a tokenizer with byte-fallback pieces is not supported for this model: ID {id} decodes \
         to {text:?}"
    )]
    SplitCharacter { id: usize, text: String },
    #[error(
        "the tokenizer's decoding of a label depends on the labels after it (ID {id}); this \
         decoder is not supported for this model"
    )]
    ContextDependent { id: usize },
}

fn is_cjk_char(char: char) -> bool {
    matches!(
        char as u32,
        0x3040..=0x309F // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x31F0..=0x31FF // Katakana phonetic extensions
        | 0xFF66..=0xFF9F // halfwidth Katakana
        | 0x3400..=0x4DBF // Han extension A
        | 0x4E00..=0x9FFF // Han
        | 0xF900..=0xFAFF // Han compatibility
        | 0x20000..=0x3134F // Han extensions B to G
    )
}

fn body(piece: &str) -> &str {
    piece.strip_prefix(WORD_START).unwrap_or(piece)
}

/// A Han, Hiragana or Katakana piece: a word by itself.
fn is_cjk_piece(piece: &str) -> bool {
    let body = body(piece);
    !body.is_empty() && body.chars().all(is_cjk_char)
}

/// `<0x41>`: a byte-fallback piece.
fn is_byte_piece(piece: &str) -> bool {
    (piece.strip_prefix("<0x").and_then(|rest| rest.strip_suffix('>')))
        .is_some_and(|hex| hex.len() == 2 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
}

/// Pieces NeMo's punctuation extraction treats as special and skips
/// (`tokenizer_utils.extract_punctuation_from_vocab`): `[…]`, `<…>`, `##…`,
/// `▁…` and whitespace.
fn nemo_skips(piece: &str) -> bool {
    let wrapped = |open: char, close: char| {
        piece.len() >= 2 && piece.starts_with(open) && piece.ends_with(close)
    };
    wrapped('[', ']')
        || wrapped('<', '>')
        || piece.starts_with("##")
        || piece.starts_with(WORD_START)
        || piece.chars().all(char::is_whitespace)
}

/// NeMo's model punctuation set: every character of Unicode category P in a
/// piece that is not a special token and that NeMo does not skip (no leading
/// `▁`), minus the apostrophe, which NeMo excludes
/// (`asr_inference_wrapper.supported_punctuation`).
fn punctuation_marks(pieces: &[String], special: &[bool]) -> BTreeSet<char> {
    (pieces.iter().zip(special))
        .filter(|(piece, special)| !**special && !nemo_skips(piece))
        .flat_map(|(piece, _)| piece.chars())
        .filter(|char| {
            char.general_category_group() == GeneralCategoryGroup::Punctuation && *char != '\''
        })
        .collect()
}

/// Label kinds and texts for IDs `0 … blank − 1`.
///
/// `lead[i]` is the tokenizer's decoding of label `i` alone, as the first
/// label of a text; `follow[i]` is the text label `i` adds after another
/// label. A segment's text is `lead[first] + follow[second] + …`.
#[derive(Debug, Clone, PartialEq)]
pub struct Vocabulary {
    pieces: Vec<String>,
    kinds: Vec<Kind>,
    cjk: Vec<bool>,
    lead: Vec<String>,
    follow: Vec<String>,
    marks: BTreeSet<char>,
    space_id: Option<u32>,
}

impl Vocabulary {
    /// Read kinds and texts from `pieces` (ID order, at least `blank` of
    /// them) and `decode`, the tokenizer's decoding of a list of IDs with
    /// special tokens kept, and check the tokenizer precondition.
    // @spec SESS-TOK-001
    pub fn build(
        blank: usize,
        pieces: &[String],
        special_ids: &[u32],
        decode: impl Fn(&[u32]) -> String,
    ) -> Result<Self, TokenizerRefused> {
        if pieces.len() < blank {
            return Err(TokenizerRefused::TooFewPieces {
                pieces: pieces.len(),
                blank,
            });
        }
        let pieces = pieces[..blank].to_vec();
        let mut special = vec![false; blank];
        for id in special_ids {
            if let Some(special) = special.get_mut(*id as usize) {
                *special = true;
            }
        }
        if let Some((id, piece)) = pieces.iter().enumerate().find(|(_, p)| is_byte_piece(p)) {
            return Err(TokenizerRefused::BytePiece {
                piece: piece.clone(),
                id,
            });
        }
        let marks = punctuation_marks(&pieces, &special);
        let kinds: Vec<Kind> = (pieces.iter().zip(&special))
            .map(|(piece, special)| {
                let body = body(piece);
                if *special {
                    Kind::Special
                } else if piece.chars().eq([WORD_START]) {
                    Kind::Space
                } else if !body.is_empty() && body.chars().all(|char| marks.contains(&char)) {
                    Kind::Punct
                } else {
                    Kind::Content
                }
            })
            .collect();
        let cjk = (pieces.iter().zip(&special))
            .map(|(piece, special)| !*special && is_cjk_piece(piece))
            .collect();
        // The label every other label is decoded after: a content label that
        // does not begin a word, so that its own text is a stable prefix.
        let anchor = (0..blank)
            .find(|id| kinds[*id] == Kind::Content && !pieces[*id].starts_with(WORD_START))
            .or_else(|| (0..blank).find(|id| !special[*id]));
        let prefix = anchor.map(|anchor| decode(&[anchor as u32])).unwrap_or_default();
        let mut lead = vec![String::new(); blank];
        let mut follow = vec![String::new(); blank];
        for id in (0..blank).filter(|id| !special[*id]) {
            let alone = decode(&[id as u32]);
            if alone.contains('\u{FFFD}') {
                return Err(TokenizerRefused::SplitCharacter { id, text: alone });
            }
            let anchor = anchor.expect("a label that is not special exists");
            let pair = decode(&[anchor as u32, id as u32]);
            let Some(after) = pair.strip_prefix(&prefix) else {
                return Err(TokenizerRefused::ContextDependent { id });
            };
            follow[id] = after.to_string();
            lead[id] = alone;
        }
        let space_id = kinds.iter().position(|kind| *kind == Kind::Space).map(|id| id as u32);
        Ok(Self {
            pieces,
            kinds,
            cjk,
            lead,
            follow,
            marks,
            space_id,
        })
    }

    /// A vocabulary whose tokenizer decodes as Metaspace with
    /// `prepend_scheme` `always`: `▁` becomes a space and the first piece's
    /// leading space is dropped. For tests and synthetic cards.
    pub fn from_pieces(pieces: &[String], special_ids: &[u32]) -> Result<Self, TokenizerRefused> {
        Self::build(pieces.len(), pieces, special_ids, |ids| {
            let text: String = ids.iter().map(|id| pieces[*id as usize].as_str()).collect();
            let text = text.replace(WORD_START, " ");
            text.strip_prefix(' ').map(str::to_string).unwrap_or(text)
        })
    }

    /// The first control token: every ID below it is a label.
    pub fn blank(&self) -> u32 {
        self.kinds.len() as u32
    }

    /// The label kind, or `None` for a control token or an ID outside the
    /// vocabulary.
    pub fn kind(&self, token_id: u32) -> Option<Kind> {
        self.kinds.get(token_id as usize).copied()
    }

    pub fn starts_with_space(&self, token_id: u32) -> bool {
        self.pieces[token_id as usize].starts_with(WORD_START)
    }

    pub fn is_cjk(&self, token_id: u32) -> bool {
        self.cjk[token_id as usize]
    }

    /// The decoding of the label as the first label of a text.
    pub fn lead(&self, token_id: u32) -> &str {
        &self.lead[token_id as usize]
    }

    /// The text the label adds after another label.
    pub fn follow(&self, token_id: u32) -> &str {
        &self.follow[token_id as usize]
    }

    /// The model's punctuation marks.
    pub fn marks(&self) -> &BTreeSet<char> {
        &self.marks
    }

    /// The ID of the bare `▁` label, or `None` if the vocabulary has none.
    pub fn space_id(&self) -> Option<u32> {
        self.space_id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(pieces: &[&str]) -> Vec<String> {
        pieces.iter().map(|piece| piece.to_string()).collect()
    }

    #[test]
    fn kinds_marks_and_texts_come_from_the_pieces() {
        let vocabulary = Vocabulary::from_pieces(
            &pieces(&[
                "<unk>", "▁", "▁he", "llo", ",", "▁.", "'s", "世", "[x]", "▁?!", ".",
            ]),
            &[0],
        )
        .unwrap();
        let kinds: Vec<_> =
            (0..vocabulary.blank()).map(|id| vocabulary.kind(id).unwrap()).collect();
        expect_test::expect![[r#"
            [
                Special,
                Space,
                Content,
                Content,
                Punct,
                Punct,
                Content,
                Content,
                Content,
                Content,
                Punct,
            ]
        "#]]
        .assert_debug_eq(&kinds);
        // `?` and `!` occur only in a piece NeMo skips, so they are no marks.
        assert_eq!(vocabulary.marks().iter().collect::<String>(), ",.");
        assert_eq!(vocabulary.kind(11), None);
        assert_eq!(vocabulary.space_id(), Some(1));
        assert_eq!((vocabulary.lead(2), vocabulary.follow(2)), ("he", " he"));
        assert_eq!((vocabulary.lead(3), vocabulary.follow(3)), ("llo", "llo"));
        assert_eq!((vocabulary.lead(0), vocabulary.follow(0)), ("", ""));
        assert!(vocabulary.is_cjk(7) && !vocabulary.is_cjk(2));
        assert!(vocabulary.starts_with_space(5) && !vocabulary.starts_with_space(4));
    }

    #[test]
    fn tokenizers_that_split_characters_or_decode_by_context_are_refused() {
        let refused = Vocabulary::from_pieces(&pieces(&["a", "<0xE4>"]), &[]).unwrap_err();
        expect_test::expect![[r#"a tokenizer with byte-fallback pieces is not supported for this model: piece "<0xE4>" at ID 1"#]]
            .assert_eq(&refused.to_string());

        let words = pieces(&["a", "b"]);
        let refused = Vocabulary::build(2, &words, &[], |ids| match ids {
            [1] => "\u{FFFD}".to_string(),
            _ => "a".to_string(),
        })
        .unwrap_err();
        assert_eq!(
            refused,
            TokenizerRefused::SplitCharacter {
                id: 1,
                text: "\u{FFFD}".to_string()
            }
        );

        let refused = Vocabulary::build(2, &words, &[], |ids| match ids {
            [0, 1] => "xb".to_string(),
            [id] => words[*id as usize].clone(),
            _ => "aa".to_string(),
        })
        .unwrap_err();
        assert_eq!(refused, TokenizerRefused::ContextDependent { id: 1 });

        assert_eq!(
            Vocabulary::build(3, &words, &[], |_| String::new()).unwrap_err(),
            TokenizerRefused::TooFewPieces {
                pieces: 2,
                blank: 3
            }
        );
    }
}
