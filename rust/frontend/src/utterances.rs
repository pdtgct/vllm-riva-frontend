// SPDX-License-Identifier: Apache-2.0

//! The dialect events of a stream's segment reports.

use crate::session::{CloseReason, SegmentReport, WordTiming};

/// What one segment report is to a client.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Utterance {
    /// An open segment's whole text so far, which may revise the previous
    /// interim's in any character. `changed` says whether it differs from
    /// the segment's last interim.
    Interim { text: String, changed: bool },
    /// A closed segment. `seconds` is the real audio the model has
    /// processed. `last` marks the terminal report's final, whose text may
    /// be empty.
    Final {
        text: String,
        seconds: f64,
        words: Option<Vec<WordTiming>>,
        last: bool,
    },
}

/// Turns one stream's reports into its events, in order.
///
/// An open report whose text is not whitespace only is an interim. A closed
/// report whose text is not whitespace only is a final; an empty one is
/// nothing, except the terminal report, which is always a final.
// @spec ING-LIFE-002, ING-NIMWS-023
#[derive(Debug, Default)]
pub(crate) struct SegmentProjection {
    /// The last interim text of the open segment.
    sent: String,
}

impl SegmentProjection {
    pub(crate) fn project(&mut self, report: SegmentReport) -> Option<Utterance> {
        let empty = report.text.trim().is_empty();
        let Some(reason) = report.closed else {
            if empty {
                return None;
            }
            let changed = report.text != self.sent;
            self.sent.clone_from(&report.text);
            return Some(Utterance::Interim {
                text: report.text,
                changed,
            });
        };
        self.sent.clear();
        let last = reason == CloseReason::Terminal;
        (last || !empty).then(|| Utterance::Final {
            seconds: report.processed_samples as f64 / 16_000.0,
            text: report.text,
            words: report.words,
            last,
        })
    }
}
