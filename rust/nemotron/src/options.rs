// SPDX-License-Identifier: Apache-2.0

//! Per-stream endpointing options resolved at open.
//!
//! Of Riva's `EndpointingConfig` fields only `stop_history` acts. It sets the
//! window of the model's end-of-utterance detector in whole encoder frames,
//! `T`; the other five fields are accepted and ignored whatever their value.

/// The server's `stop_history` when a stream sets none.
pub const DEFAULT_STOP_HISTORY_MS: u32 = 800;
/// The widest detector window the model's 64-bit blank mask holds.
pub const MAX_WINDOW_FRAMES: u32 = 64;

/// A `stop_history` whose window the model cannot hold.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "endpointing stop_history_ms {stop_history_ms} is not supported for this model; the window \
     holds at most {MAX_WINDOW_FRAMES} frames ({max_ms} ms)"
)]
pub struct WindowTooWide {
    pub stop_history_ms: u32,
    pub max_ms: u32,
}

/// `T`: `stop_history` in whole frames, halves rounded up, at least one frame
/// (100 ms gives 1, 800 ms 10, 4500 ms 56 at 80 ms).
pub fn window_frames(stop_history_ms: u32, frame_ms: u32) -> u32 {
    ((2 * stop_history_ms + frame_ms) / (2 * frame_ms)).max(1)
}

/// The stream's detector window `T` in frames, or `None` for endpointing
/// disabled. A `stop_history_ms` of `None` or 0 means the server default.
// @spec SESS-EP-004, SESS-EP-005
pub fn resolve_window(
    stop_history_ms: Option<u32>,
    default_frames: Option<u32>,
    frame_ms: u32,
) -> Result<Option<u32>, WindowTooWide> {
    let Some(stop_history_ms) = stop_history_ms.filter(|ms| *ms != 0) else {
        return Ok(default_frames);
    };
    let frames = window_frames(stop_history_ms, frame_ms);
    if frames > MAX_WINDOW_FRAMES {
        return Err(WindowTooWide {
            stop_history_ms,
            max_ms: MAX_WINDOW_FRAMES * frame_ms + frame_ms / 2 - 1,
        });
    }
    Ok(Some(frames))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_history_rounds_halves_up_to_whole_frames() {
        assert_eq!(window_frames(100, 80), 1);
        assert_eq!(window_frames(1, 80), 1);
        assert_eq!(window_frames(119, 80), 1);
        assert_eq!(window_frames(120, 80), 2);
        assert_eq!(window_frames(800, 80), 10);
        assert_eq!(window_frames(4500, 80), 56);
    }

    #[test]
    fn the_window_falls_back_to_the_default_and_refuses_what_the_mask_cannot_hold() {
        assert_eq!(resolve_window(None, Some(10), 80), Ok(Some(10)));
        assert_eq!(resolve_window(Some(0), None, 80), Ok(None));
        assert_eq!(resolve_window(Some(5159), Some(10), 80), Ok(Some(64)));
        let refused = resolve_window(Some(5160), Some(10), 80).unwrap_err();
        expect_test::expect![
            "endpointing stop_history_ms 5160 is not supported for this model; the window holds at most 64 frames (5159 ms)"
        ]
        .assert_eq(&refused.to_string());
    }
}
