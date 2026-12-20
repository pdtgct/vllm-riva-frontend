// SPDX-License-Identifier: Apache-2.0

//! The session's real-audio time base.
//!
//! A label's `frame` value is the index, within its unit, of the encoder
//! frame whose step emitted it. The session turns it into a stream frame by
//! adding a per-stream origin: `floor(O / s)`, where `O` counts the real
//! samples of the units before it. The engine never learns that a unit holds
//! padding, so only the session can count real-audio frames.

/// The front end and pre-encode subsampling of the served model.
///
/// `hop_samples` is the feature hop; one encoder frame spans
/// `hop_samples * subsampling_factor` samples. `prefix_frames` (`P`) is the
/// pre-encode prefix every unit's encoder input carries before its own
/// feature frames, and `pre_encode_drop` the encoder frames every unit drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameGeometry {
    pub right_context: u32,
    pub prefix_frames: u32,
    pub hop_samples: u32,
    pub sample_rate: u32,
    pub subsampling_kernel: u32,
    pub subsampling_stride: u32,
    pub subsampling_stages: u32,
    pub pre_encode_drop: u32,
}

impl FrameGeometry {
    /// The geometry of the published checkpoint at `right_context`.
    pub fn new(right_context: u32, prefix_frames: u32) -> Self {
        Self {
            right_context,
            prefix_frames,
            hop_samples: 160,
            sample_rate: 16_000,
            subsampling_kernel: 3,
            subsampling_stride: 2,
            subsampling_stages: 3,
            pre_encode_drop: 2,
        }
    }

    pub fn subsampling_factor(&self) -> u32 {
        self.subsampling_stride.pow(self.subsampling_stages)
    }

    /// `s`: samples per encoder frame.
    pub fn frame_samples(&self) -> u32 {
        self.hop_samples * self.subsampling_factor()
    }

    /// `d`: the frame duration in milliseconds, or `None` if it is not a
    /// whole number of them.
    pub fn frame_ms(&self) -> Option<u32> {
        let samples_ms = self.frame_samples() * 1000;
        (samples_ms.is_multiple_of(self.sample_rate)).then(|| samples_ms / self.sample_rate)
    }

    /// `C`: feature frames in a regular unit.
    pub fn cadence_frames(&self) -> u32 {
        self.subsampling_factor() * (self.right_context + 1)
    }

    /// `U`: samples in a regular unit.
    pub fn unit_samples(&self) -> u32 {
        self.frame_samples() * (self.right_context + 1)
    }

    /// `L`: the encoder's pre-encode output length for `frames` feature
    /// frames (causal convolutions, `kernel − 1 + stride − 1` padding per
    /// stage).
    pub fn pre_encode_length(&self, frames: u32) -> u32 {
        let pad = (self.subsampling_kernel - 1) + (self.subsampling_stride - 1);
        (0..self.subsampling_stages).fold(frames, |out, _| {
            (out + pad - self.subsampling_kernel) / self.subsampling_stride + 1
        })
    }

    /// `n_u` for a unit that commits `feature_frames` feature frames: the
    /// pre-encode length of `P + feature_frames` frames less the drop.
    pub fn encoder_frames(&self, feature_frames: u32) -> u32 {
        if feature_frames == 0 {
            return 0;
        }
        self.pre_encode_length(self.prefix_frames + feature_frames)
            .saturating_sub(self.pre_encode_drop)
    }

    /// `n_u` of a regular unit, padded or not. Every regular unit, the
    /// stream's first included, commits `C` feature frames.
    pub fn regular(&self) -> u32 {
        self.encoder_frames(self.cadence_frames())
    }

    /// `n_u` of the final tail of `valid_samples`. The tail commits
    /// `floor(valid_samples / hop)` feature frames: the model zero-pads it to
    /// one unit and keeps every encoder frame it yields.
    pub fn final_tail(&self, valid_samples: u32) -> u32 {
        self.encoder_frames(valid_samples / self.hop_samples)
    }

    /// `b = ceil(m / s)`: the frames of a padded unit whose time lies within
    /// the `m` real samples, `frame · s < m`. A label's time is its frame's
    /// start, `frame · s` into the unit, whichever sample the frame's evidence
    /// ends at, so the cut does not depend on the encoder's frame phase.
    pub fn padded_frames(&self, real_samples: u32) -> u32 {
        real_samples.div_ceil(self.frame_samples())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_counts_follow_the_pre_encode_arithmetic() {
        let geometry = FrameGeometry::new(6, 9);
        assert_eq!(geometry.frame_samples(), 1280);
        assert_eq!(geometry.frame_ms(), Some(80));
        assert_eq!(geometry.cadence_frames(), 56);
        assert_eq!(geometry.unit_samples(), 8960);
        // 65 frames -> 33 -> 17 -> 9, less the drop of 2.
        assert_eq!(geometry.pre_encode_length(65), 9);
        assert_eq!(geometry.regular(), 7);
        assert_eq!(geometry.final_tail(0), 0);
        assert_eq!(geometry.final_tail(159), 0);
        // 1 + 9 frames -> 6 -> 4 -> 3, less the drop.
        assert_eq!(geometry.final_tail(160), 1);
        assert_eq!(geometry.final_tail(8959), geometry.encoder_frames(55));
        assert_eq!(geometry.padded_frames(1), 1);
        assert_eq!(geometry.padded_frames(1280), 1);
        assert_eq!(geometry.padded_frames(1281), 2);
    }
}
