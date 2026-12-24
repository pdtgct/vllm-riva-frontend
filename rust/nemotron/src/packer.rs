// SPDX-License-Identifier: Apache-2.0

//! The audio packer: 16 kHz samples to the model's input units.
//!
//! One packer serves one stream and is fixed to one geometry.

/// Samples per 80 ms input frame at 16 kHz.
pub const FRAME_SAMPLES: usize = 1280;
/// Header values: version, valid_samples, geometry_id, final_tail,
/// prompt_index, reserved (always 0), admission_ms_mod.
pub const HEADER_WIDTH: usize = 7;
/// The widest regular unit (right context 13): 1280 * 14 samples.
pub const MAX_UNIT_SAMPLES: usize = FRAME_SAMPLES * 14;
pub const ROW_WIDTH: usize = HEADER_WIDTH + MAX_UNIT_SAMPLES;
/// The model configuration key that selects narrow rows (opt-in,
/// experimental): each row is [`HEADER_WIDTH`] plus the geometry's unit
/// samples, not [`ROW_WIDTH`]. The model pads a narrower row itself, so it
/// reads the same samples. Every unit on a server has one geometry, so every
/// row has one width.
pub const NARROW_ROWS_KEY: &str = "experimental_narrow_rows";
/// The envelope version (SESS-PACK-001): slot 5 is reserved and 0, since the
/// model counts a stream's applied inputs itself.
pub const ENVELOPE_VERSION: u32 = 3;
/// Every header value is an integer below this, so it is exact in float32.
pub const HEADER_LIMIT: u64 = 1 << 24;

/// One input unit: the audio row the model reads beside a one-token prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Unit {
    /// The packer's row width in values: the header, the samples, then
    /// zeros.
    pub row: Vec<f32>,
    pub final_tail: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("right_context {right_context} exceeds the row width")]
pub struct GeometryTooWide {
    pub right_context: u32,
}

/// Turns appended samples into units of `1280 * (right_context + 1)`.
// @spec SESS-PACK-001, SESS-PACK-002, SESS-PACK-004, SESS-PACK-005
// @spec SESS-PACK-006, SESS-PACK-007, SESS-PACK-010
#[derive(Debug)]
pub struct Packer {
    unit_samples: usize,
    row_width: usize,
    geometry_index: u32,
    locale_row: u32,
    buffer: Vec<f32>,
}

impl Packer {
    pub fn new(
        right_context: u32,
        geometry_index: u32,
        locale_row: u32,
        narrow_rows: bool,
    ) -> Result<Self, GeometryTooWide> {
        let unit_samples = FRAME_SAMPLES * (right_context as usize + 1);
        if unit_samples > MAX_UNIT_SAMPLES {
            return Err(GeometryTooWide { right_context });
        }
        Ok(Self {
            unit_samples,
            row_width: if narrow_rows {
                HEADER_WIDTH + unit_samples
            } else {
                ROW_WIDTH
            },
            geometry_index,
            locale_row,
            buffer: Vec::new(),
        })
    }

    /// Samples appended but not yet in an emitted unit.
    pub fn buffered(&self) -> usize {
        self.buffer.len()
    }

    /// Samples in a regular unit.
    pub fn unit_samples(&self) -> usize {
        self.unit_samples
    }

    /// Values in every row this packer emits.
    pub fn row_width(&self) -> usize {
        self.row_width
    }

    /// Units packed after this call carry `row` as `prompt_index`.
    pub fn set_locale_row(&mut self, row: u32) {
        self.locale_row = row;
    }

    fn unit(&self, samples: &[f32], final_tail: bool, now_ms: u64) -> Unit {
        let mut row = vec![0.0; self.row_width];
        row[..HEADER_WIDTH].copy_from_slice(&[
            ENVELOPE_VERSION as f32,
            samples.len() as f32,
            self.geometry_index as f32,
            if final_tail { 1.0 } else { 0.0 },
            self.locale_row as f32,
            0.0,
            (now_ms % HEADER_LIMIT) as f32,
        ]);
        row[HEADER_WIDTH..HEADER_WIDTH + samples.len()].copy_from_slice(samples);
        Unit { row, final_tail }
    }

    /// Add samples; return the regular units they complete, in order. Every
    /// unit of one call carries the same stamp, `now_ms`.
    pub fn append(&mut self, samples: &[f32], now_ms: u64) -> Vec<Unit> {
        self.buffer.extend_from_slice(samples);
        let count = self.buffer.len() / self.unit_samples;
        let units = (self.buffer.chunks_exact(self.unit_samples))
            .map(|chunk| self.unit(chunk, false, now_ms))
            .collect();
        self.buffer.drain(..count * self.unit_samples);
        units
    }

    /// Pad the buffered samples with zeros to one regular unit and emit it: a
    /// forced end of utterance. Return `None` when nothing is buffered.
    // @spec SESS-EP-003
    pub fn pad(&mut self, now_ms: u64) -> Option<Unit> {
        if self.buffer.is_empty() {
            return None;
        }
        let mut samples = std::mem::take(&mut self.buffer);
        samples.resize(self.unit_samples, 0.0);
        Some(self.unit(&samples, false, now_ms))
    }

    /// Return the final tail (the remaining samples, possibly none): the
    /// stream's last unit.
    pub fn close(self, now_ms: u64) -> Unit {
        self.unit(&self.buffer, true, now_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(unit: &Unit) -> Vec<u32> {
        unit.row[..HEADER_WIDTH].iter().map(|value| *value as u32).collect()
    }

    #[test]
    fn units_carry_the_header_and_split_at_the_unit_size() {
        let mut packer = Packer::new(1, 1, 4, false).unwrap();
        assert_eq!(packer.unit_samples(), 2560);
        let samples: Vec<f32> = (0..6000).map(|i| i as f32).collect();

        assert!(packer.append(&samples[..100], 5).is_empty());
        let units = packer.append(&samples[100..], (1 << 24) + 9);
        assert_eq!(units.len(), 2);
        assert_eq!(header(&units[0]), [3, 2560, 1, 0, 4, 0, 9]);
        assert_eq!(units[1].row[HEADER_WIDTH], 2560.0);
        assert_eq!(units[1].row[HEADER_WIDTH + 2559], 5119.0);
        assert_eq!(units[1].row[HEADER_WIDTH + 2560], 0.0);
        assert_eq!(units[1].row.len(), ROW_WIDTH);
        assert_eq!(packer.buffered(), 880);

        packer.set_locale_row(7);
        let tail = packer.close(1);
        assert_eq!(header(&tail), [3, 880, 1, 1, 7, 0, 1]);
        assert_eq!(tail.row[HEADER_WIDTH + 879], 5999.0);
    }

    #[test]
    fn narrow_rows_hold_the_header_and_one_unit() {
        let mut packer = Packer::new(1, 1, 4, true).unwrap();
        assert_eq!(packer.row_width(), HEADER_WIDTH + 2560);
        let samples: Vec<f32> = (0..3000).map(|i| i as f32).collect();
        let units = packer.append(&samples, 0);
        assert_eq!(units[0].row.len(), HEADER_WIDTH + 2560);
        assert_eq!(header(&units[0]), [3, 2560, 1, 0, 4, 0, 0]);
        assert_eq!(units[0].row[HEADER_WIDTH + 2559], 2559.0);

        // A padded unit and the final tail have the regular unit's width.
        let padded = packer.pad(0).unwrap();
        assert_eq!(header(&padded), [3, 2560, 1, 0, 4, 0, 0]);
        assert_eq!(padded.row.len(), HEADER_WIDTH + 2560);
        assert_eq!(padded.row[HEADER_WIDTH + 439], 2999.0);
        assert_eq!(padded.row[HEADER_WIDTH + 440], 0.0);
        packer.append(&[1.0; 7], 0);
        let tail = packer.close(0);
        assert_eq!(header(&tail), [3, 7, 1, 1, 4, 0, 0]);
        assert_eq!(tail.row.len(), HEADER_WIDTH + 2560);

        // The widest geometry's narrow row is the fixed row.
        assert_eq!(Packer::new(13, 4, 0, true).unwrap().row_width(), ROW_WIDTH);
    }

    #[test]
    fn pad_fills_one_regular_unit_and_empties_the_buffer() {
        let mut packer = Packer::new(0, 0, 0, false).unwrap();
        assert_eq!(packer.pad(0), None);
        packer.append(&[1.0; 10], 0);
        let padded = packer.pad(2).unwrap();
        assert_eq!(header(&padded), [3, 1280, 0, 0, 0, 0, 2]);
        assert_eq!(padded.row[HEADER_WIDTH + 9], 1.0);
        assert_eq!(padded.row[HEADER_WIDTH + 10], 0.0);
        assert_eq!(packer.buffered(), 0);
        assert_eq!(header(&packer.close(0)), [3, 0, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn a_geometry_wider_than_the_row_is_refused() {
        assert!(Packer::new(13, 4, 0, false).is_ok());
        assert_eq!(
            Packer::new(14, 5, 0, false).unwrap_err(),
            GeometryTooWide { right_context: 14 }
        );
    }
}
