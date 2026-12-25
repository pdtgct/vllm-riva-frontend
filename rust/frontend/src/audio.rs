// SPDX-License-Identifier: Apache-2.0

//! The audio frontend: the one conversion point to 16 kHz mono `f32`.
//!
//! Every surface decodes client audio here: the accept-matrix, the G.711 and
//! PCM16 decoders, the whole-sample carry across messages, the pinned
//! `scipy-poly-v1` resampler and RIFF/WAVE header inference. The module knows
//! no transport and no session.

use std::fmt;
use std::sync::LazyLock;

/// An encoding of the accept-matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    LinearPcm,
    Mulaw,
    Alaw,
}

impl Encoding {
    pub fn bytes_per_sample(self) -> usize {
        match self {
            Self::LinearPcm => 2,
            Self::Mulaw | Self::Alaw => 1,
        }
    }
}

impl fmt::Display for Encoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::LinearPcm => "LINEAR_PCM",
            Self::Mulaw => "MULAW",
            Self::Alaw => "ALAW",
        })
    }
}

/// A sample rate of the accept-matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleRate {
    Hz8000,
    Hz16000,
}

impl SampleRate {
    pub fn hz(self) -> u32 {
        match self {
            Self::Hz8000 => 8_000,
            Self::Hz16000 => 16_000,
        }
    }
}

/// One cell of the mono accept-matrix: `LINEAR_PCM` at 16 or 8 kHz, `MULAW`
/// at 8 kHz, `ALAW` at 8 kHz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub encoding: Encoding,
    pub sample_rate: SampleRate,
}

/// A field of a declared format, by its neutral name. Each surface renames
/// it to its dialect's field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatField {
    Encoding,
    SampleRate,
    Channels,
}

/// An off-matrix or unparseable format, naming the fields at fault.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatError {
    pub fields: Vec<FormatField>,
    pub detail: String,
}

impl FormatError {
    fn encoding(detail: impl Into<String>) -> Self {
        Self {
            fields: vec![FormatField::Encoding],
            detail: detail.into(),
        }
    }
}

impl Format {
    /// Check one declared or resolved cell against the accept-matrix.
    ///
    /// `encoding` is `Err` with a descriptive name when it is none of the
    /// accepted encodings; its rate is then not judged. Otherwise the rate is
    /// named when it is not a cell of that encoding (G.711 is intrinsically
    /// 8 kHz, so a 16 kHz G.711 declaration names the rate and is never
    /// resampled), and the channel count when the audio is not mono.
    pub fn validate(
        encoding: Result<Encoding, &str>,
        sample_rate_hz: u32,
        channels: u32,
    ) -> Result<Self, FormatError> {
        let mut fields = Vec::new();
        let cell = match encoding {
            Err(_) => {
                fields.push(FormatField::Encoding);
                None
            }
            Ok(encoding) => {
                let sample_rate = match (encoding, sample_rate_hz) {
                    (_, 8_000) => Some(SampleRate::Hz8000),
                    (Encoding::LinearPcm, 16_000) => Some(SampleRate::Hz16000),
                    _ => None,
                };
                if sample_rate.is_none() {
                    fields.push(FormatField::SampleRate);
                }
                sample_rate.map(|sample_rate| Self {
                    encoding,
                    sample_rate,
                })
            }
        };
        if channels != 1 {
            fields.push(FormatField::Channels);
        }
        match cell {
            Some(cell) if fields.is_empty() => Ok(cell),
            _ => {
                let name = match encoding {
                    Ok(encoding) => encoding.to_string(),
                    Err(name) => name.to_owned(),
                };
                Err(FormatError {
                    fields,
                    detail: format!(
                        "({name}, {sample_rate_hz} Hz, {channels} channels) is outside the mono \
                         accept-matrix LINEAR_PCM 16000/8000, MULAW 8000, ALAW 8000"
                    ),
                })
            }
        }
    }

    /// Seconds of whole samples in `byte_count` bytes of this cell.
    ///
    /// The fixed-width cells let a caller bound decoded duration before it
    /// allocates any decoded or resampled audio.
    pub fn duration_seconds(self, byte_count: usize) -> f64 {
        (byte_count / self.encoding.bytes_per_sample()) as f64 / f64::from(self.sample_rate.hz())
    }
}

// --------------------------------------------------------------- RIFF/WAVE

/// What a RIFF/WAVE header declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiffHeader {
    /// `Err` carries a descriptive name of an encoding outside the matrix,
    /// so [`Format::validate`] refuses it naming the encoding.
    pub encoding: Result<Encoding, String>,
    pub sample_rate_hz: u32,
    pub channels: u32,
    /// The byte offset of the first sample.
    pub data_offset: usize,
    /// The declared `data` length; `None` for the sentinels 0 and
    /// `0xFFFFFFFF` (audio to the end of the stream).
    pub data_length: Option<usize>,
}

impl RiffHeader {
    /// The accepted cell of the header, checked against what the stream
    /// declared.
    ///
    /// A declared non-zero rate or channel count is a constraint the header
    /// must match; the header's cell must be on the accept-matrix.
    pub fn cell(&self, declared_rate: u32, declared_channels: u32) -> Result<Format, FormatError> {
        let mut fields = Vec::new();
        let mut details = Vec::new();
        if declared_rate != 0 && self.sample_rate_hz != declared_rate {
            fields.push(FormatField::SampleRate);
            details.push(format!(
                "the header's {} Hz is not the declared {declared_rate} Hz",
                self.sample_rate_hz
            ));
        }
        if declared_channels != 0 && self.channels != declared_channels {
            fields.push(FormatField::Channels);
            details.push(format!(
                "the header's {} channels are not the declared {declared_channels}",
                self.channels
            ));
        }
        let encoding = self.encoding.as_ref().map(|e| *e).map_err(String::as_str);
        let cell = Format::validate(encoding, self.sample_rate_hz, self.channels);
        if let Err(error) = &cell {
            fields.extend(&error.fields);
            details.push(error.detail.clone());
        }
        match cell {
            Ok(cell) if fields.is_empty() => Ok(cell),
            _ => Err(FormatError {
                fields,
                detail: details.join("; "),
            }),
        }
    }
}

/// The outcome of [`sniff_riff`] on the bytes seen so far.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sniff {
    Header(RiffHeader),
    /// The header may still complete with more bytes.
    Incomplete,
}

const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

fn u16_at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// Name the encoding a `fmt ` chunk body declares.
fn wave_encoding(fmt: &[u8]) -> Result<Encoding, String> {
    let mut code = u16_at(fmt, 0);
    let bits = u16_at(fmt, 14);
    if code == WAVE_FORMAT_EXTENSIBLE && fmt.len() >= 26 {
        // The sub-format GUID begins with the plain format code.
        code = u16_at(fmt, 24);
    }
    match (code, bits) {
        (1, 16) => Ok(Encoding::LinearPcm),
        (6, 8) => Ok(Encoding::Alaw),
        (7, 8) => Ok(Encoding::Mulaw),
        _ => Err(format!("WAVE_FORMAT_{code:#06x}_{bits}BIT")),
    }
}

/// Resolve the RIFF/WAVE header at the head of `buffer`.
///
/// Returns a header for every parseable one, an off-matrix cell included (the
/// caller validates the cell), [`Sniff::Incomplete`] while the header may
/// still complete with more bytes, and an error when the bytes are not
/// RIFF/WAVE, the header is malformed, or no complete header fits in
/// `max_header_bytes`. Chunk sizes are read, never allocated.
pub fn sniff_riff(buffer: &[u8], max_header_bytes: usize) -> Result<Sniff, FormatError> {
    let bounded = buffer.len() >= max_header_bytes;
    let data = &buffer[..buffer.len().min(max_header_bytes)];
    let incomplete = || {
        if bounded {
            Err(FormatError::encoding(format!(
                "no complete RIFF/WAVE header within {max_header_bytes} bytes"
            )))
        } else {
            Ok(Sniff::Incomplete)
        }
    };

    let head = data.len().min(4);
    if data[..head] != b"RIFF"[..head] {
        return Err(FormatError::encoding(
            "the audio does not begin with a RIFF/WAVE header",
        ));
    }
    if data.len() < 12 {
        return incomplete();
    }
    if &data[8..12] != b"WAVE" {
        return Err(FormatError::encoding("the RIFF container is not WAVE"));
    }

    let mut position = 12usize;
    let mut fmt: Option<&[u8]> = None;
    loop {
        let Some(body) = position.checked_add(8).filter(|&body| body <= data.len()) else {
            return incomplete();
        };
        let chunk_id = &data[position..position + 4];
        let size = u32_at(data, position + 4) as usize;
        if chunk_id == b"data" {
            let Some(fmt) = fmt else {
                return Err(FormatError::encoding(
                    "the WAVE data chunk precedes its fmt chunk",
                ));
            };
            return Ok(Sniff::Header(RiffHeader {
                encoding: wave_encoding(fmt),
                sample_rate_hz: u32_at(fmt, 4),
                channels: u32::from(u16_at(fmt, 2)),
                data_offset: body,
                data_length: (size != 0 && size != 0xFFFF_FFFF).then_some(size),
            }));
        }
        if chunk_id == b"fmt " {
            if size < 16 {
                return Err(FormatError::encoding(
                    "the WAVE fmt chunk is shorter than 16 bytes",
                ));
            }
            let kept = size.min(40);
            if data.len() < body + kept {
                return incomplete();
            }
            fmt = Some(&data[body..body + kept]);
        }
        // Chunks are word-aligned.
        position = body.saturating_add(size).saturating_add(size & 1);
    }
}

// ----------------------------------------------------------------- decoders

const PCM_SCALE: f32 = 32768.0;

/// The 256-entry ITU-T G.711 mu-law expansion, as 16-bit value / 32768.
static MULAW: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|byte| {
        let code = byte as i32 ^ 0xFF;
        let magnitude = (((code & 0x0F) << 3) + 0x84) << ((code & 0x70) >> 4);
        let linear = if code & 0x80 != 0 {
            0x84 - magnitude
        } else {
            magnitude - 0x84
        };
        linear as f32 / PCM_SCALE
    })
});

/// The 256-entry ITU-T G.711 A-law expansion, as 16-bit value / 32768.
static ALAW: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|byte| {
        let code = byte as i32 ^ 0x55;
        let segment = (code & 0x70) >> 4;
        let magnitude = (code & 0x0F) << 4;
        let magnitude = if segment == 0 {
            magnitude + 8
        } else {
            (magnitude + 0x108) << (segment - 1)
        };
        let linear = if code & 0x80 != 0 {
            magnitude
        } else {
            -magnitude
        };
        linear as f32 / PCM_SCALE
    })
});

/// The identifier of the pinned resampler; part of the provenance of any
/// resampled result.
pub const RESAMPLER_ID: &str = "scipy-poly-v1";

/// Half the FIR's length less one: its delay and its lookahead, in output
/// samples.
const HALF: usize = 20;

/// The FIR `scipy.signal.resample_poly` designs for `up=2, down=1`:
/// `firwin(41, 0.5, window=("kaiser", 5.0)) * 2`. The taps are pinned as
/// values, not recomputed, so the output is the same on every platform.
#[rustfmt::skip]
const TAPS: [f64; 2 * HALF + 1] = [
    -1.4317941901772917e-18, -0.002102917545350243, 3.7085996486638e-18,
    0.005017933624295429, -6.988290467901935e-18, -0.009789668678575142,
    1.121290232474962e-17, 0.017113118004962808, -1.618202618890599e-17,
    -0.027979946476870295, 2.1562264028749204e-17, 0.04404624114814922,
    -2.691935484579478e-17, -0.06868035976348984, 3.176920136590834e-17,
    0.11057656782371403, -3.56404141758972e-17, -0.20186039479546763,
    3.813859367692727e-17, 0.6334006913606014, 1.0005174705960602,
    0.6334006913606014, 3.813859367692727e-17, -0.20186039479546763,
    -3.56404141758972e-17, 0.11057656782371403, 3.176920136590834e-17,
    -0.06868035976348984, -2.691935484579478e-17, 0.04404624114814922,
    2.1562264028749204e-17, -0.027979946476870295, -1.618202618890599e-17,
    0.017113118004962808, 1.121290232474962e-17, -0.009789668678575142,
    -6.988290467901935e-18, 0.005017933624295429, 3.7085996486638e-18,
    -0.002102917545350243, -1.4317941901772917e-18,
];

/// `scipy-poly-v1`: 8 kHz to 16 kHz, stateful within a segment.
///
/// Zero-stuffing and filtering with carried state, discarding the 20-sample
/// delay once per segment and draining the 20-sample lookahead once at the
/// segment's end, reproduces `resample_poly` of the whole segment for any
/// split into pieces.
#[derive(Debug, Clone)]
struct Resampler {
    /// The filter's delay line, in the transposed direct form II that
    /// `scipy.signal.lfilter` runs, so the arithmetic is the same.
    state: [f64; 2 * HALF],
    /// Output samples of the filter's delay still to discard.
    skip: usize,
    /// Whether the segment has input whose lookahead is not yet drained.
    pending: bool,
}

impl Resampler {
    fn new() -> Self {
        Self {
            state: [0.0; 2 * HALF],
            skip: HALF,
            pending: false,
        }
    }

    /// Filter one sample of the zero-stuffed signal.
    fn step(&mut self, x: f64, out: &mut Vec<f32>) {
        let y = self.state[0] + TAPS[0] * x;
        for i in 0..self.state.len() - 1 {
            self.state[i] = self.state[i + 1] + x * TAPS[i + 1];
        }
        self.state[2 * HALF - 1] = x * TAPS[2 * HALF];
        if self.skip > 0 {
            self.skip -= 1;
        } else {
            out.push(y as f32);
        }
    }

    /// Resample one piece, carrying the filter history.
    fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        for &sample in samples {
            self.step(f64::from(sample), out);
            self.step(0.0, out);
        }
        self.pending |= !samples.is_empty();
    }

    /// Flush the lookahead once and start a fresh segment.
    fn drain(&mut self, out: &mut Vec<f32>) {
        if self.pending {
            for _ in 0..HALF {
                self.step(0.0, out);
            }
        }
        *self = Self::new();
    }
}

/// Decodes one stream's accepted cell to 16 kHz mono `f32`.
///
/// One decoder serves one stream. It carries a byte residual across messages,
/// so a sample that straddles two messages is decoded once, and it resamples
/// 8 kHz audio with carried filter state, so its output does not depend on
/// how the audio was split.
#[derive(Debug, Clone)]
pub struct Decoder {
    format: Format,
    resampler: Option<Box<Resampler>>,
    /// The bytes of an incomplete trailing sample, held for the next message.
    residual: Vec<u8>,
}

impl Decoder {
    pub fn new(format: Format) -> Self {
        Self {
            format,
            resampler: (format.sample_rate == SampleRate::Hz8000)
                .then(|| Box::new(Resampler::new())),
            residual: Vec::new(),
        }
    }

    /// The cell this decoder decodes.
    pub fn format(&self) -> Format {
        self.format
    }

    /// How many 16 kHz samples `byte_count` more bytes add, counting the
    /// held residual and the samples the resampler still delays.
    pub fn incoming_samples(&self, byte_count: usize) -> usize {
        let whole = (self.residual.len() + byte_count) / self.format.encoding.bytes_per_sample();
        (whole * 16_000).div_ceil(self.format.sample_rate.hz() as usize)
    }

    /// [`RESAMPLER_ID`] when this cell is resampled.
    pub fn resampler_id(&self) -> Option<&'static str> {
        self.resampler.as_ref().map(|_| RESAMPLER_ID)
    }

    /// Decode the whole samples of one message, in pieces of at most
    /// `max_samples` output samples.
    ///
    /// The caller hands each piece to its session before taking the next, so
    /// the decoded form of a large message never exceeds the bound. An
    /// incomplete trailing sample is kept for the next message.
    pub fn decode<'a>(&'a mut self, data: &'a [u8], max_samples: usize) -> Pieces<'a> {
        assert!(
            max_samples >= 2,
            "max_samples must fit one resampled sample"
        );
        Pieces {
            decoder: self,
            data,
            max_samples,
            piece: Vec::new(),
        }
    }

    /// The end of a segment: the resampler's lookahead, flushed once. The
    /// resampler then starts a new segment. A byte residual that is not a
    /// whole sample stays for the next message, which completes it.
    pub fn end_segment(&mut self) -> Vec<f32> {
        let mut tail = Vec::new();
        if let Some(resampler) = &mut self.resampler {
            resampler.drain(&mut tail);
        }
        tail
    }

    /// The finalization tail: as [`Self::end_segment`], and a residual that
    /// is not a whole sample is discarded.
    pub fn drain(&mut self) -> Vec<f32> {
        self.residual.clear();
        self.end_segment()
    }

    fn expand(&mut self, bytes: &[u8], out: &mut Vec<f32>) {
        let table = match self.format.encoding {
            Encoding::Mulaw => Some(&*MULAW),
            Encoding::Alaw => Some(&*ALAW),
            Encoding::LinearPcm => None,
        };
        let width = self.format.encoding.bytes_per_sample();
        let samples = bytes.chunks_exact(width).map(|sample| match table {
            Some(table) => table[usize::from(sample[0])],
            None => f32::from(i16::from_le_bytes([sample[0], sample[1]])) / PCM_SCALE,
        });
        match &mut self.resampler {
            None => out.extend(samples),
            Some(resampler) => {
                for sample in samples {
                    resampler.push(&[sample], out);
                }
            }
        }
    }
}

/// The pieces of one message; see [`Decoder::decode`].
pub struct Pieces<'a> {
    decoder: &'a mut Decoder,
    data: &'a [u8],
    max_samples: usize,
    piece: Vec<f32>,
}

impl Iterator for Pieces<'_> {
    type Item = Vec<f32>;

    fn next(&mut self) -> Option<Vec<f32>> {
        let width = self.decoder.format.encoding.bytes_per_sample();
        let ratio = if self.decoder.resampler.is_some() {
            2
        } else {
            1
        };
        // Complete a sample the last message left unfinished.
        if !self.decoder.residual.is_empty() {
            let need = (width - self.decoder.residual.len()).min(self.data.len());
            let (head, rest) = self.data.split_at(need);
            self.decoder.residual.extend_from_slice(head);
            self.data = rest;
            if self.decoder.residual.len() == width {
                let sample = std::mem::take(&mut self.decoder.residual);
                self.decoder.expand(&sample, &mut self.piece);
            }
        }
        // A whole number of input samples that keeps the piece in bounds.
        let room = self.max_samples.saturating_sub(self.piece.len()) / ratio;
        let take = (self.data.len() / width).min(room) * width;
        let (head, rest) = self.data.split_at(take);
        self.data = rest;
        let mut piece = std::mem::take(&mut self.piece);
        self.decoder.expand(head, &mut piece);
        if self.data.len() < width {
            self.decoder.residual.extend_from_slice(self.data);
            self.data = &[];
        }
        (!piece.is_empty()).then_some(piece)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PCM_8K: Format = Format {
        encoding: Encoding::LinearPcm,
        sample_rate: SampleRate::Hz8000,
    };

    /// The deterministic PCM16 input of the golden vector.
    fn lcg_pcm(count: usize) -> Vec<u8> {
        let mut state: u64 = 12345;
        (0..count)
            .flat_map(|_| {
                state = (state * 1_103_515_245 + 12345) & 0x7fff_ffff;
                let sample = (((state >> 8) & 0xffff) as i32 - 32768) as i16;
                sample.to_le_bytes()
            })
            .collect()
    }

    fn decode_all(decoder: &mut Decoder, messages: &[&[u8]], max_samples: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for message in messages {
            for piece in decoder.decode(message, max_samples) {
                assert!(piece.len() <= max_samples);
                out.extend(piece);
            }
        }
        out.extend(decoder.drain());
        out
    }

    /// The resampled output equals, bit for bit, what the Python frontend's
    /// `scipy-poly-v1` produced for the same input and the same splits.
    #[test]
    fn resampler_matches_scipy_poly_v1() {
        let raw = lcg_pcm(1000);
        let cuts = [0, 1, 7, 300, 301, 1024, 2000];
        let messages: Vec<&[u8]> = cuts.windows(2).map(|w| &raw[w[0]..w[1]]).collect();
        let out = decode_all(&mut Decoder::new(PCM_8K), &messages, 100);

        let golden: Vec<f32> = include_bytes!("../tests/data/resample_8k_lcg1000.f32le")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(out.len(), golden.len());
        assert!(
            out.iter().zip(&golden).all(|(a, b)| a.to_bits() == b.to_bits()),
            "resampled samples differ from the golden vector"
        );
    }

    #[test]
    fn output_does_not_depend_on_the_split() {
        let raw = lcg_pcm(333);
        let whole = decode_all(&mut Decoder::new(PCM_8K), &[&raw], 65_536);
        let bytewise: Vec<&[u8]> = raw.chunks(1).collect();
        assert_eq!(decode_all(&mut Decoder::new(PCM_8K), &bytewise, 2), whole);
        assert_eq!(whole.len(), 666);
    }

    #[test]
    fn g711_tables_match_itu_values() {
        let pcm = |table: &[f32; 256], byte: usize| (table[byte] * PCM_SCALE) as i32;
        let mulaw: Vec<i32> = [0, 1, 127, 128, 255].map(|b| pcm(&MULAW, b)).into();
        assert_eq!(mulaw, [-32124, -31100, 0, 32124, 0]);
        let alaw: Vec<i32> = [0, 1, 0x55, 0xd5, 255, 0x2a, 0xaa].map(|b| pcm(&ALAW, b)).into();
        assert_eq!(alaw, [-5504, -5248, -8, 8, 848, -32256, 32256]);
        // Position-weighted sums pin every entry against the Python tables.
        let sum = |table: &[f32; 256]| -> i64 {
            (0..256).map(|i| i64::from(pcm(table, i)) * (i as i64 + 1)).sum()
        };
        assert_eq!((sum(&MULAW), sum(&ALAW)), (98_107_392, 100_139_008));
    }

    #[test]
    fn validate_names_one_field_per_offence() {
        use FormatField as F;
        let fields = |encoding, rate, channels| {
            Format::validate(encoding, rate, channels).map_err(|error| error.fields)
        };
        assert!(fields(Ok(Encoding::LinearPcm), 16_000, 1).is_ok());
        assert_eq!(
            fields(Ok(Encoding::Mulaw), 16_000, 1),
            Err(vec![F::SampleRate])
        );
        assert_eq!(
            fields(Err("FLAC"), 44_100, 2),
            Err(vec![F::Encoding, F::Channels])
        );
        assert_eq!(fields(Ok(Encoding::Alaw), 8_000, 2), Err(vec![F::Channels]));
    }

    fn wav_header(format: u16, channels: u16, rate: u32, bits: u16, data_len: u32) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend(b"RIFF");
        header.extend((36 + data_len).to_le_bytes());
        header.extend(b"WAVEfmt ");
        header.extend(16u32.to_le_bytes());
        header.extend(format.to_le_bytes());
        header.extend(channels.to_le_bytes());
        header.extend(rate.to_le_bytes());
        header.extend((rate * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
        header.extend((channels * bits / 8).to_le_bytes());
        header.extend(bits.to_le_bytes());
        header.extend(b"data");
        header.extend(data_len.to_le_bytes());
        header
    }

    #[test]
    fn sniff_resolves_a_header_at_every_prefix() {
        let header = wav_header(7, 1, 8_000, 8, 0);
        for end in 0..header.len() {
            assert_eq!(sniff_riff(&header[..end], 1024), Ok(Sniff::Incomplete));
        }
        assert_eq!(
            sniff_riff(&header, 1024),
            Ok(Sniff::Header(RiffHeader {
                encoding: Ok(Encoding::Mulaw),
                sample_rate_hz: 8_000,
                channels: 1,
                data_offset: 44,
                data_length: None,
            }))
        );
    }

    #[test]
    fn sniff_refuses_what_cannot_become_a_header() {
        let detail = |bytes: &[u8], bound| sniff_riff(bytes, bound).unwrap_err().detail;
        assert_eq!(
            detail(b"OggS", 1024),
            "the audio does not begin with a RIFF/WAVE header"
        );
        assert_eq!(
            detail(&wav_header(1, 1, 16_000, 16, 8)[..20], 20),
            "no complete RIFF/WAVE header within 20 bytes"
        );
        let Ok(Sniff::Header(float)) = sniff_riff(&wav_header(3, 1, 16_000, 32, 8), 1024) else {
            panic!("a float WAVE header parses");
        };
        assert_eq!(float.encoding, Err("WAVE_FORMAT_0x0003_32BIT".to_owned()));
        assert_eq!(float.data_length, Some(8));
    }
}
