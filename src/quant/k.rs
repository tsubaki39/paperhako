use super::{BLOCK, DType, half};
use crate::{Error, Result, f16};

pub(crate) const SIZE: usize = 256;

pub(crate) struct Group {
    pub(crate) codes: [i8; BLOCK],
    pub(crate) scales: [f32; 2],
    pub(crate) min: f32,
}

impl Group {
    #[inline]
    pub(crate) fn value(&self, lane: usize) -> f32 {
        self.scales[lane / 16] * f32::from(self.codes[lane]) - self.min
    }
}

pub(crate) struct Superblock<'a> {
    dtype: DType,
    bytes: &'a [u8],
    scale: f32,
    min: f32,
}

impl<'a> Superblock<'a> {
    #[inline(always)]
    pub(crate) fn new(dtype: DType, bytes: &'a [u8]) -> Self {
        let (scale, min) = if dtype == DType::Q6_K {
            (half(&bytes[208..]), 0.)
        } else {
            (half(bytes), half(&bytes[2..]))
        };
        Self {
            dtype,
            bytes,
            scale,
            min,
        }
    }

    #[inline(always)]
    pub(crate) fn group(&self, index: usize) -> Group {
        // Q6_K splits each group across two low nibbles and a separate
        // two-bit plane, with an independent signed scale per 16 lanes.
        if self.dtype == DType::Q6_K {
            let lo = (index / 4 * 2 + index % 2) * BLOCK;
            let hi = 128 + (index / 4) * BLOCK;
            let low = &self.bytes[lo..lo + BLOCK];
            let high = &self.bytes[hi..hi + BLOCK];
            let codes = core::array::from_fn(|i| {
                let nibble = (low[i] >> (4 * (index / 2 % 2))) & 15;
                let top = (high[i] >> (2 * (index % 4))) & 3;
                (nibble | (top << 4)) as i8 - 32
            });
            let scales =
                core::array::from_fn(|j| self.scale * self.bytes[192 + 2 * index + j] as i8 as f32);
            return Group {
                codes,
                scales,
                min: 0.,
            };
        }

        // Eight pairs of 6-bit scale and minimum indices occupy twelve bytes.
        let table = &self.bytes[4..16];
        let (sc, mn) = if index < 4 {
            (table[index] & 63, table[index + 4] & 63)
        } else {
            let pair = table[index + 4];
            (
                (pair & 15) | ((table[index - 4] >> 6) << 4),
                (pair >> 4) | ((table[index] >> 6) << 4),
            )
        };
        let fifth = self.dtype == DType::Q5_K;
        let start = if fifth { 48 } else { 16 } + (index / 2) * BLOCK;
        let low = &self.bytes[start..start + BLOCK];
        let high = &self.bytes[16..48];
        let shift = 4 * (index % 2);
        let codes = if fifth {
            core::array::from_fn(|i| {
                let nibble = (low[i] >> shift) & 15;
                let top = ((high[i] >> index) & 1) << 4;
                (nibble | top) as i8
            })
        } else {
            core::array::from_fn(|i| ((low[i] >> shift) & 15) as i8)
        };
        Group {
            codes,
            scales: [sc as f32 * self.scale; 2],
            min: mn as f32 * self.min,
        }
    }

    pub(crate) fn decode(&self, start: usize, dst: &mut [f32]) {
        debug_assert!(start.is_multiple_of(BLOCK) && start + dst.len() <= SIZE);
        for (i, out) in dst.chunks_mut(BLOCK).enumerate() {
            let group = self.group(start / BLOCK + i);
            for (j, v) in out.iter_mut().enumerate() {
                *v = group.value(j);
            }
        }
    }
}

fn store_scale(scale: f32, dst: &mut [u8]) -> Result<f32> {
    let d = f16::from_f32(scale);
    if !d.is_finite() {
        return Err(Error::Invalid("quantization scale exceeds f16 range"));
    }
    dst[..2].copy_from_slice(&d.to_le_bytes());
    Ok(d.to_f32())
}

fn code(value: f32, scale: f32) -> i32 {
    if scale == 0.0 {
        0
    } else {
        (value / scale).round_ties_even() as i32
    }
}

// Fit the linear reconstruction to the initial integer codes. Constrain
// the affine intercept to be nonpositive, as required by Q4_K and Q5_K.
fn fit(data: &[f32], scale: f32, min: f32, max_code: i32) -> (f32, f32, f32) {
    if scale == 0. || !scale.is_finite() {
        return (scale, min, 0.);
    }
    let mut sx = 0.;
    let mut sq = 0.;
    let mut sqq = 0.;
    let mut sqx = 0.;
    for &x in data {
        let q = code(x + min, scale).clamp(0, max_code) as f64;
        sx += f64::from(x);
        sq += q;
        sqq += q * q;
        sqx += q * f64::from(x);
    }
    let n = data.len() as f64;
    let det = n * sqq - sq * sq;
    if det > 0. {
        let slope = (n * sqx - sx * sq) / det;
        let offset = (slope * sq - sx) / n;
        if offset >= 0. {
            return (slope as f32, offset as f32, (sq / n) as f32);
        }
        return ((sqx / sqq) as f32, 0., (sq / n) as f32);
    }
    (scale, min, (sq / n) as f32)
}

// Reconstruct each scale from the emitted bits before rounding weights.
pub(super) fn encode(dtype: DType, data: &[f32], dst: &mut [u8]) -> Result<()> {
    if data.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("non-finite quantization input"));
    }
    dst.fill(0);
    if dtype == DType::Q6_K {
        return encode_q6(data, dst);
    }
    let fifth = dtype == DType::Q5_K;
    let max_code = if fifth { 31 } else { 15 };
    let mut scales = [0.; 8];
    let mut mins = [0.; 8];
    let mut means = [0.; 8];
    for (i, part) in data.chunks(BLOCK).enumerate() {
        let lo = part.iter().copied().fold(0., f32::min);
        let hi = part.iter().copied().fold(0., f32::max);
        (scales[i], mins[i], means[i]) = fit(part, (hi - lo) / max_code as f32, -lo, max_code);
    }
    let d = store_scale(scales.into_iter().fold(0., f32::max) / 63., dst)?;
    let dm = store_scale(mins.into_iter().fold(0., f32::max) / 63., &mut dst[2..])?;
    for (i, part) in data.chunks(BLOCK).enumerate() {
        let sc = code(scales[i], d).min(63) as u8;
        // Compensate for rounding the scale at the group mean.
        let min = mins[i] + (sc as f32 * d - scales[i]) * means[i];
        let mn = code(min, dm).clamp(0, 63) as u8;
        let table = &mut dst[4..16];
        if i < 4 {
            table[i] = sc;
            table[i + 4] = mn;
        } else {
            table[i + 4] = (sc & 15) | (mn << 4);
            table[i - 4] |= (sc >> 4) << 6;
            table[i] |= (mn >> 4) << 6;
        }
        let begin = if fifth { 48 } else { 16 } + (i / 2) * BLOCK;
        for (j, &v) in part.iter().enumerate() {
            let q = code(v + mn as f32 * dm, sc as f32 * d).clamp(0, max_code) as u8;
            dst[begin + j] |= (q & 15) << (i % 2 * 4);
            if fifth {
                dst[16 + j] |= (q >> 4) << i;
            }
        }
    }
    Ok(())
}

fn encode_q6(data: &[f32], dst: &mut [u8]) -> Result<()> {
    let mut scales = [0.; 16];
    let mut peak = 0.0f32;
    for (i, part) in data.chunks(16).enumerate() {
        let signed_peak = part
            .iter()
            .copied()
            .fold(0.0f32, |a, b| if a.abs() >= b.abs() { a } else { b });
        let initial = signed_peak / -32.;
        let mut sqx = 0.;
        let mut sqq = 0.;
        for &x in part {
            let q = code(x, initial).clamp(-32, 31) as f64;
            sqx += q * f64::from(x);
            sqq += q * q;
        }
        scales[i] = if sqq > 0. { (sqx / sqq) as f32 } else { 0. };
        if scales[i].abs() > peak.abs() {
            peak = scales[i];
        }
    }
    let d = store_scale(peak / -128., &mut dst[208..])?;
    for (i, part) in data.chunks(16).enumerate() {
        let sc = code(scales[i], d).clamp(-128, 127) as i8;
        dst[192 + i] = sc as u8;
        for (j, &v) in part.iter().enumerate() {
            let q = (code(v, sc as f32 * d).clamp(-32, 31) + 32) as u8;
            let p = i * 16 + j;
            dst[p / 128 * 64 + p % 64] |= (q & 15) << (p / 64 % 2 * 4);
            dst[128 + p / 128 * 32 + p % 32] |= (q >> 4) << (p / 32 % 4 * 2);
        }
    }
    Ok(())
}
