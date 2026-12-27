use crate::error::{check_len, product};
use crate::{Error, Result, bf16, f16};

pub(crate) mod k;

pub(crate) const BLOCK: usize = 32;

/// Little-endian weight format used by [`crate::Matrix`] and [`crate::Gguf`].
///
/// Each row starts a new block. Locally packed matrices can use a partial
/// final block, while GGUF requires whole blocks in every row.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[allow(non_camel_case_types)]
pub enum DType {
    /// IEEE 754 single precision.
    F32,
    /// IEEE 754 half precision.
    F16,
    /// Bfloat16.
    BF16,
    /// 32 signed 8-bit codes with a shared half-precision scale.
    Q8_0,
    /// 32 packed 4-bit codes with a shared half-precision scale.
    Q4_0,
    /// 256 values with 4-bit codes, group scales and minima.
    Q4_K,
    /// 256 values with 5-bit codes, group scales and minima.
    Q5_K,
    /// 256 values with 6-bit codes and signed group scales.
    Q6_K,
}

impl TryFrom<u32> for DType {
    type Error = Error;

    fn try_from(id: u32) -> Result<Self> {
        Self::from_gguf_id(id)
    }
}

impl DType {
    /// Looks up a GGUF tensor type ID, returning [`Error::UnsupportedType`]
    /// for unrecognized IDs. Also available via `DType::try_from(id)`.
    pub const fn from_gguf_id(id: u32) -> Result<Self> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            30 => Ok(Self::BF16),
            _ => Err(Error::UnsupportedType(id)),
        }
    }

    /// Whether a block encodes multiple values with shared scales.
    pub const fn is_quantized(self) -> bool {
        self.block_len() > 1
    }

    /// Logical values per block, or one for floating-point formats.
    pub const fn block_len(self) -> usize {
        match self {
            Self::Q8_0 | Self::Q4_0 => BLOCK,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => k::SIZE,
            _ => 1,
        }
    }

    /// Bytes per block, including any scales and minima.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Encoded length of one row, rounding up to a whole block.
    ///
    /// Returns an error for zero columns or an overflowing byte count.
    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        if cols == 0 {
            return Err(Error::Shape);
        }
        product(cols.div_ceil(self.block_len()), self.block_bytes())
    }

    /// Storage in bytes for `[rows, cols]`, including per-row padding.
    ///
    /// Fails for a zero dimension or an overflowing byte count.
    ///
    /// ```
    /// use paperhako::DType;
    /// // Each of the two rows needs two 18-byte blocks.
    /// assert_eq!(DType::Q4_0.byte_len([2, 33])?, 72);
    /// # Ok::<(), paperhako::Error>(())
    /// ```
    pub fn byte_len(self, [rows, cols]: [usize; 2]) -> Result<usize> {
        if rows == 0 {
            return Err(Error::Shape);
        }
        product(rows, self.row_bytes(cols)?)
    }

    /// Encodes consecutive rows of `cols` values into an existing byte slice.
    ///
    /// # Errors
    ///
    /// Requires at least one complete nonempty row and exactly
    /// [`Self::byte_len`] destination bytes. Quantized formats reject non-finite
    /// inputs and scales outside the `f16` range. Earlier blocks may already
    /// have been written if quantization fails.
    pub fn encode_into(self, data: &[f32], cols: usize, dst: &mut [u8]) -> Result<()> {
        if cols == 0 || data.is_empty() || !data.len().is_multiple_of(cols) {
            return Err(Error::Shape);
        }
        check_len(dst.len(), self.byte_len([data.len() / cols, cols])?)?;
        match self {
            Self::F32 => {
                for (x, bytes) in data.iter().zip(dst.as_chunks_mut::<4>().0) {
                    bytes.copy_from_slice(&x.to_le_bytes());
                }
            }
            Self::F16 | Self::BF16 => encode_half(self, data, dst),
            Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::Q4_0 | Self::Q8_0 => {
                let row_bytes = self.row_bytes(cols)?;
                for (row, out) in data.chunks_exact(cols).zip(dst.chunks_exact_mut(row_bytes)) {
                    for (src, block) in row
                        .chunks(self.block_len())
                        .zip(out.chunks_exact_mut(self.block_bytes()))
                    {
                        if self.block_len() == k::SIZE {
                            k::encode(self, src, block)?;
                        } else {
                            encode_block(self, src, block)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn encode_half(dtype: DType, data: &[f32], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), data.len() * 2);
    for (&x, bytes) in data.iter().zip(dst.as_chunks_mut::<2>().0) {
        let value = if dtype == DType::F16 {
            f16::from_f32(x).to_bits()
        } else {
            bf16::from_f32(x).to_bits()
        };
        *bytes = value.to_le_bytes();
    }
}

#[inline]
pub(crate) fn half(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline]
pub(crate) fn bfloat(bytes: &[u8]) -> f32 {
    bf16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

fn encode_block(kind: DType, src: &[f32], dst: &mut [u8]) -> Result<()> {
    let mut peak = 0.0f32;
    for &x in src {
        if !x.is_finite() {
            return Err(Error::Invalid("non-finite quantization input"));
        }
        if x.abs() > peak.abs() {
            peak = x;
        }
    }
    let scale = if kind == DType::Q4_0 {
        peak / -8.0
    } else {
        peak.abs() / 127.0
    };
    let bits = f16::from_f32(scale).to_bits();
    if bits & 0x7fff == 0x7c00 {
        return Err(Error::Invalid("quantization scale exceeds f16 range"));
    }
    dst[..2].copy_from_slice(&bits.to_le_bytes());
    // Codes use the original scale, even if its stored f16 rounds to zero.
    let inv = scale.recip();
    let inv = if inv.is_finite() { inv } else { 0.0 };
    if kind == DType::Q8_0 {
        dst[2..].fill(0);
        for (&x, byte) in src.iter().zip(&mut dst[2..]) {
            *byte = (x * inv).round() as i8 as u8;
        }
    } else {
        // Q4_0 packs lanes i and i+16 together. Unused lanes represent zero.
        let nibble = |i| ((src.get(i).copied().unwrap_or(0.0) * inv + 8.5) as u8).min(15);
        for (i, byte) in dst[2..].iter_mut().enumerate() {
            *byte = nibble(i) | (nibble(i + 16) << 4);
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn qvalue<const Q4: bool>(block: &[u8], i: usize) -> i8 {
    if Q4 {
        ((block[2 + i % 16] >> (i / 16 * 4)) & 0xf) as i8 - 8
    } else {
        block[2 + i] as i8
    }
}

pub(crate) fn decode_row(dtype: DType, bytes: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::F32 => {
            for (x, b) in dst.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *x = f32::from_le_bytes(*b);
            }
        }
        DType::F16 => crate::kernels::decode_f16(bytes, dst),
        DType::BF16 => {
            for (x, b) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *x = bfloat(b);
            }
        }
        DType::Q4_K | DType::Q5_K | DType::Q6_K => {
            for (out, raw) in dst
                .chunks_mut(k::SIZE)
                .zip(bytes.chunks_exact(dtype.block_bytes()))
            {
                k::Superblock::new(dtype, raw).decode(0, out);
            }
        }
        DType::Q4_0 | DType::Q8_0 => {
            for (chunk, block) in dst
                .chunks_mut(BLOCK)
                .zip(bytes.chunks_exact(dtype.block_bytes()))
            {
                let scale = half(block);
                for (i, x) in chunk.iter_mut().enumerate() {
                    let q = if dtype == DType::Q4_0 {
                        qvalue::<true>(block, i)
                    } else {
                        qvalue::<false>(block, i)
                    };
                    *x = scale * q as f32;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_decoders_match_half_for_all_patterns() {
        let mut bytes = [0u8; 512];
        let mut decoded = [0.0; 256];
        for high in 0..=u8::MAX {
            for (low, pair) in bytes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                *pair = [low as u8, high];
            }
            for kind in [DType::F16, DType::BF16] {
                decode_row(kind, &bytes, &mut decoded);
                for (low, &actual) in decoded.iter().enumerate() {
                    let bits = u16::from_le_bytes([low as u8, high]);
                    let expected = match kind {
                        DType::F16 => f16::from_bits(bits).to_f32(),
                        DType::BF16 => bf16::from_bits(bits).to_f32(),
                        _ => unreachable!(),
                    };
                    if expected.is_nan() {
                        assert!(actual.is_nan());
                    } else {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
            }
        }
    }
}
