use super::{InputBlock, half};
use core::arch::wasm32::*;
use zerocopy::IntoBytes;

#[inline]
fn reduce(x: v128) -> f32 {
    let half = f32x4_add(x, i32x4_shuffle::<2, 3, 0, 1>(x, x));
    f32x4_extract_lane::<0>(half) + f32x4_extract_lane::<1>(half)
}

#[inline]
pub(super) fn dot(x: &[f32], y: &[super::F32Word]) -> f32 {
    let mut sums = [f32x4_splat(0.0); 4];
    let mut i = 0;
    while i + 16 <= x.len() {
        for (j, sum) in sums.iter_mut().enumerate() {
            let k = i + 4 * j;
            // SAFETY: x and y have equal lengths and k+4 <= i+16.
            let (a, b) = unsafe {
                (
                    v128_load(x.as_ptr().add(k).cast()),
                    v128_load(y.as_ptr().add(k).cast()),
                )
            };
            *sum = f32x4_add(*sum, f32x4_mul(a, b));
        }
        i += 16;
    }
    let mut result = reduce(f32x4_add(
        f32x4_add(sums[0], sums[1]),
        f32x4_add(sums[2], sums[3]),
    ));
    for j in i..x.len() {
        result += x[j] * f32::from_ne_bytes(y[j]);
    }
    result
}

// Share the loop between aligned slices and embedded, unaligned GGUF data.
#[inline(never)]
pub(super) fn gemv(x: &[f32], w: &[super::F32Word], dst: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len()).zip(dst) {
        *out = dot(x, row);
    }
}

#[inline]
fn mul16(a: v128, b: v128) -> v128 {
    let low = i32x4_dot_i16x8(i16x8_extend_low_i8x16(a), i16x8_extend_low_i8x16(b));
    let high = i32x4_dot_i16x8(i16x8_extend_high_i8x16(a), i16x8_extend_high_i8x16(b));
    i32x4_add(low, high)
}

pub(super) fn quant_tile<const Q4: bool, const R: usize>(
    x: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    let size = if Q4 { 18 } else { 34 };
    super::quant_tiles::<Q4, R, 1>(x, w, stride, dst, start, |part, [row]| {
        let mut acc = [f32x4_splat(0.0); R];
        for (inputs, block) in part.iter().zip(row.chunks_exact(size)) {
            let (weights, weight_scale) = if Q4 {
                let ([lo, hi], scale) = unpack_quants::<true>(block);
                (
                    [
                        i16x8_extend_low_i8x16(lo),
                        i16x8_extend_high_i8x16(lo),
                        i16x8_extend_low_i8x16(hi),
                        i16x8_extend_high_i8x16(hi),
                    ],
                    scale,
                )
            } else {
                (extend_bytes(&block[2..]), block_scale::<Q4>(block))
            };
            for (sum, input) in acc.iter_mut().zip(inputs) {
                let a = extend_bytes(input.values.as_bytes());
                let dots: [v128; 4] = core::array::from_fn(|i| i32x4_dot_i16x8(a[i], weights[i]));
                let dots = i32x4_add(i32x4_add(dots[0], dots[1]), i32x4_add(dots[2], dots[3]));
                let scale = f32x4_splat(input.scale * weight_scale);
                *sum = f32x4_add(*sum, f32x4_mul(f32x4_convert_i32x4(dots), scale));
            }
        }
        [acc.map(reduce)]
    })
}

#[inline]
fn extend_bytes(bytes: &[u8]) -> [v128; 4] {
    let bytes = bytes.first_chunk::<32>().unwrap();
    // SAFETY: the four widening loads span exactly 32 bytes.
    core::array::from_fn(|i| unsafe { i16x8_load_extend_i8x8(bytes.as_ptr().add(i * 8).cast()) })
}

#[inline]
fn widen_half(bits: v128) -> v128 {
    let sign = v128_and(i32x4_shl(bits, 16), i32x4_splat(i32::MIN));
    let abs = v128_and(bits, i32x4_splat(0x7fff));
    // Exponent 31 becomes 255 before scaling, preserving infinity and NaN.
    let wide = i32x4_add(i32x4_shl(abs, 13), i32x4_splat(0x7000_0000));
    let normal = f32x4_mul(wide, f32x4_splat(f32::from_bits(0x0780_0000)));
    let tiny = f32x4_mul(f32x4_convert_i32x4(abs), f32x4_splat(1.0 / 16_777_216.0));
    v128_or(
        sign,
        v128_bitselect(tiny, normal, i32x4_lt(abs, i32x4_splat(1024))),
    )
}

// Widen eight values together. For F16, shifting away the sign lets a
// single comparison catch both zeros and subnormals in either half.
#[inline]
fn decode_eight(dtype: super::DType, h: v128) -> [v128; 2] {
    if dtype == super::DType::BF16 {
        // BF16 occupies the high word of each float. Interleave zero
        // low words directly, preserving the sign and NaN payload bits.
        let zeros = i16x8_splat(0);
        return [
            i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(zeros, h),
            i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(zeros, h),
        ];
    }
    if v128_any_true(u16x8_lt(i16x8_shl(h, 1), i16x8_splat(0x800))) {
        return [
            widen_half(u32x4_extend_low_u16x8(h)),
            widen_half(u32x4_extend_high_u16x8(h)),
        ];
    }
    // The signed extension supplies the sign bit. Move the mantissa and
    // exponent into place, then rebase as in widen_half, including Inf/NaN.
    let expand = |v| {
        let shifted = v128_and(i32x4_shl(v, 13), i32x4_splat(0x8fff_ffffu32 as i32));
        let wide = i32x4_add(shifted, i32x4_splat(0x7000_0000));
        f32x4_mul(wide, f32x4_splat(f32::from_bits(0x0780_0000)))
    };
    [
        expand(i32x4_extend_low_i16x8(h)),
        expand(i32x4_extend_high_i16x8(h)),
    ]
}

#[inline]
fn half_dot<const R: usize>(dtype: super::DType, x: &[f32], w: &[u8], k: usize) -> [f32; R] {
    let mut sums = [[f32x4_splat(0.0); 2]; R];
    for (j, bytes) in w.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: each complete chunk holds eight weights. The input tile
        // contains R rows of k floats and 8*j + 8 <= k.
        let h = unsafe { v128_load(bytes.as_ptr().cast()) };
        let weights = decode_eight(dtype, h);
        for (lane, weight) in weights.into_iter().enumerate() {
            for (r, sum) in sums.iter_mut().enumerate() {
                let i = r * k + j * 8 + lane * 4;
                let a = unsafe { v128_load(x.as_ptr().add(i).cast()) };
                sum[lane] = f32x4_add(sum[lane], f32x4_mul(a, weight));
            }
        }
    }
    sums.map(|[a, b]| reduce(f32x4_add(a, b)))
}

pub(super) fn half_gemv(dtype: super::DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    let i = x.len() / 8 * 8;
    for (row, out) in w.chunks_exact(x.len() * 2).zip(dst) {
        let [mut sum] = half_dot::<1>(dtype, x, row, x.len());
        for (&a, b) in x[i..].iter().zip(row[2 * i..].as_chunks::<2>().0) {
            sum += a * if dtype == super::DType::F16 {
                half(b)
            } else {
                super::bfloat(b)
            };
        }
        *out = sum;
    }
}

pub(super) fn half_batch(batch: &mut super::HalfBatch<'_>) {
    let (k, dtype) = (batch.k, batch.dtype);
    batch.groups::<8, 1, 8>(|x, w| [half_dot(dtype, x, w, k)]);
    batch.groups::<4, 1, 8>(|x, w| [half_dot(dtype, x, w, k)]);
    batch.groups::<2, 1, 8>(|x, w| [half_dot(dtype, x, w, k)]);
}

pub(super) fn unpack_f16(src: &[[u8; 16]], dst: &mut [[f32; 8]]) {
    for (bytes, values) in src.iter().zip(dst) {
        // SAFETY: the buffer sizes cover one vector load and two stores.
        unsafe {
            let h = v128_load(bytes.as_ptr().cast());
            let [a, b] = decode_eight(super::DType::F16, h);
            v128_store(values.as_mut_ptr().cast(), a);
            v128_store(values.as_mut_ptr().add(4).cast(), b);
        }
    }
}

pub(super) fn weighted_half(dtype: super::DType, scores: &[f32], values: &[u8], dst: &mut [f32]) {
    let width = dst.len() * 2;
    let (vectors, tail) = dst.as_chunks_mut::<8>();
    for (&a, row) in scores.iter().zip(values.chunks_exact(width)) {
        let (blocks, rest) = row.as_chunks::<16>();
        let score = f32x4_splat(a);
        for (y, bytes) in vectors.iter_mut().zip(blocks) {
            // SAFETY: each complete block contains eight half values.
            let bits = unsafe { v128_load(bytes.as_ptr().cast()) };
            for (lane, v) in y
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(decode_eight(dtype, bits))
            {
                // SAFETY: the load and store both span one four-float chunk.
                unsafe {
                    let p = lane.as_mut_ptr().cast();
                    v128_store(p, f32x4_add(v128_load(p), f32x4_mul(score, v)));
                }
            }
        }
        for (y, bytes) in tail.iter_mut().zip(rest.as_chunks::<2>().0) {
            *y += a * if dtype == super::DType::F16 {
                half(bytes)
            } else {
                super::bfloat(bytes)
            };
        }
    }
}

#[inline]
fn unpack_quants<const Q4: bool>(block: &[u8]) -> ([v128; 2], f32) {
    let data = &block[2..if Q4 { 18 } else { 34 }];
    // SAFETY: data holds one complete vector for Q4 and two for Q8.
    let (lo, hi) = unsafe {
        let p = data.as_ptr();
        let q = v128_load(p.cast());
        if Q4 {
            let bias = i8x16_splat(8);
            let lo = i8x16_sub(v128_and(q, i8x16_splat(15)), bias);
            let hi = i8x16_sub(u8x16_shr(q, 4), bias);
            (lo, hi)
        } else {
            (q, v128_load(p.add(16).cast()))
        }
    };
    ([lo, hi], block_scale::<Q4>(block))
}

#[inline]
fn block_scale<const Q4: bool>(block: &[u8]) -> f32 {
    let bits = u32::from(u16::from_le_bytes([block[0], block[1]]));
    // Q8_0 scales are normally positive. Handle negative scales and
    // exceptional values in the general decoder. Q4_0 uses both signs.
    let mag = if Q4 { bits & 0x7fff } else { bits };
    if (0x400..0x7c00).contains(&mag) {
        let sign = if Q4 { (bits & 0x8000) << 16 } else { 0 };
        f32::from_bits(sign | ((mag << 13) + 0x3800_0000))
    } else {
        half(block)
    }
}

pub(super) fn weight_only<const Q4: bool>(x: &[f32], w: &[u8], out: &mut [f32]) {
    let size = if Q4 { 18 } else { 34 };
    let stride = x.len().div_ceil(32) * size;
    let (full, tail) = x.as_chunks::<32>();
    for (row, y) in w.chunks_exact(stride).zip(out) {
        let mut acc = [f32x4_splat(0.0); 4];
        for (part, block) in full.iter().zip(row.chunks_exact(size)) {
            let (values, scale) = unpack_quants::<Q4>(block);
            for (offset, q) in values.into_iter().enumerate() {
                let a = i16x8_extend_low_i8x16(q);
                let b = i16x8_extend_high_i8x16(q);
                let lanes = [
                    i32x4_extend_low_i16x8(a),
                    i32x4_extend_high_i16x8(a),
                    i32x4_extend_low_i16x8(b),
                    i32x4_extend_high_i16x8(b),
                ];
                for (j, lane) in lanes.into_iter().enumerate() {
                    // SAFETY: two groups of four vectors cover exactly 32 inputs.
                    let v = unsafe { v128_load(part.as_ptr().add(16 * offset + 4 * j).cast()) };
                    let w = f32x4_mul(f32x4_convert_i32x4(lane), f32x4_splat(scale));
                    acc[j] = f32x4_add(acc[j], f32x4_mul(v, w));
                }
            }
        }
        let sum = reduce(f32x4_add(
            f32x4_add(acc[0], acc[1]),
            f32x4_add(acc[2], acc[3]),
        ));
        *y = super::finish_dot::<Q4>(sum, tail, &row[full.len() * size..]);
    }
}

#[inline]
pub(super) fn k_dot(x: &[i8; 32], q: &[i8; 32]) -> [i32; 2] {
    core::array::from_fn(|i| {
        // SAFETY: each input contains exactly two 16-lane vectors.
        let partial = unsafe {
            mul16(
                v128_load(x.as_ptr().add(i * 16).cast()),
                v128_load(q.as_ptr().add(i * 16).cast()),
            )
        };
        let pair = i32x4_add(partial, i32x4_shuffle::<2, 3, 0, 1>(partial, partial));
        i32x4_extract_lane::<0>(pair) + i32x4_extract_lane::<1>(pair)
    })
}
