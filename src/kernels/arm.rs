use super::{InputBlock, half};
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn dot(x: &[f32], y: &[super::F32Word]) -> f32 {
    let mut sums = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= x.len() {
        for (j, sum) in sums.iter_mut().enumerate() {
            let k = i + 4 * j;
            // SAFETY: x and y have equal lengths and k+4 <= i+16.
            let (a, b) = unsafe {
                (
                    vld1q_f32(x.as_ptr().add(k)),
                    vreinterpretq_f32_u8(vld1q_u8(y.as_ptr().add(k).cast())),
                )
            };
            *sum = vfmaq_f32(*sum, a, b);
        }
        i += 16;
    }
    let mut result = vaddvq_f32(vaddq_f32(
        vaddq_f32(sums[0], sums[1]),
        vaddq_f32(sums[2], sums[3]),
    ));
    for j in i..x.len() {
        result += x[j] * f32::from_ne_bytes(y[j]);
    }
    result
}

#[target_feature(enable = "neon")]
pub(super) fn gemv(x: &[f32], w: &[super::F32Word], dst: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len()).zip(dst) {
        *out = dot(x, row);
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn mul16(a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let low = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let high = vmull_high_s8(a, b);
    vaddq_s32(vpaddlq_s16(low), vpaddlq_s16(high))
}

#[target_feature(enable = "neon")]
pub(super) fn quant_tile<const Q4: bool, const R: usize>(
    x: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: the CPU supports the optional signed dot product extension.
        unsafe { with_dot::<Q4, R>(x, w, stride, dst, start) }
    } else {
        // SAFETY: the false specialization uses only baseline NEON.
        unsafe { tile::<Q4, R, false>(x, w, stride, dst, start) }
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn with_dot<const Q4: bool, const R: usize>(
    x: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    // SAFETY: dotprod is enabled for this function.
    unsafe { tile::<Q4, R, true>(x, w, stride, dst, start) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn tile<const Q4: bool, const R: usize, const DOT: bool>(
    x: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    let size = if Q4 { 18 } else { 34 };
    super::quant_tiles::<Q4, R, 1>(x, w, stride, dst, start, |part, [row]| {
        let mut acc = [vdupq_n_f32(0.0); R];
        for (inputs, block) in part.iter().zip(row.chunks_exact(size)) {
            let ([lo, hi], weight_scale) = unpack_quants::<Q4>(block);
            for (sum, input) in acc.iter_mut().zip(inputs) {
                // SAFETY: both 16-byte loads fit in the fixed-size input block.
                let (a, b) = unsafe {
                    let a = vld1q_s8(input.values.as_ptr());
                    let b = vld1q_s8(input.values.as_ptr().add(16));
                    (a, b)
                };
                let dots = if DOT {
                    // SAFETY: DOT=true is instantiated only by with_dot.
                    unsafe { vdotq_s32(vdotq_s32(vdupq_n_s32(0), a, lo), b, hi) }
                } else {
                    vaddq_s32(mul16(a, lo), mul16(b, hi))
                };
                *sum = vfmaq_n_f32(*sum, vcvtq_f32_s32(dots), input.scale * weight_scale);
            }
        }
        [acc.map(|v| vaddvq_f32(v))]
    })
}

#[target_feature(enable = "neon")]
pub(super) fn half_gemv(dtype: super::DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len() * 2).zip(dst) {
        let mut sums = [vdupq_n_f32(0.0); 2];
        let mut i = 0;
        while i + 8 <= x.len() {
            for (j, sum) in sums.iter_mut().enumerate() {
                let k = i + j * 4;
                // SAFETY: k+4 <= x.len() and the encoded row has two bytes per element.
                let (a, b) = unsafe {
                    (
                        vld1q_f32(x.as_ptr().add(k)),
                        vld1_u8(row.as_ptr().add(2 * k)),
                    )
                };
                let values = decode_half(dtype, b);
                *sum = vfmaq_f32(*sum, a, values);
            }
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(sums[0], sums[1]));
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

#[target_feature(enable = "neon")]
pub(super) fn unpack_f16(src: &[[u8; 16]], dst: &mut [[f32; 8]]) {
    for (bytes, values) in src.iter().zip(dst) {
        // SAFETY: the buffer sizes cover one vector load and two stores.
        unsafe {
            let raw = vld1q_u8(bytes.as_ptr());
            #[cfg(target_endian = "big")]
            let raw = vrev16q_u8(raw);
            let h = vreinterpretq_f16_u8(raw);
            vst1q_f32(values.as_mut_ptr(), vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(values.as_mut_ptr().add(4), vcvt_f32_f16(vget_high_f16(h)));
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn decode_half(dtype: super::DType, b: uint8x8_t) -> float32x4_t {
    let b = vreinterpret_u16_u8(b);
    #[cfg(target_endian = "big")]
    let b = vreinterpret_u16_u8(vrev16_u8(vreinterpret_u8_u16(b)));
    if dtype == super::DType::F16 {
        vcvt_f32_f16(vreinterpret_f16_u16(b))
    } else {
        vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b), 16))
    }
}

// Interleaving twice transposes each 4 by 4 square in registers.
#[target_feature(enable = "neon")]
pub(super) fn pack_half(
    kind: super::DType,
    data: &[u8],
    row_bytes: usize,
    dst: &mut [[f32; super::gemm::NR]],
) {
    super::gemm::pack_squares::<4>(
        data,
        row_bytes,
        dst,
        |cols| {
            let [a, b, c, d] = cols.map(|col| {
                // SAFETY: each column holds four unaligned half words.
                let bits = unsafe { vld1_u8(col.as_ptr().cast()) };
                decode_half(kind, bits)
            });
            let ac_lo = vzip1q_f32(a, c);
            let bd_lo = vzip1q_f32(b, d);
            let ac_hi = vzip2q_f32(a, c);
            let bd_hi = vzip2q_f32(b, d);
            let rows = [
                vzip1q_f32(ac_lo, bd_lo),
                vzip2q_f32(ac_lo, bd_lo),
                vzip1q_f32(ac_hi, bd_hi),
                vzip2q_f32(ac_hi, bd_hi),
            ];
            rows.map(|row| {
                let mut out = [0.; 4];
                // SAFETY: out has room for all four lanes.
                unsafe { vst1q_f32(out.as_mut_ptr(), row) };
                out
            })
        },
        |v| {
            if kind == super::DType::F16 {
                half(v)
            } else {
                super::bfloat(v)
            }
        },
    )
}

#[target_feature(enable = "neon")]
pub(super) fn weighted_half(dtype: super::DType, scores: &[f32], values: &[u8], dst: &mut [f32]) {
    let width = dst.len() * 2;
    let (vectors, tail) = dst.as_chunks_mut::<4>();
    for (&a, row) in scores.iter().zip(values.chunks_exact(width)) {
        let (blocks, rest) = row.as_chunks::<8>();
        for (y, bytes) in vectors.iter_mut().zip(blocks) {
            // SAFETY: each block holds one half-precision value per output lane.
            unsafe {
                let b = vld1_u8(bytes.as_ptr());
                let p = y.as_mut_ptr();
                let sum = vfmaq_n_f32(vld1q_f32(p), decode_half(dtype, b), a);
                vst1q_f32(p, sum);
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
#[target_feature(enable = "neon")]
fn unpack_quants<const Q4: bool>(block: &[u8]) -> ([int8x16_t; 2], f32) {
    let data = &block[2..if Q4 { 18 } else { 34 }];
    // SAFETY: data holds one complete vector for Q4 and two for Q8.
    let (lo, hi) = unsafe {
        let p = data.as_ptr();
        let q = vld1q_u8(p);
        if Q4 {
            let bias = vdupq_n_u8(8);
            let lo = vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), bias);
            let hi = vsubq_u8(vshrq_n_u8(q, 4), bias);
            (vreinterpretq_s8_u8(lo), vreinterpretq_s8_u8(hi))
        } else {
            (vreinterpretq_s8_u8(q), vld1q_s8(p.add(16).cast()))
        }
    };
    let bits = u16::from_le_bytes([block[0], block[1]]);
    let weight_scale = vgetq_lane_f32::<0>(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))));

    ([lo, hi], weight_scale)
}

#[target_feature(enable = "neon")]
pub(super) fn weight_only<const Q4: bool>(x: &[f32], w: &[u8], out: &mut [f32]) {
    let size = if Q4 { 18 } else { 34 };
    let stride = x.len().div_ceil(32) * size;
    let (full, tail) = x.as_chunks::<32>();
    for (row, y) in w.chunks_exact(stride).zip(out) {
        let mut acc = [vdupq_n_f32(0.0); 4];
        for (part, block) in full.iter().zip(row.chunks_exact(size)) {
            let (values, scale) = unpack_quants::<Q4>(block);
            for (offset, q) in values.into_iter().enumerate() {
                let a = vmovl_s8(vget_low_s8(q));
                let b = vmovl_high_s8(q);
                let lanes = [
                    vmovl_s16(vget_low_s16(a)),
                    vmovl_high_s16(a),
                    vmovl_s16(vget_low_s16(b)),
                    vmovl_high_s16(b),
                ];
                for (j, lane) in lanes.into_iter().enumerate() {
                    // SAFETY: two groups of four vectors cover exactly 32 inputs.
                    let v = unsafe { vld1q_f32(part.as_ptr().add(16 * offset + 4 * j)) };
                    let w = vmulq_n_f32(vcvtq_f32_s32(lane), scale);
                    acc[j] = vfmaq_f32(acc[j], v, w);
                }
            }
        }
        let sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(acc[0], acc[1]),
            vaddq_f32(acc[2], acc[3]),
        ));
        *y = super::finish_dot::<Q4>(sum, tail, &row[full.len() * size..]);
    }
}

#[inline]
pub(super) fn k_dot(x: &[i8; 32], q: &[i8; 32]) -> [i32; 2] {
    core::array::from_fn(|i| {
        // SAFETY: NEON is enabled and both slices contain two complete vectors.
        unsafe {
            vaddvq_s32(mul16(
                vld1q_s8(x.as_ptr().add(i * 16)),
                vld1q_s8(q.as_ptr().add(i * 16)),
            ))
        }
    })
}

#[target_feature(enable = "neon")]
pub(super) fn half_batch(batch: &mut super::HalfBatch<'_>) {
    half_rows::<8>(batch);
    half_rows::<4>(batch);
    half_rows::<2>(batch);
}

#[target_feature(enable = "neon")]
fn half_rows<const R: usize>(batch: &mut super::HalfBatch<'_>) {
    let (k, dtype) = (batch.k, batch.dtype);
    batch.groups::<R, 1, 8>(|x, w| {
        let mut sums = [[vdupq_n_f32(0.); 2]; R];
        for j in (0..k / 8 * 8).step_by(8) {
            for lane in 0..2 {
                let i = j + lane * 4;
                // SAFETY: the tile holds k half values and R*k inputs.
                // Only complete groups of eight enter this loop.
                let bits = unsafe { vld1_u8(w.as_ptr().add(i * 2)) };
                let weight = decode_half(dtype, bits);
                for (r, sum) in sums.iter_mut().enumerate() {
                    let a = unsafe { vld1q_f32(x.as_ptr().add(r * k + i)) };
                    sum[lane] = vfmaq_f32(sum[lane], a, weight);
                }
            }
        }
        [sums.map(|[a, b]| vaddvq_f32(vaddq_f32(a, b)))]
    });
}
