use super::{DType, InputBlock};
use core::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
fn reduce(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)))
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn dot(x: &[f32], y: &[super::F32Word]) -> f32 {
    let mut sum = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    // SAFETY: both slices have the same length. Each unaligned load fits
    // entirely in the current 32- or 8-element chunk.
    unsafe {
        while i + 32 <= x.len() {
            for (j, s) in sum.iter_mut().enumerate() {
                let a = _mm256_loadu_ps(x.as_ptr().add(i + 8 * j));
                let b = _mm256_loadu_ps(y.as_ptr().add(i + 8 * j).cast());
                *s = _mm256_fmadd_ps(a, b, *s);
            }
            i += 32;
        }
        while i + 8 <= x.len() {
            let a = _mm256_loadu_ps(x.as_ptr().add(i));
            let b = _mm256_loadu_ps(y.as_ptr().add(i).cast());
            sum[0] = _mm256_fmadd_ps(a, b, sum[0]);
            i += 8;
        }
    }
    let merged = _mm256_add_ps(_mm256_add_ps(sum[0], sum[1]), _mm256_add_ps(sum[2], sum[3]));
    let mut result = reduce(merged);
    for j in i..x.len() {
        result += x[j] * f32::from_ne_bytes(y[j]);
    }
    result
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gemv(x: &[f32], w: &[super::F32Word], dst: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len()).zip(dst) {
        // SAFETY: chunks_exact yields rows of exactly x.len() elements.
        *out = unsafe { dot(x, row) };
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn half_gemv(dtype: DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    let k = x.len();
    let mut batch = super::HalfBatch {
        dtype,
        x,
        w,
        k,
        n: dst.len(),
        dst,
    };
    let grouped = batch.n >= 4 && k >= 16;
    if wide_vectors() {
        // SAFETY: wide_vectors checks both AVX-512 features.
        unsafe {
            if grouped {
                wide_half::<1, 4>(&mut batch);
            } else {
                wide_half::<1, 1>(&mut batch);
            }
        }
    } else if grouped {
        narrow_half::<1, 4>(&mut batch);
    } else {
        narrow_half::<1, 1>(&mut batch);
    }
}

#[inline]
fn wide_vectors() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq")
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn half_batch(batch: &mut super::HalfBatch<'_>) {
    if wide_vectors() {
        // SAFETY: both the AVX-512 arithmetic and the half-vector extract are available.
        unsafe {
            wide_half::<8, 2>(batch);
            wide_half::<4, 2>(batch);
            wide_half::<2, 2>(batch);
        }
    } else {
        narrow_half::<4, 1>(batch);
        narrow_half::<2, 2>(batch);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn half_rows<const R: usize, const C: usize>(
    batch: &mut super::HalfBatch<'_>,
    dot: impl Fn(&[f32], &[u8], usize) -> [[f32; R]; C],
) {
    let k = batch.k;
    if R != 1 {
        return batch.groups::<R, C, 16>(|x, w| dot(x, w, k));
    }
    // Reuse each input load across independent accumulators. Divide
    // the matrix into C contiguous streams so each one advances linearly
    // even when the weights are larger than the cache.
    debug_assert_eq!(batch.x.len(), k);
    let rows = batch.n / C;
    let stride = rows * k;
    let full = k / 16 * 16;
    for i in 0..rows {
        let end = i * k + (C - 1) * stride + k;
        let w = &batch.w[2 * i * k..2 * end];
        for (c, sums) in dot(batch.x, w, stride).into_iter().enumerate() {
            let mut sum = sums[0];
            if full != k {
                let offset = c * stride;
                let tail = &w[2 * (offset + full)..2 * (offset + k)];
                for (&a, bytes) in batch.x[full..].iter().zip(tail.as_chunks::<2>().0) {
                    sum += a * decode_one(batch.dtype, bytes);
                }
            }
            batch.dst[c * rows + i] = sum;
        }
    }
    let cols = rows * C;
    if cols < batch.n {
        // Fewer than four rows remain, so this dispatch uses C = 1.
        half_gemv(
            batch.dtype,
            batch.x,
            &batch.w[2 * cols * k..],
            &mut batch.dst[cols..],
        );
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn narrow_half<const R: usize, const C: usize>(batch: &mut super::HalfBatch<'_>) {
    let (k, dtype) = (batch.k, batch.dtype);
    half_rows::<R, C>(batch, |x, w, stride| {
        let mut sums = [[[_mm256_setzero_ps(); 2]; R]; C];
        let mut j = 0;
        while j + 16 <= k {
            for lane in 0..2 {
                let i = j + 8 * lane;
                // SAFETY: the tile spans R inputs and C rows of k weights
                // spaced by stride. The loop bound ensures i + 8 <= k.
                let inputs: [__m256; R] =
                    core::array::from_fn(|r| unsafe { _mm256_loadu_ps(x.as_ptr().add(r * k + i)) });
                for (c, column) in sums.iter_mut().enumerate() {
                    let bits =
                        unsafe { _mm_loadu_si128(w.as_ptr().add(2 * (c * stride + i)).cast()) };
                    let weight = decode_half(dtype, bits);
                    for r in 0..R {
                        column[r][lane] = _mm256_fmadd_ps(inputs[r], weight, column[r][lane]);
                    }
                }
            }
            j += 16;
        }
        sums.map(|column| column.map(|[a, b]| reduce(_mm256_add_ps(a, b))))
    });
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512dq")]
fn wide_half<const R: usize, const C: usize>(batch: &mut super::HalfBatch<'_>) {
    let (k, dtype) = (batch.k, batch.dtype);
    half_rows::<R, C>(batch, |x, w, stride| {
        let mut sums = [[_mm512_setzero_ps(); R]; C];
        for j in (0..k / 16 * 16).step_by(16) {
            // SAFETY: the tile spans R inputs and C rows of k weights
            // spaced by stride. The loop bound ensures j + 16 <= k.
            let inputs: [__m512; R] =
                core::array::from_fn(|r| unsafe { _mm512_loadu_ps(x.as_ptr().add(r * k + j)) });
            for (c, column) in sums.iter_mut().enumerate() {
                let bits =
                    unsafe { _mm256_loadu_si256(w.as_ptr().add(2 * (c * stride + j)).cast()) };
                let weight = if dtype == DType::F16 {
                    _mm512_cvtph_ps(bits)
                } else {
                    _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16))
                };
                for r in 0..R {
                    column[r] = _mm512_fmadd_ps(inputs[r], weight, column[r]);
                }
            }
        }
        sums.map(|column| {
            column.map(|v| {
                reduce(_mm256_add_ps(
                    _mm512_castps512_ps256(v),
                    _mm512_extractf32x8_ps(v, 1),
                ))
            })
        })
    });
}

// The AVX2 and VNNI reductions group the same four products per lane.
// K-quants share this helper and use VNNI when enabled at build time.
#[inline]
#[target_feature(enable = "avx2")]
fn dot_u8_i8(weights: __m256i, inputs: __m256i) -> __m256 {
    let dots = if cfg!(target_feature = "avxvnni") {
        // SAFETY: the build target enables AVX-VNNI.
        unsafe { _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), weights, inputs) }
    } else if cfg!(all(
        target_feature = "avx512vnni",
        target_feature = "avx512vl"
    )) {
        // SAFETY: the build target enables both AVX-512 VNNI and VL.
        unsafe { _mm256_dpbusd_epi32(_mm256_setzero_si256(), weights, inputs) }
    } else {
        // |weight| <= 128 and |input| <= 127, so pairs fit in signed i16.
        let pairs = _mm256_maddubs_epi16(weights, inputs);
        _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
    };
    _mm256_cvtepi32_ps(dots)
}

#[target_feature(enable = "avx2")]
pub(super) fn encode(x: &[f32; 32]) -> InputBlock {
    // The bit patterns of nonnegative floats are ordered as unsigned
    // integers, including NaNs above infinity. One reduction catches both.
    let v: [__m256; 4] = core::array::from_fn(|i| {
        // SAFETY: four unaligned loads span the complete input block.
        unsafe { _mm256_loadu_ps(x.as_ptr().add(i * 8)) }
    });
    let abs = v.map(|a| _mm256_and_si256(_mm256_castps_si256(a), _mm256_set1_epi32(i32::MAX)));
    let hi = _mm256_max_epu32(
        _mm256_max_epu32(abs[0], abs[1]),
        _mm256_max_epu32(abs[2], abs[3]),
    );
    let hi = _mm_max_epu32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    let hi = _mm_max_epu32(hi, _mm_srli_si128(hi, 8));
    let hi = _mm_max_epu32(hi, _mm_srli_si128(hi, 4));
    let peak = _mm_cvtss_f32(_mm_castsi128_ps(hi));
    if peak == 0.0 {
        return InputBlock::ZERO;
    }
    let inv = 127.0 / peak;
    if !peak.is_finite() || !inv.is_finite() {
        return InputBlock::encode_scalar(x);
    }
    let q = v.map(|a| _mm256_cvtps_epi32(_mm256_mul_ps(a, _mm256_set1_ps(inv))));
    // Both packs are lane-local. Interleave their 32-bit groups back into input order.
    let lo = _mm256_packs_epi32(q[0], q[1]);
    let hi = _mm256_packs_epi32(q[2], q[3]);
    let packed = _mm256_permutevar8x32_epi32(
        _mm256_packs_epi16(lo, hi),
        _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7),
    );
    let mut block = InputBlock {
        scale: peak / 127.0,
        ..InputBlock::ZERO
    };
    // SAFETY: values contains exactly 32 bytes.
    unsafe { _mm256_storeu_si256(block.values.as_mut_ptr().cast(), packed) };
    block
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn quant_tile<const Q4: bool, const R: usize>(
    x: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    let tile = QuantTile::<Q4, R> {
        x,
        w,
        stride,
        dst,
        start,
    };
    // Select once per tile. Native builds can fold the check away entirely.
    if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
        // SAFETY: VL permits the 256-bit form of AVX-512 VNNI.
        return unsafe { tile.avx512_vnni() };
    }
    if is_x86_feature_detected!("avxvnni") {
        // SAFETY: the VEX-encoded form requires AVX-VNNI.
        return unsafe { tile.avx_vnni() };
    }
    tile.run::<false>(|a, b| dot_u8_i8(a, b))
}

struct QuantTile<'a, const Q4: bool, const R: usize> {
    x: &'a [[InputBlock; R]],
    w: &'a [u8],
    stride: usize,
    dst: &'a mut [f32],
    start: usize,
}

impl<const Q4: bool, const R: usize> QuantTile<'_, Q4, R> {
    #[target_feature(enable = "avx2,fma,f16c,avx512vnni,avx512vl")]
    fn avx512_vnni(self) {
        if Q4 && R == 1 && wide_vectors() && is_x86_feature_detected!("avx512bw") {
            // SAFETY: the tile already has VNNI and VL. The checks above
            // cover AVX-512F, DQ and BW for the two-row kernel.
            return unsafe { self.wide_q4() };
        }
        self.run::<true>(|a, b| {
            _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b))
        })
    }

    // Accumulate each output in eight lanes on both VNNI instruction sets.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn q4_vector<A: Copy>(
        self,
        zero: A,
        update: impl Fn(A, __m256i, __m256i, f32, [&[u8; 18]; 2]) -> A,
        finish: impl Fn(A) -> [f32; 2],
    ) {
        let Self {
            x,
            w,
            stride,
            dst,
            start,
        } = self;
        // For each four-byte dot, (q - 8)·a = q·a - 8·sum(a).
        // Seed VNNI with this shared correction. It fits in i16
        // (4 * 8 * 127), so the largest tile needs only 2 KiB.
        let mut offsets = arrayvec::ArrayVec::<__m128i, { super::VECTOR_BLOCKS }>::new();
        for row in x {
            let input = &row[0];
            // SAFETY: the activation is padded to a full 32-byte block.
            let a = unsafe { _mm256_loadu_si256(input.values.as_ptr().cast()) };
            let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(8), a);
            let bias = _mm256_madd_epi16(pairs, _mm256_set1_epi16(-1));
            offsets.push(_mm_packs_epi32(
                _mm256_castsi256_si128(bias),
                _mm256_extracti128_si256(bias, 1),
            ));
        }
        super::quant_tiles::<true, R, 2>(x, w, stride, dst, start, |part, [left, right]| {
            let mut acc = zero;
            let bias = &offsets[x.subslice_range(part).unwrap()];
            let weights = left
                .as_chunks::<18>()
                .0
                .iter()
                .zip(right.as_chunks::<18>().0);
            for ((row, &offset), (a, b)) in part.iter().zip(bias).zip(weights) {
                let input = &row[0];
                // SAFETY: the activation is padded to a full 32-byte block.
                let values = unsafe { _mm256_loadu_si256(input.values.as_ptr().cast()) };
                acc = update(
                    acc,
                    _mm256_cvtepi16_epi32(offset),
                    values,
                    input.scale,
                    [a, b],
                );
            }
            finish(acc).map(|sum| [sum; R])
        });
    }

    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512dq,avx512bw,avx512vnni,avx512vl")]
    fn wide_q4(self) {
        self.q4_vector(
            _mm512_setzero_ps(),
            |acc, offset, values, scale, [a, b]| {
                // SAFETY: each row has a two-byte scale and 16 packed bytes.
                let [lo, hi] =
                    [a, b].map(|row| unsafe { _mm_loadu_si128(row.as_ptr().add(2).cast()) });
                // One output per 256-bit half. Each half repeats its 16
                // bytes twice for the low and high nibbles respectively.
                let both = _mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(lo), 0xff00, hi);
                let packed = _mm512_mask_srli_epi16(both, 0xff00ff00, both, 4);
                let codes = _mm512_and_si512(packed, _mm512_set1_epi8(15));
                let dots = _mm512_dpbusd_epi32(
                    _mm512_broadcast_i64x4(offset),
                    codes,
                    _mm512_broadcast_i64x4(values),
                );
                // SAFETY: each unaligned 8-byte load is inside its block.
                // Interleave the two scales into the first two F16C lanes.
                let [s0, s1] = [a, b].map(|row| unsafe { _mm_loadl_epi64(row.as_ptr().cast()) });
                let scales = _mm_cvtph_ps(_mm_unpacklo_epi16(s0, s1));
                let gain = _mm_mul_ps(_mm_set1_ps(scale), scales);
                let scale = _mm512_mask_broadcastss_ps(
                    _mm512_broadcastss_ps(gain),
                    0xff00,
                    _mm_shuffle_ps(gain, gain, 0x55),
                );
                _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dots), acc)
            },
            |acc| {
                [
                    reduce(_mm512_castps512_ps256(acc)),
                    reduce(_mm512_extractf32x8_ps(acc, 1)),
                ]
            },
        );
    }

    #[target_feature(enable = "avx2,fma,f16c,avxvnni")]
    fn avx_vnni(self) {
        if Q4 && R == 1 {
            return self.q4_vector(
                [_mm256_setzero_ps(); 2],
                |mut acc, offset, values, scale, rows| {
                    for (column, block) in acc.iter_mut().zip(rows) {
                        let (codes, gain) = load_quants::<true>(block);
                        let dots = _mm256_dpbusd_avx_epi32(offset, codes, values);
                        *column = _mm256_fmadd_ps(
                            _mm256_set1_ps(scale * gain),
                            _mm256_cvtepi32_ps(dots),
                            *column,
                        );
                    }
                    acc
                },
                |acc| acc.map(|v| reduce(v)),
            );
        }
        self.run::<false>(|a, b| {
            _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a, b))
        })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    fn run<const WIDE: bool>(self, dot: impl Fn(__m256i, __m256i) -> __m256) {
        let Self {
            x,
            w,
            stride,
            dst,
            start,
        } = self;
        let size = if Q4 { 18 } else { 34 };
        super::quant_tiles::<Q4, R, 2>(x, w, stride, dst, start, |part, [left, right]| {
            let mut acc = [[_mm256_setzero_ps(); R]; 2];
            let blocks = left.chunks_exact(size).zip(right.chunks_exact(size));
            for (inputs, (a0, a1)) in part.iter().zip(blocks) {
                let weights = [a0, a1].map(|block| unpack_quants::<Q4>(block));
                for (r, input) in inputs.iter().enumerate() {
                    // SAFETY: every InputBlock contains 32 bytes including padding.
                    let a = unsafe { _mm256_loadu_si256(input.values.as_ptr().cast()) };
                    for (column, (b, weight_scale)) in acc.iter_mut().zip(weights) {
                        // A signed four-bit weight can be negated. Keep Q8_0
                        // weights on the unsigned side to handle -128.
                        let (u, v) = if Q4 { (a, b) } else { (b, a) };
                        let dots = dot(_mm256_abs_epi8(u), _mm256_sign_epi8(v, u));
                        let scale = _mm256_set1_ps(input.scale * weight_scale);
                        column[r] = _mm256_fmadd_ps(scale, dots, column[r]);
                    }
                }
            }
            if !WIDE && R == 4 {
                return reduce_tile(&acc);
            }
            acc.map(|column| column.map(|v| reduce(v)))
        });
    }
}

// A 4x2 dot needs more live vectors than the 16-register path has.
// Borrow the full panel for reduction so the stack backing its YMM
// accumulators retains 32-byte alignment, including on worker stacks.
#[inline(never)]
#[target_feature(enable = "avx2,fma")]
fn reduce_tile<const R: usize>(tile: &[[__m256; R]; 2]) -> [[f32; R]; 2] {
    tile.each_ref().map(|column| {
        let [a, b, c, d] = column
            .first_chunk::<4>()
            .unwrap()
            .map(|v| _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1)));
        // Pair rows for the last two adds, keeping the same order as reduce().
        let pair = |x, y| _mm_add_ps(_mm_movelh_ps(x, y), _mm_movehl_ps(y, x));
        let sums = _mm_hadd_ps(pair(a, b), pair(c, d));
        let mut out = [0.; R];
        let dst = out.first_chunk_mut::<4>().unwrap();
        // SAFETY: exactly four f32 lanes, with no alignment requirement.
        unsafe { _mm_storeu_ps(dst.as_mut_ptr(), sums) };
        out
    })
}

#[target_feature(enable = "avx2,f16c")]
pub(super) fn unpack_f16(src: &[[u8; 16]], dst: &mut [[f32; 8]]) {
    for (bytes, values) in src.iter().zip(dst) {
        // SAFETY: each pair of arrays spans one load and one store.
        unsafe {
            let v = _mm_loadu_si128(bytes.as_ptr().cast());
            _mm256_storeu_ps(values.as_mut_ptr(), _mm256_cvtph_ps(v));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn decode_one(dtype: DType, bytes: &[u8; 2]) -> f32 {
    if dtype == DType::F16 {
        let bits = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(*bytes)));
        _mm_cvtss_f32(_mm_cvtph_ps(bits))
    } else {
        super::bfloat(bytes)
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn decode_half(dtype: super::DType, b: __m128i) -> __m256 {
    if dtype == DType::F16 {
        _mm256_cvtph_ps(b)
    } else {
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16))
    }
}

// Unpack an 8 by 8 square directly into the orientation consumed by the
// FMA loop. The first two interleaves operate within each 128-bit lane.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn pack_half(
    kind: DType,
    data: &[u8],
    row_bytes: usize,
    dst: &mut [[f32; super::gemm::NR]],
) {
    super::gemm::pack_squares::<8>(
        data,
        row_bytes,
        dst,
        |cols| {
            let v = cols.map(|col| {
                // SAFETY: each column holds eight unaligned half words.
                let bits = unsafe { _mm_loadu_si128(col.as_ptr().cast()) };
                decode_half(kind, bits)
            });
            let transpose = |a, b, c, d| {
                let ac_lo = _mm256_unpacklo_ps(a, c);
                let bd_lo = _mm256_unpacklo_ps(b, d);
                let ac_hi = _mm256_unpackhi_ps(a, c);
                let bd_hi = _mm256_unpackhi_ps(b, d);
                [
                    _mm256_unpacklo_ps(ac_lo, bd_lo),
                    _mm256_unpackhi_ps(ac_lo, bd_lo),
                    _mm256_unpacklo_ps(ac_hi, bd_hi),
                    _mm256_unpackhi_ps(ac_hi, bd_hi),
                ]
            };
            let lo = transpose(v[0], v[1], v[2], v[3]);
            let hi = transpose(v[4], v[5], v[6], v[7]);
            let mut rows = [[0.; 8]; 8];
            for i in 0..4 {
                let a = _mm256_permute2f128_ps::<0x20>(lo[i], hi[i]);
                let b = _mm256_permute2f128_ps::<0x31>(lo[i], hi[i]);
                // SAFETY: each row has room for all eight lanes.
                unsafe {
                    _mm256_storeu_ps(rows[i].as_mut_ptr(), a);
                    _mm256_storeu_ps(rows[i + 4].as_mut_ptr(), b);
                }
            }
            rows
        },
        |v| decode_one(kind, v),
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn weighted_half(dtype: super::DType, scores: &[f32], values: &[u8], dst: &mut [f32]) {
    // Eight AVX accumulators leave room for loads and conversion. Tile
    // across channels so every width can use the same reduction order.
    const LANES: usize = 8;
    const TILE: usize = LANES * 8;
    let width = dst.len() * 2;
    let (tiles, tail) = dst.as_chunks_mut::<TILE>();
    for (index, out) in tiles.iter_mut().enumerate() {
        let mut sums = [_mm256_setzero_ps(); TILE / LANES];
        for (&score, row) in scores.iter().zip(values.chunks_exact(width)) {
            let a = _mm256_set1_ps(score);
            let tile = &row.as_chunks::<{ TILE * 2 }>().0[index];
            for (sum, bytes) in sums.iter_mut().zip(tile.as_chunks::<16>().0) {
                // SAFETY: each chunk contains exactly eight half values.
                let bits = unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) };
                *sum = _mm256_fmadd_ps(a, decode_half(dtype, bits), *sum);
            }
        }
        for (lane, sum) in out.as_chunks_mut::<LANES>().0.iter_mut().zip(sums) {
            // SAFETY: lane has room for the full vector.
            unsafe { _mm256_storeu_ps(lane.as_mut_ptr(), sum) };
        }
    }
    if tail.is_empty() {
        return;
    }
    let offset = width - tail.len() * 2;
    let (vectors, tail) = tail.as_chunks_mut::<LANES>();
    for (&a, row) in scores.iter().zip(values.chunks_exact(width)) {
        let row = &row[offset..];
        let (blocks, rest) = row.as_chunks::<16>();
        for (y, bytes) in vectors.iter_mut().zip(blocks) {
            let a = _mm256_set1_ps(a);
            // SAFETY: each block holds one half-precision value per output lane.
            unsafe {
                let b = _mm_loadu_si128(bytes.as_ptr().cast());
                let p = y.as_mut_ptr();
                let sum = _mm256_fmadd_ps(a, decode_half(dtype, b), _mm256_loadu_ps(p));
                _mm256_storeu_ps(p, sum);
            }
        }
        for (y, bytes) in tail.iter_mut().zip(rest.as_chunks::<2>().0) {
            *y += a * decode_one(dtype, bytes);
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn unpack_quants<const Q4: bool>(block: &[u8]) -> (__m256i, f32) {
    let (values, scale) = load_quants::<Q4>(block);
    let values = if Q4 {
        _mm256_sub_epi8(values, _mm256_set1_epi8(8))
    } else {
        values
    };
    (values, scale)
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn load_quants<const Q4: bool>(block: &[u8]) -> (__m256i, f32) {
    // Keep the stored Q4_0 codes unsigned for zero-point correction.
    // The memory form of F16C reads four halves. Only lane zero is the
    // scale. Even the smaller Q4_0 block contains 18 bytes.
    let head = block.first_chunk::<8>().unwrap();
    // SAFETY: the load is unaligned and contained in head.
    let scale = _mm_cvtss_f32(_mm_cvtph_ps(unsafe {
        _mm_loadl_epi64(head.as_ptr().cast())
    }));
    let data = &block[2..];
    let values = if Q4 {
        let bytes = data.first_chunk::<16>().unwrap();
        // The two halves use the low and high nibbles of the same bytes.
        // Broadcast straight from memory instead of inserting a shifted half.
        // The mask below discards any bits shifted across byte boundaries.
        // SAFETY: the unaligned load spans exactly the 16 encoded bytes.
        let both = unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(bytes.as_ptr().cast())) };
        let packed = _mm256_srlv_epi32(both, _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4));
        _mm256_and_si256(packed, _mm256_set1_epi8(15))
    } else {
        let bytes = data.first_chunk::<32>().unwrap();
        // SAFETY: the unaligned load spans the full 32-byte block.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
    };
    (values, scale)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn weight_only<const Q4: bool>(x: &[f32], w: &[u8], out: &mut [f32]) {
    let size = if Q4 { 18 } else { 34 };
    let stride = x.len().div_ceil(32) * size;
    let (full, tail) = x.as_chunks::<32>();
    for (row, y) in w.chunks_exact(stride).zip(out) {
        let mut acc = [_mm256_setzero_ps(); 4];
        for (part, block) in full.iter().zip(row.chunks_exact(size)) {
            let (q, scale) = unpack_quants::<Q4>(block);
            let scale = _mm256_set1_ps(scale);
            let lo = _mm256_castsi256_si128(q);
            let hi = _mm256_extracti128_si256(q, 1);
            let parts = [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)];
            for (j, q) in parts.into_iter().enumerate() {
                let w = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)));
                // SAFETY: four groups of eight cover the entire input block.
                let a = unsafe { _mm256_loadu_ps(part.as_ptr().add(j * 8)) };
                acc[j] = _mm256_fmadd_ps(a, w, acc[j]);
            }
        }
        let merged = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        *y = super::finish_dot::<Q4>(reduce(merged), tail, &row[full.len() * size..]);
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn k_weight_only(dtype: DType, x: &[f32], w: &[u8], out: &mut [f32]) {
    super::k_weight_only::<true>(dtype, x, w, out)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn k_tile<const R: usize, const TILE: usize>(
    dtype: DType,
    blocks: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    use crate::quant::k::{SIZE, Superblock};
    let n = dst.len() / R;
    let size = dtype.block_bytes();
    let offset = start / SIZE * size;
    let totals = super::activation_sums::<R, TILE>(dtype, blocks);
    for (col, row) in w.chunks_exact(stride).enumerate() {
        let mut sums: [f32; R] =
            core::array::from_fn(|r| if start == 0 { 0. } else { dst[r * n + col] });
        for (b, (part, raw)) in blocks
            .chunks(8)
            .zip(row[offset..].chunks_exact(size))
            .enumerate()
        {
            let block = Superblock::new(dtype, raw);
            let mut acc = [_mm256_setzero_ps(); R];
            let mut corrections = [0.; R];
            for (index, inputs) in part.iter().enumerate() {
                let group = block.group(index);
                // SAFETY: each group contains 32 signed codes.
                let q = unsafe { _mm256_loadu_si256(group.codes.as_ptr().cast()) };
                let scales =
                    _mm256_set_m128(_mm_set1_ps(group.scales[1]), _mm_set1_ps(group.scales[0]));
                for (r, x) in inputs.iter().enumerate() {
                    // SAFETY: input blocks always span 32 lanes, including padding.
                    let a = unsafe { _mm256_loadu_si256(x.values.as_ptr().cast()) };
                    let dots = if dtype == DType::Q6_K {
                        dot_u8_i8(_mm256_abs_epi8(q), _mm256_sign_epi8(a, q))
                    } else {
                        corrections[r] += totals[b * 8 + index][r] * group.min;
                        dot_u8_i8(q, a)
                    };
                    let scale = _mm256_mul_ps(scales, _mm256_set1_ps(x.scale));
                    acc[r] = _mm256_fmadd_ps(dots, scale, acc[r]);
                }
            }
            for r in 0..R {
                sums[r] += reduce(acc[r]) - corrections[r];
            }
        }
        for (r, sum) in sums.into_iter().enumerate() {
            dst[r * n + col] = sum;
        }
    }
}
