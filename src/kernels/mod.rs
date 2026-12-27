use crate::DType;
use crate::quant::{BLOCK, bfloat, half, qvalue};
use zerocopy::IntoBytes;

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod arm;
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64"))]
mod x86;

const NEON_FMA: bool = cfg!(all(
    feature = "simd",
    target_arch = "aarch64",
    target_feature = "neon"
));

/// Primary kernel family reported by [`backend`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Backend {
    /// Portable Rust implementation.
    Scalar,
    /// x86-64 with AVX2, FMA and F16C. Some kernels also use AVX-512 when available.
    Avx2,
    /// `AArch64` with NEON.
    Neon,
    /// WebAssembly with SIMD128.
    WasmSimd128,
}

/// Returns the primary kernel family available for this build and CPU.
///
/// Disabling the `simd` feature selects [`Backend::Scalar`]. Individual
/// operations may still choose a scalar path for small inputs.
#[inline]
pub fn backend() -> Backend {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        return Backend::Avx2;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        return Backend::Neon;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        return Backend::WasmSimd128;
    }
    #[allow(unreachable_code)]
    Backend::Scalar
}

macro_rules! dispatch {
    ($name:ident $(::<$($param:tt),+>)? ($($args:expr),*)) => {{
        match backend() {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            // SAFETY: backend checks AVX2, FMA and F16C. The call site validates all lengths.
            Backend::Avx2 => unsafe { x86::$name $(::<$($param),+>)? ($($args),*) },
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
            // SAFETY: this arm is only compiled when NEON is a target feature.
            Backend::Neon => unsafe { arm::$name $(::<$($param),+>)? ($($args),*) },
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            Backend::WasmSimd128 => wasm::$name $(::<$($param),+>)? ($($args),*),
            _ => scalar::$name $(::<$($param),+>)? ($($args),*),
        }
    }};
}

// A word has native byte order and byte alignment. Both native slices
// and little-endian model bytes on little-endian targets can use the
// same unaligned vector loads, without creating misaligned f32 references.
type F32Word = [u8; 4];

#[inline]
fn words(values: &[f32]) -> &[F32Word] {
    values.as_bytes().as_chunks::<4>().0
}

#[inline]
pub(crate) fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    let y = words(y);
    if x.len() < 16 {
        return scalar::dot(x, y);
    }
    dispatch!(dot(x, y))
}

pub(crate) fn gemv(x: &[f32], w: &[f32], dst: &mut [f32]) {
    gemv_words(x, words(w), dst)
}

#[inline]
fn gemv_words(x: &[f32], w: &[F32Word], dst: &mut [f32]) {
    assert_eq!(x.len().checked_mul(dst.len()), Some(w.len()));
    dispatch!(gemv(x, w, dst))
}

pub(crate) fn decode_f16(bytes: &[u8], out: &mut [f32]) {
    let (src, tail) = bytes.as_chunks::<16>();
    let (dst, rest) = out.as_chunks_mut::<8>();
    dispatch!(unpack_f16(src, dst));
    for (v, b) in rest.iter_mut().zip(tail.as_chunks::<2>().0) {
        *v = half(b);
    }
}

pub(crate) fn encoded_gemv(dtype: DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    match dtype {
        DType::Q4_K | DType::Q5_K | DType::Q6_K => {
            #[cfg(all(feature = "simd", target_arch = "x86_64"))]
            if backend() == Backend::Avx2 {
                // SAFETY: backend checks AVX2, FMA and F16C.
                return unsafe { x86::k_weight_only(dtype, x, w, dst) };
            }
            k_weight_only::<NEON_FMA>(dtype, x, w, dst);
        }
        DType::Q4_0 => weight_only::<true>(x, w, dst),
        DType::Q8_0 => weight_only::<false>(x, w, dst),
        DType::F16 | DType::BF16 => half_gemv(dtype, x, w, dst),
        #[cfg(target_endian = "little")]
        DType::F32 => gemv_words(x, w.as_chunks::<4>().0, dst),
        #[cfg(target_endian = "big")]
        DType::F32 => {
            for (row, out) in w.chunks_exact(x.len() * 4).zip(dst) {
                *out = x
                    .iter()
                    .zip(row.as_chunks::<4>().0)
                    .map(|(a, b)| a * f32::from_le_bytes(*b))
                    .sum();
            }
        }
    }
}

// Decode directly into the multiply. Keeping 32 independent accumulators
// lets the compiler vectorize both 16-lane scales without a 256-float buffer.
#[inline(always)]
fn k_weight_only<const FMA: bool>(dtype: DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    use crate::quant::k::{SIZE, Superblock};
    let size = dtype.block_bytes();
    let stride = x.len().div_ceil(SIZE) * size;
    // On WASM, zero-padding a short input once saves a second copy
    // of the group decoder. Native kernels run faster on exact chunks.
    #[cfg(target_family = "wasm")]
    let padded = {
        let mut padded = [0.; BLOCK];
        let rest = x.as_chunks::<BLOCK>().1;
        padded[..rest.len()].copy_from_slice(rest);
        padded
    };
    for (row, y) in w.chunks_exact(stride).zip(dst) {
        let mut total = 0.0;
        for (part, raw) in x.chunks(SIZE).zip(row.chunks_exact(size)) {
            let block = Superblock::new(dtype, raw);
            #[cfg(target_family = "wasm")]
            let groups = part
                .chunks(BLOCK)
                .map(|chunk| chunk.first_chunk::<BLOCK>().unwrap_or(&padded));
            #[cfg(not(target_family = "wasm"))]
            let (full, tail) = part.as_chunks::<BLOCK>();
            #[cfg(not(target_family = "wasm"))]
            let groups = full.iter();
            let mut acc = [0.0; BLOCK];
            for (i, input) in groups.enumerate() {
                let group = block.group(i);
                for j in 0..BLOCK {
                    let val = group.value(j);
                    acc[j] = if FMA {
                        input[j].mul_add(val, acc[j])
                    } else {
                        input[j] * val + acc[j]
                    };
                }
            }
            #[cfg(not(target_family = "wasm"))]
            if !tail.is_empty() {
                let group = block.group(full.len());
                for (j, &v) in tail.iter().enumerate() {
                    acc[j] += v * group.value(j);
                }
            }
            for step in [16, 8, 4, 2, 1] {
                for i in 0..step {
                    acc[i] += acc[i + step];
                }
            }
            total += acc[0];
        }
        *y = total;
    }
}

pub(crate) fn half_gemv(dtype: DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
    assert_eq!(x.len().checked_mul(dst.len()), Some(w.len() / 2));
    dispatch!(half_gemv(dtype, x, w, dst))
}

pub(crate) fn weighted_f32(scores: &[f32], values: &[f32], dst: &mut [f32]) {
    dst.fill(0.);
    for (&a, row) in scores.iter().zip(values.chunks_exact(dst.len())) {
        for (y, &v) in dst.iter_mut().zip(row) {
            *y += a * v;
        }
    }
}

pub(crate) fn weighted_half(dtype: DType, scores: &[f32], values: &[u8], dst: &mut [f32]) {
    assert_eq!(dst.len().checked_mul(scores.len()), Some(values.len() / 2));
    dst.fill(0.);
    dispatch!(weighted_half(dtype, scores, values, dst));
}

fn weight_only<const Q4: bool>(x: &[f32], w: &[u8], out: &mut [f32]) {
    let size = if Q4 { 18 } else { 34 };
    let stride = x.len().div_ceil(BLOCK) * size;
    assert_eq!(stride.checked_mul(out.len()), Some(w.len()));
    dispatch!(weight_only::<Q4>(x, w, out));
}

#[inline]
fn finish_dot<const Q4: bool>(mut sum: f32, tail: &[f32], block: &[u8]) -> f32 {
    if !tail.is_empty() {
        let scale = half(block);
        for (i, &v) in tail.iter().enumerate() {
            sum += v * (qvalue::<Q4>(block, i) as f32 * scale);
        }
    }
    sum
}

#[derive(Clone, Copy)]
struct InputBlock {
    values: [i8; BLOCK],
    scale: f32,
}

impl InputBlock {
    const ZERO: Self = Self {
        values: [0; BLOCK],
        scale: 0.0,
    };

    #[inline]
    fn encode(x: &[f32]) -> Self {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if let Some(block) = x.first_chunk::<BLOCK>()
            && backend() == Backend::Avx2
        {
            // SAFETY: backend checks AVX2, the input is one complete block.
            return unsafe { x86::encode(block) };
        }
        Self::encode_scalar(x)
    }

    #[cfg_attr(target_family = "wasm", inline(never))]
    #[cfg_attr(not(target_family = "wasm"), inline)]
    fn encode_scalar(x: &[f32]) -> Self {
        // Positive float bits are ordered, with non-finite values above
        // every finite one. The single maximum also detects invalid input.
        let bits = x
            .iter()
            .map(|v| v.to_bits() & 0x7fff_ffff)
            .max()
            .unwrap_or(0);
        let peak = f32::from_bits(bits);
        if !peak.is_finite() {
            return Self {
                scale: f32::NAN,
                ..Self::ZERO
            };
        }
        if peak == 0.0 {
            return Self::ZERO;
        }
        let mut block = Self {
            values: [0; BLOCK],
            scale: peak / 127.0,
        };
        let inv = 127.0 / peak;
        if !inv.is_finite() {
            for (&v, byte) in x.iter().zip(&mut block.values) {
                *byte = (v / peak * 127.0).round_ties_even() as i8;
            }
            return block;
        }
        for (&v, byte) in x.iter().zip(&mut block.values) {
            // Rounding via the f32 mantissa keeps the hot loop vectorizable even
            // on targets without a round instruction. Magnitudes are <= 127.
            let rounded = v * inv + 12_582_912.0;
            *byte = rounded.to_bits() as i8;
        }
        block
    }
}

const REDUCTION_BLOCKS: usize = 32;
const VECTOR_BLOCKS: usize = 4 * REDUCTION_BLOCKS;

pub(super) fn quant_linear<const BATCH: bool>(
    dtype: DType,
    x: &[f32],
    w: &[u8],
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    if !BATCH || x.len() == k {
        return quant_batch::<1, VECTOR_BLOCKS>(dtype, x, w, k, dst);
    }
    // Reuse the expanded weight vectors and scales across four inputs.
    let batched = (x.len() / k) / 4 * 4;
    let (batch, mut tail) = x.split_at(batched * k);
    let (results, mut rest) = dst.split_at_mut(batched * n);
    for (part, out) in batch
        .chunks_exact(4 * k)
        .zip(results.chunks_exact_mut(4 * n))
    {
        quant_batch::<4, REDUCTION_BLOCKS>(dtype, part, w, k, out);
    }
    // Pair the leftover inputs only for kernels that reuse SIMD loads.
    // Keep the scalar remainder on the same contiguous dot as GEMV.
    if tail.len() / k >= 2
        && matches!(dtype, DType::Q4_0 | DType::Q8_0)
        && backend() != Backend::Scalar
    {
        let part = tail.split_off(..2 * k).unwrap();
        let out = rest.split_off_mut(..2 * n).unwrap();
        quant_basic::<2, 64>(dtype, part, w, k, out);
    }
    for (part, out) in tail.chunks_exact(k).zip(rest.chunks_exact_mut(n)) {
        quant_batch::<1, VECTOR_BLOCKS>(dtype, part, w, k, out);
    }
}

#[inline]
fn quant_batch<const R: usize, const TILE: usize>(
    dtype: DType,
    x: &[f32],
    w: &[u8],
    k: usize,
    dst: &mut [f32],
) {
    if matches!(dtype, DType::Q4_0 | DType::Q8_0) {
        return quant_basic::<R, TILE>(dtype, x, w, k, dst);
    }
    let stride = k.div_ceil(dtype.block_len()) * dtype.block_bytes();
    assert_eq!(stride.checked_mul(dst.len() / R), Some(w.len()));
    with_blocks::<R, TILE>(x, k, |blocks, start| {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if backend() == Backend::Avx2 {
            // SAFETY: backend checks AVX2, FMA and F16C.
            return unsafe { x86::k_tile::<R, TILE>(dtype, blocks, w, stride, dst, start) };
        }
        k_tile::<R, TILE>(dtype, blocks, w, stride, dst, start)
    })
}

#[inline(never)]
fn quant_basic<const R: usize, const TILE: usize>(
    dtype: DType,
    x: &[f32],
    w: &[u8],
    k: usize,
    dst: &mut [f32],
) {
    let stride = k.div_ceil(BLOCK) * dtype.block_bytes();
    assert_eq!(stride.checked_mul(dst.len() / R), Some(w.len()));
    with_blocks::<R, TILE>(x, k, |blocks, start| {
        if dtype == DType::Q4_0 {
            dispatch!(quant_tile::<true, R>(blocks, w, stride, dst, start))
        } else {
            dispatch!(quant_tile::<false, R>(blocks, w, stride, dst, start))
        }
    })
}

#[inline(always)]
fn with_blocks<const R: usize, const TILE: usize>(
    x: &[f32],
    k: usize,
    mut run: impl FnMut(&[[InputBlock; R]], usize),
) {
    // 128 input blocks (4.5 KiB), shared across one, two or four rows.
    // Initialize only the active prefix for narrow projections.
    let mut tile = arrayvec::ArrayVec::<[InputBlock; R], TILE>::new();
    for start in (0..k).step_by(TILE * BLOCK) {
        tile.clear();
        let width = (k - start).min(TILE * BLOCK);
        for pos in (start..start + width).step_by(BLOCK) {
            let count = (k - pos).min(BLOCK);
            tile.push(core::array::from_fn(|r| {
                let offset = r * k + pos;
                InputBlock::encode(&x[offset..offset + count])
            }));
        }
        run(&tile, start);
    }
}

// Walk weight rows in groups of C. A single input may span several
// reductions. Finish them here, in the same order as the four-input path,
// without redispatching a SIMD kernel for every output and reduction.
#[inline(always)]
fn quant_tiles<const Q4: bool, const R: usize, const C: usize>(
    blocks: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
    mut dot: impl FnMut(&[[InputBlock; R]], [&[u8]; C]) -> [[f32; R]; C],
) {
    let bytes = if Q4 { 18 } else { 34 };
    // A whole row that fits in one reduction needs no partial sums.
    // Duplicate the last weight row for a short group, never its store.
    if R == 1 && blocks.len() <= REDUCTION_BLOCKS && stride == blocks.len() * bytes {
        for (out, group) in dst.chunks_mut(C).zip(w.chunks(C * stride)) {
            let rows = core::array::from_fn(|c| {
                let offset = c.min(out.len() - 1) * stride;
                &group[offset..offset + stride]
            });
            for (y, sum) in out.iter_mut().zip(dot(blocks, rows)) {
                *y = sum[0];
            }
        }
        return;
    }
    let n = dst.len() / R;
    for col in (0..n).step_by(C) {
        let count = C.min(n - col);
        let mut pos = start / BLOCK * bytes;
        for part in blocks.chunks(REDUCTION_BLOCKS) {
            let len = part.len() * bytes;
            // Duplicate the last weight row for a short group, never its store.
            let rows = core::array::from_fn(|c| {
                let offset = (col + c.min(count - 1)) * stride + pos;
                &w[offset..offset + len]
            });
            let sums = dot(part, rows);
            for (c, column) in sums.into_iter().take(count).enumerate() {
                for (r, sum) in column.into_iter().enumerate() {
                    let out = &mut dst[r * n + col + c];
                    *out = if pos != 0 { *out + sum } else { sum };
                }
            }
            pos += len;
        }
    }
}

// Q4_K and Q5_K have an affine offset. Sum each group of activations
// once, independently of the number of output channels.
fn activation_sums<const R: usize, const TILE: usize>(
    dtype: DType,
    blocks: &[[InputBlock; R]],
) -> arrayvec::ArrayVec<[f32; R], TILE> {
    let mut totals = arrayvec::ArrayVec::<[f32; R], TILE>::new();
    if dtype != DType::Q6_K {
        for group in blocks {
            totals.push(core::array::from_fn(|r| {
                let x = &group[r];
                let sum: i32 = x.values.iter().map(|&v| i32::from(v)).sum();
                x.scale * sum as f32
            }));
        }
    }
    totals
}

#[inline]
fn k_dot(x: &[i8; BLOCK], q: &[i8; BLOCK]) -> [i32; 2] {
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    return wasm::k_dot(x, q);
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    return arm::k_dot(x, q);
    #[allow(unreachable_code)]
    core::array::from_fn(|i| {
        (i * 16..i * 16 + 16)
            .map(|j| i32::from(x[j]) * i32::from(q[j]))
            .sum()
    })
}

fn k_tile<const R: usize, const TILE: usize>(
    dtype: DType,
    blocks: &[[InputBlock; R]],
    w: &[u8],
    stride: usize,
    dst: &mut [f32],
    start: usize,
) {
    use crate::quant::k::{SIZE, Superblock};
    let n = dst.len() / R;
    let bytes = dtype.block_bytes();
    let offset = start / SIZE * bytes;
    let totals = activation_sums::<R, TILE>(dtype, blocks);
    for (col, row) in w.chunks_exact(stride).enumerate() {
        let mut sums =
            core::array::from_fn::<_, R, _>(|r| if start == 0 { 0. } else { dst[r * n + col] });
        for (b, (part, raw)) in blocks
            .chunks(SIZE / BLOCK)
            .zip(row[offset..].chunks_exact(bytes))
            .enumerate()
        {
            let block = Superblock::new(dtype, raw);
            for (index, inputs) in part.iter().enumerate() {
                let group = block.group(index);
                for (r, x) in inputs.iter().enumerate() {
                    let [lo, hi] = k_dot(&x.values, &group.codes);
                    let a = lo as f32 * group.scales[0] + hi as f32 * group.scales[1];
                    let offset = if dtype == DType::Q6_K {
                        0.
                    } else {
                        totals[b * 8 + index][r] * group.min
                    };
                    sums[r] += x.scale * a - offset;
                }
            }
        }
        for (r, sum) in sums.into_iter().enumerate() {
            dst[r * n + col] = sum;
        }
    }
}

// Stream the encoded rows directly through several input vectors. The
// innermost dot kernels use the same lanes and reduction order as GEMV.
struct HalfBatch<'a> {
    dtype: DType,
    x: &'a [f32],
    w: &'a [u8],
    k: usize,
    n: usize,
    dst: &'a mut [f32],
}

// Decode a partial group once for all inputs. Keep the row count visible
// to the compiler so a single vector needs no inner loop.
#[inline]
fn half_tail<const R: usize>(
    dtype: DType,
    input: &[f32],
    row: &[u8],
    k: usize,
    full: usize,
    sums: &mut [f32; R],
) {
    for (i, b) in row[full * 2..].as_chunks::<2>().0.iter().enumerate() {
        let w = if dtype == DType::F16 {
            half(b)
        } else {
            bfloat(b)
        };
        for (r, sum) in sums.iter_mut().enumerate() {
            *sum += input[r * k + full + i] * w;
        }
    }
}

impl HalfBatch<'_> {
    #[inline(always)]
    fn groups<const R: usize, const C: usize, const LANES: usize>(
        &mut self,
        dot: impl Fn(&[f32], &[u8]) -> [[f32; R]; C],
    ) {
        let (k, n) = (self.k, self.n);
        let rows = self.x.len() / k / R * R;
        if rows == 0 {
            return;
        }
        let x = self.x.split_off(..rows * k).unwrap();
        let y = self.dst.split_off_mut(..rows * n).unwrap();
        let full = k / LANES * LANES;
        let cols = n / C * C;
        // Keep a bounded set of output channels hot across row groups.
        for first in (0..cols).step_by(128) {
            let end = cols.min(first + 128);
            for (input, out) in x.chunks_exact(R * k).zip(y.chunks_exact_mut(R * n)) {
                for col in (first..end).step_by(C) {
                    let w = &self.w[2 * k * col..2 * k * (col + C)];
                    let mut sums = dot(input, w);
                    if full != k {
                        for (column, row) in sums.iter_mut().zip(w.chunks_exact(2 * k)) {
                            half_tail(self.dtype, input, row, k, full, column);
                        }
                    }
                    for (c, sums) in sums.into_iter().enumerate() {
                        for (r, sum) in sums.into_iter().enumerate() {
                            out[r * n + col + c] = sum;
                        }
                    }
                }
            }
        }
        if cols < n {
            for (input, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
                half_gemv(self.dtype, input, &self.w[cols * 2 * k..], &mut out[cols..]);
            }
        }
    }
}

mod scalar {
    use super::*;

    pub(super) fn half_batch(batch: &mut super::HalfBatch<'_>) {
        let (k, dtype) = (batch.k, batch.dtype);
        batch.groups::<4, 1, 1>(|x, w| {
            let mut sums = [0.0; 4];
            for (i, b) in w.as_chunks::<2>().0.iter().enumerate() {
                let value = if dtype == DType::F16 {
                    half(b)
                } else {
                    bfloat(b)
                };
                for r in 0..4 {
                    sums[r] += x[r * k + i] * value;
                }
            }
            [sums]
        });
    }

    #[inline]
    pub(super) fn dot(x: &[f32], y: &[F32Word]) -> f32 {
        let mut acc = [0.0; 4];
        let (xs, xt) = x.as_chunks::<4>();
        let (ys, yt) = y.as_chunks::<4>();
        for (a, b) in xs.iter().zip(ys) {
            for j in 0..4 {
                acc[j] += a[j] * f32::from_ne_bytes(b[j]);
            }
        }
        let sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        xt.iter()
            .zip(yt)
            .fold(sum, |v, (a, &b)| v + a * f32::from_ne_bytes(b))
    }

    pub(super) fn gemv(x: &[f32], w: &[F32Word], dst: &mut [f32]) {
        for (row, out) in w.chunks_exact(x.len()).zip(dst) {
            *out = dot(x, row);
        }
    }

    pub(super) fn unpack_f16(src: &[[u8; 16]], dst: &mut [[f32; 8]]) {
        for (bytes, values) in src.iter().zip(dst) {
            for (v, b) in values.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *v = half(b);
            }
        }
    }

    pub(super) fn weighted_half(dtype: DType, scores: &[f32], values: &[u8], dst: &mut [f32]) {
        let width = dst.len() * 2;
        for (&a, row) in scores.iter().zip(values.chunks_exact(width)) {
            for (y, bytes) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
                *y += a * if dtype == DType::F16 {
                    half(bytes)
                } else {
                    bfloat(bytes)
                };
            }
        }
    }

    pub(super) fn half_gemv(dtype: DType, x: &[f32], w: &[u8], dst: &mut [f32]) {
        for (row, out) in w.chunks_exact(x.len() * 2).zip(dst) {
            *out = if dtype == DType::F16 {
                encoded_dot(x, row, half)
            } else {
                encoded_dot(x, row, bfloat)
            };
        }
    }

    pub(super) fn encoded_dot(x: &[f32], row: &[u8], decode: impl Fn(&[u8]) -> f32) -> f32 {
        x.iter()
            .zip(row.as_chunks::<2>().0)
            .map(|(a, b)| a * decode(b))
            .sum()
    }

    pub(super) fn weight_only<const Q4: bool>(x: &[f32], w: &[u8], out: &mut [f32]) {
        let size = if Q4 { 18 } else { 34 };
        let stride = x.len().div_ceil(BLOCK) * size;
        let (full, tail) = x.as_chunks::<BLOCK>();
        for (row, y) in w.chunks_exact(stride).zip(out) {
            let mut acc = [0.0; 8];
            for (part, block) in full.iter().zip(row.chunks_exact(size)) {
                let scale = half(block);
                for base in [0, 8, 16, 24] {
                    for i in 0..8 {
                        let w = qvalue::<Q4>(block, i + base) as f32 * scale;
                        acc[i] += part[base + i] * w;
                    }
                }
            }
            for step in [4, 2, 1] {
                for i in 0..step {
                    acc[i] += acc[i + step];
                }
            }
            *y = finish_dot::<Q4>(acc[0], tail, &row[full.len() * size..]);
        }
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
            let mut sums = [0.0; R];
            for (inputs, block) in part.iter().zip(row.chunks_exact(size)) {
                let scale = half(block);
                let weights: [i8; BLOCK] = core::array::from_fn(|i| qvalue::<Q4>(block, i));
                for (sum, input) in sums.iter_mut().zip(inputs) {
                    let [lo, hi] = k_dot(&input.values, &weights);
                    *sum += (lo + hi) as f32 * (input.scale * scale);
                }
            }
            [sums]
        })
    }
}

pub(crate) mod gemm;

pub(crate) fn linear_f32(input: &[f32], w: &[f32], k: usize, n: usize, dst: &mut [f32]) {
    gemm::multiply(input, gemm::Right::Transposed(words(w)), k, n, dst)
}

pub(crate) fn matmul(input: &[f32], w: &[f32], k: usize, n: usize, dst: &mut [f32]) {
    gemm::multiply(input, gemm::Right::Dense(w), k, n, dst)
}

pub(crate) fn linear_encoded(
    input: &[f32],
    kind: DType,
    data: &[u8],
    k: usize,
    n: usize,
    dst: &mut [f32],
) {
    let rows = input.len() / k;
    // Share packed panels for larger GEMMs. On WASM the direct SIMD128
    // kernel widens weights during the dot, avoiding an extra transpose.
    if matches!(kind, DType::F16 | DType::BF16)
        && rows >= 2
        && k >= 16
        && (rows < gemm::ENCODED_MIN || n < gemm::NR || backend() == Backend::WasmSimd128)
    {
        assert_eq!(k.checked_mul(n), Some(data.len() / 2));
        let mut batch = HalfBatch {
            dtype: kind,
            x: input,
            w: data,
            k,
            n,
            dst,
        };
        dispatch!(half_batch(&mut batch));
        for (x, out) in batch.x.chunks_exact(k).zip(batch.dst.chunks_exact_mut(n)) {
            half_gemv(kind, x, data, out);
        }
        return;
    }
    let rhs = if cfg!(target_endian = "little") && kind == DType::F32 {
        gemm::Right::Transposed(data.as_chunks::<4>().0)
    } else {
        gemm::Right::Encoded {
            kind,
            data,
            row_bytes: data.len() / n,
        }
    };
    gemm::multiply(input, rhs, k, n, dst)
}
