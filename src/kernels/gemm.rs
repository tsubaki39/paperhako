use crate::{DType, quant::decode_row};

// Only a transposed or encoded right-hand side needs packing. A panel
// contains four 32-lane blocks or half of a 256-lane K superblock.
pub(crate) const MR: usize = 4;
pub(crate) const TRANSPOSED_MIN: usize = 2 * MR;
pub(crate) const ENCODED_MIN: usize = 8 * MR;
pub(crate) const NR: usize = 16;
const KC: usize = 128;

#[derive(Clone, Copy)]
pub(super) enum Right<'a> {
    Dense(&'a [f32]),
    Transposed(&'a [super::F32Word]),
    Encoded {
        kind: DType,
        data: &'a [u8],
        row_bytes: usize,
    },
}

pub(super) fn multiply(x: &[f32], rhs: Right<'_>, k: usize, n: usize, dst: &mut [f32]) {
    let m = x.len() / k;
    let min_rows = match rhs {
        Right::Dense(_) => MR,
        Right::Transposed(_) => TRANSPOSED_MIN,
        Right::Encoded { .. } => ENCODED_MIN,
    };
    let (mut rows, mut cols) = (0, 0);
    if m >= min_rows && n >= NR && k >= 8 {
        rows = m / MR * MR;
        cols = n / NR * NR;
        blocked(x, rhs, k, n, &mut dst[..rows * n]);
        if m == rows && n == cols {
            return;
        }
    }
    for (i, (a, y)) in x.chunks_exact(k).zip(dst.chunks_exact_mut(n)).enumerate() {
        let first = if i < rows { cols } else { 0 };
        if first == n {
            continue;
        }
        match rhs {
            Right::Transposed(w) => super::gemv_words(a, &w[first * k..], &mut y[first..]),
            Right::Encoded {
                kind,
                data,
                row_bytes,
            } => super::encoded_gemv(kind, a, &data[first * row_bytes..], &mut y[first..]),
            Right::Dense(w) => {
                y[first..].fill(0.0);
                for (&alpha, row) in a.iter().zip(w.chunks_exact(n)) {
                    for (v, &w) in y[first..].iter_mut().zip(&row[first..]) {
                        *v += alpha * w;
                    }
                }
            }
        }
    }
}

// Borrow one square at a time from disjoint weight rows. Only complete
// groups reach the vector loads. A partial K panel can end on any lane.
#[cfg(all(
    feature = "simd",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )
))]
#[inline(always)]
pub(super) fn pack_squares<const N: usize>(
    data: &[u8],
    row_bytes: usize,
    packed: &mut [[f32; NR]],
    transpose: impl Fn([&[[u8; 2]; N]; N]) -> [[f32; N]; N],
    scalar: impl Fn(&[u8; 2]) -> f32,
) {
    const { assert!(NR.is_multiple_of(N)) };
    let words = data.as_chunks::<2>().0;
    let depth = packed.len();
    let (squares, tail) = packed.as_chunks_mut::<N>();
    for j in (0..NR).step_by(N) {
        let mut cols: [_; N] = core::array::from_fn(|c| {
            let start = (j + c) * (row_bytes / 2);
            &words[start..start + depth]
        });
        for out in &mut *squares {
            let src = cols.each_mut().map(|col| {
                let (v, rest) = col.split_first_chunk::<N>().unwrap();
                *col = rest;
                v
            });
            for (row, values) in out.iter_mut().zip(transpose(src)) {
                row[j..j + N].copy_from_slice(&values);
            }
        }
        for (i, row) in tail.iter_mut().enumerate() {
            for (v, col) in row[j..j + N].iter_mut().zip(cols) {
                *v = scalar(&col[i]);
            }
        }
    }
}

#[inline(always)]
fn pack_encoded(kind: DType, data: &[u8], stride: usize, start: usize, dst: &mut [[f32; NR]]) {
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    if matches!(kind, DType::F16 | DType::BF16) && super::backend() == super::Backend::Avx2 {
        // SAFETY: backend checks AVX2, FMA and F16C.
        return unsafe { super::x86::pack_half(kind, data, stride, dst) };
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    if matches!(kind, DType::F16 | DType::BF16) {
        // SAFETY: this branch is compiled only when NEON is enabled.
        return unsafe { super::arm::pack_half(kind, data, stride, dst) };
    }
    let block = kind.block_len();
    let bytes = dst.len().div_ceil(block) * kind.block_bytes();
    let mut tmp = [0.0; KC];
    for j in 0..NR {
        let pos = j * stride;
        let raw = &data[pos..pos + bytes];
        if block > KC {
            crate::quant::k::Superblock::new(kind, raw)
                .decode(start % block, &mut tmp[..dst.len()]);
        } else {
            decode_row(kind, raw, &mut tmp[..dst.len()]);
        }
        for (row, &elem) in dst.iter_mut().zip(&tmp) {
            row[j] = elem;
        }
    }
}

#[inline(never)]
fn blocked(x: &[f32], rhs: Right<'_>, k: usize, n: usize, dst: &mut [f32]) {
    // Align the local panel to its 16-float row size. This keeps vector
    // loads inside a cache line, even when the caller's stack is unaligned.
    #[cfg_attr(not(target_family = "wasm"), repr(align(64)))]
    struct Packed([[f32; NR]; KC]);
    let mut panel = Packed([[0.; NR]; KC]);
    let pack = &mut panel.0;
    for col in (0..=n - NR).step_by(NR) {
        for start in (0..k).step_by(KC) {
            let depth = KC.min(k - start);
            let (b, stride) = match rhs {
                Right::Dense(w) => (&w[start * n + col..], n),
                Right::Transposed(w) => {
                    for j in 0..NR {
                        let pos = (col + j) * k + start;
                        for (row, &elem) in pack[..depth].iter_mut().zip(&w[pos..pos + depth]) {
                            row[j] = f32::from_ne_bytes(elem);
                        }
                    }
                    (pack[..depth].as_flattened(), NR)
                }
                Right::Encoded {
                    kind,
                    data,
                    row_bytes,
                } => {
                    let first = start / kind.block_len() * kind.block_bytes();
                    let raw = &data[col * row_bytes + first..];
                    pack_encoded(kind, raw, row_bytes, start, &mut pack[..depth]);
                    (pack[..depth].as_flattened(), NR)
                }
            };
            let rows = dst.len() / n;
            let args = Panel {
                a: &x[start..],
                b,
                dst: &mut dst[col..],
                k,
                n,
                depth,
                stride,
                rows,
                add: start != 0,
            };
            args.run();
        }
    }
}

struct Panel<'a> {
    a: &'a [f32],
    b: &'a [f32],
    dst: &'a mut [f32],
    k: usize,
    n: usize,
    depth: usize,
    stride: usize,
    rows: usize,
    add: bool,
}

impl Panel<'_> {
    #[inline]
    fn run(self) {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        if super::backend() == super::Backend::Avx2 {
            // SAFETY: backend checks AVX2 and FMA.
            return unsafe { self.x86() };
        }
        self.portable::<{ super::NEON_FMA }>();
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn x86(self) {
        self.portable::<true>();
    }

    #[inline(always)]
    fn portable<const FMA: bool>(self) {
        for row in (0..self.rows).step_by(MR) {
            let mut acc = [[0.; NR]; MR];
            if self.add {
                for (r, values) in acc.iter_mut().enumerate() {
                    let at = (row + r) * self.n;
                    values.copy_from_slice(&self.dst[at..at + NR]);
                }
            }
            let inputs: [&[f32]; MR] = core::array::from_fn(|r| {
                let at = (row + r) * self.k;
                &self.a[at..at + self.depth]
            });
            #[allow(
                clippy::needless_range_loop,
                reason = "each depth index feeds all four rows"
            )]
            for t in 0..self.depth {
                let at = t * self.stride;
                let w = &self.b[at..at + NR];
                for (r, values) in acc.iter_mut().enumerate() {
                    let a = inputs[r][t];
                    for j in 0..NR {
                        values[j] = if FMA {
                            a.mul_add(w[j], values[j])
                        } else {
                            values[j] + a * w[j]
                        };
                    }
                }
            }
            for (r, values) in acc.iter().enumerate() {
                let at = (row + r) * self.n;
                self.dst[at..at + NR].copy_from_slice(values);
            }
        }
    }
}
