//! Arithmetic on slices and tensor views, including strided inputs.
//!
//! Binary operations broadcast from the right. Their `_into` variants write
//! into an exactly sized slice and return a view borrowing only that slice.
//!
//! ```
//! use paperhako::{Tensor, ops};
//!
//! let x = Tensor::new(&[1., 2., 3., 4.], [2, 2])?;
//! let bias = Tensor::new(&[10., 20.], [2])?;
//! let mut tmp = [0.; 4];
//! let shifted = ops::add_into(x, bias, &mut tmp)?;
//! let y = ops::mul(shifted, shifted)?;
//! assert_eq!(y.dims(), [2, 2]);
//! assert_eq!(y.as_slice(), [121., 484., 169., 576.]);
//! # Ok::<(), paperhako::Error>(())
//! ```

use crate::error::check_len;
use crate::{Error, Result, Shape, Tensor, TensorBuf, kernels};

/// Evaluates the logistic sigmoid at `x`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

/// Computes a dot product, returning an error if the lengths differ.
pub fn dot(x: &[f32], y: &[f32]) -> Result<f32> {
    check_len(y.len(), x.len())?;
    Ok(kernels::dot(x, y))
}

/// An elementwise operation on two broadcast-compatible inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    /// Sum.
    Add,
    /// Left minus right.
    Sub,
    /// Product.
    Mul,
    /// Left divided by right, with normal floating-point division by zero.
    Div,
    /// Maximum as in [`f32::max`].
    Max,
    /// Minimum as in [`f32::min`].
    Min,
}

impl BinaryOp {
    /// Evaluates a single pair of values.
    #[inline]
    pub fn eval(self, x: f32, y: f32) -> f32 {
        match self {
            Self::Add => x + y,
            Self::Sub => x - y,
            Self::Mul => x * y,
            Self::Div => x / y,
            Self::Max => x.max(y),
            Self::Min => x.min(y),
        }
    }

    pub(crate) fn assign(
        self,
        out: &mut [f32],
        shape: Shape,
        other: Tensor<'_>,
        lhs: bool,
    ) -> Result<()> {
        let op = |a, b| {
            if lhs {
                self.eval(a, b)
            } else {
                self.eval(b, a)
            }
        };
        let other = other.broadcast_to(shape)?;
        if let Ok(source) = other.as_slice() {
            for (dst, &b) in out.iter_mut().zip(source) {
                *dst = op(*dst, b);
            }
        } else {
            for (i, row) in out.chunks_exact_mut(shape.row_len()).enumerate() {
                let (source, stride) = other.row(i);
                for (j, dst) in row.iter_mut().enumerate() {
                    *dst = op(*dst, source[j * stride]);
                }
            }
        }
        Ok(())
    }

    /// Allocates a result with the common [broadcast shape](Shape::broadcast).
    ///
    /// Fails for incompatible shapes, size overflow or allocation failure.
    pub fn forward(self, a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
        let mut out = TensorBuf::zeros(a.shape().broadcast(b.shape())?)?;
        self.forward_into(a, b, out.as_mut_slice())?;
        Ok(out)
    }

    /// Writes the broadcast result into `out` and returns a view of it.
    ///
    /// The inputs must broadcast and `out` must have exactly the resulting
    /// element count.
    pub fn forward_into<'o>(
        self,
        a: Tensor<'_>,
        b: Tensor<'_>,
        out: &'o mut [f32],
    ) -> Result<Tensor<'o>> {
        let shape = a.shape().broadcast(b.shape())?;
        check_len(out.len(), shape.element_count())?;
        let a = a.broadcast_to(shape)?;
        let b = b.broadcast_to(shape)?;
        if let (Ok(x), Ok(y)) = (a.as_slice(), b.as_slice()) {
            for ((v, &x), &y) in out.iter_mut().zip(x).zip(y) {
                *v = self.eval(x, y);
            }
        } else {
            for (i, row) in out.chunks_exact_mut(shape.row_len()).enumerate() {
                let (x, sx) = a.row(i);
                let (y, sy) = b.row(i);
                if sx == 1 && sy == 1 {
                    for ((v, &x), &y) in row.iter_mut().zip(x).zip(y) {
                        *v = self.eval(x, y);
                    }
                } else {
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = self.eval(x[j * sx], y[j * sy]);
                    }
                }
            }
        }
        Ok(Tensor::contiguous(out, shape))
    }
}

/// Adds two broadcast-compatible tensors.
pub fn add(a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
    BinaryOp::Add.forward(a, b)
}

/// Adds two broadcast-compatible tensors into an exactly sized buffer.
pub fn add_into<'o>(a: Tensor<'_>, b: Tensor<'_>, out: &'o mut [f32]) -> Result<Tensor<'o>> {
    BinaryOp::Add.forward_into(a, b, out)
}

/// Subtracts `b` from `a`, broadcasting both inputs.
pub fn sub(a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
    BinaryOp::Sub.forward(a, b)
}

/// Subtracts `b` from `a` into an exactly sized broadcast output buffer.
pub fn sub_into<'o>(a: Tensor<'_>, b: Tensor<'_>, out: &'o mut [f32]) -> Result<Tensor<'o>> {
    BinaryOp::Sub.forward_into(a, b, out)
}

/// Multiplies two tensors elementwise with broadcasting.
pub fn mul(a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
    BinaryOp::Mul.forward(a, b)
}

/// Multiplies elementwise into an exactly sized broadcast output buffer.
pub fn mul_into<'o>(a: Tensor<'_>, b: Tensor<'_>, out: &'o mut [f32]) -> Result<Tensor<'o>> {
    BinaryOp::Mul.forward_into(a, b, out)
}

/// Divides `a` by `b` elementwise with broadcasting.
pub fn div(a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
    BinaryOp::Div.forward(a, b)
}

/// Divides `a` by `b` into an exactly sized broadcast output buffer.
pub fn div_into<'o>(a: Tensor<'_>, b: Tensor<'_>, out: &'o mut [f32]) -> Result<Tensor<'o>> {
    BinaryOp::Div.forward_into(a, b, out)
}

/// Applies softmax in place to consecutive rows of `width` elements.
///
/// An all-negative-infinity row becomes zero. Positive infinities split
/// the probability mass equally. Fails for zero width or an incomplete row.
pub fn softmax(data: &mut [f32], width: usize) -> Result<()> {
    if width == 0 || !data.len().is_multiple_of(width) {
        return Err(Error::Shape);
    }
    for row in data.chunks_exact_mut(width) {
        softmax_row(row);
    }
    Ok(())
}

pub(crate) fn softmax_row(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        // A fully masked attention row contributes nothing.
        row.fill(0.0);
        return;
    }
    if max == f32::INFINITY {
        let count = row.iter().filter(|&&x| x == max).count();
        let probability = 1.0 / count as f32;
        for v in row {
            *v = if *v == max { probability } else { 0.0 };
        }
        return;
    }
    let mut sum = 0.0;
    for v in &mut *row {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = sum.recip();
    for v in row {
        *v *= inv;
    }
}

/// Infers `[..., m, n]` for `[..., m, k] × [..., k, n]`.
///
/// Both ranks must be at least two, the inner dimensions must match, and
/// the leading dimensions must broadcast to a representable shape.
pub fn matmul_shape(a: Shape, b: Shape) -> Result<Shape> {
    let [left @ .., m, k] = a.dims() else {
        return Err(Error::Shape);
    };
    let [right @ .., bk, n] = b.dims() else {
        return Err(Error::Shape);
    };
    if k != bk {
        return Err(Error::Shape);
    }
    let outer = Shape::new(left)?.broadcast(Shape::new(right)?)?;
    matrix_shape(outer, *m, *n)
}

fn matrix_shape(outer: Shape, rows: usize, cols: usize) -> Result<Shape> {
    let mut dims = [1; Shape::MAX_RANK];
    let rank = outer.rank();
    dims[..rank].copy_from_slice(outer.dims());
    dims[rank] = rows;
    dims[rank + 1] = cols;
    Shape::new(&dims[..rank + 2])
}

/// Multiplies matrices, broadcasting any leading batch axes.
///
/// Fails for incompatible [shapes](matmul_shape), overflow or allocation failure.
///
/// ```
/// use paperhako::{Tensor, ops};
/// let x = Tensor::new(&[1., 2., 3., 4.], [2, 2])?;
/// let w = Tensor::new(&[2., -1.], [2, 1])?;
/// let y = ops::matmul(x, w)?;
/// assert_eq!(y.dims(), [2, 1]);
/// assert_eq!(y.as_slice(), [0., 2.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub fn matmul(a: Tensor<'_>, b: Tensor<'_>) -> Result<TensorBuf> {
    let mut out = TensorBuf::zeros(matmul_shape(a.shape(), b.shape())?)?;
    matmul_into(a, b, out.as_mut_slice())?;
    Ok(out)
}

/// Computes [`matmul`] into `out` and returns a view borrowing it.
///
/// Requires compatible shapes and the exact element count given by [`matmul_shape`].
pub fn matmul_into<'o>(a: Tensor<'_>, b: Tensor<'_>, out: &'o mut [f32]) -> Result<Tensor<'o>> {
    let shape = matmul_shape(a.shape(), b.shape())?;
    check_len(out.len(), shape.element_count())?;
    let rank = shape.rank();
    let outer = Shape::new(&shape.dims()[..rank - 2])?;
    let (m, k, n) = (shape.dims()[rank - 2], a.shape().row_len(), shape.row_len());
    let a = a.broadcast_to(matrix_shape(outer, m, k)?)?;
    let b = b.broadcast_to(matrix_shape(outer, k, n)?)?;
    let (am, ak) = (a.strides()[rank - 2], a.strides()[rank - 1]);
    let (bk, bn) = (b.strides()[rank - 2], b.strides()[rank - 1]);
    for (batch, dst) in out.chunks_exact_mut(m * n).enumerate() {
        let left = a.block(batch, 2);
        let right = b.block(batch, 2);
        if ak == 1 && am == k && bk == 1 && bn == k {
            kernels::linear_f32(&left[..m * k], &right[..n * k], k, n, dst);
        } else if ak == 1 && am == k && bn == 1 && bk == n {
            kernels::matmul(&left[..m * k], &right[..k * n], k, n, dst);
        } else if bn == 1 {
            dst.fill(0.0);
            for (i, row) in dst.chunks_exact_mut(n).enumerate() {
                for j in 0..k {
                    let x = left[i * am + j * ak];
                    let y = &right[j * bk..j * bk + n];
                    for (v, &y) in row.iter_mut().zip(y) {
                        *v += x * y;
                    }
                }
            }
        } else {
            for (i, row) in dst.chunks_exact_mut(n).enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    let x = &left[i * am..];
                    let y = &right[j * bn..];
                    *v = if ak == 1 && bk == 1 {
                        kernels::dot(&x[..k], &y[..k])
                    } else {
                        (0..k).map(|p| x[p * ak] * y[p * bk]).sum()
                    };
                }
            }
        }
    }
    Ok(Tensor::contiguous(out, shape))
}
