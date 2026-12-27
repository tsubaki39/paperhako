use crate::error::check_len;
use crate::{Error, Result, Shape, Tensor, kernels};

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

pub fn dot(x: &[f32], y: &[f32]) -> Result<f32> {
    check_len(y.len(), x.len())?;
    Ok(kernels::dot(x, y))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
}

impl BinaryOp {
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

    pub fn forward(self, a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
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
        Ok(shape)
    }
}

pub fn add(a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
    BinaryOp::Add.forward(a, b, out)
}

pub fn sub(a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
    BinaryOp::Sub.forward(a, b, out)
}

pub fn mul(a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
    BinaryOp::Mul.forward(a, b, out)
}

pub fn div(a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
    BinaryOp::Div.forward(a, b, out)
}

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

pub fn matmul(a: Tensor<'_>, b: Tensor<'_>, out: &mut [f32]) -> Result<Shape> {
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
    Ok(shape)
}
