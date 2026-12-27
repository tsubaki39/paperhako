use crate::error::{check_len, product};
use crate::{Error, Result};
use core::fmt;
use core::ops::{Bound, Range, RangeBounds};

type Axes = [usize; Shape::MAX_RANK];

pub(crate) fn checked_range(range: impl RangeBounds<usize>, len: usize) -> Result<Range<usize>> {
    let start = match range.start_bound() {
        Bound::Included(&i) => i,
        Bound::Excluded(&i) => i.checked_add(1).ok_or(Error::Shape)?,
        Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        Bound::Included(&i) => i.checked_add(1).ok_or(Error::Shape)?,
        Bound::Excluded(&i) => i,
        Bound::Unbounded => len,
    };
    if start >= end || end > len {
        return Err(Error::Shape);
    }
    Ok(start..end)
}

// Right-aligned dimensions make leading singleton axes implicit in broadcasting.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: Axes,
    rank: u8,
}

impl Shape {
    pub const MAX_RANK: usize = 4;

    pub fn new(dims: impl AsRef<[usize]>) -> Result<Self> {
        let dims = dims.as_ref();
        if dims.len() > Shape::MAX_RANK || dims.contains(&0) {
            return Err(Error::Shape);
        }
        dims.iter().copied().try_fold(1, product)?;
        let mut shape = Self {
            dims: [1; Shape::MAX_RANK],
            rank: dims.len() as u8,
        };
        shape.dims[Shape::MAX_RANK - dims.len()..].copy_from_slice(dims);
        Ok(shape)
    }

    pub fn rank(self) -> usize {
        self.rank as usize
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims[Shape::MAX_RANK - self.rank()..]
    }

    pub fn element_count(self) -> usize {
        self.dims.iter().product()
    }

    pub fn row_len(self) -> usize {
        self.dims[Shape::MAX_RANK - 1]
    }

    pub fn broadcast(self, other: Self) -> Result<Self> {
        let rank = self.rank().max(other.rank());
        let mut dims = self.dims;
        for (a, b) in dims.iter_mut().zip(other.dims) {
            if *a != b && *a != 1 && b != 1 {
                return Err(Error::Shape);
            }
            *a = (*a).max(b);
        }
        Self::new(&dims[Shape::MAX_RANK - rank..])
    }

    pub(crate) fn with_last(self, dim: usize) -> Result<Self> {
        if self.rank == 0 {
            return Err(Error::Shape);
        }
        let mut dims = self.dims;
        dims[Shape::MAX_RANK - 1] = dim;
        Self::new(&dims[Shape::MAX_RANK - self.rank()..])
    }

    fn strides(self) -> Axes {
        let mut strides = [0; Shape::MAX_RANK];
        let mut stride = 1;
        for i in (Shape::MAX_RANK - self.rank()..Shape::MAX_RANK).rev() {
            strides[i] = stride;
            stride *= self.dims[i];
        }
        strides
    }

    fn axis(self, axis: usize) -> Result<usize> {
        if axis >= self.rank() {
            return Err(Error::Invalid("axis out of range"));
        }
        Ok(Shape::MAX_RANK - self.rank() + axis)
    }
}

impl AsRef<[usize]> for Shape {
    fn as_ref(&self) -> &[usize] {
        self.dims()
    }
}

impl fmt::Debug for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.dims().fmt(f)
    }
}

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    data: &'a [f32],
    shape: Shape,
    strides: Axes,
}

impl<'a> Tensor<'a> {
    pub fn new(data: &'a [f32], dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        check_len(data.len(), shape.element_count())?;
        Ok(Self::contiguous(data, shape))
    }

    pub(crate) fn contiguous(data: &'a [f32], shape: Shape) -> Self {
        debug_assert_eq!(data.len(), shape.element_count());
        Self {
            data,
            shape,
            strides: shape.strides(),
        }
    }

    pub fn with_strides(
        data: &'a [f32],
        dims: impl AsRef<[usize]>,
        strides: impl AsRef<[usize]>,
    ) -> Result<Self> {
        let shape = Shape::new(dims)?;
        let strides = strides.as_ref();
        check_len(strides.len(), shape.rank())?;
        let mut span = 1usize;
        for (&dim, &stride) in shape.dims().iter().zip(strides) {
            span = span
                .checked_add(product(dim - 1, stride)?)
                .ok_or(Error::Overflow)?;
        }
        if data.len() < span {
            return Err(Error::Length {
                expected: span,
                actual: data.len(),
            });
        }
        let mut full = [0; Shape::MAX_RANK];
        full[Shape::MAX_RANK - shape.rank()..].copy_from_slice(strides);
        Ok(Self {
            data: &data[..span],
            shape,
            strides: full,
        })
    }

    pub fn shape(self) -> Shape {
        self.shape
    }

    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    pub fn strides(&self) -> &[usize] {
        &self.strides[Shape::MAX_RANK - self.shape.rank()..]
    }

    pub fn is_contiguous(self) -> bool {
        let mut stride = 1;
        for (&dim, &step) in self.dims().iter().zip(self.strides()).rev() {
            if dim > 1 && stride != step {
                return false;
            }
            stride *= dim;
        }
        true
    }

    pub fn as_slice(self) -> Result<&'a [f32]> {
        if !self.is_contiguous() {
            return Err(Error::NonContiguous);
        }
        Ok(&self.data[..self.shape.element_count()])
    }

    pub fn get(self, index: impl AsRef<[usize]>) -> Option<f32> {
        let index = index.as_ref();
        if index.len() != self.shape.rank() {
            return None;
        }
        let mut offset = 0;
        for ((&i, &dim), &stride) in index.iter().zip(self.dims()).zip(self.strides()) {
            if i >= dim {
                return None;
            }
            offset += i * stride;
        }
        Some(self.data[offset])
    }

    pub fn reshape(self, dims: impl AsRef<[usize]>) -> Result<Self> {
        Self::new(self.as_slice()?, dims)
    }

    pub fn transpose(mut self, first: usize, second: usize) -> Result<Self> {
        let a = self.shape.axis(first)?;
        let b = self.shape.axis(second)?;
        self.shape.dims.swap(a, b);
        self.strides.swap(a, b);
        Ok(self)
    }

    pub fn permute(self, order: impl AsRef<[usize]>) -> Result<Self> {
        let order = order.as_ref();
        check_len(order.len(), self.shape.rank())?;
        let mut seen = [false; Shape::MAX_RANK];
        let mut out = self;
        for (i, &axis) in order.iter().enumerate() {
            let src = self.shape.axis(axis)?;
            if seen[src] {
                return Err(Error::Invalid("repeated permutation axis"));
            }
            seen[src] = true;
            let dst = self.shape.axis(i)?;
            out.shape.dims[dst] = self.shape.dims[src];
            out.strides[dst] = self.strides[src];
        }
        Ok(out)
    }

    pub fn slice(mut self, axis: usize, range: impl RangeBounds<usize>) -> Result<Self> {
        let i = self.shape.axis(axis)?;
        let range = checked_range(range, self.shape.dims[i])?;
        self.shape.dims[i] = range.len();
        self.data = &self.data[range.start * self.strides[i]..];
        Ok(self)
    }

    pub fn broadcast_to(mut self, dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        if self.shape.broadcast(shape)? != shape {
            return Err(Error::Shape);
        }
        for i in 0..Shape::MAX_RANK {
            if self.shape.dims[i] != shape.dims[i] {
                self.strides[i] = 0;
            }
        }
        self.shape = shape;
        Ok(self)
    }

    pub fn copy_to(self, dst: &mut [f32]) -> Result<()> {
        check_len(dst.len(), self.shape.element_count())?;
        if let Ok(data) = self.as_slice() {
            dst.copy_from_slice(data);
        } else {
            for (row, chunk) in dst.chunks_exact_mut(self.shape.row_len()).enumerate() {
                let (src, step) = self.row(row);
                if step == 1 {
                    chunk.copy_from_slice(&src[..chunk.len()]);
                } else {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        *v = src[i * step];
                    }
                }
            }
        }
        Ok(())
    }

    pub(crate) fn row(self, idx: usize) -> (&'a [f32], usize) {
        (self.block(idx, 1), self.strides[Shape::MAX_RANK - 1])
    }

    pub(crate) fn block(self, mut idx: usize, inner_rank: usize) -> &'a [f32] {
        let mut offset = 0;
        for i in (Shape::MAX_RANK - self.shape.rank()..Shape::MAX_RANK - inner_rank).rev() {
            offset += (idx % self.shape.dims[i]) * self.strides[i];
            idx /= self.shape.dims[i];
        }
        &self.data[offset..]
    }
}

impl fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("strides", &self.strides())
            .finish()
    }
}
