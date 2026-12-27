use crate::error::{check_len, check_min_len, product, zeros};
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

/// A validated tensor shape with up to four nonzero dimensions.
///
/// Axes run from outermost to innermost. The empty shape `[]` represents
/// one scalar. A shape fits on the stack and its element count fits in `usize`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Shape {
    // Right alignment makes leading singleton axes implicit in broadcasting.
    dims: Axes,
    rank: u8,
}

impl Shape {
    /// Maximum number of axes in a tensor.
    pub const MAX_RANK: usize = 4;

    /// Checks the rank, nonzero dimensions and product of the dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] for too many axes or a zero dimension and
    /// [`Error::Overflow`] if the element count overflows.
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

    /// Number of axes, or zero for a scalar.
    pub fn rank(self) -> usize {
        self.rank as usize
    }

    /// Dimensions in logical axis order.
    pub fn dims(&self) -> &[usize] {
        &self.dims[Shape::MAX_RANK - self.rank()..]
    }

    /// Product of the dimensions, or one for a scalar.
    pub fn element_count(self) -> usize {
        self.dims.iter().product()
    }

    /// Length of the innermost axis, or one for a scalar.
    pub fn row_len(self) -> usize {
        self.dims[Shape::MAX_RANK - 1]
    }

    /// Computes the common shape, matching axes from the right.
    ///
    /// Missing axes have length one. Returns an error if two matching axes
    /// differ and neither is one, or if the combined element count overflows.
    ///
    /// ```
    /// use paperhako::Shape;
    /// let a = Shape::new([2, 1, 3])?;
    /// let b = Shape::new([4, 1])?;
    /// assert_eq!(a.broadcast(b)?.dims(), [2, 4, 3]);
    /// # Ok::<(), paperhako::Error>(())
    /// ```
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

/// A read-only view of `f32` values with a [`Shape`] and element strides.
///
/// Transposing, slicing and broadcasting change only the view. Use
/// [`Tensor::copy_to`] to flatten a strided view into an existing buffer
/// or [`Tensor::to_contiguous`] to allocate an independent [`TensorBuf`].
///
/// ```
/// use paperhako::{Error, Tensor};
///
/// let x = Tensor::new(&[1., 2., 3., 4., 5., 6.], [2, 3])?;
/// let t = x.transpose(0, 1)?;
/// assert_eq!(t.dims(), [3, 2]);
/// assert_eq!(t.get([1, 0]), Some(2.));
/// assert_eq!(t.as_slice(), Err(Error::NonContiguous));
/// assert_eq!(t.to_contiguous()?.as_slice(), [1., 4., 2., 5., 3., 6.]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    data: &'a [f32],
    shape: Shape,
    strides: Axes,
}

impl<'a> Tensor<'a> {
    /// Borrows contiguous row-major data.
    ///
    /// Returns an error if the shape is invalid or the slice length differs
    /// from the element count.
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

    /// Borrows data using one nonnegative stride per axis, measured in elements.
    ///
    /// Zero strides repeat values. The slice may extend beyond the last
    /// reachable element.
    ///
    /// # Errors
    ///
    /// Fails for an invalid shape, a mismatched number of strides, an
    /// overflowing offset or a view that would read past the slice.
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
        check_min_len(data.len(), span)?;
        let mut full = [0; Shape::MAX_RANK];
        full[Shape::MAX_RANK - shape.rank()..].copy_from_slice(strides);
        Ok(Self {
            data: &data[..span],
            shape,
            strides: full,
        })
    }

    /// Logical shape of this view.
    pub fn shape(self) -> Shape {
        self.shape
    }

    /// Logical dimensions, from outermost to innermost.
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Distance in elements between adjacent entries along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides[Shape::MAX_RANK - self.shape.rank()..]
    }

    /// Whether the logical values occupy one row-major slice.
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

    /// Borrows the logical values or returns [`Error::NonContiguous`].
    pub fn as_slice(self) -> Result<&'a [f32]> {
        if !self.is_contiguous() {
            return Err(Error::NonContiguous);
        }
        Ok(&self.data[..self.shape.element_count()])
    }

    /// Reads a value, returning `None` for an incorrect rank or out-of-bounds index.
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

    /// Reinterprets a contiguous view with the same number of elements.
    ///
    /// Fails if the view is strided or the new shape is invalid or has a
    /// different element count.
    pub fn reshape(self, dims: impl AsRef<[usize]>) -> Result<Self> {
        Self::new(self.as_slice()?, dims)
    }

    /// Swaps two axes, failing if either index is outside the rank.
    pub fn transpose(mut self, first: usize, second: usize) -> Result<Self> {
        let a = self.shape.axis(first)?;
        let b = self.shape.axis(second)?;
        self.shape.dims.swap(a, b);
        self.strides.swap(a, b);
        Ok(self)
    }

    /// Reorders axes so output axis `i` refers to input axis `order[i]`.
    ///
    /// Each input axis must appear exactly once.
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

    /// Selects a nonempty range along one axis, preserving rank.
    ///
    /// Fails for an invalid axis or an empty or out-of-bounds range.
    pub fn slice(mut self, axis: usize, range: impl RangeBounds<usize>) -> Result<Self> {
        let i = self.shape.axis(axis)?;
        let range = checked_range(range, self.shape.dims[i])?;
        self.shape.dims[i] = range.len();
        self.data = &self.data[range.start * self.strides[i]..];
        Ok(self)
    }

    /// Expands singleton or missing leading axes using zero strides.
    ///
    /// Fails if the target shape is invalid or cannot be reached by
    /// [broadcasting](Shape::broadcast).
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

    /// Copies values in logical row-major order into an exactly sized slice.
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

    /// Copies this view to newly allocated row-major storage, preserving its shape.
    pub fn to_contiguous(self) -> Result<TensorBuf> {
        let mut out = TensorBuf::zeros(self.shape)?;
        self.copy_to(out.as_mut_slice())?;
        Ok(out)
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

/// An owned, contiguous row-major tensor.
///
/// Operations such as [`crate::ops::matmul`] return a buffer to keep the
/// output shape with the data. Borrow a [`Tensor`] with [`Self::as_tensor`]
/// for the next operation, or recover the allocation with [`Self::into_vec`].
#[derive(Clone, PartialEq)]
pub struct TensorBuf {
    data: Vec<f32>,
    shape: Shape,
}

impl TensorBuf {
    /// Takes ownership of a vector without copying.
    ///
    /// Fails if the shape is invalid or its element count differs from the length.
    pub fn from_vec(data: Vec<f32>, dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        check_len(data.len(), shape.element_count())?;
        Ok(Self { data, shape })
    }

    /// Allocates a zero-filled tensor, failing for an invalid shape or allocation.
    pub fn zeros(dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        Ok(Self {
            data: zeros(shape.element_count())?,
            shape,
        })
    }

    /// Shape of this buffer.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Dimensions in row-major order.
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Borrows the buffer as a tensor view without copying.
    pub fn as_tensor(&self) -> Tensor<'_> {
        Tensor::contiguous(&self.data, self.shape)
    }

    /// Borrows all elements in row-major order.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Mutably borrows all elements in row-major order.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// Consumes the tensor and returns its storage without copying.
    pub fn into_vec(self) -> Vec<f32> {
        self.data
    }
}

impl fmt::Debug for TensorBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorBuf")
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl AsRef<[f32]> for TensorBuf {
    fn as_ref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl AsMut<[f32]> for TensorBuf {
    fn as_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}
