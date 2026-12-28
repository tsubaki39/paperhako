use crate::error::{check_len, filled, product};
use crate::quant::decode_row;
use crate::tensor::checked_range;
use crate::{DType, Error, Result, Tensor, TensorBuf};
use core::fmt;
use core::ops::{Range, RangeBounds};

#[cfg(target_endian = "little")]
use half::{bf16, f16};
#[cfg(target_endian = "little")]
use zerocopy::{FromBytes, IntoBytes};

#[derive(Clone, Copy)]
pub(crate) enum Storage<'a> {
    F32(&'a [f32]),
    Encoded(DType, &'a [u8]),
}

impl Storage<'_> {
    // Apply a validated floating-point column to one activation row. Dispatch
    // once per row so the native f32 loop can still be vectorized.
    #[inline]
    pub(crate) fn zip_floats(self, row: &mut [f32], f: impl Fn(f32, f32) -> f32) {
        match self {
            Storage::F32(values) => {
                for (x, &v) in row.iter_mut().zip(values) {
                    *x = f(*x, v);
                }
            }
            Storage::Encoded(DType::F32, bytes) => {
                for (x, &v) in row.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *x = f(*x, f32::from_le_bytes(v));
                }
            }
            Storage::Encoded(DType::F16, bytes) => {
                for (x, v) in row.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *x = f(*x, crate::quant::half(v));
                }
            }
            Storage::Encoded(DType::BF16, bytes) => {
                for (x, v) in row.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *x = f(*x, crate::quant::bfloat(v));
                }
            }
            _ => unreachable!("expected a floating-point vector"),
        }
    }
}

/// A borrowed row-major weight matrix, optionally encoded or quantized.
///
/// The shape is always `[rows, cols]`. For a [`crate::Linear`] layer this
/// means `[outputs, inputs]`. Cloning a matrix copies only the view.
///
/// ```
/// use paperhako::Matrix;
///
/// let weights = Matrix::from_rows(&[[1., 2.], [3., 4.], [5., 6.]])?;
/// let mut selected = [0.; 4];
/// weights.gather(&[2, 0], &mut selected)?;
/// assert_eq!(selected, [5., 6., 1., 2.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub(crate) storage: Storage<'a>,
    rows: usize,
    cols: usize,
    pub(crate) row_bytes: usize,
}

impl<'a> Matrix<'a> {
    /// Borrows native `f32` values with shape `[rows, cols]`.
    ///
    /// Both dimensions must be positive and their product must equal `data.len()`.
    pub fn new(data: &'a [f32], [rows, cols]: [usize; 2]) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(Error::Shape);
        }
        check_len(data.len(), product(rows, cols)?)?;
        Ok(Self {
            storage: Storage::F32(data),
            rows,
            cols,
            row_bytes: cols * 4,
        })
    }

    /// Borrows a slice of fixed-width rows. Both dimensions must be nonzero.
    pub fn from_rows<const C: usize>(rows: &'a [[f32; C]]) -> Result<Self> {
        Self::new(rows.as_flattened(), [rows.len(), C])
    }

    /// Borrows a nonempty row-major `f16` matrix of exactly the given shape.
    #[cfg(target_endian = "little")]
    pub fn from_f16(data: &'a [f16], dims: [usize; 2]) -> Result<Self> {
        Self::from_bytes(data.as_bytes(), dims, DType::F16)
    }

    /// Borrows a nonempty row-major `bf16` matrix of exactly the given shape.
    #[cfg(target_endian = "little")]
    pub fn from_bf16(data: &'a [bf16], dims: [usize; 2]) -> Result<Self> {
        Self::from_bytes(data.as_bytes(), dims, DType::BF16)
    }

    /// Borrows little-endian encoded rows without copying or requiring alignment.
    ///
    /// # Errors
    ///
    /// The dimensions must be positive, the element count must fit in `usize`,
    /// and `bytes` must contain exactly [`DType::byte_len`] bytes, including
    /// any padding in each row's final quantization block.
    pub fn from_bytes(bytes: &'a [u8], [rows, cols]: [usize; 2], dtype: DType) -> Result<Self> {
        check_len(bytes.len(), dtype.byte_len([rows, cols])?)?;
        product(rows, cols)?;
        #[cfg(target_endian = "little")]
        if dtype == DType::F32
            && let Ok(floats) = <[f32]>::ref_from_bytes(bytes)
        {
            return Self::new(floats, [rows, cols]);
        }
        Ok(Self {
            storage: Storage::Encoded(dtype, bytes),
            rows,
            cols,
            row_bytes: dtype.row_bytes(cols)?,
        })
    }

    /// Storage format of this matrix.
    pub fn dtype(self) -> DType {
        match self.storage {
            Storage::F32(_) => DType::F32,
            Storage::Encoded(dtype, _) => dtype,
        }
    }

    /// Dimensions as `[rows, cols]`.
    pub fn dims(self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// Number of rows.
    pub fn rows(self) -> usize {
        self.rows
    }

    /// Number of logical values per row, excluding any padding.
    pub fn cols(self) -> usize {
        self.cols
    }

    /// Bytes occupied by all rows, including block padding.
    pub fn byte_len(self) -> usize {
        self.rows * self.row_bytes
    }

    // Keep affine parameters in column form so that channel slicing is a row slice.
    pub(crate) fn float_column(self) -> Result<Self> {
        if self.dtype().is_quantized() || (self.rows != 1 && self.cols != 1) {
            return Err(Error::Shape);
        }
        Ok(Self {
            storage: self.storage,
            rows: self.rows * self.cols,
            cols: 1,
            row_bytes: self.dtype().block_bytes(),
        })
    }

    /// Borrows native, aligned `f32` data if available without decoding.
    pub fn as_f32(self) -> Option<&'a [f32]> {
        match self.storage {
            Storage::F32(data) => Some(data),
            Storage::Encoded(..) => None,
        }
    }

    /// Borrows aligned `f16` data if available without decoding.
    #[cfg(target_endian = "little")]
    pub fn as_f16(self) -> Option<&'a [f16]> {
        match self.storage {
            Storage::Encoded(DType::F16, data) => <[f16]>::ref_from_bytes(data).ok(),
            _ => None,
        }
    }

    /// Borrows aligned `bf16` data if available without decoding.
    #[cfg(target_endian = "little")]
    pub fn as_bf16(self) -> Option<&'a [bf16]> {
        match self.storage {
            Storage::Encoded(DType::BF16, data) => <[bf16]>::ref_from_bytes(data).ok(),
            _ => None,
        }
    }

    /// Borrows a nonempty, in-bounds range of rows without decoding them.
    pub fn slice_rows(self, range: impl RangeBounds<usize>) -> Result<Self> {
        Ok(self.rows_in(checked_range(range, self.rows)?))
    }

    pub(crate) fn rows_in(self, Range { start, end }: Range<usize>) -> Self {
        let storage = match self.storage {
            Storage::F32(data) => Storage::F32(&data[start * self.cols..end * self.cols]),
            Storage::Encoded(t, data) => {
                Storage::Encoded(t, &data[start * self.row_bytes..end * self.row_bytes])
            }
        };
        Self {
            storage,
            rows: end - start,
            ..self
        }
    }

    /// Decodes all rows into a newly allocated two-dimensional tensor.
    pub fn decode(self) -> Result<TensorBuf> {
        let mut out = TensorBuf::zeros(self.dims())?;
        self.copy_to(out.as_mut_slice())?;
        Ok(out)
    }

    /// Decodes all rows into exactly `rows * cols` row-major values.
    pub fn copy_to(self, dst: &mut [f32]) -> Result<()> {
        check_len(dst.len(), self.rows * self.cols)?;
        match self.storage {
            Storage::F32(data) => dst.copy_from_slice(data),
            Storage::Encoded(t, bytes) => {
                for (row, out) in bytes
                    .chunks_exact(self.row_bytes)
                    .zip(dst.chunks_exact_mut(self.cols))
                {
                    decode_row(t, row, out);
                }
            }
        }
        Ok(())
    }

    /// Decodes one in-bounds row into exactly [`Self::cols`] values.
    pub fn copy_row_to(self, index: usize, dst: &mut [f32]) -> Result<()> {
        self.slice_rows(index..=index)?.copy_to(dst)
    }

    /// Looks up embedding rows in index order, including repeated indices.
    ///
    /// All indices and the exact destination length `indices.len() * cols`
    /// are checked before writing anything.
    pub fn gather(self, indices: &[usize], dst: &mut [f32]) -> Result<()> {
        check_len(dst.len(), product(indices.len(), self.cols)?)?;
        if indices.iter().any(|&i| i >= self.rows) {
            return Err(Error::Invalid("embedding index out of range"));
        }
        for (&i, row) in indices.iter().zip(dst.chunks_exact_mut(self.cols)) {
            self.copy_row_to(i, row)?;
        }
        Ok(())
    }
}

impl<'a> TryFrom<Tensor<'a>> for Matrix<'a> {
    type Error = Error;

    /// Borrows the values of a contiguous rank-two tensor.
    fn try_from(tensor: Tensor<'a>) -> Result<Self> {
        let &[rows, cols] = tensor.dims() else {
            return Err(Error::Shape);
        };
        Self::new(tensor.as_slice()?, [rows, cols])
    }
}

impl fmt::Debug for Matrix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("dtype", &self.dtype())
            .finish()
    }
}

/// Owned, encoded weights for repeated inference.
///
/// Packing allocates once. Pass `&weights` directly to [`crate::Linear::new`]
/// or [`crate::Graph::linear`] to borrow the encoded rows.
///
/// ```
/// use paperhako::{DType, Linear, PackedMatrix};
///
/// let weights = PackedMatrix::from_rows(&[[1., 2.], [-1., 0.]], DType::F16)?;
/// let layer = Linear::new(&weights);
/// assert_eq!(layer.forward(&[2., 3.])?, [8., -2.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct PackedMatrix {
    bytes: Vec<u8>,
    dtype: DType,
    rows: usize,
    cols: usize,
}

impl PackedMatrix {
    /// Takes ownership of little-endian encoded rows without copying or re-encoding.
    ///
    /// The same shape and byte length checks as [`Matrix::from_bytes`] apply,
    /// including padding in the final quantization block of each row.
    pub fn from_bytes(bytes: Vec<u8>, [rows, cols]: [usize; 2], dtype: DType) -> Result<Self> {
        Matrix::from_bytes(&bytes, [rows, cols], dtype)?;
        Ok(Self {
            bytes,
            dtype,
            rows,
            cols,
        })
    }

    /// Encodes a row-major `[rows, cols]` matrix, padding partial blocks per row.
    ///
    /// # Errors
    ///
    /// Fails for an invalid shape or length, an allocation failure, or a
    /// value that [`DType::encode_into`] cannot quantize.
    pub fn new(data: &[f32], [rows, cols]: [usize; 2], dtype: DType) -> Result<Self> {
        check_len(data.len(), product(rows, cols)?)?;
        let mut bytes = filled(0, dtype.byte_len([rows, cols])?)?;
        dtype.encode_into(data, cols, &mut bytes)?;
        Ok(Self {
            bytes,
            dtype,
            rows,
            cols,
        })
    }

    /// Packs fixed-width rows, inferring the dimensions for [`Self::new`].
    pub fn from_rows<const C: usize>(rows: &[[f32; C]], dtype: DType) -> Result<Self> {
        Self::new(rows.as_flattened(), [rows.len(), C], dtype)
    }

    /// Dimensions before encoding, as `[rows, cols]`.
    pub fn dims(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }

    /// Encoding used by [`Self::as_bytes`].
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Encoded little-endian bytes, including block padding.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Borrows the packed storage without decoding it.
    pub fn as_matrix(&self) -> Matrix<'_> {
        Matrix::from_bytes(&self.bytes, self.dims(), self.dtype)
            .expect("packing validated the dimensions and encoded length")
    }
}

impl<'a> From<&'a PackedMatrix> for Matrix<'a> {
    fn from(packed: &'a PackedMatrix) -> Self {
        packed.as_matrix()
    }
}

impl fmt::Debug for PackedMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedMatrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}
