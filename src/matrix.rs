use crate::error::{check_len, filled, product};
use crate::quant::decode_row;
use crate::tensor::checked_range;
use crate::{DType, Error, Result};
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

#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    pub(crate) storage: Storage<'a>,
    rows: usize,
    cols: usize,
    pub(crate) row_bytes: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(data: &'a [f32], rows: usize, cols: usize) -> Result<Self> {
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

    #[cfg(target_endian = "little")]
    pub fn from_f16(data: &'a [f16], rows: usize, cols: usize) -> Result<Self> {
        Self::from_bytes(data.as_bytes(), DType::F16, rows, cols)
    }

    #[cfg(target_endian = "little")]
    pub fn from_bf16(data: &'a [bf16], rows: usize, cols: usize) -> Result<Self> {
        Self::from_bytes(data.as_bytes(), DType::BF16, rows, cols)
    }

    pub fn from_bytes(bytes: &'a [u8], dtype: DType, rows: usize, cols: usize) -> Result<Self> {
        check_len(bytes.len(), dtype.byte_len(rows, cols)?)?;
        product(rows, cols)?;
        #[cfg(target_endian = "little")]
        if dtype == DType::F32
            && let Ok(floats) = <[f32]>::ref_from_bytes(bytes)
        {
            return Self::new(floats, rows, cols);
        }
        Ok(Self {
            storage: Storage::Encoded(dtype, bytes),
            rows,
            cols,
            row_bytes: dtype.row_bytes(cols)?,
        })
    }

    pub fn dtype(self) -> DType {
        match self.storage {
            Storage::F32(_) => DType::F32,
            Storage::Encoded(dtype, _) => dtype,
        }
    }

    pub fn rows(self) -> usize {
        self.rows
    }

    pub fn cols(self) -> usize {
        self.cols
    }

    pub fn byte_len(self) -> usize {
        self.rows * self.row_bytes
    }

    pub fn as_f32(self) -> Option<&'a [f32]> {
        match self.storage {
            Storage::F32(data) => Some(data),
            Storage::Encoded(..) => None,
        }
    }

    #[cfg(target_endian = "little")]
    pub fn as_f16(self) -> Option<&'a [f16]> {
        match self.storage {
            Storage::Encoded(DType::F16, data) => <[f16]>::ref_from_bytes(data).ok(),
            _ => None,
        }
    }

    #[cfg(target_endian = "little")]
    pub fn as_bf16(self) -> Option<&'a [bf16]> {
        match self.storage {
            Storage::Encoded(DType::BF16, data) => <[bf16]>::ref_from_bytes(data).ok(),
            _ => None,
        }
    }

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

    pub fn copy_row_to(self, index: usize, dst: &mut [f32]) -> Result<()> {
        self.slice_rows(index..=index)?.copy_to(dst)
    }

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

impl fmt::Debug for Matrix<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matrix")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("dtype", &self.dtype())
            .finish()
    }
}

pub struct PackedMatrix {
    bytes: Vec<u8>,
    dtype: DType,
    rows: usize,
    cols: usize,
}

impl PackedMatrix {
    pub fn new(data: &[f32], rows: usize, cols: usize, dtype: DType) -> Result<Self> {
        check_len(data.len(), product(rows, cols)?)?;
        let mut bytes = filled(0, dtype.byte_len(rows, cols)?)?;
        dtype.encode_into(data, cols, &mut bytes)?;
        Ok(Self {
            bytes,
            dtype,
            rows,
            cols,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn as_matrix(&self) -> Matrix<'_> {
        Matrix::from_bytes(&self.bytes, self.dtype, self.rows, self.cols).unwrap()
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
