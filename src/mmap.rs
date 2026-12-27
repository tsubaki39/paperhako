use crate::{DType, Error, Matrix, Result};
use memmap2::Mmap;
use std::{fs::File, io};

#[derive(Debug)]
pub struct MappedWeights(Mmap);

impl MappedWeights {
    pub fn map_if_safe(file: &File) -> io::Result<Self> {
        Mmap::map_if_safe(file).map(Self).map_err(Into::into)
    }

    /// # Safety
    /// The file must not be modified or truncated by any process while mapped.
    #[allow(unsafe_code)]
    pub unsafe fn map(file: &File) -> io::Result<Self> {
        // SAFETY: the caller guarantees that the backing file remains immutable.
        unsafe { Mmap::map(file).map(Self) }
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn matrix(
        &self,
        offset: usize,
        dtype: DType,
        rows: usize,
        cols: usize,
    ) -> Result<Matrix<'_>> {
        let len = dtype.byte_len(rows, cols)?;
        let end = offset.checked_add(len).ok_or(Error::Overflow)?;
        let bytes = self
            .0
            .get(offset..end)
            .ok_or(Error::Format("weight range outside file"))?;
        Matrix::from_bytes(bytes, dtype, rows, cols)
    }

    pub fn gguf(&self) -> Result<crate::Gguf<'_>> {
        crate::Gguf::parse(self.as_bytes())
    }
}
