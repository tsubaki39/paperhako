use crate::{DType, Error, Matrix, Result};
use memmap2::Mmap;
use std::{fs::File, io};

/// Read-only file mapping for borrowed weights, available with the `mmap`
/// feature on non-WebAssembly targets.
///
/// Keep the mapping alive while using any matrices or GGUF weights
/// obtained from it. The original file handle may be dropped after mapping.
#[derive(Debug)]
pub struct MappedWeights(Mmap);

impl MappedWeights {
    /// Maps a file only if the operating system can verify its immutability.
    ///
    /// Returns an I/O error if verification is unavailable, the file can
    /// change, or the mapping fails. For regular files, reading the file
    /// into a vector and calling [`crate::Gguf::parse`] is a safe alternative.
    pub fn map_if_safe(file: &File) -> io::Result<Self> {
        Mmap::map_if_safe(file).map(Self).map_err(Into::into)
    }

    /// Maps the entire file without checking for immutability.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the file cannot be mapped.
    ///
    /// # Safety
    ///
    /// The file must not be modified or truncated by any process while mapped.
    #[allow(unsafe_code)]
    pub unsafe fn map(file: &File) -> io::Result<Self> {
        // SAFETY: the caller guarantees that the backing file remains immutable.
        unsafe { Mmap::map(file).map(Self) }
    }

    /// Borrows the mapped file contents.
    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    /// Borrows raw `[rows, cols]` weights starting at an absolute byte offset.
    ///
    /// Fails for invalid dimensions, overflow or a range beyond the file.
    pub fn matrix(&self, offset: usize, dims: [usize; 2], dtype: DType) -> Result<Matrix<'_>> {
        let len = dtype.byte_len(dims)?;
        let end = offset.checked_add(len).ok_or(Error::Overflow)?;
        let bytes = self
            .0
            .get(offset..end)
            .ok_or(Error::Format("weight range outside file"))?;
        Matrix::from_bytes(bytes, dims, dtype)
    }

    /// Parses the whole mapping with [`crate::Gguf::parse`].
    pub fn gguf(&self) -> Result<crate::Gguf<'_>> {
        crate::Gguf::parse(self.as_bytes())
    }
}
