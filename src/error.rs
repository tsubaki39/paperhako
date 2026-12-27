use core::fmt;

/// The result of a paperhako operation.
pub type Result<T> = core::result::Result<T, Error>;

/// Errors reported when constructing or running a model.
///
/// Lengths count elements of the slice being checked, so encoded buffers
/// use bytes and inference buffers use `f32` values.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    /// A dimension, rank, range or combination of shapes is invalid.
    Shape,
    /// A strided view was passed to an operation that requires contiguous data.
    NonContiguous,
    /// A slice must have exactly the requested length.
    Length {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A buffer is shorter than the required minimum.
    BufferTooSmall {
        /// Minimum usable length.
        required: usize,
        /// Supplied length.
        actual: usize,
    },
    /// A size, offset or position cannot be represented.
    Overflow,
    /// Reserving storage for a buffer failed.
    Allocation,
    /// The operating system could not start an inference worker.
    ThreadPoolBuild,
    /// An operation received an invalid parameter or state.
    Invalid(&'static str),
    /// The model data is malformed or uses an unsupported format.
    Format(&'static str),
    /// An unsupported GGUF tensor type ID was encountered.
    UnsupportedType(u32),
    /// A required GGUF tensor was absent. Carries the requested name.
    MissingWeight(String),
    /// A node belongs to a different graph.
    ForeignNode,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape => f.write_str("invalid or incompatible tensor shape"),
            Self::NonContiguous => f.write_str("operation requires contiguous data"),
            Self::Length { expected, actual } => {
                write!(f, "expected length {expected}, got {actual}")
            }
            Self::BufferTooSmall { required, actual } => {
                write!(f, "expected length at least {required}, got {actual}")
            }
            Self::Overflow => f.write_str("size or index overflow"),
            Self::Allocation => f.write_str("buffer allocation failed"),
            Self::ThreadPoolBuild => f.write_str("failed to create inference worker threads"),
            Self::Invalid(reason) => f.write_str(reason),
            Self::Format(reason) => write!(f, "invalid model data ({reason})"),
            Self::UnsupportedType(kind) => write!(f, "unsupported tensor type {kind}"),
            Self::MissingWeight(name) => write!(f, "GGUF weight {name:?} not found"),
            Self::ForeignNode => f.write_str("node belongs to a different graph"),
        }
    }
}

impl std::error::Error for Error {}

#[inline]
pub(crate) fn check_len(actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(Error::Length { expected, actual });
    }
    Ok(())
}

#[inline]
pub(crate) fn check_min_len(actual: usize, required: usize) -> Result<()> {
    if actual < required {
        return Err(Error::BufferTooSmall { required, actual });
    }
    Ok(())
}

/// Calculate a flat output length before allocating or advancing state.
pub(crate) fn output_len(len: usize, input_size: usize, output_size: usize) -> Result<usize> {
    if !len.is_multiple_of(input_size) {
        return Err(Error::Shape);
    }
    product(len / input_size, output_size)
}

#[inline]
pub(crate) fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

pub(crate) fn filled<T: Clone>(value: T, len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Allocation)?;
    data.resize(len, value);
    Ok(data)
}

pub(crate) fn zeros(len: usize) -> Result<Vec<f32>> {
    filled(0.0, len)
}
