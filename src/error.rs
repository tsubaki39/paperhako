use core::fmt;

pub type Result<T> = core::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Error {
    Shape,
    NonContiguous,
    Length { expected: usize, actual: usize },
    Overflow,
    Allocation,
    ThreadPoolBuild,
    Invalid(&'static str),
    Format(&'static str),
    UnsupportedType(u32),
    ForeignNode,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape => f.write_str("invalid or incompatible tensor shape"),
            Self::NonContiguous => f.write_str("operation requires contiguous data"),
            Self::Length { expected, actual } => {
                write!(f, "expected {expected} elements, got {actual}")
            }
            Self::Overflow => f.write_str("size or index overflow"),
            Self::Allocation => f.write_str("buffer allocation failed"),
            Self::ThreadPoolBuild => f.write_str("failed to create inference worker threads"),
            Self::Invalid(reason) => f.write_str(reason),
            Self::Format(reason) => write!(f, "invalid model data ({reason})"),
            Self::UnsupportedType(kind) => write!(f, "unsupported tensor type {kind}"),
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
