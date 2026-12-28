//! Zero-copy access to little-endian GGUF v2 and v3 models.
//!
//! [`Gguf`] owns a searchable descriptor table. Metadata strings, array
//! contents and [`Weight`] data borrow the original bytes, so a layer may
//! outlive the descriptor table as long as the bytes are still available.
//!
//! ```no_run
//! use paperhako::{Gguf, Linear, Result};
//!
//! fn classifier(bytes: &[u8]) -> Result<Linear<'_>> {
//!     let model = Gguf::parse(bytes)?;
//!     model.linear_with_bias("fc.weight", "fc.bias")
//! }
//! # fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
//! let bytes = std::fs::read("model.gguf")?;
//! let layer = classifier(&bytes)?;
//! let logits = layer.forward(&vec![1.; layer.input_size()])?;
//! # Ok(())
//! # }
//! ```

use crate::error::product;
use crate::{DType, Error, Linear, Matrix, PackedMatrix, Result, Shape, Tensor, TensorBuf};
use core::fmt;
use core::iter::FusedIterator;
use core::ops::Range;

/// One typed metadata value. Strings and arrays borrow the model bytes.
///
/// Integer accessors accept any integer variant that fits the requested type.
/// Other kinds, negative values for unsigned types, and overflow return `None`.
///
/// ```
/// use paperhako::gguf::Value;
/// let width = Some(Value::U32(512));
/// assert_eq!(width.and_then(Value::as_usize), Some(512));
/// assert_eq!(Value::I64(-1).as_usize(), None);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value<'a> {
    /// Unsigned 8-bit integer.
    U8(u8),
    /// Signed 8-bit integer.
    I8(i8),
    /// Unsigned 16-bit integer.
    U16(u16),
    /// Signed 16-bit integer.
    I16(i16),
    /// Unsigned 32-bit integer.
    U32(u32),
    /// Signed 32-bit integer.
    I32(i32),
    /// Single-precision number.
    F32(f32),
    /// Boolean flag.
    Bool(bool),
    /// UTF-8 text.
    String(&'a str),
    /// Homogeneous array of scalar values.
    Array(Array<'a>),
    /// Unsigned 64-bit integer.
    U64(u64),
    /// Signed 64-bit integer.
    I64(i64),
    /// Double-precision number.
    F64(f64),
}

impl<'a> Value<'a> {
    fn integer(self) -> Option<i128> {
        Some(match self {
            Self::U8(n) => n.into(),
            Self::I8(n) => n.into(),
            Self::U16(n) => n.into(),
            Self::I16(n) => n.into(),
            Self::U32(n) => n.into(),
            Self::I32(n) => n.into(),
            Self::U64(n) => n.into(),
            Self::I64(n) => n.into(),
            _ => return None,
        })
    }

    /// Returns an integer that fits in `u32`.
    pub fn as_u32(self) -> Option<u32> {
        self.integer()?.try_into().ok()
    }

    /// Returns an integer that fits in `i32`.
    pub fn as_i32(self) -> Option<i32> {
        self.integer()?.try_into().ok()
    }

    /// Returns a nonnegative integer.
    pub fn as_u64(self) -> Option<u64> {
        self.integer()?.try_into().ok()
    }

    /// Returns an integer that fits in `i64`.
    pub fn as_i64(self) -> Option<i64> {
        self.integer()?.try_into().ok()
    }

    /// Returns an integer that fits in `usize` on the current target.
    pub fn as_usize(self) -> Option<usize> {
        self.integer()?.try_into().ok()
    }

    /// Returns a single-precision value without narrowing a double.
    pub fn as_f32(self) -> Option<f32> {
        match self {
            Self::F32(x) => Some(x),
            _ => None,
        }
    }

    /// Returns a single- or double-precision floating-point value as `f64`.
    pub fn as_f64(self) -> Option<f64> {
        match self {
            Self::F32(x) => Some(x.into()),
            Self::F64(x) => Some(x),
            _ => None,
        }
    }

    /// Returns the flag for a boolean value.
    pub fn as_bool(self) -> Option<bool> {
        match self {
            Self::Bool(flag) => Some(flag),
            _ => None,
        }
    }

    /// Borrows a string directly from the original model bytes.
    pub fn as_str(self) -> Option<&'a str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// Returns a borrowed array with lazy element decoding.
    pub fn as_array(self) -> Option<Array<'a>> {
        match self {
            Self::Array(array) => Some(array),
            _ => None,
        }
    }
}

/// A borrowed metadata array whose elements are decoded during iteration.
#[derive(Clone, Copy, PartialEq)]
pub struct Array<'a> {
    kind: u32,
    len: usize,
    bytes: &'a [u8],
}

impl<'a> Array<'a> {
    /// Number of elements in the array.
    pub fn len(self) -> usize {
        self.len
    }

    /// Whether the array contains no elements.
    pub fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Iterates over the array in file order without allocating.
    pub fn iter(&self) -> ArrayIter<'a> {
        ArrayIter(*self)
    }
}

impl fmt::Debug for Array<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("kind", &self.kind)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

/// An exact-size iterator over the values in an [`Array`].
#[derive(Clone, Debug)]
pub struct ArrayIter<'a>(Array<'a>);

impl<'a> Iterator for ArrayIter<'a> {
    type Item = Value<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let array = &mut self.0;
        if array.is_empty() {
            return None;
        }
        let mut reader = Reader(array.bytes);
        let value = reader.scalar(array.kind).expect("validated GGUF array");
        array.bytes = reader.0;
        array.len -= 1;
        Some(value)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.0.len, Some(self.0.len))
    }
}

impl ExactSizeIterator for ArrayIter<'_> {}
impl FusedIterator for ArrayIter<'_> {}

impl<'a> IntoIterator for Array<'a> {
    type Item = Value<'a>;
    type IntoIter = ArrayIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &Array<'a> {
    type Item = Value<'a>;
    type IntoIter = ArrayIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A named, validated tensor in a GGUF file.
///
/// Shapes use row-major order, reversing the dimensions stored in the file.
#[derive(Clone, Copy)]
pub struct Weight<'a> {
    name: &'a str,
    shape: Shape,
    dtype: DType,
    offset: usize,
    data: &'a [u8],
}

impl<'a> Weight<'a> {
    /// Tensor name as stored in the model.
    pub fn name(self) -> &'a str {
        self.name
    }

    /// Logical dimensions with the contiguous axis last.
    pub fn shape(self) -> Shape {
        self.shape
    }

    /// Storage format of the tensor data.
    pub fn dtype(self) -> DType {
        self.dtype
    }

    /// Encoded tensor payload, excluding file alignment padding.
    pub fn as_bytes(self) -> &'a [u8] {
        self.data
    }

    /// Range of the encoded payload in the slice passed to [`Gguf::parse`].
    ///
    /// Excludes alignment padding. Store this range and the matrix dimensions
    /// and format alongside owned bytes to recreate a view later.
    ///
    /// ```no_run
    /// use paperhako::{Gguf, Matrix};
    /// # fn example(bytes: std::sync::Arc<[u8]>) -> paperhako::Result<()> {
    /// let (range, dims, dtype) = {
    ///     let model = Gguf::parse(&bytes)?;
    ///     let w = model.weight("fc.weight")?;
    ///     (w.byte_range(), w.as_matrix().dims(), w.dtype())
    /// };
    /// let matrix = Matrix::from_bytes(&bytes[range], dims, dtype)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn byte_range(self) -> Range<usize> {
        self.offset..self.offset + self.data.len()
    }

    /// Copies the encoded bytes once into an owned [`PackedMatrix`].
    ///
    /// Uses the same flattened dimensions as [`Self::as_matrix`]. Quantized
    /// blocks are preserved exactly. Returns an error if allocation fails.
    pub fn to_packed(self) -> Result<PackedMatrix> {
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(self.data.len())
            .map_err(|_| Error::Allocation)?;
        bytes.extend_from_slice(self.data);
        PackedMatrix::from_bytes(bytes, self.matrix_dims(), self.dtype)
    }

    fn matrix_dims(self) -> [usize; 2] {
        let cols = self.shape.row_len();
        [self.shape.element_count() / cols, cols]
    }

    /// Borrows a matrix by flattening all axes except the last into rows.
    ///
    /// A vector becomes a single row and a scalar becomes a `[1, 1]` matrix.
    pub fn as_matrix(self) -> Matrix<'a> {
        // All row and byte lengths are validated by Gguf::parse.
        Matrix::from_bytes(self.data, self.matrix_dims(), self.dtype)
            .expect("GGUF parsing validated the shape and encoded length")
    }

    /// Borrows native `f32` data when the format and alignment permit it.
    pub fn as_f32(self) -> Option<&'a [f32]> {
        self.as_matrix().as_f32()
    }

    /// Borrows the original shape if [`Self::as_f32`] succeeds.
    pub fn as_tensor(self) -> Option<Tensor<'a>> {
        self.as_f32()
            .map(|values| Tensor::contiguous(values, self.shape))
    }

    /// Decodes any supported weight format into a new tensor of the original shape.
    pub fn decode(self) -> Result<TensorBuf> {
        let mut out = TensorBuf::zeros(self.shape)?;
        self.copy_to(out.as_mut_slice())?;
        Ok(out)
    }

    /// Decodes values into a slice matching the logical element count.
    pub fn copy_to(self, out: &mut [f32]) -> Result<()> {
        self.as_matrix().copy_to(out)
    }
}

impl<'a> From<Weight<'a>> for Matrix<'a> {
    fn from(weight: Weight<'a>) -> Self {
        weight.as_matrix()
    }
}

impl<'a> From<Weight<'a>> for Linear<'a> {
    fn from(weight: Weight<'a>) -> Self {
        Self::new(weight)
    }
}

impl fmt::Debug for Weight<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Weight")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
    }
}

/// Parsed model metadata and weights, indexed by name.
///
/// Loading allocates descriptors but keeps tensor payloads in the original
/// byte slice. Even unaligned data can be used directly for inference.
pub struct Gguf<'a> {
    version: u32,
    alignment: usize,
    metadata: Vec<(&'a str, Value<'a>)>,
    weights: Vec<Weight<'a>>,
}

impl fmt::Debug for Gguf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gguf")
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("metadata_len", &self.metadata.len())
            .field("weights_len", &self.weights.len())
            .finish_non_exhaustive()
    }
}

impl<'a> Gguf<'a> {
    /// Validates a complete little-endian GGUF v2 or v3 byte slice.
    ///
    /// # Errors
    ///
    /// Rejects unsupported versions, metadata and tensor formats, malformed
    /// descriptors, duplicate names, incomplete blocks, overlapping ranges
    /// and truncated data. Also reports size overflow and allocation failure.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut reader = Reader(bytes);
        if reader.take(4)? != b"GGUF" {
            return Err(Error::Format("expected GGUF magic"));
        }
        let version = reader.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(Error::Format("unsupported GGUF version"));
        }
        let n = reader.len()?;
        let pairs = reader.len()?;
        // Bound counts by the shortest possible descriptor. Do not reserve
        // storage proportional to an unchecked count from a model file.
        if n > reader.0.len() / 24 || pairs > reader.0.len() / 13 {
            return Err(Error::Format("invalid GGUF counts"));
        }
        let mut metadata = Vec::new();
        let mut alignment = 32;
        for _ in 0..pairs {
            let key = reader.name()?;
            let kind = reader.u32()?;
            let value = if kind == 9 {
                Value::Array(reader.array()?)
            } else {
                reader.scalar(kind)?
            };
            if key == "general.alignment" {
                let Value::U32(size) = value else {
                    return Err(Error::Format("invalid alignment type"));
                };
                if !size.is_power_of_two() {
                    return Err(Error::Format("invalid alignment"));
                }
                alignment = size as usize;
            }
            metadata.try_reserve(1).map_err(|_| Error::Allocation)?;
            metadata.push((key, value));
        }
        sort_by_key(&mut metadata, |(k, _)| *k);
        if metadata.windows(2).any(|p| p[0].0 == p[1].0) {
            return Err(Error::Format("duplicate metadata key"));
        }

        let mut weights = Vec::new();
        for _ in 0..n {
            let name = reader.name()?;
            let rank = reader.u32()? as usize;
            if rank > Shape::MAX_RANK {
                return Err(Error::Format("invalid tensor rank"));
            }
            let mut dims = [1; Shape::MAX_RANK];
            // GGUF stores the contiguous axis first. Tensor uses row-major order.
            for dim in dims[..rank].iter_mut().rev() {
                *dim = reader.len()?;
            }
            let shape = Shape::new(&dims[..rank])?;
            let dtype = DType::try_from(reader.u32()?)?;
            if !shape.row_len().is_multiple_of(dtype.block_len()) {
                return Err(Error::Format("partial GGUF quantization block"));
            }
            let offset = reader.len()?;
            if !offset.is_multiple_of(alignment) {
                return Err(Error::Format("misaligned tensor offset"));
            }
            weights.try_reserve(1).map_err(|_| Error::Allocation)?;
            weights.push(Weight {
                name,
                shape,
                dtype,
                offset,
                data: &[],
            });
        }
        if !weights.is_empty() {
            let header = bytes.len() - reader.0.len();
            let start = header
                .checked_next_multiple_of(alignment)
                .ok_or(Error::Overflow)?;
            let mut end = start;
            sort_by_key(&mut weights, |w| w.offset);
            for w in &mut weights {
                let begin = start.checked_add(w.offset).ok_or(Error::Overflow)?;
                if begin < end {
                    return Err(Error::Format("overlapping tensors"));
                }
                let len = w.dtype.byte_len([1, w.shape.element_count()])?;
                end = begin.checked_add(len).ok_or(Error::Overflow)?;
                w.data = bytes
                    .get(begin..end)
                    .ok_or(Error::Format("truncated tensor"))?;
                // GGUF offsets are relative to the tensor data section.
                // Expose the validated range relative to the entire input.
                w.offset = begin;
            }
            sort_by_key(&mut weights, |w| w.name);
            if weights.windows(2).any(|p| p[0].name == p[1].name) {
                return Err(Error::Format("duplicate tensor name"));
            }
        }
        Ok(Self {
            version,
            alignment,
            metadata,
            weights,
        })
    }

    /// GGUF version from the header.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Alignment of tensor offsets in bytes, defaulting to 32.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Metadata entries sorted by key.
    pub fn metadata(&self) -> &[(&'a str, Value<'a>)] {
        &self.metadata
    }

    /// Looks up a metadata key, returning `None` if absent.
    pub fn value(&self, key: &str) -> Option<Value<'a>> {
        self.metadata
            .binary_search_by(|(name, _)| name.cmp(&key))
            .ok()
            .map(|i| self.metadata[i].1)
    }

    /// Tensor descriptors sorted by name.
    pub fn weights(&self) -> &[Weight<'a>] {
        &self.weights
    }

    /// Looks up an optional weight without allocating on a miss.
    pub fn get_weight(&self, name: &str) -> Option<Weight<'a>> {
        self.weights
            .binary_search_by(|w| w.name.cmp(name))
            .ok()
            .map(|i| self.weights[i])
    }

    /// Looks up a required tensor or returns [`Error::MissingWeight`] with its name.
    pub fn weight(&self, name: &str) -> Result<Weight<'a>> {
        self.get_weight(name)
            .ok_or_else(|| Error::MissingWeight(name.to_owned()))
    }

    /// Looks up a required weight as a [flattened matrix](Weight::as_matrix).
    pub fn matrix(&self, name: &str) -> Result<Matrix<'a>> {
        Ok(self.weight(name)?.as_matrix())
    }

    /// Borrows the named weight as a projection without a bias.
    pub fn linear(&self, weight: &str) -> Result<Linear<'a>> {
        Ok(Linear::new(self.weight(weight)?))
    }

    /// Borrows a projection and bias by their exact tensor names.
    ///
    /// Both must exist. The bias must satisfy [`Linear::with_bias_matrix`].
    pub fn linear_with_bias(&self, weight: &str, bias: &str) -> Result<Linear<'a>> {
        self.linear(weight)?.with_bias_matrix(self.weight(bias)?)
    }
}

#[cfg(not(target_family = "wasm"))]
fn sort_by_key<T, K: Ord>(items: &mut [T], key: impl Fn(&T) -> K) {
    items.sort_unstable_by_key(key);
}

// Three monomorphizations of the general-purpose sort dominate the WASM
// reader's code size. Heapsort needs no extra storage and bounds worst-case
// work for untrusted tensor tables. Offset tables are usually already sorted.
#[cfg(target_family = "wasm")]
fn sort_by_key<T, K: Ord>(items: &mut [T], key: impl Fn(&T) -> K) {
    if items.is_sorted_by_key(&key) {
        return;
    }
    let sift = |heap: &mut [T], mut root: usize| {
        while root < heap.len() / 2 {
            let mut child = 2 * root + 1;
            if child + 1 < heap.len() && key(&heap[child]) < key(&heap[child + 1]) {
                child += 1;
            }
            if key(&heap[root]) >= key(&heap[child]) {
                break;
            }
            heap.swap(root, child);
            root = child;
        }
    };
    for root in (0..items.len() / 2).rev() {
        sift(items, root);
    }
    for end in (1..items.len()).rev() {
        items.swap(0, end);
        sift(&mut items[..end], 0);
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (head, rest) = self
            .0
            .split_at_checked(n)
            .ok_or(Error::Format("truncated GGUF header"))?;
        self.0 = rest;
        Ok(head)
    }

    fn read<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read()?))
    }

    fn len(&mut self) -> Result<usize> {
        let n = i64::from_le_bytes(self.read()?);
        usize::try_from(n).map_err(|_| Error::Overflow)
    }

    fn string(&mut self) -> Result<&'a str> {
        let len = self.len()?;
        core::str::from_utf8(self.take(len)?).map_err(|_| Error::Format("invalid UTF-8"))
    }

    fn name(&mut self) -> Result<&'a str> {
        let name = self.string()?;
        if name.contains('\0') {
            return Err(Error::Format("embedded NUL in name"));
        }
        Ok(name)
    }

    fn scalar(&mut self, kind: u32) -> Result<Value<'a>> {
        Ok(match kind {
            0 => Value::U8(self.read::<1>()?[0]),
            1 => Value::I8(i8::from_le_bytes(self.read()?)),
            2 => Value::U16(u16::from_le_bytes(self.read()?)),
            3 => Value::I16(i16::from_le_bytes(self.read()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.read()?)),
            6 => Value::F32(f32::from_le_bytes(self.read()?)),
            7 => Value::Bool(self.read::<1>()?[0] != 0),
            8 => Value::String(self.string()?),
            10 => Value::U64(u64::from_le_bytes(self.read()?)),
            11 => Value::I64(i64::from_le_bytes(self.read()?)),
            12 => Value::F64(f64::from_le_bytes(self.read()?)),
            _ => return Err(Error::Format("unsupported metadata type")),
        })
    }

    fn array(&mut self) -> Result<Array<'a>> {
        let kind = self.u32()?;
        let len = self.len()?;
        let bytes = match kind {
            8 => {
                if len > self.0.len() / 8 {
                    return Err(Error::Format("truncated string array"));
                }
                let start = self.0;
                for _ in 0..len {
                    self.string()?;
                }
                &start[..start.len() - self.0.len()]
            }
            _ => {
                let width = match kind {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    10..=12 => 8,
                    _ => return Err(Error::Format("unsupported array type")),
                };
                self.take(product(len, width)?)?
            }
        };
        Ok(Array { kind, len, bytes })
    }
}
