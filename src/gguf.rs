use crate::error::product;
use crate::{DType, Error, Linear, Matrix, Result, Shape, Tensor};
use core::fmt;
use core::iter::FusedIterator;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(&'a str),
    Array(Array<'a>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Clone, Copy, PartialEq)]
pub struct Array<'a> {
    kind: u32,
    len: usize,
    bytes: &'a [u8],
}

impl<'a> Array<'a> {
    pub fn len(self) -> usize {
        self.len
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }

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

#[derive(Clone, Copy)]
pub struct Weight<'a> {
    name: &'a str,
    shape: Shape,
    dtype: DType,
    offset: usize,
    data: &'a [u8],
}

impl<'a> Weight<'a> {
    pub fn name(self) -> &'a str {
        self.name
    }

    pub fn shape(self) -> Shape {
        self.shape
    }

    pub fn dtype(self) -> DType {
        self.dtype
    }

    pub fn as_bytes(self) -> &'a [u8] {
        self.data
    }

    pub fn as_matrix(self) -> Matrix<'a> {
        let cols = self.shape.row_len();
        // All row and byte lengths are validated by Gguf::parse.
        Matrix::from_bytes(
            self.data,
            self.dtype,
            self.shape.element_count() / cols,
            cols,
        )
        .unwrap_or_else(|_| unreachable!())
    }

    pub fn as_f32(self) -> Option<&'a [f32]> {
        self.as_matrix().as_f32()
    }

    pub fn as_tensor(self) -> Option<Tensor<'a>> {
        self.as_f32()
            .map(|values| Tensor::contiguous(values, self.shape))
    }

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
                let len = w.dtype.byte_len(1, w.shape.element_count())?;
                end = begin.checked_add(len).ok_or(Error::Overflow)?;
                w.data = bytes
                    .get(begin..end)
                    .ok_or(Error::Format("truncated tensor"))?;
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

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn metadata(&self) -> &[(&'a str, Value<'a>)] {
        &self.metadata
    }

    pub fn value(&self, key: &str) -> Option<Value<'a>> {
        self.metadata
            .binary_search_by(|(name, _)| name.cmp(&key))
            .ok()
            .map(|i| self.metadata[i].1)
    }

    pub fn weights(&self) -> &[Weight<'a>] {
        &self.weights
    }

    pub fn weight(&self, name: &str) -> Result<Weight<'a>> {
        let i = self
            .weights
            .binary_search_by(|w| w.name.cmp(name))
            .map_err(|_| Error::Invalid("weight not found"))?;
        Ok(self.weights[i])
    }

    pub fn matrix(&self, name: &str) -> Result<Matrix<'a>> {
        Ok(self.weight(name)?.as_matrix())
    }

    pub fn linear(&self, weight: &str) -> Result<Linear<'a>> {
        Ok(Linear::new(self.weight(weight)?))
    }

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
