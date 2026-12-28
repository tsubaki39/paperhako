use crate::error::{check_len, check_min_len, product, zeros};
use crate::{DType, Error, Result, Tensor, ThreadPool, kernels, ops};
use core::fmt;
use zerocopy::IntoBytes;

/// Visibility of key positions when computing attention.
#[derive(Clone, Copy, Debug, Default)]
pub enum AttentionMask<'a> {
    /// All queries see all keys.
    #[default]
    None,
    /// Align the final query with the final key. Each query sees its own
    /// position and all earlier positions.
    Causal,
    /// Add a bias broadcastable to `[query_heads, queries, keys]` before
    /// softmax. Use `f32::NEG_INFINITY` to exclude a key and its value,
    /// even if the score overflows or the value is non-finite.
    Additive(Tensor<'a>),
}

/// Scaled dot-product attention on token-major `[tokens, heads, head_dim]` data.
///
/// Use [`Self::new`] for multi-head attention and [`Self::grouped`] to share
/// keys and values across query heads. For incremental decoding, create
/// a [`KvCache`] with [`Self::cache`].
///
/// ```
/// use paperhako::nn::{Attention, AttentionMask};
///
/// let attention = Attention::new(1, 2)?;
/// // Equal scores give equal weight to every visible token.
/// let out = attention.forward(
///     &[0.; 4], &[0.; 4], &[2., 4., 6., 8.], AttentionMask::Causal,
/// )?;
/// assert_eq!(out, [2., 4., 4., 6.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Attention {
    /// Creates one key/value head per query head with scale `1 / sqrt(head_dim)`.
    ///
    /// Both arguments must be positive and their product must fit in `usize`.
    pub fn new(heads: usize, head_dim: usize) -> Result<Self> {
        Self::grouped(heads, heads, head_dim)
    }

    /// Creates grouped-query attention with scale `1 / sqrt(head_dim)`.
    ///
    /// Each consecutive group of `query_heads / kv_heads` query heads
    /// shares one key/value head. Set `kv_heads` to one for multi-query attention.
    ///
    /// # Errors
    ///
    /// All dimensions must be positive, `kv_heads` must divide `query_heads`,
    /// and the query width must fit in `usize`.
    pub fn grouped(query_heads: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
        if kv_heads == 0
            || query_heads == 0
            || head_dim == 0
            || !query_heads.is_multiple_of(kv_heads)
        {
            return Err(Error::Shape);
        }
        product(query_heads, head_dim)?;
        Ok(Self {
            query_heads,
            kv_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
        })
    }

    /// Replaces the score multiplier, rejecting non-finite values.
    pub fn with_scale(mut self, scale: f32) -> Result<Self> {
        if !scale.is_finite() {
            return Err(Error::Invalid("attention scale must be finite"));
        }
        self.scale = scale;
        Ok(self)
    }

    /// Number of query heads per token.
    pub fn query_heads(self) -> usize {
        self.query_heads
    }

    /// Number of key/value heads per token.
    pub fn kv_heads(self) -> usize {
        self.kv_heads
    }

    /// Number of values per head.
    pub fn head_dim(self) -> usize {
        self.head_dim
    }

    /// Multiplier applied to each query-key dot product before masking.
    pub fn scale(self) -> f32 {
        self.scale
    }

    /// Number of query or output values per token.
    pub fn query_width(self) -> usize {
        self.query_heads * self.head_dim
    }

    /// Number of key values per token, also the width of one value row.
    pub fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Allocates an empty `f32` cache for a positive number of tokens.
    pub fn cache(self, capacity: usize) -> Result<KvCache> {
        self.cache_with_dtype(capacity, DType::F32)
    }

    /// Required bytes for keys, values and a reusable row of `f32` scores.
    ///
    /// Fails for a zero capacity, a quantized dtype or size overflow.
    pub fn cache_bytes(self, capacity: usize, dtype: DType) -> Result<usize> {
        if capacity == 0 {
            return Err(Error::Shape);
        }
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(Error::Invalid("KV cache requires F32, F16 or BF16"));
        }
        // A key and a value occupy two or four bytes each. Each position
        // also has one reusable f32 score shared by all query heads.
        let bytes = product(self.kv_width(), 2 * dtype.block_bytes())?
            .checked_add(size_of::<f32>())
            .ok_or(Error::Overflow)?;
        product(capacity, bytes)
    }

    /// Allocates an empty sliding window of `F32`, `F16` or `BF16` entries.
    ///
    /// Fails if [`Self::cache_bytes`] rejects the parameters or allocation fails.
    pub fn cache_with_dtype(self, capacity: usize, dtype: DType) -> Result<KvCache> {
        let bytes = self.cache_bytes(capacity, dtype)?;
        Ok(KvCache {
            attention: self,
            dtype,
            capacity,
            len: 0,
            next: 0,
            position: 0,
            storage: zeros(bytes / size_of::<f32>())?,
        })
    }

    /// Computes attention, allocating scores and a result shaped like `query`.
    ///
    /// An empty query returns an empty output. Additive masks are still
    /// checked for broadcast compatibility with a single query row.
    ///
    /// # Errors
    ///
    /// Query rows must have [`Self::query_width`] elements. Keys and values
    /// must have the same positive number of rows of width [`Self::kv_width`].
    /// A causal mask requires at least as many keys as queries. An additive
    /// mask must broadcast to the score shape. Allocation can fail.
    pub fn forward(
        self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: AttentionMask<'_>,
    ) -> Result<Vec<f32>> {
        let mask = self.validate(query, keys, values, mask)?;
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = zeros(query.len())?;
        let mut scores = zeros(keys.len() / self.kv_width())?;
        self.compute(query, keys, values, mask, &mut out, &mut scores);
        Ok(out)
    }

    /// Computes [`Self::forward`] with reusable buffers.
    ///
    /// In addition to the input and mask checks, `out` must match the
    /// query length and `scores` must hold at least one `f32` per key token.
    pub fn forward_into(
        self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: AttentionMask<'_>,
        out: &mut [f32],
        scores: &mut [f32],
    ) -> Result<()> {
        check_len(out.len(), query.len())?;
        let mask = self.validate(query, keys, values, mask)?;
        let nk = keys.len() / self.kv_width();
        check_min_len(scores.len(), nk)?;
        self.compute(query, keys, values, mask, out, &mut scores[..nk]);
        Ok(())
    }

    // Validate and expand the mask before allocating or writing any output.
    fn validate<'m>(
        self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: AttentionMask<'m>,
    ) -> Result<AttentionMask<'m>> {
        let q_width = self.query_width();
        let kv_width = self.kv_width();
        check_len(values.len(), keys.len())?;
        if !query.len().is_multiple_of(q_width)
            || keys.is_empty()
            || !keys.len().is_multiple_of(kv_width)
        {
            return Err(Error::Shape);
        }
        let nq = query.len() / q_width;
        let nk = keys.len() / kv_width;
        match mask {
            AttentionMask::Causal if nq > nk => Err(Error::Shape),
            AttentionMask::Additive(t) => Ok(AttentionMask::Additive(t.broadcast_to([
                self.query_heads,
                nq.max(1),
                nk,
            ])?)),
            _ => Ok(mask),
        }
    }

    fn compute(
        self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: AttentionMask<'_>,
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let queries = query.chunks_exact(self.query_width());
        let nq = queries.len();
        let nk = scores.len();
        for (i, (q, y)) in queries
            .zip(out.chunks_exact_mut(self.query_width()))
            .enumerate()
        {
            let (visible, bias) = match mask {
                AttentionMask::Causal => (nk - nq + i + 1, None),
                AttentionMask::Additive(t) => (nk, Some((t, i, nq))),
                AttentionMask::None => (nk, None),
            };
            let prefix = visible * self.kv_width();
            let context = Context {
                keys: &keys[..prefix],
                values: &values[..prefix],
                scores: &mut scores[..visible],
                bias,
            };
            self.attend(q, context, y);
        }
    }

    fn attend(self, query: &[f32], ctx: Context<'_>, out: &mut [f32]) {
        let width = self.kv_width();
        let dim = self.head_dim;
        let group = self.query_heads / self.kv_heads;
        for (head, (q, y)) in query
            .chunks_exact(dim)
            .zip(out.chunks_exact_mut(dim))
            .enumerate()
        {
            let start = head / group * dim;
            let bias = ctx
                .bias
                .map(|(t, index, count)| t.row(head * count + index));
            let scaled_dot = |k: &[f32]| kernels::dot(q, &k[start..start + dim]) * self.scale;
            let pairs = ctx.scores.iter_mut().zip(ctx.keys.chunks_exact(width));
            if let Some((row, stride)) = bias {
                for (i, (score, k)) in pairs.enumerate() {
                    let b = row[i * stride];
                    *score = if b == f32::NEG_INFINITY {
                        b
                    } else {
                        scaled_dot(k) + b
                    };
                }
            } else {
                for (score, k) in pairs {
                    *score = scaled_dot(k);
                }
            }
            ops::softmax_row(ctx.scores);
            y.fill(0.0);
            let values = ctx.scores.iter().zip(ctx.values.chunks_exact(width));
            for (i, (&weight, v)) in values.enumerate() {
                // Multiplying a masked non-finite value by zero would produce NaN.
                if weight == 0.0
                    && bias.is_some_and(|(row, stride)| row[i * stride] == f32::NEG_INFINITY)
                {
                    continue;
                }
                for (dst, x) in y.iter_mut().zip(&v[start..start + dim]) {
                    *dst += weight * x;
                }
            }
        }
    }

    fn attend_cached(
        self,
        kv: &[f32],
        dtype: DType,
        first_head: usize,
        query: &[f32],
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let group = self.query_heads / self.kv_heads;
        let dim = self.head_dim;
        // Keys and values each span half the buffer, measured here in
        // elements of the cache dtype. Each head occupies its full capacity.
        let half_len = size_of_val(kv) / (2 * dtype.block_bytes());
        let stride = half_len / self.kv_heads;
        let count = scores.len() * dim;
        // After wraparound both matrices have the same row permutation.
        // Every slot in the active prefix is visible, so no reordering is needed.
        for (head, (q, y)) in query
            .chunks_exact(dim)
            .zip(out.chunks_exact_mut(dim))
            .enumerate()
        {
            let pos = ((first_head + head) / group) * stride;
            let val = pos + half_len;
            if dtype == DType::F32 {
                kernels::gemv(q, &kv[pos..pos + count], scores);
            } else {
                let keys = &kv.as_bytes()[2 * pos..2 * (pos + count)];
                kernels::half_gemv(dtype, q, keys, scores);
            }
            for score in &mut *scores {
                *score *= self.scale;
            }
            ops::softmax_row(scores);
            if dtype == DType::F32 {
                kernels::weighted_f32(scores, &kv[val..val + count], y);
            } else {
                let values = &kv.as_bytes()[2 * val..2 * (val + count)];
                kernels::weighted_half(dtype, scores, values, y);
            }
        }
    }
}

struct Context<'a> {
    keys: &'a [f32],
    values: &'a [f32],
    scores: &'a mut [f32],
    bias: Option<(Tensor<'a>, usize, usize)>,
}

/// A fixed-capacity ring of keys and values for a single sequence.
///
/// Once full, each push evicts the oldest token. [`Self::position`] tracks
/// the next absolute token index, even after eviction. Use it when applying
/// [`Rope`] to queries and keys **before** pushing the new token.
///
/// ```
/// use paperhako::nn::{Attention, Rope, RopeLayout};
///
/// let mut cache = Attention::grouped(2, 1, 2)?.cache(32)?;
/// let rope = Rope::new(2, 10_000., RopeLayout::Interleaved)?;
/// let mut query = [1., 0., 0., 1.];
/// let mut key = [0., 1.];
/// let mut out = [0.; 4];
/// rope.apply(cache.position(), &mut query)?;
/// rope.apply(cache.position(), &mut key)?;
/// cache.step(&query, &key, &[3., 4.], &mut out)?;
/// assert_eq!(out, [3., 4., 3., 4.]);
/// assert_eq!(cache.position(), 1);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct KvCache {
    attention: Attention,
    dtype: DType,
    capacity: usize,
    len: usize,
    next: usize,
    position: u64,
    storage: Vec<f32>,
}

impl fmt::Debug for KvCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvCache")
            .field("attention", &self.attention)
            .field("dtype", &self.dtype)
            .field("capacity", &self.capacity)
            .field("len", &self.len)
            .field("position", &self.position)
            .finish_non_exhaustive()
    }
}

impl KvCache {
    /// Attention configuration used by this cache.
    pub fn attention(&self) -> Attention {
        self.attention
    }

    /// Storage format of keys and values.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Maximum number of retained tokens.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Number of tokens currently visible to a query.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the cache contains no tokens.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Absolute index of the next token, including previously evicted tokens.
    pub fn position(&self) -> u64 {
        self.position
    }

    /// Bytes reserved for keys, values and the internal score buffer.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.storage.as_slice())
    }

    /// Starts a new sequence at position zero, keeping the allocation.
    pub fn reset(&mut self) {
        self.len = 0;
        self.next = 0;
        self.position = 0;
    }

    /// Discards the newest `count` tokens and moves the position back by `count`.
    ///
    /// Fails if `count` exceeds [`Self::len`]. Evicted tokens stay evicted,
    /// so rewinding to an empty cache can leave a nonzero position.
    pub fn rewind(&mut self, count: usize) -> Result<()> {
        if count > self.len {
            return Err(Error::Invalid("cannot rewind past the retained KV cache"));
        }
        if count == 0 {
            return Ok(());
        }
        let keep = self.len - count;
        if keep != 0 && self.len == self.capacity && self.next != 0 {
            // Only a wrapped ring needs realignment. In the usual case
            // (trying a suffix on a shared prefix), rewind is constant time.
            let row = self.attention.head_dim * self.dtype.block_bytes();
            let slots = self.storage.len() - self.capacity;
            let kv = self.storage[..slots].as_mut_bytes();
            for head in kv.chunks_exact_mut(self.capacity * row) {
                head.rotate_left(self.next * row);
            }
        }
        self.position -= count as u64;
        self.next = keep;
        self.len = keep;
        Ok(())
    }

    /// Appends one token, evicting the oldest entry if full.
    ///
    /// Fails if either slice differs from [`Attention::kv_width`] or if the
    /// next absolute position would overflow.
    pub fn push(&mut self, key: &[f32], value: &[f32]) -> Result<()> {
        let width = self.attention.kv_width();
        check_len(key.len(), width)?;
        check_len(value.len(), width)?;
        let position = self.position.checked_add(1).ok_or(Error::Overflow)?;
        // Cache each head contiguously so attention can use one matrix-vector
        // product per query head. The two matrices share one aligned allocation.
        let dim = self.attention.head_dim;
        let stride = self.capacity * dim;
        let start = self.next * dim;
        let slots = self.storage.len() - self.capacity;
        let kv = &mut self.storage[..slots];
        for (head, (k, v)) in key
            .chunks_exact(dim)
            .zip(value.chunks_exact(dim))
            .enumerate()
        {
            let pos = head * stride + start;
            let val = pos + self.capacity * width;
            if self.dtype == DType::F32 {
                kv[pos..pos + dim].copy_from_slice(k);
                kv[val..val + dim].copy_from_slice(v);
            } else {
                let packed = kv.as_mut_bytes();
                crate::quant::encode_half(self.dtype, k, &mut packed[2 * pos..2 * (pos + dim)]);
                crate::quant::encode_half(self.dtype, v, &mut packed[2 * val..2 * (val + dim)]);
            }
        }
        self.next = (self.next + 1) % self.capacity;
        self.len = self.capacity.min(self.len + 1);
        self.position = position;
        Ok(())
    }

    fn check_query(&self, query: &[f32], out: &[f32]) -> Result<()> {
        if self.is_empty() {
            return Err(Error::Invalid("empty KV cache"));
        }
        check_len(query.len(), self.attention.query_width())?;
        check_len(out.len(), query.len())
    }

    /// Attends to all retained tokens without advancing the cache.
    ///
    /// Requires a nonempty cache and exactly [`Attention::query_width`]
    /// values in both slices. Reuses the cache's internal score buffer.
    pub fn attend(&mut self, query: &[f32], out: &mut [f32]) -> Result<()> {
        self.check_query(query, out)?;
        let slots = self.storage.len() - self.capacity;
        let (kv, scores) = self.storage.split_at_mut(slots);
        self.attention
            .attend_cached(kv, self.dtype, 0, query, out, &mut scores[..self.len]);
        Ok(())
    }

    /// Number of `f32` scores for [`Self::attend_with_pool`] at full capacity
    /// and maximum parallelism. Returns an error on size overflow.
    pub fn scratch_len(&self, pool: &ThreadPool) -> Result<usize> {
        product(
            self.capacity,
            self.attention.query_heads.min(pool.num_threads()),
        )
    }

    /// Attends using an external score buffer, allowing shared access to the cache.
    ///
    /// The same checks as [`Self::attend`] apply. Each worker reuses one row
    /// of [`Self::len`] scores. At least one row is required. Fewer rows
    /// than [`Self::scratch_len`] allows can limit parallelism.
    pub fn attend_with_pool(
        &self,
        query: &[f32],
        out: &mut [f32],
        scores: &mut [f32],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.check_query(query, out)?;
        check_min_len(scores.len(), self.len)?;
        let kv = &self.storage[..self.storage.len() - self.capacity];
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        {
            use crate::schedule::Work;

            let heads = self.attention.query_heads;
            // Score and value products each touch every active element once.
            let macs = query.len().saturating_mul(self.len).saturating_mul(2);
            let parts = (scores.len() / self.len).min(heads);
            if let Some(schedule) = Work::new(pool, macs, parts).and_then(Work::schedule) {
                schedule.run(|team| self.attend_parallel(team, 0, query, out, scores));
                return Ok(());
            }
        }
        #[cfg(not(all(feature = "parallel", not(target_family = "wasm"))))]
        let _ = pool;
        self.attention
            .attend_cached(kv, self.dtype, 0, query, out, &mut scores[..self.len]);
        Ok(())
    }

    #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
    fn attend_parallel(
        &self,
        team: crate::schedule::Team<'_>,
        first: usize,
        query: &[f32],
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        if team.len() == 1 {
            let kv = &self.storage[..self.storage.len() - self.capacity];
            return self.attention.attend_cached(
                kv,
                self.dtype,
                first,
                query,
                out,
                &mut scores[..self.len],
            );
        }
        let width = team.split_point(query.len(), self.attention.head_dim);
        let (qa, qb) = query.split_at(width);
        let (ya, yb) = out.split_at_mut(width);
        let (sa, sb) = scores.split_at_mut(team.len() / 2 * self.len);
        let next = first + width / self.attention.head_dim;
        team.join(
            |t| self.attend_parallel(t, first, qa, ya, sa),
            |t| self.attend_parallel(t, next, qb, yb, sb),
        );
    }

    /// Appends one token, then attends over the window including that token.
    ///
    /// Checks all lengths and the position as in [`Self::push`] and
    /// [`Self::attend`] before changing the cache.
    pub fn step(
        &mut self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        check_len(query.len(), self.attention.query_width())?;
        check_len(out.len(), query.len())?;
        self.push(key, value)?;
        self.attend(query, out)
    }
}

/// Pairing of coordinates within each rotary embedding head.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RopeLayout {
    /// Pair adjacent elements `(2i, 2i + 1)`.
    Interleaved,
    /// Pair corresponding elements in the two halves `(i, i + head_dim / 2)`.
    SplitHalf,
}

/// Precomputed frequencies for rotary position embeddings.
///
/// See [`KvCache`] for an incremental decoding example.
pub struct Rope {
    frequencies: Vec<f64>,
    layout: RopeLayout,
}

impl fmt::Debug for Rope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Rope")
            .field("head_dim", &self.head_dim())
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl Rope {
    /// Precomputes the frequency `base^(-2i / head_dim)` for each pair.
    ///
    /// Requires a positive even head dimension and a positive finite base.
    /// Returns an error if the frequency table cannot be allocated.
    pub fn new(head_dim: usize, base: f32, layout: RopeLayout) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Error::Shape);
        }
        if !base.is_finite() || base <= 0.0 {
            return Err(Error::Invalid("RoPE base must be positive and finite"));
        }
        let mut frequencies = crate::error::filled(0.0, head_dim / 2)?;
        for (i, f) in frequencies.iter_mut().enumerate() {
            *f = (base as f64).powf(-(2.0 * i as f64) / head_dim as f64);
        }
        Ok(Self {
            frequencies,
            layout,
        })
    }

    /// Coordinate pairing within a head.
    pub fn layout(&self) -> RopeLayout {
        self.layout
    }

    /// Number of values rotated together in one head.
    pub fn head_dim(&self) -> usize {
        self.frequencies.len() * 2
    }

    /// Rotates all heads of one token at the same absolute position in place.
    ///
    /// The slice length must be a multiple of [`Self::head_dim`].
    pub fn apply(&self, position: u64, heads: &mut [f32]) -> Result<()> {
        let dim = self.head_dim();
        if !heads.len().is_multiple_of(dim) {
            return Err(Error::Shape);
        }
        for (pair, &freq) in self.frequencies.iter().enumerate() {
            let (sin, cos) = (position as f64 * freq).sin_cos();
            let (sin, cos) = (sin as f32, cos as f32);
            let (i, j) = match self.layout {
                RopeLayout::Interleaved => (pair * 2, pair * 2 + 1),
                RopeLayout::SplitHalf => (pair, pair + dim / 2),
            };
            for head in heads.chunks_exact_mut(dim) {
                let (x, y) = (head[i], head[j]);
                head[i] = x * cos - y * sin;
                head[j] = x * sin + y * cos;
            }
        }
        Ok(())
    }
}
