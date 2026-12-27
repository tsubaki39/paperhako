use crate::error::{check_len, product, zeros};
use crate::{DType, Error, Result, Tensor, ThreadPool, kernels, ops};
use core::fmt;
use zerocopy::IntoBytes;

#[derive(Clone, Copy, Debug, Default)]
pub enum AttentionMask<'a> {
    #[default]
    None,
    Causal,
    Additive(Tensor<'a>),
}

// Token-major layout: [tokens, heads, head_dim]. Adjacent query heads
// share a KV head when query_heads > kv_heads.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl Attention {
    pub fn new(query_heads: usize, kv_heads: usize, head_dim: usize) -> Result<Self> {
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

    pub fn with_scale(mut self, scale: f32) -> Result<Self> {
        if !scale.is_finite() {
            return Err(Error::Invalid("attention scale must be finite"));
        }
        self.scale = scale;
        Ok(self)
    }

    pub fn query_heads(self) -> usize {
        self.query_heads
    }

    pub fn kv_heads(self) -> usize {
        self.kv_heads
    }

    pub fn head_dim(self) -> usize {
        self.head_dim
    }

    pub fn scale(self) -> f32 {
        self.scale
    }

    pub fn query_width(self) -> usize {
        self.query_heads * self.head_dim
    }

    pub fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn cache(self, capacity: usize) -> Result<KvCache> {
        self.cache_with_dtype(capacity, DType::F32)
    }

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

    pub fn forward(
        self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        mask: AttentionMask<'_>,
        out: &mut [f32],
        scores: &mut [f32],
    ) -> Result<()> {
        let q_width = self.query_width();
        let kv_width = self.kv_width();
        check_len(out.len(), query.len())?;
        check_len(values.len(), keys.len())?;
        if !query.len().is_multiple_of(q_width)
            || keys.is_empty()
            || !keys.len().is_multiple_of(kv_width)
        {
            return Err(Error::Shape);
        }
        let nq = query.len() / q_width;
        let nk = keys.len() / kv_width;
        if scores.len() < nk {
            return Err(Error::Length {
                expected: nk,
                actual: scores.len(),
            });
        }
        let biases = match mask {
            AttentionMask::Causal if nq > nk => return Err(Error::Shape),
            AttentionMask::Additive(tensor) => {
                Some(tensor.broadcast_to([self.query_heads, nq, nk])?)
            }
            _ => None,
        };
        for (i, (q, y)) in query
            .chunks_exact(q_width)
            .zip(out.chunks_exact_mut(q_width))
            .enumerate()
        {
            let visible = match mask {
                AttentionMask::Causal => nk - nq + i + 1,
                _ => nk,
            };
            let prefix = visible * kv_width;
            let context = Context {
                keys: &keys[..prefix],
                values: &values[..prefix],
                scores: &mut scores[..visible],
                bias: biases.map(|t| (t, i, nq)),
            };
            self.attend(q, context, y);
        }
        Ok(())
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
            for (score, k) in ctx.scores.iter_mut().zip(ctx.keys.chunks_exact(width)) {
                *score = kernels::dot(q, &k[start..start + dim]) * self.scale;
            }
            if let Some((bias, index, count)) = ctx.bias {
                let (row, stride) = bias.row(head * count + index);
                for (i, s) in ctx.scores.iter_mut().enumerate() {
                    *s += row[i * stride];
                }
            }
            ops::softmax_row(ctx.scores);
            y.fill(0.0);
            for (&weight, v) in ctx.scores.iter().zip(ctx.values.chunks_exact(width)) {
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
    pub fn attention(&self) -> Attention {
        self.attention
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn storage_bytes(&self) -> usize {
        size_of_val(self.storage.as_slice())
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.next = 0;
        self.position = 0;
    }

    // Discard the newest entries. Evicted entries stay evicted, so position
    // can remain nonzero even after removing everything still in the ring.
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

    pub fn attend(&mut self, query: &[f32], out: &mut [f32]) -> Result<()> {
        self.check_query(query, out)?;
        let slots = self.storage.len() - self.capacity;
        let (kv, scores) = self.storage.split_at_mut(slots);
        self.attention
            .attend_cached(kv, self.dtype, 0, query, out, &mut scores[..self.len]);
        Ok(())
    }

    pub fn scratch_len(&self, pool: &ThreadPool) -> Result<usize> {
        product(
            self.capacity,
            self.attention.query_heads.min(pool.num_threads()),
        )
    }

    // Each worker reuses one row of scores. The caller can share the same
    // scratch across layers and limit concurrency by supplying fewer rows.
    pub fn attend_with_pool(
        &self,
        query: &[f32],
        out: &mut [f32],
        scores: &mut [f32],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.check_query(query, out)?;
        if scores.len() < self.len {
            return Err(Error::Length {
                expected: self.len,
                actual: scores.len(),
            });
        }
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RopeLayout {
    Interleaved,
    SplitHalf,
}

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

    pub fn layout(&self) -> RopeLayout {
        self.layout
    }

    pub fn head_dim(&self) -> usize {
        self.frequencies.len() * 2
    }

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
