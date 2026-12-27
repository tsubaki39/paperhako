use crate::error::{check_len, output_len, product, zeros};
use crate::matrix::Storage;
use crate::nn::Activation;
#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
use crate::schedule::{Team, Work};
use crate::tensor::checked_range;
use crate::{DType, Error, Matrix, PackedMatrix, Result, Shape, ThreadPool, kernels};
use core::ops::RangeBounds;

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
const MAX_PANEL_ROWS: usize = 64;

/// How a [`Linear`] layer multiplies block-quantized weights.
///
/// Floating-point weights ignore this setting.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum QuantMode {
    /// Quantize each block of activations to 8 bits before multiplication.
    #[default]
    DynamicInt8,
    /// Keep activations in `f32` and decode weights during multiplication.
    WeightOnly,
}

/// A dense projection with optional bias and activation.
///
/// Each row computes `activation(input × weightsᵀ + bias)`. Weights have
/// shape `[output_size, input_size]`. Layers borrow their weights and can
/// be copied cheaply, including when used in a [`crate::Graph`].
///
/// ```
/// use paperhako::{Activation, Linear};
///
/// let layer = Linear::from_rows(&[[1., -1.], [0., 2.]])?
///     .with_bias(&[0.5, -1.])?
///     .with_activation(Activation::Relu);
/// assert_eq!(layer.forward(&[3., 1.])?, [2.5, 1.]);
///
/// // Two inputs, reusing a preallocated output.
/// let mut out = [0.; 4];
/// layer.forward_into(&[3., 1., 0., 2.], &mut out)?;
/// assert_eq!(out, [2.5, 1., 0., 3.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Linear<'a> {
    weights: Matrix<'a>,
    bias: Option<Matrix<'a>>,
    activation: Activation,
    quant_mode: QuantMode,
    pool: Option<&'a ThreadPool>,
}

impl<'a> Linear<'a> {
    /// Borrows weights with no bias, identity activation and no worker pool.
    ///
    /// Accepts a [`Matrix`], a `&PackedMatrix` or a [`crate::gguf::Weight`].
    /// Quantized weights use [`QuantMode::DynamicInt8`] by default.
    pub fn new(weights: impl Into<Matrix<'a>>) -> Self {
        Self::from(weights.into())
    }

    /// Borrows one nonempty row per output. At least one output is required.
    pub fn from_rows<const C: usize>(rows: &'a [[f32; C]]) -> Result<Self> {
        Ok(Self::new(Matrix::from_rows(rows)?))
    }

    /// Adds or replaces the bias, requiring one value per output.
    pub fn with_bias(mut self, bias: &'a [f32]) -> Result<Self> {
        self.bias = Some(Matrix::new(bias, [self.output_size(), 1])?);
        Ok(self)
    }

    /// Borrows a possibly encoded bias without decoding it up front.
    ///
    /// Accepts a floating-point row or column vector with one value per output.
    /// Other shapes and quantized biases are rejected.
    pub fn with_bias_matrix(mut self, bias: impl Into<Matrix<'a>>) -> Result<Self> {
        let bias = bias.into();
        if bias.dtype().is_quantized() || (bias.rows() != 1 && bias.cols() != 1) {
            return Err(Error::Shape);
        }
        let n = self.output_size();
        check_len(bias.rows() * bias.cols(), n)?;
        // Store a column so channel slicing always applies to weights and bias alike.
        self.bias = Some(match bias.storage {
            Storage::F32(v) => Matrix::new(v, [n, 1])?,
            Storage::Encoded(t, bytes) => Matrix::from_bytes(bytes, [n, 1], t)?,
        });
        Ok(self)
    }

    /// Selects the activation applied after the bias.
    #[must_use]
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Selects the activation precision for block-quantized weights.
    #[must_use]
    pub fn with_quant_mode(mut self, mode: QuantMode) -> Self {
        self.quant_mode = mode;
        self
    }

    /// Allows sufficiently large projections to use a shared worker pool.
    #[must_use]
    pub fn with_thread_pool(mut self, pool: &'a ThreadPool) -> Self {
        self.pool = Some(pool);
        self
    }

    /// Configured multiplication strategy for quantized weights.
    pub fn quant_mode(self) -> QuantMode {
        self.quant_mode
    }

    /// Worker pool associated with this layer, if any.
    pub fn thread_pool(self) -> Option<&'a ThreadPool> {
        self.pool
    }

    /// Borrowed weights with one row per output.
    pub fn weights(self) -> Matrix<'a> {
        self.weights
    }

    /// Bias as an `[output_size, 1]` column, if present.
    pub fn bias(self) -> Option<Matrix<'a>> {
        self.bias
    }

    /// Activation applied after each projection.
    pub fn activation(self) -> Activation {
        self.activation
    }

    /// Number of values in one input row.
    pub fn input_size(self) -> usize {
        self.weights.cols()
    }

    /// Number of values produced per input row.
    pub fn output_size(self) -> usize {
        self.weights.rows()
    }

    /// Replaces the last dimension with the output width.
    ///
    /// The input must have a last dimension equal to [`Self::input_size`].
    pub fn output_shape(self, input: Shape) -> Result<Shape> {
        if input.row_len() != self.input_size() {
            return Err(Error::Shape);
        }
        input.with_last(self.output_size())
    }

    /// Restricts weights and bias to a nonempty, in-bounds range of outputs.
    pub fn slice_outputs(self, range: impl RangeBounds<usize>) -> Result<Self> {
        let range = checked_range(range, self.output_size())?;
        let weights = self.weights.rows_in(range.clone());
        let bias = self.bias.map(|b| b.rows_in(range));
        Ok(Self {
            weights,
            bias,
            ..self
        })
    }

    /// Projects one or more consecutive rows into a new vector.
    ///
    /// # Errors
    ///
    /// Fails if the input contains an incomplete row or the output cannot
    /// be allocated. An empty batch produces an empty vector.
    pub fn forward(self, input: &[f32]) -> Result<Vec<f32>> {
        let len = output_len(input.len(), self.input_size(), self.output_size())?;
        let mut out = zeros(len)?;
        self.project_batch(input, &mut out);
        Ok(out)
    }

    /// Projects exactly one row into an existing output slice.
    ///
    /// Both lengths must match their respective layer widths. Using only
    /// this entry point lets small builds omit the batch kernels.
    pub fn forward_one_into(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(input.len(), self.input_size())?;
        check_len(output.len(), self.output_size())?;
        self.project::<false>(input, output);
        Ok(())
    }

    /// Projects consecutive rows into an existing buffer without allocating.
    ///
    /// # Errors
    ///
    /// Requires complete input rows and exactly `rows * output_size` output
    /// values. Both lengths are checked before writing.
    pub fn forward_into(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(
            output.len(),
            output_len(input.len(), self.input_size(), self.output_size())?,
        )?;
        self.project_batch(input, output);
        Ok(())
    }

    /// Runs independent projections of the same input, such as Q, K and V.
    ///
    /// # Errors
    ///
    /// All layers must have the same input width. The input and every
    /// destination are validated as in [`Self::forward_into`] before writing.
    pub fn forward_many_into<const N: usize>(
        input: &[f32],
        projections: [(Self, &mut [f32]); N],
    ) -> Result<()> {
        let Some(&(first, _)) = projections.first() else {
            return Ok(());
        };
        let k = first.input_size();
        if !input.len().is_multiple_of(k) {
            return Err(Error::Shape);
        }
        let rows = input.len() / k;
        for (layer, dst) in &projections {
            if layer.input_size() != k {
                return Err(Error::Shape);
            }
            check_len(dst.len(), product(rows, layer.output_size())?)?;
        }
        if rows == 0 {
            return Ok(());
        }
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        if N > 1
            && rows == 1
            && let Some(pool) = first.pool
            && projections
                .iter()
                .all(|(layer, _)| layer.pool.is_some_and(|p| core::ptr::eq(p, pool)))
        {
            let n = projections.iter().map(|(_, y)| y.len()).sum();
            if let Some(schedule) = first.parallel_work(n, true).and_then(Work::schedule) {
                let layers = projections.each_ref().map(|&(layer, _)| layer);
                let outputs = projections.map(|(_, y)| y);
                schedule.run(|team| Self::split_vectors(input, &layers, outputs, [0; N], team));
                return Ok(());
            }
        }
        for (layer, dst) in projections {
            layer.project_batch(input, dst);
        }
        Ok(())
    }

    // Share batched dispatch across forward_many_into arities on WASM. Leave
    // forward_one_into free to specialize for a known bias and quantization mode.
    #[cfg_attr(target_family = "wasm", inline(never))]
    fn project_batch(self, input: &[f32], output: &mut [f32]) {
        if !input.is_empty() {
            self.project::<true>(input, output);
        }
    }

    fn project<const BATCH: bool>(self, input: &[f32], output: &mut [f32]) {
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        {
            let single = !BATCH || input.len() == self.input_size();
            if let Some(schedule) = self
                .parallel_work(output.len(), single)
                .and_then(Work::schedule)
            {
                return schedule.run(|team| {
                    if single {
                        Self::split_vectors(input, &[self], [output], [0], team);
                    } else {
                        self.parallel_batch(input, output, team);
                    }
                });
            }
        }
        self.serial::<BATCH>(input, output);
    }

    fn serial<const BATCH: bool>(self, input: &[f32], output: &mut [f32]) {
        let k = self.input_size();
        let n = self.output_size();
        match self.weights.storage {
            Storage::F32(w) if !BATCH => kernels::gemv(input, w, output),
            Storage::F32(w) => {
                kernels::linear_f32(input, w, k, n, output);
            }
            Storage::Encoded(dtype, w)
                if dtype.is_quantized() && self.quant_mode == QuantMode::DynamicInt8 =>
            {
                kernels::quant_linear::<BATCH>(dtype, input, w, k, n, output)
            }
            Storage::Encoded(t, w) if !BATCH => kernels::encoded_gemv(t, input, w, output),
            Storage::Encoded(t, w) => kernels::linear_encoded(input, t, w, k, n, output),
        }
        self.finish(output);
    }

    pub(crate) fn finish(self, output: &mut [f32]) {
        if let Some(bias) = self.bias {
            for row in output.chunks_exact_mut(self.output_size()) {
                match bias.storage {
                    Storage::F32(data) => {
                        for (v, b) in row.iter_mut().zip(data) {
                            *v += b;
                        }
                    }
                    Storage::Encoded(DType::F32, bytes) => {
                        for (v, b) in row.iter_mut().zip(bytes.as_chunks::<4>().0) {
                            *v += f32::from_le_bytes(*b);
                        }
                    }
                    Storage::Encoded(t, bytes) => {
                        for (v, b) in row.iter_mut().zip(bytes.as_chunks::<2>().0) {
                            *v += if t == DType::F16 {
                                crate::quant::half(b)
                            } else {
                                crate::quant::bfloat(b)
                            };
                        }
                    }
                }
            }
        }
        self.activation.apply(output);
    }
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
impl<'a> Linear<'a> {
    pub(crate) fn parallel_work(self, outputs: usize, single: bool) -> Option<Work<'a>> {
        let pool = self.pool?;
        let parts = if single {
            // One four-output F16 group or two quantized pairs per task
            // suffice for GEMV, even when a full GEMM panel would not fit.
            outputs / 4
        } else {
            let n = self.output_size();
            (outputs / n).max(n / kernels::gemm::NR)
        };
        Work::new(pool, self.input_size().saturating_mul(outputs), parts)
    }

    fn split_vectors<const N: usize>(
        x: &[f32],
        layers: &[Self; N],
        mut outputs: [&mut [f32]; N],
        start: [usize; N],
        team: Team<'_>,
    ) {
        if team.len() == 1 {
            for (i, y) in outputs.into_iter().enumerate() {
                if !y.is_empty() {
                    layers[i]
                        .slice_outputs(start[i]..start[i] + y.len())
                        .unwrap()
                        .serial::<false>(x, y);
                }
            }
            return;
        }
        // Partition the concatenated channels without copying any data.
        // At most one projection straddles each split.
        let n = outputs.iter().map(|row| row.len()).sum();
        // GEMV only needs pairs of channels. A full GEMM panel can leave
        // one thread with nearly twice as many rows on narrow projections.
        let mut remaining = team.split_point(n, 2);
        let left = outputs.each_mut().map(|row| {
            let len = remaining.min(row.len());
            remaining -= len;
            row.split_off_mut(..len).unwrap()
        });
        let next = core::array::from_fn(|i| start[i] + left[i].len());
        team.join(
            |t| Self::split_vectors(x, layers, left, start, t),
            |t| Self::split_vectors(x, layers, outputs, next, t),
        );
    }

    fn parallel_batch(self, input: &[f32], output: &mut [f32], team: Team<'_>) {
        let tasks = team.len();
        let k = self.input_size();
        let n = self.output_size();
        use kernels::gemm::{ENCODED_MIN, MR, NR, TRANSPOSED_MIN};

        // A worker should use the same kernel and reduction order as
        // the unsplit batch, including the last incomplete group.
        let m = input.len() / k;
        let min_rows = match self.weights.storage {
            Storage::F32(_) => TRANSPOSED_MIN,
            #[cfg(target_endian = "little")]
            Storage::Encoded(DType::F32, _) => TRANSPOSED_MIN,
            Storage::Encoded(dtype, _)
                if dtype.is_quantized() && self.quant_mode == QuantMode::DynamicInt8 =>
            {
                MR
            }
            _ => ENCODED_MIN,
        };
        let (row_tasks, align) = if m >= min_rows {
            (tasks.min(m / min_rows), MR)
        } else {
            (tasks.min(m), 1)
        };
        // Short batches can have fewer complete row groups than workers.
        // Split columns instead of losing the batch kernel's weight reuse.
        let col_tasks = tasks.min(n / NR);
        let reuse = match self.weights.dtype() {
            DType::F16 | DType::BF16 => true,
            DType::Q4_0 | DType::Q8_0 => m < MR && self.quant_mode == QuantMode::DynamicInt8,
            _ => false,
        };
        if m <= MAX_PANEL_ROWS && (row_tasks < col_tasks || (reuse && col_tasks > 1)) {
            let mut rows: arrayvec::ArrayVec<_, MAX_PANEL_ROWS> =
                output.chunks_exact_mut(n).collect();
            return self.split_columns(input, &mut rows, team.take(col_tasks));
        }
        if row_tasks < 2 {
            return self.serial::<true>(input, output);
        }
        self.split_batch(input, output, team.take(row_tasks), align);
    }

    fn split_batch(self, x: &[f32], y: &mut [f32], team: Team<'_>, align: usize) {
        if team.len() == 1 {
            return self.serial::<true>(x, y);
        }
        let mid = team.split_point(x.len() / self.input_size(), align);
        let (a, b) = x.split_at(mid * self.input_size());
        let (u, v) = y.split_at_mut(mid * self.output_size());
        team.join(
            |t| self.split_batch(a, u, t, align),
            |t| self.split_batch(b, v, t, align),
        );
    }

    fn split_columns(self, x: &[f32], rows: &mut [&mut [f32]], team: Team<'_>) {
        if team.len() == 1 {
            return self.write_columns(x, rows);
        }
        let n = self.output_size();
        let mid = team.split_point(n, kernels::gemm::NR);
        let mut first: arrayvec::ArrayVec<_, MAX_PANEL_ROWS> = rows
            .iter_mut()
            .map(|row| row.split_off_mut(..mid).unwrap())
            .collect();
        let a = self.slice_outputs(..mid).unwrap();
        let b = self.slice_outputs(mid..).unwrap();
        team.join(
            |t| a.split_columns(x, &mut first, t),
            |t| b.split_columns(x, rows, t),
        );
    }

    #[inline(never)]
    fn write_columns(self, x: &[f32], rows: &mut [&mut [f32]]) {
        use kernels::gemm::NR;
        // Kernels write contiguous rows. Scatter one bounded tile at a time,
        // keeping only the final tile's right edge unaligned.
        let mut tile = [0.; 4096];
        let width = tile.len() / rows.len() / NR * NR;
        let n = self.output_size();
        for start in (0..n).step_by(width) {
            let len = width.min(n - start);
            let out = &mut tile[..rows.len() * len];
            self.slice_outputs(start..start + len)
                .unwrap()
                .serial::<true>(x, out);
            for (row, part) in rows.iter_mut().zip(out.chunks_exact(len)) {
                row[start..start + len].copy_from_slice(part);
            }
        }
    }
}

impl<'a> From<Matrix<'a>> for Linear<'a> {
    fn from(weights: Matrix<'a>) -> Self {
        Self {
            weights,
            bias: None,
            activation: Activation::Identity,
            quant_mode: QuantMode::default(),
            pool: None,
        }
    }
}

impl<'a> From<&'a PackedMatrix> for Linear<'a> {
    fn from(weights: &'a PackedMatrix) -> Self {
        Self::new(weights)
    }
}
