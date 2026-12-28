use crate::error::{check_len, output_len, product, zeros};
use crate::nn::Activation;
use crate::{Error, Linear, Result, ops::sigmoid};
use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Gru,
    Lstm,
}

impl Cell {
    fn layout(self) -> (usize, usize) {
        // Gate vectors per projection and persistent state vectors.
        match self {
            Self::Gru => (3, 1),
            Self::Lstm => (4, 2),
        }
    }

    fn check(self, input: Linear<'_>, recurrent: Linear<'_>) -> Result<()> {
        if input.activation() != Activation::Identity
            || recurrent.activation() != Activation::Identity
        {
            return Err(Error::Invalid(
                "gate projections must have identity activation",
            ));
        }
        let width = product(recurrent.input_size(), self.layout().0)?;
        check_len(input.output_size(), width)?;
        check_len(recurrent.output_size(), width)
    }
}

/// A single GRU or LSTM cell with persistent state for one sequence.
///
/// State starts at zero and carries over between calls. Use [`Self::reset`]
/// for independent sequences. Gate projections may include separate biases.
/// Use [`RecurrentState`] to store the state independently of the weights.
///
/// ```
/// use paperhako::{Matrix, nn::Recurrent};
///
/// let input = Matrix::from_rows(&[[0.], [0.], [1.]])?;
/// let recurrent = Matrix::from_rows(&[[0.], [0.], [0.]])?;
/// let mut cell = Recurrent::gru(input, recurrent)?;
/// let sequence = cell.forward(&[1., 2.])?;
/// cell.reset();
/// assert!((cell.step(&[1.])?[0] - sequence[0]).abs() < 1e-6);
/// assert!((cell.step(&[2.])?[0] - sequence[1]).abs() < 1e-6);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct Recurrent<'a> {
    input: Linear<'a>,
    recurrent: Linear<'a>,
    state: RecurrentState,
}

impl fmt::Debug for Recurrent<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Recurrent")
            .field("kind", &self.state.kind)
            .field("input_size", &self.input_size())
            .field("hidden_size", &self.hidden_size())
            .finish_non_exhaustive()
    }
}

impl<'a> Recurrent<'a> {
    /// Creates a GRU with gates in `[reset, update, new]` order.
    ///
    /// Reset is applied after the recurrent projection, including its bias.
    /// Both projections must use identity activation and have `3 * hidden_size`
    /// outputs, where `hidden_size` is the recurrent input width. Allocation
    /// of state and gate buffers can fail.
    pub fn gru(input: impl Into<Linear<'a>>, recurrent: impl Into<Linear<'a>>) -> Result<Self> {
        Self::new(input.into(), recurrent.into(), Cell::Gru)
    }

    /// Creates an LSTM with gates in `[input, forget, candidate, output]` order.
    ///
    /// Both projections must use identity activation and have `4 * hidden_size`
    /// outputs, where `hidden_size` is the recurrent input width. Allocation
    /// of state and gate buffers can fail.
    pub fn lstm(input: impl Into<Linear<'a>>, recurrent: impl Into<Linear<'a>>) -> Result<Self> {
        Self::new(input.into(), recurrent.into(), Cell::Lstm)
    }

    fn new(input: Linear<'a>, recurrent: Linear<'a>, kind: Cell) -> Result<Self> {
        Ok(Self {
            input,
            recurrent,
            state: RecurrentState::new(input, recurrent, kind)?,
        })
    }

    /// Input values per time step.
    pub fn input_size(&self) -> usize {
        self.state.input_size()
    }

    /// Hidden values produced per time step.
    pub fn hidden_size(&self) -> usize {
        self.state.hidden_size()
    }

    /// Full state, stored as `[hidden]` for GRU or `[hidden, cell]` for LSTM.
    pub fn state(&self) -> &[f32] {
        self.state.state()
    }

    /// Mutably borrows the full [state](Self::state), for example to restore it.
    pub fn state_mut(&mut self) -> &mut [f32] {
        self.state.state_mut()
    }

    /// Current hidden output.
    pub fn hidden(&self) -> &[f32] {
        self.state.hidden()
    }

    /// Mutably borrows the hidden output used by the next step.
    pub fn hidden_mut(&mut self) -> &mut [f32] {
        self.state.hidden_mut()
    }

    /// The cell state for an LSTM, or `None` for a GRU.
    pub fn cell(&self) -> Option<&[f32]> {
        self.state.cell()
    }

    /// Mutably borrows the LSTM cell state, returning `None` for a GRU.
    pub fn cell_mut(&mut self) -> Option<&mut [f32]> {
        self.state.cell_mut()
    }

    /// Zeros the state while retaining all buffers.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Advances one time step and borrows the new hidden output.
    ///
    /// Fails without changing state if the input length differs from
    /// [`Self::input_size`].
    pub fn step(&mut self, input: &[f32]) -> Result<&[f32]> {
        self.state.advance(self.input, self.recurrent, input)
    }

    /// Processes consecutive time steps and returns all hidden outputs in order.
    ///
    /// Incomplete frames or allocation failure leave state unchanged.
    pub fn forward(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        self.state.forward(self.input, self.recurrent, input)
    }

    /// Writes the hidden outputs into a reusable time-major buffer.
    ///
    /// Requires complete input frames and exactly `steps * hidden_size`
    /// output values. Lengths are checked before advancing the state.
    pub fn forward_into(&mut self, input: &[f32], out: &mut [f32]) -> Result<()> {
        self.state
            .forward_into(self.input, self.recurrent, input, out)
    }
}

/// GRU or LSTM state and reusable gate buffers without borrowed weights.
///
/// The two projections are borrowed only for the duration of each call.
/// Their dimensions and identity activations must match the configuration
/// used to construct the state. Each independent sequence needs its own state.
///
/// ```
/// use paperhako::{DType, PackedMatrix, nn::RecurrentState};
///
/// let x = PackedMatrix::from_rows(&[[0.], [0.], [1.]], DType::F16)?;
/// let h = PackedMatrix::from_rows(&[[0.]; 3], DType::F16)?;
/// let state = RecurrentState::gru(&x, &h)?;
/// let (x, h, mut state) = (x, h, state);
/// let first = state.step(&x, &h, &[1.])?[0];
/// state.reset();
/// assert!((state.forward(&x, &h, &[1., 2.])?[0] - first).abs() < 1e-6);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct RecurrentState {
    kind: Cell,
    input_size: usize,
    hidden_size: usize,
    state_len: usize,
    buffer: Vec<f32>,
}

impl fmt::Debug for RecurrentState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecurrentState")
            .field("kind", &self.kind)
            .field("input_size", &self.input_size)
            .field("hidden_size", &self.hidden_size)
            .finish_non_exhaustive()
    }
}

impl RecurrentState {
    /// Allocates zeroed GRU state using the gate layout and checks of [`Recurrent::gru`].
    pub fn gru<'a>(input: impl Into<Linear<'a>>, recurrent: impl Into<Linear<'a>>) -> Result<Self> {
        Self::new(input.into(), recurrent.into(), Cell::Gru)
    }

    /// Allocates zeroed LSTM state using the gate layout and checks of [`Recurrent::lstm`].
    pub fn lstm<'a>(
        input: impl Into<Linear<'a>>,
        recurrent: impl Into<Linear<'a>>,
    ) -> Result<Self> {
        Self::new(input.into(), recurrent.into(), Cell::Lstm)
    }

    fn new(input: Linear<'_>, recurrent: Linear<'_>, kind: Cell) -> Result<Self> {
        kind.check(input, recurrent)?;
        let hidden_size = recurrent.input_size();
        let (gates, states) = kind.layout();
        let buffer = zeros(product(2 * gates + states, hidden_size)?)?;
        Ok(Self {
            kind,
            input_size: input.input_size(),
            hidden_size,
            state_len: states * hidden_size,
            buffer,
        })
    }

    fn projections<'a>(
        &self,
        input: impl Into<Linear<'a>>,
        recurrent: impl Into<Linear<'a>>,
    ) -> Result<(Linear<'a>, Linear<'a>)> {
        let input = input.into();
        let recurrent = recurrent.into();
        check_len(input.input_size(), self.input_size)?;
        check_len(recurrent.input_size(), self.hidden_size)?;
        self.kind.check(input, recurrent)?;
        Ok((input, recurrent))
    }

    /// Input values per time step.
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    /// Hidden values produced per time step.
    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    /// Full state, stored as `[hidden]` for GRU or `[hidden, cell]` for LSTM.
    pub fn state(&self) -> &[f32] {
        &self.buffer[..self.state_len]
    }

    /// Mutably borrows the full [state](Self::state), for example to restore it.
    pub fn state_mut(&mut self) -> &mut [f32] {
        &mut self.buffer[..self.state_len]
    }

    /// Current hidden output.
    pub fn hidden(&self) -> &[f32] {
        &self.buffer[..self.hidden_size]
    }

    /// Mutably borrows the hidden output used by the next step.
    pub fn hidden_mut(&mut self) -> &mut [f32] {
        &mut self.buffer[..self.hidden_size]
    }

    /// The cell state for an LSTM, or `None` for a GRU.
    pub fn cell(&self) -> Option<&[f32]> {
        (self.kind == Cell::Lstm).then(|| &self.buffer[self.hidden_size..self.state_len])
    }

    /// Mutably borrows the LSTM cell state, returning `None` for a GRU.
    pub fn cell_mut(&mut self) -> Option<&mut [f32]> {
        (self.kind == Cell::Lstm).then(|| &mut self.buffer[self.hidden_size..self.state_len])
    }

    /// Zeros the state while retaining all buffers.
    pub fn reset(&mut self) {
        self.state_mut().fill(0.0);
    }

    /// Advances one step, borrowing the new hidden output from this state.
    ///
    /// Incompatible projections or an incomplete frame leave the state unchanged.
    pub fn step<'a>(
        &mut self,
        input_layer: impl Into<Linear<'a>>,
        recurrent_layer: impl Into<Linear<'a>>,
        input: &[f32],
    ) -> Result<&[f32]> {
        let (x, h) = self.projections(input_layer, recurrent_layer)?;
        self.advance(x, h, input)
    }

    fn advance(
        &mut self,
        input_layer: Linear<'_>,
        recurrent_layer: Linear<'_>,
        input: &[f32],
    ) -> Result<&[f32]> {
        check_len(input.len(), self.input_size)?;
        let n = self.hidden_size;
        let (state, tmp) = self.buffer.split_at_mut(self.state_len);
        let (h, cell) = state.split_at_mut(n);
        let (x, r) = tmp.split_at_mut(input_layer.output_size());
        input_layer.forward_one_into(input, x)?;
        recurrent_layer.forward_one_into(h, r)?;
        match self.kind {
            Cell::Gru => {
                for i in 0..n {
                    let reset = sigmoid(x[i] + r[i]);
                    let update = sigmoid(x[n + i] + r[n + i]);
                    let new = (x[2 * n + i] + reset * r[2 * n + i]).tanh();
                    h[i] = update * h[i] + (1.0 - update) * new;
                }
            }
            Cell::Lstm => {
                for i in 0..n {
                    let input = sigmoid(x[i] + r[i]);
                    let forget = sigmoid(x[n + i] + r[n + i]);
                    let candidate = (x[2 * n + i] + r[2 * n + i]).tanh();
                    let output = sigmoid(x[3 * n + i] + r[3 * n + i]);
                    cell[i] = forget * cell[i] + input * candidate;
                    h[i] = output * cell[i].tanh();
                }
            }
        }
        Ok(h)
    }

    /// Returns all hidden outputs in order, advancing through complete frames.
    ///
    /// Projection, length and allocation failures leave the state unchanged.
    pub fn forward<'a>(
        &mut self,
        input_layer: impl Into<Linear<'a>>,
        recurrent_layer: impl Into<Linear<'a>>,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let (x, h) = self.projections(input_layer, recurrent_layer)?;
        let mut out = zeros(output_len(input.len(), self.input_size, self.hidden_size)?)?;
        self.run(x, h, input, &mut out)?;
        Ok(out)
    }

    /// Writes all hidden outputs without allocating. Checks both projections,
    /// complete input frames and the exact output length before advancing.
    pub fn forward_into<'a>(
        &mut self,
        input_layer: impl Into<Linear<'a>>,
        recurrent_layer: impl Into<Linear<'a>>,
        input: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let (x, h) = self.projections(input_layer, recurrent_layer)?;
        check_len(
            out.len(),
            output_len(input.len(), self.input_size, self.hidden_size)?,
        )?;
        self.run(x, h, input, out)
    }

    fn run(&mut self, x: Linear<'_>, h: Linear<'_>, input: &[f32], out: &mut [f32]) -> Result<()> {
        for (frame, result) in input
            .chunks_exact(self.input_size)
            .zip(out.chunks_exact_mut(self.hidden_size))
        {
            result.copy_from_slice(self.advance(x, h, frame)?);
        }
        Ok(())
    }
}
