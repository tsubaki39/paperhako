use crate::error::{check_len, output_len, product, zeros};
use crate::nn::Activation;
use crate::{Error, Linear, Result, ops::sigmoid};
use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Gru,
    Lstm,
}

/// A single GRU or LSTM cell with persistent state for one sequence.
///
/// State starts at zero and carries over between calls. Use [`Self::reset`]
/// for independent sequences. Gate projections may include separate biases.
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
    kind: Cell,
    state_len: usize,
    buffer: Vec<f32>,
}

impl fmt::Debug for Recurrent<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Recurrent")
            .field("kind", &self.kind)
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
        if input.activation() != Activation::Identity
            || recurrent.activation() != Activation::Identity
        {
            return Err(Error::Invalid(
                "gate projections must have identity activation",
            ));
        }
        let size = recurrent.input_size();
        let (gates, states) = match kind {
            Cell::Gru => (3, 1),
            Cell::Lstm => (4, 2),
        };
        let width = product(size, gates)?;
        check_len(input.output_size(), width)?;
        check_len(recurrent.output_size(), width)?;
        let buffer = zeros(product(2 * gates + states, size)?)?;
        Ok(Self {
            input,
            recurrent,
            kind,
            state_len: states * size,
            buffer,
        })
    }

    /// Input values per time step.
    pub fn input_size(&self) -> usize {
        self.input.input_size()
    }

    /// Hidden values produced per time step.
    pub fn hidden_size(&self) -> usize {
        self.recurrent.input_size()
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
        &self.buffer[..self.hidden_size()]
    }

    /// Mutably borrows the hidden output used by the next step.
    pub fn hidden_mut(&mut self) -> &mut [f32] {
        let n = self.hidden_size();
        &mut self.buffer[..n]
    }

    /// The cell state for an LSTM, or `None` for a GRU.
    pub fn cell(&self) -> Option<&[f32]> {
        (self.kind == Cell::Lstm).then(|| &self.state()[self.hidden_size()..])
    }

    /// Mutably borrows the LSTM cell state, returning `None` for a GRU.
    pub fn cell_mut(&mut self) -> Option<&mut [f32]> {
        let n = self.hidden_size();
        (self.kind == Cell::Lstm).then(|| &mut self.state_mut()[n..])
    }

    /// Zeros the state while retaining all buffers.
    pub fn reset(&mut self) {
        self.state_mut().fill(0.0);
    }

    /// Advances one time step and borrows the new hidden output.
    ///
    /// Fails without changing state if the input length differs from
    /// [`Self::input_size`].
    pub fn step(&mut self, input: &[f32]) -> Result<&[f32]> {
        check_len(input.len(), self.input_size())?;
        let n = self.hidden_size();
        let (state, tmp) = self.buffer.split_at_mut(self.state_len);
        let (h, cell) = state.split_at_mut(n);
        let (x, r) = tmp.split_at_mut(self.input.output_size());
        self.input.forward_one_into(input, x)?;
        self.recurrent.forward_one_into(h, r)?;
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

    /// Processes consecutive time steps and returns all hidden outputs in order.
    ///
    /// Incomplete frames or allocation failure leave state unchanged.
    pub fn forward(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let len = output_len(input.len(), self.input_size(), self.hidden_size())?;
        let mut out = zeros(len)?;
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    /// Writes the hidden outputs into a reusable time-major buffer.
    ///
    /// Requires complete input frames and exactly `steps * hidden_size`
    /// output values. Lengths are checked before advancing the state.
    pub fn forward_into(&mut self, input: &[f32], out: &mut [f32]) -> Result<()> {
        let width = self.input_size();
        let n = self.hidden_size();
        check_len(out.len(), output_len(input.len(), width, n)?)?;
        for (frame, result) in input.chunks_exact(width).zip(out.chunks_exact_mut(n)) {
            result.copy_from_slice(self.step(frame)?);
        }
        Ok(())
    }
}
