use crate::error::{check_len, product, zeros};
use crate::nn::Activation;
use crate::{Error, Linear, Result, ops::sigmoid};
use core::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Gru,
    Lstm,
}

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
    // Gate order [reset, update, new], with reset applied after the recurrent projection.
    pub fn gru(input: impl Into<Linear<'a>>, recurrent: impl Into<Linear<'a>>) -> Result<Self> {
        Self::new(input.into(), recurrent.into(), Cell::Gru)
    }

    // Gate order [input, forget, candidate, output]. State is [hidden, cell].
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

    pub fn input_size(&self) -> usize {
        self.input.input_size()
    }

    pub fn hidden_size(&self) -> usize {
        self.recurrent.input_size()
    }

    pub fn state(&self) -> &[f32] {
        &self.buffer[..self.state_len]
    }

    pub fn state_mut(&mut self) -> &mut [f32] {
        &mut self.buffer[..self.state_len]
    }

    pub fn hidden(&self) -> &[f32] {
        &self.buffer[..self.hidden_size()]
    }

    pub fn reset(&mut self) {
        self.state_mut().fill(0.0);
    }

    pub fn step(&mut self, input: &[f32]) -> Result<&[f32]> {
        check_len(input.len(), self.input_size())?;
        let n = self.hidden_size();
        let (state, tmp) = self.buffer.split_at_mut(self.state_len);
        let (h, cell) = state.split_at_mut(n);
        let (x, r) = tmp.split_at_mut(self.input.output_size());
        self.input.forward_one(input, x)?;
        self.recurrent.forward_one(h, r)?;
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

    pub fn forward(&mut self, input: &[f32], out: &mut [f32]) -> Result<()> {
        let width = self.input_size();
        let n = self.hidden_size();
        if !input.len().is_multiple_of(width) {
            return Err(Error::Shape);
        }
        check_len(out.len(), product(input.len() / width, n)?)?;
        for (frame, result) in input.chunks_exact(width).zip(out.chunks_exact_mut(n)) {
            result.copy_from_slice(self.step(frame)?);
        }
        Ok(())
    }
}
