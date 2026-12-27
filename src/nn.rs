use crate::error::check_len;
use crate::{Error, Result, kernels, ops::sigmoid};
use core::fmt;

pub use crate::attention::{Attention, AttentionMask, KvCache, Rope, RopeLayout};
pub use crate::conv::{CausalConv1d, Conv, Conv1d, Conv2d, Pool2d, Window};
pub use crate::linear::{Linear, QuantMode};
pub use crate::recurrent::Recurrent;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Activation {
    #[default]
    Identity,
    Relu,
    LeakyRelu(f32),
    Sigmoid,
    Tanh,
    Silu,
    Gelu,
}

impl Activation {
    #[inline]
    pub fn eval(self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Relu => x.max(0.0),
            Self::LeakyRelu(alpha) => {
                if x < 0.0 {
                    x * alpha
                } else {
                    x
                }
            }
            Self::Sigmoid => sigmoid(x),
            Self::Tanh => x.tanh(),
            Self::Silu => x * sigmoid(x),
            Self::Gelu => 0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()),
        }
    }

    pub fn apply(self, data: &mut [f32]) {
        if self != Self::Identity {
            for x in data {
                *x = self.eval(*x);
            }
        }
    }

    pub fn forward(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(output.len(), input.len())?;
        for (&x, y) in input.iter().zip(output) {
            *y = self.eval(x);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct Norm<'a> {
    weight: &'a [f32],
    bias: Option<&'a [f32]>,
    epsilon: f32,
    center: bool,
}

impl fmt::Debug for Norm<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Norm")
            .field("width", &self.width())
            .field("has_bias", &self.bias.is_some())
            .field("epsilon", &self.epsilon)
            .field("center", &self.center)
            .finish()
    }
}

impl<'a> Norm<'a> {
    pub fn layer(weight: &'a [f32], epsilon: f32) -> Result<Self> {
        if weight.is_empty() {
            return Err(Error::Shape);
        }
        if !(epsilon > 0.0 && epsilon.is_finite()) {
            return Err(Error::Invalid("epsilon must be positive and finite"));
        }
        Ok(Self {
            weight,
            bias: None,
            epsilon,
            center: true,
        })
    }

    pub fn rms(weight: &'a [f32], epsilon: f32) -> Result<Self> {
        let mut norm = Self::layer(weight, epsilon)?;
        norm.center = false;
        Ok(norm)
    }

    pub fn with_bias(mut self, bias: &'a [f32]) -> Result<Self> {
        check_len(bias.len(), self.width())?;
        self.bias = Some(bias);
        Ok(self)
    }

    pub fn width(self) -> usize {
        self.weight.len()
    }

    pub fn apply(self, data: &mut [f32]) -> Result<()> {
        if !data.len().is_multiple_of(self.width()) {
            return Err(Error::Shape);
        }
        let inv = 1.0 / self.width() as f32;
        for row in data.chunks_exact_mut(self.width()) {
            if self.center {
                // The midpoint of adjacent f32 values need not fit in f32.
                // Keep it and the centered differences at higher precision.
                let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / row.len() as f64;
                self.normalize_wide(row, mean);
            } else {
                let variance = kernels::dot(row, row) * inv + self.epsilon;
                if variance.is_finite() {
                    let scale = variance.sqrt().recip();
                    for (x, w) in row.iter_mut().zip(self.weight) {
                        *x = *x * scale * w;
                    }
                } else {
                    // Squaring finite activations can overflow a single-precision dot.
                    self.normalize_wide(row, 0.0);
                }
            }
            if let Some(bias) = self.bias {
                for (x, b) in row.iter_mut().zip(bias) {
                    *x += b;
                }
            }
        }
        Ok(())
    }

    fn normalize_wide(self, row: &mut [f32], mean: f64) {
        let sum = row
            .iter()
            .map(|&v| {
                let delta = f64::from(v) - mean;
                delta * delta
            })
            .sum::<f64>();
        let scale = (sum / row.len() as f64 + f64::from(self.epsilon))
            .sqrt()
            .recip();
        for (v, &weight) in row.iter_mut().zip(self.weight) {
            *v = ((f64::from(*v) - mean) * scale) as f32 * weight;
        }
    }

    pub fn forward(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(output.len(), input.len())?;
        if !input.len().is_multiple_of(self.width()) {
            return Err(Error::Shape);
        }
        output.copy_from_slice(input);
        self.apply(output)
    }
}
