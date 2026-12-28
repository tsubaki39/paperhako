//! Neural network layers for batched and streaming inference.
//!
//! [`Linear`], [`Activation`] and [`Norm`] operate on flat slices.
//! [`Conv1d`], [`Conv2d`] and [`Pool2d`] take channels-last tensor views.
//! For token-by-token inference use [`KvCache::step`] or [`Recurrent::step`].
//! [`CausalConv1dState`] and [`RecurrentState`] keep history and scratch
//! buffers independently of their weights.
//!
//! `forward` allocates its result. Use `forward_into` with reusable buffers
//! or `apply` for operations that support in-place updates.

use crate::error::{check_len, zeros};
use crate::matrix::Storage;
use crate::{Error, Matrix, Result, kernels, ops::sigmoid};
use core::fmt;

pub use crate::attention::{Attention, AttentionMask, KvCache, Rope, RopeLayout};
pub use crate::conv::{CausalConv1d, CausalConv1dState, Conv, Conv1d, Conv2d, Pool2d, Window};
pub use crate::linear::{Linear, QuantMode};
pub use crate::recurrent::{Recurrent, RecurrentState};

/// Pointwise activation, also usable with [`Linear::with_activation`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Activation {
    /// Leave the input unchanged.
    #[default]
    Identity,
    /// Rectified linear unit, `max(x, 0)`.
    Relu,
    /// Rectifier with the given slope for negative inputs.
    LeakyRelu(f32),
    /// Logistic sigmoid.
    Sigmoid,
    /// Hyperbolic tangent.
    Tanh,
    /// Sigmoid linear unit, `x * sigmoid(x)`.
    Silu,
    /// Gaussian error linear unit using the tanh approximation.
    Gelu,
}

impl Activation {
    /// Evaluates the activation on a single value.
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

    /// Replaces every element in place.
    pub fn apply(self, data: &mut [f32]) {
        if self != Self::Identity {
            for x in data {
                *x = self.eval(*x);
            }
        }
    }

    /// Returns the activated values in a new vector.
    pub fn forward(self, input: &[f32]) -> Result<Vec<f32>> {
        let mut out = zeros(input.len())?;
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    /// Writes activated values to an output of exactly the same length.
    pub fn forward_into(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(output.len(), input.len())?;
        for (&x, y) in input.iter().zip(output) {
            *y = self.eval(x);
        }
        Ok(())
    }
}

/// Layer normalization or RMS normalization across the innermost axis.
///
/// Each normalized row is multiplied by `weight`, then shifted by an
/// optional bias. Both parameters have one value per feature.
/// Use [`Self::layer_matrix`], [`Self::rms_matrix`] and [`Self::with_bias_matrix`]
/// for floating-point vectors from a GGUF file.
///
/// ```
/// use paperhako::nn::Norm;
/// let norm = Norm::layer(&[1., 1.], 1e-5)?.with_bias(&[0., 2.])?;
/// let mut x = [1., 1., 3., 3.];
/// norm.apply(&mut x)?;
/// assert_eq!(x, [0., 2., 0., 2.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Clone, Copy)]
pub struct Norm<'a> {
    weight: Storage<'a>,
    bias: Option<Storage<'a>>,
    width: usize,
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
    /// Centers each row and divides by `sqrt(variance + epsilon)`.
    ///
    /// Requires nonempty weights and a finite positive epsilon.
    pub fn layer(weight: &'a [f32], epsilon: f32) -> Result<Self> {
        Self::layer_matrix(Matrix::new(weight, [weight.len(), 1])?, epsilon)
    }

    /// Layer normalization with a borrowed floating-point row or column vector.
    ///
    /// Accepts unaligned `F32`, `F16` and `BF16` weights, including a
    /// [`crate::gguf::Weight`]. Requires a finite positive epsilon.
    /// Weights are read directly during normalization without allocating.
    pub fn layer_matrix(weight: impl Into<Matrix<'a>>, epsilon: f32) -> Result<Self> {
        let weight = weight.into().float_column()?;
        if !(epsilon > 0.0 && epsilon.is_finite()) {
            return Err(Error::Invalid("epsilon must be positive and finite"));
        }
        Ok(Self {
            weight: weight.storage,
            width: weight.rows(),
            bias: None,
            epsilon,
            center: true,
        })
    }

    /// Divides each row by `sqrt(mean(x²) + epsilon)` without centering.
    ///
    /// Requires nonempty weights and a finite positive epsilon.
    pub fn rms(weight: &'a [f32], epsilon: f32) -> Result<Self> {
        Self::rms_matrix(Matrix::new(weight, [weight.len(), 1])?, epsilon)
    }

    /// RMS normalization with the same weight formats and checks as [`Self::layer_matrix`].
    pub fn rms_matrix(weight: impl Into<Matrix<'a>>, epsilon: f32) -> Result<Self> {
        let mut norm = Self::layer_matrix(weight, epsilon)?;
        norm.center = false;
        Ok(norm)
    }

    /// Sets the shift, requiring exactly one value per feature.
    pub fn with_bias(mut self, bias: &'a [f32]) -> Result<Self> {
        check_len(bias.len(), self.width())?;
        self.bias = Some(Storage::F32(bias));
        Ok(self)
    }

    /// Borrows a floating-point row or column vector with one shift per feature.
    ///
    /// The bias may use a different floating-point format from the weight.
    pub fn with_bias_matrix(mut self, bias: impl Into<Matrix<'a>>) -> Result<Self> {
        let bias = bias.into().float_column()?;
        check_len(bias.rows(), self.width())?;
        self.bias = Some(bias.storage);
        Ok(self)
    }

    /// Number of features per row.
    pub fn width(self) -> usize {
        self.width
    }

    /// Normalizes in place, failing if the last row is incomplete.
    pub fn apply(self, data: &mut [f32]) -> Result<()> {
        self.check_rows(data)?;
        self.normalize_rows(data);
        Ok(())
    }

    fn check_rows(self, data: &[f32]) -> Result<()> {
        (data.len() == self.width || data.len().is_multiple_of(self.width))
            .then_some(())
            .ok_or(Error::Shape)
    }

    fn normalize_rows(&self, data: &mut [f32]) {
        let inv = 1.0 / self.width as f32;
        // The public entry points have already checked that every row is complete.
        for row in data.chunks_mut(self.width) {
            if self.center {
                // The midpoint of adjacent f32 values need not fit in f32.
                // Keep it and the centered differences at higher precision.
                let mean = row.iter().map(|&x| f64::from(x)).sum::<f64>() / row.len() as f64;
                self.normalize_wide(row, mean);
            } else {
                let variance = kernels::dot(row, row) * inv + self.epsilon;
                if variance.is_finite() {
                    let scale = variance.sqrt().recip();
                    self.affine(row, |x| x * scale);
                } else {
                    // Squaring finite activations can overflow a single-precision dot.
                    self.normalize_wide(row, 0.0);
                }
            }
        }
    }

    fn normalize_wide(&self, row: &mut [f32], mean: f64) {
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
        self.affine(row, |x| ((f64::from(x) - mean) * scale) as f32);
    }

    #[inline]
    fn affine(&self, row: &mut [f32], normalize: impl Fn(f32) -> f32) {
        // Fuse the shift into the native f32 loop to avoid a second pass.
        if let (Storage::F32(weight), Some(Storage::F32(bias))) = (self.weight, self.bias) {
            for ((x, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
                *x = normalize(*x) * w + b;
            }
        } else {
            self.weight.zip_floats(row, |x, w| normalize(x) * w);
            if let Some(bias) = self.bias {
                bias.zip_floats(row, |x, b| x + b);
            }
        }
    }

    /// Normalizes complete rows into a new vector.
    pub fn forward(self, input: &[f32]) -> Result<Vec<f32>> {
        self.check_rows(input)?;
        let mut out = zeros(input.len())?;
        out.copy_from_slice(input);
        self.normalize_rows(&mut out);
        Ok(out)
    }

    /// Normalizes complete rows into an output of exactly the same length.
    pub fn forward_into(self, input: &[f32], output: &mut [f32]) -> Result<()> {
        check_len(output.len(), input.len())?;
        self.check_rows(input)?;
        output.copy_from_slice(input);
        self.normalize_rows(output);
        Ok(())
    }
}
