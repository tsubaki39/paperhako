//! Small neural network inference on CPUs and WebAssembly.
//!
//! Start with [`Linear`] for a single projection or [`Graph`] to compile
//! a fixed-shape model. Layers borrow their weights, and activations are
//! row-major `f32` values regardless of the weight format.
//!
//! # A single layer
//!
//! ```
//! use paperhako::{Activation, Linear};
//!
//! let layer = Linear::from_rows(&[[1., 2.], [-1., 0.]])?
//!     .with_bias(&[0., 1.])?
//!     .with_activation(Activation::Relu);
//! assert_eq!(layer.forward(&[2., 3.])?, [8., 0.]);
//! # Ok::<(), paperhako::Error>(())
//! ```
//!
//! # Repeated inference
//!
//! Pack weights once and create a [`Session`] to reuse the workspace.
//! Outputs borrow storage until the next run. See [`graph`] for multiple
//! outputs, caller-provided workspaces and observing intermediate values.
//!
//! ```
//! use paperhako::{DType, Graph, PackedMatrix};
//!
//! let weights = PackedMatrix::from_rows(&[[1., 0.], [0., -1.]], DType::F16)?;
//! let mut g = Graph::new();
//! let x = g.input([2])?;
//! let h = g.linear(x, &weights)?;
//! let y = g.add(x, h)?;
//! let mut session = g.compile(y)?.session()?;
//! assert_eq!(session.run_one(&[2., 3.])?, [4., 0.]);
//! assert_eq!(session.run_one(&[5., 1.])?, [10., 0.]);
//! # Ok::<(), paperhako::Error>(())
//! ```
//!
//! # Choosing an API
//!
//! - [`nn`] contains layers, including convolution, attention and recurrent cells.
//!   `forward` allocates the result. `forward_into` uses existing buffers.
//! - [`ops`] provides arithmetic on [`Tensor`] views. Allocating operations
//!   return a [`TensorBuf`], which owns the values and their [`Shape`].
//! - [`Matrix`] borrows raw or encoded weights. [`PackedMatrix`] owns them.
//!   [`Gguf`] indexes a model in memory without copying its tensor data.
//!
//! # Cargo features
//!
//! - `simd` (default) enables target-specific kernels. For WebAssembly,
//!   compile with `-Ctarget-feature=+simd128`. See [`backend()`].
//! - `parallel` (default) enables native workers for [`ThreadPool`].
//!   Layers run on the calling thread unless a pool is configured.
//! - `mmap` enables `MappedWeights` on native targets.

#![deny(unsafe_code, unreachable_pub, unnameable_types, missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

mod attention;
mod conv;
mod error;
#[cfg_attr(feature = "simd", allow(unsafe_code))]
mod kernels;
mod linear;
mod matrix;
#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
mod mmap;
mod quant;
mod recurrent;
mod schedule;
mod tensor;

pub mod gguf;
pub mod graph;
pub mod nn;
pub mod ops;

pub use error::{Error, Result};
pub use half::{bf16, f16};
pub use kernels::{Backend, backend};
pub use matrix::{Matrix, PackedMatrix};
pub use quant::DType;
pub use schedule::ThreadPool;
pub use tensor::{Shape, Tensor, TensorBuf};

pub use gguf::Gguf;
pub use graph::{Graph, Plan, Session};
pub use nn::{Activation, Linear};

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub use mmap::MappedWeights;
