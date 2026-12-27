#![deny(unsafe_code, unreachable_pub, unnameable_types)]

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
pub use tensor::{Shape, Tensor};

pub use gguf::Gguf;
pub use graph::Graph;
pub use nn::Linear;

#[cfg(all(feature = "mmap", not(target_family = "wasm")))]
pub use mmap::MappedWeights;
