# paperhako

[![Crates.io](https://img.shields.io/crates/v/paperhako.svg)](https://crates.io/crates/paperhako)
[![Docs.rs](https://docs.rs/paperhako/badge.svg)](https://docs.rs/paperhako)
[![MSRV](https://img.shields.io/crates/msrv/paperhako.svg)](https://crates.io/crates/paperhako)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

Lightweight pure-Rust CPU and WebAssembly inference for small neural networks.

- `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K`, and `Q6_K` weights
- Linear, attention (MHA/GQA, KV cache, RoPE), Conv1d/Conv2d, pooling, GRU/LSTM, and normalization layers
- Static graph compiler with workspace reuse and zero-allocation inference
- Zero-copy GGUF v2/v3 loader
- SIMD kernels for x86-64 (AVX2/AVX-512), aarch64 (NEON), and wasm32 (SIMD128)

## Quick Start

```sh
cargo add paperhako
```

```rust
use paperhako::{Activation, DType, Graph, Linear, PackedMatrix, Result};

fn main() -> Result<()> {
    let weights = PackedMatrix::from_rows(&[[0.25; 64]; 64], DType::Q4_0)?;
    let layer = Linear::new(&weights).with_activation(Activation::Silu);

    let mut graph = Graph::new();
    let x = graph.input([64])?;
    let h = graph.linear(x, layer)?;
    let y = graph.add(x, h)?;

    let mut session = graph.compile(y)?.session()?;

    let input = [1.0; 64];
    let out = session.run_one(&input)?;
    println!("{out:?}");
    Ok(())
}
```

Or load weights from GGUF directly:

```rust
let model = paperhako::Gguf::parse(&bytes)?;
let layer = model.linear_with_bias("fc.weight", "fc.bias")?;
let out = layer.forward(&input)?;
```

## Features

- `simd` (default): architecture-specific SIMD kernels (pass `-Ctarget-feature=+simd128` for WASM)
- `parallel` (default): multi-threaded execution via `ThreadPool` on native targets
- `mmap`: memory-mapped weight files via `MappedWeights` on native targets

## Benchmarks

Measured on an Intel Core i5-11320H (4C/8T, Linux x86-64).

Single-thread `Linear::forward_into` (µs/call):

| M×K×N | F32 | F16 | BF16 | Q8_0 | Q4_0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1×512×512 | 12.01 | 9.21 | 8.37 | 7.32 | 7.00 |
| 1×1024×1024 | 75.64 | 37.33 | 38.22 | 30.61 | 24.90 |
| 8×512×512 | 106.29 | 41.49 | 40.05 | 46.83 | 51.48 |

Median speedup over [ggml](https://github.com/ggml-org/ggml) v1.3.0 across 8 shapes (native builds, OpenMP, no BLAS):

| Threads | M | F16 | BF16 | Q8_0 | Q4_0 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1.39× | 1.79× | 1.36× | 1.69× |
| 4 | 1 | 1.78× | 2.06× | 1.55× | 2.02× |
| 1 | 32 | 1.81× | 2.37× | 1.72× | 1.81× |
| 4 | 32 | 1.78× | 2.37× | 1.84× | 1.89× |

In Chrome WASM (`1×512×512`), SIMD128 speeds up `F16` by 5.66× (78.12 µs) and `Q4_0` by 8.75× (34.47 µs) over scalar.

```sh
cargo bench --bench inference
```

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option.
