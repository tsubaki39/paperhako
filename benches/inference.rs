use paperhako::{
    DType, Gguf, Linear, Matrix, PackedMatrix, Result, Tensor, ThreadPool, backend,
    nn::{Attention, Conv2d, QuantMode, Window},
    ops,
};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn data(len: usize) -> Vec<f32> {
    let mut state = 1234u32;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / i32::MAX as f32
        })
        .collect()
}

fn time(name: &str, macs: usize, mut run: impl FnMut()) {
    let filter = std::env::var("PAPERHAKO_BENCH").unwrap_or_default();
    if !name.contains(&filter) {
        return;
    }
    for _ in 0..8 {
        run();
    }
    let mut count = 1;
    let mut samples = [0.; 9];
    for sample in &mut samples {
        loop {
            let start = Instant::now();
            for _ in 0..count {
                run();
            }
            let elapsed = start.elapsed();
            if elapsed >= Duration::from_millis(6) {
                *sample = elapsed.as_secs_f64() * 1e6 / count as f64;
                break;
            }
            count *= 2;
        }
    }
    samples.sort_by(f64::total_cmp);
    let us = samples[samples.len() / 2];
    print!("{name:<38} {us:>10.3} us");
    if macs != 0 {
        print!("   {:>7.2} GMAC/s", macs as f64 / us / 1000.);
    }
    println!();
}

fn wide() -> Result<()> {
    let (k, n) = (4096, 8192);
    let x = data(k);
    let mut out = vec![0.; n];
    for dtype in [DType::F32, DType::F16, DType::Q8_0, DType::Q4_0] {
        let row = PackedMatrix::new(&x, [1, k], dtype)?;
        let bytes = row.as_bytes().repeat(n);
        let layer = Linear::new(Matrix::from_bytes(&bytes, [n, k], dtype)?);
        time(&format!("wide {dtype:?} 1x{k}x{n}"), k * n, || {
            black_box(layer)
                .forward_one_into(black_box(&x), black_box(&mut out))
                .unwrap();
        });
    }
    Ok(())
}

// Stream through many layers at distinct addresses. Repeating a single
// projection can keep its entire weight matrix in cache.
fn streaming_weights() -> Result<()> {
    const BYTES: usize = 48 * 1024 * 1024;
    for (k, n) in [
        (96, 1536),
        (320, 601),
        (576, 2688),
        (896, 1536),
        (1632, 256),
        (3072, 320),
        (5191, 96),
    ] {
        let input = data(k);
        let w = data(k * n);
        let mut out = vec![0.; n];
        for dtype in [DType::F16, DType::BF16, DType::Q8_0, DType::Q4_0] {
            let weights = PackedMatrix::new(&w, [n, k], dtype)?;
            let size = weights.as_bytes().len();
            let count = (BYTES / size).max(1);
            let bytes = weights.as_bytes().repeat(count);
            let layers = bytes
                .chunks_exact(size)
                .map(|b| Matrix::from_bytes(b, [n, k], dtype).map(Linear::from))
                .collect::<Result<Vec<_>>>()?;
            let name = format!("stream {dtype:?} {count} layers 1x{k}x{n}");
            time(&name, count * k * n, || {
                for layer in &layers {
                    black_box(layer)
                        .forward_one_into(black_box(&input), black_box(&mut out))
                        .unwrap();
                }
            });
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let filter = std::env::var("PAPERHAKO_BENCH").unwrap_or_default();
    if filter == "parallel" {
        return parallel();
    }
    println!("paperhako {:?} / 1 thread", backend());
    if filter == "wide" {
        return wide();
    }
    if filter == "stream" {
        return streaming_weights();
    }
    let gguf = include_bytes!("../tests/data/k.gguf");
    time("GGUF parse 3 tensors", 0, || {
        black_box(Gguf::parse(black_box(gguf)).unwrap());
    });
    let model = Gguf::parse(gguf)?;
    time("GGUF linear lookup", 0, || {
        black_box(model.linear(black_box("q4_K")).unwrap());
    });
    for (m, k, n) in [
        (1, 32, 32),
        (1, 128, 128),
        (1, 96, 2048),
        (1, 2048, 96),
        (1, 512, 512),
        (1, 1024, 1024),
        (2, 512, 512),
        (3, 257, 127),
        (4, 512, 512),
        (5, 96, 1024),
        (8, 512, 512),
        (16, 256, 256),
        (64, 256, 256),
        (1024, 64, 128),
    ] {
        let input = data(m * k);
        let w = data(n * k);
        let mut output = vec![0.; m * n];
        for dtype in [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_K,
            DType::Q5_K,
            DType::Q6_K,
        ] {
            let packed = PackedMatrix::new(&w, [n, k], dtype)?;
            let layer = Linear::new(&packed);
            time(&format!("linear {dtype:?} {m}x{k}x{n}"), m * k * n, || {
                black_box(layer)
                    .forward_into(black_box(&input), black_box(&mut output))
                    .unwrap();
            });
            if dtype == DType::F32 && matches!((m, k), (1, 512) | (16, 256)) {
                let mut bytes = vec![0; packed.as_bytes().len() + 1];
                let offset = usize::from(bytes.as_ptr().cast::<f32>().is_aligned());
                let region = &mut bytes[offset..offset + packed.as_bytes().len()];
                region.copy_from_slice(packed.as_bytes());
                let layer = Linear::new(Matrix::from_bytes(region, [n, k], dtype)?);
                time(&format!("unaligned F32 {m}x{k}x{n}"), m * k * n, || {
                    black_box(layer)
                        .forward_into(black_box(&input), black_box(&mut output))
                        .unwrap();
                });
            }
            if !dtype.is_quantized() {
                continue;
            }
            let layer = layer.with_quant_mode(QuantMode::WeightOnly);
            time(
                &format!("weight-only {dtype:?} {m}x{k}x{n}"),
                m * k * n,
                || {
                    black_box(layer)
                        .forward_into(black_box(&input), black_box(&mut output))
                        .unwrap();
                },
            );
        }
        if m > 1 {
            let a = Tensor::new(&input, [m, k])?;
            let b = Tensor::new(&w, [k, n])?;
            time(&format!("matmul F32 {m}x{k}x{n}"), m * k * n, || {
                ops::matmul_into(black_box(a), black_box(b), black_box(&mut output)).unwrap();
            });
        }
    }

    let attn = Attention::grouped(4, 2, 64)?;
    let q = data(256);
    let k = data(128);
    let v = data(128);
    let mut out = [0.; 256];
    for capacity in [128, 2048] {
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let mut cache = attn.cache_with_dtype(capacity, dtype)?;
            for _ in 0..capacity {
                cache.push(&k, &v)?;
            }
            time(
                &format!("attention {dtype:?} 4x2x64 ctx={capacity}"),
                0,
                || {
                    cache
                        .step(
                            black_box(&q),
                            black_box(&k),
                            black_box(&v),
                            black_box(&mut out),
                        )
                        .unwrap();
                },
            );
        }
    }

    let win = Window {
        padding: [[1, 1]; 2],
        ..Window::new([3, 3])
    };
    let input = data(32 * 32 * 32);
    let x = Tensor::new(&input, [32, 32, 32])?;
    let weights = data(32 * 9);
    let depth = Conv2d::grouped(Matrix::new(&weights, [32, 9])?, win, 32)?;
    let mut out = vec![0.; input.len()];
    time("conv depthwise 32x32x32 3x3", input.len() * 9, || {
        depth
            .forward_into(black_box(x), black_box(&mut out), &mut [])
            .unwrap();
    });

    Ok(())
}

fn parallel() -> Result<()> {
    let pools = [ThreadPool::new(2)?, ThreadPool::new(4)?];
    if pools[0].num_threads() == 1 {
        eprintln!("Parallel inference is unavailable in this build.");
        return Ok(());
    }
    for (m, k, n) in [
        (1, 256, 256),
        (1, 384, 384),
        (1, 512, 512),
        (1, 128, 2048),
        (1, 2048, 128),
        (1, 768, 768),
        (1, 1024, 1024),
        (1, 2048, 2048),
        (2, 512, 512),
        (3, 257, 127),
        (4, 512, 512),
        (5, 96, 1024),
        (8, 512, 512),
        (16, 256, 256),
        (64, 256, 256),
        (128, 512, 512),
    ] {
        let input = data(m * k);
        let w = data(n * k);
        let mut out = vec![0.; m * n];
        for dtype in [DType::F32, DType::F16, DType::Q8_0, DType::Q4_0] {
            let packed = PackedMatrix::new(&w, [n, k], dtype)?;
            let layer = Linear::new(&packed);
            for pool in [None, Some(&pools[0]), Some(&pools[1])] {
                let threads = pool.map_or(1, ThreadPool::num_threads);
                let layer = pool.map_or(layer, |p| layer.with_thread_pool(p));
                let name = format!("parallel {dtype:?} {m}x{k}x{n} t={threads}");
                let mut run = || {
                    black_box(layer)
                        .forward_into(black_box(&input), black_box(&mut out))
                        .unwrap();
                };
                time(&name, m * k * n, &mut run);
                if let Some(pool) = pool
                    && m <= 8
                {
                    pool.install(|| time(&format!("{name} in pool"), m * k * n, run));
                }
            }
        }
    }
    Ok(())
}
