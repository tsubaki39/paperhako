mod common;
use common::{close, data};
use paperhako::{
    DType, Error, Linear, Matrix, PackedMatrix, Result, Shape, Tensor, f16,
    nn::{Norm, QuantMode},
    ops,
};

#[test]
fn strided_views_share_storage_and_check_bounds() -> Result<()> {
    let buf = data(24, 12);
    let x = Tensor::new(&buf, [2, 3, 4])?;
    let row = x.slice(0, 1..=1)?.reshape([3, 4])?;
    assert_eq!(row.as_slice()?.as_ptr(), buf[12..].as_ptr());
    let view = row.transpose(0, 1)?.slice(0, 2..)?;
    assert_eq!(view.as_slice(), Err(Error::NonContiguous));
    assert_eq!(view.get([1, 2]), Some(buf[23]));
    assert_eq!(view.get([2, 0]), None);
    let mut out = [0.; 6];
    view.copy_to(&mut out)?;
    assert_eq!(out, [14, 18, 22, 15, 19, 23].map(|i| buf[i]));

    assert!(x.permute([1, 1, 0]).is_err());
    assert!(x.slice(2, 1..=usize::MAX).is_err());
    assert!(x.slice(0, ..0).is_err());
    assert!(Tensor::with_strides(&buf, [3, 2], [12, 1]).is_err());
    assert!(Shape::new([usize::MAX, 2]).is_err());
    assert!(Shape::new([0]).is_err());
    Ok(())
}

#[test]
fn broadcasting_and_batched_matmul() -> Result<()> {
    let x = Tensor::new(&[1., 2., 3., 4.], [2, 1, 2])?;
    let w = Tensor::new(&[1., 0., 0., 1., 1., 1.], [3, 2])?.transpose(0, 1)?;
    let mut y = [0.; 6];
    assert_eq!(ops::matmul(x, w, &mut y)?.dims(), [2, 1, 3]);
    assert_eq!(y, [1., 2., 3., 3., 4., 7.]);
    ops::add(x, Tensor::new(&[1., -1.], [2])?, &mut y[..4])?;
    assert_eq!(y[..4], [2., 1., 4., 3.]);
    assert!(x.broadcast_to([2, 3, 3]).is_err());
    assert!(ops::matmul(x, w, &mut y[..5]).is_err());
    Ok(())
}

#[test]
fn stable_softmax_and_norms() -> Result<()> {
    let mut logits = [
        10001.,
        10000.,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::INFINITY,
        1.,
    ];
    ops::softmax(&mut logits, 2)?;
    close(&logits, &[0.7310586, 0.26894143, 0., 0., 1., 0.], 1e-6);
    let mut row = [16_777_216., 16_777_218.];
    Norm::layer(&[1., 2.], 1e-7)?
        .with_bias(&[1., -1.])?
        .apply(&mut row)?;
    close(&row, &[0., 1.], 1e-6);
    let mut extremes = [f32::MAX, -f32::MAX];
    Norm::rms(&[1.; 2], 1e-5)?.apply(&mut extremes)?;
    close(&extremes, &[1., -1.], 1e-6);
    assert!(ops::softmax(&mut logits, 0).is_err());
    Ok(())
}

#[test]
fn quantized_block_layout_and_signed_extremes() -> Result<()> {
    // Q4_0 packs lanes i and i + 16 in the same byte.
    let w: [f32; 32] = std::array::from_fn(|i| i.min(31 - i) as f32 - 8.);
    let q4 = PackedMatrix::new(&w, 1, 32, DType::Q4_0)?;
    assert_eq!(&q4.as_bytes()[..2], &f16::ONE.to_le_bytes());
    for (i, &byte) in q4.as_bytes()[2..].iter().enumerate() {
        assert_eq!(byte, i as u8 | ((15 - i) as u8) << 4);
    }

    // GGUF can contain -128 even though the symmetric encoder stops at -127.
    let mut block = [128; 34];
    block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
    let layer = Linear::new(Matrix::from_bytes(&block, DType::Q8_0, 1, 32)?);
    let mut out = [0.; 4];
    layer.forward(&[-127.; 128], &mut out)?;
    assert_eq!(out, [32. * 128. * 127.; 4]);
    assert!(PackedMatrix::new(&[f32::NAN], 1, 1, DType::Q4_0).is_err());
    assert!(Matrix::from_bytes(&block[..33], DType::Q8_0, 1, 32).is_err());
    Ok(())
}

fn check_projection(dtype: DType, mode: QuantMode, m: usize, k: usize, n: usize) -> Result<()> {
    let mut bytes = vec![0; 1 + dtype.byte_len(n, k)?];
    dtype.encode_into(&data(n * k, 21), k, &mut bytes[1..])?;
    let matrix = Matrix::from_bytes(&bytes[1..], dtype, n, k)?;
    let mut weights = vec![0.; n * k];
    matrix.copy_to(&mut weights)?;

    let layer = Linear::new(matrix).with_quant_mode(mode);
    let mut x = data(m * k, 113);
    x[k..2 * k].fill(0.);
    let mut batch = vec![f32::NAN; m * n];
    let mut single = vec![f32::NAN; n];
    layer.forward(&x, &mut batch)?;
    for (i, row) in x.chunks_exact_mut(k).enumerate() {
        let y = &batch[i * n..][..n];
        layer.forward_one(row, &mut single)?;
        if dtype.is_quantized() && mode == QuantMode::DynamicInt8 {
            assert_eq!(y, single, "{dtype:?}, row {i}");
            // Reproduce activation rounding independently of the SIMD kernels.
            for block in row.chunks_mut(32) {
                let peak = block.iter().map(|v| v.abs()).fold(0., f32::max);
                if peak != 0. {
                    for v in block {
                        *v = (*v * (127. / peak)).round_ties_even() * (peak / 127.);
                    }
                }
            }
        }
        for (j, w) in weights.chunks_exact(k).enumerate() {
            let dot: f64 = row
                .iter()
                .zip(w)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            close(&[y[j], single[j]], &[dot as f32; 2], 5e-5);
        }
    }
    Ok(())
}

#[test]
fn projections_match_decoded_dot_products() -> Result<()> {
    use DType::*;
    use QuantMode::*;
    // Short batches with incomplete row and channel groups.
    for dtype in [F16, BF16] {
        check_projection(dtype, WeightOnly, 15, 33, 129)?;
    }
    // Packed GEMM with a partial final depth panel.
    for dtype in [F32, F16, BF16] {
        check_projection(dtype, WeightOnly, 33, 135, 17)?;
    }
    for dtype in [Q4_0, Q8_0, Q4_K, Q5_K, Q6_K] {
        check_projection(dtype, WeightOnly, 33, 257, 17)?;
        // Cross the activation tile boundary with a one-element tail.
        check_projection(dtype, DynamicInt8, 7, 4097, 3)?;
    }
    Ok(())
}

#[test]
fn shared_projections_validate_before_writing() -> Result<()> {
    let a = Linear::new(Matrix::new(&[1., 2., 3., 4.], 2, 2)?);
    let b = Linear::new(Matrix::new(&[-1., 3.], 1, 2)?).with_bias(&[0.5])?;
    let mut x = [9.; 4];
    let mut y = [9.; 2];
    let input = [1., 2., 3., 4.];
    assert!(Linear::forward_many(&input, [(a, &mut x), (b, &mut y[..1])]).is_err());
    assert_eq!(x, [9.; 4]);
    Linear::forward_many(&input, [(a, &mut x), (b, &mut y)])?;
    assert_eq!(x, [5., 11., 11., 25.]);
    assert_eq!(y, [5.5, 9.5]);
    Ok(())
}

#[cfg(not(miri))]
#[test]
fn parallel_projections_match_serial() -> Result<()> {
    let pool = paperhako::ThreadPool::new(3)?;
    assert!(paperhako::ThreadPool::new(0).is_err());
    assert_eq!(paperhako::ThreadPool::default().num_threads(), 1);
    assert!(matches!(pool.num_threads(), 1 | 3));
    // Split across output channels for short batches and input rows for long ones.
    for (m, k, n, ty) in [(7, 257, 223, DType::F16), (71, 65, 61, DType::Q8_0)] {
        let input = data(m * k, 7);
        let w = PackedMatrix::new(&data(k * n, 9), n, k, ty)?;
        let bias = data(n, 42);
        let layer = Linear::new(&w).with_bias(&bias)?;
        let mut expected = vec![0.; m * n];
        let mut out = vec![f32::NAN; m * n];
        layer.forward(&input, &mut expected)?;
        layer.with_thread_pool(&pool).forward(&input, &mut out)?;
        assert_eq!(out, expected);
    }
    let input = data(257, 17);
    let w = PackedMatrix::new(&data(257 * 449, 3), 449, 257, DType::Q4_0)?;
    let layer = Linear::new(&w);
    let mut expected = [0.; 449];
    let mut out = [0.; 449];
    layer.forward_one(&input, &mut expected)?;
    let par = layer.with_thread_pool(&pool);
    let (a, b) = out.split_at_mut(73);
    pool.install(|| {
        Linear::forward_many(
            &input,
            [(par.slice_outputs(..73)?, a), (par.slice_outputs(73..)?, b)],
        )
    })?;
    assert_eq!(out, expected);
    Ok(())
}
