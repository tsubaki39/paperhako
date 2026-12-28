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
    assert_eq!(ops::matmul_into(x, w, &mut y)?.dims(), [2, 1, 3]);
    assert_eq!(y, [1., 2., 3., 3., 4., 7.]);
    ops::add_into(x, Tensor::new(&[1., -1.], [2])?, &mut y[..4])?;
    assert_eq!(y[..4], [2., 1., 4., 3.]);
    assert!(x.broadcast_to([2, 3, 3]).is_err());
    assert!(ops::matmul_into(x, w, &mut y[..5]).is_err());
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
fn norm_reads_unaligned_float_vectors_and_preserves_wide_paths() -> Result<()> {
    use zerocopy::IntoBytes;
    let w = [1.25, -0.5];
    let b = [0.25, 2.];
    let input = [1., 3., 16_777_216., 16_777_218., f32::MAX, -f32::MAX];
    let eps = 1e-7;
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let mut storage = [0_u32; 5];
        let n = dtype.byte_len([1, 2])?;
        let (weight, bias) = storage.as_mut_bytes()[1..1 + 2 * n].split_at_mut(n);
        dtype.encode_into(&w, 2, weight)?;
        dtype.encode_into(&b, 1, bias)?;
        let weight = Matrix::from_bytes(weight, [1, 2], dtype)?;
        let bias = Matrix::from_bytes(bias, [2, 1], dtype)?;
        assert!(weight.as_f32().is_none());
        for (norm, reference) in [
            (Norm::layer_matrix(weight, eps)?, Norm::layer(&w, eps)?),
            (Norm::rms_matrix(weight, eps)?, Norm::rms(&w, eps)?),
        ] {
            let norm = norm.with_bias_matrix(bias)?;
            let expected = reference.with_bias(&b)?.forward(&input)?;
            let mut result = [0.; 6];
            norm.forward_into(&input, &mut result)?;
            assert_eq!(result.as_slice(), expected);
        }
        let layer = Linear::from_rows(&[[0.], [0.]])?.with_bias_matrix(weight)?;
        assert_eq!(layer.bias().unwrap().dims(), [2, 1]);
        assert_eq!(layer.slice_outputs(1..)?.forward(&[1.])?, [w[1]]);
    }
    Ok(())
}

#[test]
fn norm_matrix_checks_shape_format_and_epsilon() -> Result<()> {
    let vector = PackedMatrix::from_rows(&[[1.], [2.]], DType::F16)?;
    let quant = PackedMatrix::from_rows(&[[1., 2.]], DType::Q4_0)?;
    let square = Matrix::from_rows(&[[1., 2.], [3., 4.]])?;
    let norm = Norm::rms_matrix(&vector, 1e-5)?;
    assert_eq!(norm.width(), 2);
    for invalid in [square, quant.as_matrix()] {
        assert_eq!(Norm::layer_matrix(invalid, 1e-5).unwrap_err(), Error::Shape);
        assert_eq!(norm.with_bias_matrix(invalid).unwrap_err(), Error::Shape);
    }
    assert!(norm.with_bias_matrix(Matrix::from_rows(&[[1.]])?).is_err());
    for eps in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(Norm::rms_matrix(&vector, eps).is_err());
    }
    Ok(())
}

#[test]
fn quantized_block_layout_and_signed_extremes() -> Result<()> {
    // Q4_0 packs lanes i and i + 16 in the same byte.
    let w: [f32; 32] = std::array::from_fn(|i| i.min(31 - i) as f32 - 8.);
    let q4 = PackedMatrix::new(&w, [1, 32], DType::Q4_0)?;
    assert_eq!(&q4.as_bytes()[..2], &f16::ONE.to_le_bytes());
    for (i, &byte) in q4.as_bytes()[2..].iter().enumerate() {
        assert_eq!(byte, i as u8 | ((15 - i) as u8) << 4);
    }

    // GGUF can contain -128 even though the symmetric encoder stops at -127.
    let mut block = [128; 34];
    block[..2].copy_from_slice(&f16::ONE.to_le_bytes());
    let layer = Linear::new(Matrix::from_bytes(&block, [1, 32], DType::Q8_0)?);
    let mut out = [0.; 4];
    layer.forward_into(&[-127.; 128], &mut out)?;
    assert_eq!(out, [32. * 128. * 127.; 4]);
    assert!(PackedMatrix::new(&[f32::NAN], [1, 1], DType::Q4_0).is_err());
    assert!(Matrix::from_bytes(&block[..33], [1, 32], DType::Q8_0).is_err());
    Ok(())
}

fn check_projection(dtype: DType, mode: QuantMode, m: usize, k: usize, n: usize) -> Result<()> {
    let mut bytes = vec![0; 1 + dtype.byte_len([n, k])?];
    dtype.encode_into(&data(n * k, 21), k, &mut bytes[1..])?;
    let matrix = Matrix::from_bytes(&bytes[1..], [n, k], dtype)?;
    let mut weights = vec![0.; n * k];
    matrix.copy_to(&mut weights)?;

    let layer = Linear::new(matrix).with_quant_mode(mode);
    let mut x = data(m * k, 113);
    x[k..2 * k].fill(0.);
    let mut batch = vec![f32::NAN; m * n];
    let mut single = vec![f32::NAN; n];
    layer.forward_into(&x, &mut batch)?;
    for (i, row) in x.chunks_exact_mut(k).enumerate() {
        let y = &batch[i * n..][..n];
        layer.forward_one_into(row, &mut single)?;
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
    let a = Linear::new(Matrix::new(&[1., 2., 3., 4.], [2, 2])?);
    let b = Linear::new(Matrix::new(&[-1., 3.], [1, 2])?).with_bias(&[0.5])?;
    let mut x = [9.; 4];
    let mut y = [9.; 2];
    let input = [1., 2., 3., 4.];
    assert!(Linear::forward_many_into(&input, [(a, &mut x), (b, &mut y[..1])]).is_err());
    assert_eq!(x, [9.; 4]);
    Linear::forward_many_into(&input, [(a, &mut x), (b, &mut y)])?;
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
        let w = PackedMatrix::new(&data(k * n, 9), [n, k], ty)?;
        let bias = data(n, 42);
        let layer = Linear::new(&w).with_bias(&bias)?;
        let mut expected = vec![0.; m * n];
        let mut out = vec![f32::NAN; m * n];
        layer.forward_into(&input, &mut expected)?;
        layer
            .with_thread_pool(&pool)
            .forward_into(&input, &mut out)?;
        assert_eq!(out, expected);
    }
    let input = data(257, 17);
    let w = PackedMatrix::new(&data(257 * 449, 3), [449, 257], DType::Q4_0)?;
    let layer = Linear::new(&w);
    let mut expected = [0.; 449];
    let mut out = [0.; 449];
    layer.forward_one_into(&input, &mut expected)?;
    let par = layer.with_thread_pool(&pool);
    let (a, b) = out.split_at_mut(73);
    pool.install(|| {
        Linear::forward_many_into(
            &input,
            [(par.slice_outputs(..73)?, a), (par.slice_outputs(73..)?, b)],
        )
    })?;
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn packed_matrix_takes_encoded_storage_and_checks_layout() -> Result<()> {
    let dims = [2, 33];
    let dtype = DType::Q4_0;
    let bytes = vec![0x42; 72]; // Two padded blocks per row.
    let ptr = bytes.as_ptr();
    let packed = PackedMatrix::from_bytes(bytes, dims, dtype)?;
    assert_eq!(packed.as_bytes().as_ptr(), ptr);
    assert_eq!(packed.as_bytes(), [0x42; 72]);
    assert_eq!(packed.as_matrix().dims(), dims);
    assert_eq!(packed.dtype(), dtype);
    for n in [71, 73] {
        assert_eq!(
            PackedMatrix::from_bytes(vec![0; n], dims, dtype).unwrap_err(),
            Error::Length {
                expected: 72,
                actual: n
            }
        );
    }
    assert_eq!(
        PackedMatrix::from_bytes(vec![], [0, 1], dtype).unwrap_err(),
        Error::Shape
    );
    assert_eq!(
        PackedMatrix::from_bytes(vec![], [usize::MAX, 2], DType::F32).unwrap_err(),
        Error::Overflow
    );
    Ok(())
}

#[test]
fn row_constructors_borrow_or_pack_the_expected_layout() -> Result<()> {
    let rows = [[1., 2., 3.], [4., 5., 6.]];
    let m = Matrix::from_rows(&rows)?;
    assert_eq!(m.dims(), [2, 3]);
    assert_eq!(m.as_f32().unwrap().as_ptr(), rows[0].as_ptr());
    let x = Tensor::new(rows.as_flattened(), m.dims())?;
    let borrowed = Matrix::try_from(x)?;
    assert_eq!(borrowed.as_f32().unwrap().as_ptr(), rows[0].as_ptr());
    assert_eq!(
        Matrix::try_from(x.transpose(0, 1)?).unwrap_err(),
        Error::NonContiguous
    );
    assert_eq!(Matrix::try_from(x.reshape([6])?).unwrap_err(), Error::Shape);
    assert!(Matrix::from_rows::<2>(&[]).is_err());
    assert!(Linear::from_rows(&[[]]).is_err());

    for dtype in [DType::F16, DType::BF16, DType::Q4_0, DType::Q6_K] {
        let packed = PackedMatrix::from_rows(&rows, dtype)?;
        assert_eq!(packed.dims(), m.dims());
        assert_eq!(packed.dtype(), dtype);
        assert_eq!(packed.as_bytes().len(), dtype.byte_len(m.dims())?);
        let raw = Matrix::from_bytes(packed.as_bytes(), packed.dims(), dtype)?;
        let decoded = raw.decode()?;
        assert_eq!(decoded.dims(), m.dims());
        let mut buf = [0.; 6];
        packed.as_matrix().copy_to(&mut buf)?;
        assert_eq!(decoded.as_slice(), buf);
    }
    Ok(())
}

#[cfg(target_endian = "little")]
#[test]
fn typed_half_matrices_borrow_aligned_data() -> Result<()> {
    use paperhako::bf16;
    let half = [f16::ONE, f16::ZERO];
    let bfloat = [bf16::ZERO, bf16::ONE];
    let a = Matrix::from_f16(&half, [1, 2])?;
    let b = Matrix::from_bf16(&bfloat, [2, 1])?;
    assert_eq!(a.as_f16().unwrap().as_ptr(), half.as_ptr());
    assert_eq!(b.as_bf16().unwrap().as_ptr(), bfloat.as_ptr());
    assert_eq!(a.decode()?.as_slice(), [1., 0.]);
    assert_eq!(b.decode()?.as_slice(), [0., 1.]);
    Ok(())
}

#[test]
fn owned_tensors_preserve_shape_and_transfer_the_allocation() -> Result<()> {
    use paperhako::TensorBuf;
    let data = vec![1., 2., 3., 4., 5., 6.];
    let ptr = data.as_ptr();
    let mut buf = TensorBuf::from_vec(data, [2, 3])?;
    buf.as_mut_slice()[1] = 9.;
    assert_eq!(buf.as_ref().as_ptr(), ptr);
    let view = buf.as_tensor().transpose(0, 1)?;
    let copy = view.to_contiguous()?;
    assert_eq!(copy.shape(), view.shape());
    assert_eq!(copy.as_slice(), [1., 4., 9., 5., 3., 6.]);
    let returned = buf.into_vec();
    assert_eq!(returned.as_ptr(), ptr);
    assert!(TensorBuf::from_vec(vec![1.], [2]).is_err());
    assert_eq!(TensorBuf::zeros([])?.as_slice(), [0.]);
    assert_eq!(
        TensorBuf::zeros([usize::MAX]).unwrap_err(),
        Error::Allocation
    );
    assert_eq!(
        Tensor::with_strides(&[1., 2.], [2], [2]).unwrap_err(),
        Error::BufferTooSmall {
            required: 3,
            actual: 2
        }
    );
    Ok(())
}

#[test]
fn owned_and_borrowed_operations_agree_on_strided_inputs() -> Result<()> {
    let a = Tensor::new(&[2., 4., 6., 8.], [2, 2])?.transpose(0, 1)?;
    let b = Tensor::new(&[1., 2.], [2])?;
    let mut storage = [0.; 4];
    let ptr = storage.as_ptr();
    let check = |expected: paperhako::TensorBuf, actual: Tensor<'_>| {
        assert_eq!(actual.as_slice().unwrap().as_ptr(), ptr);
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.as_slice().unwrap(), expected.as_slice());
    };
    check(ops::add(a, b)?, ops::add_into(a, b, &mut storage)?);
    check(ops::sub(a, b)?, ops::sub_into(a, b, &mut storage)?);
    check(ops::mul(a, b)?, ops::mul_into(a, b, &mut storage)?);
    check(ops::div(a, b)?, ops::div_into(a, b, &mut storage)?);
    let column = b.reshape([2, 1])?;
    let product = ops::matmul(a, column)?;
    assert_eq!(product.dims(), [2, 1]);
    assert_eq!(product.as_slice(), [14., 20.]);
    assert_eq!(
        ops::matmul_into(a, column, &mut storage[..2])?.as_slice()?,
        product.as_slice()
    );
    let scalar = Tensor::new(&[2.], [])?;
    assert_eq!(ops::div(scalar, scalar)?.dims(), []);
    assert_eq!(ops::mul(a, scalar)?.as_slice(), [4., 12., 8., 16.]);
    Ok(())
}

#[test]
fn allocating_layers_validate_batch_shapes_and_match_in_place_paths() -> Result<()> {
    use paperhako::Activation;
    let layer = Linear::from_rows(&[[1., -2.], [0., -1.], [1., 1.]])?
        .with_bias(&[0.5, 1., 0.])?
        .with_activation(Activation::Relu);
    let x = [1., 2., 3., 0.];
    assert_eq!(layer.forward(&x)?, [0., 0., 3., 3.5, 1., 3.]);
    assert_eq!(layer.forward(&x[..3]), Err(Error::Shape));
    assert!(layer.forward(&[])?.is_empty());
    let mut out = [7.; 5];
    assert_eq!(
        layer.forward_into(&x, &mut out),
        Err(Error::Length {
            expected: 6,
            actual: 5
        })
    );
    assert_eq!(out, [7.; 5]);

    let norm = Norm::rms(&[1., 2.], 1e-5)?;
    let act = Activation::Silu;
    let mut tmp = x;
    norm.apply(&mut tmp)?;
    close(&norm.forward(&x)?, &tmp, 1e-6);
    act.apply(&mut tmp);
    close(&act.forward(&norm.forward(&x)?)?, &tmp, 1e-6);
    assert_eq!(norm.forward(&x[..1]), Err(Error::Shape));
    Ok(())
}
