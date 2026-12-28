mod common;
use common::{close, data};
use paperhako::{
    DType, Linear, Matrix, PackedMatrix, Result, Tensor, bf16, f16,
    nn::{Activation, Attention, AttentionMask, Recurrent, RecurrentState, Rope, RopeLayout},
};

#[test]
fn causal_and_additive_attention_masks() -> Result<()> {
    let attention = Attention::grouped(2, 1, 1)?;
    let query = [0., 0., std::f32::consts::LN_2, 0.];
    let keys = [0., 1., 2.];
    let values = [1., 2., 6.];
    let mut out = [0.; 4];
    let mut scores = [0.; 3];
    attention.forward_into(
        &query,
        &keys,
        &values,
        AttentionMask::Causal,
        &mut out,
        &mut scores,
    )?;
    close(&out, &[1.5, 1.5, 29. / 7., 3.], 1e-6);

    let neg = f32::NEG_INFINITY;
    let bias = [0., neg, 0., neg, neg, neg];
    let mask = AttentionMask::Additive(Tensor::new(&bias, [2, 3])?);
    attention.forward_into(&query, &keys, &values, mask, &mut out, &mut scores)?;
    close(&out, &[3.5, 3.5, 0., 0.], 1e-6);
    assert!(Attention::grouped(3, 2, 4).is_err());
    Ok(())
}

#[test]
fn additive_mask_excludes_overflowing_scores() -> Result<()> {
    let attention = Attention::new(1, 1)?;
    let query = [1e20];
    let keys = [1e20, 0.];
    let values = [17., 3.];
    let mask = AttentionMask::Additive(Tensor::new(&[f32::NEG_INFINITY, 0.], [2])?);
    assert_eq!(attention.forward(&query, &keys, &values, mask)?, [3.]);

    let mut out = [0.];
    let mut scores = [0.; 2];
    attention.forward_into(&query, &keys, &values, mask, &mut out, &mut scores)?;
    assert_eq!(out, [3.]);
    assert_eq!(scores, [0., 1.]);

    let all = AttentionMask::Additive(Tensor::new(&[f32::NEG_INFINITY], [])?);
    assert_eq!(attention.forward(&query, &keys, &values, all)?, [0.]);
    Ok(())
}

#[test]
fn additive_mask_excludes_nonfinite_values() -> Result<()> {
    let attention = Attention::new(1, 1)?;
    let neg = f32::NEG_INFINITY;
    // Both rows exclude the first value. The second row doubles the weight of the next key.
    let bias = [neg, neg, 0., std::f32::consts::LN_2, 0., 0.];
    let mask = AttentionMask::Additive(Tensor::new(&bias, [3, 2])?.transpose(0, 1)?);
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let out = attention.forward(&[1., 1.], &[0.; 3], &[x, 3., 6.], mask)?;
        close(&out, &[4.5, 4.], 1e-6);
    }
    Ok(())
}

#[test]
fn empty_queries_still_validate_attention_masks() -> Result<()> {
    let attention = Attention::grouped(2, 1, 1)?;
    let keys = [1., 0.];
    let values = [2., 3.];
    let bias = AttentionMask::Additive(Tensor::new(&[0.; 4], [2, 1, 2])?);
    for mask in [AttentionMask::None, AttentionMask::Causal, bias] {
        assert!(attention.forward(&[], &keys, &values, mask)?.is_empty());
        let mut scores = [7.; 2];
        attention.forward_into(&[], &keys, &values, mask, &mut [], &mut scores)?;
        assert_eq!(scores, [7.; 2]);
    }
    for dims in [[3, 1, 1], [1, 3, 1], [1, 1, 3]] {
        let bad = AttentionMask::Additive(Tensor::new(&[0.; 3], dims)?);
        assert_eq!(
            attention.forward(&[], &keys, &values, bad),
            Err(paperhako::Error::Shape)
        );
    }
    Ok(())
}

#[test]
fn grouped_kv_cache_matches_visible_window_after_wrap_and_rewind() -> Result<()> {
    let attn = Attention::grouped(4, 2, 17)?;
    let width = attn.kv_width();
    let q = data(attn.query_width(), 5);
    let keys = data(width * 4, 7);
    let values = data(width * 4, 11);
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let round = |&x: &f32| match dtype {
            DType::F16 => f16::from_f32(x).to_f32(),
            DType::BF16 => bf16::from_f32(x).to_f32(),
            _ => x,
        };
        let k: Vec<_> = keys.iter().map(round).collect();
        let v: Vec<_> = values.iter().map(round).collect();
        let mut cache = attn.cache_with_dtype(3, dtype)?;
        let mut out = vec![0.; q.len()];
        let mut expected = vec![0.; q.len()];
        for (key, value) in keys.chunks_exact(width).zip(values.chunks_exact(width)) {
            cache.step(&q, key, value, &mut out)?;
        }
        // Four pushes evict the oldest row. Rewind must not bring it back.
        assert!(cache.rewind(4).is_err());
        for end in [4, 3] {
            if end == 3 {
                cache.rewind(1)?;
                cache.attend(&q, &mut out)?;
            }
            assert_eq!(cache.position(), end as u64);
            let range = width..end * width;
            attn.forward_into(
                &q,
                &k[range.clone()],
                &v[range],
                AttentionMask::None,
                &mut expected,
                &mut [0.; 3],
            )?;
            close(&out, &expected, 2e-6);
        }
        cache.reset();
        assert!(cache.attend(&q, &mut out).is_err());
    }
    Ok(())
}

#[cfg(not(miri))]
#[test]
fn parallel_attention_with_bounded_scratch() -> Result<()> {
    let pool = paperhako::ThreadPool::new(3)?;
    let attn = Attention::grouped(5, 1, 65)?;
    let mut cache = attn.cache_with_dtype(171, DType::F16)?;
    let width = attn.kv_width();
    for row in data(173 * 2 * width, 39).chunks_exact(2 * width) {
        let (k, v) = row.split_at(width);
        cache.push(k, v)?;
    }
    let query = data(attn.query_width(), 91);
    let mut expected = vec![0.; query.len()];
    let mut out = vec![f32::NAN; query.len()];
    let mut scores = vec![0.; cache.scratch_len(&pool)?];
    cache.attend(&query, &mut expected)?;
    assert!(
        cache
            .attend_with_pool(&query, &mut out, &mut scores[..170], &pool)
            .is_err()
    );
    pool.install(|| cache.attend_with_pool(&query, &mut out, &mut scores, &pool))?;
    assert_eq!(out, expected);
    Ok(())
}

#[test]
fn rope_layouts_and_position() -> Result<()> {
    let a = Rope::new(4, 100., RopeLayout::Interleaved)?;
    let b = Rope::new(4, 100., RopeLayout::SplitHalf)?;
    let mut x = [1., 0., 0., 1., 1., 0., 0., 1.];
    let mut y = [1., 0., 0., 1.];
    a.apply(3, &mut x)?;
    b.apply(3, &mut y)?;
    let expected = [3.0_f32.cos(), 3.0_f32.sin(), -0.3_f32.sin(), 0.3_f32.cos()];
    close(&x[..4], &expected, 1e-6);
    close(&x[4..], &expected, 1e-6);
    close(&y, &[x[0], x[2], x[1], x[3]], 1e-6);
    assert!(Rope::new(7, 10000., RopeLayout::SplitHalf).is_err());
    assert!(a.apply(0, &mut x[..3]).is_err());
    Ok(())
}

#[test]
fn gru_reset_after_bias_and_lstm_gates() -> Result<()> {
    let xw = Linear::new(Matrix::new(&[0., 0., 1.], [3, 1])?).with_bias(&[0., 0., 0.3])?;
    let hw = Linear::new(Matrix::new(&[0., 0., 2.], [3, 1])?).with_bias(&[0., 0., -0.2])?;
    let mut gru = Recurrent::gru(xw, hw)?;
    gru.state_mut()[0] = 0.2;
    let expected = 0.1 + 0.5 * (0.7_f32 + 0.3 + 0.5 * (2. * 0.2 - 0.2)).tanh();
    close(gru.step(&[0.7])?, &[expected], 1e-6);
    let xw = Matrix::new(&[0., 0., 1., 0.], [4, 1])?;
    let hw = Matrix::new(&[0.; 4], [4, 1])?;
    let mut lstm = Recurrent::lstm(xw, hw)?;
    lstm.state_mut()[1] = 0.3;
    let cell = 0.15 + 0.5 * 1.0_f32.tanh();
    close(lstm.step(&[1.])?, &[0.5 * cell.tanh()], 1e-6);
    close(lstm.state(), &[0.5 * cell.tanh(), cell], 1e-6);
    Ok(())
}

#[test]
fn detached_cells_match_bound_cells_across_weight_borrows() -> Result<()> {
    let input = data(15, 13);
    for (gates, lstm) in [(3, false), (4, true)] {
        let x = PackedMatrix::new(&data(6 * gates, 51), [2 * gates, 3], DType::F16)?;
        let h = PackedMatrix::new(&data(4 * gates, 52), [2 * gates, 2], DType::BF16)?;
        let state = if lstm {
            RecurrentState::lstm(&x, &h)?
        } else {
            RecurrentState::gru(&x, &h)?
        };
        // The weights and the state can move together into an owning model.
        let (x, h, mut state) = (x, h, state);
        assert_eq!((state.input_size(), state.hidden_size()), (3, 2));
        state.hidden_mut()[1] = 0.75;
        if lstm {
            state.cell_mut().unwrap()[0] = 0.25;
        } else {
            assert!(state.cell().is_none());
        }
        let bias = data(2 * gates, 53);
        let recurrent = Linear::new(&h).with_bias(&bias)?;
        let mut bound = if lstm {
            Recurrent::lstm(&x, recurrent)?
        } else {
            Recurrent::gru(&x, recurrent)?
        };
        let initial = state.state().to_vec();
        bound.state_mut().copy_from_slice(&initial);
        let expected = bound.forward(&input)?;

        let first = {
            let short_bias = bias.clone();
            let layer = Linear::new(&h).with_bias(&short_bias)?;
            state.step(&x, layer, &input[..3])?
        };
        close(first, &expected[..2], 1e-6);
        let mut tail = [0.; 8];
        state.forward_into(&x, recurrent, &input[3..], &mut tail)?;
        close(&tail, &expected[2..], 1e-6);
        close(state.state(), bound.state(), 1e-6);
        state.reset();
        assert!(state.state().iter().all(|&x| x == 0.));
        state.state_mut().copy_from_slice(&initial);
        close(&state.forward(&x, recurrent, &input)?, &expected, 1e-6);
    }
    Ok(())
}

#[test]
fn detached_recurrent_checks_projections_before_advancing() -> Result<()> {
    let x = Linear::from_rows(&[[0., 0.], [0., 0.], [1., 1.], [0., 0.]])?;
    let h = Linear::from_rows(&[[0.]; 4])?;
    let mut state = RecurrentState::lstm(x, h)?;
    state.step(x, h, &[1., 2.])?;
    let before = state.state().to_vec();
    let mut out = [9.; 2];
    for (bad_x, bad_h) in [
        (h, h),
        (x, x),
        (x.slice_outputs(..3)?, h),
        (x, h.slice_outputs(..3)?),
        (x.with_activation(Activation::Relu), h),
        (x, h.with_activation(Activation::Tanh)),
    ] {
        assert!(state.step(bad_x, bad_h, &[3., 4.]).is_err());
        assert!(
            state
                .forward_into(bad_x, bad_h, &[3.; 4], &mut out)
                .is_err()
        );
        assert!(state.forward(bad_x, bad_h, &[]).is_err());
    }
    assert!(state.step(x, h, &[3.]).is_err());
    assert!(state.forward_into(x, h, &[3.; 4], &mut out[..1]).is_err());
    assert_eq!(out, [9.; 2]);
    assert_eq!(state.state(), before);
    Ok(())
}

#[test]
fn multihead_attention_matches_grouped_and_checks_score_capacity() -> Result<()> {
    use paperhako::Error;
    let attn = Attention::new(2, 2)?;
    let grouped = Attention::grouped(2, 2, 2)?;
    let query = [0.; 8];
    let values = [1., 2., 3., 4., 5., 6., 7., 8.];
    let expected = attn.forward(&query, &query, &values, AttentionMask::Causal)?;
    assert_eq!(expected, [1., 2., 3., 4., 3., 4., 5., 6.]);
    let mut out = [9.; 8];
    let mut scratch = [7.; 3];
    let mask = AttentionMask::Causal;
    assert_eq!(
        grouped.forward_into(&query, &query, &values, mask, &mut out, &mut scratch[..1]),
        Err(Error::BufferTooSmall {
            required: 2,
            actual: 1
        })
    );
    assert_eq!(out, [9.; 8]);
    grouped.forward_into(&query, &query, &values, mask, &mut out, &mut scratch)?;
    assert_eq!(expected, out);
    assert_eq!(scratch[2], 7.);
    assert_eq!(
        attn.forward(&query, &query[..4], &values[..4], mask),
        Err(Error::Shape)
    );
    let mut cache = attn.cache(2)?;
    assert!(
        cache
            .step(&query, &query[..4], &values[..4], &mut out)
            .is_err()
    );
    assert!(cache.is_empty());
    assert_eq!(cache.position(), 0);
    Ok(())
}

#[test]
fn recurrent_sequences_preserve_state_on_length_errors() -> Result<()> {
    let input = Matrix::from_rows(&[[0., 0.], [0., 0.], [1., 1.], [0., 0.]])?;
    let recurrent = Matrix::from_rows(&[[0.]; 4])?;
    let mut cell = Recurrent::lstm(input, recurrent)?;
    cell.hidden_mut()[0] = 0.25;
    cell.cell_mut().unwrap()[0] = 0.5;
    assert_eq!(cell.cell().unwrap(), [0.5]);
    let x = [1., 2., 3., 4.];
    assert!(cell.forward(&x[..3]).is_err());
    assert!(cell.forward_into(&x, &mut [0.]).is_err());
    assert_eq!(cell.state(), [0.25, 0.5]);
    let sequence = cell.forward(&x)?;
    cell.reset();
    cell.state_mut().copy_from_slice(&[0.25, 0.5]);
    let mut out = [0.; 2];
    cell.forward_into(&x, &mut out)?;
    close(&sequence, &out, 1e-6);
    assert_eq!(cell.hidden(), &out[1..]);

    let mut gru = Recurrent::gru(input.slice_rows(..3)?, recurrent.slice_rows(..3)?)?;
    assert!(gru.cell().is_none());
    assert!(gru.cell_mut().is_none());
    Ok(())
}
