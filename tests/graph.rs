use paperhako::{Error, Graph, Result, Tensor, graph::Operation, nn::Activation, ops::BinaryOp};

#[test]
fn norm_uses_mixed_float_formats_in_a_compiled_graph() -> Result<()> {
    use paperhako::{DType, PackedMatrix, nn::Norm};
    let weight = PackedMatrix::from_rows(&[[1.5, -2.]], DType::F16)?;
    let bias = PackedMatrix::from_rows(&[[0.25], [0.5]], DType::BF16)?;
    let norm = Norm::rms_matrix(&weight, 1.)?.with_bias_matrix(&bias)?;
    let mut graph = Graph::new();
    let bad = graph.input([3])?;
    assert!(graph.norm(bad, norm).is_err());
    let input = graph.input([2, 2])?;
    let output = graph.norm(input, norm)?;
    let mut session = graph.compile(output)?.session()?;
    // The second row has mean square 1, so its divisor is sqrt(2).
    let scale = 2.0_f32.sqrt().recip();
    let result = session.run_one(&[0., 0., 1., -1.])?;
    assert_eq!(result, [0.25, 0.5, 1.5 * scale + 0.25, 2. * scale + 0.5]);
    Ok(())
}

#[test]
fn plan_prunes_unused_inputs_and_preserves_live_outputs() -> Result<()> {
    let mut g = Graph::new();
    let unused = g.input([16])?;
    g.activation(unused, Activation::Tanh)?;
    let x = g.input([2, 3])?;
    let bias = g.constant(Tensor::new(&[1., 2., 3.], [3])?)?;
    let a = g.activation(x, Activation::Relu)?;
    let b = g.sub(bias, a)?;
    let y = g.mul(b, b)?;
    let plan = g.compile([a, y, x])?;
    assert_eq!(plan.inputs(), [x]);
    assert_eq!(plan.workspace_len(), 12);
    let last = plan.steps().last().unwrap();
    assert!(last.in_place);
    assert_eq!(last.operation, Operation::Binary(BinaryOp::Mul));

    let src = [-1., 2., 3., 4., 5., -2.];
    let mut workspace = [f32::NAN; 12];
    assert!(plan.run(&[&src], &mut workspace[..11]).is_err());
    let mut seen = Vec::new();
    let [relu, out, alias] =
        plan.run_observed(&[&src], &mut workspace, |info, _| seen.push(info.node))?;
    assert_eq!(seen, [a, b, y]);
    assert_eq!(relu.as_slice()?, [0., 2., 3., 4., 5., 0.]);
    assert_eq!(out.as_slice()?, [1., 0., 0., 9., 9., 9.]);
    assert_eq!(alias.as_slice()?.as_ptr(), src.as_ptr());
    Ok(())
}

#[test]
fn reject_foreign_nodes_and_workspace_overflow() -> Result<()> {
    let mut g = Graph::new();
    let x = g.input([1])?;
    let other = Graph::new().input([1])?;
    assert_eq!(g.add(x, other), Err(Error::ForeignNode));
    assert!(x.reshape([2]).is_err());
    let large = g.input([usize::MAX])?;
    let y = g.activation(large, Activation::Relu)?;
    assert!(matches!(g.compile([y]), Err(Error::Overflow)));
    Ok(())
}

#[cfg(not(miri))]
#[test]
fn pooled_graph_keeps_user_callbacks_on_the_caller() -> Result<()> {
    use paperhako::{Linear, Matrix, ThreadPool};
    let pool = ThreadPool::new(2)?;
    let caller = std::thread::current().id();
    let weights = vec![1.; 384 * 384];
    let layer = Linear::new(Matrix::new(&weights, [384, 384])?).with_thread_pool(&pool);
    for custom in [false, true] {
        let mut g = Graph::new();
        let x = g.input([384])?;
        let mut y = g.linear(x, layer)?;
        if custom {
            y = g.custom(y, [384], 0, |src, dst, _| {
                assert_eq!(std::thread::current().id(), caller);
                dst.copy_from_slice(src);
                Ok(())
            })?;
        }
        let z = g.linear(y, layer)?;
        let plan = g.compile([z])?;
        let mut buf = vec![0.; plan.workspace_len()];
        let [out] = plan.run(&[&[1.; 384]], &mut buf)?;
        assert_eq!(out.as_slice()?, [384. * 384.; 384]);
        plan.run_observed(&[&[1.; 384]], &mut buf, |_, _| {
            assert_eq!(std::thread::current().id(), caller);
        })?;
    }
    Ok(())
}

#[test]
fn sessions_share_the_plan_but_own_their_outputs() -> Result<()> {
    use paperhako::{Linear, Session};

    fn build(weights: &[[f32; 2]]) -> Result<Session<'_>> {
        let mut graph = Graph::new();
        let x = graph.input([2])?;
        let y = graph.linear(x, Linear::from_rows(weights)?)?;
        graph.compile(y)?.session()
    }

    let weights = [[1., -1.], [2., 1.]];
    let mut first = build(&weights)?;
    let mut second = first.plan().session()?;
    assert_eq!(
        first.plan().inputs().as_ptr(),
        second.plan().inputs().as_ptr()
    );
    assert_eq!(first.plan().output_shapes()[0].dims(), [2]);

    let a = first.run_one(&[2., 1.])?;
    let b = second.run_one(&[3., 5.])?;
    assert_ne!(a.as_ptr(), b.as_ptr());
    assert_eq!(a, [1., 5.]);
    assert_eq!(b, [-2., 11.]);
    drop(first);
    assert_eq!(second.run_one(&[1., 1.])?, [0., 3.]);
    Ok(())
}

#[test]
fn single_output_validates_input_count_and_preserves_aliases() -> Result<()> {
    let mut graph = Graph::new();
    let x = graph.input([2])?;
    let mut identity = graph.compile(x)?.session()?;
    let row = [3., 4.];
    assert_eq!(identity.run_one(&row)?.as_ptr(), row.as_ptr());
    assert_eq!(
        identity.run_one(&row[..1]),
        Err(Error::Length {
            expected: 2,
            actual: 1
        })
    );

    let mut g = Graph::new();
    let a = g.input([2])?;
    let b = g.input([2])?;
    let sum = g.add(a, b)?;
    let plan = g.compile(sum)?;
    let mut session = plan.session()?;
    assert_eq!(
        session.run_one(&row),
        Err(Error::Length {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(session.run(&[&row, &row])?[0].as_slice()?, [6., 8.]);
    assert_eq!(
        plan.run(&[&row, &row], &mut [0.]).unwrap_err(),
        Error::BufferTooSmall {
            required: 2,
            actual: 1
        }
    );
    assert!(Graph::new().compile([]).is_err());
    Ok(())
}

#[test]
fn custom_errors_stop_observation_and_leave_the_session_reusable() -> Result<()> {
    let mut g = Graph::new();
    let x = g.input([1])?;
    let a = g.custom(x, [1], 3, |src, dst, scratch| {
        assert_eq!(scratch.len(), 3);
        if src[0] < 0. {
            return Err(Error::Invalid("negative input"));
        }
        scratch.fill(src[0]);
        dst[0] = scratch.iter().sum();
        Ok(())
    })?;
    let b = g.activation(a, Activation::Relu)?;
    let mut session = g.compile(b)?.session()?;
    let err = session
        .run_observed(&[&[-1.]], |_, _| panic!("failed step observed"))
        .unwrap_err();
    assert_eq!(err, Error::Invalid("negative input"));
    assert_eq!(session.run_one(&[2.])?, [6.]);
    Ok(())
}
