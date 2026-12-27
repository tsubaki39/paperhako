use paperhako::{Error, Graph, Result, Tensor, graph::Operation, nn::Activation, ops::BinaryOp};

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
    let layer = Linear::new(Matrix::new(&weights, 384, 384)?).with_thread_pool(&pool);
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
