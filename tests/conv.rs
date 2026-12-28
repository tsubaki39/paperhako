use paperhako::{
    DType, Graph, Matrix, PackedMatrix, Result, Tensor,
    graph::Operation,
    nn::{Conv1d, Conv2d, Pool2d, Window},
};

#[test]
fn grouped_convolution_with_dilation_and_padding() -> Result<()> {
    let input = [1., 10., 2., 20., 3., 30., 4., 40., 5., 50., 6., 60.];
    let window = Window {
        dilation: [1, 2],
        padding: [[0, 0], [1, 0]],
        ..Window::new([2, 2])
    };
    let weights = [1., 1., 1., 1., 1., 0., 0., -1.];
    // The dense depthwise kernel and general grouped kernel must agree.
    let half = PackedMatrix::new(&weights, [2, 4], DType::F16)?;
    for matrix in [Matrix::new(&weights, [2, 4])?, half.as_matrix()] {
        let conv = Conv2d::grouped(matrix, window, 2)?;
        let mut g = Graph::new();
        let x = g.input([2, 3, 2])?;
        let y = g.conv(x, conv)?;
        let plan = g.compile([y])?;
        let mut session = plan.session()?;
        let [out] = session.run(&[&input])?;
        assert_eq!(out.dims(), [1, 2, 2]);
        assert_eq!(out.as_slice()?, [7., -50., 14., -50.]);
    }
    Ok(())
}

#[test]
fn causal_stream_keeps_stride_phase_across_chunks() -> Result<()> {
    let input = [1., 2., 3., 4., 5., 6., 7., 8., 9.];
    let w = Matrix::new(&[0.5, 1., 2.], [1, 3])?;
    let win = Window {
        stride: [2],
        dilation: [2],
        ..Window::new([3])
    }
    .causal()?;
    let conv = Conv1d::new(w, win)?;
    let mut expected = [0.; 5];
    conv.forward_into(Tensor::new(&input, [9, 1])?, &mut expected, &mut [0.; 6])?;
    assert_eq!(expected, [2., 7., 13.5, 20.5, 27.5]);

    let mut stream = conv.stream()?;
    let mut actual = [0.; 5];
    let mut written = 0;
    for chunk in input.chunks(3) {
        written += stream.push(chunk, &mut actual[written..])?;
    }
    assert_eq!(written, expected.len());
    assert_eq!(actual, expected);
    stream.reset();
    assert_eq!(stream.output_frames(1), 1);
    assert!(Conv1d::new(w, Window::new([0])).is_err());
    Ok(())
}

#[test]
fn detached_stream_matches_grouped_convolution_and_rejects_config_changes() -> Result<()> {
    let window = Window::new([2])
        .with_stride([2])
        .with_dilation([2])
        .causal()?;
    let w = PackedMatrix::from_rows(&[[1., 2.], [-1., 1.]], DType::F16)?;
    let state = Conv1d::grouped(&w, window, 2)?.stream_state()?;
    let (w, mut state) = (w, state);
    let conv = Conv1d::grouped(&w, window, 2)?;
    let x = [1., 2., 3., 4., 5., 6., 7., 8., 9., 10.];
    let expected = conv.forward(Tensor::new(&x, [5, 2])?)?;
    let mut out = [99.; 7];
    assert_eq!(state.push(conv, &x[..2], &mut out)?, 1);
    assert_eq!(state.output_frames(1), 0);
    let before = out;
    for invalid in [
        Conv1d::grouped(&w, window.with_stride([1]), 2)?,
        Conv1d::grouped(&w, window.with_dilation([1]).causal()?, 2)?,
        Conv1d::grouped(&w, window.with_padding([[0, 0]]), 2)?,
        Conv1d::new(Matrix::from_rows(&[[1.; 4]; 2])?, window)?,
        Conv1d::grouped(Matrix::from_rows(&[[1.; 4]; 2])?, window, 2)?,
        Conv1d::grouped(Matrix::from_rows(&[[1.; 2]; 4])?, window, 2)?,
    ] {
        assert!(state.push(invalid, &x[2..], &mut out).is_err());
    }
    assert!(state.push(conv, &x[1..], &mut out).is_err());
    assert!(state.push(conv, &x[2..], &mut out[..3]).is_err());
    assert_eq!(out, before);
    assert_eq!(state.output_frames(1), 0);
    assert_eq!(state.push(conv, &x[2..4], &mut [])?, 0);
    assert_eq!(state.push(conv, &x[4..], &mut out[2..])?, 2);
    assert_eq!(&out[..6], expected.as_slice());
    assert_eq!(out[6], 99.);
    state.reset();
    assert_eq!(state.push(conv, &x, &mut out)?, 3);
    assert_eq!(&out[..6], expected.as_slice());
    Ok(())
}

#[test]
fn pooling_and_pointwise() -> Result<()> {
    let x = Tensor::new(&[1., 2., 3., -1., 5., -2., 7., 0.], [2, 2, 2])?;
    let win = Window::new([2, 2]);
    let mut y = [0.; 2];
    Pool2d::Average.forward_into(x, win, &mut y)?;
    assert_eq!(y, [4., -0.25]);
    let mut g = Graph::new();
    let input = g.input(x.shape())?;
    let output = g.pool2d(input, Pool2d::Max, win)?;
    let plan = g.compile([output])?;
    let mut session = plan.session()?;
    let [pooled] = session.run_observed(&[x.as_slice()?], |step, _| {
        assert_eq!(step.operation, Operation::Pool2d(Pool2d::Max));
    })?;
    assert_eq!(pooled.as_slice()?, [7., 2.]);
    let matrix = Matrix::new(&[0., 1., 1., 0.], [2, 2])?;
    let conv = Conv2d::new(matrix, Window::new([1, 1]))?;
    let mut v = [0.; 8];
    conv.forward_into(x, &mut v, &mut [])?;
    assert_eq!(v, [2., 1., -1., 3., -2., 5., 0., 7.]);
    Ok(())
}

#[test]
fn allocated_convolution_and_pooling_match_reused_buffers() -> Result<()> {
    use paperhako::Error;

    let window = Window::new([2, 2])
        .with_stride([2, 1])
        .with_dilation([1, 2])
        .with_symmetric_padding([0, 1]);
    assert_eq!(window.padding, [[0, 0], [1, 1]]);
    let weights = Matrix::from_rows(&[[1., 0., 0., -1.], [-1., 0., 0., 1.]])?;
    let conv = Conv2d::new(weights, window)?;
    let x = Tensor::new(&[1., 2., 3., 4., 5., 6.], [1, 2, 3, 1])?;
    let owned = conv.forward(x)?;
    assert_eq!(owned.dims(), [1, 1, 3, 2]);
    assert_eq!(owned.as_slice(), [-5., 5., -5., 5., 2., -2.]);
    let mut storage = [7.; 6];
    let mut scratch = [0.; 12];
    assert_eq!(
        conv.forward_into(x, &mut storage, &mut scratch[..3])
            .unwrap_err(),
        Error::BufferTooSmall {
            required: 4,
            actual: 3
        }
    );
    assert_eq!(storage, [7.; 6]);
    let view = conv.forward_into(x, &mut storage, &mut scratch)?;
    assert_eq!(view.dims(), owned.dims());
    assert_eq!(view.as_slice()?, owned.as_slice());

    let win = Window::new([1, 2]).with_padding([[0, 0], [1, 0]]);
    let pooled = Pool2d::Average.forward(view, win)?;
    let mut buf = [0.; 6];
    let borrowed = Pool2d::Average.forward_into(view, win, &mut buf)?;
    assert_eq!(borrowed.shape(), pooled.shape());
    assert_eq!(borrowed.as_slice()?, pooled.as_slice());
    assert_eq!(pooled.as_slice(), [-5., 5., -5., 5., -1.5, 1.5]);
    Ok(())
}

#[test]
fn streaming_reports_frames_and_validates_capacity_before_advancing() -> Result<()> {
    use paperhako::Error;
    let weights = Matrix::from_rows(&[[1., 1.], [-1., 1.]])?;
    let window = Window::new([2]).with_stride([2]).causal()?;
    let mut stream = Conv1d::new(weights, window)?.stream()?;
    let mut out = [9.; 5];
    let x = [1., 2., 3.];
    assert_eq!(
        stream.push(&x, &mut out[..3]),
        Err(Error::BufferTooSmall {
            required: 4,
            actual: 3
        })
    );
    assert_eq!(stream.output_frames(3), 2);
    assert_eq!(stream.push(&x, &mut out)?, 2);
    assert_eq!(out, [1., 1., 5., 1., 9.]);
    assert_eq!(stream.output_frames(1), 0);
    Ok(())
}
