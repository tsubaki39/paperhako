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
    let half = PackedMatrix::new(&weights, 2, 4, DType::F16)?;
    for matrix in [Matrix::new(&weights, 2, 4)?, half.as_matrix()] {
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
    let w = Matrix::new(&[0.5, 1., 2.], 1, 3)?;
    let win = Window {
        stride: [2],
        dilation: [2],
        ..Window::new([3])
    }
    .causal()?;
    let conv = Conv1d::new(w, win)?;
    let mut expected = [0.; 5];
    conv.forward(Tensor::new(&input, [9, 1])?, &mut expected, &mut [0.; 6])?;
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
fn pooling_and_pointwise() -> Result<()> {
    let x = Tensor::new(&[1., 2., 3., -1., 5., -2., 7., 0.], [2, 2, 2])?;
    let win = Window::new([2, 2]);
    let mut y = [0.; 2];
    Pool2d::Average.forward(x, win, &mut y)?;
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
    let matrix = Matrix::new(&[0., 1., 1., 0.], 2, 2)?;
    let conv = Conv2d::new(matrix, Window::new([1, 1]))?;
    let mut v = [0.; 8];
    conv.forward(x, &mut v, &mut [])?;
    assert_eq!(v, [2., 1., -1., 3., -2., 5., 0., 7.]);
    Ok(())
}
