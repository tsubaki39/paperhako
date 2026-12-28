use crate::error::{check_len, check_min_len, product, zeros};
use crate::{Error, Linear, Result, Shape, Tensor, TensorBuf};
use core::fmt;

/// Spatial parameters shared by convolution and pooling.
///
/// Use `[time]` for one dimension or `[height, width]` for two. Parameters
/// are checked when the window is used. Call [`Window::causal`] after
/// setting the dilation so that it can compute the correct left padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window<const D: usize> {
    /// Number of taps along each spatial axis.
    pub kernel: [usize; D],
    /// Distance between consecutive output positions.
    pub stride: [usize; D],
    /// Distance between adjacent taps within a window.
    pub dilation: [usize; D],
    /// Padding per axis as `[before, after]`.
    pub padding: [[usize; 2]; D],
}

impl<const D: usize> Window<D> {
    /// Creates an unpadded window with unit stride and dilation.
    pub const fn new(kernel: [usize; D]) -> Self {
        Self {
            kernel,
            stride: [1; D],
            dilation: [1; D],
            padding: [[0; 2]; D],
        }
    }

    /// Sets the step between windows along each axis.
    #[must_use]
    pub const fn with_stride(mut self, stride: [usize; D]) -> Self {
        self.stride = stride;
        self
    }

    /// Sets the spacing between taps along each axis.
    #[must_use]
    pub const fn with_dilation(mut self, dilation: [usize; D]) -> Self {
        self.dilation = dilation;
        self
    }

    /// Sets explicit `[before, after]` padding for each axis.
    #[must_use]
    pub const fn with_padding(mut self, padding: [[usize; 2]; D]) -> Self {
        self.padding = padding;
        self
    }

    /// Pads both sides of each axis by the given amount.
    #[must_use]
    pub fn with_symmetric_padding(self, padding: [usize; D]) -> Self {
        self.with_padding(padding.map(|p| [p, p]))
    }

    fn span(self, axis: usize) -> Result<usize> {
        let k = self.kernel[axis];
        if k == 0 || self.stride[axis] == 0 || self.dilation[axis] == 0 {
            return Err(Error::Invalid(
                "kernel, stride and dilation must be positive",
            ));
        }
        product(k - 1, self.dilation[axis])?
            .checked_add(1)
            .ok_or(Error::Overflow)
    }

    fn output_dim(self, input: usize, axis: usize) -> Result<usize> {
        let [before, after] = self.padding[axis];
        let total = input
            .checked_add(before)
            .and_then(|n| n.checked_add(after))
            .ok_or(Error::Overflow)?;
        let range = total.checked_sub(self.span(axis)?).ok_or(Error::Shape)?;
        Ok(range / self.stride[axis] + 1)
    }

    fn expand(self) -> Result<Window<2>> {
        if D != 1 && D != 2 {
            return Err(Error::Shape);
        }
        let mut w = Window::new([1, 1]);
        for d in 0..D {
            self.span(d)?;
            let j = 2 - D + d;
            w.kernel[j] = self.kernel[d];
            w.stride[j] = self.stride[d];
            w.dilation[j] = self.dilation[d];
            w.padding[j] = self.padding[d];
        }
        Ok(w)
    }
}

impl Window<1> {
    /// Sets left padding to `(kernel - 1) * dilation` and right padding to zero.
    ///
    /// Returns an error on overflow or a zero kernel, stride or dilation.
    pub fn causal(mut self) -> Result<Self> {
        self.padding[0] = [self.span(0)? - 1, 0];
        Ok(self)
    }
}

impl Window<2> {
    fn coord(self, axis: usize, out: usize, tap: usize) -> usize {
        // Negative positions wrap to a value outside the input. Shape
        // validation bounds the sum before subtracting the leading padding.
        (out * self.stride[axis] + tap * self.dilation[axis]).wrapping_sub(self.padding[axis][0])
    }

    fn output_shape<const D: usize>(self, input: Shape, channels: usize) -> Result<Shape> {
        if input.rank() != D + 1 && input.rank() != D + 2 {
            return Err(Error::Shape);
        }
        let mut dims = [1; 4];
        let start = 4 - input.rank();
        dims[start..].copy_from_slice(input.dims());
        for axis in 2 - D..2 {
            dims[axis + 1] = self.output_dim(dims[axis + 1], axis)?;
        }
        dims[3] = channels;
        Shape::new(&dims[start..])
    }
}

/// One-dimensional convolution over `[time, channels]`, optionally batched.
pub type Conv1d<'a> = Conv<'a, 1>;
/// Two-dimensional convolution over `[height, width, channels]`, optionally batched.
pub type Conv2d<'a> = Conv<'a, 2>;

/// Channels-last convolution in one or two dimensions.
///
/// Each output channel has one weight row, flattened in
/// `[kernel..., input_channels / groups]` order. The kernel is applied
/// without flipping. Out-of-bounds samples contribute zero. To add bias
/// or an activation, configure the underlying [`Linear`] layer first.
///
/// ```
/// use paperhako::{Matrix, Tensor, nn::{Conv1d, Window}};
///
/// let w = Matrix::from_rows(&[[-1., 1.]])?;
/// let conv = Conv1d::new(w, Window::new([2]))?;
/// let x = Tensor::new(&[1., 3., 6., 10.], [4, 1])?;
/// let y = conv.forward(x)?;
/// assert_eq!(y.dims(), [3, 1]);
/// assert_eq!(y.as_slice(), [2., 3., 4.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct Conv<'a, const D: usize> {
    layer: Linear<'a>,
    window: Window<2>,
    groups: usize,
    input_channels: usize,
}

impl<'a, const D: usize> Conv<'a, D> {
    /// Creates a single-group convolution with the checks of [`Self::grouped`].
    pub fn new(layer: impl Into<Linear<'a>>, window: Window<D>) -> Result<Self> {
        Self::grouped(layer, window, 1)
    }

    /// Splits the input and output channels into independent contiguous groups.
    ///
    /// # Errors
    ///
    /// Requires a one- or two-dimensional window with positive kernel,
    /// stride and dilation. The kernel volume must divide the weight row
    /// width, and `groups` must be a positive divisor of the output count.
    /// Size calculations are checked for overflow.
    pub fn grouped(layer: impl Into<Linear<'a>>, window: Window<D>, groups: usize) -> Result<Self> {
        let layer = layer.into();
        let window = window.expand()?;
        let taps = product(window.kernel[0], window.kernel[1])?;
        if groups == 0
            || !layer.output_size().is_multiple_of(groups)
            || !layer.input_size().is_multiple_of(taps)
        {
            return Err(Error::Shape);
        }
        let input_channels = product(layer.input_size() / taps, groups)?;
        Ok(Self {
            layer,
            window,
            groups,
            input_channels,
        })
    }

    /// Total input channels across all groups.
    pub fn input_channels(self) -> usize {
        self.input_channels
    }

    /// Total output channels across all groups.
    pub fn output_channels(self) -> usize {
        self.layer.output_size()
    }

    /// Infers the channels-last output, preserving any leading batch axis.
    ///
    /// Fails for a wrong rank or channel count, overflow, or a window that
    /// does not fit the padded input.
    pub fn output_shape(self, input: Shape) -> Result<Shape> {
        check_len(input.row_len(), self.input_channels)?;
        self.window.output_shape::<D>(input, self.output_channels())
    }

    fn pointwise(self) -> bool {
        self.groups == 1
            && self.window.kernel == [1, 1]
            && self.window.stride == [1, 1]
            && self.window.padding == [[0; 2]; 2]
    }

    fn depthwise_f32(self) -> bool {
        self.groups == self.input_channels
            && self.groups == self.output_channels()
            && self.layer.weights().as_f32().is_some()
    }

    /// Minimum number of `f32` scratch values for [`Self::forward_into`].
    pub fn scratch_len(self) -> usize {
        if self.pointwise() || self.depthwise_f32() {
            0
        } else {
            self.layer.input_size()
        }
    }

    /// Applies this convolution and allocates the output and any scratch space.
    ///
    /// Requires a contiguous input accepted by [`Self::output_shape`].
    /// Returns an error if either allocation fails.
    pub fn forward(self, input: Tensor<'_>) -> Result<TensorBuf> {
        input.as_slice()?;
        let mut out = TensorBuf::zeros(self.output_shape(input.shape())?)?;
        let mut scratch = zeros(self.scratch_len())?;
        self.forward_into(input, out.as_mut_slice(), &mut scratch)?;
        Ok(out)
    }

    /// Applies the convolution with reusable buffers and returns a view of `out`.
    ///
    /// # Errors
    ///
    /// Requires contiguous input, exactly the output size given by
    /// [`Self::output_shape`] and at least [`Self::scratch_len`] scratch
    /// values. Extra scratch can enable batching several patches together.
    pub fn forward_into<'o>(
        self,
        input: Tensor<'_>,
        out: &'o mut [f32],
        scratch: &mut [f32],
    ) -> Result<Tensor<'o>> {
        let src_shape = input.shape();
        let dst_shape = self.output_shape(src_shape)?;
        check_len(out.len(), dst_shape.element_count())?;
        let src = input.as_slice()?;
        if self.pointwise() {
            self.layer.forward_into(src, out)?;
            return Ok(Tensor::contiguous(out, dst_shape));
        }
        check_min_len(scratch.len(), self.scratch_len())?;
        let (h, w, c) = hwc::<D>(src_shape);
        let (oh, ow, n) = hwc::<D>(dst_shape);
        for (image, result) in src
            .chunks_exact(h * w * c)
            .zip(out.chunks_exact_mut(oh * ow * n))
        {
            if self.depthwise_f32() {
                self.depthwise(image, h, w, result, ow);
                continue;
            }
            let features = self.layer.input_size();
            let per_group = n / self.groups;
            // A single patch suffices. More caller-provided scratch enables
            // tiled im2col without ever materializing a complete image matrix.
            let tile = if self.groups == 1 {
                (scratch.len() / features).min(32)
            } else {
                1
            };
            let mut cursor = 0;
            for chunk in result.chunks_mut(tile.min(oh * ow) * n) {
                let count = chunk.len() / n;
                let patches = &mut scratch[..count * features];
                for group in 0..self.groups {
                    for (i, patch) in patches.chunks_exact_mut(features).enumerate() {
                        let pixel = cursor + i;
                        self.gather_patch(image, [h, w], [pixel / ow, pixel % ow], group, patch);
                    }
                    if self.groups == 1 {
                        self.layer.forward_into(patches, chunk)?;
                    } else {
                        let start = group * per_group;
                        let layer = self.layer.slice_outputs(start..start + per_group)?;
                        layer.forward_one_into(patches, &mut chunk[start..start + per_group])?;
                    }
                }
                cursor += count;
            }
        }
        Ok(Tensor::contiguous(out, dst_shape))
    }

    fn gather_patch(
        self,
        image: &[f32],
        [h, w]: [usize; 2],
        [y, x]: [usize; 2],
        group: usize,
        patch: &mut [f32],
    ) {
        let win = self.window;
        let [kh, kw] = win.kernel;
        let c = self.input_channels;
        let count = c / self.groups;
        let mut chunks = patch.chunks_exact_mut(count);
        for dy in 0..kh {
            let iy = win.coord(0, y, dy);
            for dx in 0..kw {
                let ix = win.coord(1, x, dx);
                let dst = chunks.next().unwrap();
                if iy < h && ix < w {
                    let start = (iy * w + ix) * c + group * count;
                    dst.copy_from_slice(&image[start..start + count]);
                } else {
                    dst.fill(0.0);
                }
            }
        }
    }

    fn depthwise(self, image: &[f32], h: usize, w: usize, out: &mut [f32], ow: usize) {
        let win = self.window;
        let [kh, kw] = win.kernel;
        let c = self.input_channels;
        let weights = self.layer.weights().as_f32().unwrap();
        out.fill(0.0);
        // Pack a channel vector for each tap once, then scan entire rows.
        // The innermost loop is contiguous for NHWC inputs and outputs.
        const LANES: usize = 64;
        let mut lanes = [0.0; LANES];
        for dy in 0..kh {
            for dx in 0..kw {
                let pad = win.padding[1][0];
                let tap = dx * win.dilation[1];
                let sx = win.stride[1];
                let begin = pad.saturating_sub(tap).div_ceil(sx);
                let end = (w + pad).saturating_sub(tap).div_ceil(sx).min(ow);
                if begin >= end {
                    continue;
                }
                let ix = win.coord(1, begin, dx);
                for first in (0..c).step_by(LANES) {
                    let limit = (first + LANES).min(c);
                    let filter = &mut lanes[..limit - first];
                    for (j, v) in filter.iter_mut().enumerate() {
                        *v = weights[(first + j) * kh * kw + dy * kw + dx];
                    }
                    for (y, row) in out.chunks_exact_mut(ow * c).enumerate() {
                        let iy = win.coord(0, y, dy);
                        if iy >= h {
                            continue;
                        }
                        let start = (iy * w + ix) * c;
                        let inputs = image[start..(iy + 1) * w * c].chunks_exact(c).step_by(sx);
                        for (src, pixel) in inputs.zip(row[begin * c..end * c].chunks_exact_mut(c))
                        {
                            let src = &src[first..limit];
                            let dst = &mut pixel[first..limit];
                            for ((v, &x), &a) in dst.iter_mut().zip(src).zip(&*filter) {
                                *v += x * a;
                            }
                        }
                    }
                }
            }
        }
        self.layer.finish(out);
    }
}

fn hwc<const D: usize>(shape: Shape) -> (usize, usize, usize) {
    let dims = shape.dims();
    let n = dims.len();
    (
        if D == 1 { 1 } else { dims[n - 3] },
        dims[n - 2],
        dims[n - 1],
    )
}

impl<'a> Conv1d<'a> {
    /// Creates a zero-initialized stream for a [causal](Window::causal) window.
    ///
    /// Returns an error for noncausal padding or if history storage cannot
    /// be sized or allocated. Use [`Self::stream_state`] to keep the history
    /// independently of the weights.
    pub fn stream(self) -> Result<CausalConv1d<'a>> {
        Ok(CausalConv1d {
            layer: self.layer,
            state: self.stream_state()?,
        })
    }

    /// Allocates zeroed history and scratch space without retaining the layer.
    ///
    /// Requires causal padding and enough memory for the history and one patch.
    pub fn stream_state(self) -> Result<CausalConv1dState> {
        let span = self.window.span(1)?;
        if self.window.padding[1] != [span - 1, 0] {
            return Err(Error::Invalid("streaming requires a causal window"));
        }
        let history = product(span, self.input_channels)?;
        let total = history
            .checked_add(self.layer.input_size())
            .ok_or(Error::Overflow)?;
        Ok(CausalConv1dState {
            window: self.window,
            groups: self.groups,
            input_channels: self.input_channels,
            output_channels: self.output_channels(),
            next: 0,
            skip: 0,
            storage: zeros(total)?,
        })
    }
}

/// Stateful causal convolution for chunks of consecutive frames.
///
/// The stream retains both past samples and stride phase across pushes.
///
/// ```
/// use paperhako::{Matrix, nn::{Conv1d, Window}};
///
/// let window = Window::new([2]).with_stride([2]).causal()?;
/// let conv = Conv1d::new(Matrix::from_rows(&[[1., 1.]])?, window)?;
/// let mut stream = conv.stream()?;
/// let mut out = [0.; 2];
/// assert_eq!(stream.push(&[1.], &mut out)?, 1);
/// assert_eq!(stream.push(&[2., 3.], &mut out[1..])?, 1);
/// assert_eq!(out, [1., 5.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Debug)]
pub struct CausalConv1d<'a> {
    layer: Linear<'a>,
    state: CausalConv1dState,
}

impl CausalConv1d<'_> {
    /// Clears history and restores the initial stride phase.
    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Predicts the number of output frames for the next push at this phase.
    pub fn output_frames(&self, input_frames: usize) -> usize {
        self.state.output_frames(input_frames)
    }

    /// Consumes complete frames, returning the number of **frames** written.
    ///
    /// Fails before advancing if input ends mid-frame or the destination
    /// contains fewer than `output_frames * output_channels` elements.
    /// Any unused suffix of `out` is untouched.
    pub fn push(&mut self, input: &[f32], out: &mut [f32]) -> Result<usize> {
        self.state.push_layer(self.layer, input, out)
    }
}

/// Causal convolution history and stride phase without borrowed weights.
///
/// Create with [`Conv1d::stream_state`]. Both the state and its weights may
/// live in the same owning struct. Borrow the weights only for each push.
///
/// ```
/// use paperhako::{DType, PackedMatrix, nn::{Conv1d, Window}};
///
/// let window = Window::new([2]).causal()?;
/// let weights = PackedMatrix::from_rows(&[[1., 1.]], DType::F16)?;
/// let state = Conv1d::new(&weights, window)?.stream_state()?;
/// let (weights, mut state) = (weights, state);
/// let mut out = [0.; 2];
/// state.push(Conv1d::new(&weights, window)?, &[1., 2.], &mut out)?;
/// assert_eq!(out, [1., 3.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct CausalConv1dState {
    window: Window<2>,
    groups: usize,
    input_channels: usize,
    output_channels: usize,
    next: usize,
    skip: usize,
    storage: Vec<f32>,
}

impl fmt::Debug for CausalConv1dState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CausalConv1dState")
            .field("window", &self.window)
            .field("groups", &self.groups)
            .field("input_channels", &self.input_channels)
            .field("output_channels", &self.output_channels)
            .field("skip", &self.skip)
            .finish_non_exhaustive()
    }
}

impl CausalConv1dState {
    /// Clears history and restores the initial stride phase.
    pub fn reset(&mut self) {
        self.next = 0;
        self.skip = 0;
        self.storage.fill(0.0);
    }

    /// Predicts the number of output frames for the next push at this phase.
    pub fn output_frames(&self, input_frames: usize) -> usize {
        input_frames
            .saturating_sub(self.skip)
            .div_ceil(self.window.stride[1])
    }

    /// Consumes complete frames, returning the number of **frames** written.
    ///
    /// The window, group count and channel counts must match the initial
    /// convolution. All configuration and buffer checks precede any writes.
    /// Any unused suffix of `out` is untouched.
    pub fn push(&mut self, conv: Conv1d<'_>, input: &[f32], out: &mut [f32]) -> Result<usize> {
        if conv.window != self.window
            || conv.groups != self.groups
            || conv.input_channels != self.input_channels
            || conv.output_channels() != self.output_channels
        {
            return Err(Error::Shape);
        }
        self.push_layer(conv.layer, input, out)
    }

    fn push_layer(&mut self, layer: Linear<'_>, input: &[f32], out: &mut [f32]) -> Result<usize> {
        let c = self.input_channels;
        if !input.len().is_multiple_of(c) {
            return Err(Error::Shape);
        }
        let frames = self.output_frames(input.len() / c);
        let expected = product(frames, self.output_channels)?;
        check_min_len(out.len(), expected)?;
        // Causal padding was checked against the full span at construction.
        let span = self.window.padding[1][0] + 1;
        let (history, patch) = self.storage.split_at_mut(span * c);
        let mut outputs = out[..expected].chunks_exact_mut(self.output_channels);
        let in_group = c / self.groups;
        let out_group = self.output_channels / self.groups;
        for frame in input.chunks_exact(c) {
            let offset = self.next * c;
            history[offset..offset + c].copy_from_slice(frame);
            self.next = (self.next + 1) % span;
            if self.skip > 0 {
                self.skip -= 1;
                continue;
            }
            self.skip = self.window.stride[1] - 1;
            let output = outputs.next().unwrap();
            for (group, y) in output.chunks_exact_mut(out_group).enumerate() {
                for (tap, dst) in patch.chunks_exact_mut(in_group).enumerate() {
                    let time = (self.next + tap * self.window.dilation[1]) % span;
                    let start = time * c + group * in_group;
                    dst.copy_from_slice(&history[start..start + in_group]);
                }
                layer
                    .slice_outputs(group * out_group..(group + 1) * out_group)?
                    .forward_one_into(patch, y)?;
            }
        }
        Ok(frames)
    }
}

/// Spatial pooling on channels-last images with an optional leading batch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pool2d {
    /// Maximum of in-bounds samples, or negative infinity for an empty window.
    Max,
    /// Mean of in-bounds samples, or zero for an empty window.
    Average,
}

impl Pool2d {
    /// Infers the output shape, rejecting invalid windows, ranks or overflow.
    pub fn output_shape(self, input: Shape, window: Window<2>) -> Result<Shape> {
        window.output_shape::<2>(input, input.row_len())
    }

    /// Pools a contiguous image or batch into a new tensor.
    ///
    /// Fails if the input or window is invalid or allocation fails.
    pub fn forward(self, input: Tensor<'_>, window: Window<2>) -> Result<TensorBuf> {
        input.as_slice()?;
        let mut out = TensorBuf::zeros(self.output_shape(input.shape(), window)?)?;
        self.forward_into(input, window, out.as_mut_slice())?;
        Ok(out)
    }

    /// Pools a contiguous input into exactly [`Self::output_shape`] elements.
    ///
    /// Returns a view borrowing the destination on success.
    pub fn forward_into<'o>(
        self,
        input: Tensor<'_>,
        window: Window<2>,
        out: &'o mut [f32],
    ) -> Result<Tensor<'o>> {
        let shape = self.output_shape(input.shape(), window)?;
        check_len(out.len(), shape.element_count())?;
        let (h, w, c) = hwc::<2>(input.shape());
        let (oh, ow, _) = hwc::<2>(shape);
        let init = match self {
            Self::Max => f32::NEG_INFINITY,
            Self::Average => 0.0,
        };
        for (image, result) in input
            .as_slice()?
            .chunks_exact(h * w * c)
            .zip(out.chunks_exact_mut(oh * ow * c))
        {
            for (i, pixel) in result.chunks_exact_mut(c).enumerate() {
                pixel.fill(init);
                let mut count = 0usize;
                for dy in 0..window.kernel[0] {
                    let iy = window.coord(0, i / ow, dy);
                    if iy >= h {
                        continue;
                    }
                    for dx in 0..window.kernel[1] {
                        let ix = window.coord(1, i % ow, dx);
                        if ix >= w {
                            continue;
                        }
                        let start = (iy * w + ix) * c;
                        for (v, &src) in pixel.iter_mut().zip(&image[start..start + c]) {
                            *v = match self {
                                Self::Max => v.max(src),
                                Self::Average => *v + src,
                            };
                        }
                        count += 1;
                    }
                }
                if self == Self::Average && count != 0 {
                    let inv = 1.0 / count as f32;
                    for v in pixel {
                        *v *= inv;
                    }
                }
            }
        }
        Ok(Tensor::contiguous(out, shape))
    }
}
