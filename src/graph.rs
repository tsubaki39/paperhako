//! Build a fixed-shape graph, compile it once, then reuse its storage.
//!
//! A [`Graph`] records operations on [`Node`] handles. Compiling removes
//! unreachable branches and determines which intermediates can share space.
//! [`Plan::session`] allocates a workspace. [`Plan::run`] accepts your own.
//!
//! ```
//! use paperhako::{Activation, Graph};
//!
//! let mut g = Graph::new();
//! let x = g.input([2])?;
//! let y = g.activation(x, Activation::Relu)?;
//! let z = g.add(x, y)?;
//! let plan = g.compile([y, z])?;
//! let mut workspace = vec![0.; plan.workspace_len()];
//! let [relu, sum] = plan.run(&[&[-1., 2.]], &mut workspace)?;
//! assert_eq!(relu.as_slice()?, [0., 2.]);
//! assert_eq!(sum.as_slice()?, [-1., 4.]);
//! # Ok::<(), paperhako::Error>(())
//! ```

use core::fmt;
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::error::{check_len, check_min_len, zeros};
use crate::nn::{Activation, Conv, Norm, Pool2d, Window};
use crate::ops::{self, BinaryOp};
use crate::{Error, Linear, Result, Shape, Tensor};

/// A shaped handle to one value, valid only in the graph that issued it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Node {
    graph: usize,
    index: usize,
    shape: Shape,
}

impl Node {
    /// Shape inferred when the node was created or reshaped.
    pub fn shape(self) -> Shape {
        self.shape
    }

    /// Reinterprets this value without adding a step or copying data.
    ///
    /// The new shape must be valid and have the same element count.
    pub fn reshape(self, dims: impl AsRef<[usize]>) -> Result<Self> {
        let shape = Shape::new(dims)?;
        check_len(shape.element_count(), self.shape.element_count())?;
        Ok(Self { shape, ..self })
    }
}

impl From<Node> for [Node; 1] {
    fn from(node: Node) -> Self {
        [node]
    }
}

type Custom<'a> = dyn Fn(&[f32], &mut [f32], &mut [f32]) -> Result<()> + Send + Sync + 'a;

/// Kind of computation performed by a [`StepInfo`] entry.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Operation {
    /// Dense projection, including any fused bias and activation.
    Linear,
    /// Standalone pointwise activation.
    Activation(Activation),
    /// Layer or RMS normalization.
    Norm,
    /// Row-wise softmax.
    Softmax,
    /// Elementwise binary operation with broadcasting.
    Binary(BinaryOp),
    /// Batched matrix multiplication.
    MatMul,
    /// One- or two-dimensional convolution.
    Conv,
    /// Two-dimensional pooling.
    Pool2d(Pool2d),
    /// User-supplied callback.
    Custom,
}

enum Op<'a> {
    Input,
    Constant(&'a [f32]),
    Linear(Linear<'a>),
    Activation(Activation),
    Norm(Norm<'a>),
    Softmax,
    Binary(BinaryOp),
    MatMul,
    Pool2d(Pool2d, Window<2>),
    Kernel {
        operation: Operation,
        scratch: usize,
        run: Box<Custom<'a>>,
    },
}

impl Op<'_> {
    fn operation(&self) -> Operation {
        match *self {
            Self::Input | Self::Constant(_) => unreachable!(),
            Self::Linear(_) => Operation::Linear,
            Self::Activation(a) => Operation::Activation(a),
            Self::Norm(_) => Operation::Norm,
            Self::Softmax => Operation::Softmax,
            Self::Binary(op) => Operation::Binary(op),
            Self::MatMul => Operation::MatMul,
            Self::Pool2d(pool, _) => Operation::Pool2d(pool),
            Self::Kernel { operation, .. } => operation,
        }
    }

    fn can_overwrite(&self) -> bool {
        matches!(
            self,
            Self::Activation(_) | Self::Norm(_) | Self::Softmax | Self::Binary(_)
        )
    }

    fn apply(&self, data: &mut [f32], width: usize) -> Result<()> {
        match self {
            Self::Activation(a) => a.apply(data),
            Self::Norm(norm) => norm.apply(data)?,
            Self::Softmax => ops::softmax(data, width)?,
            _ => unreachable!(),
        }
        Ok(())
    }
}

struct Spec<'a> {
    node: Node,
    args: [Option<Node>; 2],
    op: Op<'a>,
}

/// A builder for fixed-shape inference plans.
///
/// The graph borrows weights, constants and any data captured by custom
/// operations for `'a`. Each method checks input shapes as nodes are added.
/// Using a node from a different graph is an error.
///
/// ```
/// use paperhako::{Graph, Linear, Result, Session};
///
/// fn build(weights: &[[f32; 2]]) -> Result<Session<'_>> {
///     let mut graph = Graph::new();
///     let x = graph.input([2])?;
///     let y = graph.linear(x, Linear::from_rows(weights)?)?;
///     graph.compile(y)?.session()
/// }
///
/// let mut session = build(&[[1., 2.]])?;
/// assert_eq!(session.run_one(&[3., 4.])?, [11.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
pub struct Graph<'a> {
    id: usize,
    specs: Vec<Spec<'a>>,
}

impl fmt::Debug for Graph<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Graph")
            .field("nodes", &self.specs.len())
            .finish_non_exhaustive()
    }
}

impl Default for Graph<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Graph<'a> {
    /// Creates an empty graph.
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            specs: Vec::new(),
        }
    }

    fn validate(&self, node: Node) -> Result<()> {
        if node.graph != self.id || node.index >= self.specs.len() {
            return Err(Error::ForeignNode);
        }
        Ok(())
    }

    fn push(&mut self, op: Op<'a>, args: &[Node], shape: Shape) -> Result<Node> {
        for &node in args {
            self.validate(node)?;
        }
        let node = Node {
            graph: self.id,
            index: self.specs.len(),
            shape,
        };
        let args = [args.first().copied(), args.get(1).copied()];
        self.specs.push(Spec { node, args, op });
        Ok(node)
    }

    /// Declares an input with a valid [`Shape`]. Live inputs retain declaration
    /// order in [`Plan::inputs`].
    pub fn input(&mut self, dims: impl AsRef<[usize]>) -> Result<Node> {
        self.push(Op::Input, &[], Shape::new(dims)?)
    }

    /// Borrows a constant, rejecting noncontiguous views.
    pub fn constant(&mut self, tensor: Tensor<'a>) -> Result<Node> {
        self.push(Op::Constant(tensor.as_slice()?), &[], tensor.shape())
    }

    /// Projects the last axis, which must match [`Linear::input_size`].
    pub fn linear(&mut self, x: Node, layer: impl Into<Linear<'a>>) -> Result<Node> {
        let layer = layer.into();
        let shape = layer.output_shape(x.shape)?;
        self.push(Op::Linear(layer), &[x], shape)
    }

    /// Adds a channels-last convolution, checking [`Conv::output_shape`].
    pub fn conv<const D: usize>(&mut self, x: Node, conv: Conv<'a, D>) -> Result<Node> {
        let shape = x.shape;
        let output = conv.output_shape(shape)?;
        let op = Op::Kernel {
            operation: Operation::Conv,
            scratch: conv.scratch_len(),
            run: Box::new(move |src, out, scratch| {
                conv.forward_into(Tensor::contiguous(src, shape), out, scratch)?;
                Ok(())
            }),
        };
        self.push(op, &[x], output)
    }

    /// Pools a channels-last image or batch with the given spatial window.
    pub fn pool2d(&mut self, x: Node, pool: Pool2d, window: Window<2>) -> Result<Node> {
        let shape = pool.output_shape(x.shape, window)?;
        self.push(Op::Pool2d(pool, window), &[x], shape)
    }

    /// Applies a pointwise activation, preserving the shape.
    pub fn activation(&mut self, x: Node, activation: Activation) -> Result<Node> {
        self.push(Op::Activation(activation), &[x], x.shape)
    }

    /// Normalizes rows whose width matches [`Norm::width`].
    pub fn norm(&mut self, x: Node, norm: Norm<'a>) -> Result<Node> {
        check_len(x.shape.row_len(), norm.width())?;
        self.push(Op::Norm(norm), &[x], x.shape)
    }

    /// Applies [`ops::softmax`] along the last axis.
    pub fn softmax(&mut self, x: Node) -> Result<Node> {
        self.push(Op::Softmax, &[x], x.shape)
    }

    /// Applies an elementwise operation to broadcast-compatible nodes.
    pub fn binary(&mut self, a: Node, b: Node, op: BinaryOp) -> Result<Node> {
        self.push(Op::Binary(op), &[a, b], a.shape.broadcast(b.shape)?)
    }

    /// Adds two nodes with broadcasting.
    pub fn add(&mut self, a: Node, b: Node) -> Result<Node> {
        self.binary(a, b, BinaryOp::Add)
    }

    /// Subtracts `b` from `a` with broadcasting.
    pub fn sub(&mut self, a: Node, b: Node) -> Result<Node> {
        self.binary(a, b, BinaryOp::Sub)
    }

    /// Multiplies elementwise with broadcasting.
    pub fn mul(&mut self, a: Node, b: Node) -> Result<Node> {
        self.binary(a, b, BinaryOp::Mul)
    }

    /// Divides `a` by `b` elementwise with broadcasting.
    pub fn div(&mut self, a: Node, b: Node) -> Result<Node> {
        self.binary(a, b, BinaryOp::Div)
    }

    /// Multiplies matrices with the shape rules of [`ops::matmul_shape`].
    pub fn matmul(&mut self, a: Node, b: Node) -> Result<Node> {
        self.push(Op::MatMul, &[a, b], ops::matmul_shape(a.shape, b.shape)?)
    }

    /// Adds a unary operation with a fixed output shape and scratch length.
    ///
    /// The callback receives contiguous input, output and `scratch` temporary
    /// `f32` elements, in that order. It must write the entire output on
    /// success. Both writable buffers may contain data from previous steps.
    /// The callback runs on the calling thread and its errors stop the run.
    ///
    /// ```
    /// use paperhako::{Graph, ops};
    /// let mut g = Graph::new();
    /// let x = g.input([2])?;
    /// let squared_norm = g.custom(x, [], 0, |src, dst, _| {
    ///     dst[0] = ops::dot(src, src)?;
    ///     Ok(())
    /// })?;
    /// let mut session = g.compile(squared_norm)?.session()?;
    /// assert_eq!(session.run_one(&[3., 4.])?, [25.]);
    /// # Ok::<(), paperhako::Error>(())
    /// ```
    pub fn custom(
        &mut self,
        x: Node,
        output: impl AsRef<[usize]>,
        scratch: usize,
        run: impl Fn(&[f32], &mut [f32], &mut [f32]) -> Result<()> + Send + Sync + 'a,
    ) -> Result<Node> {
        let op = Op::Kernel {
            operation: Operation::Custom,
            scratch,
            run: Box::new(run),
        };
        self.push(op, &[x], Shape::new(output)?)
    }

    /// Compiles one node or an array of output nodes in the requested order.
    ///
    /// Inputs that cannot reach an output are removed. Inspect [`Plan::inputs`]
    /// for the remaining input order.
    ///
    /// # Errors
    ///
    /// Rejects empty output lists, foreign nodes and workspace size overflow.
    pub fn compile<const N: usize>(self, outputs: impl Into<[Node; N]>) -> Result<Plan<'a, N>> {
        let outputs = outputs.into();
        if N == 0 {
            return Err(Error::Invalid("graph has no outputs"));
        }
        // Append-only construction is already topological. Walk backwards to
        // eliminate unused branches and pin requested values until return.
        let mut last = vec![None; self.specs.len()];
        for &out in &outputs {
            self.validate(out)?;
            last[out.index] = Some(self.specs.len());
        }
        for spec in self.specs.iter().rev() {
            if last[spec.node.index].is_some() {
                for arg in spec.args.iter().flatten() {
                    last[arg.index].get_or_insert(spec.node.index);
                }
            }
        }

        let mut arena = Arena::default();
        let mut inputs = Vec::new();
        let mut steps = Vec::new();
        let mut scratch_len = 0;
        let mut locations = vec![Source::Input(0); self.specs.len()];
        for Spec { node, op, args } in self.specs {
            let i = node.index;
            if last[i].is_none() {
                continue;
            }
            match op {
                Op::Input => {
                    locations[i] = Source::Input(inputs.len());
                    inputs.push(node);
                    continue;
                }
                Op::Constant(data) => {
                    locations[i] = Source::Constant(data);
                    continue;
                }
                Op::Kernel { scratch, .. } => scratch_len = scratch_len.max(scratch),
                _ => {}
            }
            let first = args[0].unwrap();
            // A broadcast source can only be overwritten if it already covers
            // every output element exactly once. Never mutate inputs or constants.
            let reused = args.iter().flatten().find_map(|arg| {
                let Source::Temp(offset) = locations[arg.index] else {
                    return None;
                };
                (op.can_overwrite()
                    && last[arg.index] == Some(i)
                    && arg.shape.element_count() == node.shape.element_count())
                .then_some(offset)
            });
            let offset = match reused {
                Some(offset) => offset,
                None => arena.take(node.shape.element_count())?,
            };
            locations[i] = Source::Temp(offset);
            let info = StepInfo {
                node,
                operation: op.operation(),
                offset,
                in_place: reused.is_some(),
            };
            let port = |n: Node| Port {
                source: locations[n.index],
                shape: n.shape,
            };
            steps.push(Step {
                info,
                op,
                a: port(first),
                b: args[1].map(port),
            });
            for arg in args.iter().flatten() {
                // Taking the entry also handles a binary op with two identical sources.
                if last[arg.index] == Some(i) {
                    last[arg.index] = None;
                    if let Source::Temp(start) = locations[arg.index]
                        && Some(start) != reused
                    {
                        arena.release(start..start + arg.shape.element_count());
                    }
                }
            }
        }
        let outputs = outputs.map(|n| Port {
            source: locations[n.index],
            shape: n.shape,
        });
        let len = arena.end.checked_add(scratch_len).ok_or(Error::Overflow)?;
        core::alloc::Layout::array::<f32>(len).map_err(|_| Error::Overflow)?;
        Ok(Plan {
            inner: Arc::new(PlanData {
                #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
                pool: shared_pool(&steps),
                steps,
                inputs,
                outputs,
                temp_len: arena.end,
                scratch_len,
            }),
        })
    }
}

#[derive(Default)]
struct Arena {
    free: Vec<Range<usize>>,
    end: usize,
}

impl Arena {
    fn take(&mut self, len: usize) -> Result<usize> {
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, r)| r.len() >= len)
            .min_by_key(|(_, r)| r.len())
            .map(|(i, _)| i);
        if let Some(i) = best {
            let offset = self.free[i].start;
            self.free[i].start += len;
            if self.free[i].is_empty() {
                self.free.remove(i);
            }
            return Ok(offset);
        }
        // Extend a free suffix before requesting new space.
        let start = if self.free.last().is_some_and(|r| r.end == self.end) {
            self.free.pop().unwrap().start
        } else {
            self.end
        };
        self.end = start.checked_add(len).ok_or(Error::Overflow)?;
        Ok(start)
    }

    fn release(&mut self, mut range: Range<usize>) {
        let mut i = self.free.partition_point(|r| r.start < range.start);
        if i > 0 && self.free[i - 1].end == range.start {
            i -= 1;
            range.start = self.free.remove(i).start;
        }
        if i < self.free.len() && self.free[i].start == range.end {
            range.end = self.free.remove(i).end;
        }
        self.free.insert(i, range);
    }
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Input(usize),
    Constant(&'a [f32]),
    Temp(usize),
}

#[derive(Clone, Copy)]
struct Port<'a> {
    source: Source<'a>,
    shape: Shape,
}

impl<'a> Port<'a> {
    fn read<'s>(
        self,
        inputs: &[&'s [f32]],
        left: &'s [f32],
        right: &'s [f32],
        right_start: usize,
    ) -> Tensor<'s>
    where
        'a: 's,
    {
        let len = self.shape.element_count();
        let data = match self.source {
            Source::Input(i) => inputs[i],
            Source::Constant(v) => v,
            Source::Temp(start) if start < left.len() => &left[start..start + len],
            Source::Temp(start) => &right[start - right_start..start - right_start + len],
        };
        Tensor::contiguous(data, self.shape)
    }
}

/// Placement and operation of one executed step in a compiled plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepInfo {
    /// Value produced by this step.
    pub node: Node,
    /// Operation that produced the value.
    pub operation: Operation,
    /// Start of the output in the workspace, in `f32` elements.
    pub offset: usize,
    /// Whether this step reuses an input's temporary storage in place.
    pub in_place: bool,
}

struct Step<'a> {
    info: StepInfo,
    op: Op<'a>,
    a: Port<'a>,
    b: Option<Port<'a>>,
}

// Allow the lower per-task threshold across consecutive projections.
// Keep user callbacks and mixed pools outside this scheduling hint.
#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
fn shared_pool<'a>(steps: &[Step<'a>]) -> Option<&'a crate::ThreadPool> {
    let mut pool: Option<&crate::ThreadPool> = None;
    let mut count = 0usize;
    for step in steps {
        let layer = match step.op {
            Op::Kernel { .. } => return None,
            Op::Linear(layer) => layer,
            _ => continue,
        };
        let outputs = step.info.node.shape.element_count();
        let Some(candidate) = layer.parallel_work(outputs, outputs == layer.output_size()) else {
            continue;
        };
        if pool.is_some_and(|other| !core::ptr::eq(candidate.pool, other)) {
            return None;
        }
        pool = Some(candidate.pool);
        count += 1;
    }
    pool.filter(|_| count > 1)
}

/// An immutable compiled graph with `N` outputs.
///
/// Clones and [sessions](Self::session) share the compiled steps and borrow
/// the original weights. Different calls can run concurrently with separate
/// workspaces.
#[derive(Clone)]
pub struct Plan<'a, const N: usize = 1> {
    inner: Arc<PlanData<'a, N>>,
}

struct PlanData<'a, const N: usize> {
    #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
    pool: Option<&'a crate::ThreadPool>,
    inputs: Vec<Node>,
    outputs: [Port<'a>; N],
    steps: Vec<Step<'a>>,
    temp_len: usize,
    scratch_len: usize,
}

impl<const N: usize> fmt::Debug for Plan<'_, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Plan")
            .field("inputs", &self.inputs().len())
            .field("output_shapes", &self.output_shapes())
            .field("steps", &self.steps().len())
            .field("workspace_len", &self.workspace_len())
            .finish_non_exhaustive()
    }
}

impl<'a, const N: usize> Plan<'a, N> {
    /// Reachable inputs in the order expected by [`Self::run`].
    pub fn inputs(&self) -> &[Node] {
        &self.inner.inputs
    }

    /// Output shapes in the order passed to [`Graph::compile`].
    pub fn output_shapes(&self) -> [Shape; N] {
        self.inner.outputs.map(|port| port.shape)
    }

    /// Executable steps in order, excluding inputs, constants and reshapes.
    pub fn steps(&self) -> impl ExactSizeIterator<Item = StepInfo> + '_ {
        self.inner.steps.iter().map(|step| step.info)
    }

    /// Minimum workspace length in `f32` elements, including scratch space.
    pub fn workspace_len(&self) -> usize {
        self.inner.temp_len + self.inner.scratch_len
    }

    /// Minimum workspace size in bytes.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace_len() * size_of::<f32>()
    }

    /// Allocates a reusable workspace and shares this plan with the new session.
    ///
    /// The session can outlive this handle. Returns [`Error::Allocation`]
    /// if the workspace cannot be allocated.
    pub fn session(&self) -> Result<Session<'a, N>> {
        Ok(Session {
            plan: self.clone(),
            workspace: zeros(self.workspace_len())?,
        })
    }

    /// Runs with caller-owned workspace, returning contiguous output views.
    ///
    /// Outputs can borrow inputs, constants or the workspace. Built-in
    /// operations allocate no heap storage during execution.
    ///
    /// # Errors
    ///
    /// Each input must match [`Self::inputs`] in order and element count.
    /// The workspace must have at least [`Self::workspace_len`] elements.
    /// A failing custom operation stops execution and propagates its error.
    pub fn run<'s>(&self, inputs: &[&'s [f32]], workspace: &'s mut [f32]) -> Result<[Tensor<'s>; N]>
    where
        'a: 's,
    {
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        if let Some(pool) = self.inner.pool {
            return pool.install(move || self.run_observed(inputs, workspace, |_, _| {}));
        }
        self.run_observed(inputs, workspace, |_, _| {})
    }

    /// Runs as in [`Self::run`], calling `observe` after each successful step.
    ///
    /// The view is valid only during the callback. Later steps may reuse its
    /// storage. The observer runs synchronously on the calling thread.
    pub fn run_observed<'s>(
        &self,
        inputs: &[&'s [f32]],
        workspace: &'s mut [f32],
        mut observe: impl FnMut(StepInfo, Tensor<'_>),
    ) -> Result<[Tensor<'s>; N]>
    where
        'a: 's,
    {
        check_len(inputs.len(), self.inputs().len())?;
        for (data, node) in inputs.iter().zip(self.inputs()) {
            check_len(data.len(), node.shape.element_count())?;
        }
        check_min_len(workspace.len(), self.workspace_len())?;
        let (temps, scratch) = workspace.split_at_mut(self.inner.temp_len);
        for step in &self.inner.steps {
            let info = step.info;
            let shape = info.node.shape;
            let (left, rest) = temps.split_at_mut(info.offset);
            let (out, right) = rest.split_at_mut(shape.element_count());
            // Both inputs may alias. Removing the destination interval keeps
            // all remaining source borrows disjoint from the write.
            let after = info.offset + out.len();
            let read = |port: Port<'a>| port.read(inputs, left, right, after);
            if info.in_place {
                if let Op::Binary(op) = step.op {
                    let reused = |port: Port<'a>| matches!(port.source, Source::Temp(pos) if pos == info.offset);
                    let lhs = reused(step.a);
                    let other = if lhs { step.b.unwrap() } else { step.a };
                    if reused(other) {
                        for v in &mut *out {
                            *v = op.eval(*v, *v);
                        }
                    } else {
                        op.assign(out, shape, read(other), lhs)?;
                    }
                } else {
                    step.op.apply(out, shape.row_len())?;
                }
            } else {
                let a = read(step.a);
                let b = || read(step.b.unwrap());
                match &step.op {
                    Op::Linear(layer) => layer.forward_into(a.as_slice()?, out)?,
                    Op::Binary(op) => {
                        op.forward_into(a, b(), out)?;
                    }
                    Op::MatMul => {
                        ops::matmul_into(a, b(), out)?;
                    }
                    Op::Pool2d(pool, window) => {
                        pool.forward_into(a, *window, out)?;
                    }
                    Op::Kernel {
                        scratch: len, run, ..
                    } => run(a.as_slice()?, out, &mut scratch[..*len])?,
                    Op::Input | Op::Constant(_) => unreachable!(),
                    _ => {
                        out.copy_from_slice(a.as_slice()?);
                        step.op.apply(out, shape.row_len())?;
                    }
                }
            }
            observe(info, Tensor::contiguous(out, shape));
        }
        Ok(self
            .inner
            .outputs
            .map(|port| port.read(inputs, temps, &[], temps.len())))
    }
}

/// A shared [`Plan`] handle with a private, reusable workspace.
///
/// Construct with [`Plan::session`]. Outputs borrow the session and possibly
/// the inputs. Copy any values that must survive the next run.
pub struct Session<'a, const N: usize = 1> {
    plan: Plan<'a, N>,
    workspace: Vec<f32>,
}

impl<const N: usize> fmt::Debug for Session<'_, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Session")
            .field("plan", &self.plan)
            .finish_non_exhaustive()
    }
}

impl Session<'_, 1> {
    /// Runs a single-input, single-output model and borrows its flat result.
    ///
    /// Fails if the plan expects a different input count or length, or if
    /// a custom operation fails. Use [`Self::run`] for shaped results.
    pub fn run_one<'s>(&'s mut self, input: &'s [f32]) -> Result<&'s [f32]> {
        let [out] = self.run(&[input])?;
        out.as_slice()
    }
}

impl<'a, const N: usize> Session<'a, N> {
    /// The compiled plan shared by this session.
    pub fn plan(&self) -> &Plan<'a, N> {
        &self.plan
    }

    /// Runs [`Plan::run`] using the session workspace and the plan's input order.
    pub fn run<'s>(&'s mut self, inputs: &[&'s [f32]]) -> Result<[Tensor<'s>; N]> {
        self.plan.run(inputs, &mut self.workspace)
    }

    /// Runs [`Plan::run_observed`] using the session workspace.
    pub fn run_observed<'s>(
        &'s mut self,
        inputs: &[&'s [f32]],
        observe: impl FnMut(StepInfo, Tensor<'_>),
    ) -> Result<[Tensor<'s>; N]> {
        self.plan.run_observed(inputs, &mut self.workspace, observe)
    }
}
