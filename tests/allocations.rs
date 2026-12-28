use paperhako::{DType, Graph, PackedMatrix, Result, nn::Attention};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

thread_local! {
    #[cfg_attr(target_os = "android", allow(clippy::missing_const_for_thread_local,
        reason = "Android's thread_local! expands const blocks into lazy initializers"))]
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn record() {
    ALLOCATIONS.with(|slot| {
        if let Some(n) = slot.get() {
            slot.set(Some(n + 1));
        }
    });
}

struct Counted;

// SAFETY: delegate every operation unchanged to System. The thread-local
// counter does not allocate and is only enabled around the measured calls.
unsafe impl GlobalAlloc for Counted {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counted = Counted;

#[test]
fn repeated_inference_allocates_nothing_after_setup() -> Result<()> {
    let weights = PackedMatrix::new(&[0.1; 32 * 32], [32, 32], DType::Q4_0)?;
    let mut graph = Graph::new();
    let x = graph.input([32])?;
    let z = graph.linear(x, &weights)?;
    let y = graph.add(x, z)?;
    let mut session = graph.compile(y)?.session()?;
    let mut cache = Attention::grouped(4, 2, 8)?.cache_with_dtype(4, DType::F16)?;
    let input = [0.25; 32];
    let mut result = [0.; 32];

    ALLOCATIONS.set(Some(0));
    for _ in 0..8 {
        let row = session.run_one(black_box(&input))?;
        cache.step(row, &row[..16], &row[16..], &mut result)?;
    }
    assert_eq!(ALLOCATIONS.replace(None), Some(0));
    assert!(result.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn explicit_output_buffers_do_not_allocate() -> Result<()> {
    use paperhako::nn::{AttentionMask, Conv1d, Window};
    use paperhako::{Linear, Matrix, Tensor, ops};

    let conv = Conv1d::new(Matrix::from_rows(&[[1., 1.], [-1., 1.]])?, Window::new([2]))?;
    let layer = Linear::from_rows(&[[1., 0.], [0., 1.]])?;
    let attention = Attention::new(1, 2)?;
    let input = Tensor::new(&[1., 2., 3.], [3, 1])?;
    let bias = Tensor::new(&[1., 2.], [2])?;
    let mut a = [0.; 4];
    let mut b = [0.; 4];
    let mut scratch = [0.; 2];

    ALLOCATIONS.set(Some(0));
    let view = conv.forward_into(black_box(input), &mut a, &mut scratch)?;
    let shifted = ops::add_into(view, bias, &mut b)?;
    layer.forward_into(shifted.as_slice()?, &mut a)?;
    attention.forward_into(&a, &a, &a, AttentionMask::Causal, &mut b, &mut scratch)?;
    assert_eq!(ALLOCATIONS.replace(None), Some(0));
    assert_eq!(&b[..2], [4., 3.]);
    Ok(())
}

#[test]
fn owned_stream_and_matrix_norm_reuse_all_buffers() -> Result<()> {
    use paperhako::nn::{Conv1d, Norm, RecurrentState, Window};

    let w = PackedMatrix::from_rows(&[[1., 2.], [-0.5, 1.]], DType::F16)?;
    let window = Window::new([2]).causal()?;
    let mut history = Conv1d::new(&w, window)?.stream_state()?;
    let scale = PackedMatrix::from_rows(&[[1., 0.5]], DType::BF16)?;
    let bias = PackedMatrix::from_rows(&[[0.25], [1.]], DType::F16)?;
    let x = PackedMatrix::from_rows(&[[1., 0.5]; 6], DType::F16)?;
    let h = PackedMatrix::from_rows(&[[0.5, 0.]; 6], DType::BF16)?;
    let mut cell = RecurrentState::gru(&x, &h)?;
    let mut frames = [0.; 4];
    let mut out = [0.; 4];

    ALLOCATIONS.set(Some(0));
    for _ in 0..8 {
        history.push(Conv1d::new(&w, window)?, black_box(&[1., 2.]), &mut frames)?;
        Norm::rms_matrix(&scale, 1e-5)?
            .with_bias_matrix(&bias)?
            .apply(&mut frames)?;
        cell.forward_into(&x, &h, &frames, &mut out)?;
        black_box(cell.step(&x, &h, &out[..2])?);
    }
    assert_eq!(ALLOCATIONS.replace(None), Some(0));
    assert!(out.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn malformed_batches_are_rejected_before_allocating_outputs() -> Result<()> {
    use paperhako::nn::{AttentionMask, Norm};
    use paperhako::{Error, Linear, Tensor};

    let layer = Linear::from_rows(&[[1., 2.]])?;
    let norm = Norm::layer(&[1., 1.], 1e-5)?;
    let attention = Attention::new(1, 2)?;
    let mask = AttentionMask::Additive(Tensor::new(&[0.; 3], [3])?);
    let input = [1., 2.];

    ALLOCATIONS.set(Some(0));
    assert_eq!(layer.forward(&input[..1]), Err(Error::Shape));
    assert_eq!(norm.forward(&input[..1]), Err(Error::Shape));
    assert_eq!(
        attention.forward(&input, &input, &input, mask),
        Err(Error::Shape)
    );
    assert_eq!(ALLOCATIONS.replace(None), Some(0));
    Ok(())
}
