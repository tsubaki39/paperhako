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
    let weights = PackedMatrix::new(&[0.1; 32 * 32], 32, 32, DType::Q4_0)?;
    let mut graph = Graph::new();
    let x = graph.input([32])?;
    let z = graph.linear(x, &weights)?;
    let y = graph.add(x, z)?;
    let plan = graph.compile([y])?;
    let mut session = plan.session()?;
    let mut cache = Attention::new(4, 2, 8)?.cache_with_dtype(4, DType::F16)?;
    let input = [0.25; 32];
    let mut result = [0.; 32];

    ALLOCATIONS.set(Some(0));
    for _ in 0..8 {
        let [out] = session.run(&[black_box(&input)])?;
        let row = out.as_slice()?;
        cache.step(row, &row[..16], &row[16..], &mut result)?;
    }
    assert_eq!(ALLOCATIONS.replace(None), Some(0));
    assert!(result.iter().all(|x| x.is_finite()));
    Ok(())
}
