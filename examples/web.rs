use paperhako::{Backend, DType, Linear, Matrix, backend, ops};
use std::cell::RefCell;

struct Model {
    dtype: DType,
    weights: Vec<u8>,
    input: Vec<f32>,
    output: Vec<f32>,
}

thread_local! {
    #[cfg_attr(target_os = "android", allow(clippy::missing_const_for_thread_local,
        reason = "Android's thread_local! expands const blocks into lazy initializers"))]
    static MODEL: RefCell<Option<Model>> = const { RefCell::new(None) };
}

fn buffer<T: Default + Clone>(len: usize) -> Option<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).ok()?;
    data.resize(len, T::default());
    Some(data)
}

impl Model {
    fn new(kind: u32, rows: usize, cols: usize) -> Option<Self> {
        let dtype = DType::try_from(kind).ok()?;
        let len = dtype.byte_len([rows, cols]).ok()?;
        rows.checked_mul(cols)?;
        Some(Self {
            dtype,
            weights: buffer(len)?,
            input: buffer(cols)?,
            output: buffer(rows)?,
        })
    }

    fn run(&mut self, probabilities: bool) -> paperhako::Result<()> {
        let n = self.output.len();
        let matrix = Matrix::from_bytes(&self.weights, [n, self.input.len()], self.dtype)?;
        Linear::new(matrix).forward_one_into(&self.input, &mut self.output)?;
        if probabilities {
            ops::softmax(&mut self.output, n)?;
        }
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn simd() -> bool {
    backend() == Backend::WasmSimd128
}

#[unsafe(no_mangle)]
pub extern "C" fn setup(kind: u32, rows: usize, cols: usize) -> usize {
    let Some(model) = Model::new(kind, rows, cols) else {
        return 0;
    };
    let bytes = model.weights.len();
    MODEL.with_borrow_mut(|state| *state = Some(model));
    bytes
}

#[unsafe(no_mangle)]
pub extern "C" fn weights_ptr() -> *mut u8 {
    MODEL.with_borrow_mut(|state| {
        state
            .as_mut()
            .map_or(std::ptr::null_mut(), |m| m.weights.as_mut_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn input_ptr() -> *mut f32 {
    MODEL.with_borrow_mut(|state| {
        state
            .as_mut()
            .map_or(std::ptr::null_mut(), |m| m.input.as_mut_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn output_ptr() -> *const f32 {
    MODEL.with_borrow(|state| {
        state
            .as_ref()
            .map_or(std::ptr::null(), |m| m.output.as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn infer(probabilities: u32) -> bool {
    MODEL.with_borrow_mut(|state| {
        state
            .as_mut()
            .is_some_and(|model| model.run(probabilities != 0).is_ok())
    })
}
