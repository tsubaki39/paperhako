use crate::{Error, Result};
use core::fmt;

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
mod worker;
#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
pub(crate) use parallel::{Team, Work};

/// A reusable group of inference workers including the calling thread.
///
/// The default pool runs on the caller alone. Enable the `parallel` feature
/// on a native target and attach a pool to [`crate::Linear::with_thread_pool`]
/// to distribute large projections. Small or contended jobs can run serially.
///
/// ```
/// use paperhako::{Linear, ThreadPool};
///
/// let pool = ThreadPool::new(2)?;
/// let layer = Linear::from_rows(&[[1., 2.]])?.with_thread_pool(&pool);
/// assert_eq!(layer.forward(&[1., 1.])?, [3.]);
/// # Ok::<(), paperhako::Error>(())
/// ```
#[derive(Default)]
pub struct ThreadPool {
    #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
    helpers: usize,
    #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
    slots: std::sync::Mutex<Vec<worker::Worker>>,
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads())
            .finish()
    }
}

impl ThreadPool {
    /// Requests up to `threads` participants, including the calling thread.
    ///
    /// Without `parallel` or on WebAssembly, positive requests produce a
    /// single-thread pool. Zero threads, failed allocation and worker startup
    /// failures return errors.
    pub fn new(threads: usize) -> Result<Self> {
        if threads == 0 {
            return Err(Error::Invalid("thread count must be positive"));
        }
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        if threads > 1 {
            let helpers = threads - 1;
            let mut slots = Vec::new();
            slots
                .try_reserve_exact(helpers)
                .map_err(|_| Error::Allocation)?;
            for _ in 0..helpers {
                slots.push(worker::Worker::spawn()?);
            }
            return Ok(Self {
                helpers,
                slots: slots.into(),
            });
        }
        Ok(Self::default())
    }

    /// Maximum parallelism of this pool, always at least one.
    pub fn num_threads(&self) -> usize {
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        return self.helpers + 1;
        #[cfg(not(all(feature = "parallel", not(target_family = "wasm"))))]
        1
    }

    /// Runs `f` on the caller, lowering the scheduling threshold for a
    /// sequence of operations already configured to use this pool.
    ///
    /// Layers still need [`crate::Linear::with_thread_pool`]. This hint
    /// applies only for the dynamic extent of `f`.
    pub fn install<R>(&self, f: impl FnOnce() -> R) -> R {
        #[cfg(all(feature = "parallel", not(target_family = "wasm")))]
        let _scope = parallel::Scope::enter(self);
        f()
    }
}

#[cfg(all(feature = "parallel", not(target_family = "wasm")))]
mod parallel {
    use super::{ThreadPool, worker::Worker};
    use std::cell::Cell;
    use std::sync::{MutexGuard, TryLockError};

    // Size tasks by multiply-adds. Waking the pool has a fixed cost, paid
    // once per projection regardless of how many workers share the result.
    const WORKER_GRAIN: usize = 32 * 1024;
    const MIN_POOL_WORK: usize = 4 * WORKER_GRAIN;

    thread_local! {
        static CURRENT: Cell<*const ThreadPool> = const { Cell::new(core::ptr::null()) };
    }

    // Only the scheduling hint is scoped. Individual operators borrow
    // workers for their own duration and the caller never migrates.
    pub(super) struct Scope(*const ThreadPool);

    impl Scope {
        pub(super) fn enter(pool: &ThreadPool) -> Self {
            Self(CURRENT.replace(pool))
        }
    }

    impl Drop for Scope {
        fn drop(&mut self) {
            CURRENT.set(self.0);
        }
    }

    pub(crate) struct Work<'a> {
        pub(crate) pool: &'a ThreadPool,
        macs: usize,
        tasks: usize,
    }

    impl<'a> Work<'a> {
        pub(crate) fn new(pool: &'a ThreadPool, macs: usize, parts: usize) -> Option<Self> {
            let tasks = parts.min(pool.num_threads()).min(macs / WORKER_GRAIN);
            (tasks > 1).then_some(Self { pool, macs, tasks })
        }

        pub(crate) fn schedule(self) -> Option<Schedule<'a>> {
            if self.macs < MIN_POOL_WORK && !core::ptr::eq(CURRENT.get(), self.pool) {
                return None;
            }
            // A concurrent or nested call can always make progress serially.
            // A panicking branch joins its sibling before releasing the guard.
            let slots = match self.pool.slots.try_lock() {
                Ok(slots) => slots,
                Err(TryLockError::WouldBlock) => return None,
                Err(TryLockError::Poisoned(error)) => error.into_inner(),
            };
            Some(Schedule {
                slots,
                tasks: self.tasks,
            })
        }
    }

    pub(crate) struct Schedule<'a> {
        slots: MutexGuard<'a, Vec<Worker>>,
        tasks: usize,
    }

    impl Schedule<'_> {
        pub(crate) fn run(mut self, f: impl FnOnce(Team<'_>)) {
            f(Team(&mut self.slots[..self.tasks - 1]));
        }
    }

    // Each subtree owns a disjoint set of workers plus its calling thread.
    pub(crate) struct Team<'a>(&'a mut [Worker]);

    impl Team<'_> {
        pub(crate) fn len(&self) -> usize {
            self.0.len() + 1
        }

        pub(crate) fn take(self, tasks: usize) -> Self {
            Self(&mut self.0[..tasks - 1])
        }

        pub(crate) fn split_point(&self, len: usize, align: usize) -> usize {
            let blocks = len / align;
            let tasks = self.len();
            let left = tasks / 2;
            (blocks / tasks * left + left.min(blocks % tasks)) * align
        }

        pub(crate) fn join(self, left: impl FnOnce(Team<'_>), right: impl FnOnce(Team<'_>) + Send) {
            let (a, rest) = self.0.split_at_mut(self.len() / 2 - 1);
            let (worker, b) = rest.split_first_mut().unwrap();
            worker.join(|| left(Team(a)), || right(Team(b)));
        }
    }
}
