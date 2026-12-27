use crate::{Error, Result};
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{
    AtomicPtr, AtomicU8,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

// IDLE -> QUEUED -> RUNNING -> IDLE. Either side can sleep while
// waiting for its peer. Only the submitter can withdraw a queued job.
const IDLE: u8 = 0;
const PARKED: u8 = 1;
const QUEUED: u8 = 2;
const RUNNING: u8 = 3;
const JOINING: u8 = 4;
const STOP: u8 = 5;
const SPIN_LIMIT: Duration = Duration::from_micros(4);

type Job<'a> = &'a mut (dyn FnMut() + Send + 'a);

#[derive(Default)]
#[repr(align(64))]
struct Slot {
    state: AtomicU8,
    job: AtomicPtr<()>,
    gate: Mutex<()>,
    wake: Condvar,
}

impl Slot {
    fn wait(&self, active: u8, sleeping: u8) -> u8 {
        let state = self.state.load(Acquire);
        if state != active {
            return state;
        }
        // Adjacent operators often arrive back to back. Bound the wait
        // in time since spin_loop costs vary widely between CPUs.
        let start = Instant::now();
        while start.elapsed() < SPIN_LIMIT {
            for _ in 0..8 {
                std::hint::spin_loop();
                let state = self.state.load(Acquire);
                if state != active {
                    return state;
                }
            }
        }
        thread::yield_now();
        let guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(state) = self
            .state
            .compare_exchange(active, sleeping, AcqRel, Acquire)
        {
            return state;
        }
        let _guard = self
            .wake
            .wait_while(guard, |_| self.state.load(Acquire) == sleeping)
            .unwrap_or_else(|e| e.into_inner());
        self.state.load(Acquire)
    }

    fn signal(&self, next: u8, sleeping: u8) {
        if self.state.swap(next, AcqRel) == sleeping {
            // Pair with the transition to sleep to avoid a lost wakeup.
            let _guard = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
    }

    #[allow(unsafe_code)]
    fn serve(&self) {
        while self.wait(IDLE, PARKED) != STOP {
            if self
                .state
                .compare_exchange(QUEUED, RUNNING, Acquire, Relaxed)
                .is_err()
            {
                continue;
            }
            let job = self.job.load(Relaxed).cast::<Job<'_>>();
            // SAFETY: Worker::join publishes an exclusive Send borrow before
            // QUEUED. Only the winner of the CAS can call it. The submitter
            // keeps the job alive until it observes our release of IDLE
            // (or the subsequent PARKED), even if either branch panics.
            unsafe { (*job)() };
            self.signal(IDLE, JOINING);
        }
    }
}

pub(super) struct Worker {
    slot: Arc<Slot>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Worker {
    pub(super) fn spawn() -> Result<Self> {
        let slot = Arc::new(Slot::default());
        let child = slot.clone();
        let handle = thread::Builder::new()
            .spawn(move || child.serve())
            .map_err(|_| Error::ThreadPoolBuild)?;
        Ok(Self {
            slot,
            handle: Some(handle),
        })
    }

    pub(super) fn join(&mut self, local: impl FnOnce(), remote: impl FnOnce() + Send) {
        let mut result = Ok(());
        let mut work = Some(remote);
        let mut job: Job<'_> = &mut || {
            result = panic::catch_unwind(AssertUnwindSafe(|| work.take().unwrap()()));
        };

        // Task panics are propagated after both branches finish. If the
        // synchronization itself ever unwinds, the stack cannot be released.
        struct AbortOnDrop;
        impl Drop for AbortOnDrop {
            fn drop(&mut self) {
                std::process::abort()
            }
        }
        let guard = AbortOnDrop;
        self.slot.job.store((&raw mut job).cast(), Relaxed);
        self.slot.signal(QUEUED, PARKED);
        let here = panic::catch_unwind(AssertUnwindSafe(local));
        // If the helper has not started (e.g. a busy host), finish here.
        let state = &self.slot.state;
        if state.load(Relaxed) == QUEUED
            && state
                .compare_exchange(QUEUED, IDLE, AcqRel, Relaxed)
                .is_ok()
        {
            job();
        } else {
            self.slot.wait(RUNNING, JOINING);
        }
        core::mem::forget(guard);
        if let Err(err) = here.and(result) {
            panic::resume_unwind(err);
        }
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.slot.signal(STOP, PARKED);
        let _ = self.handle.take().unwrap().join();
    }
}

#[test]
fn join_waits_for_both_branches_before_propagating_panics() {
    let mut worker = Worker::spawn().unwrap();
    let started = std::sync::Barrier::new(2);
    let mut count = 0;
    for fail_remote in [false, true] {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            worker.join(
                || {
                    started.wait();
                    assert!(fail_remote);
                },
                || {
                    started.wait();
                    count += 1;
                    assert!(!fail_remote);
                },
            );
        }));
        assert!(result.is_err());
    }
    worker.join(|| {}, || count += 1);
    assert_eq!(count, 3);
}
