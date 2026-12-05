//! A tiny fork-join pool built on `std::thread::scope`.
//!
//! [`with_pool`] spawns `threads - 1` scoped workers once per model run; the
//! calling thread is the remaining participant. Every parallel region
//! ([`Par::run`]) publishes a job (a borrowed closure plus a task counter),
//! bumps an epoch and then works on the job itself; workers that notice the
//! new epoch pull task indices from the shared counter. The caller returns
//! only after every worker has checked out of the job, which is what makes
//! lending a stack closure to other threads sound. Idle workers spin briefly
//! (regions inside one run follow each other closely) and then park on a
//! condition variable, so a pool never burns CPU between runs.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// Number of spin iterations a worker waits for new work before parking.
const SPIN_ITERS: u32 = 1 << 15;

/// One parallel region: `f(i)` for `i in 0..n`.
struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
    next: AtomicUsize,
    panicked: AtomicBool,
}

impl Job<'_> {
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            if catch_unwind(AssertUnwindSafe(|| (self.f)(i))).is_err() {
                self.panicked.store(true, Ordering::Relaxed);
                // Stop handing out further tasks.
                self.next.store(self.n, Ordering::Relaxed);
                return;
            }
        }
    }
}

struct Shared {
    epoch: AtomicU64,
    /// The current job, type-erased to `'static` (see `Par::run`).
    job: AtomicPtr<Job<'static>>,
    checked_out: AtomicUsize,
    /// Set while a region is in flight; nested regions run serially.
    busy: AtomicBool,
    shutdown: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    workers: usize,
}

impl Shared {
    fn wake_all(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    fn worker(&self) {
        let mut seen = 0u64;
        loop {
            // Wait for a new epoch.
            let mut spins = 0u32;
            loop {
                if self.shutdown.load(Ordering::Acquire) {
                    return;
                }
                if self.epoch.load(Ordering::Acquire) != seen {
                    break;
                }
                if spins < SPIN_ITERS {
                    spins += 1;
                    std::hint::spin_loop();
                    continue;
                }
                let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.sleepers.fetch_add(1, Ordering::SeqCst);
                while self.epoch.load(Ordering::SeqCst) == seen
                    && !self.shutdown.load(Ordering::SeqCst)
                {
                    g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                self.sleepers.fetch_sub(1, Ordering::SeqCst);
                drop(g);
                spins = 0;
            }
            seen = self.epoch.load(Ordering::Acquire);
            let ptr = self.job.load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: the publishing thread keeps the job alive until this
                // worker increments `checked_out` below (`Par::run` waits for
                // all workers before returning), and the epoch we observed was
                // published after the pointer (release/acquire).
                let job = unsafe { &*ptr };
                job.work();
            }
            self.checked_out.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// Handle used by operators to run parallel loops.
pub(crate) struct Par<'s> {
    shared: Option<&'s Shared>,
    threads: usize,
}

impl Par<'_> {
    /// A handle that runs everything on the calling thread.
    pub fn serial() -> Par<'static> {
        Par { shared: None, threads: 1 }
    }

    /// Number of threads that participate in parallel regions.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `f(i)` for every `i in 0..n`, distributing indices dynamically
    /// over the pool, and returns when all calls have finished. A panic in
    /// any call is propagated after the region has drained.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let shared = match self.shared {
            Some(s) if n > 1 && !s.busy.swap(true, Ordering::Acquire) => s,
            _ => {
                (0..n).for_each(f);
                return;
            }
        };
        let job = Job { f, n, next: AtomicUsize::new(0), panicked: AtomicBool::new(false) };
        let ptr: *const Job<'_> = &job;
        shared.checked_out.store(0, Ordering::Relaxed);
        // Erase the lifetime: workers only dereference the pointer while this
        // function is blocked below, i.e. while `job` and `f` are alive.
        shared.job.store(ptr.cast_mut().cast::<Job<'static>>(), Ordering::Release);
        shared.epoch.fetch_add(1, Ordering::SeqCst);
        shared.wake_all();
        job.work();
        let mut spins = 0u32;
        while shared.checked_out.load(Ordering::Acquire) < shared.workers {
            if spins < SPIN_ITERS {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        shared.job.store(std::ptr::null_mut(), Ordering::Release);
        shared.busy.store(false, Ordering::Release);
        if job.panicked.load(Ordering::Relaxed) {
            resume_unwind(Box::new("panic in a parallel task"));
        }
    }

    /// Splits `0..len` into at most `threads * oversub` contiguous chunks of
    /// at least `min_chunk` items and runs `f(range)` for each in parallel.
    pub fn for_ranges(
        &self,
        len: usize,
        min_chunk: usize,
        f: &(dyn Fn(std::ops::Range<usize>) + Sync),
    ) {
        if len == 0 {
            return;
        }
        let max_chunks = (len / min_chunk.max(1)).max(1);
        let chunks = (self.threads * 4).min(max_chunks);
        if chunks <= 1 {
            f(0..len);
            return;
        }
        let step = len.div_ceil(chunks);
        self.run(len.div_ceil(step), &|c| {
            let s = c * step;
            f(s..(s + step).min(len));
        });
    }
}

/// Signals shutdown when dropped, also when the body panics.
struct ShutdownGuard<'a>(&'a Shared);

impl Drop for ShutdownGuard<'_> {
    fn drop(&mut self) {
        self.0.shutdown.store(true, Ordering::SeqCst);
        let _g = self.0.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.0.cv.notify_all();
    }
}

/// Runs `body` with a pool of `threads` participants (including the caller).
pub(crate) fn with_pool<R>(threads: usize, body: impl FnOnce(&Par<'_>) -> R) -> R {
    if threads <= 1 {
        return body(&Par::serial());
    }
    let shared = Shared {
        epoch: AtomicU64::new(0),
        job: AtomicPtr::new(std::ptr::null_mut()),
        checked_out: AtomicUsize::new(0),
        busy: AtomicBool::new(false),
        shutdown: AtomicBool::new(false),
        sleepers: AtomicUsize::new(0),
        lock: Mutex::new(()),
        cv: Condvar::new(),
        workers: threads - 1,
    };
    std::thread::scope(|s| {
        for _ in 0..threads - 1 {
            s.spawn(|| shared.worker());
        }
        let _guard = ShutdownGuard(&shared);
        body(&Par { shared: Some(&shared), threads })
    })
}

/// A raw pointer that may be shared across the threads of a parallel region
/// whose tasks write disjoint parts of one buffer.
#[derive(Clone, Copy)]
pub(crate) struct SyncPtr<T>(pub *mut T);

// SAFETY: users only dereference disjoint ranges from different tasks; the
// pointer itself is just an address.
unsafe impl<T> Send for SyncPtr<T> {}
// SAFETY: see above.
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> Self {
        Self(s.as_mut_ptr())
    }

    /// The raw pointer (a method, so closures capture the `Sync` wrapper
    /// rather than the bare pointer field).
    #[inline]
    pub fn get(&self) -> *mut T {
        self.0
    }

    /// Reborrows `len` elements starting at `off`.
    ///
    /// # Safety
    /// The range must lie inside the original slice and must not overlap any
    /// range used concurrently by another task.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &mut [T] {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_index_once() {
        for threads in [1, 2, 4] {
            with_pool(threads, |par| {
                for n in [0usize, 1, 3, 100, 1000] {
                    let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    par.run(n, &|i| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    });
                    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                }
                // Nested regions run serially instead of deadlocking.
                let nested = AtomicUsize::new(0);
                par.run(8, &|_| {
                    par.run(8, &|_| {
                        nested.fetch_add(1, Ordering::Relaxed);
                    });
                });
                assert_eq!(nested.load(Ordering::Relaxed), 64);
                let sum = AtomicUsize::new(0);
                par.for_ranges(1000, 7, &|r| {
                    sum.fetch_add(r.len(), Ordering::Relaxed);
                });
                assert_eq!(sum.load(Ordering::Relaxed), 1000);
            });
        }
    }

    #[test]
    fn propagates_panics() {
        let r = catch_unwind(|| {
            with_pool(3, |par| {
                par.run(64, &|i| {
                    if i == 17 {
                        panic!("boom");
                    }
                });
            })
        });
        assert!(r.is_err());
    }
}
