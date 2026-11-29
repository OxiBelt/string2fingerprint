//! Runs CPU-bound work in the polling task or on Tokio's blocking pool.

use core::fmt;
use core::future::Future;
use core::mem;
use core::pin::Pin;
use core::task::{Context, Poll, ready};
use std::collections::VecDeque;
use std::panic;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;

use ::tokio::runtime::Handle;
use ::tokio::sync::{OwnedSemaphorePermit, Semaphore};
use ::tokio::task::{JoinHandle, coop};

/// How many jobs of one handle, and of everything made from it, occupy
/// Tokio's blocking pool at once: running there or queued for a thread.
///
/// Clones share the count. A job takes a place when it is handed to the
/// pool and gives it back when its work ends or is dropped unrun.
#[derive(Clone)]
pub(crate) struct OffloadLimit {
    jobs: usize,
    places: Arc<Semaphore>,
}

impl OffloadLimit {
    /// A limit of `jobs` at once. 0 counts as 1, so that work still
    /// progresses, and more than [`Semaphore::MAX_PERMITS`], which no pool
    /// reaches, as that.
    pub(crate) fn new(jobs: usize) -> Self {
        let jobs = jobs.clamp(1, Semaphore::MAX_PERMITS);
        Self {
            jobs,
            places: Arc::new(Semaphore::new(jobs)),
        }
    }

    /// Returns the number of jobs that may occupy the pool at once.
    pub(crate) const fn jobs(&self) -> usize {
        self.jobs
    }
}

/// A limit of [`thread::available_parallelism`] jobs, or 1 when it is
/// unknown: CPU-bound work gains nothing from more threads than CPUs.
impl Default for OffloadLimit {
    fn default() -> Self {
        Self::new(thread::available_parallelism().map_or(1, usize::from))
    }
}

/// Shows the limit, which nothing derived from the input changes.
impl fmt::Debug for OffloadLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OffloadLimit")
            .field("jobs", &self.jobs)
            .finish_non_exhaustive()
    }
}

/// Work that a [`Job`] runs once.
type Work<O> = Box<dyn FnOnce() -> O + Send>;

/// The work of a job on the blocking pool, until a thread of the pool
/// takes it, and the place under the offload limit that the job holds, if
/// any.
struct Pending<O> {
    work: Option<Work<O>>,
    place: Option<OwnedSemaphorePermit>,
}

/// Holds the work of a job on the blocking pool until a thread of the pool
/// takes it. If the runtime shuts down first, the pool drops its closure
/// without running it and the work is still here.
type Slot<O> = Arc<Mutex<Pending<O>>>;

/// Locks `slot`. No code panics while holding the lock, so a poisoned lock
/// still holds a consistent value.
fn lock<O>(slot: &Slot<O>) -> MutexGuard<'_, Pending<O>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Takes the work out of `slot`, with its place. The caller drops the place
/// after the lock is released.
fn take<O>(slot: &Slot<O>) -> Option<(Work<O>, Option<OwnedSemaphorePermit>)> {
    let mut pending = lock(slot);
    let place = pending.place.take();
    pending.work.take().map(|work| (work, place))
}

/// Runs the work in `slot` in the calling thread, after giving its place
/// back: the pool cancelled the work because its runtime shut down.
fn run_here<O>(slot: &Slot<O>) -> O {
    let (work, place) = take(slot).expect("`Job` polled after completion");
    drop(place);
    work()
}

/// Hands the work in `slot` to the blocking pool of `runtime`. The thread
/// that takes it holds the place of the work until the work ends, so a job
/// dropped after its work started keeps the place meanwhile.
fn start<O: Send + 'static>(runtime: &Handle, slot: &Slot<O>) -> JoinHandle<Option<O>> {
    let shared = Arc::clone(slot);
    runtime.spawn_blocking(move || {
        let (work, place) = take(&shared)?;
        let output = work();
        drop(place);
        Some(output)
    })
}

/// A future that runs some work and returns its result.
///
/// Work on the blocking pool starts when the job is created, or, when its
/// offload limit is reached, as soon as another job of the limit gives its
/// place back, whether or not the job is polled meanwhile. It goes on if
/// the job is dropped after a thread of the pool took it; its result is
/// then discarded. Dropping the job before that drops the work unrun and
/// gives its place back. Work in the polling task runs at the first poll
/// that the task's cooperative budget allows, and takes no place.
pub(crate) struct Job<O> {
    state: State<O>,
}

enum State<O> {
    /// Runs in the polling task. The mutex makes the job `Sync`; it is only
    /// reached through `&mut`, with [`Mutex::get_mut`], so it never locks.
    Inline(Mutex<Option<Work<O>>>),
    /// Waits for a place under the offload limit in a task of the runtime,
    /// which hands the work to the blocking pool once it has one and
    /// returns the handle of that work.
    Waiting {
        starter: JoinHandle<Option<JoinHandle<Option<O>>>>,
        slot: Slot<O>,
    },
    /// Runs on the blocking pool of a runtime.
    Blocking {
        handle: JoinHandle<Option<O>>,
        slot: Slot<O>,
    },
}

impl<O: Send + 'static> Job<O> {
    /// Runs `work` in the polling task when `cost` is at most
    /// `inline_limit`, and on the blocking pool within `limit` otherwise.
    pub(crate) fn sized(
        cost: usize,
        inline_limit: usize,
        limit: &OffloadLimit,
        work: impl FnOnce() -> O + Send + 'static,
    ) -> Self {
        if cost <= inline_limit {
            Self::inline(work)
        } else {
            Self::limited(limit, work)
        }
    }

    /// Runs `work` in the polling task.
    pub(crate) fn inline(work: impl FnOnce() -> O + Send + 'static) -> Self {
        Self {
            state: State::Inline(Mutex::new(Some(Box::new(work)))),
        }
    }

    /// Starts `work` on the blocking pool of the current runtime, bounded
    /// by the pool alone, or runs it in the polling task when the caller is
    /// outside a runtime.
    pub(crate) fn blocking(work: impl FnOnce() -> O + Send + 'static) -> Self {
        Self::offload(None, Box::new(work))
    }

    /// Starts `work` on the blocking pool of the current runtime once it
    /// has a place under `limit`, or runs it in the polling task when the
    /// caller is outside a runtime.
    pub(crate) fn limited(limit: &OffloadLimit, work: impl FnOnce() -> O + Send + 'static) -> Self {
        Self::offload(Some(limit), Box::new(work))
    }

    fn offload(limit: Option<&OffloadLimit>, work: Work<O>) -> Self {
        let Ok(runtime) = Handle::try_current() else {
            return Self {
                state: State::Inline(Mutex::new(Some(work))),
            };
        };
        let place = match limit {
            None => None,
            Some(limit) => match Arc::clone(&limit.places).try_acquire_owned() {
                Ok(place) => Some(place),
                Err(_) => return Self::wait(&runtime, Arc::clone(&limit.places), work),
            },
        };
        let slot = Arc::new(Mutex::new(Pending {
            work: Some(work),
            place,
        }));
        let handle = start(&runtime, &slot);
        Self {
            state: State::Blocking { handle, slot },
        }
    }

    /// Spawns a task on `runtime` that waits for a place in `places` and
    /// then hands `work` to the blocking pool. The task holds no thread of
    /// the pool while it waits, and needs no poll of the job to go on, so
    /// a job that its owner does not poll for a while, such as the job of
    /// a stream between two writes, does not hold a place unused. The
    /// semaphore gives places in the order of the waits.
    fn wait(runtime: &Handle, places: Arc<Semaphore>, work: Work<O>) -> Self {
        let slot = Arc::new(Mutex::new(Pending {
            work: Some(work),
            place: None,
        }));
        let shared = Arc::clone(&slot);
        let pool = runtime.clone();
        let starter = runtime.spawn(async move {
            // The semaphore is never closed.
            let place = places.acquire_owned().await.ok()?;
            {
                let mut pending = lock(&shared);
                // Without work the job was dropped: the place goes back
                // when this returns, after the lock.
                pending.work.as_ref()?;
                pending.place = Some(place);
            }
            Some(start(&pool, &shared))
        });
        Self {
            state: State::Waiting { starter, slot },
        }
    }
}

// No field is pinned: the job only moves its output out.
impl<O> Unpin for Job<O> {}

impl<O> Drop for Job<O> {
    /// Drops work that no thread of the pool took yet, with its place, so
    /// that work for a caller that went away does not hold the pool, and
    /// stops waiting for a place.
    fn drop(&mut self) {
        match &self.state {
            State::Inline(_) => {}
            State::Waiting { starter, slot } => {
                drop(take(slot));
                starter.abort();
            }
            State::Blocking { slot, .. } => drop(take(slot)),
        }
    }
}

impl<O: Send + 'static> Future for Job<O> {
    type Output = O;

    /// # Panics
    ///
    /// When the work panicked, with its payload, and when polled after it
    /// returned its result.
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<O> {
        let this = self.get_mut();
        loop {
            match &mut this.state {
                State::Inline(work) => {
                    let coop = ready!(coop::poll_proceed(cx));
                    let work = work
                        .get_mut()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                        .expect("`Job` polled after completion");
                    coop.made_progress();
                    return Poll::Ready(work());
                }
                State::Waiting { starter, slot } => {
                    match ready!(Pin::new(starter).poll(cx)) {
                        Ok(Some(handle)) => {
                            let slot = Arc::clone(slot);
                            this.state = State::Blocking { handle, slot };
                        }
                        Err(error) if error.is_panic() => panic::resume_unwind(error.into_panic()),
                        // The runtime shut down before the work had a
                        // place, so it is still in the slot: run it here.
                        _ => return Poll::Ready(run_here(slot)),
                    }
                }
                State::Blocking { handle, slot } => {
                    let result = ready!(Pin::new(handle).poll(cx));
                    return Poll::Ready(match result {
                        Ok(Some(output)) => output,
                        Err(error) if error.is_panic() => panic::resume_unwind(error.into_panic()),
                        // The runtime shut down before a thread of the pool
                        // took the work, so it is still in the slot: run it
                        // here.
                        _ => run_here(slot),
                    });
                }
            }
        }
    }
}

/// The future of some scoring, deciding, or loading, which runs in the
/// polling task or on Tokio's blocking pool. See the [module
/// documentation](super#where-work-runs).
///
/// It owns its input and borrows nothing, and is `Send`, `Sync`, and
/// `Unpin` when its output is `Send`. Dropping it before a thread of the
/// pool took its work drops the work unrun and gives its place under the
/// [offload limit](super::AsyncScorer::with_offload_limit) back; work that
/// started finishes, holding its place, and its result is dropped.
#[must_use = "futures do nothing unless polled; work on the blocking pool is dropped with them"]
pub struct Offload<T> {
    job: Job<T>,
}

impl<T> Offload<T> {
    pub(crate) const fn new(job: Job<T>) -> Self {
        Self { job }
    }
}

/// Shows nothing derived from the input.
impl<T> fmt::Debug for Offload<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Offload").finish_non_exhaustive()
    }
}

impl<T: Send + 'static> Future for Offload<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        Pin::new(&mut self.job).poll(cx)
    }
}

/// The future of a batch scored or decided in several jobs on Tokio's
/// blocking pool at once, which returns the results in input order.
///
/// Each job takes a place under the [offload
/// limit](super::AsyncScorer::with_offload_limit) of its own, so a batch of
/// more jobs than the limit runs as places free. It is `Send` and `Unpin`
/// when its items are `Send`, `Sync` when they are also `Sync`, and drops
/// work as [`Offload`] does.
#[must_use = "futures do nothing unless polled; work on the blocking pool is dropped with them"]
pub struct Parallel<T> {
    /// The jobs whose results are not in `results` yet, in input order.
    jobs: VecDeque<Job<Vec<T>>>,
    results: Vec<T>,
}

impl<T> Parallel<T> {
    pub(crate) fn new(jobs: Vec<Job<Vec<T>>>) -> Self {
        Self {
            jobs: jobs.into(),
            results: Vec::new(),
        }
    }
}

// No field is pinned: the future only moves the results out.
impl<T> Unpin for Parallel<T> {}

/// Shows the progress and nothing derived from the input.
impl<T> fmt::Debug for Parallel<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Parallel")
            .field("pending_jobs", &self.jobs.len())
            .finish_non_exhaustive()
    }
}

impl<T: Send + 'static> Future for Parallel<T> {
    type Output = Vec<T>;

    /// Waits for the jobs in input order. A job that waits for a place
    /// gets it without being polled, so waiting for an earlier job holds
    /// none of the later ones back.
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<T>> {
        let this = self.get_mut();
        while let Some(job) = this.jobs.front_mut() {
            let share = ready!(Pin::new(job).poll(cx));
            this.jobs.pop_front();
            if this.results.is_empty() {
                this.results = share;
            } else {
                this.results.extend(share);
            }
        }
        Poll::Ready(mem::take(&mut this.results))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    fn runtime() -> ::tokio::runtime::Runtime {
        ::tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime starts")
    }

    /// Lets the other tasks of a current-thread runtime run.
    async fn let_tasks_run() {
        for _ in 0..16 {
            ::tokio::task::yield_now().await;
        }
    }

    /// Returns work that reports its start on `started` and then blocks
    /// until the sender of `release` is dropped.
    fn gated(started: mpsc::Sender<()>, release: mpsc::Receiver<()>) -> impl FnOnce() + Send {
        move || {
            let _ = started.send(());
            let _ = release.recv();
        }
    }

    fn free_places(limit: &OffloadLimit) -> usize {
        limit.places.available_permits()
    }

    #[test]
    fn inline_work_runs_in_the_polling_thread() {
        let caller = thread::current().id();
        let job = Job::sized(4, 4, &OffloadLimit::new(1), move || {
            thread::current().id() == caller
        });
        assert!(runtime().block_on(job));
    }

    #[test]
    fn large_work_runs_on_the_blocking_pool() {
        let caller = thread::current().id();
        let limit = OffloadLimit::new(1);
        let job = runtime().block_on(async move {
            Job::sized(5, 4, &limit, move || thread::current().id() != caller).await
        });
        assert!(job);
    }

    #[test]
    fn blocking_work_outside_a_runtime_runs_when_polled() {
        let caller = thread::current().id();
        // Created outside any runtime, then polled inside one.
        let job = Job::blocking(move || thread::current().id() == caller);
        assert!(runtime().block_on(job));
    }

    #[test]
    fn work_survives_a_runtime_that_shut_down() {
        let caller = thread::current().id();
        let shut_down = runtime();
        let handle = shut_down.handle().clone();
        drop(shut_down);
        // The pool of a runtime that shut down cancels the job at once.
        let job = {
            let _context = handle.enter();
            Job::blocking(move || thread::current().id() == caller)
        };
        assert!(matches!(job.state, State::Blocking { .. }));
        // Awaiting it runs the work here.
        assert!(runtime().block_on(job));
    }

    #[test]
    fn dropping_a_queued_job_drops_its_work() {
        let runtime = ::tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .expect("a runtime starts");
        let (release, wait) = mpsc::channel::<()>();
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        runtime.block_on(async move {
            // Occupy the only thread of the pool, so the next job queues.
            let busy = Job::blocking(move || {
                let _ = wait.recv();
            });
            drop(Job::blocking(move || flag.store(true, Ordering::SeqCst)));
            drop(release);
            busy.await;
            // The queued closure ran after the busy one and found no work.
            Job::blocking(|| ()).await;
        });
        assert!(!ran.load(Ordering::SeqCst));
    }

    #[test]
    fn futures_are_send_sync_and_unpin() {
        fn check<T: Send + Sync + Unpin + 'static>() {}
        check::<Offload<u8>>();
        check::<Parallel<u8>>();
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn a_panic_of_the_work_reaches_the_caller() {
        runtime().block_on(async { Job::blocking(|| -> u8 { panic!("boom") }).await });
    }

    #[test]
    fn a_limit_allows_at_least_one_job() {
        assert_eq!(OffloadLimit::new(0).jobs(), 1);
        assert_eq!(free_places(&OffloadLimit::new(0)), 1);
        assert_eq!(OffloadLimit::new(3).jobs(), 3);
        assert_eq!(OffloadLimit::new(usize::MAX).jobs(), Semaphore::MAX_PERMITS);
        let default = OffloadLimit::default();
        assert_eq!(
            default.jobs(),
            thread::available_parallelism().map_or(1, usize::from)
        );
        // Clones share the places.
        let clone = default.clone();
        assert!(Arc::ptr_eq(&default.places, &clone.places));
        assert!(!Arc::ptr_eq(
            &default.places,
            &OffloadLimit::default().places
        ));
        assert_eq!(
            format!("{:?}", OffloadLimit::new(2)),
            "OffloadLimit { jobs: 2, .. }"
        );
    }

    #[test]
    fn a_job_over_the_limit_starts_when_a_place_frees() {
        let limit = OffloadLimit::new(1);
        let first_ended = Arc::new(AtomicBool::new(false));
        runtime().block_on(async {
            let (started, first_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let ended = Arc::clone(&first_ended);
            let gate = gated(started, wait);
            let first = Job::limited(&limit, move || {
                gate();
                ended.store(true, Ordering::SeqCst);
            });
            assert!(matches!(first.state, State::Blocking { .. }));
            first_started.recv().expect("the first job starts");
            let ended = Arc::clone(&first_ended);
            let second = Job::limited(&limit, move || ended.load(Ordering::SeqCst));
            assert!(matches!(second.state, State::Waiting { .. }));
            // Without the limit, the pool would run the second job now and
            // it would see the first one running.
            thread::sleep(Duration::from_millis(50));
            let_tasks_run().await;
            assert_eq!(free_places(&limit), 0);
            drop(release);
            first.await;
            assert!(second.await, "the second job started after the first ended");
        });
        assert_eq!(free_places(&limit), 1);
    }

    #[test]
    fn a_waiting_job_that_is_dropped_waits_no_more() {
        let limit = OffloadLimit::new(1);
        let ran = Arc::new(AtomicBool::new(false));
        runtime().block_on(async {
            let (started, first_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let first = Job::limited(&limit, gated(started, wait));
            first_started.recv().expect("the first job starts");
            let flag = Arc::clone(&ran);
            let second = Job::limited(&limit, move || flag.store(true, Ordering::SeqCst));
            // The second job waits in the semaphore, then stops waiting.
            let_tasks_run().await;
            drop(second);
            let_tasks_run().await;
            drop(release);
            first.await;
            let_tasks_run().await;
            assert_eq!(free_places(&limit), 1);
            // The next job takes the place at once.
            let third = Job::limited(&limit, || 3);
            assert!(matches!(third.state, State::Blocking { .. }));
            assert_eq!(third.await, 3);
        });
        assert!(!ran.load(Ordering::SeqCst));
    }

    #[test]
    fn a_queued_job_that_is_dropped_gives_its_place_back_at_once() {
        let runtime = ::tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .build()
            .expect("a runtime starts");
        let limit = OffloadLimit::new(1);
        runtime.block_on(async {
            // Occupy the only thread of the pool, outside the limit, so the
            // jobs of the limit queue.
            let (started, busy_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let busy = Job::blocking(gated(started, wait));
            busy_started.recv().expect("the busy job starts");

            let queued = Job::limited(&limit, || ());
            assert!(matches!(queued.state, State::Blocking { .. }));
            assert_eq!(free_places(&limit), 0);
            drop(queued);
            assert_eq!(free_places(&limit), 1);

            // A job that waited, got its place, and was queued, too.
            let held = Arc::clone(&limit.places)
                .try_acquire_owned()
                .expect("a free place");
            let waited = Job::limited(&limit, || ());
            assert!(matches!(waited.state, State::Waiting { .. }));
            drop(held);
            let_tasks_run().await;
            assert_eq!(free_places(&limit), 0);
            drop(waited);
            assert_eq!(free_places(&limit), 1);

            drop(release);
            busy.await;
        });
    }

    #[test]
    fn a_running_job_that_is_dropped_keeps_its_place_until_its_work_ends() {
        let limit = OffloadLimit::new(1);
        let first_ended = Arc::new(AtomicBool::new(false));
        runtime().block_on(async {
            let (started, first_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let ended = Arc::clone(&first_ended);
            let gate = gated(started, wait);
            let first = Job::limited(&limit, move || {
                gate();
                ended.store(true, Ordering::SeqCst);
            });
            first_started.recv().expect("the first job starts");
            drop(first);
            assert_eq!(free_places(&limit), 0);
            let ended = Arc::clone(&first_ended);
            let second = Job::limited(&limit, move || ended.load(Ordering::SeqCst));
            assert!(matches!(second.state, State::Waiting { .. }));
            drop(release);
            assert!(second.await, "the second job started after the first ended");
        });
        assert_eq!(free_places(&limit), 1);
    }

    #[test]
    fn outside_a_runtime_no_job_waits() {
        let caller = thread::current().id();
        let limit = OffloadLimit::new(1);
        let _held = Arc::clone(&limit.places)
            .try_acquire_owned()
            .expect("a free place");
        let job = Job::limited(&limit, move || thread::current().id() == caller);
        assert!(matches!(job.state, State::Inline(_)));
        assert!(runtime().block_on(job));
    }

    #[test]
    fn a_waiting_job_survives_a_runtime_that_shut_down() {
        let caller = thread::current().id();
        let limit = OffloadLimit::new(1);
        let held = Arc::clone(&limit.places)
            .try_acquire_owned()
            .expect("a free place");
        let shut_down = runtime();
        let job = {
            let _context = shut_down.enter();
            Job::limited(&limit, move || thread::current().id() == caller)
        };
        assert!(matches!(job.state, State::Waiting { .. }));
        drop(shut_down);
        // The task that waited for a place is gone: awaiting the job runs
        // the work here, without a place.
        assert!(runtime().block_on(job));
        drop(held);
        assert_eq!(free_places(&limit), 1);
    }

    #[test]
    fn a_panic_of_the_work_gives_its_place_back() {
        let limit = OffloadLimit::new(1);
        let result = runtime().block_on(async {
            ::tokio::spawn(Job::limited(&limit, || -> u8 { panic!("boom") })).await
        });
        assert!(result.expect_err("the work panics").is_panic());
        assert_eq!(free_places(&limit), 1);
    }

    #[test]
    fn parallel_jobs_over_the_limit_run_as_places_free() {
        for (jobs, shares) in [(1, 4), (2, 5)] {
            let limit = OffloadLimit::new(jobs);
            let running = Arc::new(AtomicUsize::new(0));
            let most = Arc::new(AtomicUsize::new(0));
            let results = runtime().block_on(async {
                let parallel = Parallel::new(
                    (0..shares)
                        .map(|share| {
                            let running = Arc::clone(&running);
                            let most = Arc::clone(&most);
                            Job::limited(&limit, move || {
                                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                                most.fetch_max(now, Ordering::SeqCst);
                                thread::sleep(Duration::from_millis(5));
                                running.fetch_sub(1, Ordering::SeqCst);
                                vec![share]
                            })
                        })
                        .collect(),
                );
                parallel.await
            });
            assert_eq!(results, (0..shares).collect::<Vec<_>>());
            assert_eq!(most.load(Ordering::SeqCst), jobs);
            assert_eq!(free_places(&limit), jobs);
        }
    }
}
