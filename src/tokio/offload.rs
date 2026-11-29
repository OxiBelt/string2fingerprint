//! Runs CPU-bound work in the polling task or on Tokio's blocking pool.

use core::fmt;
use core::future::Future;
use core::mem;
use core::pin::Pin;
use core::task::{Context, Poll, Waker, ready};
use std::collections::VecDeque;
use std::panic;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;

use ::tokio::runtime::Handle;
use ::tokio::task::{JoinHandle, coop};

/// Locks `mutex`. No code panics while holding one of these locks, so a
/// poisoned lock still holds a consistent value.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How many jobs of the handles that share it occupy Tokio's blocking pool
/// at once: running there or queued for a thread.
///
/// Clones share the count. A job takes a place before it is handed to the
/// pool, and the thread of the pool that takes the job gives the place back
/// when the work ends, or at once when the job was dropped meanwhile. A job
/// that finds no free place waits in a queue, and the thread that gives a
/// place back hands it to the job that waited longest and hands that job to
/// the pool, so a waiting job needs no task of a runtime and no poll to
/// start.
#[derive(Clone)]
pub(crate) struct OffloadLimit {
    jobs: usize,
    places: Arc<Places>,
}

impl OffloadLimit {
    /// A limit of `jobs` at once, of which 0 counts as 1, so that work
    /// still progresses.
    pub(crate) fn new(jobs: usize) -> Self {
        let jobs = jobs.max(1);
        Self {
            jobs,
            places: Arc::new(Places {
                queue: Mutex::new(Queue {
                    free: jobs,
                    waiting: VecDeque::new(),
                    dropped: 0,
                }),
            }),
        }
    }

    /// The limit of the process, which every handle shares unless it sets
    /// its own: [`thread::available_parallelism`] jobs, or 1 when that is
    /// unknown, computed once. CPU-bound work gains nothing from more
    /// threads than CPUs.
    pub(crate) fn process() -> Self {
        static PROCESS: OnceLock<OffloadLimit> = OnceLock::new();
        PROCESS
            .get_or_init(|| Self::new(thread::available_parallelism().map_or(1, usize::from)))
            .clone()
    }

    /// Returns the number of jobs that may occupy the pool at once.
    pub(crate) const fn jobs(&self) -> usize {
        self.jobs
    }

    /// Returns whether `self` and `other` count the same places.
    #[cfg(test)]
    pub(crate) fn shares_places_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.places, &other.places)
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

/// The places of an [`OffloadLimit`].
struct Places {
    queue: Mutex<Queue>,
}

/// The free places and the jobs that wait for one. While a job waits, no
/// place is free, so a new job queues behind it and the jobs start in the
/// order in which they were created.
struct Queue {
    free: usize,
    waiting: VecDeque<Arc<dyn Waiter>>,
    /// About how many jobs in `waiting` were dropped. The queue removes
    /// them once they are half of it, so jobs that are created and dropped
    /// while every place is taken use memory in proportion to the jobs
    /// that still wait.
    dropped: usize,
}

/// A job that waits for a place.
trait Waiter: Send + Sync {
    /// Hands the job to the blocking pool with `place`.
    fn start(self: Arc<Self>, place: Place) -> Start;

    /// Returns whether the job was dropped.
    fn is_dropped(&self) -> bool;
}

/// What [`Waiter::start`] did with a place.
enum Start {
    /// The job holds the place.
    Started,
    /// The job was dropped and needs no place.
    Dropped(Place),
    /// The runtime of the job shut down, and the job will run in the task
    /// that polls it, without a place.
    Refused(Place),
}

/// A place under an offload limit. Dropping it gives it to the job that
/// waited longest, or back to the limit when none waits.
struct Place {
    places: Option<Arc<Places>>,
}

impl Place {
    fn new(places: &Arc<Places>) -> Self {
        Self {
            places: Some(Arc::clone(places)),
        }
    }

    /// Takes the place without giving it back, for the caller to give it
    /// to another job.
    fn keep(mut self) {
        self.places = None;
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(places) = self.places.take() {
            places.release();
        }
    }
}

impl Places {
    /// Takes a free place, or queues the job that `waiter` returns when
    /// none is free.
    fn take_or_queue(self: &Arc<Self>, waiter: impl FnOnce() -> Arc<dyn Waiter>) -> Option<Place> {
        let mut queue = lock(&self.queue);
        if queue.free > 0 {
            queue.free -= 1;
            return Some(Place::new(self));
        }
        queue.waiting.push_back(waiter());
        None
    }

    /// Gives a place to the job that waited longest, and hands that job to
    /// the pool, or makes the place free when no job waits. A loop rather
    /// than a recursion passes on the places that jobs refuse.
    fn release(self: Arc<Self>) {
        loop {
            let next = {
                let mut queue = lock(&self.queue);
                let Some(next) = queue.waiting.pop_front() else {
                    queue.free += 1;
                    return;
                };
                next
            };
            match next.start(Place::new(&self)) {
                Start::Started => return,
                Start::Dropped(place) => {
                    place.keep();
                    let mut queue = lock(&self.queue);
                    queue.dropped = queue.dropped.saturating_sub(1);
                }
                Start::Refused(place) => place.keep(),
            }
        }
    }

    /// Counts a waiting job that was dropped, and removes the dropped jobs
    /// from the queue once they are more than half of it.
    fn forget_dropped(&self) {
        let removed = {
            let mut queue = lock(&self.queue);
            queue.dropped += 1;
            if queue.dropped.saturating_mul(2) <= queue.waiting.len() {
                return;
            }
            queue.dropped = 0;
            let (live, dropped): (VecDeque<_>, VecDeque<_>) = mem::take(&mut queue.waiting)
                .into_iter()
                .partition(|waiter| !waiter.is_dropped());
            queue.waiting = live;
            dropped
        };
        // The jobs are dropped after the lock is released.
        drop(removed);
    }
}

/// Work that a [`Job`] runs once.
type Work<O> = Box<dyn FnOnce() -> O + Send>;

/// The state that a job on the blocking pool shares with the pool and with
/// its offload limit.
struct Pending<O> {
    /// The work, until a thread of the pool takes it, the job is dropped,
    /// or the polling task runs it because the runtime shut down.
    work: Option<Work<O>>,
    /// The place of the job, until the thread of the pool that runs it
    /// gives it back.
    place: Option<Place>,
    /// While the job waits for a place: the runtime to start it on.
    runtime: Option<Handle>,
    /// The work on the pool, once a job that waited started.
    handle: Option<JoinHandle<Option<O>>>,
    /// The waker of the task that polled the job while it waited.
    waker: Option<Waker>,
    /// Whether the job is in the queue of its limit.
    queued: bool,
    /// Whether [`launch`] is handing the job to the pool.
    launching: bool,
    /// Whether the pool refused the job while [`launch`] handed it over,
    /// because its runtime shut down.
    refused: bool,
}

/// Holds the work of a job on the blocking pool until a thread of the pool
/// takes it. If the runtime shuts down first, the pool drops its closure
/// without running it and the work is still here.
type Slot<O> = Arc<Mutex<Pending<O>>>;

impl<O: Send + 'static> Waiter for Mutex<Pending<O>> {
    fn start(self: Arc<Self>, place: Place) -> Start {
        let runtime = {
            let mut pending = lock(&self);
            pending.queued = false;
            if pending.work.is_none() {
                return Start::Dropped(place);
            }
            let Some(runtime) = pending.runtime.take() else {
                return Start::Refused(place);
            };
            pending.place = Some(place);
            runtime
        };
        let (handle, refused) = launch(&runtime, &self);
        let waker = {
            let mut pending = lock(&self);
            pending.handle = Some(handle);
            pending.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
        refused.map_or(Start::Started, Start::Refused)
    }

    fn is_dropped(&self) -> bool {
        lock(self).work.is_none()
    }
}

/// Takes the work out of `slot`, with its place. The caller drops the place
/// after the lock is released.
fn take<O>(slot: &Slot<O>) -> (Option<Work<O>>, Option<Place>) {
    let mut pending = lock(slot);
    (pending.work.take(), pending.place.take())
}

/// Runs the work in `slot` in the calling thread, after giving its place
/// back: the pool cancelled the work because its runtime shut down.
fn run_here<O>(slot: &Slot<O>) -> O {
    let (work, place) = take(slot);
    drop(place);
    work.expect("`Job` polled after completion")()
}

/// Hands the work in `slot` to the blocking pool of `runtime`, with the
/// place in the slot, if any. Returns the handle of the work, and the
/// place when the pool refused the work because its runtime shut down; the
/// work then stays in the slot for the polling task.
fn launch<O: Send + 'static>(
    runtime: &Handle,
    slot: &Slot<O>,
) -> (JoinHandle<Option<O>>, Option<Place>) {
    lock(slot).launching = true;
    let runner = Runner {
        slot: Some(Arc::clone(slot)),
    };
    let handle = runtime.spawn_blocking(move || runner.run());
    let mut pending = lock(slot);
    pending.launching = false;
    let place = if mem::take(&mut pending.refused) {
        pending.place.take()
    } else {
        None
    };
    drop(pending);
    (handle, place)
}

/// The closure of a job on the blocking pool. The thread that runs it
/// holds the place of the job until the work ends, so a job dropped after
/// its work started keeps the place meanwhile; a job dropped before keeps
/// it until a thread of the pool takes the closure, so a handle never has
/// more closures in the pool than its limit.
struct Runner<O> {
    slot: Option<Slot<O>>,
}

impl<O> Runner<O> {
    fn run(mut self) -> Option<O> {
        let slot = self.slot.take()?;
        let (work, place) = take(&slot);
        let output = work.map(|work| work());
        drop(place);
        output
    }
}

impl<O> Drop for Runner<O> {
    /// Gives the place back when the pool drops the closure unrun because
    /// its runtime shut down; while [`launch`] hands the job over, `launch`
    /// takes the place back instead.
    fn drop(&mut self) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let place = {
            let mut pending = lock(&slot);
            if pending.launching {
                pending.refused = true;
                None
            } else {
                pending.place.take()
            }
        };
        drop(place);
    }
}

/// A future that runs some work and returns its result.
///
/// Work on the blocking pool starts when the job is created, or, when its
/// offload limit has no free place, as soon as a job of the limit gives
/// its place back, in the order in which the jobs were created, whether or
/// not the job is polled meanwhile. It goes on if the job is dropped after
/// a thread of the pool took it; its result is then discarded. Dropping the
/// job before that drops the work unrun. Work in the polling task runs at
/// the first poll that the task's cooperative budget allows, and takes no
/// place.
pub(crate) struct Job<O> {
    state: State<O>,
}

enum State<O> {
    /// Runs in the polling task. The mutex makes the job `Sync`; it is only
    /// reached through `&mut`, with [`Mutex::get_mut`], so it never locks.
    Inline(Mutex<Option<Work<O>>>),
    /// Waits in the queue of its limit until a place frees.
    Waiting { slot: Slot<O>, places: Arc<Places> },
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
        let slot: Slot<O> = Arc::new(Mutex::new(Pending {
            work: Some(work),
            place: None,
            runtime: None,
            handle: None,
            waker: None,
            queued: false,
            launching: false,
            refused: false,
        }));
        if let Some(limit) = limit {
            let place = limit.places.take_or_queue(|| {
                let mut pending = lock(&slot);
                pending.queued = true;
                pending.runtime = Some(runtime.clone());
                drop(pending);
                Arc::clone(&slot) as Arc<dyn Waiter>
            });
            let Some(place) = place else {
                return Self {
                    state: State::Waiting {
                        slot,
                        places: Arc::clone(&limit.places),
                    },
                };
            };
            lock(&slot).place = Some(place);
        }
        let (handle, refused) = launch(&runtime, &slot);
        drop(refused);
        Self {
            state: State::Blocking { handle, slot },
        }
    }
}

// No field is pinned: the job only moves its output out.
impl<O> Unpin for Job<O> {}

impl<O> Drop for Job<O> {
    /// Drops work that no thread of the pool took yet, so that work for a
    /// caller that went away does not hold the pool, and leaves the queue
    /// of the limit if the job waits there.
    fn drop(&mut self) {
        let (slot, places) = match &self.state {
            State::Inline(_) => return,
            State::Waiting { slot, places } => (slot, Some(places)),
            State::Blocking { slot, .. } => (slot, None),
        };
        let (work, waker, runtime, queued) = {
            let mut pending = lock(slot);
            (
                pending.work.take(),
                pending.waker.take(),
                pending.runtime.take(),
                mem::take(&mut pending.queued),
            )
        };
        drop((work, waker, runtime));
        if let (true, Some(places)) = (queued, places) {
            places.forget_dropped();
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
                State::Waiting { slot, .. } => {
                    let handle = {
                        let mut pending = lock(slot);
                        let Some(handle) = pending.handle.take() else {
                            if !pending
                                .waker
                                .as_ref()
                                .is_some_and(|waker| waker.will_wake(cx.waker()))
                            {
                                pending.waker = Some(cx.waker().clone());
                            }
                            return Poll::Pending;
                        };
                        handle
                    };
                    let slot = Arc::clone(slot);
                    this.state = State::Blocking { handle, slot };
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
/// pool took its work drops the work unrun; work that started finishes,
/// holding its place under the [offload
/// limit](super::AsyncScorer::with_offload_limit), and its result is
/// dropped.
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
    /// starts without being polled, so waiting for an earlier job holds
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
    use std::sync::{Barrier, mpsc};
    use std::task::Wake;
    use std::time::Duration;

    use super::*;

    /// How long a test may take before it counts as hung: long enough for a
    /// debug build on a slow target, short enough to fail before the CI
    /// job times out.
    const HUNG: Duration = Duration::from_secs(240);

    /// Runs `test` on a thread of its own and fails if it takes longer than
    /// [`HUNG`], so that a leaked place fails the test instead of stalling
    /// the run.
    fn within<T: Send + 'static>(test: impl FnOnce() -> T + Send + 'static) -> T {
        let (done, result) = mpsc::channel();
        let test = thread::spawn(move || {
            let _ = done.send(test());
        });
        match result.recv_timeout(HUNG) {
            Ok(value) => value,
            Err(mpsc::RecvTimeoutError::Disconnected) => match test.join() {
                Err(payload) => panic::resume_unwind(payload),
                Ok(()) => unreachable!("the test sent no result"),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("the test hung"),
        }
    }

    fn runtime() -> ::tokio::runtime::Runtime {
        ::tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime starts")
    }

    /// Polls `future` to completion on this thread without a runtime.
    fn block_on_parked<F: Future>(future: F) -> F::Output {
        struct Unpark(thread::Thread);
        impl Wake for Unpark {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = Waker::from(Arc::new(Unpark(thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = core::pin::pin!(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(output) => return output,
                Poll::Pending => thread::park(),
            }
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
        lock(&limit.places.queue).free
    }

    fn waiting_jobs(limit: &OffloadLimit) -> usize {
        lock(&limit.places.queue).waiting.len()
    }

    /// Takes a free place of `limit`, as a job would.
    fn hold(limit: &OffloadLimit) -> Place {
        limit
            .places
            .take_or_queue(|| unreachable!("a place is free"))
            .expect("a free place")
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
        let limit = OffloadLimit::new(1);
        let shut_down = runtime();
        let handle = shut_down.handle().clone();
        drop(shut_down);
        // The pool of a runtime that shut down refuses the jobs at once,
        // and a refused job gives its place back.
        let (unlimited, limited) = {
            let _context = handle.enter();
            (
                Job::blocking(move || thread::current().id() == caller),
                Job::limited(&limit, move || thread::current().id() == caller),
            )
        };
        assert!(matches!(unlimited.state, State::Blocking { .. }));
        assert!(matches!(limited.state, State::Blocking { .. }));
        assert_eq!(free_places(&limit), 1);
        // Awaiting them runs the work here.
        assert!(runtime().block_on(unlimited));
        assert!(runtime().block_on(limited));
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
        assert_eq!(OffloadLimit::new(usize::MAX).jobs(), usize::MAX);
        // The limit of the process is computed once and shared.
        let process = OffloadLimit::process();
        assert_eq!(
            process.jobs(),
            thread::available_parallelism().map_or(1, usize::from)
        );
        assert!(Arc::ptr_eq(
            &process.places,
            &OffloadLimit::process().places
        ));
        // A clone shares the places, a new limit has its own.
        let limit = OffloadLimit::new(2);
        assert!(Arc::ptr_eq(&limit.places, &limit.clone().places));
        assert!(!Arc::ptr_eq(&limit.places, &OffloadLimit::new(2).places));
        assert_eq!(format!("{limit:?}"), "OffloadLimit { jobs: 2, .. }");
    }

    #[test]
    fn a_job_over_the_limit_starts_when_a_place_frees() {
        within(|| {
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
                // Without the limit, the pool would run the second job now
                // and it would see the first one running.
                thread::sleep(Duration::from_millis(50));
                assert_eq!(free_places(&limit), 0);
                drop(release);
                first.await;
                assert!(second.await, "the second job started after the first ended");
            });
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn waiting_jobs_start_in_the_order_in_which_they_were_created() {
        within(|| {
            let limit = OffloadLimit::new(1);
            let order = Arc::new(Mutex::new(Vec::new()));
            runtime().block_on(async {
                let held = hold(&limit);
                let jobs: Vec<Job<()>> = (0..4)
                    .map(|index| {
                        let order = Arc::clone(&order);
                        Job::limited(&limit, move || lock(&order).push(index))
                    })
                    .collect();
                assert_eq!(waiting_jobs(&limit), 4);
                drop(held);
                // Awaited in reverse: the order does not follow the polls.
                for job in jobs.into_iter().rev() {
                    job.await;
                }
            });
            assert_eq!(*lock(&order), [0, 1, 2, 3]);
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn dropped_waiting_jobs_leave_the_queue_and_keep_no_place() {
        within(|| {
            let limit = OffloadLimit::new(1);
            let ran = Arc::new(AtomicUsize::new(0));
            runtime().block_on(async {
                let held = hold(&limit);
                let mut jobs: Vec<Job<()>> = (0..9)
                    .map(|_| {
                        let ran = Arc::clone(&ran);
                        Job::limited(&limit, move || {
                            ran.fetch_add(1, Ordering::SeqCst);
                        })
                    })
                    .collect();
                // Four dropped jobs of nine stay; the fifth makes the
                // dropped more than half, and they leave.
                for _ in 0..4 {
                    drop(jobs.remove(0));
                }
                assert_eq!(waiting_jobs(&limit), 9);
                drop(jobs.remove(0));
                assert_eq!(waiting_jobs(&limit), 4);
                // A dropped job at the head of the queue is skipped.
                drop(jobs.remove(0));
                drop(held);
                for job in jobs {
                    job.await;
                }
            });
            assert_eq!(ran.load(Ordering::SeqCst), 3);
            assert_eq!(free_places(&limit), 1);
            assert_eq!(waiting_jobs(&limit), 0);
        });
    }

    #[test]
    fn a_queued_job_that_is_dropped_keeps_its_place_until_the_pool_takes_it() {
        within(|| {
            let runtime = ::tokio::runtime::Builder::new_current_thread()
                .max_blocking_threads(1)
                .build()
                .expect("a runtime starts");
            let limit = OffloadLimit::new(1);
            let ran = Arc::new(AtomicBool::new(false));
            runtime.block_on(async {
                // Occupy the only thread of the pool, outside the limit, so
                // the jobs of the limit queue there.
                let (started, busy_started) = mpsc::channel();
                let (release, wait) = mpsc::channel::<()>();
                let busy = Job::blocking(gated(started, wait));
                busy_started.recv().expect("the busy job starts");

                let flag = Arc::clone(&ran);
                let queued = Job::limited(&limit, move || flag.store(true, Ordering::SeqCst));
                assert!(matches!(queued.state, State::Blocking { .. }));
                drop(queued);
                // The closure is still in the pool, with the place, so no
                // other job of the limit goes there.
                assert_eq!(free_places(&limit), 0);
                let next = Job::limited(&limit, || 3);
                assert!(matches!(next.state, State::Waiting { .. }));

                drop(release);
                busy.await;
                assert_eq!(next.await, 3);
            });
            assert!(!ran.load(Ordering::SeqCst));
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn a_running_job_that_is_dropped_keeps_its_place_until_its_work_ends() {
        within(|| {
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
        });
    }

    #[test]
    fn outside_a_runtime_no_job_waits() {
        let caller = thread::current().id();
        let limit = OffloadLimit::new(1);
        let _held = hold(&limit);
        let job = Job::limited(&limit, move || thread::current().id() == caller);
        assert!(matches!(job.state, State::Inline(_)));
        assert!(runtime().block_on(job));
    }

    #[test]
    fn a_waiting_job_starts_although_no_thread_drives_its_runtime() {
        within(|| {
            let limit = OffloadLimit::new(1);
            let idle = runtime();
            let (first, second) = {
                let _context = idle.enter();
                (
                    Job::limited(&limit, || thread::sleep(Duration::from_millis(5))),
                    Job::limited(&limit, || 2),
                )
            };
            assert!(matches!(second.state, State::Waiting { .. }));
            // The thread of the pool that ends the first job starts the
            // second, which no runtime task and no poll of the first
            // needs.
            assert_eq!(block_on_parked(second), 2);
            block_on_parked(first);
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn a_waiting_job_survives_a_runtime_that_shut_down() {
        let caller = thread::current().id();
        let limit = OffloadLimit::new(1);
        let held = hold(&limit);
        let shut_down = runtime();
        let job = {
            let _context = shut_down.enter();
            Job::limited(&limit, move || thread::current().id() == caller)
        };
        assert!(matches!(job.state, State::Waiting { .. }));
        drop(shut_down);
        // The pool refuses the job once it has a place, and the place goes
        // back: awaiting the job runs the work here, without a place.
        drop(held);
        assert_eq!(free_places(&limit), 1);
        assert!(runtime().block_on(job));
        assert_eq!(free_places(&limit), 1);
    }

    #[test]
    fn a_panic_of_the_work_gives_its_place_back() {
        let limit = OffloadLimit::new(1);
        let result = within({
            let limit = limit.clone();
            move || {
                runtime().block_on(async {
                    ::tokio::spawn(Job::limited(&limit, || -> u8 { panic!("boom") })).await
                })
            }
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
            // The first shares take every place at once and meet here,
            // which shows that the limit lets them run together.
            let together = Arc::new(Barrier::new(jobs));
            let results = within({
                let (limit, running, most) =
                    (limit.clone(), Arc::clone(&running), Arc::clone(&most));
                move || {
                    runtime().block_on(async {
                        let parallel = Parallel::new(
                            (0..shares)
                                .map(|share| {
                                    let running = Arc::clone(&running);
                                    let most = Arc::clone(&most);
                                    let together = Arc::clone(&together);
                                    Job::limited(&limit, move || {
                                        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                                        most.fetch_max(now, Ordering::SeqCst);
                                        if share < jobs {
                                            together.wait();
                                        }
                                        // Long enough for a share beyond the
                                        // limit to overlap if it could.
                                        thread::sleep(Duration::from_millis(2));
                                        running.fetch_sub(1, Ordering::SeqCst);
                                        vec![share]
                                    })
                                })
                                .collect(),
                        );
                        parallel.await
                    })
                }
            });
            assert_eq!(results, (0..shares).collect::<Vec<_>>());
            assert!(most.load(Ordering::SeqCst) <= jobs);
            assert_eq!(most.load(Ordering::SeqCst), jobs);
            assert_eq!(free_places(&limit), jobs);
        }
    }
}
