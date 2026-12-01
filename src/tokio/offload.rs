//! Runs CPU-bound work in the polling task or on Tokio's blocking pool.

use core::fmt;
use core::future::Future;
use core::mem;
use core::pin::Pin;
use core::task::{Context, Poll, Waker, ready};
use std::collections::{HashMap, VecDeque};
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
use std::thread;

use ::tokio::runtime::{self, Handle};
use ::tokio::task::coop;

/// Locks `mutex`. No code panics while holding one of these locks, so a
/// poisoned lock still holds a consistent value.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Wakes `waker`, if any. Callers release their locks first.
fn wake(waker: Option<Waker>) {
    if let Some(waker) = waker {
        waker.wake();
    }
}

/// How many jobs of the handles that share it occupy Tokio's blocking pool
/// at once: running there or queued for a thread.
///
/// Clones share the count. A job takes a place before it is handed to the
/// pool, and the thread of the pool that takes the job gives the place back
/// when the work ends, or at once when the job was dropped meanwhile. A job
/// that finds no free place waits in a queue, and the thread that gives a
/// place back hands it to the job that waited longest, so a waiting job
/// needs no task of a runtime and no poll to start. That thread runs a
/// waiting job of its own runtime itself, and hands a job of another
/// runtime to the pool of that runtime.
#[derive(Clone)]
pub(crate) struct OffloadLimit {
    jobs: usize,
    /// The places, or `None` for the default limit, which counts the jobs
    /// of each runtime in places of their own.
    places: Option<Arc<Places>>,
}

impl OffloadLimit {
    /// A limit of `jobs` at once, of which 0 counts as 1, so that work
    /// still progresses.
    pub(crate) fn new(jobs: usize) -> Self {
        let jobs = jobs.max(1);
        Self {
            jobs,
            places: Some(Places::new(jobs)),
        }
    }

    /// The default limit, which every handle has unless it sets its own:
    /// [`thread::available_parallelism`] jobs on each runtime, or 1 when
    /// that is unknown, computed once. CPU-bound work gains nothing from
    /// more threads than CPUs, and a runtime whose blocking pool is busy
    /// holds no place that the jobs of another runtime need.
    pub(crate) fn per_runtime() -> Self {
        static JOBS: OnceLock<usize> = OnceLock::new();
        Self {
            jobs: *JOBS.get_or_init(|| thread::available_parallelism().map_or(1, usize::from)),
            places: None,
        }
    }

    /// Returns the number of jobs that may occupy the pool at once.
    pub(crate) const fn jobs(&self) -> usize {
        self.jobs
    }

    /// Returns the places that count the jobs created on `runtime`.
    fn places_on(&self, runtime: &Handle) -> Arc<Places> {
        self.places
            .as_ref()
            .map_or_else(|| Places::of_runtime(runtime.id(), self.jobs), Arc::clone)
    }

    /// Returns whether `self` and `other` count the same places: both are
    /// the default limit, or they share places that were set.
    #[cfg(test)]
    pub(crate) fn shares_places_with(&self, other: &Self) -> bool {
        match (&self.places, &other.places) {
            (None, None) => true,
            (Some(places), Some(other)) => Arc::ptr_eq(places, other),
            _ => false,
        }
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

/// The places of the default limit on each runtime that has jobs under it.
#[derive(Default)]
struct Registry {
    places: HashMap<runtime::Id, Weak<Places>>,
    /// The size above which the entries of runtimes whose places no job
    /// holds any more are removed, so that a process that starts many
    /// runtimes keeps entries in proportion to those with jobs.
    prune_at: usize,
}

/// The registry of the default limit. Its lock is never held with another
/// lock, and no place is dropped under it.
fn registry() -> &'static Mutex<Registry> {
    static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
    REGISTRY.get_or_init(Mutex::default)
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
    /// Gives `place` to the job. `here` is the runtime whose blocking pool
    /// runs the calling thread, if any: a job of that runtime runs on the
    /// calling thread, and another goes to the pool of its own runtime.
    fn start(self: Arc<Self>, place: Place, here: Option<runtime::Id>) -> Start;

    /// Returns whether the job was dropped.
    fn is_dropped(&self) -> bool;

    /// Makes the result of work that ran on the pool visible to the job,
    /// and wakes the task that polls it. A thread of the pool calls this
    /// once it gave the place of the job back or chose the job to give it
    /// to, so that a job that returns its result no longer holds a place,
    /// and before it runs another job, so that the result does not wait
    /// for that work.
    fn publish(&self);
}

/// What [`Waiter::start`] did with a place.
enum Start {
    /// The job went to the pool of its runtime with the place.
    Handed,
    /// The job was dropped and needs no place.
    Dropped(Place),
    /// The job needs the place no more: it runs in the task that polls it,
    /// without a place, because the pool of its runtime refused it.
    Refused(Place),
    /// The work of the job ran on the calling thread, and its result is to
    /// be published once the place has gone on.
    Ran(Place, Arc<dyn Waiter>),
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

    /// Gives the place on from a thread of the blocking pool of `here`,
    /// which runs the waiting jobs of that runtime, and publishes the
    /// result of `ran`, the job that held the place.
    fn pass_on(mut self, here: runtime::Id, ran: Arc<dyn Waiter>) {
        match self.places.take() {
            Some(places) => places.release(Some(here), Some(ran)),
            None => ran.publish(),
        }
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Some(places) = self.places.take() {
            places.release(None, None);
        }
    }
}

impl Places {
    fn new(jobs: usize) -> Arc<Self> {
        Arc::new(Self {
            queue: Mutex::new(Queue {
                free: jobs,
                waiting: VecDeque::new(),
                dropped: 0,
            }),
        })
    }

    /// Returns the places of the default limit of `jobs` on the runtime
    /// `id`, which last as long as a job or a place holds them.
    fn of_runtime(id: runtime::Id, jobs: usize) -> Arc<Self> {
        let mut registry = lock(registry());
        if let Some(places) = registry.places.get(&id).and_then(Weak::upgrade) {
            return places;
        }
        let places = Self::new(jobs);
        registry.places.insert(id, Arc::downgrade(&places));
        if registry.places.len() > registry.prune_at {
            registry
                .places
                .retain(|_, places| places.strong_count() > 0);
            registry.prune_at = registry.places.len().saturating_mul(2).max(16);
        }
        places
    }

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

    /// Gives a place to the job that waited longest, or makes it free when
    /// no job waits. On a thread of the blocking pool of runtime `here`,
    /// the waiting jobs of that runtime run one after another on this
    /// thread, so they keep no more threads of the pool busy than the
    /// limit; the first job of another runtime goes to the pool of its
    /// runtime with the place. A loop rather than a recursion passes on
    /// the places that jobs give back. The result of `ran`, the job that
    /// held the place, is published once the place is free or the next job
    /// is chosen, before that job runs.
    fn release(self: Arc<Self>, here: Option<runtime::Id>, mut ran: Option<Arc<dyn Waiter>>) {
        loop {
            let next = {
                let mut queue = lock(&self.queue);
                let next = queue.waiting.pop_front();
                if next.is_none() {
                    queue.free += 1;
                }
                next
            };
            if let Some(ran) = ran.take() {
                ran.publish();
            }
            let Some(next) = next else {
                return;
            };
            match next.start(Place::new(&self), here) {
                Start::Handed => return,
                Start::Dropped(place) => {
                    place.keep();
                    let mut queue = lock(&self.queue);
                    queue.dropped = queue.dropped.saturating_sub(1);
                }
                Start::Refused(place) => place.keep(),
                Start::Ran(place, job) => {
                    place.keep();
                    ran = Some(job);
                }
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
///
/// A refused launch leaves the work in the slot. Transferring it to the
/// polling task also takes the pool place out of the slot so the caller
/// can release it and wake the task after unlocking.
struct Pending<O> {
    /// The work, until a thread takes it to run it or the job is dropped.
    work: Option<Work<O>>,
    /// The place of the job while its closure is in the pool, until the
    /// thread of the pool that takes the closure takes it.
    place: Option<Place>,
    /// While the job waits for a place: the runtime to start it on.
    runtime: Option<Handle>,
    /// The result of work that ran on the pool, or the payload of its
    /// panic, until it is published.
    staged: Option<thread::Result<O>>,
    /// The published result, until the job returns it.
    output: Option<thread::Result<O>>,
    /// The waker of the task that polled the job last.
    waker: Option<Waker>,
    /// Whether the job is in the queue of its limit.
    queued: bool,
    /// Whether [`launch`] is handing the job to the pool.
    launching: bool,
    /// Whether the pool dropped the closure while [`launch`] handed it
    /// over, because its runtime shut down.
    refused: bool,
    /// Whether the task that polls the job runs the work, because no
    /// thread of the pool will: the runtime shut down, or the pool could
    /// not start a thread.
    in_task: bool,
}

impl<O> Pending<O> {
    const fn new(work: Work<O>) -> Self {
        Self {
            work: Some(work),
            place: None,
            runtime: None,
            staged: None,
            output: None,
            waker: None,
            queued: false,
            launching: false,
            refused: false,
            in_task: false,
        }
    }

    /// Leaves the work to the task that polls the job, and returns the
    /// place for the caller to give on after the lock is released, with
    /// the waker to wake.
    fn leave_to_task(&mut self) -> (Option<Place>, Option<Waker>) {
        self.in_task = true;
        (self.place.take(), self.waker.take())
    }
}

/// Holds the work of a job on the blocking pool until a thread takes it,
/// and its result until the job returns it. If the runtime shuts down
/// first, the pool drops its closure without running it and the work is
/// still here.
type Slot<O> = Arc<Mutex<Pending<O>>>;

/// Runs `work`, catching a panic, whose payload resumes in the task that
/// awaits the job, so that the thread goes on to give the place on.
fn run<O>(work: Work<O>) -> thread::Result<O> {
    panic::catch_unwind(AssertUnwindSafe(work))
}

/// Stores the result of the work in `slot`, for [`Waiter::publish`].
fn stage<O>(slot: &Slot<O>, output: thread::Result<O>) {
    lock(slot).staged = Some(output);
}

impl<O: Send + 'static> Waiter for Mutex<Pending<O>> {
    fn start(self: Arc<Self>, place: Place, here: Option<runtime::Id>) -> Start {
        let mut pending = lock(&self);
        pending.queued = false;
        if pending.work.is_none() {
            return Start::Dropped(place);
        }
        let Some(runtime) = pending.runtime.take() else {
            // Not reached: a job queues with its runtime, and only dropping
            // it takes the runtime, with the work. Should it happen, the job
            // runs in its task, as one that its pool refused.
            let (stale, waker) = pending.leave_to_task();
            drop(pending);
            drop(stale);
            wake(waker);
            return Start::Refused(place);
        };
        if here == Some(runtime.id()) {
            let work = pending.work.take();
            drop(pending);
            drop(runtime);
            if let Some(work) = work {
                stage(&self, run(work));
            }
            return Start::Ran(place, self);
        }
        pending.place = Some(place);
        drop(pending);
        let refused = launch(&runtime, &self);
        drop(runtime);
        refused.map_or(Start::Handed, Start::Refused)
    }

    fn is_dropped(&self) -> bool {
        lock(self).work.is_none()
    }

    fn publish(&self) {
        let waker = {
            let mut pending = lock(self);
            match pending.staged.take() {
                Some(output) => {
                    pending.output = Some(output);
                    pending.waker.take()
                }
                None => None,
            }
        };
        wake(waker);
    }
}

/// Hands the work in `slot` to the blocking pool of `runtime`, with the
/// place in the slot, if any. When the pool refuses the work, because its
/// runtime shut down or because the OS refused a thread and the pool has
/// none, the work stays in the slot for the task that polls the job, and
/// the place is returned for the caller to give on.
fn launch<O: Send + 'static>(runtime: &Handle, slot: &Slot<O>) -> Option<Place> {
    lock(slot).launching = true;
    let runner = Runner {
        slot: Some(Arc::clone(slot)),
        runtime: runtime.id(),
    };
    // `spawn_blocking` panics when the OS refuses a thread and the pool has
    // none. The panic must not reach the caller: the thread of a job whose
    // work ended, which may be unwinding already, or the task that created
    // this job. The closure then stays in the queue of the pool, where it
    // finds the job left to its task.
    let spawned = panic::catch_unwind(AssertUnwindSafe(|| {
        runtime.spawn_blocking(move || runner.run())
    }));
    let failed = spawned.is_err();
    // The result arrives through the slot, so the handle is not needed.
    drop(spawned);
    let (place, waker) = {
        let mut pending = lock(slot);
        pending.launching = false;
        if mem::take(&mut pending.refused) || failed {
            pending.leave_to_task()
        } else {
            (None, None)
        }
    };
    wake(waker);
    place
}

/// The closure of a job on the blocking pool. The thread that runs it
/// holds the place of the job until the work ends, so a job dropped after
/// its work started keeps the place meanwhile; a job dropped before keeps
/// it until a thread of the pool takes the closure, so a handle never has
/// more closures in the pool than its limit.
struct Runner<O> {
    slot: Option<Slot<O>>,
    /// The runtime whose pool runs the closure.
    runtime: runtime::Id,
}

impl<O: Send + 'static> Runner<O> {
    fn run(mut self) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let (work, place) = {
            let mut pending = lock(&slot);
            let work = if pending.in_task {
                None
            } else {
                pending.work.take()
            };
            (work, pending.place.take())
        };
        if let Some(work) = work {
            stage(&slot, run(work));
        }
        match place {
            Some(place) => place.pass_on(self.runtime, slot),
            None => slot.publish(),
        }
    }
}

impl<O> Drop for Runner<O> {
    /// Leaves the work to the task that polls the job, and gives the place
    /// on, when the pool drops the closure unrun because its runtime shut
    /// down; while [`launch`] hands the job over, `launch` does that
    /// instead.
    fn drop(&mut self) {
        let Some(slot) = self.slot.take() else {
            return;
        };
        let (place, waker) = {
            let mut pending = lock(&slot);
            if pending.launching {
                pending.refused = true;
                (None, None)
            } else {
                pending.leave_to_task()
            }
        };
        drop(slot);
        wake(waker);
        drop(place);
    }
}

/// A future that runs some work and returns its result.
///
/// Work on the blocking pool starts when the job is created, or, when its
/// offload limit has no free place, as soon as a job of the limit gives
/// its place back, in the order in which the jobs were created, whether or
/// not the job is polled meanwhile. The thread of the pool that gives the
/// place back runs the work itself when the job belongs to its runtime.
/// The work goes on if the job is dropped after a thread of the pool took
/// it; its result is then discarded. Dropping the job before that drops
/// the work unrun. Work in the polling task runs at the first poll that the
/// task's cooperative budget allows, and takes no place.
pub(crate) struct Job<O> {
    state: State<O>,
}

enum State<O> {
    /// Runs in the polling task. The mutex makes the job `Sync`; it is only
    /// reached through `&mut`, with [`Mutex::get_mut`], so it never locks.
    Inline(Mutex<Option<Work<O>>>),
    /// Runs on the blocking pool of a runtime, or waits for a place there,
    /// in `places` when the job has a limit.
    Pool {
        slot: Slot<O>,
        places: Option<Arc<Places>>,
    },
    /// Returned its result.
    Done,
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
        let slot: Slot<O> = Arc::new(Mutex::new(Pending::new(work)));
        let places = limit.map(|limit| limit.places_on(&runtime));
        if let Some(shared) = &places {
            let place = shared.take_or_queue(|| {
                let mut pending = lock(&slot);
                pending.queued = true;
                pending.runtime = Some(runtime.clone());
                drop(pending);
                Arc::clone(&slot) as Arc<dyn Waiter>
            });
            let Some(place) = place else {
                return Self {
                    state: State::Pool { slot, places },
                };
            };
            lock(&slot).place = Some(place);
        }
        drop(launch(&runtime, &slot));
        Self {
            state: State::Pool { slot, places },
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
        let State::Pool { slot, places } = &self.state else {
            return;
        };
        let (work, output, waker, runtime, queued) = {
            let mut pending = lock(slot);
            (
                pending.work.take(),
                (pending.staged.take(), pending.output.take()),
                pending.waker.take(),
                pending.runtime.take(),
                mem::take(&mut pending.queued),
            )
        };
        drop((work, output, waker, runtime));
        if let (true, Some(places)) = (queued, places) {
            places.forget_dropped();
        }
    }
}

/// What a poll of a job on the pool found in its slot.
enum Found<O> {
    /// The result of the work on the pool.
    Output(thread::Result<O>),
    /// Work for the polling task, with the place it no longer needs.
    Work(Work<O>, Option<Place>),
    /// Nothing yet: the task is woken when the result arrives.
    Nothing,
}

impl<O: Send + 'static> Future for Job<O> {
    type Output = O;

    /// # Panics
    ///
    /// When the work panicked, with its payload, and when polled after it
    /// returned its result.
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<O> {
        let this = self.get_mut();
        let slot = match &mut this.state {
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
            State::Pool { slot, .. } => slot,
            State::Done => panic!("`Job` polled after completion"),
        };
        let coop = ready!(coop::poll_proceed(cx));
        let (found, waker) = {
            let mut pending = lock(slot);
            let in_task = pending.in_task;
            if let Some(output) = pending.output.take() {
                (Found::Output(output), pending.waker.take())
            } else if let Some(work) = pending.work.take_if(|_| in_task) {
                (
                    Found::Work(work, pending.place.take()),
                    pending.waker.take(),
                )
            } else if pending
                .waker
                .as_ref()
                .is_some_and(|waker| waker.will_wake(cx.waker()))
            {
                (Found::Nothing, None)
            } else {
                // The old waker is dropped after the lock is released.
                let old = pending.waker.replace(cx.waker().clone());
                (Found::Nothing, old)
            }
        };
        drop(waker);
        let output = match found {
            Found::Nothing => return Poll::Pending,
            Found::Output(output) => output,
            // No thread of the pool will run the work, because its runtime
            // shut down or the pool could not start a thread: run it here.
            Found::Work(work, place) => {
                drop(place);
                Ok(work())
            }
        };
        coop.made_progress();
        this.state = State::Done;
        Poll::Ready(output.unwrap_or_else(|payload| panic::resume_unwind(payload)))
    }
}

/// The future of some scoring, deciding, or loading, which runs in the
/// polling task or on Tokio's blocking pool. See the [module
/// documentation](super#where-work-runs).
///
/// It owns its input and borrows nothing, and is `Send`, `Sync`, and
/// `Unpin` when its output is `Send`. Blocking work may start as soon as
/// the future is created. Dropping the future discards work that the pool
/// has yet to take. Work that started finishes, holding its place under
/// the [offload
/// limit](super::AsyncScorer::with_offload_limit), and its result is
/// dropped.
#[must_use = "await or poll the future to receive its result"]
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
#[must_use = "await or poll the future to receive its result"]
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
    use std::panic::{RefUnwindSafe, UnwindSafe};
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

    /// A current-thread runtime whose blocking pool has one thread.
    fn one_thread_runtime() -> ::tokio::runtime::Runtime {
        ::tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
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
        lock(&limit.places.as_ref().expect("a limit that was set").queue).free
    }

    fn waiting_jobs(limit: &OffloadLimit) -> usize {
        lock(&limit.places.as_ref().expect("a limit that was set").queue)
            .waiting
            .len()
    }

    /// Takes a free place of `limit`, as a job would.
    fn hold(limit: &OffloadLimit) -> Place {
        limit
            .places
            .as_ref()
            .expect("a limit that was set")
            .take_or_queue(|| unreachable!("a place is free"))
            .expect("a free place")
    }

    /// Returns whether `job` waits in the queue of its limit.
    fn is_waiting<O>(job: &Job<O>) -> bool {
        match &job.state {
            State::Pool { slot, .. } => lock(slot).queued,
            _ => false,
        }
    }

    /// Returns whether `job` went to the blocking pool, or will run in its
    /// task because the pool refused it.
    fn is_handed<O>(job: &Job<O>) -> bool {
        matches!(job.state, State::Pool { .. }) && !is_waiting(job)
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
        assert!(is_handed(&unlimited));
        assert!(is_handed(&limited));
        assert_eq!(free_places(&limit), 1);
        // Awaiting them runs the work here.
        assert!(runtime().block_on(unlimited));
        assert!(runtime().block_on(limited));
    }

    #[test]
    fn dropping_a_queued_job_drops_its_work() {
        let runtime = one_thread_runtime();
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
    fn futures_are_send_sync_unpin_and_unwind_safe() {
        fn check<T: Send + Sync + Unpin + UnwindSafe + RefUnwindSafe + 'static>() {}
        check::<Offload<u8>>();
        check::<Parallel<u8>>();
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn a_panic_of_the_work_reaches_the_caller() {
        runtime().block_on(async { Job::blocking(|| -> u8 { panic!("boom") }).await });
    }

    #[test]
    #[should_panic(expected = "polled after completion")]
    fn a_job_polled_after_completion_panics() {
        runtime().block_on(async {
            let mut job = Job::blocking(|| 1);
            assert_eq!((&mut job).await, 1);
            // A poll of a job that returned its result.
            core::future::poll_fn(|cx| Pin::new(&mut job).poll(cx)).await
        });
    }

    #[test]
    fn a_limit_allows_at_least_one_job() {
        assert_eq!(OffloadLimit::new(0).jobs(), 1);
        assert_eq!(free_places(&OffloadLimit::new(0)), 1);
        assert_eq!(OffloadLimit::new(3).jobs(), 3);
        assert_eq!(OffloadLimit::new(usize::MAX).jobs(), usize::MAX);
        // The default limit is computed once, and every handle has it.
        let default = OffloadLimit::per_runtime();
        assert_eq!(
            default.jobs(),
            thread::available_parallelism().map_or(1, usize::from)
        );
        assert!(default.shares_places_with(&OffloadLimit::per_runtime()));
        // A clone shares the places, a new limit has its own.
        let limit = OffloadLimit::new(2);
        assert!(limit.shares_places_with(&limit.clone()));
        assert!(!limit.shares_places_with(&OffloadLimit::new(2)));
        assert!(!limit.shares_places_with(&default));
        assert_eq!(format!("{limit:?}"), "OffloadLimit { jobs: 2, .. }");
    }

    #[test]
    fn the_default_limit_has_places_on_each_runtime() {
        let default = OffloadLimit::per_runtime();
        let (one, other) = (runtime(), runtime());
        let places = default.places_on(one.handle());
        assert!(Arc::ptr_eq(&places, &default.places_on(one.handle())));
        assert!(!Arc::ptr_eq(&places, &default.places_on(other.handle())));
        assert_eq!(lock(&places.queue).free, default.jobs());
        // A limit that was set has the same places on every runtime.
        let limit = OffloadLimit::new(1);
        assert!(Arc::ptr_eq(
            &limit.places_on(one.handle()),
            &limit.places_on(other.handle())
        ));
    }

    #[test]
    fn the_default_limit_counts_the_jobs_of_each_runtime_apart() {
        within(|| {
            let default = OffloadLimit::per_runtime();
            // The only thread of this pool is busy, so the jobs of the
            // default limit take every place on its runtime and queue in
            // its pool, and one more waits for a place.
            let full = one_thread_runtime();
            let (started, busy_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let (busy, jobs, waiting) = {
                let _context = full.enter();
                let busy = Job::blocking(gated(started, wait));
                busy_started.recv().expect("the busy job starts");
                let jobs: Vec<Job<()>> = (0..default.jobs())
                    .map(|_| Job::limited(&default, || ()))
                    .collect();
                (busy, jobs, Job::limited(&default, || ()))
            };
            assert!(jobs.iter().all(is_handed));
            assert!(is_waiting(&waiting));
            // A job of another runtime has places of its own. With one
            // count for the process, it would wait for the busy pool.
            assert_eq!(
                runtime().block_on(async { Job::limited(&default, || 5).await }),
                5
            );
            drop(release);
            full.block_on(async move {
                busy.await;
                for job in jobs {
                    job.await;
                }
                waiting.await;
            });
        });
    }

    #[test]
    fn the_default_limit_forgets_runtimes_without_jobs() {
        within(|| {
            let default = OffloadLimit::per_runtime();
            for _ in 0..40 {
                runtime().block_on(async { Job::limited(&default, || ()).await });
            }
            // Other tests may hold the places of a few runtimes.
            let entries = lock(registry()).places.len();
            assert!(entries < 40, "{entries} runtimes kept");
        });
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
                assert!(is_handed(&first));
                first_started.recv().expect("the first job starts");
                let ended = Arc::clone(&first_ended);
                let second = Job::limited(&limit, move || ended.load(Ordering::SeqCst));
                assert!(is_waiting(&second));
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
    fn a_thread_of_the_pool_runs_the_waiting_jobs_of_its_runtime() {
        within(|| {
            let limit = OffloadLimit::new(1);
            runtime().block_on(async {
                let (started, first_started) = mpsc::channel();
                let (release, wait) = mpsc::channel::<()>();
                let gate = gated(started, wait);
                let first = Job::limited(&limit, move || {
                    gate();
                    thread::current().id()
                });
                first_started.recv().expect("the first job starts");
                let waiting: Vec<Job<thread::ThreadId>> = (0..8)
                    .map(|_| Job::limited(&limit, || thread::current().id()))
                    .collect();
                assert!(waiting.iter().all(is_waiting));
                drop(release);
                // The thread that ran the first job runs the others in turn,
                // and starts no other thread of the pool for them.
                let thread = first.await;
                for job in waiting {
                    assert_eq!(job.await, thread);
                }
            });
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn a_waiting_job_of_another_runtime_runs_on_the_pool_of_its_runtime() {
        within(|| {
            let named = |name: &'static str| {
                ::tokio::runtime::Builder::new_current_thread()
                    .thread_name(name)
                    .build()
                    .expect("a runtime starts")
            };
            let (one, other) = (named("one"), named("other"));
            let limit = OffloadLimit::new(1);
            let name = || thread::current().name().map(str::to_owned);
            let (started, first_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let gate = gated(started, wait);
            let first = {
                let _context = one.enter();
                Job::limited(&limit, move || {
                    gate();
                    name()
                })
            };
            first_started.recv().expect("the first job starts");
            let second = {
                let _context = other.enter();
                Job::limited(&limit, name)
            };
            assert!(is_waiting(&second));
            drop(release);
            assert_eq!(block_on_parked(first).as_deref(), Some("one"));
            assert_eq!(block_on_parked(second).as_deref(), Some("other"));
            assert_eq!(free_places(&limit), 1);
        });
    }

    #[test]
    fn a_job_whose_pool_cannot_start_a_thread_runs_in_its_task() {
        within(|| {
            // No system maps a stack this large, so this pool never starts
            // a thread and Tokio panics in `spawn_blocking`.
            let no_threads = ::tokio::runtime::Builder::new_current_thread()
                .thread_stack_size(usize::MAX & !0xffff)
                .build()
                .expect("a runtime starts");
            let limit = OffloadLimit::new(1);
            let caller = thread::current().id();
            runtime().block_on(async {
                let (started, first_started) = mpsc::channel();
                let (release, wait) = mpsc::channel::<()>();
                let first = Job::limited(&limit, gated(started, wait));
                first_started.recv().expect("the first job starts");
                let (second, unlimited) = {
                    let _context = no_threads.enter();
                    (
                        Job::limited(&limit, move || thread::current().id()),
                        // Creating a job whose pool refuses it does not panic
                        // either.
                        Job::blocking(move || thread::current().id()),
                    )
                };
                assert!(is_waiting(&second));
                // The thread of the first job hands the place to the second
                // and the pool refuses it: the panic of the refusal must not
                // reach the first job, and the place goes back.
                drop(release);
                first.await;
                assert_eq!(second.await, caller);
                assert_eq!(unlimited.await, caller);
            });
            assert_eq!(free_places(&limit), 1);
            assert_eq!(waiting_jobs(&limit), 0);
        });
    }

    #[test]
    fn a_closure_that_the_pool_drops_leaves_its_job_to_the_task() {
        within(|| {
            let caller = thread::current().id();
            let limit = OffloadLimit::new(1);
            let idle = runtime();
            // A job with the place and its closure, as `launch` gives them
            // to the pool, and a job that waits for the place.
            let slot: Slot<thread::ThreadId> = Arc::new(Mutex::new(Pending::new(Box::new(|| {
                thread::current().id()
            }))));
            lock(&slot).place = Some(hold(&limit));
            let first = Job {
                state: State::Pool {
                    slot: Arc::clone(&slot),
                    places: limit.places.clone(),
                },
            };
            let runner = Runner {
                slot: Some(slot),
                runtime: idle.handle().id(),
            };
            let second = {
                let _context = idle.enter();
                Job::limited(&limit, || thread::current().id())
            };
            assert!(is_waiting(&second));
            // The pool drops closures that it did not run when its runtime
            // shuts down. The first job then runs in its task, and its place
            // goes to the second, which runs on the pool.
            drop(runner);
            assert_eq!(block_on_parked(first), caller);
            assert_ne!(block_on_parked(second), caller);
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
            let runtime = one_thread_runtime();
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
                assert!(is_handed(&queued));
                drop(queued);
                // The closure is still in the pool, with the place, so no
                // other job of the limit goes there.
                assert_eq!(free_places(&limit), 0);
                let next = Job::limited(&limit, || 3);
                assert!(is_waiting(&next));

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
                assert!(is_waiting(&second));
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
            let (started, first_started) = mpsc::channel();
            let (release, wait) = mpsc::channel::<()>();
            let (first, second) = {
                let _context = idle.enter();
                (
                    Job::limited(&limit, gated(started, wait)),
                    Job::limited(&limit, || 2),
                )
            };
            first_started.recv().expect("the first job starts");
            assert!(is_waiting(&second));
            drop(release);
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
        assert!(is_waiting(&job));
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
    fn a_panic_of_waiting_work_that_runs_after_another_job_gives_its_place_on() {
        within(|| {
            let limit = OffloadLimit::new(1);
            runtime().block_on(async {
                let held = hold(&limit);
                let panics = ::tokio::spawn(Job::limited(&limit, || -> u8 { panic!("boom") }));
                let after = Job::limited(&limit, || 4);
                drop(held);
                assert!(panics.await.expect_err("the work panics").is_panic());
                assert_eq!(after.await, 4);
            });
            assert_eq!(free_places(&limit), 1);
        });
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
