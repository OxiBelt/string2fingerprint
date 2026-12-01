//! Asynchronous scoring and detection for [Tokio](https://tokio.rs), with
//! the `tokio` feature.
//!
//! Scoring is CPU-bound: with an AVX-512 VNNI backend, about 10
//! microseconds for an input of one window (512 bytes) and 1.6 ms for
//! 64 KiB, and several times longer with the scalar backend. Run from an
//! asynchronous task, a long input would hold a runtime worker that long and
//! stall every other task on it. The items here run short work in the polling task and the rest
//! on Tokio's [blocking pool], and read and write through Tokio's I/O
//! traits:
//!
//! | Synchronous | Asynchronous | What it adds |
//! | --- | --- | --- |
//! | [`Detector`](crate::Detector) | [`AsyncDetector`] | a shared detector; [`Offload`] and [`Parallel`] futures that own their input |
//! | [`Scorer`](crate::Scorer) | [`AsyncScorer`] | a shared scorer; the same futures |
//! | [`DetectionStream`](crate::DetectionStream), [`ScoreStream`](crate::ScoreStream) | [`AsyncDetectionStream`], [`AsyncScoreStream`] | [`AsyncWrite`]; long parts scored on the blocking pool while the next arrives |
//! | `detect_reader`, `score_reader` on [`io::Read`](std::io::Read) | [`AsyncDetector::detect_reader`], [`AsyncScorer::score_reader`] on [`AsyncRead`] | the same pipeline |
//! | `detect_parallel`, `score_parallel` on scoped threads | the same names on the blocking pool | |
//! | [`fingerprint::Fingerprinter`](crate::fingerprint::Fingerprinter) | [`fingerprint::FingerprintReader`] | windows of an [`AsyncRead`], one at a time |
//! | [`Model::from_bytes`](crate::model::Model::from_bytes) | [`model::from_bytes`], [`model::read`] | parsing and file reading on the blocking pool |
//!
//! Everything else, such as thresholds, presets, builders, kernels, and the
//! results ([`Scores`](crate::Scores), [`Detection`](crate::Detection)), is
//! shared with the synchronous interface. A synchronous [`Detector`] built
//! with [`Detector::builder`] becomes an async one with
//! [`AsyncDetector::from`].
//!
//! ```toml
//! [dependencies]
//! string2fingerprint = { git = "https://github.com/OxiBelt/string2fingerprint", features = ["tokio"] }
//! # The runtime stays the application's own dependency.
//! tokio = { version = "1.54.1", features = ["rt-multi-thread", "macros", "net", "io-util"] }
//! ```
//!
//! ```
//! use string2fingerprint::tokio::AsyncDetector;
//! use string2fingerprint::{Category, Preset};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() {
//! let detector = AsyncDetector::with_preset(Preset::Balanced);
//! let worker = detector.clone();
//! // The future owns its input and the detector, so it can be spawned.
//! let detection = tokio::spawn(async move {
//!     worker.detect(b"/search?q=1%27%20OR%20%271%27=%271".to_vec()).await
//! })
//! .await
//! .expect("the task completes");
//! assert!(detection.contains(Category::SqlInjection));
//! # }
//! ```
//!
//! # Where work runs
//!
//! [`AsyncScorer`] and [`AsyncDetector`] have an [inline
//! limit](AsyncScorer::with_inline_limit), [`DEFAULT_INLINE_LIMIT`] bytes
//! unless set. An input of at most the limit is scored in the task that
//! polls the future, at its first poll. Fields and batches count their
//! total cost, in which every item with a window counts as at least one
//! window (512 bytes), so many short fields do not run in the task. A
//! longer input is scored on the blocking pool of the runtime that is
//! current when the method is called, as [`tokio::task::spawn_blocking`]
//! does, within the offload limit below; the future waits for the result.
//!
//! The blocking pool starts threads as work arrives, up to the runtime's
//! [`max_blocking_threads`] (512 unless set), and queues work beyond that,
//! for every user of the pool alike, such as `tokio::fs` and the name
//! resolution of `tokio::net::lookup_host`. So the jobs of the handles are
//! bounded by an [offload limit](AsyncScorer::with_offload_limit): how many
//! of them occupy the pool at once, running there or queued for a thread.
//! Unless a handle sets a limit, the jobs created on each runtime share one
//! limit of [`std::thread::available_parallelism`] jobs, since CPU-bound
//! scoring gains nothing from more threads than CPUs, so handles created
//! for each request are bounded together. Each runtime has places of its
//! own under that default, so a runtime whose blocking pool is full holds
//! no place that the jobs of another runtime need. A handle that sets a
//! limit has places of its own, which its later clones, its streams and
//! readers, its parallel batches, and the scorer of
//! [`AsyncDetector::to_scorer`] share, on whichever runtimes they create
//! jobs. Loading a model with [`model::from_bytes`] or [`model::read`]
//! takes no place.
//!
//! A job that finds a free place starts at once. Another waits in the queue
//! of its limit, holding no thread of the pool and no task of the runtime.
//! When the work of a job ends, the thread of the pool that ran it gives
//! the place to the job that waited longest: it runs that job itself when
//! the job was created on its runtime, and otherwise hands the job to the
//! pool of the job's runtime. So jobs start in the order in which they were
//! created, whether or not their futures are polled and whether or not the
//! runtime runs its tasks meanwhile, and the waiting jobs of a runtime
//! keep no more threads of its pool busy than the limit. So many large
//! untrusted bodies at once wait for each other and leave the rest of the
//! pool to its other users. A server still bounds how many inputs it holds
//! at once, and the length of each, since every waiting future holds its
//! input. At most the limit of these jobs run work at once. A job that
//! takes a place that another just gave back may still find the pool
//! without an idle thread, while the thread that gave the place back
//! returns to the pool, and the pool then starts a thread; under heavy CPU
//! load the pool may so keep more threads than the limit, most of them
//! idle until its keep-alive time ends them.
//!
//! The methods return the named futures [`Offload`] and [`Parallel`],
//! which own their input, borrow nothing, and are `Send`, `Sync`, and
//! `Unpin`, so they can be spawned or kept in a struct. Dropping one that
//! waits for a place drops the work and leaves the queue. Dropping one
//! whose job is queued in the pool drops the work at once, so the pool does
//! not run work for callers that went away, and the job keeps its place
//! until a thread of the pool takes the empty job, so the pool never holds
//! more jobs of a limit than the limit. Work that started finishes and
//! keeps its place until then, and its result is dropped.
//!
//! A future created outside a Tokio runtime runs its input in the polling
//! task and takes no place, so another executor can drive it, holding its
//! thread meanwhile. A future created inside a runtime may wait for a
//! place whichever executor polls it, and starts when a place frees even
//! if no thread drives that runtime. If the runtime shuts down before the
//! pool started a job, or the pool cannot start a thread for it because the
//! OS refuses one and the pool has none, the future runs the job itself
//! when it is next polled, without a place. A job that waits for a place
//! when its runtime shuts down keeps its turn in the queue. When a thread
//! of that runtime's pool gives the place on, it runs the job itself, and
//! dropping the runtime waits for it; otherwise the pool refuses the job,
//! which then runs in the polling task. Shutting a runtime down while many
//! of its jobs wait can so take the time of those jobs.
//!
//! # Streams and readers
//!
//! [`AsyncScoreStream`] and [`AsyncDetectionStream`] buffer what is written
//! to them, through their `update` methods or [`AsyncWrite`]. While no part
//! is being scored, they score buffered bytes of at most the inline limit
//! at once and send more to the blocking pool, under the offload limit of
//! their handle; while a part is scored there or waits for a place, up to
//! 64 KiB of the next part is buffered. So their progress
//! follows the writes, for an early stop, and a stream holds at most two
//! parts. Their `finish` methods wait for the rest and return the result of
//! the whole input, which equals that of the synchronous streams however
//! the input was split. [`AsyncScorer::score_reader`] and
//! [`AsyncDetector::detect_reader`] read an [`AsyncRead`] into such a
//! stream, so reading and scoring overlap.
//!
//! [`fingerprint::FingerprintReader`] is the low-level counterpart: it
//! returns the fingerprint of each window of an [`AsyncRead`] as soon as
//! the window is complete, for callers that run the model by hand.
//!
//! # Cooperative scheduling
//!
//! Work in the polling task takes part in Tokio's [cooperative
//! scheduling], as Tokio's own sockets and channels do: each piece of work
//! that completes, and each write to a stream, takes one unit of the task's
//! budget, and once the budget
//! is spent the future returns `Pending` and runs after the other tasks had
//! their turn. So a loop over short inputs, or a reader that is always
//! ready, cannot keep a worker to itself. Outside a Tokio runtime the
//! budget is unlimited.
//!
//! # Errors
//!
//! Scoring and deciding byte slices are infallible. The reader helpers
//! retry interrupted reads and return other reader errors.
//! [`model::from_bytes`] returns a [`ModelError`](crate::model::ModelError)
//! when model validation fails. [`model::read`] returns an `io::Error` and
//! wraps model validation errors with kind
//! [`InvalidData`](std::io::ErrorKind::InvalidData).
//!
//! A panic in work on the blocking pool, which the input contract rules
//! out, resumes in the task that awaits the future.
//!
//! # Features
//!
//! The `tokio` feature depends on Tokio with its `rt` feature, for the
//! blocking pool and the cooperative budget. That adds no dependency, and
//! an application that runs a Tokio runtime enables it already. Tokio's
//! I/O traits need no feature. The runtime, its flavor and its other
//! features are the application's choice.
//!
//! [blocking pool]: https://docs.rs/tokio/1/tokio/task/fn.spawn_blocking.html
//! [`tokio::task::spawn_blocking`]: https://docs.rs/tokio/1/tokio/task/fn.spawn_blocking.html
//! [`max_blocking_threads`]: https://docs.rs/tokio/1/tokio/runtime/struct.Builder.html#method.max_blocking_threads
//! [cooperative scheduling]: https://docs.rs/tokio/1/tokio/task/coop/index.html
//! [`AsyncRead`]: https://docs.rs/tokio/1/tokio/io/trait.AsyncRead.html
//! [`AsyncWrite`]: https://docs.rs/tokio/1/tokio/io/trait.AsyncWrite.html
//! [`Detector`]: crate::Detector
//! [`Detector::builder`]: crate::Detector::builder

mod detector;
pub mod fingerprint;
pub mod model;
mod offload;
mod pipeline;
mod scorer;
mod stream;

pub use detector::AsyncDetector;
pub use offload::{Offload, Parallel};
pub use scorer::AsyncScorer;
pub use stream::{AsyncDetectionStream, AsyncScoreStream};

/// The default inline limit of [`AsyncScorer`] and [`AsyncDetector`]: the
/// longest input, in bytes, that is scored in the polling task.
///
/// An input of 512 bytes is one window, which takes about 10 microseconds
/// with an AVX-512 VNNI backend and about 50 with the scalar one, within
/// the time that Tokio recommends between two points at which a task
/// yields.
pub const DEFAULT_INLINE_LIMIT: usize = 512;
