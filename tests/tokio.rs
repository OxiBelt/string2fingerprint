//! Checks that the asynchronous interface of the `tokio` feature gives what
//! the synchronous one gives, through the public items only.

use std::future::{Future, poll_fn};
use std::io;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::Path;
use std::pin::{Pin, pin};
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Wake, Waker};
use std::thread;
use std::time::Duration;

use string2fingerprint::fingerprint::{Fingerprint, fingerprints};
use string2fingerprint::model::{DEFAULT_MODEL, EmbeddedModel, ModelError};
use string2fingerprint::prelude::*;
use string2fingerprint::tokio::fingerprint::FingerprintReader;
use string2fingerprint::tokio::{
    AsyncDetectionStream, AsyncDetector, AsyncScoreStream, AsyncScorer, DEFAULT_INLINE_LIMIT,
};
use tempfile::{Builder, TempDir};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt, ReadBuf};

const ATTACKS: &str = include_str!("data/attacks.tsv");
const BENIGN: &str = include_str!("data/benign.txt");

/// Every development string, attacks first, and all of them in one input.
fn inputs() -> Vec<Vec<u8>> {
    let mut inputs: Vec<Vec<u8>> = ATTACKS
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(_, payload)| payload.as_bytes().to_vec())
        .chain(BENIGN.lines().map(|line| line.as_bytes().to_vec()))
        .collect();
    inputs.push(inputs.concat());
    inputs
}

/// The development strings repeated to more than two chunks of the streams
/// (`2 * 65_536` bytes), so that streams score on the pool while more is
/// written. Only the tests of streams and readers use it, because scoring it
/// without optimizations takes long on a target without a SIMD kernel.
fn long_input() -> Vec<u8> {
    let all = inputs().pop().expect("there are inputs");
    all.into_iter().cycle().take(140_000).collect()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .build()
        .expect("a runtime starts")
}

fn model_fixture_dir_in(parent: &Path) -> TempDir {
    Builder::new()
        .prefix("s2fp-tokio-")
        .rand_bytes(12)
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(parent)
        .expect("an exclusive private temporary directory")
}

async fn write_model_fixture(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .await?;
    file.write_all(bytes).await?;
    file.flush().await
}

/// How long a test of the offload limit may take before it counts as hung:
/// long enough for a debug build on a slow target, short enough to fail
/// before the CI job times out.
const HUNG: Duration = Duration::from_secs(240);

/// Runs `test` on a thread of its own and fails when it takes longer than
/// [`HUNG`], so that a job that never starts fails the test instead of
/// stalling the run.
fn within<T: Send + 'static>(test: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    let test = thread::spawn(move || {
        let _ = done.send(test());
    });
    match result.recv_timeout(HUNG) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Disconnected) => match test.join() {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok(()) => unreachable!("the test sent no result"),
        },
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the test hung"),
    }
}

/// Spawns work on the blocking pool of the current runtime that reports its
/// start on the returned receiver and then blocks until the returned sender
/// is dropped.
fn gate() -> (
    mpsc::Sender<()>,
    mpsc::Receiver<()>,
    tokio::task::JoinHandle<()>,
) {
    let (release, wait) = mpsc::channel::<()>();
    let (started, running) = mpsc::channel();
    let work = tokio::task::spawn_blocking(move || {
        let _ = started.send(());
        let _ = wait.recv();
    });
    (release, running, work)
}

/// A current-thread runtime whose blocking pool has one thread.
fn one_thread_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()
        .expect("a runtime starts")
}

/// A future of some jobs, which the caller created before boxing it.
type Jobs = Pin<Box<dyn Future<Output = ()> + Send>>;

fn boxed<T>(jobs: impl Future<Output = T> + Send + 'static) -> Jobs {
    Box::pin(async move {
        let _ = jobs.await;
    })
}

/// Polls `future` once, which must complete it.
fn now<F: Future>(future: F) -> F::Output {
    match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(output) => output,
        Poll::Pending => panic!("the future is not ready"),
    }
}

/// Returns whether the jobs that `second` creates wait for the place that
/// the job of `first` takes.
///
/// The job of `first` is created on a runtime whose blocking pool has one
/// thread, which a gate holds, so the job takes a place and stays queued
/// there. The jobs of `second` are created on another such runtime, whose
/// only thread a second gate holds, and a probe queues behind them there.
/// When the second gate opens, that pool runs its queue in order. A job of
/// `second` that had a place of its own queued before the probe and is done
/// while the probe runs; one that waits for the place of the first job,
/// which cannot end while the first gate is closed, is not.
fn waits_for_the_first(
    first: impl FnOnce() -> Jobs + Send + 'static,
    second: impl FnOnce() -> Jobs + Send + 'static,
) -> bool {
    within(|| {
        let (holder, other) = (one_thread_runtime(), one_thread_runtime());
        let (release_holder, holder_started, holder_busy) = {
            let _context = holder.enter();
            gate()
        };
        holder_started.recv().expect("the first pool runs its gate");
        let first = {
            let _context = holder.enter();
            first()
        };
        let (release, started, busy) = {
            let _context = other.enter();
            gate()
        };
        started.recv().expect("the second pool runs its gate");
        let (mut second, (release_probe, probe_started, probe)) = {
            let _context = other.enter();
            (second(), gate())
        };
        drop(release);
        probe_started
            .recv()
            .expect("the second pool runs the probe");
        let waits = second
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
            .is_pending();
        drop(release_probe);
        drop(release_holder);
        other.block_on(async move {
            busy.await.expect("the gate ends");
            probe.await.expect("the probe ends");
            holder_busy.await.expect("the gate ends");
            first.await;
            if waits {
                second.await;
            }
        });
        waits
    })
}

/// Polls `future` to completion on this thread without a Tokio runtime.
fn block_on_without_runtime<F: Future>(future: F) -> F::Output {
    struct Unpark(thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

/// Returns its input in parts of at most `part` bytes.
struct Parts {
    input: Vec<u8>,
    at: usize,
    part: usize,
}

impl AsyncRead for Parts {
    fn poll_read(
        mut self: Pin<&mut Self>,
        _: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        let take = self
            .part
            .min(self.input.len() - self.at)
            .min(buffer.remaining());
        let at = self.at;
        buffer.put_slice(&self.input[at..at + take]);
        self.at += take;
        Poll::Ready(Ok(()))
    }
}

fn assert_send_static<T: Send + 'static>(_: &T) {}

#[test]
fn the_scorer_scores_as_the_synchronous_one() {
    let sync = Scorer::new();
    runtime().block_on(async {
        for scorer in [
            AsyncScorer::new(),
            AsyncScorer::new().with_inline_limit(0),
            AsyncScorer::new().with_inline_limit(usize::MAX),
        ] {
            for input in inputs() {
                let expected = sync.score(&input);
                let future = scorer.score(input.clone());
                assert_send_static(&future);
                assert_eq!(future.await, expected);
                assert_eq!(scorer.logits(input.clone()).await, sync.logits(&input));
                assert_eq!(
                    scorer.windows(input.clone()).await,
                    sync.windows(&input).collect::<Vec<_>>()
                );
            }
            let inputs = inputs();
            assert_eq!(
                scorer.score_fields(inputs.clone()).await,
                sync.score_fields(&inputs)
            );
            assert_eq!(
                scorer.score_batch(inputs.clone()).await,
                sync.score_batch(&inputs)
            );
            for threads in [0, 1, 3, 1000] {
                assert_eq!(
                    scorer.score_parallel(inputs.clone(), threads).await,
                    sync.score_batch(&inputs)
                );
            }
            assert_eq!(scorer.score_parallel(Vec::<Vec<u8>>::new(), 0).await, []);
            assert!(scorer.kernel_self_test().await);
        }
    });
}

#[test]
fn the_detector_decides_as_the_synchronous_one() {
    for preset in Preset::ALL {
        let sync = Detector::with_preset(*preset);
        let detector = AsyncDetector::from(*preset);
        runtime().block_on(async {
            for input in inputs() {
                let expected = sync.detect(&input);
                let future = detector.detect(input.clone());
                assert_send_static(&future);
                assert_eq!(future.await, expected);
                assert_eq!(
                    detector.is_flagged(input.clone()).await,
                    expected.is_flagged()
                );
            }
            let inputs = inputs();
            assert_eq!(
                detector.detect_fields(inputs.clone()).await,
                sync.detect_fields(&inputs)
            );
            assert_eq!(
                detector.detect_batch(inputs.clone()).await,
                sync.detect_batch(&inputs)
            );
            assert_eq!(
                detector.detect_parallel(inputs.clone(), 4).await,
                sync.detect_batch(&inputs)
            );
            let scorer = detector.to_scorer();
            assert_eq!(scorer.inline_limit(), DEFAULT_INLINE_LIMIT);
            assert_eq!(
                scorer.score(inputs[0].clone()).await,
                sync.scorer().score(&inputs[0])
            );
        });
    }
}

#[test]
fn streams_give_the_result_of_the_whole_input_however_it_is_split() {
    let scorer = AsyncScorer::new();
    let detector = AsyncDetector::new();
    runtime().block_on(async {
        for input in inputs().into_iter().chain([long_input()]) {
            let expected = scorer.scorer().score(&input);
            for part in [1, 100, 4096, 65_535, 65_536, 100_000, input.len().max(1)] {
                // Single bytes of the long input take minutes without
                // optimizations on a target without a SIMD kernel.
                if input.len() / part > 10_000 {
                    continue;
                }
                let mut stream: AsyncScoreStream = scorer.stream();
                let mut detection: AsyncDetectionStream = detector.stream();
                for piece in input.chunks(part) {
                    stream.update(piece).await;
                    detection.update(piece).await;
                }
                assert_eq!(stream.len(), input.len() as u64);
                assert_eq!(stream.finish().await, expected);
                assert!(stream.is_empty());
                assert_eq!(detection.finish().await, detector.detector().detect(&input));
            }
        }
    });
}

#[test]
fn stream_progress_never_exceeds_the_result() {
    let scorer = AsyncScorer::new();
    runtime().block_on(async {
        let input = long_input();
        let expected = scorer.scorer().score(&input);
        let mut stream = scorer.stream();
        let mut last = Scores::ZERO;
        for piece in input.chunks(10_000) {
            stream.update(piece).await;
            let scores = stream.scores();
            for category in Category::ALL {
                assert!(scores.get(category) >= last.get(category));
                assert!(scores.get(category) <= expected.get(category));
            }
            last = scores;
        }
        stream.flush().await.expect("flushing never fails");
        // Every complete window is scored after a flush.
        let mut sync = scorer.scorer().stream();
        sync.update(&input);
        assert_eq!(stream.scores(), sync.scores());
        assert_eq!(stream.finish().await, expected);
    });
}

#[test]
fn streams_are_async_writers() {
    let detector = AsyncDetector::new();
    runtime().block_on(async {
        let input = long_input();
        let mut stream = detector.stream();
        let mut reader = Parts {
            input: input.clone(),
            at: 0,
            part: 3000,
        };
        let copied = tokio::io::copy(&mut reader, &mut stream)
            .await
            .expect("the stream never fails");
        assert_eq!(copied, input.len() as u64);
        stream.shutdown().await.expect("the stream never fails");
        assert_eq!(stream.finish().await, detector.detector().detect(&input));
        assert_eq!(stream.write(&[]).await.expect("never fails"), 0);
    });
}

#[test]
fn a_reset_discards_the_input_and_running_work() {
    let scorer = AsyncScorer::new();
    runtime().block_on(async {
        let input = long_input();
        let mut stream = scorer.stream();
        // Two chunks: one is on the pool when the reset comes.
        stream.update(&input[..140_000]).await;
        stream.reset();
        assert!(stream.is_empty());
        assert_eq!(stream.scores(), Scores::ZERO);
        stream.update(b"name=alice").await;
        assert_eq!(stream.finish().await, scorer.scorer().score(b"name=alice"));
    });
}

#[test]
fn cancelled_updates_keep_what_they_buffered() {
    let scorer = AsyncScorer::new();
    runtime().block_on(async {
        let input = long_input();
        let mut stream = scorer.stream();
        // Cancel each update after its first poll.
        let mut at = 0;
        while at < input.len() {
            let before = stream.len();
            {
                let mut update = pin!(stream.update(&input[at..]));
                std::future::poll_fn(|cx| {
                    let _ = update.as_mut().poll(cx);
                    Poll::Ready(())
                })
                .await;
            }
            at += usize::try_from(stream.len() - before).expect("fits");
        }
        assert_eq!(stream.finish().await, scorer.scorer().score(&input));
    });
}

#[test]
fn readers_give_the_result_of_the_whole_input() {
    let scorer = AsyncScorer::new();
    let detector = AsyncDetector::new();
    runtime().block_on(async {
        for input in inputs().into_iter().chain([long_input()]) {
            for part in [1, 777, 8192, 70_000] {
                let reader = Parts {
                    input: input.clone(),
                    at: 0,
                    part,
                };
                let scores = scorer.score_reader(reader).await.expect("no read fails");
                assert_eq!(scores, scorer.scorer().score(&input));
            }
            let bounded = (&input[..]).take(1000);
            let detection = detector
                .detect_reader(bounded)
                .await
                .expect("no read fails");
            assert_eq!(
                detection,
                detector.detector().detect(&input[..input.len().min(1000)])
            );
        }
    });
}

#[test]
fn a_reader_error_is_returned() {
    struct Failing;
    impl AsyncRead for Failing {
        fn poll_read(
            self: Pin<&mut Self>,
            _: &mut Context<'_>,
            _: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            Poll::Ready(Err(io::ErrorKind::ConnectionReset.into()))
        }
    }
    runtime().block_on(async {
        let error = AsyncDetector::new()
            .detect_reader(Failing)
            .await
            .expect_err("the read fails");
        assert_eq!(error.kind(), io::ErrorKind::ConnectionReset);
    });
}

#[test]
fn fingerprint_readers_give_the_windows_of_the_whole_input() {
    runtime().block_on(async {
        for input in inputs().into_iter().chain([long_input()]) {
            let expected: Vec<Fingerprint> = fingerprints(&input).collect();
            let mut reader = FingerprintReader::new(Parts {
                input: input.clone(),
                at: 0,
                part: 1000,
            });
            let mut windows = Vec::new();
            while let Some(window) = reader.next_window().await.expect("no read fails") {
                windows.push(window.clone());
            }
            assert_eq!(windows, expected);
            assert_eq!(reader.len(), input.len() as u64);
        }
    });
}

#[test]
fn models_load_from_bytes_and_files() {
    runtime().block_on(async {
        for model in EmbeddedModel::ALL {
            let parsed = string2fingerprint::tokio::model::from_bytes(model.bytes())
                .await
                .expect("embedded models are valid");
            assert_eq!(parsed, model.load());
        }
        assert_eq!(
            string2fingerprint::tokio::model::from_bytes(Vec::new()).await,
            Err(ModelError::Truncated)
        );

        let dir = model_fixture_dir_in(&std::env::temp_dir());
        let result = async {
            let good = dir.path().join("default.s2fp");
            write_model_fixture(&good, DEFAULT_MODEL).await?;
            let model = string2fingerprint::tokio::model::read(&good).await?;
            assert_eq!(model, string2fingerprint::model::Model::embedded());

            let bad = dir.path().join("bad.s2fp");
            write_model_fixture(&bad, b"not a model").await?;
            let error = string2fingerprint::tokio::model::read(&bad)
                .await
                .expect_err("not a model");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert!(
                error
                    .get_ref()
                    .and_then(|e| e.downcast_ref::<ModelError>())
                    .is_some()
            );

            let long = dir.path().join("long.s2fp");
            write_model_fixture(&long, &vec![0u8; 8 << 20]).await?;
            let error = string2fingerprint::tokio::model::read(&long)
                .await
                .expect_err("too long");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);

            let missing = string2fingerprint::tokio::model::read(dir.path().join("missing"))
                .await
                .expect_err("missing");
            assert_eq!(missing.kind(), io::ErrorKind::NotFound);
            io::Result::Ok(())
        }
        .await;
        dir.close().expect("the directory is removed");
        result.expect("the files are written");
    });
}

#[test]
fn model_fixture_dir_ignores_preplanted_pid_path() {
    let parent = tempfile::tempdir().expect("a temporary parent");
    let legacy = parent
        .path()
        .join(format!("s2fp-tokio-{}", std::process::id()));
    std::fs::create_dir(&legacy).expect("an attacker-controlled directory");
    let marker = parent.path().join("marker");
    std::fs::write(&marker, b"unchanged").expect("a sentinel");
    symlink(&marker, legacy.join("default.s2fp")).expect("a planted fixture link");

    let dir = model_fixture_dir_in(parent.path());
    assert_ne!(dir.path(), legacy);
    let mode = std::fs::metadata(dir.path())
        .expect("the private directory")
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0, "other users cannot enter the directory");
    runtime()
        .block_on(write_model_fixture(
            &dir.path().join("default.s2fp"),
            DEFAULT_MODEL,
        ))
        .expect("a new fixture file");
    assert_eq!(std::fs::read(marker).unwrap(), b"unchanged");
}

#[test]
fn model_fixture_write_rejects_a_symlink() {
    let dir = model_fixture_dir_in(&std::env::temp_dir());
    let marker = dir.path().join("marker");
    std::fs::write(&marker, b"unchanged").expect("a sentinel");
    let link = dir.path().join("default.s2fp");
    symlink(&marker, &link).expect("a planted fixture link");

    let error = runtime()
        .block_on(write_model_fixture(&link, DEFAULT_MODEL))
        .expect_err("an existing symlink is refused");
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(marker).unwrap(), b"unchanged");
}

#[test]
fn every_future_completes_without_a_runtime() {
    let detector = AsyncDetector::new()
        .with_inline_limit(0)
        .with_offload_limit(1);
    let input = inputs().pop().expect("there are inputs");
    // A future created outside a runtime takes no place under the offload
    // limit, so none waits for another.
    let first = detector.detect(input.clone());
    let detection = block_on_without_runtime(detector.detect(input.clone()));
    assert_eq!(detection, detector.detector().detect(&input));
    assert_eq!(block_on_without_runtime(first), detection);
    let parallel = block_on_without_runtime(detector.detect_parallel(vec![input.clone(); 3], 3));
    assert_eq!(parallel, vec![detection; 3]);
    let read = block_on_without_runtime(detector.detect_reader(&input[..]));
    assert_eq!(read.expect("no read fails"), detection);
    let model =
        block_on_without_runtime(string2fingerprint::tokio::model::from_bytes(DEFAULT_MODEL));
    assert!(model.is_ok());
}

#[test]
fn work_runs_on_a_current_thread_runtime() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("a runtime starts");
    let detector = AsyncDetector::new();
    let input = inputs().pop().expect("there are inputs");
    let expected = detector.detector().detect(&input);
    let detection = runtime.block_on(async {
        let worker = detector.clone();
        let task = tokio::spawn(async move { worker.detect(input).await });
        task.await.expect("the task completes")
    });
    assert_eq!(detection, expected);
}

#[test]
fn stream_progress_follows_small_writes() {
    // An attack that the synchronous stream flags early, in small parts.
    let mut body = b"name=alice&comment=".to_vec();
    body.extend(
        std::iter::repeat_n(
            b"%3Cscript%3Ealert(document.cookie)%3C%2Fscript%3E ".as_slice(),
            40,
        )
        .flatten(),
    );
    let sync = Detector::new();
    let first_sync = {
        let mut stream = sync.stream();
        body.chunks(128).position(|part| {
            stream.update(part);
            stream.detection().is_flagged()
        })
    };
    let first_sync = first_sync.expect("the synchronous stream flags the body");
    let detector = AsyncDetector::new();
    runtime().block_on(async {
        let mut stream = detector.stream();
        let mut first = None;
        for (index, part) in body.chunks(128).enumerate() {
            stream.update(part).await;
            if stream.detection().is_flagged() {
                first = Some(index);
                break;
            }
        }
        // Each write of 128 bytes is at most the inline limit, so it is
        // scored at once: the stream flags at the same part.
        assert_eq!(first, Some(first_sync));
    });
}

#[test]
fn futures_and_streams_can_be_spawned_and_shared() {
    fn assert_send_sync<T: Send + Sync + 'static>(_: &T) {}
    let scorer = AsyncScorer::new();
    let detector = AsyncDetector::new();
    assert_send_sync(&scorer.stream());
    assert_send_sync(&detector.stream());
    assert_send_sync(&scorer.score(Vec::new()));
    assert_send_sync(&detector.detect_parallel(vec![Vec::<u8>::new()], 2));
    assert_send_static(&scorer.score_reader(&b"input"[..]));
    assert_send_static(&detector.detect_reader(&b"input"[..]));
    runtime().block_on(async {
        // The futures own their input even when an argument borrows.
        let headers = [String::from("Host: example.com"), String::from("X-Id: 1")];
        let fields = scorer.score_fields(headers.iter().map(|header| header.as_bytes().to_vec()));
        let path = std::path::PathBuf::from("missing.s2fp");
        let model = string2fingerprint::tokio::model::read(&path);
        drop(headers);
        drop(path);
        let fields = tokio::spawn(fields).await.expect("the task completes");
        assert_eq!(
            fields,
            scorer
                .scorer()
                .score_fields([&b"Host: example.com"[..], b"X-Id: 1"])
        );
        let model = tokio::spawn(model).await.expect("the task completes");
        assert_eq!(model.expect_err("missing").kind(), io::ErrorKind::NotFound);
    });
}

#[test]
fn the_prelude_names_the_asynchronous_items() {
    use string2fingerprint::prelude::{AsyncDetector as Detector2, AsyncScorer as Scorer2};
    let detector = Detector2::default();
    assert_eq!(detector.inline_limit(), DEFAULT_INLINE_LIMIT);
    assert_eq!(Scorer2::default().inline_limit(), DEFAULT_INLINE_LIMIT);
}

#[test]
fn offload_limits_default_to_the_cpus_and_allow_at_least_one_job() {
    let cpus = thread::available_parallelism().map_or(1, usize::from);
    assert_eq!(AsyncScorer::new().offload_limit(), cpus);
    assert_eq!(AsyncDetector::new().offload_limit(), cpus);
    assert_eq!(AsyncScorer::new().with_offload_limit(0).offload_limit(), 1);
    assert_eq!(
        AsyncDetector::new().with_offload_limit(0).offload_limit(),
        1
    );
    assert_eq!(AsyncScorer::new().with_offload_limit(3).offload_limit(), 3);
    assert_eq!(
        AsyncDetector::new()
            .with_offload_limit(usize::MAX)
            .offload_limit(),
        usize::MAX
    );
    let detector = AsyncDetector::new()
        .with_inline_limit(7)
        .with_offload_limit(2);
    assert_eq!(detector.clone().offload_limit(), 2);
    let scorer = detector.to_scorer();
    assert_eq!((scorer.inline_limit(), scorer.offload_limit()), (7, 2));
}

#[test]
fn clones_streams_batches_and_derived_scorers_share_the_offload_limit() {
    let detector = AsyncDetector::new().with_offload_limit(1);
    let input = inputs().pop().expect("there are inputs");
    let first = {
        let (detector, input) = (detector.clone(), input.clone());
        move || boxed(detector.detect(input))
    };
    let clone = {
        let (detector, input) = (detector.clone(), input.clone());
        move || boxed(detector.clone().is_flagged(input))
    };
    assert!(waits_for_the_first(first.clone(), clone));
    let derived = {
        let (detector, input) = (detector.clone(), input.clone());
        move || boxed(detector.to_scorer().score(input))
    };
    assert!(waits_for_the_first(first.clone(), derived));
    let self_test = {
        let detector = detector.clone();
        move || boxed(detector.to_scorer().kernel_self_test())
    };
    assert!(waits_for_the_first(first.clone(), self_test));
    let stream = {
        let (detector, input) = (detector.clone(), input.clone());
        move || {
            // Every part of this stream goes to the pool.
            let mut stream = detector.with_inline_limit(0).stream();
            now(stream.update(&input));
            boxed(async move { stream.finish().await })
        }
    };
    assert!(waits_for_the_first(first.clone(), stream));
    let parallel = {
        let (detector, input) = (detector.clone(), input.clone());
        move || boxed(detector.detect_parallel(vec![input; 2], 2))
    };
    assert!(waits_for_the_first(first.clone(), parallel));
    // A limit set again is a limit of its own, with a free place.
    let own = {
        let (detector, input) = (detector.clone(), input.clone());
        move || boxed(detector.with_offload_limit(1).detect(input))
    };
    assert!(!waits_for_the_first(first, own));
}

#[test]
fn a_job_that_waits_starts_although_no_task_of_its_runtime_runs() {
    let scorer = AsyncScorer::new().with_offload_limit(1);
    let input = inputs().pop().expect("there are inputs");
    let expected = scorer.scorer().score(&input);
    within(move || {
        // Created on a runtime that no thread drives, and driven by another
        // executor: the second waits for the place of the first, which is
        // not polled until the second is done.
        let idle = tokio::runtime::Builder::new_current_thread()
            .build()
            .expect("a runtime starts");
        let (first, second) = {
            let _context = idle.enter();
            (scorer.score(input.clone()), scorer.score(input.clone()))
        };
        assert_eq!(block_on_without_runtime(second), expected);
        assert_eq!(block_on_without_runtime(first), expected);

        // The only worker of a runtime blocks on the futures in another
        // executor.
        let one_worker = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .expect("a runtime starts");
        let both = one_worker.block_on(async move {
            tokio::spawn(async move {
                let first = scorer.score(input.clone());
                let second = scorer.score(input);
                (
                    block_on_without_runtime(first),
                    block_on_without_runtime(second),
                )
            })
            .await
            .expect("the task completes")
        });
        assert_eq!(both, (expected, expected));
    });
}

#[test]
fn streams_readers_and_parallel_batches_complete_under_a_limit_of_one() {
    // Every part of a stream goes to the pool.
    let scorer = AsyncScorer::new()
        .with_inline_limit(0)
        .with_offload_limit(1);
    let input = inputs().pop().expect("there are inputs");
    let expected = scorer.scorer().score(&input);
    within(move || {
        runtime().block_on(async {
            let mut tasks = Vec::new();
            for _ in 0..3 {
                let scorer = scorer.clone();
                let input = input.clone();
                tasks.push(tokio::spawn(async move {
                    let mut stream = scorer.stream();
                    for part in input.chunks(1000) {
                        stream.update(part).await;
                    }
                    stream.finish().await
                }));
            }
            let reader = Parts {
                input: input.clone(),
                at: 0,
                part: 700,
            };
            let read = scorer.score_reader(reader);
            // More shares than places: each share waits for a place of its
            // own.
            let parallel = scorer.score_parallel(vec![input.clone(); 6], 6);
            assert_eq!(parallel.await, vec![expected; 6]);
            assert_eq!(read.await.expect("no read fails"), expected);
            for task in tasks {
                assert_eq!(task.await.expect("the task completes"), expected);
            }
        });
    });
}

#[test]
fn dropped_futures_give_their_places_back() {
    let detector = AsyncDetector::new().with_offload_limit(1);
    let input = inputs().pop().expect("there are inputs");
    let expected = detector.detector().detect(&input);
    within(move || {
        runtime().block_on(async {
            // This one holds the place until its work ends, and the next
            // ones wait for it and are dropped, some after a poll.
            drop(detector.detect(input.clone()));
            for polls in 0..8 {
                let mut waiting = pin!(detector.detect(input.clone()));
                for _ in 0..polls % 2 {
                    poll_fn(|cx| {
                        let _ = waiting.as_mut().poll(cx);
                        Poll::Ready(())
                    })
                    .await;
                }
            }
            let mut stream = detector.clone().with_inline_limit(0).stream();
            stream.update(&input).await;
            drop(stream);
            // A leaked place would make this wait forever.
            assert_eq!(detector.detect(input.clone()).await, expected);
        });
    });
}
