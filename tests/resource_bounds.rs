//! Checks the resource bounds of the input contract against inputs that an
//! attacker who knows the fingerprint would choose: threats D1 and D2 of
//! `docs/threat-model.md`.
//!
//! A counting allocator shows that scoring, deciding, streaming, and
//! fingerprinting allocate no heap memory, whatever the content and the
//! length. A thread with a small stack shows that the stack they need does
//! not grow with the input. The n-grams of each byte are bounded, so the
//! work of each byte does not depend on its content.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write as _;
use std::thread;

use string2fingerprint::fingerprint::{self, BLOCK_LEN, Fingerprinter};
use string2fingerprint::kernel::Kernel;
use string2fingerprint::model::Model;
use string2fingerprint::{Detector, Preset, ScoreStream, Scorer, Scores};

/// Counts the allocations of each thread, so that tests running at once do
/// not disturb each other.
struct CountingAllocator;

thread_local! {
    // A constant initializer and a type without a destructor: reaching the
    // counter never allocates.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

// SAFETY: every method forwards to `System` unchanged; the counter is a
// thread-local cell that needs no allocation.
#[expect(unsafe_code, reason = "a global allocator is an unsafe trait")]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller upholds the contract of `GlobalAlloc::alloc`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: as for `alloc`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: the caller upholds the contract of `GlobalAlloc::realloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds the contract of `GlobalAlloc::dealloc`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn count() {
    // A thread that is exiting has no counter left; its allocations are not
    // those of a test.
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

/// Returns the result of `f` and the number of allocations it made on this
/// thread.
fn allocations<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let before = ALLOCATIONS.with(Cell::get);
    let value = f();
    (value, ALLOCATIONS.with(Cell::get) - before)
}

/// A deterministic generator, so that every run checks the same inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Lengths at and around the edges of blocks and windows.
const LENGTHS: [usize; 12] = [
    0,
    1,
    2,
    3,
    BLOCK_LEN - 1,
    BLOCK_LEN,
    BLOCK_LEN + 1,
    2 * BLOCK_LEN - 1,
    2 * BLOCK_LEN,
    2 * BLOCK_LEN + 1,
    3 * BLOCK_LEN + 2,
    6 * BLOCK_LEN + 7,
];

/// Returns `len` bytes that repeat `pattern`.
fn cycle(pattern: &[u8], len: usize) -> Vec<u8> {
    pattern.iter().copied().cycle().take(len).collect()
}

/// Inputs that maximize some part of the fingerprint: one byte repeated,
/// every byte value, escapes and markup at every position, invalid and
/// overlong UTF-8, and uniform and small-alphabet random bytes, which
/// reach the most distinct n-grams and buckets.
fn pathological_inputs() -> Vec<Vec<u8>> {
    const PATTERNS: &[&[u8]] = &[
        b"\x00",
        b"\xff",
        b"%",
        b"%25",
        b"%u0027",
        b"\\x27",
        b"&#x27;",
        b"'\"`",
        b"<<>>",
        b"((((",
        b"{{",
        b"../",
        b"\r\n",
        b"\xc0\xaf",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"\x80\xbf",
        b"aA0 ",
    ];
    let mut rng = Rng(0x5eed);
    let mut inputs = Vec::new();
    let all_bytes: Vec<u8> = (0..=u8::MAX).collect();
    for len in LENGTHS {
        for pattern in PATTERNS {
            inputs.push(cycle(pattern, len));
        }
        inputs.push(cycle(&all_bytes, len));
        inputs.push((0..len).map(|_| rng.next() as u8).collect());
        const ALPHABET: &[u8] = b"a0 %'\"<>/\\;|&$(){}=\r\n\x00\x80\xc0\xff";
        inputs.push(
            (0..len)
                .map(|_| ALPHABET[rng.below(ALPHABET.len())])
                .collect(),
        );
    }
    inputs
}

/// Runs every entry point that the input contract says allocates nothing,
/// and returns their scores so that the optimizer keeps them.
fn score_everything(scorer: &Scorer, detector: &Detector, model: &Model, input: &[u8]) -> Scores {
    let mut scores = scorer.score(input);
    scores = scores.max_with(scorer.logits(input).scores());
    let (head, tail) = input.split_at(input.len() / 3);
    scores = scores.max_with(scorer.score_fields([head, tail]));
    for window in scorer.windows(input) {
        scores = scores.max_with(window.scores());
    }
    for each in scorer.score_each([input, head]) {
        scores = scores.max_with(each);
    }
    let mut stream = scorer.stream();
    for part in input.chunks(97) {
        stream.update(part);
        scores = scores.max_with(stream.scores());
    }
    scores = scores.max_with(stream.finish());
    scores = scores.max_with(scorer.score_reader(input).expect("a slice reads"));
    // A stream made with `ScoreStream::new`, written through `io::Write`.
    let mut written = ScoreStream::new(scorer);
    written
        .write_all(input)
        .expect("a stream accepts every write");
    scores = scores.max_with(written.finish());

    scores = scores.max_with(detector.detect(input).scores());
    if detector.is_flagged(input) {
        scores = scores.max_with(detector.decide(scores).scores());
    }
    scores = scores.max_with(detector.detect_fields([head, tail]).scores());
    scores = scores.max_with(
        detector
            .detect_reader(input)
            .expect("a slice reads")
            .scores(),
    );
    let mut detection = detector.stream();
    for part in input.chunks(61) {
        detection
            .write_all(part)
            .expect("a stream accepts every write");
    }
    scores = scores.max_with(detection.finish().scores());

    let kernel = scorer.kernel();
    let mut fingerprinter = Fingerprinter::new();
    fingerprinter.update(input, |window| {
        scores = scores.max_with(model.score(kernel, window));
    });
    if let Some(window) = fingerprinter.finish() {
        let trace = model.trace(kernel, window);
        scores = scores.max_with(trace.scores());
    }
    let mut windows = fingerprint::fingerprints(input);
    while let Some(window) = windows.next_window() {
        scores = scores.max_with(model.score(Kernel::SCALAR, window));
        scores = scores.max_with(scorer.score_fingerprint(window));
        scores = scores.max_with(scorer.logits_fingerprint(window).scores());
        scores = scores.max_with(scorer.trace_fingerprint(window).scores());
    }
    scores
}

#[test]
fn scoring_allocates_nothing_on_any_input() {
    let model = Model::embedded();
    let scorer = Scorer::with_model(model.clone());
    // Thresholds change no work, and the models differ only in size.
    let detector = Detector::with_preset(Preset::Strict);
    for input in pathological_inputs() {
        let (scores, count) = allocations(|| score_everything(&scorer, &detector, &model, &input));
        assert_eq!(
            count,
            0,
            "{count} allocations for an input of {} bytes",
            input.len()
        );
        assert_eq!(scores.max_with(scorer.score(&input)), scores);
    }
}

#[test]
fn the_counter_sees_allocations() {
    let (vector, count) = allocations(|| vec![0u8; 16]);
    assert_eq!(vector.len(), 16);
    assert!(count >= 1);
}

#[test]
fn the_stack_does_not_grow_with_the_input() {
    // Optimized builds need less than 64 KiB on x86-64, and unoptimized
    // ones about 96 KiB. The margin covers other targets and
    // AddressSanitizer, and is far below the 2 MiB of a default thread.
    const STACK: usize = 512 * 1024;
    let model = Model::embedded();
    let scorer = Scorer::with_model(model.clone());
    let detector = Detector::new();
    let short = cycle(b"<script>alert(1)</script>", 600);
    // Longer than the stack, so that stack of at least a byte for each
    // input byte would overflow it. The test bounds the fixed stack of
    // scoring; it cannot see slower growth, such as a recursion for each
    // block. An overflow aborts the whole test binary rather than failing
    // this test.
    let long = cycle(b"' UNION SELECT %27%3C\xc0\xaf ", STACK + 3 * BLOCK_LEN);
    let expected = (scorer.score(&short), scorer.score(&long));
    let scores = thread::Builder::new()
        .stack_size(STACK)
        .spawn(move || {
            let mut stream = scorer.stream();
            for part in long.chunks(4096) {
                stream.update(part);
            }
            (
                score_everything(&scorer, &detector, &model, &short),
                scorer.score(&long),
                stream.finish(),
                detector
                    .detect_reader(&long[..])
                    .expect("a slice reads")
                    .scores(),
            )
        })
        .expect("a thread starts")
        .join()
        .expect("the thread finishes");
    assert_eq!(scores.0.max_with(expected.0), scores.0);
    assert_eq!(
        (scores.1, scores.2, scores.3),
        (expected.1, expected.1, expected.1)
    );
}

#[test]
fn the_work_of_a_byte_does_not_depend_on_its_content() {
    // Each byte ends at most one lexical bigram, one lexical trigram, one
    // shape bigram, and one shape trigram, and the work of each is a fixed
    // number of table lookups, hash steps, and counter updates. The
    // iterator has four slots for the n-grams of a byte and asserts in
    // debug builds that no byte ends more, so this test fails there if one
    // does.
    for input in pathological_inputs() {
        let (count, allocated) = allocations(|| fingerprint::ngrams(&input).count());
        assert_eq!(allocated, 0);
        assert!(
            count <= 4 * input.len(),
            "{count} n-grams in {} bytes",
            input.len()
        );
        assert_eq!(
            fingerprint::fingerprints(&input).count(),
            fingerprint::window_count(input.len())
        );
    }
}
