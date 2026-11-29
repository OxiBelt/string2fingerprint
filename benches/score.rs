//! Measures scoring throughput for every backend that the running CPU
//! supports, and on the preferred backend for inputs whose content an
//! attacker chose to make scoring slow and for text split into many short
//! fields (threats D2 and D8 of `docs/threat-model.md`).
//!
//! Run with `cargo bench`. The benchmark has no dependencies: it times
//! batches of calls with [`Instant`] and reports the fastest batch, which is
//! the least disturbed by other load. Results are indicative. Compare
//! backends on the same idle machine, and do not compare numbers taken on
//! different machines.
//!
//! Cargo passes `--bench` when it runs a benchmark for measurement. Without
//! that argument, for example under `cargo test --benches`, every case runs
//! once as a smoke test.

use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

use string2fingerprint::{Backend, Scorer};

/// Input lengths in bytes: a short field, one block, one window, and a body
/// of several windows.
const LENGTHS: [usize; 5] = [32, 256, 512, 4096, 65536];

/// Field lengths for text of `CONTENT_LEN` bytes split into fields.
const FIELD_LENGTHS: [usize; 4] = [2, 16, 64, 512];

/// How long one batch runs.
const BATCH: Duration = Duration::from_millis(60);

/// How many batches are timed for each case.
const BATCHES: usize = 5;

/// Returns `len` bytes of request-like text.
fn text(len: usize) -> Vec<u8> {
    const LINE: &[u8] =
        b"GET /catalog/items?page=12&sort=price_asc&q=blue+ceramic+mug HTTP/1.1\r\n\
        Accept-Language: en-GB,en;q=0.9,ko;q=0.8\r\n\
        Cookie: session=7f3a9c2e41d8; theme=dark\r\n";
    LINE.iter().copied().cycle().take(len).collect()
}

/// The length of the inputs whose content varies.
const CONTENT_LEN: usize = 65536;

/// Returns inputs of `CONTENT_LEN` bytes whose content is chosen to reach
/// many n-grams, buckets, or escape shapes, by name.
fn contents() -> Vec<(&'static str, Vec<u8>)> {
    let repeat =
        |pattern: &[u8]| -> Vec<u8> { pattern.iter().copied().cycle().take(CONTENT_LEN).collect() };
    // SplitMix64, so that every run measures the same bytes.
    let mut state = 0x5eed_u64;
    let mut random = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let uniform = (0..CONTENT_LEN).map(|_| random() as u8).collect();
    const ALPHABET: &[u8] = b"a0 %'\"<>/\\;|&$(){}=\r\n\x00\x80\xc0\xff";
    let alphabet = (0..CONTENT_LEN)
        .map(|_| ALPHABET[(random() % ALPHABET.len() as u64) as usize])
        .collect();
    let every_byte: Vec<u8> = (0..=u8::MAX).collect();
    vec![
        ("text", text(CONTENT_LEN)),
        ("zero bytes", repeat(b"\x00")),
        ("percent", repeat(b"%")),
        ("escapes", repeat(b"%25%u0027\\x27&#x27;")),
        ("overlong", repeat(b"\xc0\xaf\xed\xa0\x80")),
        ("every byte", repeat(&every_byte)),
        ("uniform", uniform),
        ("alphabet", alphabet),
    ]
}

/// Returns the fastest observed time of one call of `score` on `input` in
/// nanoseconds.
fn measure(scorer: &Scorer, input: &[u8], smoke: bool) -> f64 {
    measure_call(|| black_box(scorer.score(black_box(input))), smoke)
}

/// Returns the fastest observed time of one call of `call` in nanoseconds.
fn measure_call<T>(call: impl Fn() -> T, smoke: bool) -> f64 {
    if smoke {
        black_box(call());
        return 0.0;
    }
    // Size a batch so that it runs for about `BATCH`.
    let mut calls = 1u32;
    loop {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(call());
        }
        if start.elapsed() >= BATCH / 4 || calls >= 1 << 24 {
            break;
        }
        calls *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..BATCHES {
        let start = Instant::now();
        for _ in 0..calls {
            black_box(call());
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / f64::from(calls));
    }
    best
}

fn main() {
    let smoke = !env::args().any(|argument| argument == "--bench");
    println!(
        "{:<14} {:>8} {:>14} {:>10}",
        "backend", "bytes", "ns/call", "MiB/s"
    );
    for &backend in Backend::PREFERENCE {
        let Ok(scorer) = Scorer::new().with_backend(backend) else {
            println!("{:<14} not supported on this CPU", backend.name());
            continue;
        };
        for len in LENGTHS {
            let input = text(len);
            let nanos = measure(&scorer, &input, smoke);
            if smoke {
                println!("{:<14} {len:>8} {:>14} {:>10}", backend.name(), "ok", "-");
            } else {
                // The cast is exact for these lengths.
                let rate = len as f64 / nanos * 1e9 / (1024.0 * 1024.0);
                println!("{:<14} {len:>8} {nanos:>14.0} {rate:>10.1}", backend.name());
            }
        }
    }

    let scorer = Scorer::new();
    println!();
    println!(
        "{:<14} {:>8} {:>14} {:>10} {:>8}",
        scorer.backend().name(),
        "bytes",
        "ns/call",
        "MiB/s",
        "vs text"
    );
    let mut text_nanos = None;
    for (name, input) in contents() {
        let nanos = measure(&scorer, &input, smoke);
        if smoke {
            println!(
                "{name:<14} {CONTENT_LEN:>8} {:>14} {:>10} {:>8}",
                "ok", "-", "-"
            );
        } else {
            let base = *text_nanos.get_or_insert(nanos);
            let rate = CONTENT_LEN as f64 / nanos * 1e9 / (1024.0 * 1024.0);
            let ratio = nanos / base;
            println!("{name:<14} {CONTENT_LEN:>8} {nanos:>14.0} {rate:>10.1} {ratio:>8.2}");
        }
    }

    // The same text split into many short fields: every field costs one
    // evaluation of the network, however short (threat D8).
    let input = text(CONTENT_LEN);
    for field_len in FIELD_LENGTHS {
        let name = format!("fields of {field_len}");
        let nanos = measure_call(
            || scorer.score_fields(black_box(&input[..]).chunks(field_len)),
            smoke,
        );
        if smoke {
            println!(
                "{name:<14} {CONTENT_LEN:>8} {:>14} {:>10} {:>8}",
                "ok", "-", "-"
            );
        } else {
            let base = text_nanos.unwrap_or(nanos);
            let rate = CONTENT_LEN as f64 / nanos * 1e9 / (1024.0 * 1024.0);
            let ratio = nanos / base;
            println!("{name:<14} {CONTENT_LEN:>8} {nanos:>14.0} {rate:>10.1} {ratio:>8.2}");
        }
    }
}
