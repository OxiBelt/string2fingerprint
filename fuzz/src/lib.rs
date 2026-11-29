//! Fuzz harnesses for string2fingerprint.
//!
//! Each module is the body of the fuzz target of the same name in
//! `fuzz_targets/`, with a `run` function that takes the fuzzer's bytes and
//! a `seeds` function that generates its starting corpus. Keeping the bodies
//! in a library lets the pinned stable toolchain build them and run them over
//! their seeds and a few mutations of them (`cargo test`), so that the
//! harnesses keep compiling and keep reaching deep paths between fuzzing
//! runs. Only the instrumented binaries need a nightly toolchain.
//!
//! Every harness checks properties of the public interface, not only that
//! it returns: results that the documentation says are equal must be equal,
//! whatever backend computed them. A failed check panics, and a panic, an
//! abort, or a timeout is a finding.
//!
//! The panic message of a failed check is fixed text that names the
//! property, and at most the backend or the category that the check
//! iterates over, so that the message can be shared without the input. It
//! never holds a value read or computed from the input: the checks use
//! `assert!` with a message instead of `assert_eq!`, which prints its
//! operands, and [`expect_ok`] instead of `Result::expect`, which prints
//! the error. A panic inside the library prints the library's own message,
//! and libFuzzer itself prints the input that crashed, so the log of a
//! finding stays private all the same (`README.md`).

pub mod kernel;
pub mod model;
pub mod score;
pub mod thresholds;
pub mod version;

/// A fuzz target: its name, its harness, and its seed generator.
pub type Target = (&'static str, fn(&[u8]), fn() -> Vec<Vec<u8>>);

/// Every target, by the name of its binary.
pub const TARGETS: &[Target] = &[
    ("score", score::run, score::seeds),
    ("model", model::run, model::seeds),
    ("thresholds", thresholds::run, thresholds::seeds),
    ("version", version::run, version::seeds),
    ("kernel", kernel::run, kernel::seeds),
];

/// Returns the value of `result`, or panics with `message` alone.
///
/// `Result::expect` also prints the `Debug` text of the error, which can
/// describe the input.
#[track_caller]
pub fn expect_ok<T, E>(result: Result<T, E>, message: &'static str) -> T {
    match result {
        Ok(value) => value,
        Err(_) => panic!("{message}"),
    }
}

/// A cursor over the fuzzer's bytes that never fails: past the end, every
/// value reads as zero.
#[derive(Clone, Copy, Debug)]
pub struct Input<'a> {
    data: &'a [u8],
}

impl<'a> Input<'a> {
    /// Starts at the first byte of `data`.
    #[must_use]
    pub fn new(data: &'a [u8]) -> Self {
        Self { data }
    }

    /// Reads one byte.
    pub fn byte(&mut self) -> u8 {
        match self.data.split_first() {
            Some((&byte, rest)) => {
                self.data = rest;
                byte
            }
            None => 0,
        }
    }

    /// Reads a little-endian 16-bit value.
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.byte(), self.byte()])
    }

    /// Reads up to `len` bytes.
    pub fn take(&mut self, len: usize) -> &'a [u8] {
        let (taken, rest) = self.data.split_at(len.min(self.data.len()));
        self.data = rest;
        taken
    }

    /// Returns the bytes that remain.
    #[must_use]
    pub fn rest(self) -> &'a [u8] {
        self.data
    }
}

/// Returns `len` bytes that repeat `pattern`, or zeros when it is empty.
#[must_use]
pub fn cycle(pattern: &[u8], len: usize) -> Vec<u8> {
    if pattern.is_empty() {
        return vec![0; len];
    }
    pattern.iter().copied().cycle().take(len).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `harness` over every seed, truncations of it, and mutations
    /// that flip one byte at a few positions. This is a smoke test of the
    /// harness, not fuzzing.
    fn exercise(name: &str, harness: fn(&[u8]), seeds: fn() -> Vec<Vec<u8>>) {
        let seeds = seeds();
        assert!(!seeds.is_empty(), "{name} has no seeds");
        for seed in &seeds {
            harness(seed);
            // A few cuts, at most 8 for a long seed, keep the test fast.
            let step = seed.len().div_ceil(8).max(1);
            for cut in (0..seed.len()).step_by(step) {
                harness(&seed[..cut]);
            }
            for position in [1, 2, 7, 9, 12, 20, 40, seed.len() / 2] {
                if position < seed.len() {
                    let mut mutated = seed.clone();
                    mutated[position] ^= 0x55;
                    harness(&mutated);
                }
            }
        }
    }

    #[test]
    fn harnesses_accept_empty_input() {
        for &(_, harness, _) in TARGETS {
            harness(&[]);
            harness(&[0xFF]);
        }
    }

    #[test]
    fn score_seeds() {
        exercise("score", score::run, score::seeds);
    }

    #[test]
    fn model_seeds() {
        exercise("model", model::run, model::seeds);
    }

    #[test]
    fn thresholds_seeds() {
        exercise("thresholds", thresholds::run, thresholds::seeds);
    }

    #[test]
    fn version_seeds() {
        exercise("version", version::run, version::seeds);
    }

    #[test]
    fn kernel_seeds() {
        exercise("kernel", kernel::run, kernel::seeds);
    }

    #[test]
    fn targets_match_the_manifest() {
        let manifest = include_str!("../Cargo.toml");
        for &(name, _, _) in TARGETS {
            assert!(
                manifest.contains(&format!(
                    "name = \"{name}\"\npath = \"fuzz_targets/{name}.rs\""
                )),
                "{name} has no [[bin]] in Cargo.toml"
            );
        }
        assert_eq!(manifest.matches("[[bin]]").count(), TARGETS.len());
    }

    #[test]
    fn input_reads_zero_past_the_end() {
        let mut input = Input::new(&[1, 2, 3]);
        assert_eq!(input.u16(), 0x0201);
        assert_eq!(input.take(5), &[3]);
        assert_eq!((input.byte(), input.u16()), (0, 0));
        assert!(input.rest().is_empty());
        assert_eq!(cycle(&[1, 2], 5), [1, 2, 1, 2, 1]);
        assert_eq!(cycle(&[], 2), [0, 0]);
    }
}
