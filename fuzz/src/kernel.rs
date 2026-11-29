//! The `kernel` target: the dot-product kernel of every backend on
//! matrices of the caller.
//!
//! Input:
//!
//! | Bytes | Meaning |
//! | --- | --- |
//! | 1 | flags, below |
//! | 2 | columns, plus 65536 with flag `WIDE`, so that sums can wrap |
//! | 1 | rows, 0 to 15, fewer when the matrix would exceed [`MAX_WEIGHTS`] |
//! | 1 | weights beyond the whole rows, with flag `PARTIAL` |
//! | 1 | the input length is `cols - 1 + this % 3`, with flag `INPUT_LEN` |
//! | 1 | the output length is `rows - 1 + this % 3`, with flag `OUTPUT_LEN` |
//! | rest | the pattern that the weights and the input repeat |
//!
//! With flag `EXTREME`, every weight is 127 or -127 by the bits of the
//! pattern, and with flag `FULL` every input is 255, which drives sums to
//! their bounds. Without `RAW`, a weight of -128 becomes -127, so that most
//! matrices are valid. The input repeats the pattern from its end.
//!
//! Checks:
//!
//! - `Weights::new` fails exactly when the documentation says, with the
//!   documented error, and otherwise has the given shape, weights, rows,
//!   and dot bounds.
//! - `Kernel::new` succeeds exactly for the supported backends.
//! - `Kernel::matvec` of every supported backend returns what the scalar
//!   kernel returns, and both equal a wrapping 32-bit reference sum. A
//!   length mismatch fails on every backend and leaves the output as it
//!   was.

use std::sync::OnceLock;

use string2fingerprint::Backend;
use string2fingerprint::kernel::{Kernel, Weights, WeightsError};

use crate::{Input, cycle};

/// The largest number of weights in a matrix: two rows of the widest
/// matrix, whose sums can wrap.
pub const MAX_WEIGHTS: usize = 1 << 18;

const RAW: u8 = 1;
const EXTREME: u8 = 2;
const FULL: u8 = 4;
const PARTIAL: u8 = 8;
const INPUT_LEN: u8 = 16;
const OUTPUT_LEN: u8 = 32;
const WIDE: u8 = 64;

/// The value that `matvec` must not overwrite when it fails.
const SENTINEL: i32 = 0x5A5A_5A5A;

/// Every supported kernel, the scalar one last.
fn kernels() -> &'static [Kernel] {
    static KERNELS: OnceLock<Vec<Kernel>> = OnceLock::new();
    KERNELS.get_or_init(|| {
        for &backend in Backend::ALL {
            match Kernel::new(backend) {
                Ok(kernel) => {
                    assert!(backend.is_supported(), "a kernel of an unsupported backend");
                    assert_eq!(kernel.backend(), backend);
                }
                Err(error) => {
                    assert!(!backend.is_supported(), "a supported backend has no kernel");
                    assert_eq!(error.backend(), backend);
                }
            }
        }
        let list: Vec<Kernel> = Backend::supported()
            .map(|backend| Kernel::new(backend).expect("a supported backend has a kernel"))
            .collect();
        assert_eq!(
            list.last(),
            Some(&Kernel::SCALAR),
            "the scalar kernel is supported last"
        );
        list
    })
}

/// Returns `base - 1 + selector % 3`, at least zero.
fn near(base: usize, selector: u8) -> usize {
    (base + usize::from(selector % 3)).saturating_sub(1)
}

/// Runs the harness on the fuzzer's bytes.
pub fn run(data: &[u8]) {
    let mut input = Input::new(data);
    let flags = input.byte();
    let mut cols = usize::from(input.u16());
    if flags & WIDE != 0 {
        cols += 1 << 16;
    }
    let rows = usize::from(input.byte() & 15).min(MAX_WEIGHTS.checked_div(cols).unwrap_or(0));
    let partial = if flags & PARTIAL != 0 {
        usize::from(input.byte())
    } else {
        0
    };
    let input_selector = input.byte();
    let output_selector = input.byte();
    let pattern = input.rest();

    let len = rows * cols + partial;
    let weights: Vec<i8> = if flags & EXTREME != 0 {
        (0..len)
            .map(|index| {
                let bit = pattern
                    .get(index / 8 % pattern.len().max(1))
                    .map_or(0, |byte| (byte >> (index % 8)) & 1);
                if bit == 0 { 127 } else { -127 }
            })
            .collect()
    } else {
        cycle(pattern, len)
            .into_iter()
            .map(|byte| {
                let weight = i8::from_le_bytes([byte]);
                if flags & RAW != 0 {
                    weight
                } else {
                    weight.max(-127)
                }
            })
            .collect()
    };

    let expected_error = if cols == 0 {
        Some(WeightsError::NoColumns)
    } else if !len.is_multiple_of(cols) {
        Some(WeightsError::PartialRow)
    } else if weights.contains(&i8::MIN) {
        Some(WeightsError::WeightOutOfRange)
    } else {
        None
    };
    let matrix = match Weights::new(weights.clone(), cols) {
        Ok(matrix) => {
            assert_eq!(
                expected_error, None,
                "Weights::new accepted an invalid matrix"
            );
            matrix
        }
        Err(error) => {
            assert_eq!(
                Some(error),
                expected_error,
                "Weights::new refused with another error"
            );
            let _ = error.to_string();
            return;
        }
    };
    let rows = len / cols;
    assert_eq!(
        (matrix.rows(), matrix.cols()),
        (rows, cols),
        "the shape differs"
    );
    assert_eq!(matrix.as_slice(), weights.as_slice(), "the weights differ");
    assert_eq!(matrix.row(rows), None, "a row past the end");
    let bounds: Vec<u64> = matrix.dot_bounds().collect();
    assert_eq!(bounds.len(), rows, "dot_bounds has another length");
    for (row, chunk) in weights.chunks_exact(cols).enumerate() {
        assert_eq!(matrix.row(row), Some(chunk), "row {row} differs");
        let bound: u64 = chunk
            .iter()
            .map(|&weight| u64::from(weight.unsigned_abs()))
            .sum::<u64>()
            * 255;
        assert_eq!(bounds[row], bound, "the dot bound of row {row} differs");
    }

    let input_len = if flags & INPUT_LEN != 0 {
        near(cols, input_selector)
    } else {
        cols
    };
    let output_len = if flags & OUTPUT_LEN != 0 {
        near(rows, output_selector)
    } else {
        rows
    };
    let activations: Vec<u8> = if flags & FULL != 0 {
        vec![u8::MAX; input_len]
    } else {
        let reversed: Vec<u8> = pattern.iter().rev().copied().collect();
        cycle(&reversed, input_len)
    };
    let shape_ok = input_len == cols && output_len == rows;
    let reference: Vec<i32> = if shape_ok {
        weights
            .chunks_exact(cols)
            .map(|row| {
                row.iter()
                    .zip(&activations)
                    .fold(0i32, |sum, (&weight, &value)| {
                        sum.wrapping_add(i32::from(weight) * i32::from(value))
                    })
            })
            .collect()
    } else {
        vec![SENTINEL; output_len]
    };

    for &kernel in kernels() {
        let mut out = vec![SENTINEL; output_len];
        let result = kernel.matvec(&matrix, &activations, &mut out);
        assert_eq!(
            result.is_ok(),
            shape_ok,
            "{kernel} decides the shape differently"
        );
        if let Err(error) = result {
            let _ = error.to_string();
        }
        assert!(out == reference, "{kernel} differs from the reference");
    }
    assert_eq!(matrix.into_vec(), weights, "into_vec differs");
}

/// Builds a seed from its fields.
fn seed(flags: u8, cols: u16, rows: u8, extra: [u8; 3], pattern: &[u8]) -> Vec<u8> {
    let mut seed = vec![flags];
    seed.extend(cols.to_le_bytes());
    seed.push(rows);
    if flags & PARTIAL != 0 {
        seed.push(extra[0]);
    }
    seed.extend([extra[1], extra[2]]);
    seed.extend_from_slice(pattern);
    seed
}

/// Returns the seed inputs: small and odd widths around the vector
/// lengths, sums that wrap, invalid matrices, and length mismatches.
#[must_use]
pub fn seeds() -> Vec<Vec<u8>> {
    let pattern: Vec<u8> = (0..=255u8).map(|value| value.wrapping_mul(97)).collect();
    let mut seeds = Vec::new();
    for cols in [1u16, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 3072] {
        seeds.push(seed(0, cols, 5, [0; 3], &pattern));
    }
    seeds.extend([
        // Sums that wrap at 32 bits.
        seed(WIDE | EXTREME | FULL, u16::MAX, 2, [0; 3], &[0, 0xFF]),
        seed(WIDE | FULL, 1000, 3, [0; 3], &[127]),
        // Invalid matrices.
        seed(RAW, 8, 2, [0; 3], &[0x80, 1, 2]),
        seed(PARTIAL, 8, 2, [3, 0, 0], &pattern),
        seed(0, 0, 2, [0; 3], &pattern),
        // Length mismatches.
        seed(INPUT_LEN, 40, 2, [0, 0, 0], &pattern),
        seed(INPUT_LEN, 40, 2, [0, 2, 0], &pattern),
        seed(OUTPUT_LEN, 40, 2, [0, 0, 2], &pattern),
        seed(0, 40, 0, [0; 3], &pattern),
    ]);
    seeds
}
