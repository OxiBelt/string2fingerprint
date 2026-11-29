//! The `thresholds` target: the stored form of thresholds.
//!
//! Input: the [`Thresholds::BYTES`] bytes of the stored form, padded with
//! zeros when the input is shorter, then any number of eight-byte score
//! arrays.
//!
//! Checks:
//!
//! - `Thresholds::from_bytes` returns `Some` exactly when every 16-bit
//!   value is at most 256, and then `to_bytes` writes the input back.
//! - Each threshold has the position that the input stores, and
//!   `Threshold::from_index`, `Threshold::at`, and `Threshold::NEVER` give
//!   the same threshold.
//! - For each score array, a category is flagged exactly when its score is
//!   at least its threshold, and never under `Threshold::NEVER`.

use string2fingerprint::{Category, CategorySet, Detection, Scores, Threshold, Thresholds};

/// Runs the harness on the fuzzer's bytes.
pub fn run(data: &[u8]) {
    let (head, scores) = data.split_at(data.len().min(Thresholds::BYTES));
    let mut bytes = [0u8; Thresholds::BYTES];
    bytes[..head.len()].copy_from_slice(head);
    let values: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    let valid = values.iter().all(|&value| value <= 256);

    let Some(thresholds) = Thresholds::from_bytes(&bytes) else {
        assert!(!valid, "valid thresholds were refused");
        return;
    };
    assert!(valid, "a value above 256 was accepted");
    assert_eq!(
        thresholds.to_bytes(),
        bytes,
        "to_bytes does not write the input back"
    );
    assert_eq!(Thresholds::from_array(*thresholds.as_array()), thresholds);
    for (category, &value) in Category::ALL.into_iter().zip(&values) {
        let threshold = thresholds.get(category);
        assert_eq!(threshold, thresholds.as_array()[category.index()]);
        assert_eq!(
            threshold.index(),
            usize::from(value),
            "the position differs"
        );
        assert_eq!(Threshold::from_index(usize::from(value)), Some(threshold));
        match u8::try_from(value) {
            Ok(score) => {
                assert_eq!(threshold, Threshold::at(score));
                assert_eq!(threshold.score(), Some(score));
            }
            Err(_) => {
                assert_eq!(threshold, Threshold::NEVER);
                assert_eq!(threshold.score(), None);
            }
        }
        let _ = threshold.to_string();
        let replaced = thresholds.with(category, Threshold::NEVER);
        assert_eq!(replaced.get(category), Threshold::NEVER);
    }
    assert!(
        thresholds
            .iter()
            .map(|(category, _)| category)
            .eq(Category::ALL)
    );

    for chunk in scores.as_chunks::<{ Category::COUNT }>().0 {
        let scores = Scores::from_array(*chunk);
        let mut expected = CategorySet::EMPTY;
        for (category, &value) in Category::ALL.into_iter().zip(&values) {
            let score = scores.get(category);
            let flags = u16::from(score) >= value;
            assert_eq!(
                thresholds.get(category).flags(score),
                flags,
                "Threshold::flags differs"
            );
            if flags {
                expected = expected.with(category);
            }
        }
        assert_eq!(
            scores.flagged(&thresholds),
            expected,
            "Scores::flagged differs"
        );
        assert_eq!(
            Detection::new(scores, &thresholds).flagged(),
            expected,
            "Detection differs"
        );
    }
}

/// Returns the seed inputs: uniform thresholds, a mix with `never`, and a
/// value above 256, each with two score arrays.
#[must_use]
pub fn seeds() -> Vec<Vec<u8>> {
    let mixed = Thresholds::from_array([
        Threshold::ALWAYS,
        Threshold::at(1),
        Threshold::at(127),
        Threshold::at(128),
        Threshold::at(192),
        Threshold::at(255),
        Threshold::NEVER,
        Threshold::at(64),
    ]);
    let mut invalid = mixed.to_bytes();
    invalid[0..2].copy_from_slice(&257u16.to_le_bytes());
    let mut seeds = Vec::new();
    for bytes in [
        Thresholds::uniform(Threshold::at(128)).to_bytes(),
        mixed.to_bytes(),
        invalid,
    ] {
        let mut seed = bytes.to_vec();
        seed.extend([0, 1, 127, 128, 191, 192, 255, 64]);
        seed.extend([255; Category::COUNT]);
        seeds.push(seed);
    }
    seeds
}
