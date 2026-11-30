//! Verify the hashed feature collision used by the independent holdout.

use string2fingerprint::fingerprint::{Section, ngrams, shape_class};

fn feature(bytes: &[u8; 3]) -> usize {
    ngrams(bytes)
        .find(|gram| gram.section() == Section::ShapeTrigram)
        .expect("three bytes have a shape trigram")
        .feature()
}

#[test]
fn holdout_comment_trigrams_share_a_hashed_bucket() {
    let left = b"aag";
    let right = b"A77";
    assert_ne!(left.map(shape_class), right.map(shape_class));
    assert_eq!(feature(left), feature(right));
}
