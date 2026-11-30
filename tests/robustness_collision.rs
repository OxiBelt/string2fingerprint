//! Verifies the hashed feature collision used by the synthetic E9 challenge.

use string2fingerprint::fingerprint::{Section, ngrams, shape_class};

fn shape_trigram_feature(input: &[u8; 3]) -> usize {
    ngrams(input)
        .find(|ngram| ngram.section() == Section::ShapeTrigram)
        .expect("three bytes have one shape trigram")
        .feature()
}

#[test]
fn independent_shape_trigrams_collide_in_one_hashed_bucket() {
    let left = b"ggg";
    let right = b"Gaa";
    let left_shape = left.map(shape_class);
    let right_shape = right.map(shape_class);
    assert_ne!(left_shape, right_shape);
    assert_eq!(shape_trigram_feature(left), shape_trigram_feature(right));
}
