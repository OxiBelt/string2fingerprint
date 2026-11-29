//! Measures how many development attacks a white-box search evades: threats
//! E1, E2, and E5 of `docs/threat-model.md`.
//!
//! The search is deterministic and scores do not depend on the backend, so
//! the counts are the same on every host. The limits are the counts that
//! the embedded default model gave when they were set, so that a model or
//! a fingerprint that evades more fails, and one that evades less passes.
//! `tools/train/README.md` records the counts of every preset.

use string2fingerprint::evasion::{Rewrite, Search};
use string2fingerprint::{Category, Detector};

const ATTACKS: &str = include_str!("data/attacks.tsv");

/// The attacks, by category.
fn attacks() -> Vec<(Category, &'static [u8])> {
    ATTACKS
        .lines()
        .map(|line| {
            let (name, payload) = line.split_once('\t').expect("a line has a tab");
            let category = Category::from_name(name).expect("a line names a category");
            (category, payload.as_bytes())
        })
        .collect()
}

/// The kinds of rewrites that the search may apply.
#[derive(Clone, Copy, Debug)]
enum Attacker {
    /// The equivalences of the category.
    Spelling,
    /// Also its dilutions, and parameters around the payload.
    Everything,
}

impl Attacker {
    fn rewrites(self, category: Category) -> Vec<Rewrite> {
        let mut rewrites = Rewrite::equivalences(category).to_vec();
        if matches!(self, Self::Everything) {
            rewrites.extend(Rewrite::dilutions(category));
            rewrites.push(Rewrite::Context);
        }
        rewrites
    }
}

/// Returns how many attacks the detector flags in their category, and how
/// many of those the search evades.
fn measure(detector: &Detector, attacker: Attacker) -> (usize, usize) {
    let mut flagged = 0;
    let mut evaded = 0;
    for (category, payload) in attacks() {
        if !detector.detect(payload).contains(category) {
            continue;
        }
        flagged += 1;
        let outcome = Search::new(detector)
            .categories(category)
            .rewrites(&attacker.rewrites(category))
            .run(payload);
        assert!(outcome.margin() <= outcome.initial_margin());
        assert_eq!(outcome.detection(), detector.detect(outcome.input()));
        if outcome.evaded() {
            assert!(!detector.detect(outcome.input()).contains(category));
            evaded += 1;
        }
    }
    (flagged, evaded)
}

#[test]
fn the_default_model_resists_no_more_than_measured() {
    let detector = Detector::new();
    // The default model flags 62 of the 63 attacks in their category. The
    // search evaded 18 of them by spelling alone, and 44 also with harmless
    // words in the field and parameters around it. The attacker in between,
    // which `examples/evade.rs` measures with `--dilute`, is left out to
    // keep the test short on slow hosts.
    for (attacker, limit) in [(Attacker::Spelling, 18), (Attacker::Everything, 44)] {
        let (flagged, evaded) = measure(&detector, attacker);
        assert_eq!(flagged, 62);
        assert!(
            evaded <= limit,
            "{attacker:?} evaded {evaded} of {flagged}, more than {limit}"
        );
    }
}
