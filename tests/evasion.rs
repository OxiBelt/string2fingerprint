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

/// The counts of one attacker.
#[derive(Debug, Default)]
struct Counts {
    /// The attacks that the detector flags in their category.
    flagged: usize,
    /// Those that it no longer flags in their category after a search.
    evaded: usize,
    /// Those that it flags in no category after a search that evades all.
    unflagged: usize,
}

/// Returns the counts of `attacker` against `detector`.
fn measure(detector: &Detector, attacker: Attacker) -> Counts {
    let mut counts = Counts::default();
    for (category, payload) in attacks() {
        if !detector.detect(payload).contains(category) {
            continue;
        }
        counts.flagged += 1;
        let search = Search::new(detector)
            .categories(category)
            .rewrites(&attacker.rewrites(category));
        let outcome = search.clone().run(payload);
        assert!(outcome.margin() <= outcome.initial_margin());
        assert_eq!(outcome.detection(), detector.detect(outcome.input()));
        if outcome.evaded() {
            assert!(!detector.detect(outcome.input()).contains(category));
            counts.evaded += 1;
        }
        let outcome = search.evade_all(true).run(payload);
        if outcome.unflagged() {
            assert!(!detector.is_flagged(outcome.input()));
            counts.unflagged += 1;
        }
    }
    counts
}

#[test]
fn the_default_model_resists_no_more_than_measured() {
    let detector = Detector::new();
    // The replay-trained default flags 61 of the 63 attacks in their category.
    // By spelling alone, the search evaded 5 and left 4 flagged in none;
    // also with harmless words in the field and parameters around it, 20
    // and 20. The attacker in between, which
    // `examples/evade.rs` measures with `--dilute`, is left out to keep the
    // test short on slow hosts.
    for (attacker, evaded, unflagged) in
        [(Attacker::Spelling, 5, 4), (Attacker::Everything, 20, 20)]
    {
        let counts = measure(&detector, attacker);
        // A retrained model may flag a few more or fewer.
        assert!(counts.flagged >= 60, "{attacker:?}: {counts:?}");
        assert!(
            counts.evaded <= evaded && counts.unflagged <= unflagged,
            "{attacker:?} evaded more than {evaded} or left more than {unflagged} unflagged: \
             {counts:?}"
        );
        assert!(counts.unflagged <= counts.flagged && counts.evaded <= counts.flagged);
    }
}

#[test]
fn public_debug_does_not_expose_custom_search_inputs() {
    let detector = Detector::new();
    let word: &[u8] = b"external-private-word-7c2f\x00\xff";
    let parameter: &[u8] = b"token=external-private-parameter-54b1\x00\xff";
    let search = Search::new(&detector)
        .words([word])
        .parameters([parameter])
        .rewrites(&[Rewrite::MarkupCase])
        .budget(10);
    let payload: &[u8] = b"<script>external-private-payload-4f8a</script>";
    let outcome = search.run(payload);

    for output in [
        format!("{:?}", Some(&search)),
        format!("{:#?}", Some(&search)),
        format!("{outcome:?}"),
        format!("{outcome:#?}"),
    ] {
        let compact: String = output
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        for bytes in [word, parameter, payload] {
            for rendered in [format!("{bytes:?}"), format!("{bytes:#?}")] {
                let rendered: String = rendered
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                assert!(!compact.contains(&rendered));
            }
        }
        assert!(!output.contains("external-private"));
    }
}
