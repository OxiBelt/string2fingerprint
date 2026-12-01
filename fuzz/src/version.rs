//! The `version` target: versions and version requirements.
//!
//! Input: text, decoded from UTF-8 with replacement characters. Up to the
//! first line feed it is parsed as a version and as a requirement, and
//! after it as a requirement and as a version.
//!
//! Checks, for every value that parses:
//!
//! - The canonical text of a version is its input text and at most
//!   `MAX_VERSION_LEN` bytes long, and it parses to an equal version.
//!   `Ord` agrees with `Eq` and is antisymmetric against fixed versions,
//!   and so is `Version::cmp_precedence`.
//! - The canonical text of a requirement parses to an equal requirement
//!   and is its own canonical text. It is at most `MAX_REQUIREMENT_LEN`
//!   bytes long, with at most `MAX_COMPARATORS` comparators.
//! - `VersionReq::matches` never panics on any pair of parsed and fixed
//!   values. A version matches its caret requirement, whose text parses
//!   again, and the exact requirement of its numbers and pre-release. `*`
//!   matches it exactly when it has no pre-release.

use core::cmp::Ordering;
use std::sync::OnceLock;

use string2fingerprint::VERSION;
use string2fingerprint::version::{
    MAX_COMPARATORS, MAX_REQUIREMENT_LEN, MAX_VERSION_LEN, Version, VersionError, VersionReq,
};

use crate::expect_ok;

/// Versions that every parsed requirement is matched against.
fn fixed_versions() -> &'static [Version] {
    static VERSIONS: OnceLock<Vec<Version>> = OnceLock::new();
    VERSIONS.get_or_init(|| {
        let mut list = vec![
            VERSION,
            Version::new(0, 0, 0),
            Version::new(1, 0, 0),
            Version::new(u64::MAX, u64::MAX, u64::MAX),
        ];
        for text in [
            "0.1.0-dev",
            "1.0.0-alpha.1",
            "1.0.0-0",
            "2.3.4+build",
            "0.0.1-rc.1+x",
        ] {
            list.push(expect_ok(Version::parse(text), "a fixed version parses"));
        }
        list
    })
}

/// Requirements that every parsed version is matched against.
fn fixed_requirements() -> &'static [VersionReq] {
    static REQUIREMENTS: OnceLock<Vec<VersionReq>> = OnceLock::new();
    REQUIREMENTS.get_or_init(|| {
        let mut list = vec![VersionReq::STAR, VersionReq::caret(&VERSION)];
        for text in [
            "^0.1.0-dev",
            ">=1.0.0-alpha, <2",
            "~1.2",
            "=1.0.0",
            "1.*",
            "<0.0.1, >0.0.0",
        ] {
            list.push(expect_ok(
                VersionReq::parse(text),
                "a fixed requirement parses",
            ));
        }
        list
    })
}

/// Checks a version that parsed from `text`.
fn check_version(version: &Version, text: &str) {
    assert!(
        version.as_str() == text,
        "a version has another canonical text"
    );
    assert!(text.len() <= MAX_VERSION_LEN, "a version is too long");
    assert!(version.to_string() == text, "Display differs from as_str");
    assert!(
        Version::parse(&version.to_string()) == Ok(*version),
        "the text parses differently"
    );
    assert!(version.is_prerelease() == !version.pre().is_empty());
    for other in fixed_versions() {
        let order = version.cmp(other);
        assert!(
            order == other.cmp(version).reverse(),
            "Ord is not antisymmetric"
        );
        assert!(
            (order == Ordering::Equal) == (version == other),
            "Ord disagrees with Eq"
        );
        let precedence = version.cmp_precedence(other);
        assert!(precedence == other.cmp_precedence(version).reverse());
        if precedence != Ordering::Equal {
            assert!(order == precedence, "Ord disagrees with precedence");
        }
    }
    for requirement in fixed_requirements() {
        let _ = requirement.matches(version);
    }
    assert!(
        VersionReq::STAR.matches(version) == !version.is_prerelease(),
        "`*` differs"
    );

    let caret = VersionReq::caret(version);
    assert!(
        caret.matches(version),
        "a version does not match its caret requirement"
    );
    assert!(VersionReq::from(version) == caret);
    let caret_text = caret.to_string();
    assert!(
        VersionReq::parse(&caret_text).as_ref() == Ok(&caret),
        "a caret requirement does not parse"
    );

    let mut exact = format!(
        "={}.{}.{}",
        version.major(),
        version.minor(),
        version.patch()
    );
    if version.is_prerelease() {
        exact.push('-');
        exact.push_str(version.pre());
    }
    let exact = expect_ok(
        VersionReq::parse(&exact),
        "the exact requirement of a version parses",
    );
    assert!(
        exact.matches(version),
        "a version does not match its exact requirement"
    );
}

/// Checks a requirement that parsed.
fn check_requirement(requirement: &VersionReq) {
    let text = requirement.to_string();
    assert!(
        text.len() <= MAX_REQUIREMENT_LEN,
        "a canonical requirement is too long"
    );
    assert!(
        requirement.len() <= MAX_COMPARATORS,
        "a requirement has too many comparators"
    );
    assert!(
        requirement.is_empty() == (text == "*"),
        "is_empty differs from `*`"
    );
    let again = expect_ok(VersionReq::parse(&text), "a canonical requirement parses");
    assert!(
        &again == requirement,
        "the canonical text parses differently"
    );
    assert!(
        again.to_string() == text,
        "the canonical text is not canonical"
    );
    for version in fixed_versions() {
        assert!(requirement.matches(version) == again.matches(version));
    }
}

/// Parses `text` both ways and checks what parses. Returns the version
/// and the requirement.
fn parse_both(text: &str) -> (Option<Version>, Option<VersionReq>) {
    let version = Version::parse(text).ok();
    if let Some(version) = &version {
        check_version(version, text);
    }
    let parsed = VersionReq::parse(text);
    if text.len() > 4 * MAX_REQUIREMENT_LEN {
        assert!(
            matches!(&parsed, Err(VersionError::TooLong)),
            "an oversized raw requirement did not return TooLong"
        );
    }
    let requirement = parsed.ok();
    if let Some(requirement) = &requirement {
        check_requirement(requirement);
    }
    (version, requirement)
}

/// Runs the harness on the fuzzer's bytes.
pub fn run(data: &[u8]) {
    let text = String::from_utf8_lossy(data);
    let (first, second) = text.split_once('\n').unwrap_or((&text, ""));
    let (version_a, requirement_a) = parse_both(first);
    let (version_b, requirement_b) = parse_both(second);
    for requirement in [&requirement_a, &requirement_b].into_iter().flatten() {
        for version in [&version_a, &version_b].into_iter().flatten() {
            let _ = requirement.matches(version);
        }
    }
    if let (Some(a), Some(b)) = (&version_a, &version_b) {
        assert!(a.cmp(b) == b.cmp(a).reverse(), "Ord is not antisymmetric");
        assert!(
            (a.cmp(b) == Ordering::Equal) == (a == b),
            "Ord disagrees with Eq"
        );
    }
}

/// Returns the seed inputs: a version and a requirement on each line.
#[must_use]
pub fn seeds() -> Vec<Vec<u8>> {
    let mut seeds: Vec<Vec<u8>> = [
        "0.1.0-dev\n^0.1.0-dev",
        "1.4.0-rc.1+build.5\n>=0.3, <0.5",
        "18446744073709551615.0.0\n~1.2.3-beta.2",
        "1.0.0-alpha.beta.1\n=1.0.0, >0.9, <=1.0.0, ^1, ~1, 1.*",
        "1.2.3+0001\n*",
        "01.0.0\n 1 , 2 ",
        "1.0.0-x-y-z.--\n>=1.0.0-0",
    ]
    .iter()
    .map(|text| text.as_bytes().to_vec())
    .collect();
    let limit = 4 * MAX_REQUIREMENT_LEN;
    for (leading, trailing) in [(limit - 1, 0), (limit, 0), (0, limit - 1), (0, limit)] {
        seeds.push(format!("1.0.0\n{}*{}", " ".repeat(leading), " ".repeat(trailing)).into_bytes());
    }
    seeds.push(format!("{}*\n1.0.0", " ".repeat(limit)).into_bytes());
    seeds.push(format!("1.0.0\n{}", " ".repeat(limit + 1)).into_bytes());
    seeds
}
