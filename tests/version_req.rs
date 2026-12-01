//! Checks the public requirement parser and its `FromStr` entry point.

use string2fingerprint::version::{MAX_REQUIREMENT_LEN, VersionError, VersionReq};

#[test]
fn public_entry_points_agree_at_the_raw_length_boundary() {
    let limit = 4 * MAX_REQUIREMENT_LEN;
    let requirement = ">=0.1.0-dev";
    let padding = " ".repeat(limit - requirement.len());
    let expected = VersionReq::parse(requirement).unwrap();

    for text in [
        format!("{padding}{requirement}"),
        format!("{requirement}{padding}"),
    ] {
        assert_eq!(text.len(), limit);
        assert_eq!(VersionReq::parse(&text), Ok(expected.clone()));
        assert_eq!(text.parse::<VersionReq>(), Ok(expected.clone()));
    }

    for text in [
        format!(" {padding}{requirement}"),
        format!("{requirement}{padding} "),
        " ".repeat(limit + 1),
    ] {
        assert_eq!(text.len(), limit + 1);
        assert_eq!(VersionReq::parse(&text), Err(VersionError::TooLong));
        assert_eq!(text.parse::<VersionReq>(), Err(VersionError::TooLong));
    }
    assert_eq!(
        VersionReq::parse(&" ".repeat(limit)),
        Err(VersionError::Empty)
    );
}
