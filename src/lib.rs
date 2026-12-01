//! Scores untrusted text for how malformed it looks and whether it attempts
//! to escape the context it will be placed in.
//!
//! `string2fingerprint` is meant for places that receive arbitrary bytes from
//! an untrusted source, such as a web reverse proxy. It reduces the input to
//! fixed-size fingerprints, runs them through a small 8-bit quantized neural
//! network, and returns one score for each [`Category`].
//!
//! The library runs on Linux. It selects an accelerated [`Backend`] on
//! x86-64, AArch64, and RISC-V 64 when the CPU and operating system support
//! one. The scalar kernel serves other supported Linux targets and machines
//! without the required CPU features. Builds for Linux on s390x are rejected
//! at compile time.
//!
//! # Contract
//!
//! - Slice scoring accepts arbitrary bytes, including invalid UTF-8. It
//!   never fails or panics and returns [`Scores::ZERO`] for inputs shorter
//!   than [`fingerprint::MIN_INPUT_LEN`].
//! - Slice scoring takes time linear in the input length and allocates no
//!   heap memory. Bound the input length to bound scoring work.
//! - Scores depend on the bytes and model. They agree across backends and
//!   express model confidence on a scale of 0 to 255. Choose thresholds
//!   using labeled samples representative of your application.
//!
//! The design document in `docs/design.md` specifies the full contract.
//!
//! # Choosing an API
//!
//! Use [`Detector`] to score input and apply a threshold for each category.
//! Start with a [`Preset`] or customize it with [`DetectorBuilder`]. The
//! returned [`Detection`] contains the scores and the flagged categories.
//! Your application decides how to act on them.
//!
//! ```
//! use string2fingerprint::prelude::*;
//!
//! let detector = Detector::new();
//! let detection = detector.detect(b"/search?q=1%27%20OR%20%271%27=%271");
//! assert!(detection.contains(Category::SqlInjection));
//! println!("flagged: {detection}");
//! ```
//!
//! Use [`Scorer`] for raw scores, or [`eval`] to choose [`Thresholds`] on
//! labeled samples. Score separate fields with [`Scorer::score_fields`] or
//! [`Detector::detect_fields`]. For chunks of a single input, use
//! [`ScoreStream`] or [`DetectionStream`] so windows can span chunk boundaries.
//! Use the reader methods to consume input until EOF or an error.
//!
//! # Optional features
//!
//! | Feature | API | Purpose |
//! | --- | --- | --- |
//! | `tokio` | `string2fingerprint::tokio` | Score and detect through Tokio, with blocking-pool offload and async I/O. |
//! | `train` | `string2fingerprint::train` | Train a model on labeled samples. |
//! | `build` | `string2fingerprint::build` | Train and optionally calibrate in a downstream build script. Enables `train`. |
//! | `evasion` | `string2fingerprint::evasion` | Measure model robustness on test inputs. |
//!
//! Once a build script has generated the files, [`include_model!`] and
//! [`include_thresholds!`] can embed them in the calling crate.
//!
//! # Low-level pipeline
//!
//! Use these APIs to inspect or run individual stages.
//!
//! | Stage | Items |
//! | --- | --- |
//! | Symbols and n-grams | [`fingerprint::lexical_symbol`], [`fingerprint::shape_class`], [`fingerprint::ngrams`] |
//! | Fingerprints | [`fingerprint::Fingerprint`], [`fingerprint::Section`], [`fingerprint::fingerprints`], [`fingerprint::Fingerprinter`], [`fingerprint::window_range`] |
//! | Kernel and backends | [`Backend`], [`kernel::Kernel`], [`kernel::Weights`] |
//! | Network | [`model::Model`], [`model::LayerView`], [`model::Logits`], [`model::Trace`] |
//! | Model versions | [`model::Metadata`], [`fingerprint::LAYOUT_VERSION`], [`VERSION`], [`version::Version`], [`version::VersionReq`] |
//! | Windows | [`Scorer::windows`], [`Scorer::score_fingerprint`], [`Scorer::logits`] |
//!
//! ```
//! use string2fingerprint::fingerprint::Fingerprinter;
//! use string2fingerprint::kernel::Kernel;
//! use string2fingerprint::model::{Logits, Model};
//! use string2fingerprint::Scorer;
//!
//! // The stages by hand give what the scorer gives.
//! let input = b"<img src=x onerror=alert(document.domain)>";
//! let model = Model::embedded();
//! let kernel = Kernel::detect();
//! let mut fingerprinter = Fingerprinter::new();
//! let mut logits = Logits::NONE;
//! fingerprinter.update(input, |window| logits = logits.max_with(model.logits(kernel, window)));
//! if let Some(window) = fingerprinter.finish() {
//!     logits = logits.max_with(model.logits(kernel, window));
//! }
//! assert_eq!(logits.scores(), Scorer::new().score(input));
//! ```

#[cfg(not(target_os = "linux"))]
compile_error!("`string2fingerprint` supports Linux targets only");

#[cfg(all(target_os = "linux", target_arch = "s390x"))]
compile_error!("string2fingerprint does not support Linux on s390x");

mod backend;
#[cfg(feature = "build")]
pub mod build;
mod category;
mod category_set;
pub mod detect;
pub mod eval;
#[cfg(feature = "evasion")]
pub mod evasion;
pub mod fingerprint;
pub mod kernel;
pub mod model;
pub mod prelude;
mod scorer;
mod scores;
mod stream;
#[cfg(test)]
mod testutil;
mod thresholds;
#[cfg(feature = "tokio")]
pub mod tokio;
#[cfg(feature = "train")]
pub mod train;
pub mod version;

pub use backend::{Backend, UnsupportedBackend};
pub use category::Category;
pub use category_set::{CategorySet, ParseCategorySetError};
pub use detect::{Detection, DetectionStream, Detector, DetectorBuilder, Preset};
pub use scorer::{Scorer, ScorerBuilder, ScorerError, WindowScores, Windows};
pub use scores::Scores;
pub use stream::ScoreStream;
pub use thresholds::{Threshold, Thresholds};

/// The version of this crate, from `Cargo.toml`.
///
/// A model file states the versions of the crate that may load it as a
/// [`VersionReq`](version::VersionReq), which this version must match.
pub const VERSION: version::Version = match version::Version::parse(env!("CARGO_PKG_VERSION")) {
    Ok(version) => version,
    Err(_) => panic!("the crate version is a semantic version"),
};

/// Loads the model `name` that the build script of the calling crate wrote
/// to `OUT_DIR`, and returns the result of
/// [`Model::from_bytes`](model::Model::from_bytes).
///
/// The bytes of the model become part of the compiled crate. The name is a
/// string literal, the one given to `build::ModelBuild::new` of the `build`
/// feature. This macro needs no feature. The calling crate must have a
/// build script, because Cargo sets `OUT_DIR` only then. Pair the model with
/// [`include_thresholds!`] when the build script calibrated it.
///
/// This example runs in a downstream crate with that build script.
///
/// ```ignore
/// use string2fingerprint::Scorer;
///
/// let model = string2fingerprint::include_model!("waf").expect("the build script validated the model");
/// let scorer = Scorer::with_model(model);
/// ```
#[macro_export]
macro_rules! include_model {
    ($name:literal) => {
        $crate::model::Model::from_bytes(::core::include_bytes!(::core::concat!(
            ::core::env!("OUT_DIR"),
            "/",
            $name,
            ".s2fp"
        )))
    };
}

/// Loads the thresholds of the model `name` that the build script of the
/// calling crate wrote to `OUT_DIR`, and returns the result of
/// [`Thresholds::from_bytes`].
///
/// The build script writes thresholds when it calls
/// `build::ModelBuild::calibrate` of the `build` feature. This macro needs
/// no feature. Pair the thresholds with a [`Scorer`] using
/// [`Detector::from_parts`].
///
/// This example runs in a downstream crate whose build script calibrated
/// the named model. The thresholds can initialize a constant.
///
/// ```ignore
/// use string2fingerprint::Thresholds;
///
/// const THRESHOLDS: Thresholds = match string2fingerprint::include_thresholds!("waf") {
///     Some(thresholds) => thresholds,
///     None => panic!("the build script wrote valid thresholds"),
/// };
/// ```
#[macro_export]
macro_rules! include_thresholds {
    ($name:literal) => {
        $crate::Thresholds::from_bytes(::core::include_bytes!(::core::concat!(
            ::core::env!("OUT_DIR"),
            "/",
            $name,
            ".thresholds"
        )))
    };
}
