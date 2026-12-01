//! The `model` target: parsing, encoding, and running model files.
//!
//! The attacker can write any model file, and the FNV-1a checksum is no
//! obstacle to them, so the harness can compute it for the fuzzer. Input:
//! one mode byte, then the model.
//!
//! - Mode bit 0 clear (raw): the rest is the model file as it is.
//! - Mode bit 0 set (resigned): the rest is a model without its checksum.
//!   With mode bit 1 set, it is first cut or padded with zeros to the
//!   length that its header announces, when that is at most
//!   [`MAX_RESIZED`] bytes. The harness then appends the FNV-1a checksum,
//!   so that the fuzzer reaches the metadata and layer validation.
//!
//! Checks, for the bytes that result:
//!
//! - `Metadata::read` never panics. When it fails, `Model::from_bytes`
//!   fails with the same error. When it succeeds and the metadata does not
//!   pass `Metadata::check`, `Model::from_bytes` fails with that error, and
//!   when the model loads, its metadata is the one read.
//! - A model that loads writes the same bytes back when they are format
//!   version 2. A model of format version 1 writes bytes that load as the
//!   same model. `Model::checksum` and `Model::encoded_len` describe
//!   `Model::to_bytes`.
//! - `Model::from_layers` of the layers of a model, with its metadata,
//!   is the same model, and so is a load with a replaced requirement.
//! - On fixed fingerprints, `Model::trace`, `Model::logits`, and
//!   `Model::score` are equal on every supported backend and equal a
//!   reference computation of the network in this harness, which follows
//!   `docs/design.md` in 128-bit arithmetic. Every accumulator fits in 32
//!   bits, as validation promises.

use std::sync::OnceLock;

use string2fingerprint::fingerprint::{FINGERPRINT_LEN, Fingerprint, fingerprints};
use string2fingerprint::kernel::Kernel;
use string2fingerprint::model::{
    EmbeddedModel, FORMAT_VERSION, LayerParameters, Logits, MAX_HIDDEN, MAX_LAYERS, Metadata,
    Model, ModelError, score_of_logit,
};
use string2fingerprint::version::{Version, VersionReq};
use string2fingerprint::{Backend, Category, VERSION};

use crate::expect_ok;

/// The longest model that the resigned mode pads a body to. A valid model
/// is shorter: its input dimension is `FINGERPRINT_LEN` and its hidden
/// dimensions are at most `MAX_HIDDEN`.
pub const MAX_RESIZED: usize = 1 << 20;

/// The offset basis of FNV-1a 32, as `src/model.rs` defines it.
const FNV_OFFSET: u32 = 0x811C_9DC5;
/// The prime of FNV-1a 32.
const FNV_PRIME: u32 = 0x0100_0193;

/// Returns the FNV-1a 32 hash of `bytes`, which a model file stores after
/// all preceding bytes, little-endian.
#[must_use]
pub fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(FNV_OFFSET, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// Appends the checksum to the content of a model file.
#[must_use]
pub fn seal(mut content: Vec<u8>) -> Vec<u8> {
    let sum = fnv1a(&content);
    content.extend(sum.to_le_bytes());
    content
}

/// Returns the length of the content of a model file, without its
/// checksum, that the header in `body` announces, or `None` when the header
/// ends early or has no valid layer count. The harness uses it only to give
/// the fuzzer a body of the right length.
fn announced_len(body: &[u8]) -> Option<usize> {
    let format = u16::from_le_bytes([*body.get(4)?, *body.get(5)?]);
    let layers = usize::from(*body.get(6)?);
    if !(1..=MAX_LAYERS).contains(&layers) {
        return None;
    }
    let mut at = 8;
    if format != 1 {
        for _ in 0..2 {
            at += 1 + usize::from(*body.get(at)?);
        }
    }
    let mut dimensions = [0usize; MAX_LAYERS + 1];
    for dimension in &mut dimensions[..=layers] {
        *dimension = usize::from(u16::from_le_bytes([*body.get(at)?, *body.get(at + 1)?]));
        at += 2;
    }
    let layers_len: usize = dimensions[..=layers]
        .windows(2)
        .map(|pair| 4 + pair[1] * (8 + pair[0]))
        .sum();
    Some(at + layers_len)
}

/// Returns the model file that the fuzzer's bytes describe.
#[must_use]
pub fn model_bytes(data: &[u8]) -> Vec<u8> {
    let Some((&mode, rest)) = data.split_first() else {
        return Vec::new();
    };
    if mode & 1 == 0 {
        return rest.to_vec();
    }
    let mut body = rest.to_vec();
    if mode & 2 != 0
        && let Some(len) = announced_len(&body).filter(|&len| len <= MAX_RESIZED)
    {
        body.resize(len, 0);
    }
    seal(body)
}

/// The fixed fingerprints that every model runs on: the first window of a
/// few texts, the zero fingerprint, the saturated one, and a pattern.
fn fixed_fingerprints() -> &'static [Fingerprint] {
    static FINGERPRINTS: OnceLock<Vec<Fingerprint>> = OnceLock::new();
    FINGERPRINTS.get_or_init(|| {
        let texts: [&[u8]; 4] = [
            b"1' OR '1'='1",
            b"<svg/onload=alert(1)>../../etc/passwd%00",
            b"\xC0\xAF\xFF\xFE\r\nX: {{7*7}} $(id)",
            b"the quick brown fox jumps over the lazy dog",
        ];
        let mut list: Vec<Fingerprint> = texts
            .iter()
            .map(|text| fingerprints(text).next().expect("the text has a window"))
            .collect();
        list.push(Fingerprint::ZERO);
        list.push(Fingerprint::from_array([u8::MAX; FINGERPRINT_LEN]));
        let mut state = 0x2545_F491_u32;
        let mut pattern = [0u8; FINGERPRINT_LEN];
        for value in &mut pattern {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *value = state.to_le_bytes()[0];
        }
        list.push(Fingerprint::from_array(pattern));
        list
    })
}

/// Every supported kernel, the scalar one last.
fn kernels() -> &'static [Kernel] {
    static KERNELS: OnceLock<Vec<Kernel>> = OnceLock::new();
    KERNELS.get_or_init(|| {
        Backend::supported()
            .map(|backend| expect_ok(Kernel::new(backend), "a supported backend has a kernel"))
            .collect()
    })
}

/// The values of every layer for one fingerprint, as the reference
/// computes them.
struct Reference {
    accumulators: Vec<Vec<i32>>,
    activations: Vec<Vec<u8>>,
    logits: [i8; Category::COUNT],
}

/// Runs the network of `model` on `fingerprint` as `docs/design.md`
/// specifies it, without the library's kernels:
/// `acc[r] = bias[r] + sum(weight[r][c] * input[c])`, then
/// `(acc[r] * multiplier[r] + 2^(shift - 1)) >> shift`, clamped to 0 to 255
/// in a hidden layer and to -128 to 127 in the output layer.
fn reference(model: &Model, fingerprint: &Fingerprint) -> Reference {
    let mut input: Vec<u8> = fingerprint.as_array().to_vec();
    let mut accumulators = Vec::new();
    let mut activations = Vec::new();
    let mut logits = [0i8; Category::COUNT];
    let count = model.layer_count();
    for (index, layer) in model.layer_views().enumerate() {
        assert!(layer.inputs() == input.len(), "a layer reads another width");
        let mut accs = Vec::with_capacity(layer.outputs());
        let mut values = Vec::with_capacity(layer.outputs());
        for row in 0..layer.outputs() {
            let weights = layer.row(row).expect("the layer has the row");
            let dot: i128 = weights
                .iter()
                .zip(&input)
                .map(|(&weight, &value)| i128::from(weight) * i128::from(value))
                .sum();
            let acc = i128::from(layer.biases()[row]) + dot;
            let acc32 = expect_ok(
                i32::try_from(acc),
                "validation bounds every accumulator by 32 bits",
            );
            accs.push(acc32);
            let shift = u32::from(layer.shift());
            let scaled =
                (acc * i128::from(layer.multipliers()[row]) + (1i128 << (shift - 1))) >> shift;
            values.push(scaled);
        }
        accumulators.push(accs);
        if index + 1 == count {
            for (logit, &value) in logits.iter_mut().zip(&values) {
                *logit = expect_ok(i8::try_from(value.clamp(-128, 127)), "clamped to i8");
            }
        } else {
            input = values
                .iter()
                .map(|&value| expect_ok(u8::try_from(value.clamp(0, 255)), "clamped to u8"))
                .collect();
            activations.push(input.clone());
        }
    }
    Reference {
        accumulators,
        activations,
        logits,
    }
}

/// Checks the inference of a valid model on every supported backend
/// against the reference.
fn check_inference(model: &Model) {
    for fingerprint in fixed_fingerprints() {
        let expected = reference(model, fingerprint);
        let logits = Logits::from_array(expected.logits);
        let scores = logits.scores();
        for category in Category::ALL {
            assert!(
                scores.get(category) == score_of_logit(expected.logits[category.index()]),
                "Logits::scores differs from score_of_logit"
            );
        }
        for &kernel in kernels() {
            let backend = kernel.backend();
            assert!(
                model.logits(kernel, fingerprint) == logits,
                "logits differ on {backend}"
            );
            assert!(
                model.score(kernel, fingerprint) == scores,
                "scores differ on {backend}"
            );
            let trace = model.trace(kernel, fingerprint);
            assert!(
                trace.layer_count() == model.layer_count(),
                "trace layer count on {backend}"
            );
            assert!(trace.logits() == logits, "trace logits differ on {backend}");
            assert!(trace.scores() == scores, "trace scores differ on {backend}");
            for (layer, accs) in expected.accumulators.iter().enumerate() {
                assert!(
                    trace.accumulators(layer) == Some(accs.as_slice()),
                    "the accumulators of a layer differ on {backend}"
                );
            }
            for (layer, values) in expected.activations.iter().enumerate() {
                assert!(
                    trace.activations(layer) == Some(values.as_slice()),
                    "the activations of a layer differ on {backend}"
                );
            }
            assert!(
                trace.accumulators(model.layer_count()).is_none(),
                "extra accumulators"
            );
            assert!(
                trace.activations(model.layer_count() - 1).is_none(),
                "output activations"
            );
        }
    }
}

/// Checks the encoding and the reconstruction of a model parsed from
/// `bytes`.
fn check_encoding(model: &Model, bytes: &[u8]) {
    let encoded = model.to_bytes();
    assert!(
        encoded.len() == model.encoded_len(),
        "encoded_len differs from to_bytes"
    );
    let (content, sum) = encoded.split_at(encoded.len() - 4);
    assert!(
        sum == model.checksum().to_le_bytes(),
        "Model::checksum differs"
    );
    assert!(
        sum == fnv1a(content).to_le_bytes(),
        "to_bytes writes another checksum"
    );
    let format = u16::from_le_bytes([bytes[4], bytes[5]]);
    if format == FORMAT_VERSION {
        assert!(
            encoded == bytes,
            "a model of format 2 is written differently"
        );
    } else {
        let again = expect_ok(Model::from_bytes(&encoded), "a written model loads");
        assert!(
            again == *model,
            "a written model of format 1 loads differently"
        );
        assert!(again.to_bytes() == encoded, "writing is not stable");
    }
    assert!(
        Metadata::read(&encoded).as_ref() == Ok(model.metadata()),
        "written metadata differs"
    );

    let sizes: Vec<usize> = model.layer_sizes().collect();
    assert!(
        sizes.len() == model.layer_count(),
        "layer_sizes has another length"
    );
    assert!(
        sizes.last() == Some(&Category::COUNT),
        "the output layer is not the categories"
    );
    assert!(sizes.len() <= MAX_LAYERS, "too many layers");
    assert!(
        sizes[..sizes.len() - 1]
            .iter()
            .all(|&size| (1..=MAX_HIDDEN).contains(&size)),
        "a hidden layer is out of bounds"
    );
    let mut parameters = 0;
    let mut cols = FINGERPRINT_LEN;
    for (index, view) in model.layer_views().enumerate() {
        assert!(
            (view.inputs(), view.outputs()) == (cols, sizes[index]),
            "a layer has another shape"
        );
        assert!(
            view.weights().len() == view.inputs() * view.outputs(),
            "a layer has another number of weights"
        );
        assert!(!view.weights().contains(&i8::MIN), "a weight is -128");
        assert!(view.row(view.outputs()).is_none(), "a row past the end");
        parameters += view.outputs() * (view.inputs() + 2);
        cols = view.outputs();
    }
    assert!(
        model.parameter_count() == parameters,
        "parameter_count differs"
    );
    assert!(
        model.layer(model.layer_count()).is_none(),
        "a layer past the end"
    );

    let layers: Vec<LayerParameters> = model.layers().collect();
    let rebuilt = expect_ok(
        Model::from_layers(layers),
        "the layers of a model are valid",
    );
    let rebuilt = expect_ok(
        rebuilt.with_metadata(model.metadata().clone()),
        "the metadata of a model passes its check",
    );
    assert!(rebuilt == *model, "from_layers builds another model");

    let caret = VersionReq::caret(&VERSION);
    let relabeled = expect_ok(
        Model::from_bytes_with_library_requirement(bytes, caret.clone()),
        "a model that loads loads with a requirement that the crate matches",
    );
    let expected = expect_ok(
        model.clone().with_library_requirement(caret),
        "the crate matches",
    );
    assert!(relabeled == expected, "a load with a requirement differs");
}

/// Checks the model file `bytes`.
pub fn check(bytes: &[u8]) {
    let metadata = Metadata::read(bytes);
    let parsed = Model::from_bytes(bytes);
    match (&metadata, &parsed) {
        (Err(error), result) => {
            assert!(
                result.as_ref().err() == Some(error),
                "the errors of Metadata::read and Model::from_bytes differ"
            );
        }
        (Ok(metadata), Err(error)) => {
            if let Err(check) = metadata.check() {
                assert!(
                    *error == check,
                    "a model fails with another error than its metadata"
                );
            } else {
                assert!(
                    !matches!(
                        error,
                        ModelError::IncompatibleLayout | ModelError::UnsupportedLibrary
                    ),
                    "metadata that passes its check is refused"
                );
            }
        }
        (Ok(metadata), Ok(model)) => {
            assert!(
                model.metadata() == metadata,
                "a model has other metadata than it reads"
            );
            assert!(
                metadata.check().is_ok(),
                "a model loads with metadata that fails its check"
            );
            assert!(metadata.is_layout_compatible() && metadata.supports_this_library());
        }
    }
    if let Ok(model) = parsed {
        check_encoding(&model, bytes);
        check_inference(&model);
    }
}

/// Runs the harness on the fuzzer's bytes.
pub fn run(data: &[u8]) {
    check(&model_bytes(data));
}

/// Returns a valid layer of `rows` outputs and `cols` inputs whose
/// parameters follow a simple pattern.
fn layer(rows: usize, cols: usize, seed: u32) -> LayerParameters {
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    LayerParameters {
        shift: 20,
        biases: (0..rows)
            .map(|_| (next() % 20_001) as i32 - 10_000)
            .collect(),
        multipliers: (0..rows).map(|_| (next() % 4_000) as i32).collect(),
        weights: (0..rows * cols)
            .map(|_| i8::from_le_bytes([next().to_le_bytes()[0]]).max(-127))
            .collect(),
    }
}

/// Returns the bytes of `model` in format version 1, which has no
/// metadata.
fn legacy_bytes(model: &Model) -> Vec<u8> {
    let bytes = model.to_bytes();
    let metadata_len = 2 + usize::from(bytes[8]) + usize::from(bytes[9 + usize::from(bytes[8])]);
    let mut legacy = bytes[..8].to_vec();
    legacy[4..6].copy_from_slice(&1u16.to_le_bytes());
    legacy.extend_from_slice(&bytes[8 + metadata_len..bytes.len() - 4]);
    seal(legacy)
}

/// Returns the seed inputs: every embedded model raw and resigned, small
/// models of one and two layers in both formats and with other metadata,
/// and a model of another fingerprint length whose metadata still reads.
#[must_use]
pub fn seeds() -> Vec<Vec<u8>> {
    let single = Model::from_layers(vec![layer(Category::COUNT, FINGERPRINT_LEN, 7)])
        .expect("the single layer is valid");
    let double = Model::from_layers(vec![
        layer(2, FINGERPRINT_LEN, 11),
        layer(Category::COUNT, 2, 13),
    ])
    .expect("the two layers are valid");
    let relabeled = double
        .clone()
        .with_metadata(Metadata::new(
            Version::parse("1.2.3+build.7").expect("valid version"),
            VersionReq::parse(&format!(">={VERSION}")).expect("valid requirement"),
        ))
        .expect("the metadata passes");
    // A model for 16 inputs: its metadata reads, and it does not load.
    let mut other = b"S2FP".to_vec();
    other.extend(FORMAT_VERSION.to_le_bytes());
    other.extend([1, 0, 5]);
    other.extend(b"2.0.0");
    other.push(6);
    other.extend(b"^9.0.0");
    other.extend(16u16.to_le_bytes());
    other.extend(8u16.to_le_bytes());
    other.extend([4, 0, 0, 0]);
    other.extend([0; 8 * (8 + 16)]);
    let other = seal(other);

    let mut models: Vec<Vec<u8>> = EmbeddedModel::ALL
        .iter()
        .map(|model| model.bytes().to_vec())
        .collect();
    models.extend([
        single.to_bytes(),
        double.to_bytes(),
        relabeled.to_bytes(),
        legacy_bytes(&double),
        other,
    ]);
    let mut seeds = Vec::new();
    for bytes in &models {
        let mut raw = vec![0];
        raw.extend_from_slice(bytes);
        seeds.push(raw);
        // Resigned with the length fixed: the content without its checksum.
        let mut resigned = vec![3];
        resigned.extend_from_slice(&bytes[..bytes.len() - 4]);
        seeds.push(resigned);
    }
    seeds
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_known_vectors() {
        assert_eq!(fnv1a(b""), 0x811C_9DC5);
        assert_eq!(fnv1a(b"a"), 0xE40C_292C);
        assert_eq!(fnv1a(b"foobar"), 0xBF9C_F968);
    }

    #[test]
    fn resigned_modes_rebuild_valid_models() {
        for model in EmbeddedModel::ALL {
            let bytes = model.bytes();
            let content = &bytes[..bytes.len() - 4];
            assert_eq!(announced_len(content), Some(content.len()));
            let mut data = vec![1];
            data.extend_from_slice(content);
            assert_eq!(model_bytes(&data), bytes);
            // A short body is padded to its announced length.
            data[0] = 3;
            data.truncate(data.len() - 100);
            let padded = model_bytes(&data);
            assert_eq!(padded.len(), bytes.len());
            assert!(Model::from_bytes(&padded).is_ok());
        }
    }

    #[test]
    fn seeds_reach_both_outcomes() {
        let seeds = seeds();
        let loaded = seeds
            .iter()
            .filter(|seed| Model::from_bytes(&model_bytes(seed)).is_ok())
            .count();
        // The raw seed of the eighth model is the one of format version 1.
        let legacy = &seeds[2 * 7];
        assert_eq!(&legacy[5..7], &1u16.to_le_bytes());
        let bytes = model_bytes(legacy);
        let metadata = Metadata::read(&bytes).expect("the legacy metadata reads");
        assert_eq!(metadata.layout_version(), &Version::new(1, 0, 0));
        assert_eq!(Model::from_bytes(&bytes).map(|_| ()), metadata.check());
        // The model for 16 inputs is always rejected, raw and resigned.
        let incompatible = if metadata.supports_this_library() {
            2
        } else {
            4
        };
        assert_eq!(loaded, seeds.len() - incompatible);
    }
}
