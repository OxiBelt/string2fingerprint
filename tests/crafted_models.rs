//! Parses model files that a white-box attacker crafted: threats M1 and M2
//! of `docs/threat-model.md`.
//!
//! The checksum of the model format is FNV-1a, which detects accidental
//! corruption and which an attacker computes as easily as the library. So
//! every file here carries a correct checksum, and parsing must refuse it
//! for what it holds, or load a model that computes what the format
//! specifies. A model that loads is compared, on every supported backend
//! and on fingerprints chosen to drive its accumulators to their bounds,
//! with an independent implementation of the network in 128-bit
//! arithmetic.

use std::collections::BTreeMap;

use string2fingerprint::fingerprint::{FINGERPRINT_LEN, Fingerprint};
use string2fingerprint::kernel::Kernel;
use string2fingerprint::model::{
    EmbeddedModel, FORMAT_VERSION, LayerParameters, MAX_HIDDEN, MAX_SHIFT, Metadata, Model,
    ModelError,
};
use string2fingerprint::{Backend, Category};

/// The FNV-1a 32 hash of `bytes`, which the format stores after its
/// content.
fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811C_9DC5, |hash, &byte| {
        (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
    })
}

/// Replaces the last four bytes of `bytes` with the checksum of the rest,
/// as an attacker would after changing the content.
fn resign(bytes: &mut [u8]) {
    if let Some(content) = bytes.len().checked_sub(4) {
        let sum = fnv1a(&bytes[..content]);
        bytes[content..].copy_from_slice(&sum.to_le_bytes());
    }
}

/// A deterministic generator, so that every run checks the same files.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn pick<T: Copy>(&mut self, values: &[T]) -> T {
        values[self.below(values.len())]
    }
}

/// Where the fields of each layer of an encoded model start, which a
/// white-box attacker reads from the format.
struct Layout {
    layer_count_at: usize,
    metadata_at: usize,
    dimensions_at: usize,
    dimensions: Vec<usize>,
    /// For each layer: the shift, the biases, the multipliers, the weights.
    layers: Vec<[usize; 4]>,
}

impl Layout {
    /// Reads the layout of a valid model of the current format.
    fn of(bytes: &[u8]) -> Self {
        let layer_count = usize::from(bytes[6]);
        let mut at = 8;
        let metadata_at = at;
        for _ in 0..2 {
            at += 1 + usize::from(bytes[at]);
        }
        let dimensions_at = at;
        let dimensions: Vec<usize> = (0..=layer_count)
            .map(|index| {
                usize::from(u16::from_le_bytes([
                    bytes[at + 2 * index],
                    bytes[at + 2 * index + 1],
                ]))
            })
            .collect();
        at += 2 * dimensions.len();
        let mut layers = Vec::new();
        for pair in dimensions.windows(2) {
            let (cols, rows) = (pair[0], pair[1]);
            let shift = at;
            let biases = shift + 4;
            let multipliers = biases + 4 * rows;
            let weights = multipliers + 4 * rows;
            layers.push([shift, biases, multipliers, weights]);
            at = weights + rows * cols;
        }
        assert_eq!(at + 4, bytes.len(), "the layout covers the model");
        Self {
            layer_count_at: 6,
            metadata_at,
            dimensions_at,
            dimensions,
            layers,
        }
    }
}

/// A model with random parameters of the given hidden sizes, small enough
/// that no accumulator can overflow.
fn random_model(rng: &mut Rng, hidden: &[usize]) -> Model {
    let mut layers = Vec::new();
    let mut cols = FINGERPRINT_LEN;
    for &rows in hidden.iter().chain([&Category::COUNT]) {
        layers.push(LayerParameters {
            shift: 1 + rng.below(20) as u8,
            biases: (0..rows)
                .map(|_| rng.below(20_001) as i32 - 10_000)
                .collect(),
            multipliers: (0..rows).map(|_| rng.below(1 << 16) as i32).collect(),
            weights: (0..rows * cols)
                .map(|_| (rng.below(255) as i32 - 127) as i8)
                .collect(),
        });
        cols = rows;
    }
    Model::from_layers(layers).expect("random parameters are valid")
}

/// Scales an accumulator in 128-bit arithmetic, with the rounding, shift,
/// and clamp of the design.
fn requantize(acc: i128, multiplier: i32, shift: u8, low: i128, high: i128) -> i128 {
    ((acc * i128::from(multiplier) + (1i128 << (shift - 1))) >> shift).clamp(low, high)
}

/// Runs `model` on `input` in 128-bit arithmetic. Returns the logits, and
/// panics when an accumulator leaves the range of `i32`, which validation
/// rules out.
fn reference_logits(model: &Model, input: &[u8]) -> [i8; Category::COUNT] {
    let mut activations: Vec<i128> = input.iter().map(|&x| i128::from(x)).collect();
    let layer_count = model.layer_count();
    let mut logits = [0i8; Category::COUNT];
    for (index, layer) in model.layer_views().enumerate() {
        let last = index + 1 == layer_count;
        let (low, high) = if last { (-128, 127) } else { (0, 255) };
        let next: Vec<i128> = (0..layer.outputs())
            .map(|row| {
                let weights = layer.row(row).expect("the row exists");
                let dot: i128 = weights
                    .iter()
                    .zip(&activations)
                    .map(|(&w, &x)| i128::from(w) * x)
                    .sum();
                let acc = dot + i128::from(layer.biases()[row]);
                assert!(
                    i32::try_from(acc).is_ok(),
                    "an accumulator of layer {index} left 32 bits"
                );
                requantize(acc, layer.multipliers()[row], layer.shift(), low, high)
            })
            .collect();
        if last {
            for (logit, &value) in logits.iter_mut().zip(&next) {
                *logit = value as i8;
            }
        }
        activations = next;
    }
    logits
}

/// Fingerprints that drive the accumulators of the first layer to their
/// bounds: zero, all 255, and for a few rows the input that maximizes or
/// minimizes that row.
fn probes(model: &Model) -> Vec<Fingerprint> {
    let mut probes = vec![
        Fingerprint::ZERO,
        Fingerprint::from_array([255; FINGERPRINT_LEN]),
    ];
    let first = model.layer(0).expect("a model has a layer");
    for row in [0, first.outputs() - 1] {
        let weights = first.row(row).expect("the row exists");
        for sign in [1i8, -1] {
            let mut features = [0u8; FINGERPRINT_LEN];
            for (feature, &w) in features.iter_mut().zip(weights) {
                *feature = if w.signum() == sign { 255 } else { 0 };
            }
            probes.push(Fingerprint::from_array(features));
        }
    }
    probes
}

fn kernels() -> Vec<Kernel> {
    Backend::supported()
        .map(|backend| Kernel::new(backend).expect("a supported backend has a kernel"))
        .collect()
}

/// Checks that the parameters that `model` exposes are the bytes of the
/// file at the offsets of the format, so that a parsing error that writing
/// repeats cannot hide behind the round trip.
fn check_views(model: &Model, bytes: &[u8]) {
    let layout = Layout::of(bytes);
    let le = |at: usize| i32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"));
    assert_eq!(model.layer_count(), layout.layers.len());
    for (index, (layer, &[shift, biases, multipliers, weights])) in
        model.layer_views().zip(&layout.layers).enumerate()
    {
        let (cols, rows) = (layout.dimensions[index], layout.dimensions[index + 1]);
        assert_eq!(layer.outputs(), rows);
        assert_eq!(layer.shift(), bytes[shift]);
        for row in 0..rows {
            assert_eq!(layer.biases()[row], le(biases + 4 * row));
            assert_eq!(layer.multipliers()[row], le(multipliers + 4 * row));
            let expected = &bytes[weights + row * cols..weights + (row + 1) * cols];
            let actual = layer.row(row).expect("the row exists");
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(&w, &b)| w.to_le_bytes()[0] == b),
                "row {row} of layer {index} is not its bytes"
            );
            assert_eq!(actual.len(), cols);
        }
    }
}

/// Checks a model that loaded from `bytes`: its parameters are the bytes of
/// the file, it writes the same bytes, and every supported kernel computes
/// the logits of the reference.
fn check_loaded(model: &Model, bytes: &[u8], kernels: &[Kernel]) {
    if bytes[4..6] == FORMAT_VERSION.to_le_bytes() {
        check_views(model, bytes);
        assert_eq!(model.to_bytes(), bytes, "a model has one encoding");
    }
    for probe in probes(model) {
        let expected = reference_logits(model, probe.as_array());
        for &kernel in kernels {
            assert_eq!(
                model.logits(kernel, &probe).as_array(),
                &expected,
                "backend {}",
                kernel.backend()
            );
        }
    }
}

/// Writes `value` at `at` when it fits, since an earlier change may have
/// shortened the file.
fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    if let Some(target) = bytes.get_mut(at..at + value.len()) {
        target.copy_from_slice(value);
    }
}

/// Changes `bytes` the way an attacker who knows the format would.
fn mutate(rng: &mut Rng, bytes: &mut Vec<u8>, layout: &Layout) {
    let layer = rng.below(layout.layers.len());
    let [shift_at, biases_at, multipliers_at, weights_at] = layout.layers[layer];
    let rows = layout.dimensions[layer + 1];
    let cols = layout.dimensions[layer];
    match rng.below(15) {
        0 => {
            let at = rng.below(bytes.len());
            put(bytes, at, &[rng.next() as u8]);
        }
        1 => {
            let shift = rng.pick(&[0, 1, 2, MAX_SHIFT - 1, MAX_SHIFT, MAX_SHIFT + 1, 128, 255]);
            put(bytes, shift_at, &[shift]);
        }
        2 => {
            let reserved = 1 + rng.below(255) as u8;
            put(bytes, shift_at + 1 + rng.below(3), &[reserved]);
        }
        3 => {
            let value = rng.pick(&[i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX]);
            put(bytes, biases_at + 4 * rng.below(rows), &value.to_le_bytes());
        }
        4 => {
            let value = rng.pick(&[i32::MIN, -1, 0, 1, 1 << 30, i32::MAX]);
            put(
                bytes,
                multipliers_at + 4 * rng.below(rows),
                &value.to_le_bytes(),
            );
        }
        5 => {
            let weight = rng.pick(&[0x80, 0x81, 0x7F, 0x00]);
            put(bytes, weights_at + rng.below(rows * cols), &[weight]);
        }
        6 => {
            // The largest row that validation admits, with a bias that
            // reaches the bound, or passes it by one.
            let row = rng.below(rows);
            let weight = rng.pick(&[0x7F_u8, 0x81]);
            put(bytes, weights_at + row * cols, &vec![weight; cols]);
            let magnitude = (i64::from(i32::MAX) - 127 * 255 * cols as i64 + rng.pick(&[-1, 0, 1]))
                .clamp(0, i64::from(i32::MAX));
            let magnitude = i32::try_from(magnitude).expect("clamped to `i32`");
            let bias = if rng.below(2) == 0 {
                magnitude
            } else {
                -magnitude
            };
            put(bytes, biases_at + 4 * row, &bias.to_le_bytes());
            put(bytes, multipliers_at + 4 * row, &i32::MAX.to_le_bytes());
        }
        7 => {
            let count = rng.pick(&[0, 1, 2, 3, 4, 5, 255]);
            put(bytes, layout.layer_count_at, &[count]);
        }
        8 => {
            let version = rng.pick(&[0u16, 1, 2, 3, u16::MAX]);
            put(bytes, 4, &version.to_le_bytes());
        }
        9 => {
            // A length prefix or a byte of the version texts.
            let len = usize::from(bytes[layout.metadata_at]);
            let at = layout.metadata_at + rng.below(len + 2);
            let byte = rng.pick(&[0, b'0', b'.', b'-', b'+', b'^', b' ', 0x80, 0xFF, 64, 255]);
            put(bytes, at, &[byte]);
        }
        10 => {
            // A dimension, which changes the length that the header implies.
            let index = rng.below(layout.dimensions.len());
            let at = layout.dimensions_at + 2 * index;
            let value = rng.pick(&[
                0u16,
                1,
                7,
                8,
                9,
                MAX_HIDDEN as u16,
                MAX_HIDDEN as u16 + 1,
                FINGERPRINT_LEN as u16 - 1,
                FINGERPRINT_LEN as u16,
                u16::MAX,
            ]);
            put(bytes, at, &value.to_le_bytes());
        }
        11 => {
            let at = rng.below(4);
            put(bytes, at, &[rng.next() as u8]);
        }
        12 => {
            let len = rng.below(bytes.len() + 1);
            bytes.truncate(len);
        }
        13 => {
            // Valid version texts that this library may refuse: another
            // layout, or a requirement that its version does not meet.
            // The texts change length, so later changes of this round
            // land at other offsets.
            let layout_version = rng.pick(&["1.0.0", "1.3.0", "2.0.0", "0.9.0"]);
            let requirement = rng.pick(&["*", ">=0.0.0", "^9.0.0", "=0.0.1"]);
            if bytes.len() >= layout.dimensions_at {
                let mut texts = Vec::new();
                for text in [layout_version, requirement] {
                    texts.push(u8::try_from(text.len()).expect("a short text"));
                    texts.extend_from_slice(text.as_bytes());
                }
                bytes.splice(layout.metadata_at..layout.dimensions_at, texts);
            }
        }
        _ => {
            for _ in 0..1 + rng.below(8) {
                bytes.push(rng.next() as u8);
            }
        }
    }
}

#[test]
fn crafted_files_with_a_correct_checksum_load_only_when_valid() {
    let kernels = kernels();
    let mut rng = Rng(0xC0FF_EE00);
    let shapes: &[&[usize]] = &[&[], &[1], &[5], &[3, 2], &[2, 2, 2]];
    let bases: Vec<Vec<u8>> = shapes
        .iter()
        .map(|hidden| random_model(&mut rng, hidden).to_bytes())
        .collect();
    let mut outcomes: BTreeMap<String, usize> = BTreeMap::new();
    for round in 0..3000 {
        let base = &bases[round % bases.len()];
        let layout = Layout::of(base);
        let mut bytes = base.clone();
        for _ in 0..1 + rng.below(3) {
            mutate(&mut rng, &mut bytes, &layout);
        }
        resign(&mut bytes);
        // Reading the metadata never checks it, and never panics.
        let _ = Metadata::read(&bytes);
        let outcome = match Model::from_bytes(&bytes) {
            Ok(model) => {
                check_loaded(&model, &bytes, &kernels);
                "loaded".to_owned()
            }
            Err(error) => format!("{error:?}"),
        };
        *outcomes.entry(outcome).or_default() += 1;
    }
    // The checksum stops none of these files, so parsing reaches every
    // check. Each kind of refusal, and loading, must occur.
    for kind in [
        "loaded",
        "Truncated",
        "BadMagic",
        "UnsupportedVersion",
        "InvalidDimensions",
        "TrailingData",
        "InvalidParameter",
        "AccumulatorOverflow",
        "InvalidMetadata",
        "IncompatibleLayout",
        "UnsupportedLibrary",
    ] {
        assert!(
            outcomes.get(kind).is_some_and(|&count| count > 0),
            "no outcome {kind}: {outcomes:?}"
        );
    }
    assert!(!outcomes.contains_key("ChecksumMismatch"), "{outcomes:?}");
}

#[test]
fn the_accumulator_bound_is_exact() {
    // One layer, every weight of every row 127 or -127, so that the bound
    // of a row is `127 * 255 * FINGERPRINT_LEN`, and a bias that reaches
    // `i32::MAX` with it, or one more.
    let kernels = kernels();
    let bound = 127 * 255 * FINGERPRINT_LEN as i32;
    for sign in [1i8, -1] {
        for extra in [0, 1] {
            let magnitude = i32::MAX - bound + extra;
            let layer = LayerParameters {
                shift: MAX_SHIFT,
                biases: vec![magnitude * i32::from(sign); Category::COUNT],
                multipliers: vec![i32::MAX; Category::COUNT],
                weights: vec![127 * sign; Category::COUNT * FINGERPRINT_LEN],
            };
            let model = Model::from_layers(vec![layer]);
            if extra == 0 {
                let bytes = model.expect("a bias at the bound is valid").to_bytes();
                let model = Model::from_bytes(&bytes).expect("it loads");
                check_loaded(&model, &bytes, &kernels);
            } else {
                assert_eq!(model, Err(ModelError::AccumulatorOverflow));
            }
        }
    }
}

#[test]
fn wide_hidden_layers_agree_with_the_reference_on_every_backend() {
    // Hidden layers of the widest shape drive the vector kernels with
    // activations that the attacker sets to 255: a bias at the bound and
    // the largest multiplier saturate every hidden unit.
    let kernels = kernels();
    let mut rng = Rng(0x000A_11FF);
    for hidden in [[MAX_HIDDEN, MAX_HIDDEN], [MAX_HIDDEN - 1, 33]] {
        let mut bytes = random_model(&mut rng, &hidden).to_bytes();
        let layout = Layout::of(&bytes);
        for layer in 0..layout.layers.len() {
            let [_, biases_at, multipliers_at, weights_at] = layout.layers[layer];
            let (cols, rows) = (layout.dimensions[layer], layout.dimensions[layer + 1]);
            for row in 0..rows {
                let weights = &mut bytes[weights_at + row * cols..weights_at + (row + 1) * cols];
                let value = if row % 2 == 0 { 0x7F } else { 0x81 };
                weights.fill(value);
                let bound = 127 * 255 * cols as i32;
                let bias = (i32::MAX - bound) * if row % 3 == 0 { 1 } else { -1 };
                bytes[biases_at + 4 * row..biases_at + 4 * row + 4]
                    .copy_from_slice(&bias.to_le_bytes());
                bytes[multipliers_at + 4 * row..multipliers_at + 4 * row + 4]
                    .copy_from_slice(&i32::MAX.to_le_bytes());
            }
        }
        resign(&mut bytes);
        let model = Model::from_bytes(&bytes).expect("parameters at the bound are valid");
        check_loaded(&model, &bytes, &kernels);
    }
}

#[test]
fn crafted_embedded_models_keep_their_contract() {
    // A few changes of the real models, which have the dimensions that
    // callers load.
    let kernels = kernels();
    let mut rng = Rng(0xE3B3_DDED);
    for model in EmbeddedModel::ALL {
        let base = model.bytes().to_vec();
        let layout = Layout::of(&base);
        for _ in 0..12 {
            let mut bytes = base.clone();
            mutate(&mut rng, &mut bytes, &layout);
            resign(&mut bytes);
            let _ = Metadata::read(&bytes);
            if let Ok(model) = Model::from_bytes(&bytes) {
                check_loaded(&model, &bytes, &kernels);
            }
        }
    }
}
