# Fuzz Targets

A [cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) project for the
interfaces of `string2fingerprint` that take untrusted bytes: text to score,
model files, stored thresholds, version texts, and the matrices of the
low-level kernel interface. The attacker is assumed to know the source, the
embedded models, and the thresholds, and to write any model file, since the
FNV-1a checksum of the [model format](../src/model.rs) is no obstacle.

The project is a package of its own, outside the crate's manifest, with its
own `Cargo.toml` and `Cargo.lock`. It depends on the library without
features and on `libfuzzer-sys`, and uses only public items. No corpus,
crash input, or model file of its own is committed: the seeds are generated.

## Targets

Each target checks properties of the results, not only that the call
returns. A failed check panics, which libFuzzer reports as a crash.

| Target | Input | Checks |
| --- | --- | --- |
| `score` | a model selector, fuzzed thresholds, split points, then up to 64 KiB of text | `Scorer::score` is equal on every supported backend and is zero below `MIN_INPUT_LEN`. A `ScoreStream` fed the text in the fuzzed parts finishes with the same scores, and its running scores never decrease or exceed them. `Scorer::windows` yields the windows of `window_range`, and their highest scores are the scores. `Scorer::logits(..).scores()` is the scores. `Detector::detect` and `Detection::new` flag a category exactly when its threshold flags its score. |
| `model` | a mode byte, then a model file | `Metadata::read` never panics and fails with the error of `Model::from_bytes`. A model that loads writes its own bytes back in format version 2, and loads as the same model in format version 1. `Model::from_layers` of its layers and its metadata is the same model. Its logits, scores, accumulators, and activations on fixed fingerprints are equal on every supported backend and equal a reference computation of the network in 128-bit arithmetic. |
| `thresholds` | the 16 bytes of `Thresholds::to_bytes`, then score arrays | `Thresholds::from_bytes` accepts exactly the values up to 256 and then round-trips through `to_bytes`. Each threshold flags exactly the scores of at least its value. |
| `version` | UTF-8 text, two lines | `Version::parse` and `VersionReq::parse` of each line. A parsed value's canonical `Display` text parses to an equal value. `Ord` agrees with `Eq`. `VersionReq::matches` never panics, and a version matches its caret and exact requirements. |
| `kernel` | flags, dimensions, then a pattern of weights and inputs | `Weights::new` fails exactly as documented. `Kernel::matvec` of every supported backend equals the scalar kernel and a wrapping 32-bit reference, including sums that wrap, and a length mismatch fails on every backend without writing the output. |

The `model` target has two modes. With bit 0 of the mode byte clear, the
rest is the model file as it is. With bit 0 set, the rest is a model without
its checksum, which the harness appends. With bit 1 also set, the harness
first cuts or pads the rest to the length that its header announces, so that
a mutation of a dimension still reaches the layers.

The harnesses live in `src/`, one module for each target, and the files in
`fuzz_targets/` are one line each. Backends are compared on the machine that
runs the target, so a run checks the backends of its CPU: on x86-64 with
AVX-512 VNNI, all four of `Backend::PREFERENCE`.

## Running

Fuzzing needs the nightly toolchain that the [Fuzz workflow](../.github/workflows/fuzz.yml)
pins and `cargo-fuzz`. Nothing else in the repository needs them. From the
repository root:

```sh
rustup toolchain install nightly-2026-11-28 --profile minimal
cargo +nightly-2026-11-28 install cargo-fuzz --version 0.13.2 --locked
cd fuzz
cargo run --locked --example seed_corpus
cargo +nightly-2026-11-28 fuzz run --debug-assertions model -- -max_total_time=60
```

`cargo run --example seed_corpus` writes the generated seeds to
`corpus/<target>/`, where `cargo fuzz run` starts. The seeds of `model` are
the embedded models in both modes, small generated models of format versions
1 and 2, a model with other metadata, and one for another fingerprint length.
The seeds of the other targets are attack and benign texts, threshold and
version examples, and matrices at the widths around the vector lengths.
`cargo fuzz list` prints the targets.

The build uses AddressSanitizer, which is the default of `cargo fuzz`, and
`--debug-assertions`, which also turns on overflow checks in the library.

## Checks on the Stable Toolchain

The harnesses also build with the pinned stable toolchain, and the tests run
each harness over its seeds, truncations of them, and a few mutations. This
is a smoke test that keeps the harnesses compiling and reaching their deep
paths, not fuzzing:

```sh
cargo fmt --check --manifest-path fuzz/Cargo.toml
cargo clippy --all-targets --locked --manifest-path fuzz/Cargo.toml -- -D warnings
cargo test --locked --manifest-path fuzz/Cargo.toml
```

## Findings

Treat a crash, a timeout, or an out-of-memory report as a potential
vulnerability. Report it privately as the [Security Policy](../SECURITY.md)
describes, with the target, the revision, and the CPU features of the
machine. Never commit a crash input, attach it to a public issue or pull
request, or upload it anywhere public. `cargo fuzz` writes crash inputs to
`artifacts/<target>/`, and this command replays one:

```sh
cargo +nightly-2026-11-28 fuzz run --debug-assertions <target> artifacts/<target>/<file>
```

`.gitignore` keeps `artifacts/`, `corpus/`, and `target/` out of commits.

The Fuzz workflow runs every target for 60 seconds on a pull request, for
600 seconds each week, and for the chosen time in a manual run. CI logs are
public, so a failing job prints only the target, the SHA-256 of each crash
file, and the summary lines of libFuzzer. The input and the log stay on the
runner and are discarded with it, and no corpus is cached. To reproduce a
finding, fuzz that target locally on a CPU with the same features as the
runner, which the job prints before it fuzzes.
