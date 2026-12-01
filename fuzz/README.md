# Fuzz Targets

A [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz) project for the
interfaces of `string2fingerprint` that take untrusted bytes: text to score,
model files, stored thresholds, version texts, and the matrices of the
low-level kernel interface. The attacker is assumed to know the source, the
embedded models, and the thresholds, and to write any model file, since the
FNV-1a checksum of the [model format](../src/model.rs) is no obstacle.

The project is a package of its own, outside the crate's manifest, with its
own `Cargo.toml` and `Cargo.lock`. It depends on the library without
features and on `libfuzzer-sys`, and uses only public items. No corpus,
crash input, or model file of its own is committed: the seeds are generated.
[Dependencies](#dependencies) records the review of the crates that it adds.

## Targets

Each target checks properties of the results, not only that the call
returns. A failed check panics, which libFuzzer reports as a crash. Its message is
fixed text that names the property, and at most the backend or the
category of the check, never a value of the input: the harnesses use
`assert!` with a message, not `assert_eq!`, which prints its operands.

| Target | Input | Checks |
| --- | --- | --- |
| `score` | a model selector, fuzzed thresholds, split points, then up to 64 KiB of text | `Scorer::score` is equal on every supported backend and is zero below `MIN_INPUT_LEN`. A `ScoreStream` fed the text in the fuzzed parts finishes with the same scores, and its running scores never decrease or exceed them. `Scorer::windows` yields the windows of `window_range`, and their highest scores are the scores. `Scorer::logits(..).scores()` is the scores. `Detector::detect` and `Detection::new` flag a category exactly when its threshold flags its score. |
| `model` | a mode byte, then a model file | `Metadata::read` never panics and fails with the error of `Model::from_bytes`. A model that loads writes its own bytes back in format version 2, and loads as the same model in format version 1. `Model::from_layers` of its layers and its metadata is the same model. Its logits, scores, accumulators, and activations on fixed fingerprints are equal on every supported backend and equal a reference computation of the network in 128-bit arithmetic. |
| `thresholds` | the 16 bytes of `Thresholds::to_bytes`, then score arrays | `Thresholds::from_bytes` accepts exactly the values up to 256 and then round-trips through `to_bytes`. Each threshold flags exactly the scores of at least its value. |
| `version` | UTF-8 text, two lines | `Version::parse` and `VersionReq::parse` of each line. Raw requirement text above 1,020 bytes returns `TooLong`, including outer space padding. A parsed value's canonical `Display` text parses to an equal value. `Ord` agrees with `Eq`. `VersionReq::matches` never panics, and a version matches its caret and exact requirements. |
| `kernel` | flags, dimensions, then a pattern of weights and inputs | `Weights::new` fails exactly as documented. `Kernel::matvec` of every supported backend equals the scalar kernel and a wrapping 32-bit reference, including sums that wrap, and a length mismatch fails on every backend without writing the output. |

The `model` target has two modes. With bit 0 of the mode byte clear, the
rest is the model file as it is. With bit 0 set, the rest is a model without
its checksum, which the harness appends. With bit 1 also set, the harness
first cuts or pads the rest to the length that its header announces, so that
a mutation of a dimension still reaches the layers.

The harnesses live in `src/`, one module for each target. Each file in
`fuzz_targets/` has five lines, which only pass the fuzzer's bytes to the
`run` function of that module. Backends are compared on the machine that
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
version examples including exact and over-limit outer padding, and matrices at
the widths around the vector lengths.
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

`.gitignore` keeps `artifacts/`, `corpus/`, and `target/` out of commits,
and `.dockerignore` keeps them, `coverage/`, and `findings/` out of the
build context of the Docker image.

### The Fuzz Workflow

The Fuzz workflow runs every target for 60 seconds on a pull request that
changes the library, the models, `fuzz/`, the manifests, the toolchain, or
the workflow, for 600 seconds each week, and for the chosen time in a
manual run. A new push to a pull request cancels its older run. Each job
passes these limits to libFuzzer:

- `-timeout=10`: an input that runs for 10 seconds is a finding. With
  AddressSanitizer and debug assertions, 64 KiB of text on the large model,
  the slowest input measured, ran in about 2 seconds on a shared machine of
  4 CPUs, and the seeds of the other targets in at most 0.2 seconds.
- `-rss_limit_mb=2048`: an input that needs more memory is a finding.
- `-max_len`: 65600 bytes for `score`, which covers its header and
  `MAX_TEXT`, and 2048 bytes for `version`, which covers two lines of the
  longest text that `VersionReq::parse` reads. The other targets keep the
  default of libFuzzer, the larger of 4096 bytes and the longest seed, for
  the reasons that the workflow gives. libFuzzer raises its length limit
  step by step up to `-max_len`, so a short run does not reach it.

CI logs are public, so a failing job prints only the target, the options,
the seed of libFuzzer (`INFO: Seed:`), the final statistics, the SHA-256 of
each crash file, and the summary lines of libFuzzer. The input and the log
stay on the runner: nothing is uploaded and no corpus is cached, so a crash
input that a scheduled run finds is discarded with its runner. A maintainer
finds it again locally from the revision of the run, on a CPU with the
features that the job prints before it fuzzes. Start from the generated
seeds alone, as the job does, and run the target with the logged seed and
the options of the job, for its time or longer:

```sh
cd fuzz
rm -rf corpus/<target> artifacts/<target>
cargo run --locked --example seed_corpus
cargo +nightly-2026-11-28 fuzz run --debug-assertions <target> corpus/<target> -- \
  -seed=<seed> -max_total_time=<seconds> -timeout=10 -rss_limit_mb=2048 -max_len=<max_len>
sha256sum artifacts/<target>/*
```

Leave out `-max_len` for a target that has none in the workflow. A file in
`artifacts/<target>/` with the logged SHA-256 is the input that CI found.
The seed does not make a run repeatable: two local runs of `version` with
the same seed and the same number of executions ended with different
corpora. When the run finds nothing, fuzz longer, with other seeds, or with
`-fork=<jobs>`. Report any crash that it finds as above, even when its
SHA-256 differs from the logged one.

## Dependencies

The fuzz crate adds test tooling only. It is a package of its own with
`publish = false`, its own workspace, and its own `Cargo.lock`, so none of
these crates is in the dependency graph or the lock file of the library,
and `cargo package --list` of the library lists no file under `fuzz/`. The
library's features are unaffected. The crates run on the machines that fuzz
and in CI, never in a build of a dependent crate.

Need: coverage-guided fuzzing with AddressSanitizer of the entry points of
the [threat model](../docs/threat-model.md). Alternatives considered:

- AFL++ through `afl.rs`, or `honggfuzz-rs`, need a fuzzer installed outside
  Cargo, and `cargo-bolero` wraps `libfuzzer-sys` with more crates.
- A property-test crate, such as `proptest`, is not coverage guided and
  adds more crates.
- Calling the sanitizer and coverage options of `rustc` directly avoids
  `cargo-fuzz`, but repeats the flags that `cargo-fuzz` maintains across
  nightly toolchains, and still needs the libFuzzer runtime of
  `libfuzzer-sys`.

`libfuzzer-sys` and `cargo-fuzz` are the crates of the
[rust-fuzz](https://github.com/rust-fuzz) project that the
[Rust Fuzz Book](https://rust-fuzz.github.io/book/) describes.

### Lock File

`fuzz/Cargo.lock` holds these crates from crates.io, each with its
checksum. Licenses were read from the `Cargo.toml` of each crate's source
and match crates.io. Publication dates and newest versions were read from
the crates.io API on 2026-11-29.

| Crate | Version | License | Published | Newest | Built on x86-64 Linux |
| --- | --- | --- | --- | --- | --- |
| `libfuzzer-sys` | 0.4.13 | (MIT OR Apache-2.0) AND NCSA | 2026-06-04 | 0.4.13 | Yes, linked into the targets |
| `arbitrary` | 1.5.0 | MIT OR Apache-2.0 | 2026-10-06 | 1.5.0 | Yes, linked into the targets |
| `cc` | 1.12.0 | MIT OR Apache-2.0 | 2026-11-27 | 1.12.0 | Yes, in the build script of `libfuzzer-sys` |
| `find-msvc-tools` | 0.1.16 | MIT OR Apache-2.0 | 2026-11-27 | 0.1.16 | Yes, in the build script |
| `jobserver` | 0.1.35 | MIT OR Apache-2.0 | 2026-07-06 | 0.1.35 | Yes, in the build script |
| `libc` | 0.2.191 | MIT OR Apache-2.0 | 2026-10-16 | 0.2.191 | Yes, in the build script |
| `shlex` | 2.0.1 | MIT OR Apache-2.0 | 2026-05-17 | 2.0.1 | Yes, in the build script |
| `getrandom` | 0.4.3 | MIT OR Apache-2.0 | 2026-06-17 | 0.4.3 | No, `jobserver` uses it on Windows |
| `cfg-if` | 1.0.5 | MIT OR Apache-2.0 | 2026-09-16 | 1.0.5 | No, through `getrandom` |
| `r-efi` | 6.0.0 | MIT OR Apache-2.0 OR LGPL-2.1-or-later | 2026-02-03 | 7.2.0 | No, `getrandom` uses it on UEFI |

`cargo tree --locked -e normal,build` lists the crates built on x86-64
Linux, and `--target all` adds the last three. Every license allows use as
test tooling. The README of `libfuzzer-sys` states that the libFuzzer
sources that it bundles from LLVM are under the NCSA license, and the rest
of it under MIT or Apache-2.0. None
of the versions was yanked, and all but `r-efi` are the newest release.
`cc` 1.12.0 and `find-msvc-tools` 0.1.16 were two days old when they were
locked. Whether any of these versions has a RustSec advisory was not
checked: neither `cargo audit` nor the advisory database was reachable
where this review ran. Run `cargo audit --file fuzz/Cargo.lock` before
relying on it.

### Unsafe Code

The review read the `unsafe` code of the crates linked into the targets and
counted it in the build-time crates; it is not a line-by-line audit.

- `libfuzzer-sys`: `LLVMFuzzerTestOneInput` builds the input slice from the
  pointer and length that libFuzzer passes, catches a panic, and aborts.
  The other `unsafe` items serve custom mutators and crossovers, which the
  targets do not use. Its build script compiles the bundled C++ libFuzzer
  with `cc` (the default feature `link_libfuzzer`).
- `arbitrary`: five `unsafe` blocks, each with a `SAFETY` comment, in the
  implementations for arrays, `&str`, and `CString`. The targets take
  `&[u8]`, for which `fuzz_target!` does not use `Arbitrary`.
- `cc`, `find-msvc-tools`, `jobserver`, `libc`, and `shlex` run only in the
  build script: `libc` declares the C interface, `cc` runs its parallel
  compiler jobs and job tokens, `jobserver` uses pipes and file
  descriptors, `find-msvc-tools` reads the Windows registry and COM
  interfaces on Windows only, and `shlex` converts bytes that it split from
  UTF-8 back to strings.

### `cargo-fuzz`

The workflow installs `cargo-fuzz` 0.13.2 (MIT OR Apache-2.0, published
2026-06-09, the newest release) from crates.io with `--locked`, so it
builds with the 101 packages of its own `Cargo.lock`, which were not
reviewed one by one. Its source has no `unsafe` code. It is a build driver
that runs on the runner and is not linked into the targets. The workflow
caches its binary under a key of its version, the runner image, and the
nightly toolchain, and only a run that is not for a pull request saves it.
