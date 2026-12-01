# Threat Model

This document states what `string2fingerprint` protects, from whom, and how
each threat is mitigated, checked, or left to the caller. It assumes a
white-box attacker. The [design document](design.md) specifies the contracts
that the mitigations rely on, and the [Security Policy](../SECURITY.md) says
how to report a finding.

Each threat has an identifier, such as `E1`, that tests, fuzz targets, and
reviews can cite. A change that adds an entry point, removes a check, or
changes a contract that a mitigation relies on updates this document in the
same change.

## Scope

The library scores bytes from an untrusted source, such as the request line,
headers, and body that a web reverse proxy receives, and returns a score for
each category. A caller decides what to do with the scores. The model covers
the library, the models that it embeds, the training tools that produced
them, the `train`, `build`, and `tokio` features, and the repository's
build and CI. It does not cover the program that embeds the library, the
protocol parsing in front of it, or the application behind it, except where
the library's results depend on what they do.

## Attacker

The attacker is white-box. They know everything that is public in this
repository and everything that can be derived from it:

- the source, the design, and this document;
- the bytes of every embedded model, so every weight, bias, multiplier, and
  shift;
- the thresholds of every preset;
- the byte tables, the hash constants of the n-gram buckets, the block and
  window sizes, and the count cap of the fingerprint;
- the corpus generator of the training tools, its grammars, and its seeds, so
  the training data;
- the backend order, the inline limit of the asynchronous interface, the
  checksum algorithm of the model format, and every error kind.

Scores depend only on the input bytes and the model, and every backend gives
the same scores, so the attacker can compute the exact scores and decision
of any input offline, as often as they like, without sending anything. A
model and thresholds that a caller trains and keeps private are assumed
known too: the model does not rely on their secrecy.

The attacker controls:

- the bytes, the length, and the number of every input that reaches the
  library, how an input is split into parts and fields, and how many inputs
  arrive at once;
- in the threats of group [M](#m-model-and-threshold-files) only, the bytes
  of a model or threshold file that the caller loads.

The attacker cannot run code in the process, change the compiled library,
read process memory, or change the build of the program, except through the
threats of group [S](#s-build-and-supply-chain).

## Assets

| Asset | Meaning |
| --- | --- |
| Detection integrity | The scores of an input reflect the input, as the model computes them, under the [input contract](design.md#input-contract). An attacker who makes an attack score low wins against the caller's policy, not against this asset. |
| Availability | Scoring takes time linear in the input length plus a fixed cost for each input or field, a fixed amount of memory, and no shared resource beyond what the caller configures. |
| Memory safety | No input, model, or call sequence through the public interface causes undefined behavior, a panic where the interface promises none, or a read or write outside its buffers. |
| Confidentiality | Diagnostics, errors, and `Debug` output never contain input bytes or model bytes. |
| Model integrity | A loaded model is the one the caller meant to load, with the parameters it was trained with. |
| Build integrity | The library, its embedded models, and its dependencies are those of the repository. |

## Actors and Trust

| Actor | Trust | Controls |
| --- | --- | --- |
| Remote sender | Untrusted. The primary attacker. | The inputs, as listed above. |
| Caller, the program that embeds the library | Trusted. | Which fields it scores, how it decodes them first, the model, the thresholds, length and concurrency limits, and the policy that acts on a decision. |
| Model supplier | Trusted by contract. Group [M](#m-model-and-threshold-files) considers a file that an attacker wrote. | Model and threshold files that the caller loads at run time. |
| Owner of training data | Trusted. | Data files and the `STRING2FINGERPRINT_*` variables of a build script with the `build` feature, and samples given to the `train` feature. |
| Maintainers and dependencies | Trusted. Group [S](#s-build-and-supply-chain) covers their failure. | The repository, its CI, the toolchain, and Tokio with the `tokio` feature. |

## Entry Points

| Entry point | Untrusted data | Contract |
| --- | --- | --- |
| `Scorer::{score, score_fields, score_each, score_batch, score_parallel, logits, windows}`, `Detector::{detect, detect_fields, detect_batch, detect_parallel, is_flagged}` | Input bytes | Never fails or panics, work linear in the length plus one evaluation of the network for each input or field, no heap allocation except the result vectors of batches. |
| `ScoreStream`, `DetectionStream`, `fingerprint::Fingerprinter` | Input bytes in parts | The result of the whole input however it is split, no heap allocation. |
| `Scorer::score_reader`, `Detector::detect_reader` | A reader | As above, read to its end with a buffer on the stack. |
| `fingerprint::{fingerprints, ngrams, lexical_symbol, shape_class}` | Input bytes | As above. |
| `tokio::{AsyncScorer, AsyncDetector, AsyncScoreStream, AsyncDetectionStream}`, `tokio::fingerprint::FingerprintReader` | Input bytes, readers | The results of the synchronous items, work on the blocking pool above the inline limit and at most the offload limit that the handle shares there at once, at most two buffers of 64 KiB per stream. |
| `Model::from_bytes`, `Model::from_bytes_with_library_requirement`, `model::Metadata::read`, `tokio::model::{from_bytes, read}`, `include_model!` | Model bytes | Fails with a fixed error kind, allocates at most the length of the bytes, never panics. |
| `Thresholds::from_bytes`, `include_thresholds!` | 16 bytes | Returns `None` for a value above 256. |
| `version::Version::parse`, `version::VersionReq::parse`, `CategorySet` and `Category` parsing | Text | Fails with an error, bounded length. `VersionReq::parse` checks the raw byte length before trimming and refuses more than 1,020 bytes. |
| `kernel::Weights::new`, `kernel::Kernel::matvec` | A matrix and vectors | Validated when created, lengths checked on each call. |
| `train::Dataset`, `train::Trainer`, `build::ModelBuild` | Training samples, data files, variables | Trusted input. Memory is proportional to the samples. |
| `evasion::Search::{run, margin}`, `examples/evade.rs` | Payloads, words, and parameters to measure a model with | Trusted evaluation input that may be confidential. Never panics. Each candidate costs time linear in its length and allocates in proportion to it; a search evaluates at most its budget of candidates, each at most its growth longer than the payload. `Search` diagnostics show configuration and collection counts but no input bytes; the example prints candidate bytes only with `--show`. |
| `examples/robustness_probe.rs`, `tools/robustness/{run,overlap}.py` | Local model, threshold, and synthetic corpus files; profile and seed | Measurement tools, not library entry points. The probe bounds model, threshold, and corpus-record reads before parsing. The scoring report contains aggregate counts and digests without payload bytes or per-case detection outcomes; the overlap audit records source names and record indexes for exact matches. The generator does not execute payloads. |
| `tools/robustness/{candidates,ci_candidates}.py` | Optional PR-tracked candidate manifest, model, and threshold files | CI-only input. Fixed target names and paths, Git index checks, bounded reads, SHA-256 digests, and model parsing reject malformed or unlisted inputs. Candidate bytes and per-case decisions are not uploaded; a passing comparison is not promotion qualification. |

## Threats

Each table lists a threat, how it is mitigated, what checks the mitigation,
and the status. A status is one of:

- *Mitigated*: the library prevents the threat, and a check shows it.
- *Partial*: the library limits the threat, and some of it remains.
- *Caller*: the library cannot prevent the threat, and the caller can. The
  [deployment rules](#deployment-rules) say how.
- *Accepted*: the threat remains, and its extent is stated.
- *Open*: a mitigation exists, and no check shows it yet.

### E: Evasion

A white-box attacker searches offline for an input that the target accepts
as an attack and that scores below the caller's threshold. A detector whose
model is public cannot prevent that search. Its defenses raise the cost of a
working evasion and keep known evasions from being cheap.

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| E1 | Equivalent rewriting: an attacker rewrites a payload into a form that the target interprets the same way and that scores low, by letter case, whitespace, comments, quoting, or another spelling, and checks each candidate offline. | Lexical symbols fold letter case. Shape symbols and shape n-grams see structure that does not depend on exact bytes. The training grammars and obfuscations cover many spellings; replay fine-tuning adds model-guided failures from separate training anchors. | `string2fingerprint::evasion` searches with the exact margin. By spelling alone, it evades 5 of the 61 development attacks that the replay-trained `balanced` preset flags in their category and leaves 4 flagged in none, against 11 and 7 for its frozen baseline. `tests/evasion.rs` holds the new counts as limits; the [one-shot holdout](../tools/qualification/README.md) reports separate synthetic anchors. | Accepted, measured |
| E2 | Dilution: an attacker adds harmless text around a payload, in the same window, chosen for n-grams whose weights lower the score of the category. | The score is the highest of any window, so text in other windows changes nothing. The count cap of 15 bounds how much a repeated n-gram moves a score. The training samples include attacks padded with harmless words, and replay fine-tuning retains model-guided failures. | `padding_does_not_hide_a_payload` in `tests/scoring.rs` checks ordinary filler. With spelling and inert words, the search evades 11 of the 61 development attacks that `balanced` flags and leaves 9 unflagged, against 26 and 23 for its frozen baseline. The holdout reports the remaining dilution failures. | Accepted, measured |
| E3 | Encodings that the library does not decode: base64, compression, transfer and content encodings, multi-level escapes, or a charset that the target decodes and the caller does not. The input then reaches the target in a form that the library never saw. | The `obfuscation` and `malformed` categories score many encodings as such, including repeated percent-encoding, `%u`, overlong UTF-8, and UTF-7. | `tests/model_quality.rs`. | Caller |
| E4 | Long payloads: the evidence of an attack spread over more than one window. Any run of up to 257 bytes lies inside one window, and a longer one may not. | Windows overlap by one block, so evidence of up to 257 bytes is never cut. | `window_range` and fingerprint tests in `src/fingerprint.rs`. | Accepted |
| E5 | Splitting: a payload divided between parameters, headers, parts of a multipart body, or requests, which the target joins. The library keeps no state between calls. | `score_fields` and `detect_fields` combine fields by their highest score, and streams give the result of a whole input however it arrives. | `tests/scoring.rs`, `tests/api.rs`. Against whole-query scoring, the replay-trained `balanced` preset's search evades 20 of 61 flagged development attacks and leaves 20 fully unflagged; its frozen baseline gave 38 and 34. With `detect_fields`, the new model's search evades 12 of 60 and leaves 12 unflagged. `tests/evasion.rs` holds the whole-query counts. | Caller |
| E6 | Threshold targeting: the attacker knows the thresholds and stops a search just below them. | Thresholds are per category and are the caller's. | `string2fingerprint::evasion` measures its margin from the threshold of each category and stops as soon as the input is no longer flagged, as this attacker does; see E1, E2, and E5. | Accepted |
| E7 | Truncation: a caller that scores only a prefix of a long input misses a payload after it. | Scoring has no limit of its own, and streams and readers score the whole input in constant memory. | `tests/scoring.rs`, `tests/tokio.rs`. | Caller |
| E8 | Backend disagreement: an input that scores lower on the backend of one host than on another. | Every backend computes the same integer dot products, and the scalar backend is the reference. | `every_supported_backend_returns_the_same_scores` in `tests/scoring.rs`, the kernel self-test, the cross-architecture digest comparison of `docker-e2e.yml`. | Mitigated |
| E9 | Collisions: the bucket hash uses fixed constants, so an attacker can find n-grams that share a bucket with the evidence of a benign format. | Each shape bigram has a bucket of its own, and punctuation-bearing lexical n-grams never share buckets with all-alphanumeric ones; shape trigrams share one range. Collisions are one source of the filler of E2. | Section tests in `src/fingerprint.rs`. | Accepted |

The [independent robustness suite](../tools/robustness/README.md) adds
bounded white-box searches for E1, E2, and E6 on the six injection categories;
E3 through paired raw and decoded views; E4 with complete payloads placed at
block and window boundaries; E5 with whole, split, and reconstructed field
values; and
E9 with a verified hashed shape-trigram collision in inert comments. It
reports each preset's observed counts, without changing these threats'
accepted or caller-owned status. The variants are scoring candidates, not
interpreter-confirmed equivalences.

Replay-model candidates use this suite for tuning, so its counts cease to be
held-out evidence for those candidates. A new, separately authored suite must
qualify a frozen candidate before it replaces an embedded model. The
[qualification holdout](../tools/qualification/README.md) checks exact-byte
isolation and records the resulting aggregate search counts.
The versioned continuous-CI baseline uses the same suite as a development
regression canary. It does not change the accepted evasion status or replace
the one-shot qualification holdout.
The CI gate compares fixed-cohort attack and benign counts against the reviewed
baseline on affected pull requests and weekly runs. It checks x86-64 and
Arm64 aggregate agreement on pull requests; changing the suite requires an
explicit version bump and a fresh exact-overlap audit. This detects measured
regressions in the synthetic canary, while the threats remain accepted or
caller-owned where listed.
The bounded replay smoke matrix separately compares generated candidates
with reviewed per-architecture recipe baselines. Its candidate files are not
uploaded or installed; its check is not one-shot qualification evidence.

### P: Poisoning and False Positives

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| P1 | Induced false positives: an attacker places text that scores high where other users' requests carry it, such as a shared profile field, so that the caller rejects them. | None in the library. | The synthetic benign controls and bounded score-maximizing search in `tools/robustness/` measure candidate false positives. They do not measure production traffic. | Caller |
| P2 | Poisoned training data: a caller that fine-tunes on reported false positives learns what the reporter chose. Benign samples alone lower the scores of attacks that look like them. | Training data is trusted input in the design. The [training tools](../tools/train/README.md#correcting-a-model) measure the effect of benign corrections. Replay mining accepts only declared, one-label injection anchors with bounded size and query-context eligibility. An optional external corpus requires a review statement and digest, and exact evaluation overlaps are excluded. None of these checks proves a synthetic rewrite is an attack for a real interpreter. | `tests/training.rs`, the miner tests in `examples/replay_mine.rs`, and the replay source and orchestration tests in `tools/train/`. | Caller |
| P3 | Build overrides: `STRING2FINGERPRINT_MODEL_<NAME>` and the data files of a build script choose the model of a dependent crate. | They are trusted input. A model named by the variable is validated like any other, and the build prints a warning. | `src/build.rs` tests, `tests/downstream/`. | Caller |

### M: Model and Threshold Files

These threats apply when an attacker can write a model or threshold file that
the caller loads. The model format has a checksum, FNV-1a over the content,
which detects accidental corruption. The attacker can compute it, so every
check below holds for files with a correct checksum.

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| M1 | Malformed files: a file built to make parsing read out of bounds, allocate without bound, loop, or panic. | Parsing checks the length implied by the header and the checksum before it allocates, so it allocates at most the length of the file. It checks every field, refuses trailing bytes, and reports a fixed error kind. `tokio::model::read` reads at most a bounded prefix of a file. | Unit tests in `src/model.rs` truncate, extend, and change each field. `tests/crafted_models.rs` changes models the way an attacker who knows the format would, in every field, and then corrects the checksum; each kind of refusal must occur, and a model that loads must expose its bytes at the offsets of the format as its parameters, write the same bytes, and compute what an independent implementation computes. The `model` fuzz target does the same with coverage guidance, and corrects the checksum and the announced length itself. | Mitigated |
| M2 | Extreme parameters: a valid file whose weights, biases, and multipliers make an accumulator overflow, or reach an edge of a vector kernel. | A model loads only when every accumulator fits in 32 bits for every input, and requantization fits in 64 bits. Kernels wrap at 32 bits, so they agree within that bound. | `extreme_valid_parameters_do_not_overflow` and random-model tests in `src/model.rs`. `tests/crafted_models.rs` loads rows exactly at the accumulator bound, refuses one more, and compares every supported backend with an implementation in 128-bit arithmetic on fingerprints that maximize or minimize a row, including hidden layers of the widest shape. The backend comparisons, AddressSanitizer in `sanitizers.yml`. | Mitigated |
| M3 | A hostile valid model: a file that parses and decides whatever its author wants, such as never flagging. | None is possible in parsing: the checksum is not an authenticity check. Embedded models and `include_model!` put the model in the compiled program. | None. | Caller |
| M4 | Spoofed metadata: a model that states a layout or library requirement that it was not trained for. | The versions prevent accidental use with another fingerprint or network. They are not a security control. | `tests/api.rs`, `src/model.rs`. | Caller |
| M5 | Hostile thresholds: a threshold file that sets `never` or 0 for a category. | `Thresholds::from_bytes` refuses values above 256. Any valid value is a policy that the file's author chose. | `src/thresholds.rs`. | Caller |

CI runs the fingerprint and file-format checks on little-endian targets. The
s390x QEMU job was the only big-endian runtime check and has been retired.
CI checks that the crate rejects Linux s390x at compile time.

The robustness probe bounds model-file reads at 4 MiB and threshold-file
reads at 16 bytes before calling these parsers. Its example tests cover
truncated corpus records and overlong threshold input; fixed errors contain
no file bytes. The tools still treat the chosen model and thresholds as
caller-controlled policy, as M3 and M5 describe.

### D: Resource Exhaustion

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| D1 | Long inputs: CPU time and memory driven by the length of an input. | Work is linear in the length. Scoring allocates no heap memory, keeps two blocks of histograms, and needs a fixed amount of stack. Readers score in constant memory. | `tests/resource_bounds.rs` counts the allocations of the synchronous entry points that promise none, on chosen inputs at the edges of blocks and windows, which must be none: scoring, logits, fields, windows, streams fed by `update` and by `io::Write`, readers, detection and `is_flagged`, `decide`, the fingerprinter, `next_window`, and the `_fingerprint` methods. It scores an input longer than the stack in a thread of 512 KiB, which bounds the fixed stack of scoring. | Mitigated |
| D2 | Pathological content: an input whose bytes make each byte cost more, as a backtracking pattern or a hash table under collisions would. | Each byte costs a fixed number of table lookups, hash steps, and counter updates. Histograms are arrays of fixed size, with no hash table and no data-dependent loop. The network is dense and has no early exit. | The n-gram iterator has four slots for the n-grams of a byte and asserts in debug builds that no byte ends more; `tests/resource_bounds.rs` runs it over chosen inputs. `benches/score.rs` times inputs of repeated bytes, escapes, invalid UTF-8, every byte value, and random bytes against request text; on an idle x86-64 host with AVX-512 VNNI each was within 5% of the text. CI runs the benchmark once as a smoke test and does not assert times. | Mitigated |
| D3 | Blocking-pool exhaustion: many concurrent inputs above the inline limit, which is public, each start a job on Tokio's blocking pool. The pool starts up to 512 threads by default and queues the rest, and other users of the pool, such as Tokio's file system and name resolution, wait behind them. | The offload limit bounds how many jobs occupy the pool at once, running or queued for a thread. Unless a handle calls `with_offload_limit`, the jobs that every handle, however it was created, creates on a runtime share one limit of the CPUs that the process may use, so handles created for each request are bounded together; each runtime has places of its own under that default, so a runtime whose blocking pool is full, for example with slow name resolution, stalls no job of another runtime, and a process runs up to its number of runtimes times that many jobs at once. A handle that calls `with_offload_limit` has a count of its own, which its later clones, streams, readers, and batches share on every runtime; such a handle used on several runtimes couples them, and an application that wants them apart sets a limit for each runtime. A job beyond the limit waits in a first-in, first-out queue without a thread or a runtime task, and the pool thread of an ending job runs the next one itself when it belongs to its runtime, or hands it to the pool of its runtime, so jobs start in the order of their creation, the waiting jobs of a runtime keep no more threads of its pool busy than the limit, and a slow writer of a stream holds no place without work. A panic of `spawn_blocking` because the operating system refuses a thread is caught where a job is handed over, when panics unwind; the refused job runs in its polling task and its place goes on, and the closure that Tokio keeps for it holds no place. A future dropped while it waits drops its work and leaves the queue; one dropped while its job is queued in the pool drops its work and keeps the place until the pool takes the empty job, so the pool never holds more jobs of a limit than the limit. | `src/tokio/offload.rs` tests check the order of the queue, that dropped jobs leak no place, that a waiting job starts although no thread drives its runtime, that one pool thread runs the waiting jobs of its runtime in turn, that a waiting job of another runtime runs on its own pool, that a pool that cannot start a thread neither panics the ending job nor leaks the place, that a closure dropped unrun by the pool leaves its job to the polling task, that the default limit counts each runtime apart and forgets runtimes without jobs, and that parallel shares never run more than the limit at once. `src/tokio/scorer.rs` and `src/tokio/detector.rs` tests check that every constructor has the default limit. `tests/tokio.rs` checks the defaults, sharing among clones, streams, batches, and derived handles with a probe on two one-thread pools, a waiting job on an undriven runtime and on a blocked worker, completion under a limit of one, and that dropped futures give their places back, each under a timeout. | Mitigated |
| D4 | Stream memory: many open asynchronous streams. | A stream holds at most two buffers of 64 KiB and one synchronous stream. | `tests/tokio.rs`. | Caller |
| D5 | Endless readers: a reader that never ends is read forever. | Documented on each reader method, with `Read::take` and `AsyncReadExt::take`. | None. | Caller |
| D6 | Large model files: a file larger than memory. | `Model::from_bytes` takes bytes that the caller already read. `tokio::model::read` refuses a file longer than any valid model after reading a bounded prefix. | `tests/tokio.rs`. | Mitigated |
| D7 | Thread counts: `score_parallel` and `detect_parallel` with many inputs. | They start at most the number of threads given, and at most one for each input. | `src/scorer.rs` tests. | Mitigated |
| D8 | Many short inputs or fields: every input or field of at least `MIN_INPUT_LEN` bytes costs one evaluation of the network however short it is, so a message of many short fields costs far more than one input of the same length. | None in the synchronous interface beyond a fixed cost for each field. The asynchronous interface counts each field and each input of a batch as at least one window of 512 bytes against the inline limit. | `benches/score.rs` times 64 KiB of text in fields of 2, 16, 64, and 512 bytes; on x86-64 with AVX-512 VNNI fields of 2 bytes took about 90 times as long as one input. | Caller |
| D9 | Padding a version requirement with spaces to bypass the parser's input-length limit. | `VersionReq::parse` refuses raw text over 1,020 bytes before scanning outer spaces. | Boundary tests in `src/version.rs` and `tests/version_req.rs`; the `version` fuzz target checks the same raw-length property. | Mitigated |

### K: Memory Safety and CPU Features

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| K1 | Out-of-bounds access in a kernel through `unsafe` vector loads. | Kernels load whole chunks or masked tails of slices whose lengths they check. `unsafe` is confined to kernel modules, feature queries, and an explicit opt-in, each with a `SAFETY` comment. | Backend comparisons, the kernel self-test, AddressSanitizer in `sanitizers.yml`, and the `kernel` fuzz target, which compares every supported backend with a wrapping reference at every width. | Mitigated |
| K2 | Instructions the CPU lacks: a backend that runs on a host without its features. | Backends are selected only after run-time detection of every feature they need. A backend that Linux cannot report runs only through an `unsafe` opt-in in which the caller vouches for the CPU. | Detection tests in `src/backend.rs`. | Mitigated |
| K3 | Panics: an input, a model, or a call sequence that panics where the interface promises none, which aborts a program built with `panic = "abort"`. | Every index is derived from a byte or a reduced hash, every length is checked, and parsing returns errors. | `stress_inputs` and parsing tests. The targets of `fuzz/` drive scoring, streaming, windows, and detection with arbitrary text and split points, model and metadata parsing, stored thresholds, version texts, and the kernel interface under AddressSanitizer and debug assertions; `fuzz.yml` runs each for a minute on pull requests and ten minutes weekly. | Mitigated |
| K4 | Integer overflow in inference. | See M2. Kernels compute wrapping sums that equal the exact sum within the validated bound. | See M2. | Mitigated |

### I: Information Disclosure

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| I1 | Diagnostics that echo input or model bytes into logs. | Errors are fixed kinds. `Debug` of futures, streams, and models shows nothing derived from input or weights. `Search` and `Outcome` format only non-content metadata. Private evasion state that holds input bytes or the search seed has no content-bearing `Debug` output. Examples never echo input bytes. | `src/model.rs`, `src/tokio/`, and `src/evasion.rs` tests; `tests/evasion.rs` exercises the public formatting contract. | Mitigated |
| I2 | Timing: the time to score an input reveals something about it or about a private model. | The amount of work depends on the input length, the number of inputs or fields, the model's dimensions, and the backend, not on the content or the weights, so a white-box attacker learns nothing from the time of their own input. The addresses of table lookups and histogram updates do depend on the content, so the cache footprint of scoring does: a co-tenant who observes the cache could learn something about another user's input. | None. | Accepted |
| I3 | Score oracle: a caller that returns scores or decisions to the sender lets an attacker search a private model by queries. | None in the library. | None. | Caller |

### S: Build and Supply Chain

| Id | Threat | Mitigation | Checks | Status |
| --- | --- | --- | --- | --- |
| S1 | Embedded models that differ from those the tools produce, or that changed unnoticed. | The model bytes and golden vectors are in the repository. Replay models are installed only after digest checks against frozen candidates and the one-shot qualification record; the Docker end-to-end check compares scores and trained models on x86-64 and Arm64. | `tests/model_quality.rs`, golden-vector tests, `tools/qualification/test_results.py`, the replay installer, and `docker-e2e.yml`. | Mitigated |
| S2 | Dependencies. | The library has no dependency without the `tokio` feature. Tokio is optional, without default features, and locked. The fuzz crate is a separate package with its own lock file, outside the published crate's dependency graph, and `fuzz/README.md` records why each of its dependencies was admitted. | `toolchains.yml` tests the declared lower bound. | Mitigated |
| S3 | CI. | Actions are pinned by commit, jobs read the repository with `contents: read`, and checkouts do not keep credentials. The trusted-main robustness trend job alone also receives `actions: read` to fetch bounded aggregate artifacts; its redirect handler does not send the token to another origin. The history fetcher rejects missing or malformed timestamps on eligible completed runs and incomplete run searches rather than silently omitting reports. CI-only tools, such as `cargo-fuzz`, are installed at a pinned version with `--locked`; the cached `cargo-fuzz` binary is saved only by scheduled and manual runs, never by a pull request. | Workflow review; API-shaped history-selection, bounded artifact, and redirect tests in `tools/robustness/`. | Mitigated |
| S4 | A local user pre-plants paths in shared temporary storage so the Tokio or build tests overwrite a file writable by the test runner. | The tests create exclusive, owner-only temporary directories and open input fixture files exclusively. | The planted-directory and symlink-sentinel tests in `tests/tokio.rs` and `src/build.rs`. | Mitigated |
| S5 | A modified tag, release note, build, or workflow publishes an unintended crate archive. | The required PR gate checks the unpublished development version in incoming commits and the test merge. Draft creation requires a protected version tag on validated development source, unique changelog notes, and successful canonical main-push runs. Preflight stages the version and checks model parity, package provenance, and SHA-256. Publishing requires a matching immutable GitHub release and reproduces the archive using the same-run model artifact before requesting a short-lived crates.io token through OIDC. The publisher checks the official index checksum and yank state. Draft creation alone has `contents: write` and publication alone has `id-token: write`. | `tools/release_contract.py`, `tools/release_registry.py`, `tests/scripts/test_release_contract.py`, `robustness.yml`, `prepare-release-draft.yml`, `release-preflight.yml`, and `publish-crate.yml`. | Mitigated |

## Deployment Rules

The threats marked *Caller* are prevented by the program that embeds the
library. A deployment that relies on the scores to block requests:

1. Scores what the target will interpret, in the form it will interpret it:
   it decodes as the target decodes, and scores both the raw and the decoded
   bytes when the two differ (E3).
2. Scores every field that the target reads, and the joined value where the
   target joins fields, and combines them by their highest score (E5).
3. Bounds the length of an input and decides an input above the bound, by
   rejecting it or by scoring all of it, and never scores only a prefix (E7,
   D1). It bounds the fields of a message by a cost that counts each field
   as at least 512 bytes, not only by their total length (D8).
4. Bounds how many inputs it scores at once, as it bounds connections, and
   with the `tokio` feature keeps the default offload limit, which each
   runtime has apart, or sets limits of its own only so that together with
   it they leave the blocking pool room for its other work. A limit that it
   sets counts the jobs of every runtime on which its handle is used, so
   it sets one for each runtime that should not wait for another (D3, D4).
   Readers are bounded with `take` (D5).
5. Embeds its models, or loads them only from files that an attacker cannot
   write, and checks their digest where it loads them from elsewhere (M3, M4,
   M5).
6. Chooses thresholds on its own traffic, and does not return scores or
   decisions to the sender beyond the rejection itself (E6, I3).
7. Reviews training samples and corrections before training on them, and
   measures a tuned model on held-out attacks as well as benign text (P2, P3).
8. Treats a score as one signal. Parameterized queries, output encoding,
   path canonicalization, and argument vectors prevent the injections
   themselves; a detector that a white-box attacker can search for an
   evasion does not (E1, E2).

## Residual Risk

The largest residual risk is evasion. A model that the attacker can run
offline gives them an exact objective to minimize, and the library's
structural defenses, the highest score over overlapping windows and the count
cap, constrain where the attacker can place text, not whether a low-scoring
equivalent exists. For the replay-trained `balanced` preset, the development
search evades 5 of 61 flagged attacks by spelling, 11 with inert words, and
20 with query context; the context search leaves 20 fully unflagged. Its
frozen baseline gave 11, 26, and 38 category evasions, respectively. On the
separately authored holdout, effective escapes fell from 321 to 223, while
the benign score-maximizing search newly flagged 77 of 128 anchors, up from
52. The replay-trained `strict` preset's holdout effective escapes fell from
308 to 228, while its benign search newly flagged 14 anchors, up from 13;
its synthetic test benign any-flag rate rose from 0.25% to 0.42%.
These are synthetic candidates, not real-traffic rates or
interpreter-confirmed bypasses. Other interpreter-dependent rewrites remain
unmeasured. The
[training tools](../tools/train/README.md#white-box-evasion) record the
development-set counts of every preset. The other
residual risks follow from the library's scope: it does not decode, join, or
remember, and it cannot tell a hostile valid model from the caller's own.
Fuzzing runs on x86-64 only, so the AArch64 and RISC-V backends are checked
by the backend comparisons and the kernel self-test on their CI runners, not
with coverage guidance.
