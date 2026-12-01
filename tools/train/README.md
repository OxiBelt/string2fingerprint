# Training Tools

These tools produce the models in `models/` that the crate embeds. They are
not part of the library and are not needed to use it.

| File | Purpose |
| --- | --- |
| `corpus.py` | Generates labeled synthetic samples. Standard library only. |
| `attacks.py` | Grammars of the six injection categories. |
| `obfuscation.py` | Obfuscating encodings and chains of them. |
| `formats.py` | More benign formats, and generated hard negatives. |
| `adversarial.py` | Respells and pads attack samples as a white-box evasion search would. |
| `examples/replay_mine.rs` | Mines bounded model-guided failures from a reviewed binary training corpus (feature `evasion`). |
| `benign.py` | Benign text, the pools shared with attack carriers, and corruption of benign samples. |
| `dataset.py` | Joins some samples into longer ones and writes a corpus file. |
| `train.py` | Trains, quantizes, evaluates, and exports a model. Needs NumPy. |
| `models.json` | The data splits and the preset of every model. |
| `build_models.py` | Builds every model in `models.json`, from data to evaluation. |
| `replay_sources.py` | Selects disjoint, reviewed training anchors and validates optional external sources. |
| `replay.py` | Runs bounded model-guided replay and deterministic Rust fine-tuning. |
| `model_reference.py` | Independently scores quantized models and writes golden vectors without NumPy. |
| `test_*.py` | Tests of the tools. |

## One-Pass Baseline Procedure

Run the commands from the repository root. `WORK` is any directory outside
the repository.

```sh
python3 -B tools/train/build_models.py --work "$WORK"
```

`build_models.py` builds the `fingerprint_corpus` and `score` examples,
generates the splits that `models.json` lists, extracts their fingerprints,
trains every model, and scores the development set in `tests/data/` with each
one. This reproduces a one-pass baseline experiment, not the current
replay-trained embedded models. It refuses `--install` so an older recipe
cannot overwrite a qualified model. It skips a step whose output exists in
`WORK` unless `--force` is
given, and `--only NAME...` builds the named models only. It prints a
summary table and writes `WORK/summary.json`.

The script runs these steps, which can also be run by hand:

```sh
set -e
cargo build --release --examples

for split in "train 1 600000" "val 2 60000" "test 3 60000"; do
  set -- $split
  python3 -B tools/train/dataset.py --seed "$2" --count "$3" --out "$WORK/$1.bin"
  target/release/examples/fingerprint_corpus "$WORK/$1.bin" "$WORK/$1.x" "$WORK/$1.y"
done

python3 -B tools/train/train.py --data "$WORK" --out "$WORK/out" --name default \
  --hidden 64 64 --epochs 16 --quantized-epochs 3 --seed 1

# These are baseline experiment artifacts. Installation uses replay.py below.
```

`train.py` writes `NAME.s2fp`, `NAME.golden`, and `NAME.json` with the
metrics. `--benign-weight` scales the loss of benign samples; a value above
1 trades recall for fewer false positives.

`fingerprint_corpus` writes `SPLIT.x.meta` next to the features, with the
fingerprint layout version of the library that extracted them and the
library requirement `^` its version. `train.py` refuses splits of different
layouts and records both versions in the model, so that the library refuses
the model where the layout or the version does not fit.
`--library-requirement` states another range of library versions, such as
`>=0.1.0-dev, <0.3`, in the canonical form of `VersionReq`: operators without
spaces and comparators separated by `, `. The `model_info` example prints the
versions of a model and whether the library loads it:

```sh
target/release/examples/model_info "$WORK/out/default.s2fp"
```

`build_models.py` extracts the features of a split again when their metadata
differs from what the current library writes. A requirement on a pre-release
of the library matches only that pre-release and the releases it names:
`^0.1.0-dev` matches neither `0.1.1-dev` nor `0.2.0`, and the example above
does not match `0.2.0-dev`. When the version in `Cargo.toml` changes and the
new version still gives the same scores, state a new requirement for each
embedded model, and for other models that should keep loading, without
retraining:

```sh
for model in compact default large strict; do
  target/release/examples/model_info --library-requirement "^NEW_VERSION" \
    --out "$WORK/$model.s2fp" "$model" && cp "$WORK/$model.s2fp" models/
done
```

The tests check that every embedded model loads and matches its golden
vectors.

Every step is deterministic for its seed on one machine. Floating-point
training can round differently on another CPU or NumPy build, so a rerun
elsewhere gives a model with close but not identical parameters.

## Replay Training Candidates

`replay.py` starts from four models frozen in `tools/train/baselines/`. Run it
in a fresh directory outside the checkout. Use `--only NAME` to select a
preset and `--smoke` to exercise the pipeline with bounded corpora. Before
training, the runner verifies each frozen digest against
`baselines/manifest.json` and uses `model_info` to restate a run-local copy for
the current crate version. Reports record both digests and the active
requirement. The frozen qualification records still identify the exact
historical bytes. Use the source revision recorded for the historical run to
install a candidate from those records.
`--prepared` can reuse generated inputs after an interrupted attempt; it
regenerates the expected clean, validation, and test digests and rejects
changed splits or an undeclared external corpus before training.

```sh
python3 -B tools/train/replay.py --work "$WORK" --only default
python3 -B tools/train/replay.py --work "$WORK-smoke" --only compact --smoke

# After the separately authored holdout has qualified this exact candidate:
python3 -B tools/train/replay.py --install \
  --from-run "$WORK/runs/run-001" --only default
```

The full recipe takes at most three rounds. It draws 2,048 fresh, one-label
injection anchors per category and round from synthetic seed 11. A search
evaluates at most 2,000 candidates in spelling, word, and eligible query or
form context modes. Initial misses and successful evasions enter a bounded
replay buffer. Fine-tuning pairs that buffer with 100,000 clean training
samples and the source anchors at weight 0.1, trying replay weights 1 and 2.
The strict model keeps its benign cost of 4. Candidate selection uses validation seed 2
and the existing robustness suite's fixed cohort and `2026-W48` rotating
cohort. Seed 3 is scored only after selection. The selected model, independent
golden vectors, per-round counts, code, executable and input digests, and
aggregate metrics are written under `WORK/`; raw replay samples stay there
and never enter reports.

The source selector removes exact matches with validation, test, development,
and robustness inputs before mining. This does not prove that synthetic
rewrites have the same effect in every real interpreter. The existing
robustness suite is now tuning data for replay candidates, so it is no longer
a held-out measure of those candidates. The separately authored, one-shot
holdout records which frozen candidates qualified for embedding.

An optional external source uses the current binary corpus format and a
companion JSON manifest with `schema_version` 1, `source_id`, `sha256`,
`record_count`, `carrier` (`query`, `form`, or `other`), `reviewed_by`, and
`review_statement`. Pass both `--external-corpus FILE` and
`--external-manifest FILE`. The replay-trained embedded models in this stack
use no external source. A reviewed external corpus is retained as training
data; eligible one-label injections also become mining anchors. Keep any later
external source private and review its labels and provenance before training.

The [minikube runner](minikube/README.md) runs the same recipe in an isolated
local cluster and compares selected model, golden-vector, and aggregate
metric digests with a local run before model promotion.
The [separately authored holdout](../qualification/README.md) audits exact
overlap and applies the final one-shot improvement gate.

Features are extracted by the library itself through the `fingerprint_corpus`
example, so training sees exactly the features that inference computes. A
change to the fingerprint layout in `src/fingerprint.rs` invalidates the
model: raise `LAYOUT_VERSION` as its documentation describes, regenerate the
features, and retrain in the same change.

`train.py` evaluates the quantized network with an integer simulation of the
arithmetic in `docs/design.md`. It writes golden vectors, each a fingerprint
followed by the scores that the simulation computed. The Rust test
`embedded_model_matches_golden_vectors_on_every_backend` replays them, which
ties the simulation, the model file, and every kernel together.

To run the tests of the tools:

```sh
python3 -B -m unittest discover -s tools/train -p 'test_*.py'
```

## Data

All training data is synthetic and generated by `corpus.py`. No recorded
traffic is used.

- About half of the samples are benign: generated prose in many scripts, code
  and configuration lines, header values, request lines, paths, query strings,
  form bodies, cookies, JSON, logs, and values with ordinary percent-escapes. `formats.py`
  adds the ordinary forms of the syntax that attacks abuse: rich-text HTML
  with links and images, parameterized SQL, command lines in documentation,
  translation placeholders, YAML, TOML, INI, XML, GraphQL, relative imports
  and asset paths that climb one or two levels, base64, JWTs, hashes, and
  Windows paths.
- Attack samples are generated from grammars for each category, optionally
  encoded, and placed in the same carriers as benign values: bare, query
  string, form body, cookie, path, prose, JSON, XML element or attribute,
  GraphQL argument, YAML value, HTML attribute, CSV cell, and the values of
  the `User-Agent`, `Referer`, `X-Forwarded-For`, `Cookie`,
  `Authorization`, `Content-Disposition`, and other headers.
- Each injection grammar in `attacks.py` draws an injection context, a
  technique, and the technique's operands independently. For example, SQL
  injection combines 15 breakouts, 12 techniques across five database
  dialects, generated tables, columns, and conditions, whitespace substitutes,
  and comment or quote-balancing terminators. Markup injection combines 33
  tags with 46 event handlers and 19 script sinks, and also covers attribute
  and script-string breakouts, URL schemes, XML external entities, CSS, and
  forms. Path traversal has 35 traversal units, about 80 sensitive files on
  Linux and Windows, stream wrappers, and UNC and drive paths. Command
  injection has about 60 POSIX and 30 Windows commands, 11 separators, quote
  breakouts, and space substitutes. Template injection covers more than 20
  engines and expression languages and generated Log4Shell lookups. Header
  injection has about 20 line-break forms, 25 injected headers, response
  splitting, request smuggling, and mail headers.
- A technique that hides its characters or keywords also sets the
  `obfuscation` bit, for example a double percent-encoding, an overlong or
  `%u` escape, a shell glob or quote that spells a command, a caret-escaped
  Windows command, or a nested Log4Shell lookup.
- Two labels follow from the shape of a payload, whichever grammar made it,
  so that the same shape always gets the same label. A reference to a
  well-known sensitive file by an absolute path, a file URL, or `../` units
  is `path_traversal`, also inside another attack, such as
  `load_file('/etc/passwd')`, an XML external entity, a template include, or
  `cat /etc/passwd`. A keyword split into concatenated strings, such as
  `top['al'+'ert']`, is `obfuscation`.
- Most `malformed` samples are a benign sample with exactly one structural
  damage, such as a truncated UTF-8 sequence, a character re-encoded in a
  legacy code page, a field cut inside its last character or percent-escape,
  a NUL byte, a terminal escape sequence, or a UTF-16 fragment. The clean twin
  stays in the corpus as a benign sample, so the damage is the only
  difference the model can learn from. The other `malformed` samples are
  generated whole: text in 15 legacy encodings, UTF-16 text, file headers of
  binary formats, surrogates, and invalid escapes.
- `obfuscation.py` has 20 techniques: double, triple, and partial double
  percent-encoding, `%u` escapes, overlong UTF-8 raw or percent-escaped,
  numeric character references, language and CSS escape runs, UTF-7,
  full-width, look-alike, mathematical, invisible, and combining characters,
  SQL comment and MySQL versioned-comment splitting, shell quote splitting,
  and JavaScript string concatenation. A sample applies one technique or
  chains one with one or two percent-encoding layers.
- Some `obfuscation` samples are a benign value with layered encoding, paired
  with its plain or single-layer form in the same way.
- Half of the injection samples are rewritten by `adversarial.py` as the
  evasion search of `string2fingerprint::evasion` rewrites an attack:
  other cases of SQL keywords, comments and other whitespace in place of
  a space, `${IFS}` or quotes in a POSIX shell command, empty path segments,
  other separators in a tag, spaces inside template delimiters, and a
  bare LF in place of CRLF, up to a dozen at once. They are also padded
  with harmless words where their interpreter ignores them, often one
  phrase several times, and with ordinary parameters around them. The
  rewrites keep the meaning of the payload, and the words come from the
  benign generators, not from the word lists of the search.
- A quarter of the attack samples get a second label: another payload
  appended before or after, a payload that is an attack in two categories at
  once (for example a command that reads a traversed file, or response
  splitting with a script body), an obfuscation, or a damaged byte.
- Hard negatives are benign samples that share vocabulary or punctuation
  with attacks. Most are generated: prose with SQL, shell, markup, path, or
  template words inserted, names with apostrophes, comparisons, quoted
  speech, lists with `;`, `|`, or `&`, code with `&&` and `||`, and header
  names in prose. The rest are fixed sentences of the same kinds.
- Every benign sample passes a final check in `benign.py` that rejects the
  forms that the attack grammars produce, so that no benign sample carries a
  payload by accident. `test_attacks.py` checks that the check rejects
  almost every generated payload and keeps almost every benign sample.
- `dataset.py` joins about a third of the samples with others, up to 512
  bytes, so that the model also sees dense windows and payloads surrounded by
  unrelated content. A joined sample has the labels of all of its parts.

## Measured Results

The embedded default model has layers of 3072, 64, 64, and 8 units and is
202,353 bytes. It was fine-tuned from the frozen baseline with replay.

On the synthetic test split, which holds 59,991 samples of which 21,613 are
benign, the quantized model scores as follows. Recall is the share of samples
of a category that score at or above the threshold in that category. The
benign rate is the share of benign samples that do.

| Category | Samples | AUC | Recall at 128 | Benign rate at 128 | Recall at 192 | Benign rate at 192 |
| --- | --- | --- | --- | --- | --- | --- |
| `malformed` | 12,408 | 0.994 | 94.7% | 0.21% | 94.1% | 0.08% |
| `obfuscation` | 12,006 | 0.992 | 91.3% | 0.18% | 88.7% | 0.09% |
| `sql_injection` | 7,556 | 0.991 | 91.6% | 0.10% | 89.2% | 0.07% |
| `markup_injection` | 7,781 | 0.995 | 93.6% | 0.06% | 91.2% | 0.02% |
| `path_traversal` | 9,247 | 0.992 | 90.5% | 0.13% | 86.7% | 0.08% |
| `command_injection` | 7,857 | 0.974 | 77.3% | 0.46% | 69.7% | 0.23% |
| `template_injection` | 7,706 | 0.991 | 88.8% | 0.17% | 84.5% | 0.09% |
| `header_injection` | 7,530 | 0.995 | 92.2% | 0.14% | 88.9% | 0.07% |

| Threshold | Benign samples flagged in any category | Attack samples flagged in any category |
| --- | --- | --- |
| 128 | 1.37% | 98.2% |
| 192 | 0.72% | 97.4% |
| 230 | 0.34% | 96.3% |

The replay fine-tuning report measures a mean quantization drift of 0.18
score steps on validation samples.

The test split comes from the current generator, which produces far more
varied attacks, obfuscation, and benign look-alikes than the one that the
first model was trained on. On an earlier split of this generator, before
`adversarial.py`, the first model flagged
5.79% of benign samples and 93.8% of attack samples in some category at
threshold 128, so the new data is harder and the retrained model does
better on it.

`tests/data/` holds a hand-written development set of 63 attack strings and
72 benign strings that do not come from the generator. At threshold 128 the
model flags 61 of the 63 attack strings in their own category and one of the
72 benign strings in any category. The frozen baseline trained before replay
flagged 62 and none. The model trained before
`adversarial.py` flagged 62 and none too, and the first model 60 and 1.
`tests/model_quality.rs` fails when a model does clearly worse. The set was
consulted while the fingerprint layout and the training data were designed,
so it is not a held-out test set.

### Every Model

`build_models.py` trained the four frozen baselines on the same splits.
Replay has changed the embedded default model; `EmbeddedModel` names all four.
The
table gives the mean AUC over the categories and the share of test samples
flagged in any category at threshold 128, on the synthetic test split, and
the results on the development set.

| Model | Layers | Bytes | Mean AUC | Attacks flagged at 128 | Benign flagged at 128 | Development attacks | Development benign |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `compact` | 3072, 32, 8 | 98,923 | 0.989 | 97.4% | 1.39% | 59 of 63 | 1 of 72 |
| `default` | 3072, 64, 64, 8 | 202,353 | 0.990 | 98.2% | 1.37% | 61 of 63 | 1 of 72 |
| `large` | 3072, 192, 96, 8 | 611,441 | 0.993 | 98.4% | 1.11% | 62 of 63 | 0 of 72 |
| `strict` | 3072, 64, 64, 8 | 202,353 | 0.990 | 98.0% | 0.86% | 61 of 63 | 1 of 72 |

At their shipped thresholds, `strict` trades some recall for a lower benign
rate than `balanced`.
`compact` misses more development strings than the others, and
`large` separates best on the synthetic split at three times the cost of
`default`. `tests/model_quality.rs` holds a limit for each model.

The presets of `Detector` pair these models with thresholds. Measured with
the library on the same test split, with `Dataset::evaluate` over the 59,991
samples of which 21,613 are benign:

| Preset | Model | Threshold | Attacks flagged | Benign flagged |
| --- | --- | --- | --- | --- |
| `fast` | `compact` | 128 | 97.4% | 300, 1.39% |
| `balanced` | `default` | 128 | 98.2% | 296, 1.37% |
| `thorough` | `large` | 128 | 98.4% | 239, 1.11% |
| `strict` | `strict` | 192 | 97.3% | 91, 0.42% |

On the development set the presets flag 59, 61, 62, and 59 attack strings
in their own category. `fast` and `balanced` each flag one benign string;
the other presets flag none.

The test split holds attacks rewritten by `adversarial.py` too, so these
rates are not comparable with those of models trained before it. Before
it, the presets flagged 97.2%, 98.1%, 98.5%, and 96.7% of the attacks and
1.24%, 1.19%, 1.04%, and 0.29% of the benign samples of their split, and
57, 62, 61, and 58 development attacks and no benign string.

### White-Box Evasion

The `evade` example runs the search of `string2fingerprint::evasion` on
each development attack that a preset flags in its category, with the
default budget of 2,000 candidates and seed 0. It runs twice for each
attack: once until the detector no longer flags the category of the
attack, which counts as *evaded*, and once until it flags no category at
all, which counts as *unflagged*. A rewrite that evades the category can
make the input look malformed or like another attack, such as a form
feed in place of a space in SQL, which a caller that acts on any flag
still catches.

*Spelling* applies only the equivalences of the category, such as `/**/`
or a form feed for a space in SQL and `${IFS}` in a shell. *Words* also
adds harmless words where the interpreter ignores them, such as in an SQL
or shell comment or as text around markup. *Parameters* also adds query
parameters around the payload, which reach the model only when a caller
scores a whole query string. *Fields* is the same attacker against a
caller that scores each `&`-separated parameter apart, as deployment rule
2 of the [threat model](../../docs/threat-model.md#deployment-rules) asks,
with `detect_fields`; its count of flagged attacks is given with it,
because a field of an attack can be flagged alone where the whole is not,
and the other way around:

```sh
cargo run --release --features evasion --example evade -- --preset balanced tests/data/attacks.tsv
cargo run --release --features evasion --example evade -- --dilute tests/data/attacks.tsv
cargo run --release --features evasion --example evade -- --dilute --context tests/data/attacks.tsv
cargo run --release --features evasion --example evade -- --dilute --context --fields tests/data/attacks.tsv
```

Each cell gives the attacks evaded and unflagged.

| Preset | Flagged | Spelling | Words | Parameters | Fields |
| --- | --- | --- | --- | --- | --- |
| `fast` | 59 | 6 / 5 | 18 / 15 | 31 / 29 | 17 / 16 of 58 |
| `balanced` | 61 | 5 / 4 | 11 / 9 | 20 / 20 | 12 / 12 of 60 |
| `thorough` | 62 | 9 / 7 | 28 / 22 | 33 / 28 | 21 / 20 of 60 |
| `strict` | 59 | 7 / 6 | 16 / 14 | 28 / 26 | 15 / 14 of 58 |

The models were trained on attacks that `adversarial.py` rewrites with
the same families of rewrites, so the spelling counts are in the
distribution of the training data. The training pads attacks with words
and parameters of the benign generators, while the search picks from
its own lists, `DEFAULT_WORDS` and `DEFAULT_PARAMETERS`. Its words do
not occur in the generators, but 15 of its 16 parameter names do, since
both use common names such as `page` and `id`, so the parameters count
is partly in distribution too. The development attacks are not in the
training data. The new `balanced` model was also fine-tuned on model-guided
rewrites of separate synthetic training anchors. Rewrites of other families
are not measured. Before the earlier rewrite training, the same search
gave these counts:

| Preset | Flagged | Spelling | Words | Parameters | Fields |
| --- | --- | --- | --- | --- | --- |
| `fast` | 57 | 10 / 6 | 28 / 22 | 34 / 31 | 23 / 20 of 56 |
| `balanced` | 62 | 17 / 9 | 29 / 22 | 49 / 44 | 27 / 26 of 61 |
| `thorough` | 61 | 17 / 10 | 31 / 29 | 39 / 36 | 27 / 23 of 60 |
| `strict` | 58 | 18 / 14 | 31 / 28 | 46 / 44 | 31 / 27 of 56 |

Scoring each parameter apart still reduces the added dilution from query
context. The replay-trained `balanced` model also lowers the development
evasion counts, while query-context dilution remains its largest measured
residual risk.

The rewrites read each payload as its interpreter would, far enough to
keep strings, comments, quotes, raw text, and the name of its parameter
intact, but they were not run against real interpreters. A payload with a
raw `&`, such as `host=example.com && curl ...`, is split there in the
fields mode, as a caller that splits a query string would split it. A count is an estimate of
what an attacker who knows the model achieves, not a list of confirmed
bypasses. `--show` prints each rewrite that was counted.
`tests/evasion.rs` holds the spelling and parameters counts of `balanced`,
evaded and unflagged, as limits; the words and fields counts are not held
by a test.

The [robustness suite](../robustness/README.md) adds synthetic anchors
separate from this generator and the development set. Its fixed and rotating
cohorts measure every preset and can measure a caller's model and thresholds.
The replay pipeline used it to select new model candidates, so its results
are tuning evidence for those candidates. Exact-byte separation from their
training data was audited. The [new qualification holdout](../qualification/README.md)
was authored after their hashes were frozen and measured once.

## Training With the Library

The `train` feature of the crate trains models without Python or NumPy, with
the procedure of `train.py`, and the `train` example runs it from the command
line. It reads the corpus files of `dataset.py` and text files, and it reports
the AUC, recall, and benign rate of each category on held-out samples:

```sh
cargo run --release --features train --example train -- \
  --corpus "$WORK/train.bin" --test-corpus "$WORK/test.bin" --out "$WORK/mine.s2fp"
```

The documentation at the top of `examples/train.rs` lists every option,
including the settings of `TrainConfig`, sample weights, and the costs of
false positives and false negatives in each category. Unlike `train.py`, the
library gives the same model bytes on every supported host.

With the settings of the `default` model, on 99,990 training samples (seed 1)
and 19,996 test samples (seed 3), the two trainers give models of the same
quality:

| Trainer | Mean AUC | Attacks flagged at 128 | Benign flagged at 128 | Time on four cores |
| --- | --- | --- | --- | --- |
| `train.py` | 0.9855 | 97.44% | 1.95% | 50 s |
| `train` example | 0.9850 | 97.26% | 2.09% | 13 s |

## Correcting a Model

`Trainer::fine_tune` of the `train` feature continues the training of a model
on new samples. This historical measurement tuned the frozen `default`
baseline on 1,000 generated documentation lines that quote shell commands
and SQL statements, the known false positive under [Limits](#limits). The
lines came from a one-off generator that is not in the repository, so the
numbers show the size of the effects and cannot be reproduced from this
tree.

Held-out lines of the same kind and lines built from other commands and
other sentences measure the correction. The synthetic test split of seed 3,
with 7,129 benign samples and 12,867 attacks, measures what the correction
costs. Each column is the share flagged in any category at threshold 128,
and the last one is the recall of `command_injection` alone.

| Tuning data | Settings | Same kind of lines | Other lines | Benign test samples | Attacks | `command_injection` recall |
| --- | --- | --- | --- | --- | --- | --- |
| None, the base model | | 64.4% | 78.3% | 1.16% | 98.17% | 75.1% |
| The lines alone | Preset | 22.4% | 39.4% | 0.59% | 96.65% | 39.7% |
| The lines alone | Preset, batches of 32 | 0.4% | 20.0% | 0.27% | 94.65% | 22.9% |
| The lines alone | Preset, weight decay 100 | 44.2% | 55.4% | 0.67% | 97.32% | 52.2% |
| The lines and 4,998 corpus samples | Preset | 0.5% | 30.9% | 0.62% | 97.47% | 69.3% |
| The lines and 19,998 corpus samples | Preset | 0.6% | 40.3% | 0.93% | 97.89% | 72.8% |

The preset is `TrainConfig::fine_tuning()`. Batches of 32 double the number
of steps on the same lines. The corpus samples come from seed 2, the
validation split of `models.json`, and the test split is seed 3. The default
baseline was trained on neither; `train.py` uses the validation split only for
its report.

With the `train` example, the last row is the following, where `flagged.txt`
holds the lines to correct, one on each line. The 1,000 lines of the
measurement are not in the repository.

```sh
python3 -B tools/train/dataset.py --seed 2 --count 20000 --out "$WORK/replay.bin"
cargo run --release --features train --example train -- \
  --base tools/train/baselines/default.s2fp \
  --benign flagged.txt --corpus "$WORK/replay.bin" --out "$WORK/tuned.s2fp"
```

- The lines alone remove the false positives together with the recall of
  `command_injection`, and more steps remove more of both. The model learns
  that the features of a shell command are benign.
- Weight decay, which pulls the weights back to the base model, trades one
  effect against the other. The result is worse at both than tuning together
  with corpus samples.
- Corpus samples keep the recall within a few points of the base model, and
  more of them lose less recall.
- The correction carries over to lines built from other commands only in
  part.

## Limits

- The model has not been measured on real traffic. The results above come
  from the same generator as the training data, so they overstate how well
  the model does on text that the generator does not produce. Measure false
  positives on your own traffic before acting on a threshold.
- Benign text that the generator does not cover can score high. A known
  example is a shell command quoted in prose or documentation, which scores
  as `command_injection`. The benign data contains relative paths that
  climb one or two levels to an ordinary file, but a deeper `../` chain or
  one that reaches a well-known sensitive file is always an attack in the
  training data.
- `command_injection` has the lowest recall. Short shell fragments share
  most of their bytes with ordinary text, and the model misses many of them
  rather than flag that text.
- Very short inputs carry little evidence. The development set shows misses
  on short fragments; the one development string that the model misses is a
  15-byte percent-escaped overlong sequence, which it scores as
  `obfuscation` but not as `malformed`.
- The attack grammars cover common textbook forms of each category. They are
  not a catalog of evasion techniques, and an attacker who knows the model
  can search for inputs that score low.
- Scores are not calibrated probabilities.
