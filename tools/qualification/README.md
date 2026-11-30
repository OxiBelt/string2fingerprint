# Replay Qualification Holdout

This suite was authored after the signed candidate-digest freeze in
`candidates.json`. It uses new synthetic attack and benign anchors, with
encoded, boundary, field, collision, and neutral-context variants. Its labels
describe candidate patterns; they do not prove equivalence in a real
interpreter or measure production traffic.

The fixed cohort uses seed 271. The `2026-W49` cohort reuses the authored
attack anchors with independently selected benign contexts. The promotion
gate counts only the fixed cohort, so repeated attack anchors do not enlarge
its denominator. Both cohorts remain in the aggregate report.

Run from the repository root after building `robustness_probe` with the
`evasion` feature. `WORK` is outside the checkout and holds the replay build
whose model digests match `candidates.json`:

```sh
python3 -B tools/qualification/overlap.py \
  --replay-work "$WORK" --out "$WORK/qualification-audit"

python3 -B tools/qualification/qualify.py \
  --replay-work "$WORK" --probe target/release/examples/robustness_probe \
  --candidate default="$DEFAULT_MODEL" \
  --candidate compact="$COMPACT_MODEL" \
  --candidate strict="$STRICT_MODEL" \
  --out "$WORK/qualification"
```

The audit scans the current full train, validation, and test splits, the
development fixtures, the earlier robustness suite, selected replay source
batches, retained clean data, and every saved replay buffer. It reports exact
matches by source and index without writing sample bytes. Zero matches are
required before scoring the frozen candidates. Exact separation cannot prove
semantic independence from generated training data.

For each eligible preset, an effective escape is an initial miss in its
attack category or a previously flagged anchor left fully unflagged after a
bounded search. The candidate must reduce the total over spelling, inert
words, and query context by at least 10% relative to its frozen baseline,
with no mode worse. The synthetic test benign-rate and per-category recall
guardrails are checked before this one-shot holdout. `large` remains deferred
because its synthetic test benign rate exceeded the agreed limit.

The command writes `qualification.json`, `overlap.json`, and aggregate
per-model reports. A failed preset may remain draft while qualified presets
advance. If a candidate is changed after this suite is viewed, prepare a
new independently authored holdout version before claiming a fresh test.
