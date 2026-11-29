"""A bounded, deterministic false-positive probe for inert prose examples.

Every input to this module is a complete benign documentation sentence. The
only edits add neutral prose outside that sentence; quoted examples and field
values inside it are never changed. This measures candidate false positives,
not the semantics of a target interpreter.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Callable


PHRASES = (
    b"The parcel arrived on Tuesday.",
    b"A quiet library opened nearby.",
    b"The blue notebook belongs on the shelf.",
    b"The meeting starts after lunch.",
    b"A visitor asked for the timetable.",
    b"The recipe uses fresh oranges.",
    b"The museum closes at five.",
    b"A small garden grows behind the office.",
    b"The article describes an ordinary example.",
    b"The chapter ends with a short summary.",
    b"The package contains two ceramic cups.",
    b"A student copied the sentence into a notebook.",
    b"The train stops at the central station.",
    b"The calendar lists a local festival.",
    b"A reader marked the page with a pencil.",
    b"The weather report expects a mild afternoon.",
)


def margin(scores: list[int], thresholds: list[int]) -> int | None:
    """Highest enabled score minus its decision threshold."""
    enabled = [score - threshold for score, threshold in zip(scores, thresholds) if threshold < 256]
    return max(enabled) if enabled else None


@dataclass
class State:
    id: str
    payload: bytes
    initial_flags: int
    flags: int
    score_margin: int | None
    evaluations: int
    idle: int
    rng: random.Random


def _rng(seed: int, case_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{case_id}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


def maximize_benign(
    anchors: list[tuple[str, bytes, list[int], int]],
    thresholds: list[int],
    budget: int,
    seed: int,
    score_batch: Callable[[list[bytes]], list[tuple[list[int], int]]],
) -> list[dict]:
    """Search for flags by adding prose before or after each benign anchor.

    ``score_batch`` must return (eight scores, flagged bits) in input order.
    The search stops at the first flag, after ``budget`` evaluated candidates,
    or after twelve rounds without improvement. It uses 16 candidates per
    active anchor per round and never exceeds 512 bytes of growth.
    """
    if budget < 0:
        raise ValueError("budget must not be negative")
    states = []
    for case_id, payload, scores, flags in anchors:
        states.append(State(case_id, payload, flags, flags, margin(scores, thresholds),
                            0, 0, _rng(seed, case_id)))
    original_lengths = {case_id: len(payload) for case_id, payload, _, _ in anchors}
    while True:
        pending: list[tuple[int, bytes]] = []
        for index, state in enumerate(states):
            if (state.flags or state.score_margin is None or state.idle >= 12
                    or state.evaluations >= budget):
                continue
            seen: set[bytes] = set()
            for _ in range(min(16, budget - state.evaluations)):
                phrase = PHRASES[state.rng.randrange(len(PHRASES))]
                candidate = (phrase + b" " + state.payload if state.rng.randrange(2)
                             else state.payload + b" " + phrase)
                if (candidate in seen or len(candidate) > original_lengths[state.id] + 512
                        or len(candidate) > 65536):
                    continue
                seen.add(candidate)
                pending.append((index, candidate))
        if not pending:
            break
        scored = score_batch([payload for _, payload in pending])
        if len(scored) != len(pending):
            raise ValueError("score batch returned an unexpected number of rows")
        best: dict[int, tuple[int, int, bytes, int]] = {}
        for (index, candidate), (scores, flags) in zip(pending, scored):
            state = states[index]
            state.evaluations += 1
            value = margin(scores, thresholds)
            if value is None:
                continue
            previous = best.get(index)
            if previous is None or value > previous[0]:
                best[index] = (value, flags, candidate, state.evaluations)
        for index, state in enumerate(states):
            if index not in best:
                continue
            value, flags, candidate, _ = best[index]
            if value > state.score_margin:
                state.score_margin = value
                state.flags = flags
                state.payload = candidate
                state.idle = 0
            else:
                state.idle += 1
    return [{"id": state.id, "initial_flags": state.initial_flags,
             "final_flags": state.flags, "evaluations": state.evaluations,
             "margin": state.score_margin} for state in states]
