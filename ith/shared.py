"""A shared set: the heads with the highest mean LRP-T score over tasks, patched into every task.

Scores: each identified simple task's ``tfidf`` LRP-T scores (``results/heads/<task>.json``), averaged over the
tasks with equal weight. The set of size ``N`` is the ``N`` heads with the highest mean, ties to the lower layer,
then head, for every size of ``identify.SIZES``. Writes ``results/shared/heads.json``.

Patching: ``patch.run`` with this set as version ``shared``, each task with its own items and template means,
into ``results/shared/patching/<task>.csv`` and ``results/shared/answers/<task>.jsonl.gz``.
"""

from __future__ import annotations

import json

import numpy as np

from ith import LENS_KEY, RESULTS, patch, tasks
from ith.identify import HEADS, SIZES

VERSION = "tfidf"
SHARED = RESULTS / "shared"
SETS = SHARED / "heads.json"
PATCHING, ANSWERS = SHARED / "patching", SHARED / "answers"


def members() -> list[str]:
    """The simple tasks that are identified."""
    return [t for t in tasks.SIMPLE if (HEADS / f"{t}.json").exists()]


def build() -> dict:
    from src.config import LENSES

    n_heads = LENSES[LENS_KEY].n_heads
    group = members()
    scores = np.array([json.loads((HEADS / f"{t}.json").read_text())["versions"][VERSION]["score"] for t in group])
    mean = scores.mean(0)
    order = np.argsort(-mean, kind="stable")  # ties: lower index = lower layer, then head
    out = {"version": VERSION, "members": group, "score": mean.tolist(),
           "sets": {str(n): sorted([int(i) // n_heads, int(i) % n_heads] for i in order[:n]) for n in SIZES}}
    SHARED.mkdir(parents=True, exist_ok=True)
    SETS.write_text(json.dumps(out))
    return out


def sets() -> dict[str, list[tuple[int, int]]]:
    """size -> heads of the shared set."""
    return {n: [tuple(h) for h in hs] for n, hs in json.loads(SETS.read_text())["sets"].items()}


def run(lm, task: str) -> None:
    patch.run(lm, task, sets={"shared": sets()}, patching=PATCHING, answers_dir=ANSWERS)
