"""First-token ranks, and the item filters and samples of Pham et al. (2026) built on them.

For every item of a task and every instruction template (and the zero-shot prompt ``tasks.QA``), the rank
of the answer's first token (``tasks.answer_token``) among the next-token logits at the prompt's last
position, 1 being the top: one pass per prompt, no generation. A prompt is *answered correctly* when the
rank is 1, as Pham et al. score. Kept in ``data/ranks/<task>.npz``, one array per wording, in item order.

Filters and samples, as Pham et al. build them from their five instructions:
- the *filter set* of a part (``A`` training, ``B`` test): its items that every template answers correctly;
- a template's *sample* of ``n``: the first ``n`` training filter items in an order shuffled for that task
  and template (seeded, so fixed across runs). Head scores take 5 per template, means 20 per template.

A task is studied when its training filter set holds at least ``MIN_FILTER`` items, so that every template
can give its 20 prompts to the mean (Pham et al. keep tasks whose every instruction yields at least 20
successful predictions).
"""

from __future__ import annotations

import functools
import time
import zlib

import numpy as np

from ith import DATA, tasks

RANKS = DATA / "ranks"
WORDINGS = (*tasks.TEMPLATES, tasks.QA)
MIN_FILTER = 20


def path(task: str):
    return RANKS / f"{task}.npz"


def run(lm, task: str) -> None:
    out = path(task)
    if out.exists():
        return
    start = time.time()
    result = {}
    for w in WORDINGS:
        texts, answers = tasks.prompts(task, w)
        ids = [lm.tokenizer(t).input_ids for t in texts]
        targets = [tasks.answer_token(lm.tokenizer, t, a) for t, a in zip(texts, answers)]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        rank = np.zeros(len(ids), dtype=np.int64)
        for batch in lm.token_batches([len(ids[i]) for i in order], 0):
            rows = [order[r] for r in batch]
            got, _ = lm.answer_ranks([ids[i] for i in rows], [targets[i] for i in rows])
            rank[rows] = got
        result[w] = rank
    RANKS.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, **result)
    partial.replace(out)
    print(f"ranks {task}: " + ", ".join(f"{w} {np.mean(result[w] == 1):.2f}" for w in WORDINGS)
          + f" top-1 ({time.time() - start:.0f} s)", flush=True)


@functools.cache
def load(task: str) -> dict[str, np.ndarray]:
    with np.load(path(task)) as d:
        return {w: d[w] for w in WORDINGS}


def correct(task: str, wording: str) -> np.ndarray:
    """Whether each item is answered correctly (first-token rank 1) under ``wording``."""
    return load(task)[wording] == 1


@functools.cache
def filter_set(task: str, part: str) -> tuple[int, ...]:
    """The items of ``part`` that every template answers correctly, in item order."""
    every = np.logical_and.reduce([correct(task, w) for w in tasks.TEMPLATES])
    return tuple(i for i in tasks.split(task)[part] if every[i])


def studied(task: str) -> bool:
    return path(task).exists() and len(filter_set(task, "A")) >= MIN_FILTER


def sample(task: str, wording: str, n: int) -> list[int]:
    """The first ``n`` training filter items in the order shuffled for ``task`` and ``wording``."""
    items = list(filter_set(task, "A"))
    seed = [tasks.SPLIT_SEED, tasks.TEMPLATES.index(wording), zlib.crc32(task.encode())]
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[k] for k in order[:n]]
