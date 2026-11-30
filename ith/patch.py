"""Stage 3: the head sets patched into the zero-shot prompt, as Pham et al. (2026) evaluate them.

Mean: for each task, one mean of every head's ``z`` at the last token, over ``N_MEAN`` prompts per template
(each template's sample of the training items that every template answers correctly, ``ranks.sample``),
pooled over the templates. Test items: the test items that every template answers correctly
(``ranks.filter_set``), less those that repeat a training item exactly (``tasks.copies_of_a``), each given
the zero-shot prompt ``"Q: x\\nA:"`` (``tasks.QA``), which does not state the task. Each head of a set has
``SCALE`` times its mean added to its output at the last prompt token. An item is answered correctly when
the answer's first token is the top next-token prediction (first-token rank 1); no reply is generated. A set
that two versions share is patched once.

Runs once the task's head sets exist. Writes ``results/patching/<task>.csv`` (one row per version and size,
plus the unpatched baseline, ``version`` empty) and ``results/answers/<task>.jsonl.gz`` (every item behind
those rows: expected and predicted first token, rank, correct).
"""

from __future__ import annotations

import csv
import gzip
import json
import time

import torch

from ith import RESULTS, ranks, tasks
from ith.identify import HEADS, head_sets

SCALE = 1.0
N_MEAN = 20  # prompts per template for the mean, as Pham et al.
PATCHING, ANSWERS = RESULTS / "patching", RESULTS / "answers"
FIELDS = ("task", "version", "n_heads", "n_mean", "n_items", "accuracy")


def mean_prompts(task: str) -> list[tuple[str, int]]:
    """The prompts of the mean as (template, item)."""
    return [(w, i) for w in tasks.TEMPLATES for i in ranks.sample(task, w, N_MEAN)]


def mean_z(lm, task: str) -> tuple[int, torch.Tensor]:
    """Number of prompts, and the mean ``z`` at the last token over them (batches of 20 within each
    template, summed in float32)."""
    total, count = None, 0
    for w in tasks.TEMPLATES:
        texts = tasks.prompts(task, w)[0]
        ids = [lm.tokenizer(texts[i]).input_ids for w2, i in mean_prompts(task) if w2 == w]
        for b in range(0, len(ids), tasks.BATCH):
            part = lm.last_z(ids[b:b + tasks.BATCH]).float().sum(0).cpu()
            total = part if total is None else total + part
        count += len(ids)
    return count, total / count


def test_items(task: str) -> list[int]:
    return [i for i in ranks.filter_set(task, "B") if i not in tasks.copies_of_a(task)]


def scored(lm, prompts: list[list[int]], targets: list[int], edits: dict | None) -> tuple[list[int], list[int]]:
    """First-token rank and top token of every prompt, shortest prompts first in token-bounded batches."""
    order = sorted(range(len(prompts)), key=lambda p: len(prompts[p]))
    rank, top = [0] * len(prompts), [0] * len(prompts)
    for batch in lm.token_batches([len(prompts[p]) for p in order], 0):
        rows = [order[r] for r in batch]
        got, best = lm.answer_ranks([prompts[p] for p in rows], [targets[p] for p in rows], edits=edits)
        for p, g, t in zip(rows, got, best):
            rank[p], top[p] = g, t
    return rank, top


def run(lm, task: str, sets: dict | None = None, patching=PATCHING, answers_dir=ANSWERS) -> None:
    """Patch the task's head sets (``head_sets``), or the given ``{version: {size: heads}}``, into its test
    items; the results go to ``patching`` and ``answers_dir``."""
    out = patching / f"{task}.csv"
    if out.exists() or (sets is None and not (HEADS / f"{task}.json").exists()):
        return
    start = time.time()
    items = test_items(task)
    if not items:
        print(f"patch {task}: no test item is answered correctly by every template; not patched", flush=True)
        return
    texts, answers = tasks.prompts(task, tasks.QA)
    prompts = [lm.tokenizer(texts[i]).input_ids for i in items]
    targets = [tasks.answer_token(lm.tokenizer, texts[i], answers[i]) for i in items]
    decode = lm.tokenizer.decode
    n_mean, mean = mean_z(lm, task)
    rows, log = [], []

    def record(version, n, rank, top):
        hits = [r == 1 for r in rank]
        rows.append(dict(task=task, version=version, n_heads=n, n_mean=n_mean if n else 0, n_items=len(items),
                         accuracy=sum(hits) / len(items)))
        log.extend(dict(task=task, version=version, n_heads=n, item=i, expected=decode([e]), predicted=decode([p]),
                        rank=r, correct=c) for i, e, p, r, c in zip(items, targets, top, rank, hits))

    record("", 0, *scored(lm, prompts, targets, None))
    conditions: dict[frozenset, list[tuple[str, str]]] = {}  # distinct set -> the (version, size) that use it
    for version, by_size in (head_sets(task) if sets is None else sets).items():
        for n, heads in by_size.items():
            conditions.setdefault(frozenset(map(tuple, heads)), []).append((version, n))
    for heads, users in conditions.items():
        rank, top = scored(lm, prompts, targets, lm.add(sorted(heads), mean, SCALE))
        for version, n in users:
            record(version, int(n), rank, top)

    patching.mkdir(parents=True, exist_ok=True)
    answers_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(answers_dir / f"{task}.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in log)
    partial = out.with_suffix(".partial")
    with partial.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.rename(out)
    print(f"patch {task}: {len(conditions)} distinct sets on {len(items)} items, mean of {n_mean} prompts "
          f"({time.time() - start:.0f} s)", flush=True)
