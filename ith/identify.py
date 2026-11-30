"""Stage 2: the heads of a task, by LRP-T (Pham et al., 2026, with our task words).

Identification pool: the task's half A under the five templates; a template with fewer than
``MIN_CORRECT`` correctly answered prompts is not used, and each used template gives its first
``POOL // (templates used)`` correct prompts (at most ``tasks.CAP``).

For every pool prompt, one forward and one AttnLRP backward pass from the logit of the first token of the
answer gives the relevance ``R_j`` of the last position's attention to each position ``j``, for every head
(``ith.lrp``); the rows are kept in ``data/relevance/<task>.npz``. For each version of the task words that the task has,
a head's score is ``sum over task-word positions of max(R_j, 0)``, averaged over the pool prompts that
hold a task word. The set of size ``N`` is the ``N`` best-scoring heads, ties to the lower layer, then head.

Writes ``results/heads/<task>.json``: the pool, and per version the score of every head
(index ``layer * n_heads + head``) and the sets of ``SIZES`` heads as ``[layer, head]`` pairs. A task with no
usable template is not identified; a task without task words (``tasks.has_task_words``) gets its relevance
rows only, and its scores and sets once the words exist.
"""

from __future__ import annotations

import json
import time

import numpy as np

from ith import DATA, RESULTS, behaviour, tasks

POOL, MIN_CORRECT = 300, 10
SIZES = (20, 40)
RELEVANCE = DATA / "relevance"
HEADS = RESULTS / "heads"


def pool(task: str) -> list[tuple[str, int]]:
    """The identification prompts as (template, item)."""
    correct = {w: behaviour.correct_items(task, w, "A")[:tasks.CAP] for w in tasks.TEMPLATES}
    used = [w for w in tasks.TEMPLATES if len(correct[w]) >= MIN_CORRECT]
    if not used:
        return []
    per = POOL // len(used)
    return [(w, i) for w in used for i in correct[w][:per]]


def relevance(lm, task: str) -> dict:
    """The relevance rows of the pool (computed once, then read from disk)."""
    from ith.lrp import relevance_row

    path = RELEVANCE / f"{task}.npz"
    if not path.exists():
        start = time.time()
        keys, data = pool(task), tasks.dataset(task)
        texts = {w: tasks.prompts(task, w)[0] for w in tasks.TEMPLATES}
        rows, ranks = [], []
        for w, item in keys:
            r = relevance_row(lm, lm.tokenizer(texts[w][item]).input_ids, lm.first_token(" " + data[item]["output"]))
            rows.append(r["rel"])
            ranks.append(r["rank"])
        RELEVANCE.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npz")
        np.savez(partial, rows=np.concatenate(rows).astype(np.float32), lengths=np.array([len(r) for r in rows]),
                 templates=np.array([w for w, _ in keys]), items=np.array([i for _, i in keys]),
                 rank=np.array(ranks))
        partial.replace(path)
        print(f"relevance {task}: {len(keys)} prompts ({time.time() - start:.0f} s)", flush=True)
    return dict(np.load(path))


def scores(lm, task: str, version: str, rel: dict) -> tuple[np.ndarray, int]:
    """Every head's LRP-T score under ``version``'s task words, and the number of prompts it averages."""
    data = tasks.dataset(task)
    texts = {w: tasks.prompts(task, w)[0] for w in tasks.TEMPLATES}
    starts = np.concatenate([[0], np.cumsum(rel["lengths"])[:-1]])
    total, count = 0.0, 0
    for w, item, s, n in zip(rel["templates"], rel["items"], starts, rel["lengths"]):
        offsets = lm.tokenizer(texts[w][item], return_offsets_mapping=True).offset_mapping
        mask = tasks.task_word_mask(version, task, str(w), data[item]["input"], offsets)
        assert len(mask) == n, (task, w, item)
        if mask.any():
            total = total + np.maximum(rel["rows"][s:s + n][mask].astype(np.float64), 0.0).sum(0)
            count += 1
    return total / count, count


def run(lm, task: str) -> None:
    path = HEADS / f"{task}.json"
    if path.exists():
        return
    if not pool(task):
        print(f"identify {task}: no template has {MIN_CORRECT} correct prompts on half A; not identified", flush=True)
        return
    rel = relevance(lm, task)
    if not tasks.has_task_words(task):
        print(f"identify {task}: relevance rows kept; no task words yet, so no scores or sets", flush=True)
        return
    n_heads = lm.spec.n_heads
    out = {"pool": {"prompts": len(rel["items"]),
                    "per_template": {w: int((rel["templates"] == w).sum()) for w in tasks.TEMPLATES},
                    "target_top1": float((rel["rank"] == 1).mean())},
           "versions": {}}
    for version in tasks.versions(task):
        score, count = scores(lm, task, version, rel)
        order = np.argsort(-score, kind="stable")  # ties: lower index = lower layer, then head
        out["versions"][version] = {
            "prompts": count, "score": score.tolist(),
            "sets": {str(n): sorted([int(i) // n_heads, int(i) % n_heads] for i in order[:n]) for n in SIZES}}
    HEADS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"identify {task}: sets written", flush=True)


def head_sets(task: str) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """version -> size -> heads, from ``results/heads/<task>.json``."""
    data = json.loads((HEADS / f"{task}.json").read_text())["versions"]
    return {v: {n: [tuple(h) for h in hs] for n, hs in d["sets"].items()} for v, d in data.items()}
