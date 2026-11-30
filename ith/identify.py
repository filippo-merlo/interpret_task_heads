"""Stage 2: the heads of a task, by LRP-T (Pham et al., 2026, with our task words).

Identification pool: as Pham et al. (2026) take theirs, ``N_SCORE`` prompts per template, each template's
sample of the training items that every template answers correctly (``ranks.sample``); a task whose
training filter set is too small is not studied (``ranks.studied``).

For every pool prompt, one forward and one AttnLRP backward pass from the logit of the first token of the
answer gives the relevance ``R_j`` of the last position's attention to each position ``j``, for every head
(``ith.lrp``); the rows are kept in ``data/relevance/<task>.npz``. For each version of the task words that the task has,
a head's score is ``sum over task-word positions of max(R_j, 0)``, averaged over the pool prompts that
hold a task word. The set of size ``N`` is the ``N`` best-scoring heads, ties to the lower layer, then head.

Writes ``results/heads/<task>.json``: the pool, and per version the score of every head
(index ``layer * n_heads + head``) and the sets of ``SIZES`` heads as ``[layer, head]`` pairs. A task that is
not studied is not identified; a task without task words (``tasks.has_task_words``) gets its relevance
rows only, and its scores and sets once the words exist.
"""

from __future__ import annotations

import json
import time

import numpy as np

from ith import DATA, RESULTS, ranks, tasks

N_SCORE = 5  # prompts per template for the head scores, as Pham et al.
SIZES = (20, 40)
RELEVANCE = DATA / "relevance"
HEADS = RESULTS / "heads"


def pool(task: str) -> list[tuple[str, int]]:
    """The identification prompts as (template, item); none for a task that is not studied."""
    if not ranks.studied(task):
        return []
    return [(w, i) for w in tasks.TEMPLATES for i in ranks.sample(task, w, N_SCORE)]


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
            text = texts[w][item]
            r = relevance_row(lm, lm.tokenizer(text).input_ids, tasks.answer_token(lm.tokenizer, text, " " + data[item]["output"]))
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
        print(f"identify {task}: fewer than {ranks.MIN_FILTER} training items answered by every template; "
              "not studied", flush=True)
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
