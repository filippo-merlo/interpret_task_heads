"""Stage 3: the head sets patched into the zero-shot prompt.

Patched items: the first ``tasks.CAP`` items of half B that the model answers correctly with one example
(``shot1``), less those that repeat a half-A item exactly (``tasks.copies_of_a``: 7 on product-company), each
given its zero-shot prompt ``" x:"``, which does not state the task. Means: for each
template, every head's ``z`` at the last token averaged over the first ``tasks.CAP`` correctly answered
prompts of half A (a template with fewer than ``MIN_MEAN`` gives no mean). Each head of a set has its
output at the last prompt token replaced by ``ALPHA`` times its mean, one template's mean at a time; the
reply is then generated greedily from the patched prompt and scored as in stage 1. A set that two versions
share is patched once.

Runs once the task's head sets exist. Writes ``results/patching/<task>.csv`` (one row per version, size and template, plus the unpatched baseline,
``version`` empty) and ``results/answers/<task>.jsonl.gz`` (every reply behind those rows).
"""

from __future__ import annotations

import csv
import gzip
import json
import time

import torch

from ith import RESULTS, behaviour, scoring, tasks
from ith.identify import HEADS, head_sets

ALPHA = 2.0
MAX_NEW_TOKENS = 16
MIN_MEAN = 10
PATCHING, ANSWERS = RESULTS / "patching", RESULTS / "answers"
FIELDS = ("task", "version", "n_heads", "template", "n_mean", "n_items", "accuracy")


def mean_z(lm, ids: list[list[int]]) -> torch.Tensor:
    """Mean ``z`` at the last token over prompts, in batches of 20, summed in float32."""
    total = None
    for b in range(0, len(ids), tasks.BATCH):
        part = lm.last_z(ids[b:b + tasks.BATCH]).float().sum(0).cpu()
        total = part if total is None else total + part
    return total / len(ids)


def patched_replies(lm, prompts: list[list[int]], heads, mean) -> list[str]:
    """The reply text to each prompt with ``heads`` replaced by ``ALPHA * mean``, shortest prompts first."""
    order = sorted(range(len(prompts)), key=lambda p: len(prompts[p]))
    edits = lm.replace(heads, mean, ALPHA)
    replies = {}
    for batch in lm.token_batches([len(prompts[p]) for p in order], MAX_NEW_TOKENS):
        chosen = [order[r] for r in batch]
        out = lm.generate_batch([prompts[p] for p in chosen], MAX_NEW_TOKENS, edits=edits, stop=scoring.complete)
        replies.update(zip(chosen, out))
    return [lm.tokenizer.decode(replies[p], skip_special_tokens=True) for p in range(len(prompts))]


def run(lm, task: str, sets: dict | None = None, patching=PATCHING, answers_dir=ANSWERS) -> None:
    """Patch the task's head sets (``head_sets``), or the given ``{version: {size: heads}}``, into its items;
    the results go to ``patching`` and ``answers_dir``."""
    out = patching / f"{task}.csv"
    if out.exists() or (sets is None and not (HEADS / f"{task}.json").exists()):
        return
    start = time.time()
    items = [i for i in behaviour.correct_items(task, tasks.SHOT1, "B")[:tasks.CAP] if i not in tasks.copies_of_a(task)]
    if not items:
        print(f"patch {task}: no item of half B is answered correctly with one example; not patched", flush=True)
        return
    texts, answers = tasks.prompts(task, tasks.ZERO)
    prompts = [lm.tokenizer(texts[i]).input_ids for i in items]
    unpatched = {r["item"]: r for r in behaviour.load(task, tasks.ZERO)}
    rows = [dict(task=task, version="", n_heads=0, template="", n_mean=0, n_items=len(items),
                 accuracy=sum(unpatched[i]["correct"] for i in items) / len(items))]
    log = [dict(task=task, version="", n_heads=0, template="", item=i, expected=answers[i],
                predicted=unpatched[i]["answer"], correct=unpatched[i]["correct"], reply=unpatched[i]["reply"])
           for i in items]

    means = {}
    for w in tasks.TEMPLATES:
        mean_items = behaviour.correct_items(task, w, "A")[:tasks.CAP]
        if len(mean_items) >= MIN_MEAN:
            ids = [lm.tokenizer(t).input_ids for t in tasks.prompts(task, w)[0]]
            means[w] = (len(mean_items), mean_z(lm, [ids[i] for i in mean_items]))

    conditions: dict[frozenset, list[tuple[str, str]]] = {}  # distinct set -> the (version, size) that use it
    for version, by_size in (head_sets(task) if sets is None else sets).items():
        for n, heads in by_size.items():
            conditions.setdefault(frozenset(map(tuple, heads)), []).append((version, n))
    for heads, users in conditions.items():
        for w, (n_mean, mean) in means.items():
            replies = patched_replies(lm, prompts, sorted(heads), mean)
            got = [scoring.answer(r) for r in replies]
            hits = [scoring.correct(a, answers[i], task in tasks.CASED) for a, i in zip(got, items)]
            for version, n in users:
                rows.append(dict(task=task, version=version, n_heads=int(n), template=w, n_mean=n_mean,
                                 n_items=len(items), accuracy=sum(hits) / len(items)))
                log += [dict(task=task, version=version, n_heads=int(n), template=w, item=i, expected=answers[i],
                             predicted=a, correct=c, reply=r) for i, a, c, r in zip(items, got, hits, replies)]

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
    print(f"patch {task}: {len(conditions)} distinct sets x {len(means)} means on {len(items)} items "
          f"({time.time() - start:.0f} s)", flush=True)
