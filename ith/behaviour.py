"""Stage 1: the model's unpatched replies to every prompt of a task, with their flexible scores.

Every item under every wording (``tasks.WORDINGS``), in Yang et al.'s batches of 20, greedy; a reply stops
at the example delimiter ``;``, at a newline once begun, at EOS or after ``MAX_NEW_TOKENS`` tokens.
Writes ``data/behaviour/<task>/<wording>.jsonl.gz``: one line per item with the prompt, the reference
(``" " + output``), the reply, the answer read from it and whether it is correct (letter case counts on
``tasks.CASED``).
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

from ith import DATA, scoring, tasks

MAX_NEW_TOKENS = 32
OUT = DATA / "behaviour"


def path(task: str, wording: str) -> Path:
    return OUT / task / f"{wording}.jsonl.gz"


def load(task: str, wording: str) -> list[dict]:
    with gzip.open(path(task, wording), "rt") as f:
        return [json.loads(line) for line in f]


def correct_items(task: str, wording: str, half: str) -> list[int]:
    """Items of ``half`` answered correctly under ``wording``, in file order."""
    members = set(tasks.split(task)[half])
    return [r["item"] for r in load(task, wording) if r["correct"] and r["item"] in members]


def run(lm, task: str) -> None:
    for wording in tasks.WORDINGS:
        out = path(task, wording)
        if out.exists():
            continue
        start = time.time()
        texts, answers = tasks.prompts(task, wording)
        ids = [lm.tokenizer(t).input_ids for t in texts]
        rows = []
        for b in range(0, len(ids), tasks.BATCH):
            replies = lm.generate_batch(ids[b:b + tasks.BATCH], MAX_NEW_TOKENS, stop=scoring.complete)
            for i, reply in enumerate(replies, start=b):
                text = lm.tokenizer.decode(reply, skip_special_tokens=True)
                answer = scoring.answer(text)
                rows.append({"item": i, "prompt": texts[i], "reference": answers[i], "reply": text,
                             "answer": answer,
                             "correct": scoring.correct(answer, answers[i], task in tasks.CASED)})
        out.parent.mkdir(parents=True, exist_ok=True)
        partial = out.with_suffix(".partial")
        with gzip.open(partial, "wt") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        partial.rename(out)
        print(f"behaviour {task} {wording}: {sum(r['correct'] for r in rows)}/{len(rows)} correct "
              f"({time.time() - start:.0f} s)", flush=True)
