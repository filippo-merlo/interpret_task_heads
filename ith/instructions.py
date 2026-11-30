"""The instructions of the study: each task's five best of Davidson et al.'s pool, chosen as Pham et al. (2026)
choose theirs.

Pool: ``materials/instruction_pools.json``, the instructions per task released with Pham et al.'s code
(``storage/function_vectors/prompts/<task>_prompts.json``, from Davidson et al., 2025). Instructions of more
than ``MAX_TOKENS`` tokens are dropped (their short-prompt setting). Each instruction is formatted as
``"<instruction>\\nQ: x\\nA:"`` (their prompt format, ``template``) and scored on every training item by the
first-token rank of the answer; the ``N_BEST`` instructions with the most training items at rank 1 are the
task's templates, ties going to the earlier instruction in the pool.

Writes ``data/pool/<task>.npz`` (every kept instruction and its share of training items at rank 1) and, from
all of them, ``materials/instructions.json`` (``choose``).
"""

from __future__ import annotations

import json
import time

import numpy as np

from ith import DATA, MATERIALS, tasks

POOLS = MATERIALS / "instruction_pools.json"
CHOSEN = MATERIALS / "instructions.json"
SCORES = DATA / "pool"
MAX_TOKENS = 16
N_BEST = 5
MAX_ROWS = 512  # rows per pass; the prompts are short


def template(instruction: str) -> str:
    return instruction + "\nQ: {input}\nA:"


def pool(tokenizer, task: str) -> list[str]:
    """The task's instructions of at most ``MAX_TOKENS`` tokens, in pool order."""
    return [p for p in json.loads(POOLS.read_text())[task]
            if len(tokenizer(p, add_special_tokens=False).input_ids) <= MAX_TOKENS]


def run(lm, task: str) -> None:
    out = SCORES / f"{task}.npz"
    if out.exists():
        return
    start = time.time()
    data, items = tasks.dataset(task), tasks.split(task)["A"]
    instructions = pool(lm.tokenizer, task)
    # the answer token follows "\nA:" in every prompt, so it is found once per item and checked on the others
    first = [template(instructions[0]).replace("{input}", data[i]["input"]) for i in items]
    targets = [tasks.answer_token(lm.tokenizer, p, " " + data[i]["output"]) for p, i in zip(first, items)]
    share = np.zeros(len(instructions))
    for k, instruction in enumerate(instructions):
        texts = [template(instruction).replace("{input}", data[i]["input"]) for i in items]
        ids = lm.tokenizer(texts).input_ids
        if k % 25 == 0:  # the answer token does not depend on the instruction
            j = k % len(items)
            assert tasks.answer_token(lm.tokenizer, texts[j], " " + data[items[j]]["output"]) == targets[j], task
        order = sorted(range(len(ids)), key=lambda r: len(ids[r]))
        hits = 0
        for batch in lm.token_batches([len(ids[r]) for r in order], 0, max_rows=MAX_ROWS):
            rows = [order[b] for b in batch]
            rank, _ = lm.answer_ranks([ids[r] for r in rows], [targets[r] for r in rows])
            hits += sum(r == 1 for r in rank)
        share[k] = hits / len(items)
    SCORES.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial.npz")
    np.savez(partial, instructions=np.array(instructions, dtype=object), share=share)
    partial.replace(out)
    best = np.argsort(-share, kind="stable")[:N_BEST]
    print(f"instructions {task}: {len(instructions)} scored on {len(items)} training items; best "
          + ", ".join(f"{share[b]:.2f}" for b in best) + f" ({time.time() - start:.0f} s)", flush=True)


def choose() -> dict[str, list[str]]:
    """Each scored task's ``N_BEST`` instructions, written to ``materials/instructions.json``."""
    out = {}
    for task in tasks.STUDY:
        path = SCORES / f"{task}.npz"
        if path.exists():
            with np.load(path, allow_pickle=True) as d:
                best = np.argsort(-d["share"], kind="stable")[:N_BEST]
                out[task] = [str(d["instructions"][b]) for b in best]
    CHOSEN.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out
