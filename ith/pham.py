"""Comparison with Pham et al.'s own task words: their hand-marked intensional frames in place of TF-IDF.

Frames (``materials/pham_frames.json``): the strings that their code (``extract_heads_lrp.py``,
``formatted_tasks[task]["llama8b"]``) looks for in the prompt. As their ``get_substring_indices`` does, a
token is a frame token when it overlaps a case-insensitive occurrence of one of the strings. Here the search
covers the instruction only, as for every version of the task words (``tasks.task_word_mask``). A task gets
the ``pham`` version of ``materials/task_words.json`` only when every one of its five instructions holds a
frame string: their strings were written for their five instructions, and some of ours differ.

Everything else is the main study's: the heads are scored on the stored relevance rows (``identify.scores``),
the sets hold the top ``SIZES`` heads, the shared set is the top of the mean score over the tasks that have
the version (``shared``'s rule), and the sets are patched with each task's own mean (``patch.run``). Results go
to ``results/pham/``, so the TF-IDF results stay as they are:

- ``heads/<task>.json`` and ``shared/heads.json``: scores and sets, in the format of ``results/heads``;
- ``patching/<task>.csv``, ``answers/<task>.jsonl.gz``: the task's own ``pham`` sets;
- ``shared/patching/<task>.csv``, ``shared/answers/<task>.jsonl.gz``: the shared ``pham`` set.
"""

from __future__ import annotations

import json

import numpy as np

from ith import MATERIALS, RESULTS, identify, patch, ranks, tasks
from ith.identify import RELEVANCE, SIZES

VERSION = "pham"
FRAMES = MATERIALS / "pham_frames.json"
PHAM = RESULTS / "pham"
HEADS = PHAM / "heads"
SHARED = PHAM / "shared"
SHARED_SETS = SHARED / "heads.json"
SUFFIX = "\nQ: {input}\nA:"  # what ``tasks.template_text`` appends to an instruction


def frames() -> dict[str, list[str]]:
    return json.loads(FRAMES.read_text())["frames"]


def marked(task: str) -> list[str] | None:
    """The task's five templates with every frame occurrence in brackets (overlapping occurrences merged),
    or ``None`` when an instruction holds none."""
    out = []
    for template in tasks.TEMPLATES:
        text = tasks.template_text(task, template)
        assert text.endswith(SUFFIX), (task, template)
        instruction = text[:-len(SUFFIX)].lower()
        spans = []
        for string in frames()[task]:
            at = instruction.find(string.lower())
            while at != -1:
                spans.append((at, at + len(string)))
                at = instruction.find(string.lower(), at + 1)
        if not spans:
            return None
        merged = []
        for s, e in sorted(spans):
            if merged and s < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        pieces, last = [], 0
        for s, e in merged:
            pieces += [text[last:s], "[", text[s:e], "]"]
            last = e
        out.append("".join(pieces) + text[last:])
    return out


def members() -> list[str]:
    """The studied tasks with the ``pham`` version and stored relevance rows, in ``tasks.STUDY`` order."""
    worded = json.loads((MATERIALS / "task_words.json").read_text()).get(VERSION, {})
    return [t for t in tasks.STUDY if t in worded and ranks.studied(t) and (RELEVANCE / f"{t}.npz").exists()]


def _sets(score: np.ndarray, n_heads: int) -> dict[str, list[list[int]]]:
    order = np.argsort(-score, kind="stable")  # ties: lower index = lower layer, then head
    return {str(n): sorted([int(i) // n_heads, int(i) % n_heads] for i in order[:n]) for n in SIZES}


def identify_task(lm, task: str, n_heads: int) -> dict:
    """The task's ``pham`` scores and sets (only ``lm.tokenizer`` is used), written to ``HEADS``."""
    rel = dict(np.load(RELEVANCE / f"{task}.npz"))
    score, count = identify.scores(lm, task, VERSION, rel)
    out = {"versions": {VERSION: {"prompts": count, "score": score.tolist(), "sets": _sets(score, n_heads)}}}
    HEADS.mkdir(parents=True, exist_ok=True)
    (HEADS / f"{task}.json").write_text(json.dumps(out))
    return out


def build_shared(n_heads: int) -> dict:
    group = [t for t in members() if (HEADS / f"{t}.json").exists()]
    scores = np.array([json.loads((HEADS / f"{t}.json").read_text())["versions"][VERSION]["score"] for t in group])
    mean = scores.mean(0)
    out = {"version": VERSION, "members": group, "score": mean.tolist(), "sets": _sets(mean, n_heads)}
    SHARED.mkdir(parents=True, exist_ok=True)
    SHARED_SETS.write_text(json.dumps(out))
    return out


def head_sets(task: str) -> dict[str, list[tuple[int, int]]]:
    """size -> the task's own ``pham`` heads."""
    sets = json.loads((HEADS / f"{task}.json").read_text())["versions"][VERSION]["sets"]
    return {n: [tuple(h) for h in hs] for n, hs in sets.items()}


def shared_sets() -> dict[str, list[tuple[int, int]]]:
    """size -> the shared ``pham`` heads."""
    return {n: [tuple(h) for h in hs] for n, hs in json.loads(SHARED_SETS.read_text())["sets"].items()}


def run(lm, task: str) -> None:
    """Patch the task's own and the shared ``pham`` sets (each skipped once its results exist)."""
    patch.run(lm, task, sets={VERSION: head_sets(task)}, patching=PHAM / "patching", answers_dir=PHAM / "answers")
    patch.run(lm, task, sets={"shared": shared_sets()}, patching=SHARED / "patching",
              answers_dir=SHARED / "answers")
