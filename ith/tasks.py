"""The 14 simple tasks of Yang et al. (2026): datasets, prompts, the item split and the task words.

Prompts are raw text with BOS, built as in Yang et al.'s ``src/Shared_utils/prompt_utils.py`` (f81ef39):
- ``inst0`` ... ``inst4``: their first five instruction templates (the sixth is unused in their code and paper);
- ``shot1``: one ``" in: out;"`` example (the previous item in file order, wrapping round) before ``" query:"``;
- ``zero``: ``" query:"``, the zero-shot prompt that head sets are patched into.

Each task's items are shuffled once (seed 0) and cut into two halves: heads and means come from half A,
the patched items from half B. Some datasets list an item twice; a half-B item that repeats a half-A item
exactly (same input and output) is never patched (``copies_of_a``; 12 items of product-company, none elsewhere).

Task words (``materials/task_words.json``): for each version and task, the five templates with the task
words in brackets. A prompt token is a task word when it overlaps a bracketed span; the query and BOS
never are.
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from ith import MATERIALS, YANG

TASKS = ("antonym", "synonym", "singular-plural", "present-past", "country-capital", "country-currency",
         "landmark-country", "park-country", "product-company", "next_item", "prev_item",
         "english-french", "english-german", "english-spanish")
TEMPLATES = tuple(f"inst{i}" for i in range(5))
SHOT1, ZERO = "shot1", "zero"
WORDINGS = (*TEMPLATES, SHOT1, ZERO)
VERSIONS = ("tfidf", "yang", "pham")  # sources of the task words; tfidf is the default
SPLIT_SEED = 0
CAP = 100  # prompts per mean, and patched items per task
BATCH = 20  # Yang et al.'s batch size


@functools.cache
def dataset(task: str) -> list[dict]:
    return json.loads((YANG / "datasets" / "abstractive" / f"{task}.json").read_text())


@functools.cache
def instruction_dict() -> dict:
    return json.loads((YANG / "datasets" / "dataset_info" / "instruction_dict.json").read_text())


def prompts(task: str, wording: str) -> tuple[list[str], list[str]]:
    """``(prompts, answers)`` for every item of ``task``, in file order; answers are ``" " + output``."""
    data = dataset(task)
    if wording == ZERO:
        return [" " + d["input"] + ":" for d in data], [" " + d["output"] for d in data]
    if wording == SHOT1:
        texts = [f" {data[i - 1]['input']}: {data[i - 1]['output']}; {data[i]['input']}:" for i in range(len(data))]
        return texts, [" " + d["output"] for d in data]
    template = instruction_dict()[task][wording[4:]]
    return [template.format(input=d["input"]) for d in data], [" " + d["output"] for d in data]


@functools.cache
def split(task: str) -> dict[str, list[int]]:
    """Half ``A`` (identification) and half ``B`` (test), item ids sorted; A gets one more when odd."""
    n = len(dataset(task))
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    cut = (n + 1) // 2
    return {"A": sorted(map(int, order[:cut])), "B": sorted(map(int, order[cut:]))}


@functools.cache
def copies_of_a(task: str) -> frozenset[int]:
    """Items of half B that repeat an item of half A exactly (same input and output)."""
    data, halves = dataset(task), split(task)
    seen = {(data[i]["input"], data[i]["output"]) for i in halves["A"]}
    return frozenset(i for i in halves["B"] if (data[i]["input"], data[i]["output"]) in seen)


# ---- task words ----------------------------------------------------------------------------

_BRACKET = re.compile(r"\[([^\]]*)\]")


@functools.cache
def task_word_spans(version: str, task: str, template: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """The template and the character spans of its task words, from its bracketed form."""
    marked = json.loads((MATERIALS / "task_words.json").read_text())[version][task][TEMPLATES.index(template)]
    plain, spans, shift = [], [], 0
    last = 0
    for m in _BRACKET.finditer(marked):
        plain.append(marked[last:m.start()])
        start = m.start() - shift
        spans.append((start, start + len(m.group(1))))
        plain.append(m.group(1))
        shift += 2
        last = m.end()
    plain.append(marked[last:])
    text = "".join(plain)
    assert text == instruction_dict()[task][template[4:]], (version, task, template)
    return text, tuple(spans)


def task_word_mask(version: str, task: str, template: str, query: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Which tokens of the prompt ``template.format(input=query)`` are task words (tokenizer offsets given)."""
    text, spans = task_word_spans(version, task, template)
    at = text.index("{input}")
    shift = len(query) - len("{input}")
    spans = [(s, e) if e <= at else (s + shift, e + shift) for s, e in spans]
    return np.array([i > 0 and any(a < e and b > s for s, e in spans) for i, (a, b) in enumerate(offsets)])
