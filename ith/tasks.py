"""The tasks: datasets, prompts, the item split and the task words.

72 tasks: the 54 of Todd et al. (2024) that Davidson et al. (2025) give instructions for, and the 18 two-hop
tasks of Yang et al. (2026), all as released by Yang et al. (f81ef39, ``datasets/<folder>/<task>.json``).
Items whose input holds ``;`` or a line break are left out (34 items, none of the first 14 tasks): they
would break the one-shot and zero-shot prompts.

Prompts are raw text with BOS, built as in Yang et al.'s ``src/Shared_utils/prompt_utils.py``:
- ``inst0`` ... ``inst4``: five instruction templates per task. For a task of the study once its instructions
  are chosen (``ith.instructions``, ``materials/instructions.json``): its five best of Davidson et al.'s
  instructions, as ``"<instruction>\nQ: {input}\nA:"``. Otherwise those of ``materials/templates.json``: a
  cloze and four of the form ``"<instruction> Q: {input}\nA:"``, Yang et al.'s first five where they wrote
  them (marked ``yang``, checked against their ``instruction_dict.json``), ours elsewhere (``ours``). A
  template may hold the query more than once;
- ``shot1``: one ``" in: out;"`` example (the previous item in file order, wrapping round) before ``" query:"``;
- ``zero``: ``" query:"``, a zero-shot prompt (unpatched replies only);
- ``qa``: ``"Q: query\nA:"``, the zero-shot prompt of Pham et al. (2026) that head sets are patched into.

The study (``STUDY``) is the 47 tasks of Pham et al. Each task's items are shuffled once (seed 0) and cut
70/30 as they cut theirs: part ``A`` (training: heads, task words and means) and part ``B`` (test). Some
datasets list an item twice; a test item that repeats a training item exactly (same input and output) is
never patched (``copies_of_a``).

Task words (``materials/task_words.json``): for each version and task, the five templates with the task
words in brackets. A prompt token is a task word when it overlaps a bracketed span; the query and BOS
never are. ``tfidf`` covers every simple task with identification prompts (``scripts/task_words.py``, the
method of ``tfidf_words.tex``). ``pham`` holds Pham et al.'s own task words on the studied tasks whose five
instructions all contain them (``ith.pham``, a comparison outside ``VERSIONS``); ``yang`` covers the first 14
tasks under the old templates. A task without any version in ``VERSIONS`` is not identified yet
(``has_task_words``).
"""

from __future__ import annotations

import functools
import json
import re

import numpy as np

from ith import MATERIALS, YANG

TEMPLATES = tuple(f"inst{i}" for i in range(5))
SHOT1, ZERO, QA = "shot1", "zero", "qa"
WORDINGS = (*TEMPLATES, SHOT1, ZERO)  # the wordings of the behaviour runs (generated replies)
VERSIONS = ("tfidf",)  # sources of the task words of the study (``pham`` is compared apart, in ``ith.pham``)
SPLIT_SEED = 0
TEST_SHARE = 0.3  # share of a task's items in the test part, as in Pham et al.
CAP = 100  # prompts per template whose correctly answered items list the behaviour runs keep
BATCH = 20  # Yang et al.'s batch size
# Tasks whose answer is a letter or a word in a given case: their score keeps letter case, since ignoring it
# would count the input's own letter (or the input itself, for capitalize) as correct.
CASED = frozenset({"capitalize", "capitalize_first_letter", "capitalize_second_letter", "capitalize_last_letter",
                   "lowercase_first_letter", "lowercase_last_letter", "next_capital_letter"})


@functools.cache
def _materials() -> dict:
    """Every task's type, dataset folder and five templates with their origin, in display order."""
    out = json.loads((MATERIALS / "templates.json").read_text())
    yang = json.loads((YANG / "datasets" / "dataset_info" / "instruction_dict.json").read_text())
    for task, m in out.items():
        assert len(m["templates"]) == len(TEMPLATES) and all("{input}" in t for t in m["templates"]), task
        for i, (t, origin) in enumerate(zip(m["templates"], m["origin"])):
            assert origin in ("yang", "ours") and (origin == "ours" or yang[task][str(i)] == t), (task, i)
    return out


TASKS = tuple(_materials())
TYPES = {task: m["type"] for task, m in _materials().items()}
SIMPLE = tuple(t for t in TASKS if not TYPES[t].startswith("two-hop"))
# The 47 tasks of Pham et al. (2026), App. G (their code's task list): the simple tasks less sentiment, the
# three person tasks and three alphabetical-order tasks.
_PHAM = {"antonym", "capitalize", "capitalize_first_letter", "capitalize_last_letter", "capitalize_second_letter",
         "country-capital", "country-currency", "english-french", "english-german", "english-spanish",
         "landmark-country", "lowercase_first_letter", "lowercase_last_letter", "national_parks",
         "next_capital_letter", "next_item", "park-country", "present-past", "prev_item", "product-company",
         "singular-plural", "synonym", "word_length", "adjective_v_verb_3", "adjective_v_verb_5",
         "alphabetically_last_3", "animal_v_object_3", "animal_v_object_5", "choose_first_of_3",
         "choose_first_of_5", "choose_last_of_3", "choose_last_of_5", "choose_middle_of_3", "choose_middle_of_5",
         "color_v_animal_3", "color_v_animal_5", "concept_v_object_3", "concept_v_object_5",
         "conll2003_location", "conll2003_organization", "conll2003_person", "fruit_v_animal_3",
         "fruit_v_animal_5", "object_v_concept_3", "object_v_concept_5", "verb_v_adjective_3",
         "verb_v_adjective_5"}
STUDY = tuple(t for t in TASKS if t in _PHAM)
assert len(STUDY) == 47


@functools.cache
def _instructions() -> dict[str, list[str]]:
    path = MATERIALS / "instructions.json"
    return json.loads(path.read_text()) if path.exists() else {}


def template_text(task: str, wording: str) -> str:
    """The instruction template ``inst<k>`` of a task, with ``{input}`` where the query goes."""
    if task in _instructions():
        return _instructions()[task][TEMPLATES.index(wording)] + "\nQ: {input}\nA:"
    return _materials()[task]["templates"][TEMPLATES.index(wording)]


@functools.cache
def dataset(task: str) -> list[dict]:
    """The task's items in file order, less those whose input holds ``;`` or a line break."""
    path = YANG / "datasets" / _materials()[task]["folder"] / f"{task}.json"
    return [d for d in json.loads(path.read_text()) if ";" not in d["input"] and "\n" not in d["input"]]


def prompts(task: str, wording: str) -> tuple[list[str], list[str]]:
    """``(prompts, answers)`` for every item of ``task``, in file order; answers are ``" " + output``."""
    data = dataset(task)
    if wording == QA:
        return [f"Q: {d['input']}\nA:" for d in data], [" " + d["output"] for d in data]
    if wording == ZERO:
        return [" " + d["input"] + ":" for d in data], [" " + d["output"] for d in data]
    if wording == SHOT1:
        texts = [f" {data[i - 1]['input']}: {data[i - 1]['output']}; {data[i]['input']}:" for i in range(len(data))]
        return texts, [" " + d["output"] for d in data]
    text = template_text(task, wording)
    return [text.replace("{input}", d["input"]) for d in data], [" " + d["output"] for d in data]


@functools.cache
def split(task: str) -> dict[str, list[int]]:
    """Part ``A`` (training) and part ``B`` (test, ``TEST_SHARE`` of the items rounded up), ids sorted."""
    n = len(dataset(task))
    order = np.random.default_rng(SPLIT_SEED).permutation(n)
    cut = n - int(np.ceil(TEST_SHARE * n))
    return {"A": sorted(map(int, order[:cut])), "B": sorted(map(int, order[cut:]))}


def answer_token(tokenizer, prompt: str, answer: str) -> int:
    """The answer's first token in context: the first token of ``prompt + answer`` past those of ``prompt``
    (Pham et al.'s ``get_answer_id``)."""
    source = tokenizer(prompt).input_ids
    target = tokenizer(prompt + answer).input_ids
    assert target[:len(source)] == source and len(target) > len(source), (prompt, answer)
    return target[len(source)]


@functools.cache
def copies_of_a(task: str) -> frozenset[int]:
    """Test items that repeat a training item exactly (same input and output)."""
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
    assert text == template_text(task, template), (version, task, template)
    assert all("{input}" not in text[a:b] for a, b in spans), (version, task, template)
    return text, tuple(spans)


def versions(task: str) -> tuple[str, ...]:
    """The versions that give task words for ``task``, in ``VERSIONS`` order."""
    marked = json.loads((MATERIALS / "task_words.json").read_text())
    return tuple(v for v in VERSIONS if task in marked.get(v, {}))


def has_task_words(task: str) -> bool:
    """Whether some version gives task words for ``task``."""
    return bool(versions(task))


def task_word_mask(version: str, task: str, template: str, query: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Which tokens of the prompt ``template.format(input=query)`` are task words (tokenizer offsets given).

    Each span is shifted by the length the query adds at every ``{input}`` before it."""
    text, spans = task_word_spans(version, task, template)
    slots = [m.start() for m in re.finditer(re.escape("{input}"), text)]
    grow = len(query) - len("{input}")
    shifted = [(s + grow * sum(at < s for at in slots), e + grow * sum(at < s for at in slots)) for s, e in spans]
    return np.array([i > 0 and any(a < e and b > s for s, e in shifted) for i, (a, b) in enumerate(offsets)])
