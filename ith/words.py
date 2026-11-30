"""Task words from what the heads write (``tfidf_words.tex``).

Readings. Every head is read with J-head at the last token of each identification prompt of a task
(``identify.pool``, half A only) and its ``DEPTH`` best tokens are kept. A word counts once per (prompt, head)
when one of its token forms is among them. Per task, ``data/readings/<task>.npz`` keeps the word totals over
the identification prompts (``task``) and over the same items given as ``"Q: x\\nA:"``, one for each
identification prompt (``notask``). The 1,000 WikiText passages (``materials/wikitext.json``) are read the
same way into ``data/readings/wikitext.npz``.

Lists. A word's share on a set of prompts is its total over (prompts x heads). A task is compared with All
contrasts: per word, the largest of its share on WikiText, on the task's own items without instruction and
(averaged over tasks) on the other tasks' identification prompts. The score is the smooth TF-IDF
``s_t log(2 s_t / (s_t + s_c))`` for the words the heads decode on the task; the list is the ``LENGTH`` best.

Task words. A template word (letters or digits, a word by ``is_word``, outside the query) is a task word when
the list holds the word itself, lower-cased, or its first token decoded as a word. Every occurrence is marked.
"""

from __future__ import annotations

import functools
import json
import re
import time
import unicodedata

import numpy as np

from ith import DATA, LENS_KEY, MATERIALS, identify, tasks

DEPTH = 50  # tokens kept per head
LENGTH = 30  # words per list
STOP = frozenset("the and for with that this from are was were you your has have had not but its".split())
READINGS = DATA / "readings"
WIKITEXT = MATERIALS / "wikitext.json"
_WORD = re.compile(r"[^\W_]+")
_SLOT = "{input}"


def is_word(s: str) -> bool:
    """Letters of any script or digits only; three characters or more if it holds a Latin letter; not in STOP."""
    if not s or not s.isalnum() or s in STOP:
        return False
    latin = any(ch.isalpha() and unicodedata.name(ch, "").startswith("LATIN") for ch in s)
    return len(s) >= 3 or not latin


@functools.cache
def tokenizer():
    from transformers import AutoTokenizer

    from src.config import LENSES

    return AutoTokenizer.from_pretrained(LENSES[LENS_KEY].hf_model_id)


@functools.cache
def vocabulary() -> tuple[tuple[str, ...], np.ndarray]:
    """The words, in order of their first token id, and for every token id its word's index (-1: not a word)."""
    tok = tokenizer()
    index: dict[str, int] = {}
    word_of = np.full(len(tok), -1, dtype=np.int64)
    for i in range(len(tok)):
        s = tok.decode([i]).strip().lower()
        if is_word(s):
            word_of[i] = index.setdefault(s, len(index))
    return tuple(index), word_of


# ---- readings (GPU) --------------------------------------------------------------------------


def _top(lm, texts: list[str]) -> np.ndarray:
    """Every head's ``DEPTH`` best J-head tokens at the last token of each text, ``[texts, heads, DEPTH]``.

    Batches of ``tasks.BATCH`` in the given order. The cut is taken from a top-100 ranking, as for the lists
    of ``tfidf_words.tex``: bf16 logits often tie, and a smaller ``topk`` may break a tie at the cut otherwise."""
    import torch

    from src.readout import all_heads_transported

    ids = [lm.tokenizer(t).input_ids for t in texts]
    n_layers = lm.spec.n_layers
    out = np.zeros((len(ids), n_layers * lm.spec.n_heads, DEPTH), dtype=np.int32)
    with torch.no_grad():
        for b in range(0, len(ids), tasks.BATCH):
            z = lm.last_z(ids[b:b + tasks.BATCH])
            for r in range(z.shape[0]):
                vec = torch.cat([all_heads_transported(lm.jz[l], z[r, l], lm.spec, arm="jhead")
                                 for l in range(n_layers)])
                out[b + r] = lm.model.unembed(vec).float().topk(100, dim=-1).indices[:, :DEPTH].cpu().numpy()
    return out


def _totals(top: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """Word totals: a word counts once per (text, head) that holds one of its tokens, times the text's weight."""
    words, word_of = vocabulary()
    w = np.sort(word_of[top.astype(np.int64)], axis=-1)
    first = np.ones_like(w, dtype=bool)
    first[..., 1:] = w[..., 1:] != w[..., :-1]
    keep = first & (w >= 0)
    wt = None if weight is None else np.broadcast_to(weight[:, None, None], w.shape)[keep].astype(np.float64)
    return np.rint(np.bincount(w[keep], weights=wt, minlength=len(words))).astype(np.int64)


def read(lm, task: str) -> None:
    """The task's readings: identification prompts (batched within each template) and their items without
    instruction (batched in item order, each counted once per identification prompt)."""
    path = READINGS / f"{task}.npz"
    if path.exists():
        return
    start = time.time()
    keys, data = identify.pool(task), tasks.dataset(task)
    texts = {w: tasks.prompts(task, w)[0] for w in tasks.TEMPLATES}
    used = list(dict.fromkeys(w for w, _ in keys))
    top = np.concatenate([_top(lm, [texts[w][i] for w2, i in keys if w2 == w]) for w in used])
    items = sorted({i for _, i in keys})
    count = np.array([sum(i == j for _, j in keys) for i in items])
    notask = _top(lm, [f"Q: {data[i]['input']}\nA:" for i in items])
    READINGS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, task=_totals(top), notask=_totals(notask, count), prompts=len(keys),
                        heads=top.shape[1], words=len(vocabulary()[0]))
    print(f"readings {task}: {len(keys)} prompts, {len(items)} items without instruction "
          f"({time.time() - start:.0f} s)", flush=True)


def read_wikitext(lm) -> None:
    path = READINGS / "wikitext.npz"
    if path.exists():
        return
    passages = json.loads(WIKITEXT.read_text())
    texts = [p["text"] for p in passages]
    assert [len(lm.tokenizer(t).input_ids) for t in texts] == [p["n_tokens"] for p in passages]
    top = _top(lm, texts)
    READINGS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, total=_totals(top), prompts=len(texts), heads=top.shape[1],
                        words=len(vocabulary()[0]))
    print(f"readings wikitext: {len(texts)} passages", flush=True)


# ---- lists and task words (CPU) --------------------------------------------------------------


def _share(path, key: str) -> np.ndarray:
    d = np.load(path)
    assert int(d["words"]) == len(vocabulary()[0]), path
    return d[key] / (int(d["prompts"]) * int(d["heads"]))


def lists(members: list[str]) -> dict[str, list[tuple[str, float]]]:
    """Each member's ``LENGTH`` best words against All contrasts, the other tasks being the other members."""
    words = vocabulary()[0]
    text = _share(READINGS / "wikitext.npz", "total")
    task = {t: _share(READINGS / f"{t}.npz", "task") for t in members}
    notask = {t: _share(READINGS / f"{t}.npz", "notask") for t in members}
    total = np.sum([task[t] for t in members], axis=0)
    out = {}
    for t in members:
        other = (total - task[t]) / (len(members) - 1)
        c = np.maximum.reduce([text, notask[t], other])
        s = task[t]
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(s > 0, s * np.log(2 * s / (s + c)), -np.inf)
        order = [i for i in np.argsort(-score, kind="stable")[:LENGTH] if np.isfinite(score[i])]
        out[t] = [(words[i], float(score[i])) for i in order]
    return out


def template_words(task: str, wording: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """The words of a template outside the query: (start, end, forms), the forms being the word lower-cased
    and, when it is a word of its own, its first token decoded (the query filled in from the first item)."""
    tpl = tasks.template_text(task, wording)
    query = tasks.dataset(task)[0]["input"]
    slots = [m.start() for m in re.finditer(re.escape(_SLOT), tpl)]
    grow = len(query) - len(_SLOT)
    enc = tokenizer()(tpl.replace(_SLOT, query), return_offsets_mapping=True, add_special_tokens=False)
    out = []
    for m in _WORD.finditer(tpl):
        if any(m.start() < at + len(_SLOT) and m.end() > at for at in slots):
            continue
        word = m.group(0).lower()
        if not is_word(word):
            continue
        shift = grow * sum(at < m.start() for at in slots)
        a, b = m.start() + shift, m.end() + shift
        first = next((tokenizer().decode([i]).strip().lower()
                      for i, (x, y) in zip(enc.input_ids, enc.offset_mapping) if x < b and y > a), None)
        forms = (word,) + ((first,) if first and first != word and is_word(first) else ())
        out.append((m.start(), m.end(), forms))
    return out


def marked(task: str, words: list[str]) -> list[str]:
    """The five templates with their task words in brackets."""
    held = set(words)
    out = []
    for w in tasks.TEMPLATES:
        tpl, pieces, last = tasks.template_text(task, w), [], 0
        for a, b, forms in template_words(task, w):
            if held & set(forms):
                pieces += [tpl[last:a], "[", tpl[a:b], "]"]
                last = b
        out.append("".join(pieces) + tpl[last:])
    return out
