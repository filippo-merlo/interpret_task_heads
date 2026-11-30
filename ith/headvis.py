"""HeadVis on our own prompts: what attention heads attend to, and what they write.

Neuronpedia's HeadVis (e.g. neuronpedia.org/llama3.1-8b-it/head/25/7) gives each head a few
attention scores and the corpus sequences it attends most strongly on. Here the same kind
of data comes from live passes over prompts we choose, for every head at once, plus the
full pattern of a few chosen heads, and what every head of an identified set writes (on the
prompts, at the mean that is patched in, or on other tasks). Exploration only: no number here is a
result.

Attention weights exist only under eager attention, so :func:`scan` switches the model to
eager for its pass and back afterwards; the readouts (:func:`readouts`) use the normal
pass, as the runs do. Every score skips the first query (BOS can attend only to itself),
and "max" scores skip the BOS key, where most heads park most of their attention.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ith import READOUTS
from ith.model import eager

# Per-head scores on a prompt, in the order of the tables. ``induction`` is undefined
# (NaN) on a prompt with no repeated token.
SCORES = {
    "bos": "mean attention on BOS",
    "prev": "mean attention on the previous token (queries from the 3rd token on)",
    "self": "mean attention on the query token itself",
    "induction": "mean attention on the token after an earlier copy of the query token",
    "entropy": "mean entropy of a query's attention, over log(number of keys)",
    "distance": "mean distance from a query to its most-attended non-BOS key",
    "max": "largest attention any query pays to a non-BOS key",
}
INDUCTION_LENGTH = 50  # random tokens per half of the repeated sequence
INDUCTION_SEQUENCES = 8


@dataclass
class Scan:
    """One prompt's pass: per-head scores and the chosen heads' attention."""

    ids: list[int]
    tokens: list[str]
    scores: pd.DataFrame  # layer, head, one column per SCORES key
    # (layer, head) -> per query: largest attention to a non-BOS key, and that key;
    # per key: largest attention from a later query, and that query.
    query_max: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]
    key_max: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]
    patterns: dict[tuple[int, int], np.ndarray]  # [query, key], with ``patterns=True`` only


def parse_heads(text: str) -> list[tuple[int, int]]:
    """``"L25H7, L13H22"`` (or ``"25.7 13.22"``) -> ``[(25, 7), (13, 22)]``."""
    import re

    return [(int(l), int(h)) for l, h in re.findall(r"L?(\d+)\s*[Hh.:/]\s*(\d+)", text)]


def head_label(layer: int, head: int) -> str:
    return f"L{layer}H{head}"


SHARED = "shared"  # the key of the shared set (``ith.shared``) among the tasks of ``set_data``


def set_data() -> dict[str, dict[str, dict]]:
    """Per task and version (``results/heads/<task>.json``): every head's LRP-T score (``score``, index
    ``layer * n_heads + head``) and the sets (``sets``, size -> heads). Under ``SHARED``, the shared set
    (``results/shared/heads.json``) with the mean score over its tasks, when it exists."""
    from ith.identify import HEADS
    from ith.shared import SETS

    def entry(data):
        return {"score": np.asarray(data["score"]),
                "sets": {int(n): [tuple(h) for h in heads] for n, heads in data["sets"].items()}}

    out = {}
    if SETS.exists():
        shared = json.loads(SETS.read_text())
        out[SHARED] = {shared["version"]: entry(shared)}
    for path in sorted(HEADS.glob("*.json")):
        out[path.stem] = {version: entry(data) for version, data in json.loads(path.read_text())["versions"].items()}
    return out


def head_sets() -> dict[str, list[tuple[int, int]]]:
    """The identified sets, keyed ``task/version/size``."""
    return {f"{task}/{version}/{n}": heads for task, by_version in set_data().items()
            for version, data in by_version.items() for n, heads in data["sets"].items()}


def token_strings(tokenizer, ids: list[int]) -> list[str]:
    return [tokenizer.decode([i]) for i in ids]


@torch.no_grad()
def scan(lm, ids: list[int], heads: list[tuple[int, int]] = (), *, patterns: bool = False) -> Scan:
    """Scores of every head on one prompt, and the attention of ``heads``.

    A hook on each layer's attention reduces its weights ``[1, n_heads, T, T]`` to the
    scores at once and drops them, so a long prompt never holds more than one layer's.
    """
    n = len(ids)
    if n < 3:
        raise ValueError("a prompt needs at least 3 tokens (BOS included)")
    device = lm.device
    tok = torch.tensor(ids, device=device)
    q = torch.arange(n, device=device)
    # Induction keys: j is an induction key of query i when the token before j equals
    # token i (an earlier copy) -- j - 1 < i, so j <= i.
    induct = torch.zeros(n, n, dtype=torch.bool, device=device)
    induct[:, 1:] = tok[:, None] == tok[None, :-1]
    induct &= q[None, :] <= q[:, None]
    has_copy = induct[1:].any(-1)
    wanted = {}
    for layer, head in heads:
        wanted.setdefault(layer, []).append(head)
    rows, query_max, key_max, kept = [], {}, {}, {}

    def hook(layer):
        def fn(module, args, output):
            a = output[1][0].float()  # [n_heads, T, T]
            body = a[:, 1:]  # queries 1..T-1, which see 2..T keys
            n_keys = torch.arange(2, n + 1, device=device).float()
            ent = -(body * body.clamp_min(1e-12).log()).sum(-1) / n_keys.log()
            no_bos = a[:, :, 1:]  # [n_heads, T, T-1]: keys 1..T-1
            best, where = no_bos[:, 1:].max(-1)
            ind = (body * induct[1:]).sum(-1)
            scores = {
                "bos": body[..., 0].mean(-1),
                "prev": a[:, q[2:], q[2:] - 1].mean(-1),
                "self": a.diagonal(dim1=1, dim2=2)[:, 1:].mean(-1),
                "induction": ind[:, has_copy].mean(-1) if has_copy.any() else ind[:, 0] * float("nan"),
                "entropy": ent.mean(-1),
                "distance": (q[1:][None] - (where + 1)).float().mean(-1),
                "max": best.amax(-1),
            }
            table = torch.stack(list(scores.values()), dim=1).cpu().numpy()
            for h in range(a.shape[0]):
                rows.append((layer, h, *table[h]))
            for h in wanted.get(layer, []):
                qm, qa = no_bos[h].max(-1)  # query -> its strongest non-BOS key
                km, ka = no_bos[h, 1:].max(0)  # non-BOS key -> its strongest query
                query_max[(layer, h)] = (qm.cpu().numpy(), qa.cpu().numpy() + 1)
                key_max[(layer, h)] = (np.concatenate([[np.nan], km.cpu().numpy()]),
                                       np.concatenate([[0], ka.cpu().numpy() + 1]))
                if patterns:
                    kept[(layer, h)] = a[h].cpu().numpy()
            return output[0], None
        return fn

    handles = [lm.model.layers[l].self_attn.register_forward_hook(hook(l)) for l in range(lm.spec.n_layers)]
    try:
        with eager(lm.hf):
            lm.model.hf_model(input_ids=tok[None], use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    frame = (pd.DataFrame(rows, columns=["layer", "head", *SCORES]).astype({k: float for k in SCORES})
             .sort_values(["layer", "head"], ignore_index=True))
    return Scan(ids, token_strings(lm.tokenizer, ids), frame, query_max, key_max, kept)


def induction_scores(lm, *, seed: int = 0) -> pd.DataFrame:
    """Every head's induction score on repeated random tokens, as Neuronpedia's.

    BOS, then ``INDUCTION_LENGTH`` distinct random tokens, then the same tokens again; the
    score is the mean attention from the second copy of a token to the token after its
    first copy, averaged over ``INDUCTION_SEQUENCES`` sequences.
    """
    rng = np.random.default_rng(seed)
    bos = lm.tokenizer.bos_token_id
    frames = []
    for _ in range(INDUCTION_SEQUENCES):
        half = rng.choice(np.arange(1000, 30000), INDUCTION_LENGTH, replace=False).tolist()
        frames.append(scan(lm, [bos, *half, *half]).scores[["layer", "head", "induction"]])
    return pd.concat(frames).groupby(["layer", "head"], as_index=False).mean()


@torch.no_grad()
def readouts(lm, ids: list[int], position: int, heads: list[tuple[int, int]], *, k: int = 10,
             target: int | None = None) -> pd.DataFrame:
    """Logit-head and J-head top-``k`` tokens of ``heads`` at ``position``, from the normal pass.

    With ``target``, also that token's rank (0 = top) under each readout.
    """
    from src.readout import all_heads_transported

    z = lm.states(ids, [position])[0]
    rows = []
    for layer in sorted({l for l, _ in heads}):
        for readout in READOUTS:
            vectors = all_heads_transported(lm.jz[layer], z[layer], lm.spec, arm=readout, w_o=lm.w_o[layer])
            logits = lm.model.unembed(vectors).float()
            top = logits.topk(k, dim=-1).indices.tolist()
            for _, head in [(l, h) for l, h in heads if l == layer]:
                row = {"head": head_label(layer, head), "readout": readout,
                       "top tokens": " | ".join(repr(lm.tokenizer.decode([t])) for t in top[head])}
                if target is not None:
                    row["target rank"] = int((logits[head] > logits[head, target]).sum())
                rows.append(row)
    return pd.DataFrame(rows)


def word_tokens(tokenizer, word: str, *, variants: bool = True) -> tuple[list[int], str]:
    """The token ids that stand for ``word``, and a note when it is not one token.

    With ``variants``, every single-token form among the word as typed, lower-case and
    capitalised, each with and without a leading space (``"cold"``, ``" cold"``,
    ``" Cold"``, ...). Without, the word exactly as typed. When no form is one token, the
    first token of the word as typed.
    """
    w = word.strip()
    forms = (dict.fromkeys(f for base in (w, w.lower(), w.capitalize()) for f in (" " + base, base))
             if variants else [word])
    ids = []
    for form in forms:
        enc = tokenizer(form, add_special_tokens=False).input_ids
        if len(enc) == 1 and enc[0] not in ids:
            ids.append(enc[0])
    if ids:
        return ids, ""
    enc = tokenizer(word, add_special_tokens=False).input_ids
    return enc[:1], f"{word!r} is {len(enc)} tokens, so only its first, {tokenizer.decode(enc[:1])!r}, is ranked."


@torch.no_grad()
def word_ranks(lm, ids: list[int], targets: list[int], *, last_only: bool = True) -> pd.DataFrame:
    """Every head's rank (0 = top) of ``targets`` under the Logit-head and J-head readouts.

    At the last token, or at every position but BOS. With several targets (the variants of
    :func:`word_tokens`), the best rank among them. The arithmetic is :func:`readouts`'s,
    all layers' heads unembedded in one call per position and readout.
    """
    from src.readout import all_heads_transported

    positions = [len(ids) - 1] if last_only else list(range(1, len(ids)))
    n_layers, n_heads = lm.spec.n_layers, lm.spec.n_heads
    ranks = {r: [] for r in READOUTS}
    for z in lm.states(ids, positions):
        for readout in READOUTS:
            vectors = torch.cat([all_heads_transported(lm.jz[l], z[l], lm.spec, arm=readout, w_o=lm.w_o[l])
                                 for l in range(n_layers)])
            logits = lm.model.unembed(vectors).float()  # [n_layers * n_heads, vocab]
            best = torch.stack([(logits > logits[:, [t]]).sum(-1) for t in targets]).amin(0)
            ranks[readout].append(best.cpu().numpy())
    n = len(positions)
    return pd.DataFrame({"position": np.repeat(positions, n_layers * n_heads),
                         "layer": np.tile(np.repeat(np.arange(n_layers), n_heads), n),
                         "head": np.tile(np.arange(n_heads), n_layers * n),
                         **{r: np.concatenate(ranks[r]) for r in READOUTS}})


def word_heads(ranks: pd.DataFrame, k: int) -> pd.DataFrame:
    """Per head, from :func:`word_ranks` rows: the share of rows with the word in the top
    ``k`` (``<readout> share``) and the median rank (``<readout> median``), per readout."""
    keys = [ranks["layer"], ranks["head"]]
    share = ranks[list(READOUTS)].lt(k).groupby(keys).mean().add_suffix(" share")
    median = ranks[list(READOUTS)].groupby(keys).median().add_suffix(" median")
    return share.join(median).reset_index()


DECODE_CHUNK = 512  # positions unembedded at once


@torch.no_grad()
def decode(lm, ids: list[int], head: tuple[int, int], *, k: int = 10) -> dict[str, np.ndarray]:
    """Logit-head and J-head top-``k`` token ids of ``head`` at every position, ``[T, k]`` each.

    From the normal pass (:meth:`LM.states`), with the arithmetic of
    ``all_heads_transported`` restricted to one head: the head's columns of ``W_O`` (or of
    ``J^z``) times its slice of ``z``, in float32, through ``model.unembed``.
    """
    from src.heads import COMPUTE_DTYPE

    layer, h = head
    cols = lm.spec.head_slice(h)
    z = torch.stack([s[layer] for s in lm.states(ids, list(range(len(ids))))])[:, cols].to(COMPUTE_DTYPE)
    out = {}
    for readout in READOUTS:
        matrix = (lm.w_o[layer] if readout == "logithead" else lm.jz[layer]).to(COMPUTE_DTYPE)[:, cols]
        out[readout] = np.concatenate([
            lm.model.unembed(z[i:i + DECODE_CHUNK] @ matrix.T).float().topk(k, dim=-1).indices.cpu().numpy()
            for i in range(0, len(ids), DECODE_CHUNK)])
    return out


def top_decoded(decodes: list[dict[str, np.ndarray]], tokenizer, *, last_only: bool = True,
                n: int = 15) -> dict[str, pd.DataFrame]:
    """Per readout, the tokens most often in the head's top-``k``, over prompts (at the last
    token) or over every position but BOS. ``share``: of the prompts (positions) counted."""
    out = {}
    for readout in READOUTS:
        tops = [d[readout][-1:] if last_only else d[readout][1:] for d in decodes]
        ranks = pd.DataFrame([(int(t), r) for top in tops for row in top for r, t in enumerate(row)],
                             columns=["id", "rank"])
        frame = (ranks.groupby("id").agg(count=("rank", "size"), mean_rank=("rank", "mean")).reset_index()
                 .sort_values(["count", "mean_rank"], ascending=[False, True]).head(n))
        frame.insert(0, "token", [tokenizer.decode([i]) for i in frame["id"]])
        frame["share"] = frame["count"] / sum(len(top) for top in tops)
        out[readout] = frame.drop(columns="id").reset_index(drop=True)
    return out


def top_tokens(scans: list[Scan], head: tuple[int, int], *, side: str, n: int = 15,
               unique: bool = False) -> pd.DataFrame:
    """The (query or key) tokens with the largest non-BOS attention for ``head``, over ``scans``.

    ``side="key"``: tokens most attended to; ``side="query"``: tokens that attend most. Each
    row gives the other end of that strongest link. With ``unique``, a token string appears
    once, at its largest value.
    """
    rows = []
    for p, s in enumerate(scans):
        if head not in s.query_max:
            continue
        value, other = (s.key_max if side == "key" else s.query_max)[head]
        for pos in range(1, len(s.ids)):
            if np.isnan(value[pos]):
                continue
            rows.append({"prompt": p, side: s.tokens[pos], "position": pos, "attention": float(value[pos]),
                         "query" if side == "key" else "key": s.tokens[int(other[pos])],
                         "other position": int(other[pos])})
    frame = pd.DataFrame(rows)
    if not len(frame):
        return frame
    frame = frame.sort_values("attention", ascending=False)
    if unique:
        frame = frame.drop_duplicates(side)
    return frame.head(n).reset_index(drop=True)


def chips_html(frame: pd.DataFrame, side: str) -> str:
    """Tokens from :func:`top_tokens` as shaded chips; hovering one shows the other end."""
    import html

    other = "query" if side == "key" else "key"
    chips = [f'<span title="prompt {r["prompt"]}, @{r["position"]}; {other} {html.escape(repr(r[other]))}'
             f' @{r["other position"]}" style="display:inline-block;margin:2px;padding:1px 6px;border-radius:4px;'
             f'background:rgba(42,120,214,{min(r["attention"], 1):.3f});font-family:ui-monospace,monospace;'
             f'font-size:12px;white-space:pre">{html.escape(repr(r[side])[1:-1])}'
             f' <b>{r["attention"]:.2f}</b></span>' for r in frame.to_dict("records")]
    return '<div style="display:flex;flex-wrap:wrap;gap:2px">' + ("".join(chips) or "<i>none</i>") + "</div>"


def decoded_chips_html(frame: pd.DataFrame) -> str:
    """Tokens from :func:`top_decoded` as chips shaded by their share; hover for count and rank."""
    import html

    chips = [f'<span title="in the top {r["count"]} times ({r["share"]:.0%}); mean rank {r["mean_rank"]:.1f}" '
             f'style="display:inline-block;margin:2px;padding:1px 6px;border-radius:4px;'
             f'background:rgba(42,120,214,{min(r["share"], 1):.3f});font-family:ui-monospace,monospace;'
             f'font-size:12px;white-space:pre">{html.escape(repr(r["token"])[1:-1])}'
             f' <b>{r["share"]:.0%}</b></span>' for r in frame.to_dict("records")]
    return '<div style="display:flex;flex-wrap:wrap;gap:2px">' + ("".join(chips) or "<i>none</i>") + "</div>"


# ---- head sets: what every head of a set writes, on one task or several ---------------------------
#
# The readouts end in the model's final norm, which undoes any scale, so the mean decodes as the vector that
# stage 3 adds (``patch.SCALE`` times the mean) does.

TIE_CUT = 100  # a top-k is cut from a top-100 ranking, as in the task-word readings (bf16 logits tie)
_KEPT: dict = {}  # task_states and patched_mean results, kept for the kernel's life
_KEPT_MAX = 400
MARKS = {"prompt": "outline:2px solid #eb6834;outline-offset:-2px",  # a word of the prompt task's list
         "set": "outline:2px dashed #eb6834;outline-offset:-2px"}  # a word of the set task's list


def task_lists() -> dict[str, frozenset[str]]:
    """Each task's list of task words (``materials/word_lists.json``, the method of ``tfidf_words.tex``)."""
    from ith import MATERIALS

    data = json.loads((MATERIALS / "word_lists.json").read_text())["tasks"]
    return {task: frozenset(w for w, _ in d["words"]) for task, d in data.items()}


def token_word(token: int) -> str | None:
    """The word a token id stands for under the task-word rule (``ith.words``), or None."""
    from ith import words

    vocab, word_of = words.vocabulary()
    return vocab[word_of[token]] if word_of[token] >= 0 else None


def _keep(key, make):
    if key not in _KEPT:
        if len(_KEPT) >= _KEPT_MAX:
            _KEPT.clear()
        _KEPT[key] = make()
    return _KEPT[key]


@torch.no_grad()
def last_states(lm, ids: list[list[int]]) -> torch.Tensor:
    """``z`` at the last token of each prompt, ``[prompts, n_layers, d_source]``, in batches of ``tasks.BATCH``
    as the identification readings."""
    from ith import tasks

    return torch.cat([lm.last_z(ids[b:b + tasks.BATCH]) for b in range(0, len(ids), tasks.BATCH)])


def task_states(lm, task: str, wording: str, first: int, count: int) -> torch.Tensor | None:
    """:func:`last_states` of a task's items ``first, ..., first + count - 1`` (file order) under ``wording``,
    on the CPU; None when the task has no item there."""
    from ith import tasks

    def make():
        texts = tasks.prompts(task, wording)[0][first:first + count]
        return last_states(lm, [lm.tokenizer(t).input_ids for t in texts]).cpu() if texts else None

    return _keep(("states", task, wording, first, count), make)


def patched_mean(lm, task: str) -> tuple[torch.Tensor | None, int]:
    """The task's mean ``z``, the one stage 3 adds to the heads (``patch.mean_z``), as ``[1, n_layers,
    d_source]``, and how many prompts it averages; None and 0 for a task that is not studied."""
    from ith import patch, ranks

    def make():
        if not ranks.studied(task):
            return None, 0
        n, mean = patch.mean_z(lm, task)
        return mean[None], n

    return _keep(("mean", task), make)


@torch.no_grad()
def set_top(lm, z: torch.Tensor, heads: list[tuple[int, int]], readout: str, k: int = 10
            ) -> dict[tuple[int, int], np.ndarray]:
    """Each head's top-``k`` token ids under ``readout`` for every row of ``z`` (``[rows, n_layers,
    d_source]``), ``[rows, k]`` per head: ``all_heads_transported`` per row, then only ``heads`` unembedded."""
    from src.readout import all_heads_transported

    out = {}
    for layer in sorted({l for l, _ in heads}):
        hs = sorted(h for l, h in heads if l == layer)
        vectors = torch.cat([all_heads_transported(lm.jz[layer], z[r, layer].to(lm.device), lm.spec, arm=readout,
                                                   w_o=lm.w_o[layer])[hs] for r in range(len(z))])
        top = torch.cat([lm.model.unembed(vectors[i:i + DECODE_CHUNK]).float().topk(TIE_CUT, dim=-1).indices[:, :k]
                         for i in range(0, len(vectors), DECODE_CHUNK)])
        top = top.view(len(z), len(hs), k).cpu().numpy()
        for j, h in enumerate(hs):
            out[(layer, h)] = top[:, j]
    return out


def token_shares(top: np.ndarray, n: int | None = None) -> pd.DataFrame:
    """The tokens of top-k rows ``[rows, k]``: the rows holding each (``count``, ``share``) and its mean rank
    there (0 = top), most frequent first."""
    rows, k = top.shape
    frame = pd.DataFrame({"id": top.ravel().astype(int), "rank": np.tile(np.arange(k), rows)})
    frame = (frame.groupby("id").agg(count=("rank", "size"), mean_rank=("rank", "mean")).reset_index()
             .sort_values(["count", "mean_rank"], ascending=[False, True]))
    frame["share"] = frame["count"] / rows
    return (frame if n is None else frame.head(n)).reset_index(drop=True)


def list_hits(top: np.ndarray, words: frozenset[str]) -> np.ndarray:
    """Per row of top-k token ids ``[rows, k]``: whether some token stands for a word of ``words``."""
    return np.array([any(token_word(int(t)) in words for t in row) for row in top], dtype=bool)


def _chip(token: str, shade: float, label: str, title: str, mark: str | None = None, size: int = 12) -> str:
    import html

    style = (f"display:inline-block;margin:2px;padding:1px 6px;border-radius:4px;"
             f"background:rgba(42,120,214,{min(max(shade, 0.0), 1.0):.3f});font-family:ui-monospace,monospace;"
             f"font-size:{size}px;white-space:pre;{MARKS.get(mark, '')}")
    return (f'<span title="{html.escape(title)}" style="{style}">{html.escape(repr(token)[1:-1])}'
            + (f" <b>{label}</b>" if label else "") + "</span>")


def list_marker(lists: dict[str, frozenset[str]], prompt_task: str | None, set_task: str | None):
    """word -> "prompt" (in the prompt task's list), "set" (in the set task's list), or None."""
    own = lists.get(prompt_task, frozenset())
    other = lists.get(set_task, frozenset()) if set_task != prompt_task else frozenset()
    return lambda w: None if w is None else "prompt" if w in own else "set" if w in other else None


def _chips(top: np.ndarray, tokenizer, marker, n: int, size: int = 12, unit: str = "prompts") -> str:
    """Chips for the ``n`` most frequent tokens of ``top`` ``[rows, k]``: shaded by share, or with one row by
    rank (and in rank order, unlabelled)."""
    rows, k = top.shape
    chips = []
    for r in token_shares(top, n).itertuples():
        word = token_word(int(r.id))
        if rows == 1:
            shade, label, title = 1 - r.mean_rank / k, "", f"rank {int(r.mean_rank)} (0 = top)"
        else:
            shade, label = r.share, f"{r.share:.0%}"
            title = f"in the top {k} on {r.count} of {rows} {unit}; mean rank {r.mean_rank:.1f} (0 = top)"
        mark = marker(word)
        if mark:
            title += f"; '{word}' is on the {'prompt' if mark == 'prompt' else 'set'} task's list"
        chips.append(_chip(tokenizer.decode([int(r.id)]), shade, label, title, mark, size))
    return '<div style="display:flex;flex-wrap:wrap;gap:1px">' + ("".join(chips) or "<i>none</i>") + "</div>"


def ordered_heads(heads: list[tuple[int, int]], score: np.ndarray, n_heads: int, by: str = "score"
                  ) -> list[tuple[int, int]]:
    """``heads`` by LRP-T score (best first; ties to the lower layer, then head) or by layer and head."""
    if by == "layer":
        return sorted(heads)
    return sorted(heads, key=lambda lh: (-score[lh[0] * n_heads + lh[1]], lh))


def lrp_ranks(score: np.ndarray, n_heads: int) -> dict[tuple[int, int], int]:
    """Every head's LRP-T rank (1 = best), as ``identify``: ties to the lower layer, then head."""
    order = sorted(range(len(score)), key=lambda i: (-score[i], i))
    return {divmod(i, n_heads): r + 1 for r, i in enumerate(order)}


_TABLE_CSS = ("border-collapse:collapse;font-size:12px;width:100%",
              "text-align:left;padding:3px 6px;border-bottom:1px solid rgba(128,128,128,.45);"
              "font-weight:600;white-space:nowrap;vertical-align:bottom",
              "padding:2px 6px;border-bottom:1px solid rgba(128,128,128,.2);vertical-align:middle;"
              "white-space:nowrap")


def set_panel_html(tops: dict[tuple[int, int], np.ndarray], heads: list[tuple[int, int]], score: np.ndarray,
                   n_heads: int, k: int, tokenizer, *, lists: dict[str, frozenset[str]], prompt_task: str | None,
                   set_task: str, n_chips: int | None = None, unit: str = "prompts") -> tuple[str, str, str]:
    """The set view: chips pooled over the set, a table of each head's ``n_chips`` (by default ``k``) most
    frequent top tokens in the order of ``heads``, and a line on which list the outlines and the task-word
    column use."""
    n_chips = n_chips or k
    marker = list_marker(lists, prompt_task, set_task)
    ref_task = prompt_task if prompt_task in lists else set_task if set_task in lists else None
    words = lists.get(ref_task, frozenset())
    ranks = lrp_ranks(score, n_heads)
    rows = len(next(iter(tops.values())))
    pooled = np.concatenate([tops[h] for h in heads])
    hits = {h: list_hits(tops[h], words).mean() for h in heads}
    if rows == 1:
        n_hit = sum(v > 0 for v in hits.values())
        line = f"{n_hit} of {len(heads)} heads have a word of {ref_task}'s list in their top {k}."
    else:
        n_hit = sum(v >= 0.5 for v in hits.values())
        line = (f"{n_hit} of {len(heads)} heads have a word of {ref_task}'s list in their top {k} "
                f"on at least half the {unit}.")
    summary = (_chips(pooled, tokenizer, marker, 30, unit="head readouts")
               + (f'<div style="font-size:12px;opacity:.8;margin-top:4px">{line}</div>' if ref_task else ""))
    table, th, td = _TABLE_CSS
    head_cells = ["LRP-T rank", "head", "LRP-T score", f"task words<br>({ref_task or '—'})",
                  f"top {k} tokens" + (f" (the {n_chips} most frequent)" if rows > 1 and n_chips != k else "")]
    body = []
    for h in heads:
        hit = "—" if not ref_task else (f"{hits[h]:.0%}" if rows > 1 else ("yes" if hits[h] else "no"))
        cells = [str(ranks[h]), head_label(*h), f"{score[h[0] * n_heads + h[1]]:.2e}", hit,
                 _chips(tops[h], tokenizer, marker, n_chips, unit=unit)]
        body.append("<tr>" + "".join(f'<td style="{td}">{c}</td>' for c in cells) + "</tr>")
    html_table = (f'<table style="{table}"><thead><tr>' + "".join(f'<th style="{th}">{c}</th>' for c in head_cells)
                  + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>")
    legend = ("Outlined tokens are words of a task list: solid, the prompt task's"
              + (f" ({prompt_task})" if prompt_task else "")
              + (f"; dashed, the set task's ({set_task})" if set_task != prompt_task and set_task in lists else "")
              + ".")
    return summary, html_table, legend


def across_html(columns: list[tuple[str, str, dict | None]], heads: list[tuple[int, int]], k: int, tokenizer, *,
                lists: dict[str, frozenset[str]], set_task: str, n_chips: int = 3) -> str:
    """Heads (rows, in the order given) by tasks (columns): each cell the head's ``n_chips`` most frequent top-k
    tokens on that task, outlined when they stand for a word of that task's list. ``columns``: (task, a note
    on its prompts, ``set_top`` result or None)."""
    import html

    table, th, td = _TABLE_CSS
    head_row = [f'<th style="{th}">head</th>']
    for task, note, tops in columns:
        words = lists.get(task)
        if tops is not None and words:
            share = np.concatenate([list_hits(tops[h], words) for h in heads]).mean()
            note += f"<br>task words {share:.0%}"
        star = " ★" if task == set_task else ""
        head_row.append(f'<th style="{th}" title="{html.escape(task)}">{html.escape(task)}{star}<br>'
                        f'<span style="font-weight:400;opacity:.75">{note}</span></th>')
    body = []
    for h in heads:
        cells = [f'<td style="{td}"><b>{head_label(*h)}</b></td>']
        for task, _, tops in columns:
            if tops is None:
                cells.append(f'<td style="{td}">—</td>')
                continue
            marker = list_marker(lists, task, task)
            cells.append(f'<td style="{td};min-width:150px">{_chips(tops[h], tokenizer, marker, n_chips, size=11)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div style="overflow-x:auto"><table style="{table}"><thead><tr>{"".join(head_row)}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


# ---- sums of heads: added head outputs, read with J-head or Logit-head -------------------------------
#
# A head's readout vector is its slice of z times its columns of J^z (J-head) or W_O (Logit-head). Vectors of
# several heads, each times a coefficient, are added and the sum goes through the final norm and the
# unembedding, as any readout. The norm only rescales (by 1/rms of the sum) before its gain g, so the sum's
# logit of a token t is exactly the sum over terms of (w_t * g) . v_i / rms(sum): what each term adds.

_TERM = re.compile(r"(?P<sign>[+-])?\s*(?:(?P<coef>\d+(?:\.\d*)?|\.\d+)\s*\*?\s*)?"
                   r"(?P<what>L\d+\s*H\d+|set\b|[\w\-]+/\w+/\d+)(?:\s*@\s*(?P<src>[\w\-]+))?", re.IGNORECASE)
_SEPARATORS = " \t\n,;"
LOGIT_CHUNK = 16384  # vocabulary rows multiplied at once in float32


def _term_label(coef: float, name: str, source: str | None) -> str:
    size = "" if abs(coef) == 1 else f"{abs(coef):g} "
    return ("−" if coef < 0 else "+") + f" {size}{name}" + (f" @ {source}" if source else "")


def parse_terms(text: str, *, sets: dict[str, list], current: list[tuple[int, int]], n_layers: int,
                n_heads: int) -> tuple[list[dict], str]:
    """The terms of a sum: each a signed coefficient (1 by default), then a head (``L13H22``), ``set`` (the
    set ``current``) or an identified set (``antonym/tfidf/40``, a key of ``sets``), then optionally
    ``@ task`` to read that task's mean instead of the default activations. Terms are separated by line
    breaks, commas or their signs. Returns the terms (``coef``, ``heads``, ``source``, ``label``) and an
    empty string, or no terms and what could not be read."""
    from ith import tasks

    terms, last = [], 0

    def leftover(part):
        return part.strip(_SEPARATORS)

    for m in _TERM.finditer(text):
        if leftover(text[last:m.start()]):
            return [], f"Not a term: `{leftover(text[last:m.start()])}`"
        last = m.end()
        coef = float(m["coef"]) if m["coef"] else 1.0
        coef = -coef if m["sign"] == "-" else coef
        what = re.sub(r"\s+", "", m["what"])
        if what.lower() == "set":
            if not current:
                return [], "`set` stands for the set of the Head set tab, and there is none."
            heads, name = list(current), "set"
        elif "/" in what:
            if what not in sets:
                return [], f"No identified set `{what}` (they are listed under Identified sets)."
            heads, name = list(sets[what]), what
        else:
            layer, head = parse_heads(what)[0]
            if not (0 <= layer < n_layers and 0 <= head < n_heads):
                return [], f"No head `{what}`."
            heads, name = [(layer, head)], head_label(layer, head)
        source = m["src"]
        if source is not None and source not in tasks.TASKS:
            return [], f"No task `{source}`."
        terms.append({"coef": coef, "heads": heads, "source": source, "label": _term_label(coef, name, source)})
    if leftover(text[last:]):
        return [], f"Not a term: `{leftover(text[last:])}`"
    return terms, ""


@torch.no_grad()
def head_sum(lm, z: torch.Tensor, heads: list[tuple[int, int]], readout: str) -> torch.Tensor:
    """The readout vectors of ``heads`` added up, ``[d_model]`` in float32, from ``z`` ``[n_layers, d_source]``:
    ``all_heads_transported`` per layer, then the heads asked for."""
    from src.readout import all_heads_transported

    total = torch.zeros(lm.spec.d_model, dtype=torch.float32, device=lm.device)
    for layer in sorted({l for l, _ in heads}):
        hs = [h for l, h in heads if l == layer]
        vectors = all_heads_transported(lm.jz[layer], z[layer].to(lm.device), lm.spec, arm=readout,
                                        w_o=lm.w_o[layer])
        total += vectors[hs].float().sum(0)
    return total


def _final(lm):
    """The unembedding matrix, the final norm's gain in float32 (None without one) and its epsilon."""
    from src.heads import norm_gain

    norm, head = lm.model._final_norm, lm.model._lm_head
    if getattr(head, "bias", None) is not None:
        raise ValueError("an unembedding with a bias is not split into terms")
    gain = norm_gain(norm).float() if any(True for _ in norm.parameters()) else None
    return head.weight, gain, float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))


@torch.no_grad()
def sum_readout(lm, vectors: list[torch.Tensor], k: int) -> dict[str, np.ndarray]:
    """The readout of the sum of ``vectors`` (one ``[d_model]`` per term), in float32: its top ``k`` tokens
    (``top``) and their logits (``logit``), each term's part of those logits (``parts`` ``[k, terms]``, adding
    up to ``logit``), and each term's own top ``k`` read alone (``own`` ``[terms, k]``)."""
    weight, gain, eps = _final(lm)
    stack = torch.stack(vectors).to(lm.device, torch.float32)

    def into_unembedding(x):  # the final norm: x / rms(x), times the gain
        y = x * torch.rsqrt(x.pow(2).mean() + eps)
        return y if gain is None else y * gain

    def logits(x):
        y = into_unembedding(x)
        return torch.cat([weight[i:i + LOGIT_CHUNK].float() @ y for i in range(0, len(weight), LOGIT_CHUNK)])

    total = stack.sum(0)
    full = logits(total)
    top = full.topk(k).indices
    rows = weight[top].float() * (1 if gain is None else gain)
    parts = (rows @ stack.T) * torch.rsqrt(total.pow(2).mean() + eps)
    own = np.stack([logits(v).topk(k).indices.cpu().numpy() for v in stack])
    return {"top": top.cpu().numpy(), "logit": full[top].cpu().numpy(), "parts": parts.cpu().numpy(), "own": own}


def terms_html(terms: list[dict], sources: list[str], own: np.ndarray, tokenizer, marker, n: int = 10) -> str:
    """One row per term: its label, how many heads, where its activations come from, its own top ``n``."""
    import html

    table, th, td = _TABLE_CSS
    heads = ["#", "term", "heads", "activations", f"read alone, top {n}"]
    body = []
    for i, (term, source) in enumerate(zip(terms, sources)):
        cells = [str(i + 1), html.escape(term["label"]), str(len(term["heads"])), html.escape(source),
                 _chips(own[i][None, :n], tokenizer, marker, n)]
        body.append("<tr>" + "".join(f'<td style="{td}">{c}</td>' for c in cells) + "</tr>")
    return (f'<table style="{table}"><thead><tr>' + "".join(f'<th style="{th}">{c}</th>' for c in heads)
            + "</tr></thead><tbody>" + "".join(body) + "</tbody></table>")


def sum_html(result: dict[str, np.ndarray], terms: list[dict], tokenizer, marker) -> tuple[str, str]:
    """The sum's top tokens as chips (in rank order), and a table splitting each one's logit into what each
    term adds (blue: raises it, orange: lowers it; shade relative to the largest part shown)."""
    import html

    top, logit, parts, own = result["top"], result["logit"], result["parts"], result["own"]
    chips = _chips(top[None], tokenizer, marker, len(top))
    table, th, td = _TABLE_CSS
    biggest = float(np.abs(parts).max()) or 1.0
    head_row = (f'<th style="{th}">rank</th><th style="{th}">token</th><th style="{th};text-align:right">logit</th>'
                + "".join(f'<th style="{th};text-align:right" title="{html.escape(t["label"])}">#{i + 1}<br>'
                          f'<span style="font-weight:400;opacity:.75">{html.escape(t["label"])}</span></th>'
                          for i, t in enumerate(terms))
                + f'<th style="{th}">in the own top {len(top)} of</th>')
    body = []
    for r, t in enumerate(top):
        token = tokenizer.decode([int(t)])
        cells = [f'<td style="{td}">{r}</td>',
                 f'<td style="{td}">{_chip(token, 0, "", f"token id {int(t)}", marker(token_word(int(t))))}</td>',
                 f'<td style="{td};text-align:right"><b>{logit[r]:.2f}</b></td>']
        for i in range(len(terms)):
            v = float(parts[r, i])
            color = "42,120,214" if v >= 0 else "235,104,52"
            cells.append(f'<td style="{td};text-align:right;background:rgba({color},{0.8 * abs(v) / biggest:.3f})">'
                         f"{v:+.2f}</td>")
        found = [str(i + 1) for i in range(len(terms)) if int(t) in own[i]]
        cells.append(f'<td style="{td}">' + (", ".join(f"#{x}" for x in found) if found else "<i>only the sum</i>")
                     + "</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    breakdown = (f'<div style="overflow-x:auto"><table style="{table}"><thead><tr>{head_row}</tr></thead>'
                 f'<tbody>{"".join(body)}</tbody></table></div>')
    return chips, breakdown


VIEWER_THRESHOLD = 0.002  # attention below this is left out of the page (BOS is always kept)


def viewer_html(scans: list[Scan], head: tuple[int, int], order: list[int], *, header: str = "",
                decodes: list[dict[str, np.ndarray]] | None = None, tokenizer=None) -> str:
    """A standalone page: the prompts in ``order``, hover a token to see its attention.

    Needs ``scan(..., [head], patterns=True)``. Each row starts at the prompt's strongest
    query -> non-BOS key link (shown by default); hovering a token shows what it attends to
    (or what attends to it), clicking pins it. Shades are relative to the largest non-BOS
    value shown, so BOS is reported in numbers only.
    """
    data = []
    for p in order:
        s = scans[p]
        a = s.patterns[head]
        value, key = s.query_max[head]
        q = int(value[1:].argmax()) + 1
        rows = [[[j, round(float(a[i, j]), 4)] for j in range(i + 1) if j == 0 or a[i, j] >= VIEWER_THRESHOLD]
                for i in range(len(s.ids))]
        entry = {"p": p, "tokens": s.tokens, "rows": rows, "q": q, "k": int(key[q]), "max": float(value[q])}
        if decodes is not None:
            entry["dec"] = [[" | ".join(repr(tokenizer.decode([int(x)])) for x in decodes[p][r][i, :5])
                             for r in READOUTS] for i in range(len(s.ids))]
        data.append(entry)
    payload = json.dumps(data).replace("</", "<\\/")
    return _VIEWER.replace("__DATA__", payload).replace("__HEADER__", header).replace("__TITLE__", head_label(*head))


_VIEWER = r"""<!doctype html><html><head><meta charset="utf-8"><title>HeadVis __TITLE__</title>
<style>
:root{--bg:#fcfcfb;--ink:#1f1f1e;--muted:#6b6a65;--line:#e1e0d9;--q:#eb6834}
@media (prefers-color-scheme:dark){:root{--bg:#1f1f1e;--ink:#e8e8e3;--muted:#a8a7a2;--line:#383835}}
body{margin:0;padding:8px 10px;background:var(--bg);color:var(--ink);font:13px system-ui,sans-serif}
.bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;position:sticky;top:0;background:var(--bg);
     padding:4px 0 8px;border-bottom:1px solid var(--line);z-index:1}
.hint{color:var(--muted)}
.row{padding:6px 0;border-bottom:1px solid var(--line)}
.meta{color:var(--muted);font-size:12px;margin-bottom:2px}
.toks{font-family:ui-monospace,monospace;font-size:13px;line-height:1.75;max-height:260px;overflow:auto}
.t{white-space:pre-wrap;border-radius:2px;cursor:pointer;padding:0 1px}
.t.on{outline:2px solid var(--q)}
.status{font-family:ui-monospace,monospace;font-size:12px;color:var(--muted);min-height:1.3em}
table{border-collapse:collapse;font-size:12px}td,th{border:1px solid var(--line);padding:2px 6px;text-align:left}
</style></head><body>
__HEADER__
<div class="bar">
  <span>Hover a token to see</span>
  <label><input type="radio" name="mode" value="q" checked> what it attends to</label>
  <label><input type="radio" name="mode" value="k"> what attends to it</label>
  <label><input type="checkbox" id="full"> whole prompts</label>
  <span class="hint">click pins a token; shade = share of the largest non-BOS value</span>
</div>
<div id="rows"></div>
<script>
const D = __DATA__;
const show = t => t.replace(/\n/g, "⏎");
D.forEach(d => {
  d.out = d.rows.map(r => new Map(r));
  d.in = d.tokens.map(() => new Map());
  d.rows.forEach((r, i) => r.forEach(([j, v]) => d.in[j].set(i, v)));
});
function mode() { return document.querySelector('input[name=mode]:checked').value; }
function paint(d, el, t, m) {
  const vals = m === "q" ? d.out[t] : d.in[t];
  let top = 0; vals.forEach((v, j) => { if (j !== 0 && v > top) top = v; });
  el.querySelectorAll(".t").forEach(s => {
    const j = +s.dataset.i, v = vals.get(j) || 0;
    s.style.background = j === 0 || !top ? "" : `rgba(42,120,214,${(v / top).toFixed(3)})`;
    s.classList.toggle("on", j === t);
    s.title = `@${j} ${JSON.stringify(d.tokens[j])}  ${v.toFixed(3)}`;
  });
  const best = [...vals].filter(([j]) => j !== 0).sort((a, b) => b[1] - a[1]).slice(0, 5)
    .map(([j, v]) => `${JSON.stringify(show(d.tokens[j]))} @${j} ${v.toFixed(3)}`).join(" · ");
  const bos = m === "q" ? `BOS ${(vals.get(0) || 0).toFixed(3)} · ` : "";
  el.querySelector(".status").textContent = (m === "q"
    ? `query ${JSON.stringify(show(d.tokens[t]))} @${t} → ` : `key ${JSON.stringify(show(d.tokens[t]))} @${t} ← `)
    + bos + (best || "nothing above threshold");
  if (d.dec) el.querySelector(".dec").textContent =
    `writes at @${t}:  Logit-head ${d.dec[t][0]}   ·   J-head ${d.dec[t][1]}`;
}
function render() {
  const full = document.getElementById("full").checked, box = document.getElementById("rows");
  box.innerHTML = "";
  D.forEach((d, rank) => {
    const n = d.tokens.length;
    const lo = full ? 0 : Math.max(1, Math.min(d.k, d.q) - 12), hi = full ? n : Math.min(n, d.q + 6);
    const el = document.createElement("div"); el.className = "row";
    el.innerHTML = `<div class="meta"><b>#${rank + 1}</b> · prompt ${d.p} · ${n} tokens · strongest link
      ${d.max.toFixed(3)}: ${JSON.stringify(show(d.tokens[d.q]))} @${d.q} → ${JSON.stringify(show(d.tokens[d.k]))} @${d.k}</div>
      <div class="toks"></div><div class="status"></div><div class="status dec"></div>`;
    const toks = el.querySelector(".toks");
    if (lo > 0) toks.append("… ");
    for (let i = lo; i < hi; i++) {
      const s = document.createElement("span"); s.className = "t"; s.dataset.i = i;
      s.textContent = full ? d.tokens[i] : show(d.tokens[i]);
      if (full && d.tokens[i].includes("\n")) s.textContent = show(d.tokens[i]) + "\n";
      toks.append(s);
    }
    if (hi < n) toks.append(" …");
    let pinned = null;
    const rest = () => pinned === null ? paint(d, el, d.q, "q") : paint(d, el, pinned, mode());
    toks.addEventListener("mouseover", e => { if (e.target.dataset.i) paint(d, el, +e.target.dataset.i, mode()); });
    toks.addEventListener("mouseleave", rest);
    toks.addEventListener("click", e => {
      if (!e.target.dataset.i) return;
      const i = +e.target.dataset.i; pinned = pinned === i ? null : i; rest();
    });
    box.append(el); rest();
  });
}
document.getElementById("full").addEventListener("change", render);
document.querySelectorAll("input[name=mode]").forEach(r => r.addEventListener("change", render));
render();
</script></body></html>"""
