"""HeadVis on the task prompts: what one attention head attends to and writes, Neuronpedia-style.

Three views: *One head* (attention, scores and readouts of a head), *Head set* (what every head of an
identified LRP-T set writes, per task or shared: at the last token of the prompts, at the mean that is
patched in, and on other tasks) and *Add heads* (head outputs times coefficients, added up and read with
J-head or Logit-head, with each term's part of every logit).

    uv run marimo run  notebooks/headvis.py --headless --port 2719   # app view
    uv run marimo edit notebooks/headvis.py --headless --port 2719   # with the code

From a laptop: ``ssh -N -L 2719:localhost:2719 <node>``, then open http://localhost:2719.
Or open it in VS Code's marimo extension, with this repository's ``.venv`` as the kernel.
Pick the GPU in the notebook (the model needs about 20 GB); with ``ITH_GPU`` (an
nvidia-smi index) set, the model loads on that GPU at once.
The computation lives in ``ith/headvis.py``; this file is widgets and layout.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="HeadVis")


@app.cell(hide_code=True)
def _():
    import os
    import re
    import sys

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    ROOT = mo.notebook_dir().parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    _ = alt.data_transformers.disable_max_rows()
    return alt, mo, np, os, pd, re, sys


@app.cell(hide_code=True)
def _(mo, os):
    import subprocess

    _rows = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
    _gpus = [[x.strip() for x in row.split(",")] for row in _rows.strip().splitlines()]
    _labels = {i: f"{i}: {name}, {int(used) / 1024:.0f} of {int(total) / 1024:.0f} GB in use"
               for i, name, used, total in _gpus}
    _default = os.environ.get("ITH_GPU", min(_gpus, key=lambda g: int(g[2]))[0])
    gpu_choice = mo.ui.dropdown(options={v: k for k, v in _labels.items()}, value=_labels[_default], label="GPU")
    load = mo.ui.switch(value="ITH_GPU" in os.environ, label="Load the model (about a minute, 20 GB)")
    mo.hstack([mo.md("## HeadVis · Llama-3.1-8B-Instruct"), gpu_choice, load], justify="start", gap=2,
              align="center")
    return gpu_choice, load


@app.cell(hide_code=True)
def _(gpu_choice, load, mo, os, sys):
    mo.stop(not load.value, mo.md("*Pick a free GPU and switch on **Load the model**.*"))
    # The GPU pin must come before torch is imported, so the torch-touching modules are
    # imported here, after it. Once torch is in, the kernel stays on that GPU.
    from ith import gpu

    if "torch" in sys.modules:
        _on = os.environ.get("CUDA_VISIBLE_DEVICES", "unknown")
        mo.stop(_on != gpu_choice.value,
                mo.md(f"**This kernel already uses GPU {_on}.** Pick it again, or restart the kernel to change GPU."))
    else:
        gpu.pin(int(gpu_choice.value))

    from ith import headvis, tasks
    from ith.model import LM

    return LM, headvis, tasks


@app.cell(hide_code=True)
def _(LM, headvis, mo):
    with mo.status.spinner("Loading the model and its J^z (about a minute)"):
        lm = LM.load()
        _ = lm.jz, lm.w_o  # the per-head lens, loaded now rather than at the first readout
        induction = headvis.induction_scores(lm).rename(columns={"induction": "induction (random)"})
    return induction, lm


@app.cell(hide_code=True)
def _(mo):
    get_head, set_head = mo.state((25, 7))
    # The finder tab in view, so rebuilding the finder (a new word, a new score) keeps it.
    get_tab, set_tab = mo.state("By score")
    # The view in front (one head, or a head set), kept the same way.
    get_view, set_view = mo.state("One head")
    return get_head, get_tab, get_view, set_head, set_tab, set_view


@app.cell(hide_code=True)
def _(headvis, mo, tasks):
    source = mo.ui.dropdown(options=["task", "custom text"], value="task", label="Prompts")
    custom = mo.ui.text_area(value=" hot: cold; big: small; fast:", rows=4, full_width=True,
                             label="Custom text: one prompt per block, blocks separated by a line `---`")
    chat = mo.ui.checkbox(label="chat template")
    task_choice = mo.ui.dropdown(options=list(tasks.TASKS), value="antonym", label="Task")
    wording = mo.ui.dropdown(options=[*tasks.WORDINGS, tasks.QA], value="inst1", label="Wording")
    first = mo.ui.number(start=0, stop=5000, value=0, label="From item")
    count = mo.ui.number(start=1, stop=50, value=10, label="Items")

    METRICS = {"Induction (random tokens)": "induction (random)", "Induction (these prompts)": "induction",
               "Previous token": "prev", "Attention entropy": "entropy", "Self attention": "self",
               "Attention on BOS": "bos", "Q-K distance": "distance", "Max attention": "max"}
    metric = mo.ui.dropdown(options=METRICS, value="Induction (random tokens)", label="Score")
    lowest = mo.ui.checkbox(label="lowest first")
    SETS = headvis.head_sets() or {"no sets identified yet": []}
    set_choice = mo.ui.dropdown(options=list(SETS), value=next(iter(SETS)), searchable=True, label="Set")
    target_text = mo.ui.text(value="", placeholder="e.g.  cold", label="Rank a token")
    decoded_where = mo.ui.radio(options=["at the last token", "at every position"], value="at the last token",
                                inline=True)
    decoded_k = mo.ui.number(start=5, stop=headvis.TIE_CUT, value=10, label="top")
    word = mo.ui.text(value="", placeholder="e.g.  cold", label="Word")
    word_variants = mo.ui.checkbox(value=True, label="case and leading-space variants")
    word_k = mo.ui.number(start=1, stop=1000, value=10, label="in the top")
    word_where = mo.ui.radio(options=["at the last token", "at every position"], value="at the last token",
                             inline=True)
    word_sort = mo.ui.radio(options={"J-head": "jhead", "Logit-head": "logithead"}, value="J-head", inline=True,
                            label="sort by")
    return (
        METRICS,
        SETS,
        chat,
        count,
        custom,
        decoded_k,
        decoded_where,
        first,
        lowest,
        metric,
        set_choice,
        source,
        task_choice,
        target_text,
        word,
        word_k,
        word_sort,
        word_variants,
        word_where,
        wording,
    )


@app.cell(hide_code=True)
def _(headvis, mo, tasks):
    # The head-set view: an identified set, read head by head.
    SET_DATA = headvis.set_data()
    LISTS = headvis.task_lists()
    FOLLOW = "the prompts' task"
    _sizes = sorted({n for by in SET_DATA.values() for d in by.values() for n in d["sets"]}) or [40]
    set_task = mo.ui.dropdown(options=[FOLLOW, *SET_DATA], value=FOLLOW, searchable=True, label="Heads of")
    _versions = [v for v in tasks.VERSIONS if any(v in by for by in SET_DATA.values())] or ["tfidf"]
    set_version = mo.ui.dropdown(options=_versions, value=_versions[0], label="task words")
    set_size = mo.ui.dropdown(options=[str(n) for n in _sizes], value=str(_sizes[-1]), label="size")
    set_order = mo.ui.dropdown(options={"LRP-T score": "score", "layer": "layer"}, value="LRP-T score",
                               label="order by")
    set_readout = mo.ui.radio(options={"J-head": "jhead", "Logit-head": "logithead"}, value="J-head", inline=True)
    set_k = mo.ui.number(start=1, stop=headvis.TIE_CUT, value=10, label="top")
    set_mode = mo.ui.radio(options={"the last token of each prompt": "prompts",
                                    "the task's mean (what is patched in)": "mean"},
                           value="the last token of each prompt", inline=True)
    across_on = mo.ui.switch(value=False, label="Decode on other tasks")
    across_n = mo.ui.number(start=1, stop=headvis.TIE_CUT, value=3, label="tokens per cell")
    return (
        FOLLOW,
        LISTS,
        SET_DATA,
        across_n,
        across_on,
        set_k,
        set_mode,
        set_order,
        set_readout,
        set_size,
        set_task,
        set_version,
    )


@app.cell(hide_code=True)
def _(FOLLOW, SET_DATA, set_size, set_task, set_version, source, task_choice):
    set_of = task_choice.value if set_task.value == FOLLOW else set_task.value
    prompt_task = task_choice.value if source.value == "task" else None
    _entry = SET_DATA.get(set_of, {}).get(set_version.value)
    set_heads = [] if _entry is None else _entry["sets"].get(int(set_size.value), [])
    set_score = None if _entry is None else _entry["score"]
    return prompt_task, set_heads, set_of, set_score


@app.cell(hide_code=True)
def _(mo, set_of, task_choice, tasks):
    # By default the set's task and others of its type (the shared set: the prompts' task and its type).
    _anchor = set_of if set_of in tasks.TYPES else task_choice.value
    _same = [t for t in tasks.TASKS if tasks.TYPES[t] == tasks.TYPES[_anchor] and t != _anchor]
    across_tasks = mo.ui.multiselect(options=list(tasks.TASKS), value=[_anchor, *_same][:6], label="Tasks")
    return (across_tasks,)


@app.cell(hide_code=True)
def _(headvis, lm, mo, set_head, set_heads, set_order, set_score, set_view):
    set_ordered = (headvis.ordered_heads(set_heads, set_score, lm.spec.n_heads, set_order.value)
                   if set_heads else [])

    def _open(label):
        if label:
            set_head(headvis.parse_heads(label)[0])
            set_view("One head")

    open_head = mo.ui.dropdown(options=[headvis.head_label(*h) for h in set_ordered], value=None,
                               label="Open in One head", on_change=_open)
    return open_head, set_ordered


@app.cell(hide_code=True)
def _(chat, count, custom, first, lm, mo, re, source, task_choice, tasks, wording):
    def _prompts():
        if source.value == "custom text":
            texts = [t for t in re.split(r"\n\s*---\s*\n", custom.value) if t.strip()]
            return [(t, _chat(t) if chat.value else lm.tokenizer(t).input_ids) for t in texts]
        lo, hi = int(first.value), int(first.value) + int(count.value)
        return [(t, lm.tokenizer(t).input_ids) for t in tasks.prompts(task_choice.value, wording.value)[0][lo:hi]]

    def _chat(text):
        return list(lm.tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                     tokenize=True, return_dict=True)["input_ids"])

    prompts = [(t, ids) for t, ids in _prompts() if len(ids) >= 3]
    mo.stop(not prompts, mo.md("*No prompt of at least 3 tokens.*"))
    return (prompts,)


@app.cell(hide_code=True)
def _(headvis, lm, mo, prompts):
    # Every layer's z at the last token of each prompt, for the Head set and Add heads tabs.
    with mo.status.spinner(f"Reading the last token of {len(prompts)} prompt(s)"):
        prompt_states = headvis.last_states(lm, [ids for _, ids in prompts])
    return (prompt_states,)


@app.cell(hide_code=True)
def _(
    headvis,
    lm,
    mo,
    prompt_states,
    prompts,
    set_heads,
    set_k,
    set_mode,
    set_of,
    set_readout,
    set_version,
    source,
    task_choice,
    wording,
):
    # What every head of the set writes: one readout per prompt, or one of the task's mean.
    set_tops, set_source, set_unit, set_message = None, "", "prompts", ""
    if not set_heads:
        set_message = (f"No set of this size from the **{set_version.value}** task words for **{set_of}**. "
                       "Pick another task, task words or size.")
    elif set_mode.value == "mean" and source.value != "task":
        set_message = "The task's mean needs task prompts: set *Prompts* to task."
    else:
        if set_mode.value == "mean":
            with mo.status.spinner(f"The mean of {task_choice.value}"):
                _z, _n = headvis.patched_mean(lm, task_choice.value)
            set_source = f"the mean of {task_choice.value} ({_n} prompts, the one patched in)"
            if _z is None:
                set_message = f"{task_choice.value} is not studied, so it has no mean."
            set_unit = "means"
        else:
            _z = prompt_states
            set_source = (f"the last token of {len(prompts)} prompt(s)"
                          + (f" of {task_choice.value} {wording.value}" if source.value == "task" else ""))
        if _z is not None:
            with mo.status.spinner("Decoding the set"):
                set_tops = headvis.set_top(lm, _z, set_heads, set_readout.value, int(set_k.value))
    return set_message, set_source, set_tops, set_unit


@app.cell(hide_code=True)
def _(
    LISTS,
    headvis,
    lm,
    mo,
    open_head,
    prompt_task,
    set_k,
    set_message,
    set_of,
    set_ordered,
    set_readout,
    set_score,
    set_source,
    set_tops,
    set_unit,
):
    if set_tops is None:
        set_panel = mo.md(f"*{set_message}*")
    else:
        _summary, _table, _legend = headvis.set_panel_html(
            set_tops, set_ordered, set_score, lm.spec.n_heads, int(set_k.value), lm.tokenizer, lists=LISTS,
            prompt_task=prompt_task, set_task=set_of, unit=set_unit)
        _readout = "J-head" if set_readout.value == "jhead" else "Logit-head"
        set_panel = mo.vstack([
            mo.md(f"**{set_of}** set, {len(set_ordered)} heads, read with {_readout} at {set_source}. {_legend}"),
            mo.md(f"**The whole set** · tokens most often in a head's top {int(set_k.value)}, "
                  "as a share of the set's head readouts"),
            mo.Html(_summary),
            mo.hstack([mo.md("**Each head**"), open_head], justify="start", gap=2, align="center"),
            mo.Html(_table),
        ], gap=0.5)
    return (set_panel,)


@app.cell(hide_code=True)
def _(
    LISTS,
    across_n,
    across_on,
    across_tasks,
    count,
    first,
    headvis,
    lm,
    mo,
    set_heads,
    set_k,
    set_mode,
    set_of,
    set_ordered,
    set_readout,
    wording,
):
    # The same heads on other tasks: each task's own prompts (the wording and items above) or own mean.
    _controls = mo.hstack([across_on, across_tasks, across_n], justify="start", gap=2, align="center")
    _what = ("each task's own mean" if set_mode.value == "mean" else
             f"items {int(first.value)}–{int(first.value) + int(count.value) - 1} of each task under {wording.value}")
    if not set_heads:
        across_panel = mo.md("")
    elif not across_on.value:
        across_panel = mo.vstack([_controls, mo.md(f"*Switch on to read the set on the chosen tasks ({_what}).*")])
    else:
        _columns = []
        with mo.status.spinner(f"Reading {len(set_heads)} heads on {len(across_tasks.value)} task(s)"):
            for _t in across_tasks.value:
                if set_mode.value == "mean":
                    _z, _n = headvis.patched_mean(lm, _t)
                    _note = f"mean of {_n} prompts" if _z is not None else "not studied, no mean"
                else:
                    _z = headvis.task_states(lm, _t, wording.value, int(first.value), int(count.value))
                    _note = "no items" if _z is None else f"{len(_z)} prompts"
                _tops = None if _z is None else headvis.set_top(lm, _z, set_heads, set_readout.value, int(set_k.value))
                _columns.append((_t, _note, _tops))
        across_panel = mo.vstack([
            _controls,
            mo.md(f"Read on {_what}. Each cell: the head's {int(across_n.value)} most frequent "
                  f"top-{int(set_k.value)} tokens on that "
                  "task; outlined when they are words of that task's list. ★ the set's task; *task words*: share "
                  "of the column's head readouts holding a word of its list."),
            mo.Html(headvis.across_html(_columns, set_ordered, int(set_k.value), lm.tokenizer, lists=LISTS,
                                        set_task=set_of, n_chips=int(across_n.value))),
        ], gap=0.5)
    return (across_panel,)


@app.cell(hide_code=True)
def _(mo):
    # The Add heads view: head outputs times coefficients, added up and read like one head.
    sum_terms = mo.ui.text_area(value="L13H22\n+ L14H5\n- L14H12", rows=6, full_width=True,
                                label="Terms (applied when the box loses focus)")
    sum_source = mo.ui.radio(options={"the mean over the prompts above, at their last token": "prompts",
                                      "the task's mean (what is patched in)": "mean"},
                             value="the mean over the prompts above, at their last token", inline=True)
    sum_readout = mo.ui.radio(options={"J-head": "jhead", "Logit-head": "logithead"}, value="J-head", inline=True)
    sum_k = mo.ui.number(start=1, stop=100, value=20, label="top")
    return sum_k, sum_readout, sum_source, sum_terms


@app.cell(hide_code=True)
def _(
    LISTS,
    SETS,
    headvis,
    lm,
    mo,
    prompt_states,
    prompt_task,
    prompts,
    set_heads,
    source,
    sum_k,
    sum_readout,
    sum_source,
    sum_terms,
    task_choice,
):
    _terms, _error = headvis.parse_terms(sum_terms.value, sets=SETS, current=set_heads,
                                         n_layers=lm.spec.n_layers, n_heads=lm.spec.n_heads)
    if not _error and not _terms:
        _error = "Type at least one term."
    _default = task_choice.value if sum_source.value == "mean" else None  # None: the prompts above
    if not _error and _default and source.value != "task" and any(t["source"] is None for t in _terms):
        _error = "The task's mean needs task prompts: set *Prompts* to task, or give every term an `@ task`."
    _z = {}
    if not _error:
        with mo.status.spinner("Activations"):
            for _t in _terms:
                _key = _t["source"] or _default
                if _key in _z:
                    continue
                if _key is None:
                    _z[None] = (prompt_states.float().mean(0),
                                f"the {len(prompts)} prompt(s) above, mean at the last token")
                    continue
                _mean, _n = headvis.patched_mean(lm, _key)
                if _mean is None:
                    _error = f"`{_key}` is not studied, so it has no mean."
                    break
                _z[_key] = (_mean[0], f"the mean of {_key} ({_n} prompts)")
    if _error:
        sum_panel = mo.md(f"*{_error}*")
    else:
        _vectors = [t["coef"] * headvis.head_sum(lm, _z[t["source"] or _default][0], t["heads"], sum_readout.value)
                    for t in _terms]
        _k = int(sum_k.value)
        _result = headvis.sum_readout(lm, _vectors, _k)
        _marker = headvis.list_marker(LISTS, prompt_task, None)
        _chips, _breakdown = headvis.sum_html(_result, _terms, lm.tokenizer, _marker)
        _sources = [_z[t["source"] or _default][1] for t in _terms]
        _readout = "J-head" if sum_readout.value == "jhead" else "Logit-head"
        sum_panel = mo.vstack([
            mo.md("**The terms**, each read alone with " + _readout
                  + (f". Outlined: words of {prompt_task}'s list." if prompt_task in LISTS else ".")),
            mo.Html(headvis.terms_html(_terms, _sources, _result["own"], lm.tokenizer, _marker, n=min(_k, 10))),
            mo.md(f"**The sum**, read with {_readout} · top {_k}, in rank order"),
            mo.Html(_chips),
            mo.md("**What each term adds** to the sum's logit of each of its top tokens (blue raises it, orange "
                  "lowers it); the parts add up to the logit. *In the own top k of*: the terms that rank the token "
                  "in their own top k read alone."),
            mo.Html(_breakdown),
        ], gap=0.5)
    return (sum_panel,)


@app.cell(hide_code=True)
def _(headvis, induction, lm, mo, pd, prompts):
    with mo.status.spinner(f"Scoring every head on {len(prompts)} prompt(s)"):
        _scans = [headvis.scan(lm, ids) for _, ids in prompts]
    all_scores = (pd.concat([x.scores for x in _scans]).groupby(["layer", "head"], as_index=False)
                  [list(headvis.SCORES)].mean().merge(induction, on=["layer", "head"]))
    all_scores.insert(0, "site", [headvis.head_label(l, h) for l, h in zip(all_scores["layer"], all_scores["head"])])
    return (all_scores,)


@app.cell(hide_code=True)
def _(headvis, lm, mo, pd, prompts, word, word_variants, word_where):
    # Every head's rank of the word on these prompts; None until a word is typed.
    word_ranks, word_ids, word_note = None, [], ""
    if word.value.strip():
        word_ids, word_note = headvis.word_tokens(lm.tokenizer, word.value, variants=word_variants.value)
        with mo.status.spinner(f"Ranking {word.value.strip()!r} in every head's readout"):
            word_ranks = pd.concat([headvis.word_ranks(lm, ids, word_ids,
                                                       last_only=word_where.value == "at the last token")
                                    for _, ids in prompts], ignore_index=True)
    return word_ids, word_note, word_ranks


@app.cell(hide_code=True)
def _(get_head, lm, mo, set_head):
    layer_ui = mo.ui.dropdown(options=[str(i) for i in range(lm.spec.n_layers)], value=str(get_head()[0]),
                              label="Layer", on_change=lambda v: set_head((int(v), get_head()[1])))
    head_ui = mo.ui.dropdown(options=[str(i) for i in range(lm.spec.n_heads)], value=str(get_head()[1]),
                             label="Head", on_change=lambda v: set_head((get_head()[0], int(v))))
    return head_ui, layer_ui


@app.cell(hide_code=True)
def _(
    METRICS,
    SETS,
    all_scores,
    get_tab,
    headvis,
    lowest,
    metric,
    mo,
    lm,
    pd,
    set_choice,
    set_head,
    set_tab,
    word,
    word_ids,
    word_k,
    word_note,
    word_ranks,
    word_sort,
    word_variants,
    word_where,
):
    # Short column names, so every score fits the column; hovering a header gives the full name.
    SHORT = {"induction (random)": "ind rand", "induction": "ind", "prev": "prev", "entropy": "entropy",
             "self": "self", "bos": "BOS", "distance": "dist", "max": "max"}
    _tips = {SHORT[key]: label for label, key in METRICS.items()}
    _tips["stands out on"] = "the score on which this head ranks highest among all heads, on these prompts"

    def _pick(frame):
        if len(frame):
            set_head(headvis.parse_heads(str(frame["head"].iloc[0]))[0])

    # The score each head is most extreme on (highest among all heads on these prompts).
    _pct = all_scores[list(SHORT)].rank(ascending=False, pct=True)
    _best = _pct.idxmin(axis=1)
    _stands = {all_scores.at[i, "site"]: f"{SHORT[c]} {all_scores.at[i, c]:.2f} · top "
               + (f"{_pct.at[i, c]:.1%}" if _pct.at[i, c] < 0.01 else f"{_pct.at[i, c]:.0%}")
               for i, c in _best.items()}

    def _view(frame, every):
        if every:
            cols = ["site", metric.value, *[c for c in SHORT if c != metric.value]]
            return frame[cols].rename(columns={"site": "head", **SHORT}).round(2).reset_index(drop=True)
        out = frame[["site", metric.value]].rename(columns={"site": "head", **SHORT}).round(2).reset_index(drop=True)
        out["stands out on"] = out["head"].map(_stands)
        return out

    def _table(frame, every=False, **kw):
        view = _view(frame, every)
        return mo.ui.table(view, selection="single", on_change=_pick, show_download=False,
                           show_search=False, show_column_summaries=False, show_data_types=False,
                           freeze_columns_left=["head"],
                           header_tooltip={k: v for k, v in _tips.items() if k in view.columns}, **kw)

    def _word_tab():
        controls = mo.vstack([mo.hstack([word, word_variants], justify="start", align="center", gap=1),
                              mo.hstack([word_k, word_where], justify="start", align="center", gap=1),
                              word_sort], gap=0.25)
        if word_ranks is None:
            return mo.vstack([controls, mo.md("*Type a word: every head is ranked by how often the word is in "
                                              "its top decoded tokens on these prompts.*")])
        k, by = int(word_k.value), word_sort.value
        unit = "prompts" if word_where.value == "at the last token" else "positions"
        n = len(word_ranks) // (lm.spec.n_layers * lm.spec.n_heads)
        names = {"jhead": "J", "logithead": "Logit"}
        frame = headvis.word_heads(word_ranks, k).sort_values([f"{by} share", f"{by} median"],
                                                              ascending=[False, True])
        hits = {r: int((frame[f"{r} share"] > 0).sum()) for r in names}
        shown = frame[(frame["jhead share"] > 0) | (frame["logithead share"] > 0)]
        empty = not len(shown)
        if empty:
            shown = frame.head(12)
        order = [by, *[r for r in names if r != by]]
        view = pd.DataFrame({"head": [headvis.head_label(l, h) for l, h in zip(shown["layer"], shown["head"])]})
        tips = {}
        for r in order:
            view[f"{names[r]} %"] = (100 * shown[f"{r} share"]).round().astype(int).to_numpy()
            tips[f"{names[r]} %"] = f"% of the {n} {unit} with the word in the head's {names[r]}-head top {k}"
        for r in order:
            view[f"{names[r]} median"] = shown[f"{r} median"].astype(int).to_numpy()
            tips[f"{names[r]} median"] = f"median {names[r]}-head rank of the word (0 = top) over the {unit}"
        forms = " | ".join(repr(lm.tokenizer.decode([t])) for t in word_ids)
        note = (f"Ranking {forms}" + (" (best of them)" if len(word_ids) > 1 else "") + f" over {n} {unit}. "
                + (word_note + " " if word_note else "")
                + f"In the top {k} at least once: {hits['jhead']} heads under J-head, {hits['logithead']} under "
                + "Logit-head." + (" None, so the 12 closest by median rank:" if empty else ""))
        table = mo.ui.table(view, selection="single", on_change=_pick, show_download=False, show_search=False,
                            show_column_summaries=False, show_data_types=False, freeze_columns_left=["head"],
                            page_size=12, header_tooltip=tips)
        return mo.vstack([controls, mo.md(note), table], gap=0.5)

    _ranked = all_scores.sort_values(metric.value, ascending=lowest.value).head(8)
    _keys = pd.DataFrame(SETS[set_choice.value], columns=["layer", "head"])
    _in_set = _keys.merge(all_scores, on=["layer", "head"])
    finder = mo.ui.tabs({
        "By score": mo.vstack([mo.hstack([metric, lowest], justify="start", align="center"),
                               _table(_ranked, pagination=False)]),
        "By word": _word_tab(),
        "Identified sets": mo.vstack([set_choice, _table(_in_set, page_size=12)]),
        "All heads": _table(all_scores, every=True, page_size=12),
    }, value=get_tab(), on_change=set_tab)
    return (finder,)


@app.cell(hide_code=True)
def _(all_scores, get_head, headvis, lm, mo, np, prompts):
    head = get_head()
    with mo.status.spinner(f"Attention of {headvis.head_label(*head)}"):
        detail = [headvis.scan(lm, ids, [head], patterns=True) for _, ids in prompts]
    head_scores = all_scores[(all_scores["layer"] == head[0]) & (all_scores["head"] == head[1])].iloc[0]
    query_max = np.concatenate([s.query_max[head][0][1:] for s in detail])
    distances = np.concatenate([np.arange(1, len(s.ids)) - s.query_max[head][1][1:] for s in detail])
    order = sorted(range(len(detail)), key=lambda p: -float(detail[p].query_max[head][0][1:].max()))
    return detail, distances, head, head_scores, order, query_max


@app.cell(hide_code=True)
def _(decoded_k, detail, head, headvis, lm, mo):
    with mo.status.spinner("Decoding the head at every position"):
        decodes = [headvis.decode(lm, s.ids, head, k=int(decoded_k.value)) for s in detail]
    return (decodes,)


@app.cell(hide_code=True)
def _(decoded_k, decoded_where, decodes, headvis, lm, mo):
    _k = int(decoded_k.value)
    top_decoded = headvis.top_decoded(decodes, lm.tokenizer, last_only=decoded_where.value == "at the last token",
                                      n=max(15, _k))
    decoded = mo.vstack([
        mo.hstack([mo.md(f"**Top decoded tokens** · % of prompts (positions) with it in the head's top {_k}"),
                   decoded_k, decoded_where], justify="start", gap=2, align="center"),
        mo.hstack([mo.vstack([mo.md("Logit-head"), mo.Html(headvis.decoded_chips_html(top_decoded["logithead"]))]),
                   mo.vstack([mo.md("J-head"), mo.Html(headvis.decoded_chips_html(top_decoded["jhead"]))])],
                  widths="equal", gap=2, align="start"),
    ], gap=0.25)
    return decoded, top_decoded


@app.cell(hide_code=True)
def _(METRICS, head_scores, mo, np):
    def _tile(label, key):
        v = head_scores[key]
        shown = "—" if np.isnan(v) else f"{v:.1f}" if key == "distance" else f"{v:.3f}"
        return (f'<div style="border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:3px 8px">'
                f'<div style="font-size:11px;opacity:.7">{label}</div>'
                f'<div style="font-size:16px;font-weight:600">{shown}</div></div>')

    tiles = mo.Html('<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(128px,1fr));gap:6px">'
                    + "".join(_tile(label, key) for label, key in METRICS.items()) + "</div>")
    return (tiles,)


@app.cell(hide_code=True)
def _(alt, distances, pd, query_max):
    def _hist(values, field, title, step, extent=None):
        b = alt.Bin(step=step, extent=extent) if extent else alt.Bin(step=step)
        return alt.Chart(pd.DataFrame({field: values})).mark_bar(
            color="#2a78d6", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X(f"{field}:Q", bin=b, title=title),
            y=alt.Y("count():Q", title="queries"),
            tooltip=[alt.Tooltip(f"{field}:Q", bin=b, title="bin"), alt.Tooltip("count():Q", title="queries")],
        ).properties(width=220, height=100)

    _dstep = max(1, int(distances.max()) // 25)
    hist_max = _hist(query_max, "max", "max non-BOS attention per query", 0.05, [0, 1])
    hist_dist = _hist(distances, "distance", "Q-K distance (to the top key)", _dstep)
    return hist_dist, hist_max


@app.cell(hide_code=True)
def _(decodes, detail, head, headvis, lm, mo, order):
    chips = mo.vstack([
        mo.md("**Top query tokens**"),
        mo.Html(headvis.chips_html(headvis.top_tokens(detail, head, side="query", n=10, unique=True), "query")),
        mo.md("**Top key tokens**"),
        mo.Html(headvis.chips_html(headvis.top_tokens(detail, head, side="key", n=10, unique=True), "key")),
    ], gap=0.25)
    viewer = headvis.viewer_html(detail, head, order, decodes=decodes, tokenizer=lm.tokenizer)
    return chips, viewer


@app.cell(hide_code=True)
def _(detail, head, headvis, lm, mo, order, pd, target_text):
    _target = lm.tokenizer(target_text.value, add_special_tokens=False).input_ids[0] if target_text.value else None
    _rows = []
    with mo.status.spinner("Readouts"):
        for _p in order:
            _s = detail[_p]
            _r = headvis.readouts(lm, _s.ids, len(_s.ids) - 1, [head], k=5, target=_target).set_index("readout")
            _row = {"prompt": _p, "ends with": "".join(_s.tokens[-4:]),
                    "Logit-head top 5": _r.loc["logithead", "top tokens"], "J-head top 5": _r.loc["jhead", "top tokens"]}
            if _target is not None:
                _row["rank (Logit / J)"] = (f'{int(_r.loc["logithead", "target rank"])} / '
                                            f'{int(_r.loc["jhead", "target rank"])}')
            _rows.append(_row)
    readout_table = pd.DataFrame(_rows)
    readout_note = (f"Ranked: {lm.tokenizer.decode([_target])!r} (0 = top)." if _target is not None else "")
    return readout_note, readout_table


@app.cell(hide_code=True)
def _(
    across_panel,
    chat,
    chips,
    count,
    custom,
    decoded,
    decodes,
    detail,
    finder,
    first,
    get_view,
    head,
    head_scores,
    head_ui,
    headvis,
    hist_dist,
    hist_max,
    layer_ui,
    lm,
    mo,
    prompts,
    readout_note,
    readout_table,
    set_k,
    set_mode,
    set_order,
    set_panel,
    set_readout,
    set_size,
    set_task,
    set_version,
    set_view,
    source,
    sum_k,
    sum_panel,
    sum_readout,
    sum_source,
    sum_terms,
    target_text,
    task_choice,
    tiles,
    top_decoded,
    viewer,
    wording,
):
    if source.value == "custom text":
        _prompt_row = mo.vstack([mo.hstack([source, chat], justify="start", gap=2, align="center"), custom])
    else:
        _prompt_row = mo.hstack([source, task_choice, wording, first, count], justify="start", gap=2)

    _site = headvis.head_label(*head)
    _lengths = [len(ids) for _, ids in prompts]
    _header = (f"<h1>HeadVis: {_site}</h1>"
               + head_scores.drop(["layer", "head"]).to_frame().T.round(3).to_html(index=False)
               + "".join(f"<h2>Top decoded tokens, {name}</h2>" + top_decoded[r].round(3).to_html(index=False)
                         for r, name in (("logithead", "Logit-head"), ("jhead", "J-head")))
               + "<h2>Last-token readouts</h2>" + readout_table.to_html(index=False) + "<h2>Prompts</h2>")
    _download = mo.download(data=headvis.viewer_html(detail, head, order=list(range(len(detail))), header=_header,
                                                     decodes=decodes, tokenizer=lm.tokenizer).encode(),
                            filename=f"headvis_{_site}.html", label="Save view")
    _defs = "\n".join(f"- **{k}**: {v}." for k, v in headvis.SCORES.items())

    _sidebar = mo.vstack([mo.hstack([layer_ui, head_ui], justify="start", gap=1),
                          mo.md("**Find a head** · tick a row to select it"),
                          finder], gap=0.75).style({"min-width": "0", "overflow-x": "auto"})
    _main = mo.vstack([
        mo.hstack([mo.md(f"## {_site}"),
                   mo.md(f"{len(prompts)} prompt(s), {min(_lengths)}–{max(_lengths)} tokens"), _download],
                  justify="start", gap=2, align="center"),
        tiles,
        mo.hstack([mo.vstack([hist_max, hist_dist], gap=0.5), chips], justify="start", gap=2, widths=[1, 1.6]),
        decoded,
        mo.md("**Top sequences by max attention** · hovering a token also shows what the head writes there"),
        mo.iframe(viewer, height="480px"),
        mo.hstack([mo.md("**What it writes at the last token** (Logit-head and J-head, top 5)"), target_text,
                   mo.md(readout_note)], justify="start", gap=2, align="center"),
        mo.ui.table(readout_table, selection=None, show_download=False, show_search=False,
                    show_column_summaries=False, show_data_types=False, pagination=False,
                    wrapped_columns=["Logit-head top 5", "J-head top 5"]),
        mo.accordion({"What the scores are": mo.md(
            "Means over the prompts. Scores skip the first query (BOS can attend only to itself); *max* scores "
            "and the token view skip the BOS key, where most heads put most of their attention.\n\n" + _defs
            + "\n- **induction (random)**: as *induction*, on BOS + 50 distinct random tokens repeated once "
            "(Neuronpedia's score; prompt-independent).\n- **By word**: every head's rank of the word (0 = top) "
            "under the Logit-head and J-head readouts, at the last token of each prompt or at every position "
            "but BOS; *%* is the share of prompts (positions) with the word in the top *k*, *median* its median "
            "rank. With variants, the best rank among the word's single-token forms.")}),
    ], gap=0.75)

    _set_view = mo.vstack([
        mo.hstack([set_task, set_version, set_size, set_order], justify="start", gap=2, align="center"),
        mo.hstack([mo.md("Read with"), set_readout, set_k, mo.md("at"), set_mode], justify="start", gap=1,
                  align="center"),
        set_panel,
        mo.md("**Across tasks** · the same heads on other tasks"),
        across_panel,
        mo.accordion({"How the set view works": mo.md(
            "- **Sets**: the LRP-T sets of `results/heads/<task>.json`, the heads with the best LRP-T score for the "
            "chosen task words; *Heads of* follows the task of the prompts unless a task is picked. *shared* is "
            "the shared set (`results/shared/heads.json`), ranked by the mean TF-IDF LRP-T score over its tasks. "
            "*LRP-T rank* counts over all heads (1 = best).\n"
            "- **At the last token of each prompt**: each head's output at the last token of every prompt above, "
            "read with J-head (or Logit-head); a token's % is the share of prompts with it in the head's top *k*, "
            "and each head shows its *k* most frequent tokens. **At the task's mean**: the head's mean output, "
            "the one stage 3 adds at the last token of the patched prompt (`patch.mean_z`; the scale does not "
            "matter, since the readout ends in the final norm). Tokens are then in rank order.\n"
            "- **Task words**: the share of prompts on which the head's top *k* holds a word of the task's list "
            "(`materials/word_lists.json`, 30 words, the method of `tfidf_words.tex`; a token counts as a word by "
            "its lower-cased form, as there). The lists were themselves built from J-head readings of all heads, "
            "so a J-head match is partly built in: read them as a guide, not as a test.\n"
            "- **Across tasks**: the same heads on each chosen task's prompts (the wording and items above), or on "
            "each task's own mean; outlines and *task words* use each column's own list.")}),
    ], gap=0.75)
    # A global name, or marimo never hears of a tab change (and a rebuild would fall back to One head).
    _sum_view = mo.vstack([
        mo.hstack([sum_terms, mo.md(
            "One term per line, or several joined by `+` and `-`:\n\n"
            "- `L13H22`: one head; with a coefficient `-L14H12`, `0.5 L13H21`, `2*L14H5`;\n"
            "- `set`: every head of the set in the Head set tab; `antonym/tfidf/40`, `shared/tfidf/20`: an "
            "identified set (names as under Identified sets);\n"
            "- `@ synonym` after a term: read it from that task's mean instead of the activations below, e.g. "
            "`L13H22 - L13H22 @ synonym`.")], widths=[1, 1.3], gap=2, align="start"),
        mo.hstack([mo.md("Activations:"), sum_source], justify="start", gap=1, align="center"),
        mo.hstack([mo.md("Read with"), sum_readout, sum_k], justify="start", gap=1, align="center"),
        sum_panel,
        mo.accordion({"How the sum is read": mo.md(
            "- **A term** is one head, or a set of heads, times its coefficient. Each head's output (its slice of "
            "`z` at the last token) is carried to the last layer by its columns of `J^z` for J-head, or by its "
            "columns of `W_O` for Logit-head, and the vectors are added up.\n"
            "- **Activations**: the mean of `z` over the prompts above (set *Items* to 1 for a single prompt), or "
            "the task's mean, the one stage 3 adds; `@ task` gives a term that task's mean.\n"
            "- **The sum** goes through the final norm and the unembedding, as any readout (in float32 here). "
            "The norm divides by one number, the size of the sum, before its gain, so the logit of a token is "
            "exactly the sum of what each term adds: (unembedding row × gain) · term / size of the sum. The "
            "table splits the logit that way. Read alone, a term is divided by its own size instead, so its "
            "parts here are its own logits times one factor.")}),
    ], gap=0.75)
    views = mo.ui.tabs({"One head": mo.hstack([_sidebar, _main], widths=[1.6, 3], gap=2, align="start"),
                        "Head set": _set_view, "Add heads": _sum_view}, value=get_view(), on_change=set_view)
    mo.vstack([_prompt_row, views])
    return (views,)


if __name__ == "__main__":
    app.run()
