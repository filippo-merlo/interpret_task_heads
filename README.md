# interpret_task_heads

Attention heads that trigger simple tasks in Llama-3.1-8B-Instruct, and tools to see what they do.

The tasks are the 54 of Todd et al. that Davidson et al. give instructions for (antonym, country–capital,
English–French, capitalize, choose-first-of-3, …) and Yang et al.'s 18 two-hop tasks
(landmark–country–capital, antonym in French, …): 72 in all. Each has five instruction templates in Yang
et al.'s form, a cloze and four `"<instruction> Q: {x}\nA:"`, in `materials/templates.json`. They are Yang
et al.'s own where they wrote them, ours elsewhere. For each task the pipeline:

1. **identifies** the task's heads with **LRP-T**. A head's score is the AttnLRP relevance, for the
   answer, of the last token's attention to the task words of the instruction. The set is the 20 or
   40 best-scoring heads.
2. **patches** them into the zero-shot prompt `" x:"`, which does not state the task. Each head's
   output at the last token is replaced by twice its mean over prompts of the task, and the model's
   reply is scored.

The task words come in three versions (`materials/task_words.json`):

- `tfidf`: from what heads decode on the task's prompts, by the method of `tfidf_words.pdf`. This is the
  default, and the only version for most tasks: it covers the 53 simple tasks (not two-hop) that have
  identification prompts.
- `yang`: Yang et al.'s task-descriptive terms, for the first 14 tasks.
- `pham`: Pham et al.'s intensional frame, for the first 14 tasks.

Each version gives its own head sets. The two-hop tasks have no task words yet. `design.pdf` gives the background, the method and the setup.

`tfidf_words.pdf` gives the TF-IDF method for choosing task words. `scripts/task_words.py` runs it on every
simple task (not two-hop) with identification prompts: J-head readings on one GPU (`read`, a few seconds per
task, into `data/readings/`), then the lists and the template words they mark (`lists`, CPU), written to
`materials/word_lists.json` and to the `tfidf` version of `materials/task_words.json`. The WikiText passages it compares with are in `materials/wikitext.json`.

```bash
.venv/bin/python scripts/task_words.py read --gpu 0 --wikitext
.venv/bin/python scripts/task_words.py lists
```

## Install

Needs a CUDA GPU with about 20 GB free, [uv](https://docs.astral.sh/uv/), and a checkout of
[head_level_jlens](https://github.com/filippo-merlo/head_level_jlens) next to this one
(`../head_level_jlens`, with its `vendor/jacobian-lens`). head_level_jlens provides the model
loader, the hooks and the Head-JLens readout.

```bash
uv sync
scripts/fetch_data.sh        # Yang et al.'s datasets and templates, pinned, into third_party/
```

## Run

```bash
scripts/run.sh 0 3 5                         # every task with a stage left, over GPUs 0, 3 and 5, then the report
.venv/bin/python scripts/pipeline.py --pending # which tasks those are
.venv/bin/python scripts/pipeline.py --gpu 0 --tasks antonym   # one task on one GPU
.venv/bin/python scripts/report.py           # tables from whatever has finished
.venv/bin/python scripts/figures.py          # figures of the design document
.venv/bin/python scripts/shared.py sets      # one set for all tasks: the best mean LRP-T score (no GPU)
.venv/bin/python scripts/shared.py patch --gpu 0   # patched into every task with its own means
```

Each task runs three stages, and a stage whose output exists is skipped:

| Stage | Writes |
|---|---|
| behaviour: unpatched replies to every prompt | `data/behaviour/<task>/<wording>.jsonl.gz` |
| identify: relevance rows, then scores and sets once the task has task words | `data/relevance/<task>.npz`, `results/heads/<task>.json` |
| patch: patched replies on half B, once the sets exist | `results/patching/<task>.csv`, `results/answers/<task>.jsonl.gz` |

The report writes `results/accuracy.csv` and `tables/*.tex`, and the figure script `figures/*.pdf`, for the tasks that have finished. Once the
replies and relevance rows exist, identifying and patching the 53 tasks with task words takes about ten
minutes on three A100s. To redo a task's sets and patching (say, after its task words change), delete
`results/heads/<task>.json`, `results/patching/<task>.csv` and `results/answers/<task>.jsonl.gz`.

## Look at a head

```bash
uv run marimo run notebooks/headvis.py --headless --port 2719
```

The notebook is a HeadVis view for any head on the task prompts or on your own text. For each head
it shows:

- its attention scores and the tokens it attends to most;
- what it writes, under Logit-head and J-head;
- a search over all heads by the word they decode.

The identified sets are listed under "Identified sets". The "Head set" tab shows what every head of a
set writes (a task's LRP-T set, or the shared set), with the words of the task's list outlined: at the
last token of the prompts, at the mean that is patched in, and on other tasks side by side. From a laptop, run
`ssh -N -L 2719:localhost:2719 <node>` and open http://localhost:2719. You can also open the
notebook in VS Code's marimo extension with this repository's `.venv`.

## Layout

```
ith/tasks.py       tasks, prompts, item split, task-word masks
ith/scoring.py     answer cut and flexible score
ith/model.py       model wrapper: batched passes, generation, head patching, lens
ith/lrp.py         AttnLRP relevance of the last token's attention
ith/behaviour.py   stage 1
ith/identify.py    stage 2
ith/patch.py       stage 3
ith/headvis.py     computations behind the notebook
ith/words.py       task words by TF-IDF: J-head readings, lists, marked template words
ith/shared.py      a shared set: mean score over tasks, patched into every task (results/shared/)
```
