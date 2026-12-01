# interpret_task_heads

Attention heads that trigger simple tasks in Llama-3.1-8B-Instruct, and tools to see what they do.

The study follows Pham et al.'s protocol on their 47 tasks of Todd et al. (antonym, country–capital,
English–French, capitalize, choose-first-of-3, …). A task's instructions are the five of Davidson et al.'s
pool (`materials/instruction_pools.json`, at most 16 tokens) that answer the most training items, each as
`"<instruction>\nQ: {x}\nA:"` (`materials/instructions.json`). Items are split 70/30 into training and test
items, and only the items that all five instructions answer correctly are used. A task with fewer than 20
such training items is left out: 43 tasks remain. For each task the pipeline:

1. **identifies** the task's heads with **LRP-T**. A head's score is the AttnLRP relevance, for the
   answer, of the last token's attention to the task words of the instruction, averaged over 5 training
   prompts per instruction. The set is the 20 or 40 best-scoring heads.
2. **patches** them into the test items asked without instruction, `"Q: {x}\nA:"`. Each head's mean output
   at the last token, over 20 training prompts per instruction, is added to its output there, and the
   answer's first token is scored (top-1).

The task words (version `tfidf` of `materials/task_words.json`) come from what heads decode on the task's
prompts, by the method of `tfidf_words.pdf`: J-head readings of the 100 mean prompts, compared with WikiText
(`materials/wikitext.json`), with the same items without instruction and with the other tasks. The lists are
in `materials/word_lists.json`. A shared set, the heads with the best mean score over tasks, is patched into
every task too. Yang et al.'s 18 two-hop tasks are in the task list but not studied yet. `design.pdf` gives
the background, the method and the setup.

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
scripts/run.sh 0 3 5                         # every step left, over GPUs 0, 3 and 5, then the report
STEPS="patch sets shared report" scripts/run.sh 0 3 5   # only these steps
.venv/bin/python scripts/pipeline.py patch --pending    # tasks with a step of a stage left
.venv/bin/python scripts/pipeline.py patch --gpu 0 --tasks antonym   # one stage, one task, one GPU
.venv/bin/python scripts/report.py           # tables from whatever has finished
.venv/bin/python scripts/figures.py          # figures of the design document
```

`scripts/run.sh` runs these steps in order; GPU stages share out the tasks, largest first, and a step whose
output exists is skipped:

| Step | Writes |
|---|---|
| instructions (GPU): every pool instruction of at most 16 tokens, scored on the training items | `data/pool/<task>.npz` |
| choose: the five best per task | `materials/instructions.json` |
| prepare (GPU): first-token ranks of every item under each instruction and without one; for a task that is kept, relevance rows and J-head readings | `data/ranks/`, `data/relevance/`, `data/readings/` |
| lists: word lists and task words | `materials/word_lists.json`, `materials/task_words.json` |
| patch (GPU): head sets and their patching | `results/heads/<task>.json`, `results/patching/<task>.csv`, `results/answers/<task>.jsonl.gz` |
| sets: the shared set | `results/shared/heads.json` |
| shared (GPU): the shared set patched into every task | `results/shared/patching/`, `results/shared/answers/` |
| report | `results/accuracy.csv`, `tables/*.tex` |

On three A100s the instructions step takes about 1 h 45 min and the rest about 20 minutes. To redo a task's
sets and patching (say, after its task words change), delete `results/heads/<task>.json`,
`results/patching/<task>.csv` and `results/answers/<task>.jsonl.gz`.

To compare with Pham et al.'s own task words (their hand-marked frames, on the tasks whose five instructions
all contain them), run these after the study. They write to `results/pham/`:

```bash
.venv/bin/python scripts/pham.py words       # the pham version of materials/task_words.json
.venv/bin/python scripts/pham.py sets        # head sets per task and the shared set (CPU)
.venv/bin/python scripts/pham.py patch --gpu 0   # their patching
```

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
last token of the prompts, at the mean that is patched in, and on other tasks side by side. The "Add heads"
tab adds head outputs (single heads or sets, with coefficients, optionally from another task's mean), reads
the sum with J-head or Logit-head, and splits each top token's logit into what each term adds. From a laptop, run
`ssh -N -L 2719:localhost:2719 <node>` and open http://localhost:2719. You can also open the
notebook in VS Code's marimo extension with this repository's `.venv`.

## Layout

```
ith/tasks.py         tasks, prompts, item split, task-word masks
ith/instructions.py  instructions: pool scores, the five best
ith/ranks.py         first-token ranks, filter set, head-score and mean samples
ith/model.py         model wrapper: batched passes, answer ranks, head patching, lens
ith/lrp.py           AttnLRP relevance of the last token's attention
ith/identify.py      head scores and sets
ith/patch.py         patching and scoring
ith/words.py         task words by TF-IDF: J-head readings, lists, marked template words
ith/shared.py        a shared set: mean score over tasks, patched into every task (results/shared/)
ith/pham.py          the same with Pham et al.'s own task words, for comparison (results/pham/)
ith/behaviour.py     free-text replies without a patch (data/behaviour/; not used by the study)
ith/scoring.py       answer cut and flexible score of those replies
ith/headvis.py       computations behind the notebook
```
