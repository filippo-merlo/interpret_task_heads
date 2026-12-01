"""Pham et al.'s own task words (``ith.pham``): ``words`` writes the ``pham`` version of
``materials/task_words.json`` for the studied tasks whose five instructions all hold a frame string (the
version's old entries, made for the old templates, are replaced); ``sets`` scores the heads of those tasks and
builds the shared set (CPU, tokenizer only); ``patch`` patches the task sets and the shared set on one GPU
(all members by default; done steps are skipped).

    .venv/bin/python scripts/pham.py words
    .venv/bin/python scripts/pham.py sets
    .venv/bin/python scripts/pham.py patch --gpu 0 --tasks antonym synonym
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import LENS_KEY, MATERIALS, gpu, tasks  # noqa: E402

TASK_WORDS = MATERIALS / "task_words.json"


def words() -> None:
    from ith import pham, ranks

    out, missing = {}, []
    for task in tasks.STUDY:
        if not ranks.studied(task):
            continue
        templates = pham.marked(task)
        if templates is None:
            missing.append(task)
        else:
            out[task] = templates
    marked = json.loads(TASK_WORDS.read_text())
    marked[pham.VERSION] = out
    TASK_WORDS.write_text(json.dumps(marked, indent=1, ensure_ascii=False) + "\n")
    for task in out:  # each bracketed template must give back the template
        for template in tasks.TEMPLATES:
            tasks.task_word_spans(pham.VERSION, task, template)
    print(f"pham words for {len(out)} studied tasks; left out (an instruction without a frame string): "
          + ", ".join(missing))


class _Tokenizer:
    """What ``identify.scores`` needs of an ``LM``: its tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def sets() -> None:
    from transformers import AutoTokenizer

    from ith import pham
    from src.config import LENSES

    spec = LENSES[LENS_KEY]
    lm = _Tokenizer(AutoTokenizer.from_pretrained(spec.hf_model_id))
    for task in pham.members():
        out = pham.identify_task(lm, task, spec.n_heads)["versions"][pham.VERSION]
        print(f"{task}: {out['prompts']} prompts")
    out = pham.build_shared(spec.n_heads)
    print(f"shared set from {len(out['members'])} tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("words", "sets", "patch"))
    parser.add_argument("--gpu", type=int, help="nvidia-smi index (patch)")
    parser.add_argument("--tasks", nargs="*", choices=tasks.STUDY, default=None)
    args = parser.parse_args()
    if args.stage == "words":
        words()
        return
    if args.stage == "sets":
        sets()
        return
    if args.gpu is None:
        parser.error("patch needs --gpu")
    gpu.pin(args.gpu)
    from ith import pham
    from ith.model import LM

    lm = LM.load()
    for task in pham.members() if args.tasks is None else args.tasks:
        pham.run(lm, task)


if __name__ == "__main__":
    main()
