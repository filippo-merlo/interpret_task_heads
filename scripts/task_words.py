"""Task words by the TF-IDF method of ``tfidf_words.tex`` (``ith.words``).

``read`` takes the J-head readings of some tasks (and of WikiText) on one GPU; ``lists`` builds every
simple task's list against All contrasts, the other tasks being the other simple tasks that have
identification prompts, and marks the template words they hold. Writes ``materials/word_lists.json`` and
the ``tfidf`` version of ``materials/task_words.json`` (the other versions are left as they are).

    .venv/bin/python scripts/task_words.py read --gpu 0 --wikitext --tasks antonym synonym
    .venv/bin/python scripts/task_words.py lists
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import MATERIALS, gpu, tasks  # noqa: E402

LISTS = MATERIALS / "word_lists.json"
TASK_WORDS = MATERIALS / "task_words.json"


def members() -> list[str]:
    """The simple tasks (not two-hop) that have identification prompts."""
    from ith import identify

    return [t for t in tasks.TASKS if not tasks.TYPES[t].startswith("two-hop") and identify.pool(t)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("read", "lists"))
    parser.add_argument("--gpu", type=int, help="nvidia-smi index (read)")
    parser.add_argument("--tasks", nargs="*", choices=tasks.TASKS, default=None)
    parser.add_argument("--wikitext", action="store_true", help="also read the WikiText passages")
    args = parser.parse_args()
    if args.stage == "read":
        if args.gpu is None:
            parser.error("read needs --gpu")
        gpu.pin(args.gpu)
        from ith import words
        from ith.model import LM

        lm = LM.load()
        if args.wikitext:
            words.read_wikitext(lm)
        for task in members() if args.tasks is None else args.tasks:
            words.read(lm, task)
        return

    from ith import words

    group = members()
    built = words.lists(group)
    out = {"settings": {"depth": words.DEPTH, "length": words.LENGTH, "contrast": "all",
                        "other_tasks": group},
           "tasks": {t: {"words": [[w, round(s, 6)] for w, s in built[t]],
                         "templates": words.marked(t, [w for w, _ in built[t]])} for t in group}}
    LISTS.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    marked = json.loads(TASK_WORDS.read_text())
    marked["tfidf"] = {t: out["tasks"][t]["templates"] for t in group}
    TASK_WORDS.write_text(json.dumps(marked, indent=1, ensure_ascii=False) + "\n")
    bare = [t for t in group if not any("[" in x for x in out["tasks"][t]["templates"])]
    print(f"{len(group)} tasks; no template word marked: {bare or 'none'}")


if __name__ == "__main__":
    main()
