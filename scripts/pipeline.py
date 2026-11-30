"""Run one stage of the study on some tasks, on one GPU. Stages, in order:

- ``instructions``: every short instruction of the task's pool scored on the training items
  (``ith.instructions``); ``scripts/instructions.py`` then keeps each task's best five;
- ``prepare``: first-token ranks (``ith.ranks``); for a studied task, the relevance rows of its head-score
  prompts (``identify.relevance``) and the J-head readings of its mean prompts (``words.read``);
- ``patch``: once the task words exist (``scripts/task_words.py lists``), the head sets
  (``identify.run``) and their patching (``patch.run``);
- ``shared``: once the shared set exists (``scripts/shared.py sets``), its patching (``shared.run``).

A step whose output exists is skipped, so a stage can be restarted. ``--pending`` prints the study's tasks
with a step of the stage left, largest first (no GPU).

    .venv/bin/python scripts/pipeline.py prepare --gpu 0 --tasks antonym synonym
    .venv/bin/python scripts/pipeline.py patch --pending
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import gpu, tasks  # noqa: E402

STAGES = ("instructions", "prepare", "patch", "shared")


def pending(stage: str, task: str) -> bool:
    """Whether ``task`` has a step of ``stage`` left that can run now."""
    from ith import identify, instructions, patch, ranks, shared, words

    if stage == "instructions":
        return not (instructions.SCORES / f"{task}.npz").exists()
    if stage == "prepare":
        if not ranks.path(task).exists():
            return True
        return ranks.studied(task) and not ((identify.RELEVANCE / f"{task}.npz").exists()
                                            and (words.READINGS / f"{task}.npz").exists())
    if not ranks.path(task).exists() or not ranks.studied(task):
        return False
    if stage == "patch":
        return tasks.has_task_words(task) and not (patch.PATCHING / f"{task}.csv").exists()
    return shared.SETS.exists() and task in shared.members() and not (shared.PATCHING / f"{task}.csv").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--gpu", type=int, help="nvidia-smi index")
    parser.add_argument("--tasks", nargs="+", choices=tasks.STUDY, default=list(tasks.STUDY))
    parser.add_argument("--pending", action="store_true", help="print the tasks with a step left, largest first")
    args = parser.parse_args()
    if args.pending:
        todo = [t for t in args.tasks if pending(args.stage, t)]
        print("\n".join(sorted(todo, key=lambda t: -len(tasks.dataset(t)))))
        return
    if args.gpu is None:
        parser.error("--gpu is required")
    gpu.pin(args.gpu)

    from ith import identify, instructions, patch, ranks, shared, words
    from ith.model import LM

    lm = LM.load()
    for task in args.tasks:
        if args.stage == "instructions":
            instructions.run(lm, task)
        elif args.stage == "prepare":
            ranks.run(lm, task)
            if ranks.studied(task):
                identify.relevance(lm, task)
                words.read(lm, task)
            else:
                print(f"prepare {task}: fewer than {ranks.MIN_FILTER} training items answered by every template; "
                      "not studied", flush=True)
        elif args.stage == "patch":
            identify.run(lm, task)
            patch.run(lm, task)
        else:
            shared.run(lm, task)


if __name__ == "__main__":
    main()
