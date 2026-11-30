"""Run the three stages on some tasks, on one GPU: behaviour, identification, patching.

A stage whose output exists is skipped, so the run can be restarted. Identification stops at the relevance
rows for a task without task words, and patching waits for the head sets.

    .venv/bin/python scripts/pipeline.py --gpu 0 --tasks antonym synonym
    .venv/bin/python scripts/pipeline.py --pending   # tasks with a stage left to run, largest first (no GPU)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import gpu, tasks  # noqa: E402


def pending(task: str) -> bool:
    """Whether a stage of ``task`` is left that can run now."""
    from ith import behaviour, identify, patch

    if not all(behaviour.path(task, w).exists() for w in tasks.WORDINGS):
        return True
    if not (identify.HEADS / f"{task}.json").exists():
        if not identify.pool(task):
            return False
        return not (identify.RELEVANCE / f"{task}.npz").exists() or tasks.has_task_words(task)
    return not (patch.PATCHING / f"{task}.csv").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", type=int, help="nvidia-smi index")
    parser.add_argument("--tasks", nargs="+", choices=tasks.TASKS, default=list(tasks.TASKS))
    parser.add_argument("--pending", action="store_true", help="print the tasks with a stage left, largest first")
    args = parser.parse_args()
    if args.pending:
        print("\n".join(sorted((t for t in args.tasks if pending(t)), key=lambda t: -len(tasks.dataset(t)))))
        return
    if args.gpu is None:
        parser.error("--gpu is required")
    gpu.pin(args.gpu)

    from ith import behaviour, identify, patch
    from ith.model import LM

    lm = LM.load()
    for task in args.tasks:
        behaviour.run(lm, task)
        identify.run(lm, task)
        patch.run(lm, task)


if __name__ == "__main__":
    main()
