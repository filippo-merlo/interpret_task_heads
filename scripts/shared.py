"""The shared set (``ith.shared``): ``sets`` builds it from the per-task scores (CPU); ``patch`` patches it into
some tasks on one GPU (all members by default; a task already patched is skipped).

    .venv/bin/python scripts/shared.py sets
    .venv/bin/python scripts/shared.py patch --gpu 0 --tasks antonym synonym
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import gpu, tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=("sets", "patch"))
    parser.add_argument("--gpu", type=int, help="nvidia-smi index (patch)")
    parser.add_argument("--tasks", nargs="*", choices=tasks.TASKS, default=None)
    args = parser.parse_args()
    if args.stage == "sets":
        from ith import shared

        out = shared.build()
        for n, heads in out["sets"].items():
            print(f"{n} heads from {len(out['members'])} tasks: layers {sorted(l for l, _ in heads)}")
        return
    if args.gpu is None:
        parser.error("patch needs --gpu")
    gpu.pin(args.gpu)
    from ith import shared
    from ith.model import LM

    lm = LM.load()
    for task in shared.members() if args.tasks is None else args.tasks:
        shared.run(lm, task)


if __name__ == "__main__":
    main()
