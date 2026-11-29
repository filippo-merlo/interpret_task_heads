"""Run the three stages on some tasks, on one GPU: behaviour, identification, patching.

A stage whose output exists is skipped, so the run can be restarted.

    .venv/bin/python scripts/pipeline.py --gpu 0 --tasks antonym synonym
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import gpu, tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gpu", type=int, required=True, help="nvidia-smi index")
    parser.add_argument("--tasks", nargs="+", choices=tasks.TASKS, default=list(tasks.TASKS))
    args = parser.parse_args()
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
