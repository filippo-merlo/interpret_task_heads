"""Keep each task's five best instructions (``ith.instructions.choose``) once the pools are scored (no GPU).

    .venv/bin/python scripts/instructions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import instructions  # noqa: E402

if __name__ == "__main__":
    chosen = instructions.choose()
    print(f"{len(chosen)} tasks: materials/instructions.json")
