#!/usr/bin/env bash
# Fetch Yang et al.'s (2026) release, pinned: the datasets of Todd et al. (2024), the instruction
# templates and the task-descriptive terms.
# Usage: scripts/fetch_data.sh   (from the repository root)
set -euo pipefail
cd "$(dirname "$0")/.."

URL=https://github.com/jojozyang/Lexical_Task_Representations.git
COMMIT=f81ef39
DIR=third_party/Lexical_Task_Representations

mkdir -p third_party
[ -d "$DIR" ] || git clone -q "$URL" "$DIR"
git -C "$DIR" checkout -q "$COMMIT"
echo "$DIR at $(git -C "$DIR" rev-parse HEAD)"
