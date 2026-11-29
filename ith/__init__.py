"""Attention heads that trigger simple tasks: identified by LRP-T, patched head by head, read with Logit-head
and J-head."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MATERIALS = ROOT / "materials"
YANG = ROOT / "third_party" / "Lexical_Task_Representations"

LENS_KEY = "llama3.1-8b-it"  # head_level_jlens's lens of Llama-3.1-8B-Instruct
READOUTS = ("logithead", "jhead")
