"""Figures of the design document (no GPU), from the results of the patched tasks.

- ``figures/patching.pdf``: per task, the accuracy of the zero-shot prompt with the task's TF-IDF set patched
  (mean over the template means, and their range) and unpatched; one panel per set size;
- ``figures/heads.pdf``: every head by layer and index, shaded by the number of tasks whose 40-head TF-IDF
  set holds it, with the mean number of a set's heads in each layer.

Each figure is also written as PNG for a quick look.

    .venv/bin/python scripts/figures.py
"""

from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import ROOT, tasks  # noqa: E402
from ith.identify import SIZES, head_sets  # noqa: E402
from ith.patch import PATCHING  # noqa: E402

FIGURES = ROOT / "figures"
VERSION, SET_SIZE = "tfidf", 40
# reference palette: categorical slots 1 (blue) and 2 (orange), a light step of the blue ramp for ranges,
# the blue ramp for magnitude, and the chart inks
BLUE, ORANGE, BLUE_LIGHT = "#257de0", "#f47230", "#9dc8f7"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"singular-plural": "singular–plural", "present-past": "present–past", "country-capital": "country–capital",
         "country-currency": "country–currency", "landmark-country": "landmark–country",
         "park-country": "park–country", "product-company": "product–company", "next_item": "next-item",
         "prev_item": "prev-item", "english-french": "English–French", "english-german": "English–German",
         "english-spanish": "English–Spanish", "person-instrument": "person–instrument",
         "person-occupation": "person–occupation", "person-sport": "person–sport"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def name(task: str) -> str:
    return NAMES.get(task, task.replace("_", " "))


def patched() -> list[str]:
    return [t for t in tasks.SIMPLE if (PATCHING / f"{t}.csv").exists()]


def accuracies(task: str) -> tuple[float, dict[int, list[float]]]:
    """Unpatched accuracy, and the accuracy under each template's mean per set size."""
    with (PATCHING / f"{task}.csv").open() as f:
        rows = list(csv.DictReader(f))
    by = collections.defaultdict(list)
    for r in rows:
        if r["version"] == VERSION:
            by[int(r["n_heads"])].append(float(r["accuracy"]))
    return float(rows[0]["accuracy"]), by


def figure_patching(members: list[str]) -> None:
    # rows top to bottom: a header row per type, then its tasks
    rows: list[tuple[str, str]] = []
    for task in members:
        if not rows or tasks.TYPES[task] != tasks.TYPES[rows[-1][1]]:
            rows.append(("type", tasks.TYPES[task]))
        rows.append(("task", task))
    y = {key: len(rows) - 1 - i for i, key in enumerate(rows)}
    fig, axes = plt.subplots(1, len(SIZES), figsize=(6.6, 0.118 * len(rows) + 0.7), sharey=True)
    for ax, n in zip(axes, SIZES):
        for kind, key in rows:
            yy = y[(kind, key)]
            if kind == "type":
                continue
            unpatched, by = accuracies(key)
            accs = by[n]
            ax.plot([min(accs), max(accs)], [yy, yy], color=BLUE_LIGHT, lw=2.2, solid_capstyle="round", zorder=2)
            ax.plot(np.mean(accs), yy, "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=4)
            ax.plot(unpatched, yy, "o", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, zorder=3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.8, len(rows) - 0.2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
        ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=2, width=0.5)
        ax.set_title(f"{n} heads", fontsize=7.5, color=INK, loc="left", pad=4)
        ax.set_xlabel("Accuracy", fontsize=7)
    axes[0].set_yticks([y[k] for k in rows])
    axes[0].set_yticklabels([name(k[1]) if k[0] == "task" else k[1].capitalize() for k in rows])
    for label, (kind, _) in zip(axes[0].get_yticklabels(), rows):
        if kind == "type":
            label.set_fontweight("bold")
            label.set_color(INK2)
    handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=BLUE, mec="white", mew=0.5,
                      label="patched, mean over the templates' means"),
               Line2D([], [], color=BLUE_LIGHT, lw=2.2, label="range over the templates' means"),
               Line2D([], [], marker="o", ls="", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, label="unpatched")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.56, 1.0),
               handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.985), w_pad=1.2)
    save(fig, "patching")


def figure_heads(members: list[str], n_layers: int = 32, n_heads: int = 32) -> None:
    count = np.zeros((n_layers, n_heads), dtype=int)
    for task in members:
        for layer, head in head_sets(task)[VERSION][str(SET_SIZE)]:
            count[layer, head] += 1
    bounds = [0.5, 1.5, 3.5, 6.5, 13.5, 26.5, 39.5, len(members) + 0.5]  # 1 | 2-3 | 4-6 | 7-13 | 14-26 | 27-39 | 40+
    labels = ["1", "2–3", "4–6", "7–13", "14–26", "27–39", f"40–{len(members)}"]
    cmap = ListedColormap(RAMP)
    cmap.set_under("#f4f6f9")
    fig = plt.figure(figsize=(6.6, 3.9))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 0.22, 0.035], wspace=0.08)
    ax, bar, cax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1]), fig.add_subplot(grid[2])
    im = ax.imshow(count, origin="lower", cmap=cmap, norm=BoundaryNorm(bounds, cmap.N), aspect="auto",
                   interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, n_heads, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_layers, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.6)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(0, n_heads, 4))
    ax.set_yticks(range(0, n_layers, 4))
    ax.tick_params(axis="both", length=2, width=0.5, colors=INK2)
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    for spine in ax.spines.values():
        spine.set_visible(False)
    per_layer = count.sum(1) / len(members)
    bar.barh(range(n_layers), per_layer, height=0.72, color=BLUE, zorder=2)
    bar.set_ylim(-0.5, n_layers - 0.5)
    bar.set_yticks([])
    bar.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for spine in ("top", "right", "left"):
        bar.spines[spine].set_visible(False)
    bar.tick_params(axis="x", length=2, width=0.5, colors=INK2)
    bar.set_xlabel(f"Heads per layer\n(mean over {len(members)} sets)")
    cb = fig.colorbar(im, cax=cax, ticks=[(a + b) / 2 for a, b in zip(bounds[:-1], bounds[1:])])
    cb.ax.set_yticklabels(labels)
    cb.ax.tick_params(length=0, colors=INK2)
    cb.outline.set_visible(False)
    cb.set_label(f"Tasks whose {SET_SIZE}-head set holds the head", color=INK2)
    save(fig, "heads")


def save(fig, stem: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    members = patched()
    figure_patching(members)
    figure_heads(members)
    print(f"figures/patching.pdf, figures/heads.pdf: {len(members)} tasks")


if __name__ == "__main__":
    main()
