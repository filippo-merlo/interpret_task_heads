"""Figures of the design document (no GPU), from the instruction scores, the ranks and the patched tasks.

- ``figures/patching.pdf``: per task, the accuracy on the test items with the task's TF-IDF set added, with
  the shared set added, and unpatched; one panel per set size;
- ``figures/heads.pdf``: every head by layer and index, shaded by the number of tasks whose 40-head TF-IDF
  set holds it, the heads of the shared 40-head set outlined, with the mean number of a set's heads in each
  layer;
- ``figures/instructions.pdf``: per task, the training accuracy of the pool's instructions (range and
  median), of the five chosen and of the items without instruction.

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
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import ROOT, instructions, ranks, shared, tasks  # noqa: E402
from ith.identify import SIZES, head_sets  # noqa: E402
from ith.patch import PATCHING  # noqa: E402

FIGURES = ROOT / "figures"
VERSION, SET_SIZE = "tfidf", 40
# reference palette: categorical slots 1 (blue), 2 (orange) and 3 (aqua), a light step of the blue ramp for
# ranges, the blue ramp for magnitude, and the chart inks
BLUE, ORANGE, AQUA, BLUE_LIGHT = "#257de0", "#f47230", "#00b894", "#9dc8f7"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"singular-plural": "singular–plural", "present-past": "present–past", "country-capital": "country–capital",
         "country-currency": "country–currency", "landmark-country": "landmark–country",
         "park-country": "park–country", "product-company": "product–company", "next_item": "next-item",
         "prev_item": "prev-item", "english-french": "English–French", "english-german": "English–German",
         "english-spanish": "English–Spanish", "person-instrument": "person–instrument",
         "person-occupation": "person–occupation", "person-sport": "person–sport"}
# tasks whose every answer begins with the bare space token (numbers), so that the first-token score only
# checks that a number is begun
SPACE_TARGET = {"word_length"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def name(task: str) -> str:
    return NAMES.get(task, task.replace("_", " ")) + ("$^\\dagger$" if task in SPACE_TARGET else "")


def patched() -> list[str]:
    return [t for t in tasks.STUDY if (PATCHING / f"{t}.csv").exists() and (shared.PATCHING / f"{t}.csv").exists()]


def accuracies(task: str) -> tuple[float, dict[int, float], dict[int, float]]:
    """Unpatched accuracy, and per set size the accuracy with the task's own set and with the shared set."""
    def read(path, version):
        with path.open() as f:
            rows = list(csv.DictReader(f))
        return float(rows[0]["accuracy"]), {int(r["n_heads"]): float(r["accuracy"]) for r in rows
                                            if r["version"] == version}
    unpatched, own = read(PATCHING / f"{task}.csv", VERSION)
    _, common = read(shared.PATCHING / f"{task}.csv", "shared")
    return unpatched, own, common


def type_rows(members: list[str]) -> list[tuple[str, str]]:
    """Rows top to bottom: a header row per type, then its tasks."""
    rows: list[tuple[str, str]] = []
    for task in members:
        if not rows or tasks.TYPES[task] != tasks.TYPES[rows[-1][1]]:
            rows.append(("type", tasks.TYPES[task]))
        rows.append(("task", task))
    return rows


def style_axis(ax, height: int) -> None:
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.8, height - 0.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2, width=0.5)
    ax.set_xlabel("Accuracy", fontsize=7)


def label_rows(ax, rows, ys, muted=frozenset()) -> None:
    ax.set_yticks(ys)
    ax.set_yticklabels([name(k) if kind == "task" else k.capitalize() for kind, k in rows])
    for label, (kind, key) in zip(ax.get_yticklabels(), rows):
        if kind == "type":
            label.set_fontweight("bold")
            label.set_color(INK2)
        elif key in muted:
            label.set_color(INK2)
            label.set_fontstyle("italic")


def figure_patching(members: list[str]) -> None:
    rows = type_rows(members)
    y = {key: len(rows) - 1 - i for i, key in enumerate(rows)}
    acc = {t: accuracies(t) for t in members}
    fig, axes = plt.subplots(1, len(SIZES), figsize=(6.6, 0.118 * len(rows) + 0.7), sharey=True)
    for ax, n in zip(axes, SIZES):
        for kind, key in rows:
            if kind == "type":
                continue
            yy = y[(kind, key)]
            unpatched, own, common = acc[key]
            ax.plot([min(own[n], common[n]), max(own[n], common[n])], [yy, yy], color=GRID, lw=1.2, zorder=1)
            ax.plot(unpatched, yy, "o", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, zorder=3)
            ax.plot(common[n], yy, "D", ms=3.0, color=AQUA, mec="white", mew=0.5, zorder=4)
            ax.plot(own[n], yy, "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=5)
        style_axis(ax, len(rows))
        ax.set_title(f"{n} heads", fontsize=7.5, color=INK, loc="left", pad=4)
    label_rows(axes[0], rows, [y[k] for k in rows])
    handles = [Line2D([], [], marker="o", ls="", ms=3.6, color=BLUE, mec="white", mew=0.5, label="the task's set"),
               Line2D([], [], marker="D", ls="", ms=3.0, color=AQUA, mec="white", mew=0.5, label="shared set"),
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
    m = len(members)  # bins: 1 | 2-3 | 4-6 | then up to a quarter, half, three quarters and all of the tasks
    cuts = [0, 1, 3, 6, m // 4, m // 2, (3 * m) // 4, m]
    bounds = [c + 0.5 for c in cuts]
    labels = [f"{a + 1}–{b}" if b > a + 1 else str(b) for a, b in zip(cuts[:-1], cuts[1:])]
    cmap = ListedColormap(RAMP)
    cmap.set_under("#f4f6f9")
    fig = plt.figure(figsize=(6.6, 3.9))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 0.22, 0.035], wspace=0.08)
    ax, bar, cax = fig.add_subplot(grid[0]), fig.add_subplot(grid[1]), fig.add_subplot(grid[2])
    im = ax.imshow(count, origin="lower", cmap=cmap, norm=BoundaryNorm(bounds, cmap.N), aspect="auto",
                   interpolation="nearest")
    for layer, head in shared.sets()[str(SET_SIZE)]:
        ax.add_patch(Rectangle((head - 0.5, layer - 0.5), 1, 1, fill=False, ec=INK, lw=0.9, zorder=3))
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fill=False, ec=INK, lw=0.9, label=f"shared {SET_SIZE}-head set")],
              loc="upper right", bbox_to_anchor=(1.0, 1.07), frameon=False, fontsize=7, handlelength=1.0)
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


def instruction_accuracy(task: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Training accuracy of every pool instruction, of the five chosen, and of the items without instruction."""
    with np.load(instructions.SCORES / f"{task}.npz", allow_pickle=True) as d:
        share = d["share"]
    best = np.sort(share)[::-1][:instructions.N_BEST]
    train = tasks.split(task)["A"]
    return share, best, float(ranks.correct(task, tasks.QA)[train].mean())


def figure_instructions(members: list[str]) -> None:
    # rows: a header row per type, then its tasks; the types are cut into two columns of about equal length
    by_type: dict[str, list[str]] = {}
    for task in members:
        by_type.setdefault(tasks.TYPES[task], []).append(task)
    blocks = [[("type", ty)] + [("task", t) for t in ts] for ty, ts in by_type.items()]
    total, run, cut = sum(map(len, blocks)), 0, len(blocks)
    for i, block in enumerate(blocks):
        if run + len(block) / 2 > total / 2:
            cut = i
            break
        run += len(block)
    columns = [[r for b in blocks[:cut] for r in b], [r for b in blocks[cut:] for r in b]]
    height = max(map(len, columns))
    acc = {t: instruction_accuracy(t) for t in members}
    dropped = frozenset(t for t in members if not ranks.studied(t))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 0.118 * height + 0.75))
    for ax, rows in zip(axes, columns):
        for i, (kind, key) in enumerate(rows):
            if kind == "type":
                continue
            yy = height - 1 - i
            share, best, plain = acc[key]
            ax.plot([share.min(), share.max()], [yy, yy], color=BLUE_LIGHT, lw=2.2, solid_capstyle="round", zorder=2)
            ax.plot(np.median(share), yy, "|", ms=5, mew=1.0, color=INK2, zorder=3)
            ax.plot(best.mean(), yy, "o", ms=3.6, color=BLUE, mec="white", mew=0.5, zorder=5)
            ax.plot(plain, yy, "o", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, zorder=4)
        style_axis(ax, height)
        label_rows(ax, rows, [height - 1 - i for i in range(len(rows))], muted=dropped)
    handles = [Line2D([], [], color=BLUE_LIGHT, lw=2.2, label="pool, range"),
               Line2D([], [], marker="|", ls="", ms=5, mew=1.0, color=INK2, label="pool, median"),
               Line2D([], [], marker="o", ls="", ms=3.6, color=BLUE, mec="white", mew=0.5,
                      label="five chosen, mean"),
               Line2D([], [], marker="o", ls="", ms=3.4, mfc="white", mec=ORANGE, mew=0.9, label="no instruction")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.54, 1.0),
               handletextpad=0.4, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.975), w_pad=1.5)
    save(fig, "instructions")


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
    scored = [t for t in tasks.STUDY if (instructions.SCORES / f"{t}.npz").exists() and ranks.path(t).exists()]
    figure_instructions(scored)
    print(f"figures/instructions.pdf: {len(scored)} tasks")


if __name__ == "__main__":
    main()
