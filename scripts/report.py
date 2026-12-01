"""Collect the results of every task into tables (no GPU). Each table holds the tasks that have finished
the stage it reports; tasks are grouped by type (``tasks.TYPES``).

- ``results/accuracy.csv``: per task, version and size, the patched accuracy, with the unpatched accuracy of
  the same items;
- ``tables/patching.tex``: the ``tfidf`` sets and the shared set of every patched task, grouped by type, with
  the mean (a long table that breaks across pages, with its caption);
- ``tables/pham.tex``: the mean accuracy with Pham et al.'s own task words against TF-IDF on the tasks that
  have them (``ith.pham``, ``scripts/pham.py``);
- ``tables/instructions.tex``: per task of the study, its pool, the training accuracy of its five instructions
  and without instruction, and its training and test items (a long table, with its caption);
- ``tables/task_words.tex``: the TF-IDF task words of every instruction (``materials/task_words.json``).

    .venv/bin/python scripts/report.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ith import RESULTS, ROOT, instructions, patch, pham, ranks, shared, tasks  # noqa: E402
from ith.identify import HEADS, SIZES  # noqa: E402
from ith.patch import PATCHING  # noqa: E402

TABLES = ROOT / "tables"
PATCHED = [t for t in tasks.TASKS if (PATCHING / f"{t}.csv").exists()]
IDENTIFIED = [t for t in tasks.TASKS if (HEADS / f"{t}.json").exists()]
SCORED = [t for t in tasks.STUDY if (instructions.SCORES / f"{t}.npz").exists() and ranks.path(t).exists()]
WORDED = [t for t in tasks.TASKS if tasks.has_task_words(t)]


def groups(members: list[str]) -> dict[str, list[str]]:
    """Type (capitalised) -> the given tasks of that type, in ``tasks.TASKS`` order."""
    out: dict[str, list[str]] = {}
    for task in members:
        out.setdefault(tasks.TYPES[task][0].upper() + tasks.TYPES[task][1:], []).append(task)
    return out


NAMES = {"antonym": "antonym", "synonym": "synonym", "singular-plural": "singular--plural",
         "present-past": "present--past", "country-capital": "country--capital",
         "country-currency": "country--currency", "landmark-country": "landmark--country",
         "park-country": "park--country", "product-company": "product--company", "next_item": "next-item",
         "prev_item": "prev-item", "english-french": "English--French", "english-german": "English--German",
         "english-spanish": "English--Spanish"}


# tasks whose every answer begins with the bare space token (numbers), so that the first-token score only
# checks that a number is begun
SPACE_TARGET = {"word_length"}


def name(task: str, mark: bool = False) -> str:
    """The task's name; with ``mark``, a dagger on the tasks of ``SPACE_TARGET``."""
    return NAMES.get(task, task.replace("_", " ").replace("-", "--")) + (
        "$^\\dagger$" if mark and task in SPACE_TARGET else "")


VERSION_NAMES = {"tfidf": "TF-IDF", "yang": "Yang", "pham": "Pham"}


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("_", "\\_").replace("{", "\\{") \
        .replace("}", "\\}").replace("#", "\\#").replace("'", "\\textquotesingle{}").replace("\n", "\\textbackslash{}n")


FULL = [t for t in PATCHED if tasks.versions(t) == tasks.VERSIONS]  # tasks with every version


def accuracy() -> dict:
    """(task, version, size) -> patched accuracy; (task, '', 0) -> unpatched."""
    out = {}
    for task in PATCHED:
        with (PATCHING / f"{task}.csv").open() as f:
            rows = list(csv.DictReader(f))
        out[(task, "", 0)] = float(rows[0]["accuracy"])
        for version in tasks.versions(task):
            for n in SIZES:
                acc = [float(r["accuracy"]) for r in rows if r["version"] == version and int(r["n_heads"]) == n]
                out[(task, version, n)] = sum(acc) / len(acc)
    return out


def write_accuracy(acc: dict) -> None:
    with (RESULTS / "accuracy.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "version", "n_heads", "accuracy", "unpatched"])
        for task in PATCHED:
            for version in tasks.versions(task):
                for n in SIZES:
                    writer.writerow([task, version, n, f"{acc[(task, version, n)]:.4f}", f"{acc[(task, '', 0)]:.4f}"])


def shared_accuracy() -> dict:
    """(task, size) -> accuracy with the shared set."""
    out = {}
    for task in PATCHED:
        path = shared.PATCHING / f"{task}.csv"
        if path.exists():
            with path.open() as f:
                for r in csv.DictReader(f):
                    if r["version"] == "shared":
                        out[(task, int(r["n_heads"]))] = float(r["accuracy"])
    return out


def table_patching(acc: dict, common: dict) -> str:
    """The tfidf sets and the shared set of every patched task, as a long table, one column group per size."""
    cols = 1 + 2 * len(SIZES)
    head = (" & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n} heads}}" for n in SIZES) + " \\\\\n"
            + "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(SIZES))) + "\n"
            + "Task & Unpatched & " + " & ".join("Task & Shared" for _ in SIZES) + " \\\\\n\\midrule\n")
    body = ""
    for group, members in groups(PATCHED).items():
        body += f"\\multicolumn{{{cols + 1}}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            body += f"{name(task, mark=True)} & {acc[(task, '', 0)]:.2f} & " + " & ".join(
                f"{acc[(task, 'tfidf', n)]:.2f} & {common[(task, n)]:.2f}" for n in SIZES) + " \\\\\n"
    mean = lambda f: f"{sum(f(t) for t in PATCHED) / len(PATCHED):.2f}"
    body += (f"\\midrule\nMean, {len(PATCHED)} tasks & {mean(lambda t: acc[(t, '', 0)])} & "
             + " & ".join(f"{mean(lambda t: acc[(t, 'tfidf', n)])} & {mean(lambda t: common[(t, n)])}"
                          for n in SIZES) + " \\\\\n")
    caption = ("Top-1 accuracy of the answer's first token on each task's test items, prompted without "
               "instruction: unpatched, with the task's TF-IDF set and with the shared set added (scale 1). "
               "$^\\dagger$Every answer begins with the bare space token.")
    return (f"\\begin{{longtable}}{{@{{}}l{'c' * cols}@{{}}}}\n"
            f"\\caption{{{caption}}}\\label{{tab:patching}}\\\\\n\\toprule\n{head}\\endfirsthead\n"
            f"\\toprule\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{body}\\end{{longtable}}\n")


def table_instructions() -> str:
    """Per task: pool size, training accuracy of the five instructions (range) and without one, items."""
    head = ("Task & Pool & Five instructions & No instruction & Training items & Test items \\\\\n"
            "\\midrule\n")
    body = ""
    for group, members in groups(SCORED).items():
        body += f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            with np.load(instructions.SCORES / f"{task}.npz", allow_pickle=True) as d:
                share = d["share"]
            best = np.sort(share)[::-1][:instructions.N_BEST]
            train = tasks.split(task)["A"]
            plain = ranks.correct(task, tasks.QA)[train].mean()
            kept = ranks.studied(task)
            test = f"{len(patch.test_items(task)):,}" if kept else "--"
            body += (f"{name(task)} & {len(share)} & {best.min():.2f}--{best.max():.2f} & {plain:.2f} & "
                     f"{len(ranks.filter_set(task, 'A')):,} & {test} \\\\\n")
    caption = ("Each task's pool (its instructions of at most 16 tokens), the training accuracy of its five "
               "instructions (lowest--highest) and of its training items without instruction, its training "
               "items that all five instructions answer correctly and its test items; --: not studied (fewer "
               "than 20 such training items).")
    return ("\\begin{longtable}{@{}lrcccc@{}}\n"
            f"\\caption{{{caption}}}\\label{{tab:instructions}}\\\\\n\\toprule\n{head}\\endfirsthead\n"
            f"\\toprule\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{body}\\end{{longtable}}\n")


def table_task_words() -> str:
    """The TF-IDF task words of every instruction."""
    rows = ""
    for group, members in groups(WORDED).items():
        rows += f"\\multicolumn{{3}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            for k, w in enumerate(tasks.TEMPLATES):
                text, spans = tasks.task_word_spans("tfidf", task, w)
                words = ", ".join(tex(text[s:e]) for s, e in spans) or "--"
                label = name(task) if k == 0 else ""
                rows += f"{label} & \\texttt{{{tex(text)}}} & {words} \\\\\n"
    cols = ("@{}>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash\\footnotesize}X"
            ">{\\raggedright\\arraybackslash}p{3.0cm}@{}")
    head = "\\toprule\nTask & Instruction & Task words \\\\\n\\midrule\n"
    return (f"\\begin{{xltabular}}{{\\textwidth}}{{{cols}}}\n"
            "\\caption{The TF-IDF task words of each instruction; --: none.}\\label{tab:words}\\\\\n"
            f"{head}\\endfirsthead\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{rows}\\end{{xltabular}}\n")


def table_pham(acc: dict, common: dict) -> str:
    """Mean accuracy over the tasks with Pham et al.'s own task words (``ith.pham``): each task's set and
    the shared set, with the TF-IDF words and with theirs."""
    members = [t for t in pham.members() if (pham.SHARED / "patching" / f"{t}.csv").exists()]
    if not members:
        return ""
    ours, theirs = {}, {}
    for task in members:
        for kind, folder, version in (("task", pham.PHAM, pham.VERSION), ("shared", pham.SHARED, "shared")):
            with (folder / "patching" / f"{task}.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert float(rows[0]["accuracy"]) == acc[(task, "", 0)], task  # the same items, unpatched
            for r in rows:
                if r["version"] == version:
                    theirs[(task, kind, int(r["n_heads"]))] = float(r["accuracy"])
        for n in SIZES:
            ours[(task, "task", n)], ours[(task, "shared", n)] = acc[(task, "tfidf", n)], common[(task, n)]
    mean = lambda d, kind, n: f"{sum(d[(t, kind, n)] for t in members) / len(members):.2f}"
    body = ""
    for kind, label in (("task", "Each task's"), ("shared", "Shared")):
        for k, (words, d) in enumerate((("TF-IDF", ours), ("\\citet{pham2026fast}", theirs))):
            body += (f"{label if k == 0 else ''} & {words} & "
                     + " & ".join(mean(d, kind, n) for n in SIZES) + " \\\\\n")
    unpatched = sum(acc[(t, "", 0)] for t in members) / len(members)
    caption = (f"Mean accuracy over the {len(members)} tasks whose five instructions all hold task words of "
               "\\citet{pham2026fast}, with heads identified by our TF-IDF task words or by theirs. The TF-IDF "
               f"shared set is the one of Sec.~\\ref{{sec:res-shared}}, built from all {len(PATCHED)} tasks. "
               f"Theirs is built from the {len(members)} tasks. Without a patch, the mean is {unpatched:.2f}.")
    return ("\\begin{table}[tbp]\n\\centering\n"
            f"\\caption{{{caption}}}\\label{{tab:pham}}\n"
            f"\\begin{{tabular}}{{@{{}}ll{'c' * len(SIZES)}@{{}}}}\n\\toprule\n"
            "Set & Task words & " + " & ".join(f"{n} heads" for n in SIZES) + " \\\\\n\\midrule\n"
            f"{body}\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")


def main() -> None:
    acc = accuracy()
    write_accuracy(acc)
    TABLES.mkdir(exist_ok=True)
    common = shared_accuracy()
    (TABLES / "patching.tex").write_text(table_patching(acc, common))
    (TABLES / "pham.tex").write_text(table_pham(acc, common))
    (TABLES / "instructions.tex").write_text(table_instructions())
    (TABLES / "task_words.tex").write_text(table_task_words())
    print(f"{len(PATCHED)} of {len(tasks.TASKS)} tasks patched, {len(IDENTIFIED)} identified, "
          f"{len(SCORED)} with instruction scores, {len(WORDED)} with task words")
    for label, members in (("all patched", PATCHED), ("with every version", FULL)):
        if not members:
            continue
        print(f"{label} ({len(members)} tasks): unpatched {sum(acc[(t, '', 0)] for t in members) / len(members):.3f}")
        for n in SIZES:
            means = {v: sum(acc[(t, v, n)] for t in members) / len(members) for v in tasks.VERSIONS
                     if all((t, v, n) in acc for t in members)}
            print(f"  {n} heads: " + ", ".join(f"{VERSION_NAMES[v]} {m:.3f}" for v, m in means.items()))


if __name__ == "__main__":
    main()
