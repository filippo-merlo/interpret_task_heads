"""Collect the results of every task into tables (no GPU). Each table holds the tasks that have finished
the stage it reports; tasks are grouped by type (``tasks.TYPES``).

- ``results/accuracy.csv``: per task, version and size, the patched accuracy averaged over the template
  means, with the unpatched accuracy of the same items;
- ``tables/versions.tex``: that table for the tasks that have every version (only ``tfidf`` covers every
  task), with the mean over them;
- ``tables/patching.tex``: the ``tfidf`` sets of every patched task, grouped by type, with the mean (a long
  table that breaks across pages, with its caption);
- ``tables/overlap.tex``: heads that two versions' sets share, mean over the tasks that have every version;
- ``tables/behaviour.tex``: unpatched accuracy of the simple tasks under every wording, on all items (a long
  table, with its caption);
- ``tables/task_words.tex``: the task words of every template and version (``materials/task_words.json``).

    .venv/bin/python scripts/report.py
"""

from __future__ import annotations

import csv
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ith import RESULTS, ROOT, behaviour, tasks  # noqa: E402
from ith.identify import HEADS, SIZES, head_sets  # noqa: E402
from ith.patch import PATCHING  # noqa: E402

TABLES = ROOT / "tables"
PATCHED = [t for t in tasks.TASKS if (PATCHING / f"{t}.csv").exists()]
IDENTIFIED = [t for t in tasks.TASKS if (HEADS / f"{t}.json").exists()]
BEHAVED = [t for t in tasks.SIMPLE if all(behaviour.path(t, w).exists() for w in tasks.WORDINGS)]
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


def name(task: str) -> str:
    return NAMES.get(task, task.replace("_", " ").replace("-", "--"))


VERSION_NAMES = {"tfidf": "TF-IDF", "yang": "Yang", "pham": "Pham"}


def tex(s: str) -> str:
    return s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("_", "\\_").replace("{", "\\{") \
        .replace("}", "\\}").replace("#", "\\#").replace("'", "\\textquotesingle{}").replace("\n", "\\textbackslash{}n")


FULL = [t for t in PATCHED if tasks.versions(t) == tasks.VERSIONS]  # tasks with every version


def accuracy() -> dict:
    """(task, version, size) -> patched accuracy, mean over template means; (task, '', 0) -> unpatched."""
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


def table_versions(acc: dict) -> str:
    """Every version at every size, on the tasks that have every version."""
    cols = [(n, v) for n in SIZES for v in tasks.VERSIONS]
    head = (" & & " + " & ".join(f"\\multicolumn{{{len(tasks.VERSIONS)}}}{{c}}{{{n} heads}}" for n in SIZES)
            + " \\\\\n"
            + "".join(f"\\cmidrule(lr){{{3 + i * len(tasks.VERSIONS)}-{2 + (i + 1) * len(tasks.VERSIONS)}}}"
                      for i in range(len(SIZES)))
            + "\nTask & Unpatched & " + " & ".join(VERSION_NAMES[v] for _, v in cols) + " \\\\\n\\midrule\n")
    body = ""
    for group, members in groups(FULL).items():
        body += f"\\multicolumn{{{2 + len(cols)}}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\\n"
        for task in members:
            body += f"{name(task)} & {acc[(task, '', 0)]:.2f} & " + " & ".join(
                f"{acc[(task, v, n)]:.2f}" for n, v in cols) + " \\\\\n"
    keys = [("", 0), *[(v, n) for n, v in cols]]
    body += "\\midrule\nMean & " + " & ".join(f"{sum(acc[(t, *k)] for t in FULL) / len(FULL):.2f}" for k in keys) + " \\\\\n"
    return (f"\\begin{{tabular}}{{@{{}}l{'c' * (1 + len(cols))}@{{}}}}\n\\toprule\n{head}{body}"
            "\\bottomrule\n\\end{tabular}\n")


def table_patching(acc: dict) -> str:
    """The tfidf sets of every patched task, as a long table."""
    head = "Task & Unpatched & " + " & ".join(f"{n} heads" for n in SIZES) + " \\\\\n\\midrule\n"
    body = ""
    for group, members in groups(PATCHED).items():
        body += f"\\multicolumn{{{2 + len(SIZES)}}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            body += f"{name(task)} & {acc[(task, '', 0)]:.2f} & " + " & ".join(
                f"{acc[(task, 'tfidf', n)]:.2f}" for n in SIZES) + " \\\\\n"
    keys = [("", 0), *[("tfidf", n) for n in SIZES]]
    body += (f"\\midrule\nMean, {len(PATCHED)} tasks & "
             + " & ".join(f"{sum(acc[(t, *k)] for t in PATCHED) / len(PATCHED):.2f}" for k in keys) + " \\\\\n")
    caption = ("Accuracy of the zero-shot prompt with the TF-IDF set of each task patched head by head ($\\alpha=2$), "
               "averaged over the means of the templates, and unpatched, on up to 100 items of the second half.")
    return (f"\\begin{{longtable}}{{@{{}}l{'c' * (1 + len(SIZES))}@{{}}}}\n"
            f"\\caption{{{caption}}}\\label{{tab:patching}}\\\\\n\\toprule\n{head}\\endfirsthead\n"
            f"\\toprule\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{body}\\end{{longtable}}\n")


def table_overlap() -> str:
    full = [t for t in IDENTIFIED if tasks.versions(t) == tasks.VERSIONS]
    sets = {t: head_sets(t) for t in full}
    pairs = list(itertools.combinations(tasks.VERSIONS, 2))
    head = ("Heads & " + " & ".join(f"{VERSION_NAMES[a]} and {VERSION_NAMES[b]}" for a, b in pairs)
            + " \\\\\n\\midrule\n")
    body = ""
    for n in SIZES:
        means = [sum(len(set(sets[t][a][str(n)]) & set(sets[t][b][str(n)])) for t in full) / len(full)
                 for a, b in pairs]
        body += f"{n} & " + " & ".join(f"{m:.1f}" for m in means) + " \\\\\n"
    return (f"\\begin{{tabular}}{{@{{}}r{'c' * len(pairs)}@{{}}}}\n\\toprule\n{head}{body}"
            "\\bottomrule\n\\end{tabular}\n")


def table_behaviour() -> str:
    names = {**{w: f"T{int(w[4:]) + 1}" for w in tasks.TEMPLATES}, tasks.SHOT1: "1-shot", tasks.ZERO: "zero-shot"}
    head = "Task & Items & " + " & ".join(names[w] for w in tasks.WORDINGS) + " \\\\\n\\midrule\n"
    body = ""
    for group, members in groups(BEHAVED).items():
        body += f"\\multicolumn{{{2 + len(tasks.WORDINGS)}}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            acc = []
            for w in tasks.WORDINGS:
                rows = behaviour.load(task, w)
                acc.append(sum(r["correct"] for r in rows) / len(rows))
            body += f"{name(task)} & {len(tasks.dataset(task)):,} & " + " & ".join(f"{a:.2f}" for a in acc) + " \\\\\n"
    caption = ("Accuracy on all items of each simple task without a patch, under the five templates (T1--T5), "
               "the one-shot prompt and the zero-shot prompt.")
    return (f"\\begin{{longtable}}{{@{{}}lr{'c' * len(tasks.WORDINGS)}@{{}}}}\n"
            f"\\caption{{{caption}}}\\label{{tab:behaviour}}\\\\\n\\toprule\n{head}\\endfirsthead\n"
            f"\\toprule\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{body}\\end{{longtable}}\n")


def table_task_words() -> str:
    rows = ""
    for group, members in groups(WORDED).items():
        rows += f"\\multicolumn{{5}}{{@{{}}l}}{{\\textit{{{group}}}}} \\\\*\n"
        for task in members:
            for k, w in enumerate(tasks.TEMPLATES):
                plain = tasks.task_word_spans("tfidf", task, w)[0]
                words = []
                for v in tasks.VERSIONS:
                    if v not in tasks.versions(task):
                        words.append("")
                        continue
                    text, spans = tasks.task_word_spans(v, task, w)
                    words.append(", ".join(tex(text[s:e]) for s, e in spans) or "--")
                label = name(task) if k == 0 else ""
                rows += f"{label} & \\texttt{{{tex(plain)}}} & " + " & ".join(words) + " \\\\\n"
    cols = ("@{}>{\\raggedright\\arraybackslash}p{2.3cm}>{\\raggedright\\arraybackslash\\footnotesize}X"
            ">{\\raggedright\\arraybackslash}p{3.0cm}>{\\raggedright\\arraybackslash}p{1.7cm}"
            ">{\\raggedright\\arraybackslash}p{1.9cm}@{}")
    head = "\\toprule\nTask & Template & TF-IDF & Yang terms & Pham frame \\\\\n\\midrule\n"
    return (f"\\begin{{xltabular}}{{\\textwidth}}{{{cols}}}\n"
            "\\caption{The task words of each template under each version; --: none; blank: the version does not cover the task.}\\label{tab:words}\\\\\n"
            f"{head}\\endfirsthead\n{head}\\endhead\n\\bottomrule\n\\endfoot\n{rows}\\end{{xltabular}}\n")


def main() -> None:
    acc = accuracy()
    write_accuracy(acc)
    TABLES.mkdir(exist_ok=True)
    (TABLES / "versions.tex").write_text(table_versions(acc))
    (TABLES / "patching.tex").write_text(table_patching(acc))
    (TABLES / "overlap.tex").write_text(table_overlap())
    (TABLES / "behaviour.tex").write_text(table_behaviour())
    (TABLES / "task_words.tex").write_text(table_task_words())
    print(f"{len(PATCHED)} of {len(tasks.TASKS)} tasks patched, {len(IDENTIFIED)} identified, "
          f"{len(BEHAVED)} with replies, {len(WORDED)} with task words")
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
