"""Turn the CSV files written by analyze_revision.py into LaTeX.

The manuscript contains no hand-typed results. Tables come from here, and
numbers quoted in the text are LaTeX macros written to numbers.tex.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    ("solved", "Solved", "{:.1f}"),
    ("recovered", "Recovered", "{:.1f}"),
    ("extrapolated", "Solved outside", "{:.1f}"),
    ("matches_target_unit", "Unit correct", "{:.1f}"),
    ("nmse", "NMSE", "sci"),
    ("extrapolation_nmse", "NMSE outside", "sci"),
    ("node_count", "Nodes", "{:.1f}"),
    ("runtime_seconds", "Time (s)", "{:.1f}"),
]
METRIC_NAMES = {
    "log_nmse": "Test error",
    "log_extrapolation": "Error outside",
    "node_count": "Size",
}


def number(value, style):
    if not np.isfinite(value):
        return "--"
    if style != "sci":
        return style.format(value)
    if value == 0:
        return "0"
    if 1e-3 <= abs(value) < 1e3:
        return f"{value:.3g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def p_value(value):
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def summary_table(table):
    columns = [c for c in COLUMNS if table[c[0]].replace(
        [np.inf, -np.inf], np.nan).notna().any()]
    lines = [
        r"\begin{tabular}{l" + "r" * len(columns) + "}", r"\toprule",
        "Method & " + " & ".join(c[1] for c in columns) + r" \\", r"\midrule",
    ]
    for method, row in table.iterrows():
        cells = [number(row[key], style) for key, _, style in columns]
        lines.append(f"{method} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def test_table(tests):
    lines = [
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Measure & Compared with & Better/tied/worse & $r$ & $p$ & "
        r"$p_{\mathrm{Holm}}$ \\", r"\midrule",
    ]
    previous = None
    for _, row in tests.iterrows():
        if previous not in (None, row["metric"]):
            lines.append(r"\midrule")
        label = METRIC_NAMES[row["metric"]] if row["metric"] != previous else ""
        previous = row["metric"]
        lines.append(
            f"{label} & {row['compared_with']} & {row['reference_better']}/"
            f"{row['tied']}/{row['reference_worse']} & "
            f"{row['rank_biserial']:.2f} & {p_value(row['p'])} & "
            rf"{p_value(row['p_holm'])} \\"
        )
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def macro_name(*parts):
    """LaTeX macro names may contain letters only."""
    digits = dict(zip("0123456789", (
        "Zero One Two Three Four Five Six Seven Eight Nine".split())))
    text = " ".join(parts).replace("_", " ")
    text = "".join(digits.get(c, c) for c in text)
    return "".join(w[:1].upper() + w[1:] for w in re.findall("[A-Za-z]+", text))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("analysis_dirs", nargs="+")
    parser.add_argument("--output-dir", default="paper/generated")
    args = parser.parse_args()

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    macros = []

    for directory in args.analysis_dirs:
        for path in sorted(Path(directory).glob("*_summary.csv")):
            name = path.name.removesuffix("_summary.csv")
            table = pd.read_csv(path, index_col="method")
            tests = pd.read_csv(path.with_name(f"{name}_tests.csv"))
            (output / f"{name}_summary.tex").write_text(summary_table(table))
            (output / f"{name}_tests.tex").write_text(test_table(tests))
            figure = path.with_name(f"{name}_error_size.pdf")
            (output / figure.name).write_bytes(figure.read_bytes())

            for method, row in table.iterrows():
                for key, _, style in COLUMNS + [("single_node", "", "{:.1f}"),
                                                ("equations", "", "{:.0f}"),
                                                ("runs", "", "{:.0f}")]:
                    macros.append(
                        rf"\newcommand{{\{macro_name(name, method, key)}}}"
                        f"{{{number(row[key], style)}}}"
                    )
            for _, row in tests.iterrows():
                macros.append(
                    rf"\newcommand{{\{macro_name(name, 'p', row['metric'], row['compared_with'])}}}"
                    f"{{{p_value(row['p_holm'])}}}"
                )

    (output / "numbers.tex").write_text("\n".join(macros) + "\n")
    print(f"{len(macros)} numbers written to {output}")


if __name__ == "__main__":
    main()
