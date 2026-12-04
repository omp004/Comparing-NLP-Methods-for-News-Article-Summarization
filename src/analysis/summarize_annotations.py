"""
Summarize the manual factual-consistency annotation (results/error_analysis/annotation_sheet.csv)
into per-method error rates.

A cell counts as an error if it is non-blank and not "0". Every row in the sheet is treated as
annotated, so finish all rows (blank = no error) before running this.

Optionally, pass a second annotator's copy of the sheet (same rows) to report how often the
two annotators agree, per error type (raw agreement and Cohen's kappa).

Outputs (results/error_analysis/):
    factual_consistency.csv   one row per method: % of summaries with each error type
    factual_consistency.md    the same table in markdown, plus every annotator note

Usage (from the repo root):
    python -m src.analysis.summarize_annotations
    python -m src.analysis.summarize_annotations --second-sheet results/error_analysis/annotation_sheet_b.csv
"""
import argparse
import csv
import os

from sklearn.metrics import cohen_kappa_score

ERROR_TYPES = ["wrong_name", "wrong_number", "wrong_event", "unsupported_claim"]
METHOD_ORDER = ["lead3", "text_rank", "bart"]


def load_sheet(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_error(value):
    return value.strip() not in ("", "0")


def summarize(rows):
    '''
    Percentage of summaries per method with each error type, and with any error.
    '''
    table = []
    for method in METHOD_ORDER:
        mrows = [r for r in rows if r["method"] == method]
        n = len(mrows)
        row = {"method": method, "n_summaries": n}
        for e in ERROR_TYPES:
            row[f"pct_{e}"] = round(100 * sum(is_error(r[e]) for r in mrows) / n, 1)
        row["pct_any_error"] = round(
            100 * sum(any(is_error(r[e]) for e in ERROR_TYPES) for r in mrows) / n, 1)
        table.append(row)
    return table


def agreement(rows_a, rows_b):
    '''
    Per error type: share of rows where both annotators gave the same label, and Cohen's kappa.
    '''
    # Match rows by (sample, method) so the two sheets may be in different orders
    b_by_key = {(r["sample"], r["method"]): r for r in rows_b}
    pairs = [(r, b_by_key[(r["sample"], r["method"])]) for r in rows_a
             if (r["sample"], r["method"]) in b_by_key]
    result = []
    for e in ERROR_TYPES:
        a = [int(is_error(x[e])) for x, _ in pairs]
        b = [int(is_error(y[e])) for _, y in pairs]
        same = sum(x == y for x, y in zip(a, b)) / len(pairs)
        # kappa is undefined when both annotators used a single label throughout
        kappa = cohen_kappa_score(a, b) if len(set(a) | set(b)) > 1 else float("nan")
        result.append({"error_type": e, "n_rows": len(pairs),
                       "pct_agreement": round(100 * same, 1), "cohen_kappa": round(kappa, 3)})
    return result


def to_markdown(table, rows, agree):
    headers = ["Method", "Wrong name", "Wrong number", "Wrong event", "Unsupported claim", "Any error"]
    lines = ["# Factual consistency (manual annotation)", "",
             f"{table[0]['n_summaries']} summaries per method, judged against the source article. "
             "Values are the % of summaries with at least one error of that type.", "",
             "| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for t in table:
        vals = [t["method"]] + [f"{t[f'pct_{e}']}%" for e in ERROR_TYPES] + [f"{t['pct_any_error']}%"]
        lines.append("| " + " | ".join(vals) + " |")

    if agree:
        lines += ["", "## Inter-annotator agreement", "",
                  "| Error type | Rows | Agreement | Cohen's kappa |", "|---|---|---|---|"]
        lines += [f"| {a['error_type']} | {a['n_rows']} | {a['pct_agreement']}% | {a['cohen_kappa']} |"
                  for a in agree]

    lines += ["", "## Annotator notes", ""]
    for method in METHOD_ORDER:
        notes = [r for r in rows if r["method"] == method and r["notes"].strip()]
        lines.append(f"**{method}** ({len(notes)} notes)")
        lines += [f"- Sample {r['sample']} (`{r['id'][:10]}`): {r['notes'].strip()}" for r in notes]
        lines.append("")
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser(description="Summarize the factual-consistency annotation.")
    p.add_argument("--sheet", default="results/error_analysis/annotation_sheet.csv")
    p.add_argument("--second-sheet", default=None, help="second annotator's copy, for agreement")
    p.add_argument("--out-dir", default="results/error_analysis")
    return p.parse_args()


def main():
    args = parse_args()
    rows = load_sheet(args.sheet)
    if not any(is_error(r[e]) or r["notes"].strip() for r in rows for e in ERROR_TYPES):
        print("Warning: no errors or notes found. Is the sheet filled in?")

    table = summarize(rows)
    agree = agreement(rows, load_sheet(args.second_sheet)) if args.second_sheet else None

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "factual_consistency.csv"), "w", newline="",
              encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    markdown = to_markdown(table, rows, agree)
    with open(os.path.join(args.out_dir, "factual_consistency.md"), "w", encoding="utf-8") as f:
        f.write(markdown + "\n")

    # Print only the tables (notes are in the .md file)
    print(markdown.split("\n## Annotator notes")[0])
    print(f"\nSaved factual_consistency.csv and factual_consistency.md to {args.out_dir}/")


if __name__ == "__main__":
    main()