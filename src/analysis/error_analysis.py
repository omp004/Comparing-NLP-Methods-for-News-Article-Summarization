"""
Error analysis across Lead-3, TextRank, and BART on the test split.

Automatic checks (all methods, all 2,000 test articles):
  - Unsupported numbers: numbers in the summary that never appear in the article.
  - Unsupported names: capitalized words (not sentence-initial) that never appear in the article.
    Both are cheap proxies for factual errors; extractive methods copy article sentences,
    so they should score ~0 and act as a sanity check on the heuristics.
  - Novel bigrams: share of summary bigrams not found in the article (how abstractive a summary is).
  - ROUGE split by whether BART had to truncate the article (> 1,024 tokens).

Manual check: a fixed random sample of articles is exported with all three summaries
and blank columns for annotating factual errors (wrong name, number, event, unsupported claim).

Outputs (results/error_analysis/):
    auto_metrics.csv          one row per method: error-proxy rates, novelty, length
    rouge_by_truncation.csv   ROUGE-L per method for truncated vs non-truncated articles
    flagged_bart.csv          every BART summary with an unsupported number or name
    annotation_sheet.csv      sample x method rows with blank annotation columns
    annotation_articles.md    the same sample, readable side by side
    examples.md               articles where BART beats / loses to Lead-3 the most (ROUGE-L)

Usage (from the repo root):
    python -m src.analysis.error_analysis
    python -m src.analysis.error_analysis --sample-size 30 --seed 42
"""
import argparse
import csv
import os
import random
import re

from nltk.tokenize import sent_tokenize
from rouge_score import rouge_scorer

from src.helpers.file_io import load_jsonl

METHODS = {
    "lead3": "data/lead3/test.jsonl",
    "text_rank": "data/text_rank/test.jsonl",
    "bart": "data/bart/test.jsonl",
}
ANNOTATION_COLUMNS = ["wrong_name", "wrong_number", "wrong_event", "unsupported_claim", "notes"]
GUIDELINES = """Judge each summary against the **article** (not the reference highlights).
In annotation_sheet.csv put 1 in a column if that error appears in the summary, leave it blank otherwise:

- **wrong_name**: a person, place, or organization that is wrong or not in the article (e.g. wrong author).
- **wrong_number**: a number, date, or quantity that contradicts or is missing from the article.
- **wrong_event**: the article's facts are combined incorrectly (wrong who-did-what, wrong cause or outcome).
- **unsupported_claim**: a statement the article does not support, even if it might be true.
- **notes**: short free text (e.g. what the error is). The auto_* columns are hints only and can be wrong.
"""

# Digits with optional thousands separators / decimals, e.g. 1,200 or 3.5
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# Capitalized word, allowing internal apostrophes/hyphens (O'Brien, Al-Assad)
CAP_WORD_RE = re.compile(r"\b[A-Z][a-zA-Z]*(?:['\-][A-Za-z]+)*\b")
WORD_RE = re.compile(r"\w+")


def load_aligned(processed_path="data/processed/test.jsonl"):
    '''
    Load the processed test articles and each method's summaries, and check that
    every method covers the same articles in the same order.
    '''
    articles = load_jsonl(processed_path)
    summaries = {}
    for method, path in METHODS.items():
        rows = load_jsonl(path)
        assert len(rows) == len(articles), f"{method}: {len(rows)} rows, expected {len(articles)}"
        assert all(r["highlight"] == a["highlights"] for r, a in zip(rows, articles)), \
            f"{method} is not aligned with the processed test split"
        summaries[method] = [r[method] for r in rows]

    bart_rows = load_jsonl(METHODS["bart"])
    assert [r["id"] for r in bart_rows] == [a["id"] for a in articles], "BART ids out of order"
    truncated = [r["truncated"] for r in bart_rows]
    return articles, summaries, truncated


def numbers(text):
    # Drop thousands separators so "1,200" and "1200" match
    return {n.replace(",", "") for n in NUMBER_RE.findall(text)}


def unsupported_numbers(summary, article):
    return sorted(numbers(summary) - numbers(article))


def unsupported_names(summary, article):
    '''
    Capitalized words in the summary that do not appear anywhere in the article.
    Sentence-initial words are skipped, since they are capitalized anyway.
    '''
    missing = set()
    for sent in sent_tokenize(summary):
        for match in CAP_WORD_RE.finditer(sent):
            if match.start() == 0:
                continue
            word = re.sub(r"'s$", "", match.group())
            if not re.search(r"\b" + re.escape(word) + r"\b", article):
                missing.add(word)
    return sorted(missing)


def novel_bigram_ratio(summary, article):
    def bigrams(text):
        toks = WORD_RE.findall(text.lower())
        return set(zip(toks, toks[1:]))
    summ = bigrams(summary)
    return len(summ - bigrams(article)) / len(summ) if summ else 0.0


def rouge_l(scorer, reference, summary):
    return scorer.score(reference, summary)["rougeL"].fmeasure


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def auto_metrics(articles, summaries):
    '''
    Per-article error proxies for every method, plus one aggregate row per method.
    '''
    per_article = {m: [] for m in METHODS}
    aggregate = []
    for method in METHODS:
        for art, summ in zip(articles, summaries[method]):
            per_article[method].append({
                "numbers": unsupported_numbers(summ, art["article"]),
                "names": unsupported_names(summ, art["article"]),
                "novel_bigrams": novel_bigram_ratio(summ, art["article"]),
            })
        rows = per_article[method]
        n = len(rows)
        aggregate.append({
            "method": method,
            "n_articles": n,
            "pct_with_unsupported_number": round(100 * sum(bool(r["numbers"]) for r in rows) / n, 2),
            "pct_with_unsupported_name": round(100 * sum(bool(r["names"]) for r in rows) / n, 2),
            "avg_novel_bigram_pct": round(100 * sum(r["novel_bigrams"] for r in rows) / n, 2),
            "avg_summary_words": round(sum(len(s.split()) for s in summaries[method]) / n, 1),
        })
    return per_article, aggregate


def rouge_by_truncation(articles, summaries, truncated, scorer):
    '''
    ROUGE-L per method, split by whether the article exceeded BART's 1,024-token limit.
    Also returns per-article ROUGE-L so it can be reused for picking examples.
    '''
    scores = {m: [rouge_l(scorer, a["highlights"], s) for a, s in zip(articles, summaries[m])]
              for m in METHODS}
    rows = []
    for label, flag in [("truncated", True), ("not_truncated", False)]:
        idx = [i for i, t in enumerate(truncated) if t == flag]
        row = {"group": label, "n_articles": len(idx)}
        for m in METHODS:
            row[f"{m}_rougeL"] = round(sum(scores[m][i] for i in idx) / len(idx), 4) if idx else None
        rows.append(row)
    return scores, rows


def article_block(i, art, summaries, per_article):
    '''
    Markdown block showing one article with its reference and all three summaries.
    '''
    lines = [f"## Sample {i} (id `{art['id']}`)", "", "**Article:**", "", art["article"], "",
             "**Reference highlights:**", ""]
    lines += [f"- {h}" for h in art["highlights"].split("\n")]
    for m in METHODS:
        flags = per_article[m]
        flag_text = ""
        if flags["numbers"] or flags["names"]:
            flag_text = f" _(auto-flagged: numbers {flags['numbers']}, names {flags['names']})_"
        lines += ["", f"**{m}:**{flag_text}", "", summaries[m]]
    return "\n".join(lines) + "\n\n---\n"


def parse_args():
    p = argparse.ArgumentParser(description="Error analysis for Lead-3, TextRank, and BART.")
    p.add_argument("--sample-size", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-examples", type=int, default=3, help="examples per direction in examples.md")
    p.add_argument("--out-dir", default="results/error_analysis")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    articles, summaries, truncated = load_aligned()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # 1. Automatic factual-consistency proxies
    per_article, aggregate = auto_metrics(articles, summaries)
    write_csv(os.path.join(args.out_dir, "auto_metrics.csv"), aggregate)

    flagged = [{
        "index": i,
        "id": articles[i]["id"],
        "unsupported_numbers": " ".join(r["numbers"]),
        "unsupported_names": " ".join(r["names"]),
        "bart": summaries["bart"][i],
    } for i, r in enumerate(per_article["bart"]) if r["numbers"] or r["names"]]
    if flagged:
        write_csv(os.path.join(args.out_dir, "flagged_bart.csv"), flagged)

    # 2. Does BART's 1,024-token truncation hurt?
    rouge_scores, trunc_rows = rouge_by_truncation(articles, summaries, truncated, scorer)
    write_csv(os.path.join(args.out_dir, "rouge_by_truncation.csv"), trunc_rows)

    # 3. Random sample for manual annotation (fixed seed so the team annotates the same articles)
    sample = sorted(random.Random(args.seed).sample(range(len(articles)), args.sample_size))
    sheet, blocks = [], []
    for k, i in enumerate(sample, 1):
        art = articles[i]
        for m in METHODS:
            sheet.append({
                "sample": k, "index": i, "id": art["id"], "method": m,
                "summary": summaries[m][i], "reference": art["highlights"],
                "auto_unsupported_numbers": " ".join(per_article[m][i]["numbers"]),
                "auto_unsupported_names": " ".join(per_article[m][i]["names"]),
                **{c: "" for c in ANNOTATION_COLUMNS},
            })
        blocks.append(article_block(k, art, {m: summaries[m][i] for m in METHODS},
                                    {m: per_article[m][i] for m in METHODS}))
    write_csv(os.path.join(args.out_dir, "annotation_sheet.csv"), sheet)
    with open(os.path.join(args.out_dir, "annotation_articles.md"), "w", encoding="utf-8") as f:
        f.write(f"# Annotation sample ({args.sample_size} test articles, seed {args.seed})\n\n")
        f.write(GUIDELINES + "\n---\n")
        f.writelines(blocks)

    # 4. Success / failure examples: largest ROUGE-L gaps between BART and Lead-3
    gaps = sorted(range(len(articles)),
                  key=lambda i: rouge_scores["bart"][i] - rouge_scores["lead3"][i])
    with open(os.path.join(args.out_dir, "examples.md"), "w", encoding="utf-8") as f:
        for title, idx in [("BART much better than Lead-3", gaps[::-1][:args.n_examples]),
                           ("Lead-3 much better than BART", gaps[:args.n_examples])]:
            f.write(f"# {title} (ROUGE-L)\n\n")
            for i in idx:
                scores = ", ".join(f"{m} {rouge_scores[m][i]:.3f}" for m in METHODS)
                f.write(f"ROUGE-L: {scores}\n\n")
                f.write(article_block(i, articles[i], {m: summaries[m][i] for m in METHODS},
                                      {m: per_article[m][i] for m in METHODS}))

    print(f"{'method':<11}{'%num':>8}{'%name':>8}{'novel%':>8}{'words':>8}")
    for r in aggregate:
        print(f"{r['method']:<11}{r['pct_with_unsupported_number']:>8.2f}"
              f"{r['pct_with_unsupported_name']:>8.2f}{r['avg_novel_bigram_pct']:>8.2f}"
              f"{r['avg_summary_words']:>8.1f}")
    print("\nROUGE-L by BART truncation:")
    for r in trunc_rows:
        print(f"  {r['group']:<14} n={r['n_articles']:<5}" +
              "  ".join(f"{m}={r[f'{m}_rougeL']:.4f}" for m in METHODS))
    print(f"\nBART summaries auto-flagged: {len(flagged)}")
    print(f"Annotation sample: {args.sample_size} articles x {len(METHODS)} methods")
    print(f"Error analysis complete. Check {args.out_dir}/")


if __name__ == "__main__":
    main()