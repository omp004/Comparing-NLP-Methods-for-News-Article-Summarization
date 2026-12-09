"""
Grid search on the validation split over:
  top_k            number of sentences in the summary (2, 3, 4)
  max_words        caption filter: drop "sentences" longer than this (off, 60, 40)
  stop_words       ignore English stop words in TF-IDF (off, on)
  sim_threshold    drop graph edges with cosine similarity below this (0.0, 0.1)
  dedup_threshold  skip near-duplicate sentences (off, 0.5)

The best config by mean ROUGE-1/2/L F1 on validation is then run once on the test split
and compared with the original TextRank (top_k=3, no filters). The test set is only used
for that final comparison.

Outputs:
    results/text_rank_experiments.csv   validation ROUGE for every config
    results/text_rank_tuned.json        best config, validation + test ROUGE vs. original
    data/text_rank/test_tuned.jsonl     tuned TextRank test summaries ({"text_rank", "highlight"})
"""

import csv
import itertools
import json
import os

from rouge_score import rouge_scorer

from src.extractive.text_rank import text_rank
from src.helpers.file_io import load_jsonl, save_jsonl

GRID = {
    "top_k": [2, 3, 4],
    "max_words": [None, 60, 40],
    "stop_words": [None, "english"],
    "sim_threshold": [0.0, 0.1],
    "dedup_threshold": [None, 0.5],
}
ORIGINAL = {"top_k": 3, "max_words": None, "stop_words": None,
            "sim_threshold": 0.0, "dedup_threshold": None}

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def evaluate(examples, config):
    '''
    Run TextRank with one config and return its summaries and average ROUGE F1 scores.
    '''
    summaries = [text_rank(ex, **config) for ex in examples]
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for ex, summary in zip(examples, summaries):
        scores = scorer.score(ex["highlights"], summary)
        for m in totals:
            totals[m] += scores[m].fmeasure
    rouge = {m: round(v / len(examples), 4) for m, v in totals.items()}
    rouge["rouge_mean"] = round(sum(totals.values()) / (3 * len(examples)), 4)
    rouge["avg_words"] = round(sum(len(s.split()) for s in summaries) / len(summaries), 1)
    return summaries, rouge


def main():
    val = load_jsonl("data/processed/validation.jsonl")
    test = load_jsonl("data/processed/test.jsonl")

    configs = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    print(f"Running {len(configs)} configs on {len(val)} validation articles...")
    rows = []
    for config in configs:
        _, rouge = evaluate(val, config)
        rows.append({**config, **rouge})

    os.makedirs("results", exist_ok=True)
    with open("results/text_rank_experiments.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    rows.sort(key=lambda r: r["rouge_mean"], reverse=True)
    print(f"\n{'top_k':>5} {'max_w':>5} {'stop':>7} {'thr':>4} {'dedup':>5}"
          f"{'R-1':>8}{'R-2':>8}{'R-L':>8}{'mean':>8}{'words':>7}")
    for r in rows[:10]:
        print(f"{r['top_k']:>5} {str(r['max_words']):>5} {str(r['stop_words']):>7} "
              f"{r['sim_threshold']:>4} {str(r['dedup_threshold']):>5}{r['rouge1']:>8.4f}"
              f"{r['rouge2']:>8.4f}{r['rougeL']:>8.4f}{r['rouge_mean']:>8.4f}{r['avg_words']:>7.1f}")

    # Final comparison on test: original TextRank vs. the best validation config
    best = {k: rows[0][k] for k in GRID}
    original_val = next(r for r in rows if all(r[k] == v for k, v in ORIGINAL.items()))
    _, original_test = evaluate(test, ORIGINAL)
    tuned_summaries, tuned_test = evaluate(test, best)

    os.makedirs("data/text_rank", exist_ok=True)
    save_jsonl("data/text_rank/test_tuned.jsonl",
               [{"text_rank": s, "highlight": ex["highlights"]} for s, ex in zip(tuned_summaries, test)])

    summary = {
        "best_config": best,
        "validation": {"original": {k: original_val[k] for k in tuned_test},
                       "tuned": {k: rows[0][k] for k in tuned_test}},
        "test": {"original": original_test, "tuned": tuned_test},
    }
    with open("results/text_rank_tuned.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBest config on validation: {best}")
    for name, r in [("original", original_test), ("tuned", tuned_test)]:
        print(f"Test {name:<8}: R-1 {r['rouge1']:.4f}  R-2 {r['rouge2']:.4f}  "
              f"R-L {r['rougeL']:.4f}  words {r['avg_words']}")
    print("\nSaved results/text_rank_experiments.csv, results/text_rank_tuned.json, "
          "data/text_rank/test_tuned.jsonl")


if __name__ == "__main__":
    main()