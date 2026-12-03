"""
Generation-parameter experiments for BART on the validation split.

Each config changes a few generation settings from the bart-large-cnn defaults.
For every config we generate summaries for the same validation articles and record
ROUGE-1/2/L F1 (same settings as the shared evaluation: rouge_score, use_stemmer=True),
seconds per article, and average summary length. The test split is never used here,
so picking the best config does not leak test information.

Outputs:
    <out-dir>/<config>.jsonl      summaries per config (resumable)
    <results-dir>/bart_tuning.csv one row per config

Usage (from the repo root):
    python -m src.abstractive.tune_bart --limit 200 --batch-size 16
    python -m src.abstractive.tune_bart --limit 4 --configs default greedy   # quick check
"""
import argparse
import csv
import os
import time

from rouge_score import rouge_scorer

from src.abstractive.bart import DEFAULT_GEN_KWARGS, get_device, load_model, run
from src.helpers.file_io import load_jsonl

# Each config only lists what it changes from DEFAULT_GEN_KWARGS
CONFIGS = {
    "default":        {},                                        # beams=4, lp=2.0, 56-142 tokens
    "greedy":         {"num_beams": 1},                          # fastest decoding
    "beams2":         {"num_beams": 2},
    "beams6":         {"num_beams": 6},
    "lp1.0":          {"length_penalty": 1.0},                   # less push toward long outputs
    "short":          {"min_length": 30, "max_length": 100},     # closer to reference length
    "short_lp1.0":    {"min_length": 30, "max_length": 100, "length_penalty": 1.0},
}


def rouge_f1(rows, key="bart"):
    '''
    Average ROUGE-1/2/L F1 of rows[key] against rows["highlight"].
    '''
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for r in rows:
        scores = scorer.score(r["highlight"], r[key])
        for m in totals:
            totals[m] += scores[m].fmeasure
    return {m: totals[m] / len(rows) for m in totals}


def parse_args():
    p = argparse.ArgumentParser(description="Tune BART generation parameters on validation.")
    p.add_argument("--limit", type=int, default=200, help="number of validation articles")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="data/bart/tuning")
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    examples = load_jsonl(os.path.join(args.data_dir, "validation.jsonl"))[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    device = get_device(args.device)
    print(f"Device: {device} | validation articles: {len(examples)} | configs: {args.configs}")
    tokenizer, model = load_model(device)

    # Warm-up batch so the first config's timing doesn't include one-time GPU setup
    warmup_path = os.path.join(args.out_dir, "_warmup.jsonl")
    run(examples[:1], warmup_path, tokenizer, model, device, DEFAULT_GEN_KWARGS, 1, resume=False)
    os.remove(warmup_path)

    results = []
    for name in args.configs:
        gen_kwargs = {**DEFAULT_GEN_KWARGS, **CONFIGS[name]}
        out_path = os.path.join(args.out_dir, f"{name}.jsonl")
        print(f"\n=== {name}: {CONFIGS[name] or 'model defaults'}")
        run(examples, out_path, tokenizer, model, device, gen_kwargs, args.batch_size)

        rows = load_jsonl(out_path)
        rouge = rouge_f1(rows)
        sec_per_article = sum(r["gen_seconds"] for r in rows) / len(rows)
        results.append({
            "config": name,
            "num_beams": gen_kwargs["num_beams"],
            "length_penalty": gen_kwargs["length_penalty"],
            "min_length": gen_kwargs["min_length"],
            "max_length": gen_kwargs["max_length"],
            "rouge1": round(rouge["rouge1"], 4),
            "rouge2": round(rouge["rouge2"], 4),
            "rougeL": round(rouge["rougeL"], 4),
            "rouge_mean": round(sum(rouge.values()) / 3, 4),
            "sec_per_article": round(sec_per_article, 3),
            "avg_summary_words": round(sum(len(r["bart"].split()) for r in rows) / len(rows), 1),
            "n_articles": len(rows),
        })

    csv_path = os.path.join(args.results_dir, "bart_tuning.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n{'config':<13}{'R-1':>8}{'R-2':>8}{'R-L':>8}{'mean':>8}{'s/art':>8}{'words':>8}")
    for r in sorted(results, key=lambda r: r["rouge_mean"], reverse=True):
        print(f"{r['config']:<13}{r['rouge1']:>8.4f}{r['rouge2']:>8.4f}{r['rougeL']:>8.4f}"
              f"{r['rouge_mean']:>8.4f}{r['sec_per_article']:>8.3f}{r['avg_summary_words']:>8.1f}")
    best = max(results, key=lambda r: r["rouge_mean"])
    print(f"\nBest by mean ROUGE: {best['config']}. Results saved to {csv_path}")


if __name__ == "__main__":
    main()