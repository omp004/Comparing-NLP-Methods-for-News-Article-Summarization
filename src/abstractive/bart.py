"""
Method 3: BART abstractive summarization.

Runs the pretrained facebook/bart-large-cnn model on a processed split and writes
one JSON object per article to data/bart/<split>.jsonl:

    {"id": ..., "bart": <generated summary>, "highlight": <reference>,
     "n_input_tokens": ..., "truncated": ..., "gen_seconds": ...}

"bart" and "highlight" match the format the Lead-3 / TextRank outputs use, so the
shared evaluation script can score it with evaluateSummaries(summaries, "bart").

Output is written batch by batch, so an interrupted run resumes where it stopped.

Usage (from the repo root):
    python -m src.abstractive.bart --split test
    python -m src.abstractive.bart --split validation --limit 20
"""

import argparse
import json
import os
import time

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.helpers.file_io import load_jsonl

MODEL_NAME = "facebook/bart-large-cnn"
MAX_INPUT_TOKENS = 1024  # BART's maximum input length; longer articles are truncated

# Defaults from the bart-large-cnn generation config (what the model was tuned with)
DEFAULT_GEN_KWARGS = {
    "num_beams": 4,
    "max_length": 142,
    "min_length": 56,
    "length_penalty": 2.0,
    "no_repeat_ngram_size": 3,
    "early_stopping": True,
}


def get_device(requested="auto"):
    '''
    Pick the device to run on: CUDA (e.g. Colab), then Apple MPS, then CPU.
    '''
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(device):
    '''
    Load the pretrained BART tokenizer and model from Hugging Face.
    '''
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device).eval()
    return tokenizer, model


def summarize_batch(articles, tokenizer, model, device, gen_kwargs):
    '''
    Generate a summary for each article in the batch. Returns the summaries,
    the (untruncated) token length of each article, and the generation time.
    '''
    n_tokens = [len(ids) for ids in tokenizer(articles, truncation=False)["input_ids"]]

    inputs = tokenizer(
        articles,
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            forced_bos_token_id=0,  # bart-large-cnn expects every summary to start with <s>
            **gen_kwargs,
        )
    # GPU work is asynchronous: wait for it to finish so the timing is accurate
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    summaries = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    summaries = [s.strip() for s in summaries]
    return summaries, n_tokens, elapsed


def count_lines(filepath):
    '''
    Number of finished articles in an output file (0 if it does not exist yet).
    '''
    if not os.path.exists(filepath):
        return 0
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def run(examples, out_path, tokenizer, model, device, gen_kwargs, batch_size, resume=True):
    '''
    Summarize every example, appending each finished batch to out_path. With
    resume=True, articles already in out_path are skipped. Returns the total
    wall-clock time spent in this call.
    '''
    done = count_lines(out_path) if resume else 0
    if done > len(examples):
        raise ValueError(
            f"{out_path} has {done} rows but only {len(examples)} examples were requested. "
            "Use --no-resume to overwrite it."
        )
    if done:
        print(f"Resuming: {done}/{len(examples)} articles already in {out_path}")

    mode = "a" if done else "w"
    start = time.perf_counter()
    with open(out_path, mode, encoding="utf-8") as f:
        for i in tqdm(range(done, len(examples), batch_size), desc="BART", unit="batch"):
            batch = examples[i:i + batch_size]
            summaries, n_tokens, elapsed = summarize_batch(
                [ex["article"] for ex in batch], tokenizer, model, device, gen_kwargs
            )
            for ex, summary, n in zip(batch, summaries, n_tokens):
                row = {
                    "id": ex["id"],
                    "bart": summary,
                    "highlight": ex["highlights"],
                    "n_input_tokens": n,
                    "truncated": n > MAX_INPUT_TOKENS,
                    "gen_seconds": elapsed / len(batch),
                }
                f.write(json.dumps(row) + "\n")
            f.flush()
            if device.type == "mps":
                torch.mps.empty_cache()  # keep memory low on 8GB machines
    return time.perf_counter() - start


def write_runtime_summary(out_path, summary_path, device, gen_kwargs, batch_size, load_seconds):
    '''
    Summarize runtime from the per-article timings in out_path (so it is correct
    even if the run was resumed several times) and save it as JSON.
    '''
    rows = load_jsonl(out_path)
    gen_total = sum(r["gen_seconds"] for r in rows)
    summary = {
        "method": "bart",
        "model": MODEL_NAME,
        "n_articles": len(rows),
        "device": str(device),
        "batch_size": batch_size,
        "gen_kwargs": gen_kwargs,
        "model_load_seconds": round(load_seconds, 2),
        "total_generation_seconds": round(gen_total, 2),
        "seconds_per_article": round(gen_total / len(rows), 3),
        "n_truncated": sum(r["truncated"] for r in rows),
        "avg_input_tokens": round(sum(r["n_input_tokens"] for r in rows) / len(rows), 1),
        "avg_summary_words": round(sum(len(r["bart"].split()) for r in rows) / len(rows), 1),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def parse_args():
    p = argparse.ArgumentParser(description="Summarize CNN/DailyMail articles with BART.")
    p.add_argument("--split", default="test", choices=["train", "validation", "test"])
    p.add_argument("--limit", type=int, default=None, help="only use the first N articles")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--out-dir", default="data/bart")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--no-resume", action="store_true", help="overwrite existing output")
    p.add_argument("--num-beams", type=int, default=DEFAULT_GEN_KWARGS["num_beams"])
    p.add_argument("--max-length", type=int, default=DEFAULT_GEN_KWARGS["max_length"])
    p.add_argument("--min-length", type=int, default=DEFAULT_GEN_KWARGS["min_length"])
    p.add_argument("--length-penalty", type=float, default=DEFAULT_GEN_KWARGS["length_penalty"])
    p.add_argument("--no-repeat-ngram-size", type=int,
                   default=DEFAULT_GEN_KWARGS["no_repeat_ngram_size"])
    return p.parse_args()


def main():
    args = parse_args()
    gen_kwargs = {
        "num_beams": args.num_beams,
        "max_length": args.max_length,
        "min_length": args.min_length,
        "length_penalty": args.length_penalty,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "early_stopping": True,
    }

    examples = load_jsonl(os.path.join(args.data_dir, f"{args.split}.jsonl"))
    if args.limit:
        examples = examples[:args.limit]

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"{args.split}.jsonl")
    summary_path = os.path.join(args.results_dir, f"bart_runtime_{args.split}.json")

    device = get_device(args.device)
    print(f"Device: {device} | articles: {len(examples)} | batch size: {args.batch_size}")

    load_start = time.perf_counter()
    tokenizer, model = load_model(device)
    load_seconds = time.perf_counter() - load_start

    run(examples, out_path, tokenizer, model, device, gen_kwargs,
        args.batch_size, resume=not args.no_resume)

    summary = write_runtime_summary(out_path, summary_path, device, gen_kwargs,
                                    args.batch_size, load_seconds)
    print(json.dumps(summary, indent=2))
    print(f"\nBART complete. Summaries: {out_path} | runtime: {summary_path}")


if __name__ == "__main__":
    main()