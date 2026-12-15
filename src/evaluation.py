"""
Our shared evaluation pipeline: Computes ROUGE-1, ROUGE-2, and ROUGE-L F1 scores for every summarization method on
the same 2,000-article test set.

Run from the repo root (after generating all summaries):
    python -m src.evaluation

Output:
    results/rouge_scores.csv
"""

import json
import csv
import os
from rouge_score import rouge_scorer

"""
Load a .jsonl file and return its rows as a list of dictionaries (one dictionary per article).
"""
def loadSummaries(filePath):
    summaries = []

    with open(filePath, "r", encoding="utf-8") as file:
        for line in file:
            summaries.append(json.loads(line))

    return summaries

"""
Score each generated summary against its reference highlight and return the mean ROUGE-1, ROUGE-2, and ROUGE-L F1 scores.
summaryKey is the field holding the generated summary (e.g. "lead3", "bart").
Stemming is enabled so words like "running" and "run" count as a match.
"""
def evaluateSummaries(summaries, summaryKey):
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True
    )

    rouge1 = 0
    rouge2 = 0
    rougeL = 0

    for summary in summaries:
        scores = scorer.score(
            summary["highlight"], summary[summaryKey]
        )

        rouge1 += scores["rouge1"].fmeasure
        rouge2 += scores["rouge2"].fmeasure
        rougeL += scores["rougeL"].fmeasure

    total = len(summaries)

    return rouge1 / total, rouge2 / total, rougeL / total

"""
Save the ROUGE scores for all methods to results/rouge_scores.csv (one row per method).
"""
def saveResults(results):
    os.makedirs("results", exist_ok=True)

    with open("results/rouge_scores.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", "ROUGE-1", "ROUGE-2", "ROUGE-L"])
        writer.writerows(results)


if __name__ == "__main__":
    results = []
# each method: (display name, summary file, field holding the summary) 
    methods = [
        ("Lead-3", "data/lead3/test.jsonl", "lead3"),
        ("TextRank", "data/text_rank/test.jsonl", "text_rank"),
        ("Tuned TextRank", "data/text_rank/test_tuned.jsonl", "text_rank"),
        ("BART", "data/bart/test.jsonl", "bart")
    ]

    testArticles = loadSummaries("data/processed/test.jsonl")
    references = [article["highlights"] for article in testArticles]

    for method, filePath, summaryKey in methods:
        if not os.path.exists(filePath):
            raise FileNotFoundError(filePath)

        summaries = loadSummaries(filePath)

        if len(summaries) != len(references):
            raise ValueError(method + ": incorrect number of summaries")

        if [row["highlight"] for row in summaries] != references:
            raise ValueError(method + ": references do not match")

        scores = evaluateSummaries(summaries, summaryKey)

        print(method, "Articles:", len(summaries))
        print(method, "ROUGE Scores:", scores)

        results.append([method, *scores])

    saveResults(results)

    print("Results saved to results/rouge_scores.csv")
