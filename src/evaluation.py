import json
import csv
import os
from rouge_score import rouge_scorer


def loadSummaries(filePath):
    summaries = []

    with open(filePath, "r", encoding="utf-8") as file:
        for line in file:
            summaries.append(json.loads(line))

    return summaries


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


def saveResults(results):
    os.makedirs("results", exist_ok=True)

    with open("results/rouge_scores.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", "ROUGE-1", "ROUGE-2", "ROUGE-L"])
        writer.writerows(results)


if __name__ == "__main__":
    results = []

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