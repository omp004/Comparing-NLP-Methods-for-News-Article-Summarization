import time
import csv
import os
import platform

from src.helpers.file_io import load_jsonl
from src.extractive.lead3_baseline import lead3
from src.extractive.text_rank import text_rank


def measureRuntime(method, articles):
    start = time.perf_counter()

    for article in articles:
        method(article)

    totalTime = time.perf_counter() - start
    averageTime = totalTime / len(articles)

    return totalTime, averageTime


def saveResults(results):
    os.makedirs("results", exist_ok=True)

    with open("results/runtime.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Method",
            "Articles",
            "Total Runtime (s)",
            "Runtime per Article (s)",
            "Hardware"
        ])

        writer.writerows(results)


if __name__ == "__main__":
    articles = load_jsonl("data/processed/test.jsonl")

    methods = [
        ("Lead-3", lead3),
        ("TextRank", text_rank)
    ]

    results = []
    hardware = "Apple M3 Pro CPU"

    for name, method in methods:
        totalTime, averageTime = measureRuntime(method, articles)

        print(name)
        print("Total runtime:", totalTime, "seconds")
        print("Runtime per article:", averageTime, "seconds")

        results.append([
            name,
            len(articles),
            totalTime,
            averageTime,
            hardware
        ])

    saveResults(results)

    print("Results saved to results/runtime.csv")