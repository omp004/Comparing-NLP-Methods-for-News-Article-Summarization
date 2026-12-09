import time
import csv
import os
import json
import platform
import subprocess

from src.helpers.file_io import load_jsonl
from src.extractive.lead3_baseline import lead3
from src.extractive.text_rank import text_rank


# Identify the hardware used for runtime measurements
def getHardware():
    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True
        ).strip() + " CPU"

    return platform.processor() or platform.machine()


# Measure summarization runtime
def measureRuntime(method, articles):
    start = time.perf_counter()

    for article in articles:
        method(article)

    totalTime = time.perf_counter() - start
    averageTime = totalTime / len(articles)

    return totalTime, averageTime


# Save runtime results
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

    # Load the best TextRank configuration
    with open("results/text_rank_tuned.json", "r") as file:
        tunedConfig = json.load(file)["best_config"]

    methods = [
        ("Lead-3", lead3),
        ("TextRank", text_rank),
        (
            "Tuned TextRank",
            lambda article: text_rank(article, **tunedConfig)
        )
    ]

    results = []
    hardware = getHardware()

    # Measure extractive methods
    for name, method in methods:
        totalTime, averageTime = measureRuntime(
            method, articles
        )

        results.append([
            name,
            len(articles),
            totalTime,
            averageTime,
            hardware
        ])

    # Retrieve previously measured BART runtime
    with open("results/bart_runtime_test.json", "r") as file:
        bartRuntime = json.load(file)

    results.append([
        "BART",
        bartRuntime["n_articles"],
        bartRuntime["total_generation_seconds"],
        bartRuntime["seconds_per_article"],
        "NVIDIA T4 GPU"
    ])

    for row in results:
        print(row[0])
        print("Total runtime:", row[2], "seconds")
        print("Runtime per article:", row[3], "seconds")
        print("Hardware:", row[4])
        print()

    saveResults(results)

    print("Results saved to results/runtime.csv")