import pandas as pd
import matplotlib.pyplot as plt
import os


# Combine all evaluation results
def createComparisonTable(rouge, runtime, factual):
    factual = factual.copy()

    factual["Method"] = factual["method"].map({
        "lead3": "Lead-3",
        "text_rank": "TextRank",
        "bart": "BART"
    })

    factual = factual.rename(columns={
        "pct_any_error": "Factual Error Rate (%)"
    })

    comparison = pd.merge(
        rouge, runtime, on="Method", how="left"
    )

    comparison = pd.merge(
        comparison,
        factual[["Method", "Factual Error Rate (%)"]],
        on="Method",
        how="left"
    )

    comparison.to_csv(
        "results/comparison_table.csv",
        index=False,
        na_rep="N/A"
    )

    print("\nComparison Table:")
    print(comparison.to_string(index=False, na_rep="N/A"))

    return comparison


# Compare ROUGE scores across methods
def plotRouge(rouge):
    ax = rouge.set_index("Method")[
        ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        color=["#4472C4", "#ED7D31", "#70AD47"]
    )

    ax.set_title("ROUGE Scores by Summarization Method")
    ax.set_xlabel("Summarization Method")
    ax.set_ylabel("ROUGE F1 Score")
    ax.set_ylim(0, 0.55)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3)

    plt.xticks(rotation=0)
    plt.legend(title="Metric")
    plt.tight_layout()

    plt.savefig(
        "results/figures/rouge_comparison.png",
        dpi=300
    )

    plt.close()


# Compare runtime using a logarithmic scale
def plotRuntime(runtime):
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(
        runtime["Method"],
        runtime["Runtime per Article (s)"],
        color=["#4472C4", "#4472C4", "#4472C4", "#ED7D31"]
    )

    ax.set_yscale("log")
    ax.set_title("Runtime by Summarization Method")
    ax.set_xlabel("Summarization Method")
    ax.set_ylabel("Seconds per Article (Log Scale)")

    ax.set_ylim(
        runtime["Runtime per Article (s)"].min() / 3,
        runtime["Runtime per Article (s)"].max() * 5
    )

    labels = [
        f"{value:.3g} s"
        for value in runtime["Runtime per Article (s)"]
    ]

    ax.bar_label(bars, labels=labels, padding=5)

    ax.text(
        0.5, -0.15,
        "Extractive methods: Apple M3 Pro CPU; "
        "BART: NVIDIA T4 GPU (batch size 8).",
        transform=ax.transAxes,
        ha="center",
        fontsize=9
    )

    plt.tight_layout()

    plt.savefig(
        "results/figures/runtime_comparison.png",
        dpi=300
    )

    plt.close()


if __name__ == "__main__":
    os.makedirs("results/figures", exist_ok=True)

    rouge = pd.read_csv("results/rouge_scores.csv")
    runtime = pd.read_csv("results/runtime.csv")

    factual = pd.read_csv(
        "results/error_analysis/factual_consistency.csv"
    )

    createComparisonTable(rouge, runtime, factual)

    plotRouge(rouge)
    plotRuntime(runtime)

    print("\nComparison table and visualizations saved.")