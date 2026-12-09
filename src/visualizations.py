import pandas as pd
import matplotlib.pyplot as plt
import os


# Combine ROUGE scores and runtime measurements
def createComparisonTable(rouge, runtime):
    comparison = pd.merge(
        rouge,
        runtime,
        on="Method",
        how="outer"
    )

    comparison.to_csv(
        "results/comparison_table.csv",
        index=False
    )

    print("\nComparison Table:")
    print(comparison.to_string(index=False))

    return comparison


# Compare ROUGE scores across summarization methods
def plotRouge(rouge):
    ax = rouge.set_index("Method")[
        ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    ].plot(
        kind="bar",
        figsize=(9, 6),
        color=["#4472C4", "#ED7D31", "#70AD47"]
    )

    ax.set_title("ROUGE Scores by Summarization Method")
    ax.set_xlabel("Summarization Method")
    ax.set_ylabel("ROUGE F1 Score")
    ax.set_ylim(0, 1)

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


# Compare average runtime using a logarithmic scale
def plotRuntime(runtime):
    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        runtime["Method"],
        runtime["Runtime per Article (s)"],
        color="#4472C4"
    )

    ax.set_yscale("log")
    ax.set_title("Runtime by Summarization Method")
    ax.set_xlabel("Summarization Method")
    ax.set_ylabel("Seconds per Article (Log Scale)")

    labels = [
        f"{value:.3g} s"
        for value in runtime["Runtime per Article (s)"]
    ]

    ax.bar_label(bars, labels=labels, padding=5)

    ax.text(
        0.5, -0.15,
        "Runtime measurements may use different hardware.",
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

    # Load evaluation results
    rouge = pd.read_csv("results/rouge_scores.csv")
    runtime = pd.read_csv("results/runtime.csv")

    # Create comparison table
    createComparisonTable(rouge, runtime)

    # Generate visualizations
    plotRouge(rouge)
    plotRuntime(runtime)

    print("\nComparison table and visualizations saved.")