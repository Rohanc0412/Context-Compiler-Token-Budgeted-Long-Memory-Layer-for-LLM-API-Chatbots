"""Plot a JSON report from python -m scripts.benchmark."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def plot(path):
    runs = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in ("recent", "structured", "lexical", "combined"):
        rates = [
            sum(row[method]["contains_expected"] for row in run["cases"].values()) / len(run["cases"])
            for run in runs
        ]
        ax.plot([run["turns"] for run in runs], rates, marker="o", label=method)
    ax.set(
        xlabel="Conversation turns",
        ylabel="Fraction containing expected evidence",
        ylim=(-0.05, 1.05),
        title="Prompt evidence on synthetic conversations",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("evidence_retention.png")


if __name__ == "__main__":
    plot(sys.argv[1])
