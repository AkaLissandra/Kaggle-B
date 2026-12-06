"""Render the prediction comparison and MLP training loss from a saved report."""

import argparse
import json
from pathlib import Path


def main():
    default = Path(__file__).resolve().parents[1] / "research/training/thermal-v1/outputs/results.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=default)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scores = report["mean_scenario_mae_k"]["validation"]
    names = list(scores)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    bars = axes[0].bar(names, [scores[n] for n in names],
                       color=["#94a3b8", "#475569", "#0284c7", "#059669"])
    axes[0].bar_label(bars, fmt="%.4g", padding=4, fontsize=9)
    axes[0].set_ylim(0, max(scores.values()) * 1.25)
    axes[0].set_ylabel("Temperature MAE (K), lower is better")
    axes[0].set_title("Validation on another development building")
    for name, info in report["training"].items():
        if info["loss_curve"]:
            axes[1].plot(range(1, len(info["loss_curve"]) + 1), info["loss_curve"], label=name)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training loss, standardized residual target")
    axes[1].set_title("MLP optimization history")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Thermal-v1 prediction pilot — control performance remains unmeasured", fontsize=12)
    path = args.report.parent / "training_summary.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
