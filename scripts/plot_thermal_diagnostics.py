"""Plot descriptive feature shift and HVAC/time error groups without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path,
                        default=root / "research/training/thermal-v1/outputs/diagnostics/diagnostics.json")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in report["groups"] if r["split"] == "validation"]
    models = ("physics", "ridge", "mlp")
    colors = ("#475569", "#0284c7", "#059669")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    shifts = sorted([r for r in report["feature_shift"] if r["standardized_mean_difference"] is not None],
                    key=lambda r:abs(r["standardized_mean_difference"]), reverse=True)[:6]
    axes[0, 0].barh([r["feature"] for r in shifts], [r["standardized_mean_difference"] for r in shifts], color="#0284c7")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("(Validation mean - train mean) / train std")
    axes[0, 0].set_title("Feature shift: descriptive associations")
    mode_rows = [r for r in rows if r["dimension"] == "hvac_mode" and not r["small_group"]]
    modes = sorted({r["group"] for r in mode_rows})
    position = np.arange(len(modes))
    for i, (model, color) in enumerate(zip(models, colors)):
        values = [next(r["mae_k"] for r in mode_rows if r["group"] == mode and r["model"] == model) for mode in modes]
        axes[0, 1].bar(position + (i - 1) * .24, values, width=.24, label=model, color=color)
    axes[0, 1].set_xticks(position, modes)
    axes[0, 1].set_ylabel("Validation MAE (K)")
    axes[0, 1].set_title("HVAC modes with at least 100 samples")
    axes[0, 1].legend(frameon=False)
    for model, color in zip(models, colors):
        selected = sorted([r for r in rows if r["dimension"] == "decision_hour" and r["model"] == model], key=lambda r:int(r["group"]))
        axes[1, 0].plot([int(r["group"]) for r in selected], [r["mae_k"] for r in selected], label=model, color=color)
    axes[1, 0].set_xlabel("Decision-local hour (sensor reading is delayed)")
    axes[1, 0].set_ylabel("Validation MAE (K)")
    axes[1, 0].set_title("Error by decision time")
    axes[1, 0].legend(frameon=False)
    support = [r for r in rows if r["dimension"] == "support"]
    groups = ("inside_train_range", "outside_train_range")
    position = np.arange(2)
    for i, (model, color) in enumerate(zip(models, colors)):
        values = [next(r["mae_k"] for r in support if r["group"] == group and r["model"] == model) for group in groups]
        axes[1, 1].bar(position + (i - 1) * .24, values, width=.24, label=model, color=color)
    axes[1, 1].set_xticks(position, ["Inside feature ranges", "Outside feature ranges"])
    axes[1, 1].set_ylabel("Validation MAE (K)")
    axes[1, 1].set_title(f"Outside-range samples: {report['validation_outside_training_range_fraction']:.2%}")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Thermal-v1 diagnostics — one development validation scenario; no new training", fontsize=13)
    path = args.report.parent / "diagnostics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
