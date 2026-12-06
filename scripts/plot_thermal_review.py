"""Render the saved shared-cohort thermal prediction comparison."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    result = json.loads(args.review.read_text(encoding="utf-8"))
    training = json.loads((args.review.parent / "results.json").read_text(encoding="utf-8"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = ["physics", "v1_ridge", "v2_ridge", "v1_mlp", "v2_mlp"]
    scores = [result["summaries"]["v2_ridge"]["physics_equal_scenario_mean_mae_k"]] + [
        result["summaries"][n]["equal_scenario_mean_mae_k"] for n in names[1:]]
    colors = ["#475569", "#93c5fd", "#2563eb", "#a7f3d0", "#059669"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    bars = axes[0].bar(names, scores, color=colors)
    axes[0].bar_label(bars, fmt="%.4g", padding=4, fontsize=8)
    axes[0].set_ylim(0, max(scores) * 1.22)
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set_ylabel("Mean scenario MAE (K); lower is better")
    axes[0].set_title("Same five validation cases, equal weights")
    cases = sorted({r["case"] for r in result["validation_cases"]})
    pos = np.arange(len(cases))
    for offset, model, color in [(-.16, "v2_ridge", "#2563eb"), (.16, "v2_mlp", "#059669")]:
        rows = {r["case"]: r for r in result["validation_cases"] if r["model"] == model}
        values = [(rows[c]["mae_k"] / rows[c]["physics_mae_k"] - 1) * 100 for c in cases]
        axes[1].bar(pos + offset, values, width=.30, label=model, color=color)
    axes[1].axhline(-5, color="#b45309", ls="--", lw=1, label="Mean target: -5%")
    axes[1].axhline(0, color="#475569", lw=.8)
    axes[1].set_xticks(pos, [c.split("/")[1] for c in cases], rotation=35)
    axes[1].set_ylabel("MAE change vs physics (%)")
    axes[1].set_title("Per-case prediction errors")
    axes[1].legend(frameon=False, fontsize=8)
    loss = training["training"]["mlp"]["loss_curve"]
    axes[2].plot(range(1, len(loss) + 1), loss, color="#059669")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Standardized residual training loss")
    axes[2].set_title("MLP optimization; fixed epoch budget")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle(f"{result['id']}: prediction evaluation only; control performance unmeasured", fontsize=12)
    path = args.review.parent / "prediction_comparison.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
