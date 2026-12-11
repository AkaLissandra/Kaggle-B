"""Fit on registered scenarios and report the frozen model on held-out buildings."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from collect import EXTENSION, OUTPUT, ROUND, ROOT, rounds
from research_lab.storage import atomic_bytes, atomic_json, digest, file_digest, read_json


def load_case(case, source_hash, training):
    path = OUTPUT / (case.replace("/", "-") + ".npz")
    record = read_json(path.with_suffix(".json"))
    signature = record["signature"]
    if (signature["source_sha256"] != source_hash or signature["steps"] != training["steps"]
            or signature["boundary_margin_k"] != training["boundary_margin_k"]):
        raise ValueError(f"Recollect {case} with the registered policy and training configuration")
    if file_digest(path) != record["data_sha256"]:
        raise ValueError(f"Training rows changed after collection for {case}")
    with np.load(path, allow_pickle=False) as data:
        features, labels, transitions = data["features"], data["labels"], data["transitions"]
    if len(features) != len(labels) or len(labels) != record["rows"] or int(labels.sum()) != record["positive_rows"]:
        raise ValueError(f"Row counts do not match the collected provenance for {case}")
    return features, labels, transitions, record


def probabilities(features, model):
    return expit(features @ np.asarray(model["weights"]) + model["intercept"])


def policy_source(design):
    reference = design["candidates"]["v1-reference"]
    original = (ROOT / reference["path"]).read_bytes()
    if digest(original) != reference["sha256"]:
        raise ValueError("Registered V1 base policy changed")
    return original + b"\n\n" + EXTENSION.read_bytes()


def fit(design, round_dir):
    training = design["training"]
    source = policy_source(design)
    source_hash = digest(source)
    fit_cases = [load_case(case, source_hash, training) for case in training["fit_scenarios"]]
    features = np.concatenate([case[0] for case in fit_cases])
    labels = np.concatenate([case[1] for case in fit_cases])
    reference_feature_names = fit_cases[0][3]["features"]
    if any(case[3]["features"] != reference_feature_names for case in fit_cases):
        raise ValueError("Feature definitions differ across training scenarios")
    if np.unique(labels).size != 2:
        raise ValueError(f"Available training labels have only one class ({len(labels)} rows)")
    start = time.perf_counter()
    learner = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    learner.fit(features, labels)
    fit_seconds = time.perf_counter() - start
    scaler, estimator = learner.steps[0][1], learner.steps[1][1]
    weights = estimator.coef_[0] / scaler.scale_
    intercept = estimator.intercept_[0] - scaler.mean_ @ weights
    model = {
        "features": reference_feature_names,
        "weights": weights.tolist(),
        "intercept": float(intercept),
        "threshold": training["threshold"],
        "boundary_margin_k": training["boundary_margin_k"],
        "training_cases": [case[3] for case in fit_cases],
        "training_rows": len(labels),
        "training_positive_rows": int(labels.sum()),
    }
    np.testing.assert_allclose(
        probabilities(features, model), learner.predict_proba(features)[:, 1], rtol=1e-12, atol=1e-12
    )
    atomic_json(round_dir / "model.json", model)
    atomic_json(round_dir / "fit-timing.json", {"fit_seconds": fit_seconds})
    runtime_model = {key: model[key] for key in ("weights", "intercept", "threshold")}
    suffix = (
        f"\n\nOccupancyRiskPolicy.model = {runtime_model!r}\n"
        f"OccupancyRiskPolicy.boundary_margin_k = {model['boundary_margin_k']!r}\n"
    )
    target = ROOT / design["candidates"]["occupancy-risk"]["path"]
    contents = source + suffix.encode()
    compile(contents, str(target), "exec")
    atomic_bytes(target, contents)
    print(f"Fit logistic regression on {len(labels)} rows ({int(labels.sum())} positive) in {fit_seconds:.3f}s")


def classification_metrics(labels, scores, transitions, training):
    predicted = scores >= training["threshold"]
    positive = int(labels.sum())
    flagged = int(predicted.sum())
    true_positive = int(np.count_nonzero(predicted & labels))
    precision = true_positive / flagged if flagged else 0.0
    recall = true_positive / positive if positive else 0.0
    both_classes = 0 < positive < len(labels)
    return {
        "rows": len(labels),
        "occupied_rows": positive,
        "prevalence": positive / len(labels) if len(labels) else None,
        "marked_rows": flagged,
        "true_positives": true_positive,
        "false_positives": flagged - true_positive,
        "precision": precision,
        "recall": recall,
        "average_precision": float(average_precision_score(labels, scores)) if both_classes else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_classes else None,
        "brier": float(brier_score_loss(labels, scores)) if len(labels) else None,
        "transitions_with_flags": int(np.unique(transitions[predicted]).size),
        "passed": (
            positive >= training["screen_min_positive_rows"]
            and precision >= training["screen_min_precision"]
            and recall >= training["screen_min_recall"]
        ),
    }


def screen(design, round_dir):
    model_path = round_dir / "model.json"
    model = read_json(model_path)
    training = design["training"]
    source_hash = digest(policy_source(design))
    results = {}
    for name in training["holdout_scenarios"]:
        features, labels, transitions, collection = load_case(name, source_hash, training)
        if collection["features"] != model["features"]:
            raise ValueError(f"Feature definitions differ on holdout scenario {name}")
        metrics = classification_metrics(labels, probabilities(features, model), transitions, training)
        results[name] = {"collection": collection, **metrics}
    passed = sum(row["passed"] for row in results.values())
    report = {
        "model_sha256": file_digest(model_path),
        "policy_sha256": file_digest(ROOT / design["candidates"]["occupancy-risk"]["path"]),
        "rules": training,
        "scenarios_passing": passed,
        "passed": passed >= training["screen_min_passing_scenarios"],
        "results": results,
    }
    atomic_json(round_dir / "screen.json", report)
    summary = {key: {k: v for k, v in row.items() if k != "collection"} for key, row in results.items()}
    print(json.dumps({"passed": report["passed"], "results": summary}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "screen"))
    args = parser.parse_args()
    round_dir = rounds.location(ROUND)
    design = rounds._design(rounds.load_round(ROUND))
    (fit if args.stage == "fit" else screen)(design, round_dir)
