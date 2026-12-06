"""Review frozen thermal models on a shared validation cohort, without fitting.

Applies the experiment's mean-MAE and per-scenario HVAC-mode gates. Missing or
small required modes remain unmeasured rather than being counted as passed.
"""
import argparse
from pathlib import Path

import numpy as np

from . import project, thermal
from .thermal_diagnostics import audit_dataset, hvac_modes
from .storage import ROOT, atomic_bytes, atomic_json, file_digest, object_digest, read_json, relative, timestamp


MODES = ("idle", "coil_heating", "air_cooling")


def mode_gate(target, physics, prediction, labels, *, minimum_rows, maximum_regression):
    rows = []
    for mode in MODES:
        mask = labels == mode
        count = int(mask.sum())
        row = {"mode": mode, "rows": count, "status": "unmeasured",
               "physics_mae_k": None, "model_mae_k": None, "relative_mae_change": None}
        if count:
            base = thermal.metrics(target[mask], physics[mask])["mae_k"]
            error = thermal.metrics(target[mask], prediction[mask])["mae_k"]
            row.update(physics_mae_k=base, model_mae_k=error,
                       relative_mae_change=error / base - 1 if base else None)
            if count >= minimum_rows:
                row["status"] = "passed" if error <= base * (1 + maximum_regression) else "failed"
        rows.append(row)
    return rows


def assessment(case_rows, mode_rows, *, minimum_improvement):
    """Equal scenario weights; row-heavy cases must not dominate selection."""
    baseline = float(np.mean([r["physics_mae_k"] for r in case_rows]))
    error = float(np.mean([r["model_mae_k"] for r in case_rows]))
    improvement = 1 - error / baseline if baseline else None
    mean_pass = improvement is not None and improvement >= minimum_improvement
    failures = sum(row["status"] == "failed" for row in mode_rows)
    unmeasured = sum(row["status"] == "unmeasured" for row in mode_rows)
    return {"equal_scenario_mean_mae_k": error, "physics_equal_scenario_mean_mae_k": baseline,
            "relative_mae_improvement": improvement, "mean_gate_passed": mean_pass,
            "required_mode_checks": len(mode_rows), "failed_mode_checks": failures,
            "unmeasured_mode_checks": unmeasured,
            "prediction_review_passed": bool(mean_pass and not failures and not unmeasured)}


def review(report_path):
    report_path = Path(report_path).resolve()
    report = read_json(report_path)
    manifest_path = report_path.parent / "manifest.json"
    manifest = read_json(manifest_path)
    design = manifest["design"]
    if report["run_key"] != manifest["run_key"] or report["status"] != "complete":
        raise ValueError("Report and manifest do not describe a complete matching experiment")
    if object_digest({k: v for k, v in manifest.items() if k != "run_key"}) != manifest["run_key"]:
        raise ValueError("Manifest run key no longer matches its frozen contents")
    design_path = ROOT / "research/training" / design["id"] / "design.json"
    if file_digest(design_path) != manifest["design_sha256"] or read_json(design_path) != design:
        raise ValueError("Frozen design changed")
    if (project.simulator_fingerprint() != manifest["simulator_sha256"]
            or file_digest(project.B0) != manifest["b0_sha256"]
            or file_digest(thermal.__file__) != manifest["code_sha256"]
            or project.environment() != manifest["environment"]):
        raise ValueError("Collector, B0, simulator or runtime changed")
    if manifest.get("execution_code_sha256"):
        from . import thermal_run
        if file_digest(thermal_run.__file__) != manifest["execution_code_sha256"]:
            raise ValueError("Execution code changed")
    for hashes in manifest["inputs"].values():
        for name, digest in hashes.items():
            if file_digest(ROOT / name) != digest:
                raise ValueError(f"Scenario input changed: {name}")
    artifacts, checksums = {}, {}
    for name, digest in report["artifacts_sha256"].items():
        path = report_path.parent / "artifacts" / f"{name}.json"
        if file_digest(path) != digest:
            raise ValueError(f"Trained artifact changed: {name}")
        artifact = read_json(path)
        if artifact["run_key"] != manifest["run_key"]:
            raise ValueError("Trained artifact belongs to another run")
        artifacts[f"v2_{name}"] = artifact
        checksums[f"v2_{name}"] = digest
    for name in ("ridge", "mlp"):
        spec = design["coverage_ablation"][name]
        path = ROOT / spec["path"]
        if file_digest(path) != spec["sha256"]:
            raise ValueError(f"Frozen v1 artifact changed: {name}")
        artifacts[f"v1_{name}"] = read_json(path)
        checksums[f"v1_{name}"] = spec["sha256"]
    criteria = design["additional_acceptance_review"]
    cases, mode_rows, audit, seen = [], [], [], set()
    expected = {(r["case"], r["model"]): r for r in report["metrics"]}
    training_hashes, training_cases = [], []
    splits = {split: [] for split in ("train", "validation")}
    for meta in report["datasets"]:
        case = meta["case"]
        if case in seen or case not in design[meta["split"]]:
            raise ValueError("Unexpected or duplicate dataset")
        seen.add(case)
        splits[meta["split"]].append(case)
        path = ROOT / meta["dataset"]
        if meta["run_key"] != manifest["run_key"] or file_digest(path) != meta["dataset_sha256"]:
            raise ValueError(f"Dataset changed: {case}")
        if (meta["rollout"]["total_steps"] != design["steps_per_scenario"]
                or meta["rollout"]["action_steps_checked"] != design["steps_per_scenario"]
                or meta["rollout"]["action_contract_passed"] is not True
                or meta["parity_steps"] < 8):
            raise ValueError("Incomplete rollout or insufficient B0 action parity checks")
        guards = {key: value for key, value in meta["rollout"].get("policy_diagnostics", {}).items()
                  if "guarded" in key}
        if any(value != 0 for value in guards.values()):
            raise ValueError("Guarded action fallback occurred")
        data = thermal.load_dataset(path, meta)
        audit.append(audit_dataset(data, meta))
        if meta["split"] == "train":
            training_hashes.append(meta["dataset_sha256"])
            training_cases.append({"case": case, "rows": meta["rows"]})
            continue
        labels = hvac_modes(data["x"])
        base = thermal.metrics(data["target"], data["physics"])["mae_k"]
        predictions = {"physics": data["physics"], "persistence": data["persistence"],
                       **{name: data["physics"] + thermal.predict_residual(a, data["x"])
                          for name, a in artifacts.items()}}
        for name, prediction in predictions.items():
            actual = thermal.metrics(data["target"], prediction)
            if not name.startswith("v1_"):
                reference = expected[(case, name.removeprefix("v2_"))]
                if any(not np.isclose(actual[k], reference[k], atol=1e-12, rtol=0) for k in actual):
                    raise ValueError("Prediction metrics do not reproduce training report")
            cases.append({"case": case, "model": name, "rows": meta["rows"],
                          "physics_mae_k": base, "model_mae_k": actual["mae_k"], **actual})
            if name in artifacts:
                rows = mode_gate(data["target"], data["physics"], prediction, labels,
                                 minimum_rows=criteria["minimum_mode_rows"],
                                 maximum_regression=criteria["maximum_major_mode_relative_mae_regression"])
                mode_rows.extend({"case": case, "model": name, **row} for row in rows)
    if any(splits[split] != design[split] for split in splits):
        raise ValueError("Dataset cohort differs from frozen design")
    for name in ("v2_ridge", "v2_mlp"):
        if artifacts[name]["training_datasets_sha256"] != training_hashes:
            raise ValueError("Model training dataset hashes do not match report")
    total_train_rows = sum(row["rows"] for row in training_cases)
    fit_rows = min(total_train_rows, design["max_training_rows"])
    indices = (np.sort(np.random.default_rng(design["random_seed"]).choice(
        total_train_rows, fit_rows, replace=False)) if fit_rows < total_train_rows else np.arange(fit_rows))
    offset = 0
    for row in training_cases:
        row["sampled_fit_rows"] = int(np.sum((indices >= offset) & (indices < offset + row["rows"])))
        offset += row["rows"]
    for name, info in report["training"].items():
        if (info["fit_rows"] != fit_rows or info["seed"] != design["random_seed"]
                or info["parameters"] != design["models"][name]
                or info["export_max_abs_difference_k"] > 1e-9):
            raise ValueError("Training configuration or export parity differs from design")
    summaries = {name: assessment([r for r in cases if r["model"] == name],
                                 [r for r in mode_rows if r["model"] == name],
                                 minimum_improvement=design["min_relative_mae_improvement"])
                 for name in artifacts}
    candidates = [n for n in ("v2_ridge", "v2_mlp") if summaries[n]["prediction_review_passed"]]
    choice = min(candidates, key=lambda name: summaries[name]["equal_scenario_mean_mae_k"]) if candidates else None
    return {
        "id": design["id"], "measured_at": timestamp(), "stage": "prediction-development-review",
        "source_report": relative(report_path), "source_report_sha256": file_digest(report_path),
        "manifest_sha256": file_digest(manifest_path), "review_code_sha256": file_digest(__file__),
        "run_key": manifest["run_key"], "artifact_sha256": checksums,
        "audits": audit, "validation_cases": cases, "mode_checks": mode_rows,
        "training_sample_counts": training_cases,
        "summaries": summaries, "selected_predictor": choice,
        "decision": "eligible-for-separate-control-design" if choice else "retain-physics-predictor",
        "coverage_ablation": {name: {
            "v1_mae_k": summaries[f"v1_{name}"]["equal_scenario_mean_mae_k"],
            "v2_mae_k": summaries[f"v2_{name}"]["equal_scenario_mean_mae_k"],
            "relative_improvement_v2_over_v1": 1 - summaries[f"v2_{name}"]["equal_scenario_mean_mae_k"] /
                                                     summaries[f"v1_{name}"]["equal_scenario_mean_mae_k"],
        } for name in ("ridge", "mlp")},
        "control_evaluated": False, "test_opened": False, "public_score": None,
        "limitations": ["Five already designated development cases from building 4; no untouched test score.",
                        "1152-step prediction collection under B0; not 8640-step paired control evaluation.",
                        "Correlated zone-time rows do not establish statistical significance.",
                        "Unmeasured required modes are not accepted as passed.",
                        "The best mean-MAE model is insufficient if the mode review fails."],
    }


def save(result, output):
    output = Path(output)
    atomic_json(output / "review.json", result)
    lines = [f"# {result['id']} local prediction review", "", f"Decision: **{result['decision']}**.",
             "", "Same five validation scenarios for all frozen models; equal scenario weights.",
             "", "| Model | Mean MAE (K) | Improvement vs physics | Mean gate | Failed modes | Unmeasured modes |",
             "|---|---:|---:|---|---:|---:|"]
    for name, s in result["summaries"].items():
        change = f"{s['relative_mae_improvement']:+.2%}" if s['relative_mae_improvement'] is not None else 'undefined'
        lines.append(f"| {name} | {s['equal_scenario_mean_mae_k']:.9f} | {change} | {s['mean_gate_passed']} | {s['failed_mode_checks']} | {s['unmeasured_mode_checks']} |")
    lines += ["", "Full per-case metrics, mode checks, fingerprints and v1/v2 coverage comparison are in review.json.",
              "", "## Limitations", "", *[f"- {s}" for s in result["limitations"]], "",
              "B0 remains the control baseline. No policy promotion, test opening or Kaggle notebook export."]
    atomic_bytes(output / "review.md", ("\n".join(lines) + "\n").encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = review(args.report)
    save(result, args.report.parent)
    print(result["decision"])
    print(result["summaries"])


if __name__ == "__main__":
    main()
