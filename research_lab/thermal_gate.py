"""Evaluate one preregistered regime gate around a frozen trained predictor.

No fitting or control rollout occurs here. The two prospective cases are
prediction-development checks, separate from reserved control confirmation.
"""
import argparse
import os
from pathlib import Path

for _thread in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_thread] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from . import project, thermal, thermal_review
from .rounds import _scenario_record
from .scenarios import load_scenarios, validate_disjoint
from .thermal_diagnostics import audit_dataset, hvac_modes
from .storage import (ROOT, STARTER, atomic_bytes, atomic_json, exclusive_lock,
                      file_digest, object_digest, read_json, relative, timestamp)


FEATURES = thermal.FEATURES
predict_residual = thermal.predict_residual


def active_rows(x):
    """Only applied-action features decide the gate, never case IDs or labels."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Invalid causal feature array")
    air = x[:, FEATURES.index("air_conductance_w_m2k")]
    coil = x[:, FEATURES.index("coil_w_m2")]
    return ((air <= 1e-8) & (coil <= 1e-6)) | (coil > 1e-6)


def gated_residual(artifact, x):
    mask = active_rows(x)
    residual = np.zeros(len(x), dtype=np.float64)
    if mask.any():
        residual[mask] = predict_residual(artifact, x[mask])
    return residual


def transition_features(policy, temperature, record, load):
    """The collector's 13 features for an explicit causal transition state."""
    before = np.asarray(temperature)
    physics = (before + policy.gain * (
        record[2] + record[0] * record[1] + policy.coupling * record[4] + load)) / (
        1.0 + policy.gain * (record[0] + policy.coupling))
    area = policy.area
    x = np.column_stack((
        before - 273.15, physics - before, record[4] - before,
        policy.gain * area, policy.load / area, policy.mode_step / area,
        record[0] / area, record[1] - before, record[2] / area,
        policy.coupling / area, np.log(area), policy.noise,
        np.full(policy.nz, float(record[3])),
    ))
    return x.astype(np.float32)


def prepare(design_path):
    design_path = Path(design_path).resolve()
    design = read_json(design_path)
    source_report = ROOT / design["source_report"]
    source = read_json(source_report)
    source_manifest = read_json(ROOT / design["source_manifest"])
    thermal_review.review(source_report)  # Reproduce all v2 metrics and source/input checks.
    backbone_path = ROOT / design["backbone"]["path"]
    if file_digest(backbone_path) != design["backbone"]["sha256"]:
        raise ValueError("The frozen MLP v2 changed")
    backbone = read_json(backbone_path)
    if backbone["run_key"] != source["run_key"]:
        raise ValueError("Backbone and training report differ")
    if backbone["residual_clip_kelvin"] != design["gate"]["residual_clip_kelvin"]:
        raise ValueError("Residual bound differs from the frozen backbone")
    config = {"splits": {"v3_prospective": design["prospective_development"],
                         "v2_train": source_manifest["design"]["train"],
                         "v2_validation": design["cached_development"]}}
    prospective = load_scenarios(STARTER, "v3_prospective", config)
    train = load_scenarios(STARTER, "v2_train", config)
    cached = load_scenarios(STARTER, "v2_validation", config)
    validate_disjoint(train, prospective)
    validate_disjoint(cached, prospective)
    if set(design["cached_development"]) != set(source_manifest["design"]["validation"]):
        raise ValueError("Cached cohort differs from the declared v2 cohort")
    manifest = {
        "id": design["id"], "design": design, "design_sha256": file_digest(design_path),
        "gate_code_sha256": file_digest(__file__), "collector_code_sha256": file_digest(thermal.__file__),
        "review_code_sha256": file_digest(thermal_review.__file__),
        "source_report_sha256": file_digest(source_report),
        "source_manifest_sha256": file_digest(ROOT / design["source_manifest"]),
        "backbone_sha256": file_digest(backbone_path), "source_run_key": source["run_key"],
        "b0_sha256": file_digest(project.B0), "simulator_sha256": project.simulator_fingerprint(),
        "adapter_sha256": project.text_digest(Path(thermal.__file__).with_name("simulator.py")),
        "diagnostics_code_sha256": file_digest(Path(thermal.__file__).with_name("thermal_diagnostics.py")),
        "environment": project.environment(), "features": list(FEATURES),
        "prospective": [_scenario_record(c) for c in prospective],
        "data_directory": design["execution"]["data_directory"],
        "new_weights_fitted": False,
    }
    manifest["run_key"] = object_digest(manifest)
    output = ROOT / design["execution"]["output"]
    if not output.resolve().is_relative_to(ROOT) or not (ROOT / manifest["data_directory"]).resolve().is_relative_to(ROOT):
        raise ValueError("Storage must remain inside the repository")
    if (output / "manifest.json").exists() and read_json(output / "manifest.json")["run_key"] != manifest["run_key"]:
        raise ValueError("Experiment inputs changed; do not overwrite this experiment")
    atomic_json(output / "manifest.json", manifest)
    artifact = {"type": "gated-thermal-residual", "run_key": manifest["run_key"],
                "gate": design["gate"], "features": list(FEATURES), "backbone": backbone,
                "backbone_sha256": manifest["backbone_sha256"], "new_weights_fitted": False}
    atomic_json(output / "gated-artifact.json", artifact)
    return design, manifest, output, source, prospective, backbone


def evaluate_cohort(metas, backbone, criteria):
    cases, modes, audit, inactive_exact = [], [], [], True
    active_coverage = dict.fromkeys(criteria["required_active_modes"], 0)
    for meta in metas:
        path = ROOT / meta["dataset"]
        if file_digest(path) != meta["dataset_sha256"]:
            raise ValueError("Dataset hash mismatch")
        data = thermal.load_dataset(path, meta)
        audit.append(audit_dataset(data, meta))
        labels = hvac_modes(data["x"])
        physics = data["physics"]
        gated = physics + gated_residual(backbone, data["x"])
        inactive = ~active_rows(data["x"])
        exact = np.array_equal(gated[inactive], physics[inactive])
        inactive_exact = inactive_exact and exact
        for mode in active_coverage:
            active_coverage[mode] += int(np.sum(labels == mode))
        for name, values in (("physics", physics), ("ungated_mlp_v2", physics + predict_residual(backbone, data["x"])),
                             ("gated_mlp_v3", gated)):
            cases.append({"case": meta["case"], "model": name, "rows": meta["rows"],
                          **thermal.metrics(data["target"], values)})
            checks = thermal_review.mode_gate(data["target"], physics, values, labels,
                        minimum_rows=criteria["minimum_mode_rows_per_case"],
                        maximum_regression=criteria["maximum_observed_mode_relative_mae_regression"])
            modes.extend({"case": meta["case"], "model": name, **r} for r in checks)
        if (meta["rollout"]["action_contract_passed"] is not True
                or meta["rollout"]["total_steps"] != 1152
                or meta["rollout"]["action_steps_checked"] != 1152
                or meta["parity_steps"] < 8):
            raise ValueError("Incomplete/invalid collection episode")
        if any(value != 0 for key, value in meta["rollout"].get("policy_diagnostics", {}).items() if "guarded" in key):
            raise ValueError("Collector/policy fallback occurred")
    means = {name: float(np.mean([r["mae_k"] for r in cases if r["model"] == name]))
             for name in ("physics", "ungated_mlp_v2", "gated_mlp_v3")}
    improvement = 1 - means["gated_mlp_v3"] / means["physics"] if means["physics"] else None
    candidate_modes = [r for r in modes if r["model"] == "gated_mlp_v3"]
    failed = [r for r in candidate_modes if r["status"] == "failed"]
    unmeasured = [r for r in candidate_modes if r["status"] == "unmeasured"]
    coverage = all(n >= criteria["minimum_active_mode_rows_per_cohort"] for n in active_coverage.values())
    passed = bool(improvement is not None and improvement >= criteria["minimum_equal_scenario_mean_mae_improvement"]
                  and not failed and coverage and inactive_exact)
    return {"mean_scenario_mae_k": means, "relative_mae_improvement": improvement,
            "gate_passed": passed, "observed_mode_failures": failed,
            "unmeasured_case_modes": unmeasured, "active_mode_coverage": active_coverage,
            "active_mode_coverage_sufficient": coverage, "inactive_predictions_exactly_physics": inactive_exact,
            "cases": cases, "mode_checks": modes, "dataset_audits": audit,
            "limitations": ["Development prediction checks on B0 trajectories; not control scores.",
                            "Absent case/mode combinations remain unmeasured."]}


def run(design_path, *, cached_only=False):
    # The output location is declared in the immutable design before any evaluation.
    spec = read_json(design_path)
    output = ROOT / spec["execution"]["output"]
    with exclusive_lock(output / "execution.lock"):
        design, manifest, output, source, prospective, backbone = prepare(design_path)
        cached = [m for m in source["datasets"] if m["split"] == "validation"]
        if [m["case"] for m in cached] != design["cached_development"]:
            raise ValueError("Cached dataset order/coverage differs from design")
        result = evaluate_cohort(cached, backbone, design["prediction_acceptance"])
        atomic_json(output / "cached-review.json", result)
        print(f"Cached gate={result['gate_passed']}; MAE improvement={result['relative_mae_improvement']:.4%}", flush=True)
        final = {"id": design["id"], "run_key": manifest["run_key"], "updated_at": timestamp(),
                 "new_weights_fitted": False, "control_evaluated": False, "test_opened": False,
                 "cached_gate_passed": result["gate_passed"], "prospective_gate_passed": None,
                 "gated_artifact_sha256": file_digest(output / "gated-artifact.json")}
        if not result["gate_passed"] or cached_only:
            final["decision"] = "retain-physics" if not result["gate_passed"] else "await-prospective-validation"
            atomic_json(output / "decision.json", final)
            return final
        import time
        started = time.monotonic()
        datasets = []
        for case in prospective:
            if time.monotonic() - started > design["execution"]["prediction_collection_budget_seconds"]:
                final.update(decision="partial-prospective", completed_cases=len(datasets))
                atomic_json(output / "decision.json", final)
                return final
            atomic_json(output / "progress.json", {"status": "collecting-prospective", "current_case": case["id"],
                        "completed_cases": len(datasets), "expected_cases": len(prospective), "updated_at": timestamp()})
            print(f"Prospective {len(datasets)+1}/{len(prospective)}: {case['id']}", flush=True)
            meta = thermal.collect_case(case, "prospective", design, manifest)
            if meta["run_key"] != manifest["run_key"]:
                raise ValueError("Prospective dataset belongs to another experiment")
            datasets.append(meta)
            atomic_json(output / "datasets.json", {"run_key": manifest["run_key"], "datasets": datasets})
        fresh = evaluate_cohort(datasets, backbone, design["prediction_acceptance"])
        atomic_json(output / "prospective-review.json", fresh)
        final.update(prospective_gate_passed=fresh["gate_passed"], updated_at=timestamp(),
                     decision="eligible-for-control-pilot" if fresh["gate_passed"] else "retain-physics")
        atomic_json(output / "decision.json", final)
        atomic_json(output / "progress.json", {"status": "prediction-review-complete", "completed_cases": len(datasets),
                    "expected_cases": len(prospective), "decision": final["decision"], "updated_at": timestamp()})
        return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=ROOT / "research/training/thermal-v3/design.json")
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    print(run(args.design, cached_only=args.cached_only), flush=True)


if __name__ == "__main__":
    main()
