"""Collect causal B0 observer transitions and train portable residual predictors.

Run with ``python -m research_lab.thermal run --design <design.json>``.
This is prediction evaluation on unchanged B0 trajectories, not a new controller.
"""

from __future__ import annotations

import argparse
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import warnings

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

from . import project
from .scenarios import load_scenarios, validate_disjoint
from .simulator import _load_policy, _rollout
from .storage import (
    CACHE, ROOT, STARTER, atomic_bytes, atomic_json, file_digest, identifier,
    object_digest, read_json, relative, timestamp,
)


FEATURES = (
    "temperature_c", "physics_delta_k", "mass_gap_k", "gain_times_area",
    "load_w_m2", "mode_gain_w_m2", "air_conductance_w_m2k",
    "supply_minus_zone_k", "coil_w_m2", "mass_coupling_w_m2k",
    "log_area_m2", "observer_noise_k", "comfort_mode",
)
DATA_KEYS = ("x", "target", "physics", "persistence", "step", "zone")


def prediction_snapshot(policy):
    """Use only state that existed BEFORE the new target reading was received.

    B0 associates the new reading with applied[-2], not the latest command.
    Neither the reading nor the observer's subsequent parameter updates enter X.
    """
    if policy.seen is None or len(policy.applied) < 2:
        return None
    record = policy.applied[-2]
    before = policy.seen.copy()
    physics = policy._step_model(before, record, policy._mode_load(record[3]))
    area = policy.area
    x = np.column_stack((
        before - 273.15, physics - before, record[4] - before,
        policy.gain * area, policy.load / area, policy.mode_step / area,
        record[0] / area, record[1] - before, record[2] / area,
        policy.coupling / area, np.log(area), policy.noise,
        np.full(policy.nz, float(record[3])),
    ))
    if not np.isfinite(x).all() or not np.isfinite(physics).all():
        raise ValueError("Nonfinite prediction features")
    return x, physics, before


def recording_policy(base):
    """Add observations to B0 without changing its control or observer updates."""
    class RecordingPolicy(base):
        def reset(self):
            super().reset()
            self.frames = []
            self.excluded_rows = 0
            self.valid_sensor = np.ones(self.nz, dtype=bool)

        def get_action(self, obs):
            raw = np.asarray(obs)[self.temp_col]
            info = self.obs_norm.get("zone_air_temperature_sensor", {})
            mean = float(info.get("sample_mean", 295.0))
            std = float(info.get("sample_std", np.sqrt(info.get("sample_variance", 25.0))))
            decoded = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
            self.valid_sensor = np.isfinite(decoded) & (decoded > 150.0) & (decoded < 450.0)
            return super().get_action(obs)

        def _observe(self, reading):
            snapshot = prediction_snapshot(self)
            if snapshot is not None:
                x, physics, before = snapshot
                valid = self.valid_sensor.copy()
                self.excluded_rows += int((~valid).sum())
                self.frames.append({
                    "x": x[valid], "target": reading[valid].copy(),
                    "physics": physics[valid], "persistence": before[valid],
                    "step": np.full(int(valid.sum()), self.k, dtype=np.int32),
                    "zone": np.flatnonzero(valid).astype(np.int32),
                })
            super()._observe(reading)
    return RecordingPolicy


def validate_design(design):
    identifier(design["id"])
    steps = design["steps_per_scenario"]
    if type(steps) is not int or not 3 <= steps <= 8640:
        raise ValueError("steps_per_scenario must be between 3 and 8640")
    groups = []
    for split in ("train", "validation"):
        cases = design[split]
        if not cases or len(set(cases)) != len(cases):
            raise ValueError(f"Empty or duplicate {split} scenarios")
        groups.append({case.split("/")[0] for case in cases})
    if groups[0] & groups[1]:
        raise ValueError("Train and validation must use disjoint buildings")
    if design["max_training_rows"] < 2 or design["residual_clip_kelvin"] <= 0:
        raise ValueError("Invalid training sample limit or residual bound")
    if not 0 <= design["min_relative_mae_improvement"] < 1:
        raise ValueError("Invalid prediction gate")
    if set(design["models"]) != {"ridge", "mlp"}:
        raise ValueError("The prediction pilot requires exactly Ridge and MLP")


def experiment(design_path):
    design_path = Path(design_path).resolve()
    design = read_json(design_path)
    validate_design(design)
    doctor = project.doctor()
    if not doctor["ready"]:
        raise RuntimeError(f"Environment is not ready: {doctor['dependency_mismatches']}")
    if file_digest(project.B0) != project.BASELINE_HASH:
        raise ValueError("B0 source has changed")
    config = {"splits": {"thermal_train": design["train"], "thermal_validation": design["validation"]}}
    cases = {s: load_scenarios(STARTER, f"thermal_{s}", config) for s in ("train", "validation")}
    validate_disjoint(cases["train"], cases["validation"])
    input_hashes = {}
    for case in cases["train"] + cases["validation"]:
        paths = [case["directory"] / name for name in ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy")]
        paths.append(case["weather_path"])
        input_hashes[case["id"]] = {relative(p): file_digest(p) for p in paths}
    manifest = {
        "schema_version": 1, "id": design["id"], "design": design,
        "design_sha256": file_digest(design_path), "code_sha256": file_digest(__file__),
        "b0_sha256": file_digest(project.B0), "simulator_sha256": project.simulator_fingerprint(),
        "environment": doctor["environment"], "features": list(FEATURES), "inputs": input_hashes,
        "data_directory": relative(CACHE / "training" / design["id"]),
    }
    manifest["run_key"] = object_digest(manifest)
    output = design_path.parent / "outputs"
    previous = output / "manifest.json"
    if previous.exists() and read_json(previous)["run_key"] != manifest["run_key"]:
        raise ValueError("Design/code/inputs changed: create a new experiment ID and directory")
    atomic_json(previous, manifest)
    return design, cases, manifest, output


def collect_case(case, split, design, manifest, *, parity_steps=8):
    data_dir = ROOT / manifest["data_directory"]
    filename = case["id"].replace("/", "--")
    path = data_dir / f"{filename}.npz"
    meta_path = data_dir / f"{filename}.json"
    if path.exists() and meta_path.exists():
        meta = read_json(meta_path)
        if (meta["run_key"] != manifest["run_key"] or meta["dataset_sha256"] != file_digest(path)
                or meta["case"] != case["id"] or meta["split"] != split
                or (ROOT / meta["dataset"]).resolve() != path.resolve()):
            raise ValueError(f"Dataset fingerprint mismatch: {case['id']}")
        load_dataset(path, meta)
        print(f"reuse {split} {case['id']} rows={meta['rows']}", flush=True)
        return meta
    data_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (data_dir / f"{filename}.log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log), chdir(STARTER), patch.object(sys, "path", [str(STARTER), *sys.path]):
            from smart_buildings import evaluate
            if not Path(evaluate.__file__).resolve().is_relative_to(STARTER):
                raise RuntimeError("A different starter kit is already imported")
            env = evaluate.load_hybrid_environment(case["directory"] / "config.gin")
            try:
                env.metrics_path = None
                metadata = evaluate.create_building_meta_data(env, case["directory"])
                spec = env.action_spec()
                base = _load_policy(project.B0, project.POLICY_CLASS)
                policy = recording_policy(base)(metadata, spec)
                shadow = base(metadata, spec)
                get_action = policy.get_action
                checks = 0

                def checked_action(obs):
                    nonlocal checks
                    action = get_action(obs)
                    if checks < parity_steps:
                        reference = shadow.get_action(obs)
                        if any(not np.array_equal(action[k], reference[k]) for k in action):
                            raise ValueError("Collector changed B0 actions")
                        checks += 1
                    return action

                policy.get_action = checked_action
                rollout = _rollout(env, policy, spec, design["steps_per_scenario"])
                if policy.stats.get("guarded_steps", 0):
                    raise ValueError("B0 fell back after a policy/collector error")
                if not policy.frames:
                    raise ValueError("No prediction transitions were collected")
                arrays = {key: np.concatenate([frame[key] for frame in policy.frames]) for key in DATA_KEYS}
                expected_rows = (design["steps_per_scenario"] - 2) * policy.nz - policy.excluded_rows
                if len(arrays["target"]) != expected_rows:
                    raise ValueError("Missing or duplicate observer transitions")
                arrays["x"] = arrays["x"].astype(np.float32)
                buffer = BytesIO()
                np.savez_compressed(buffer, **arrays)
                atomic_bytes(path, buffer.getvalue())
                meta = {
                    "run_key": manifest["run_key"], "case": case["id"], "split": split,
                    "dataset": relative(path), "dataset_sha256": file_digest(path),
                    "rows": len(arrays["target"]), "zones": policy.nz,
                    "excluded_rows": policy.excluded_rows, "parity_steps": checks,
                    "rollout": rollout, "wall_seconds": time.perf_counter() - started,
                }
                atomic_json(meta_path, meta)
            finally:
                env.close()
    print(f"collected {split} {case['id']} rows={meta['rows']} seconds={meta['wall_seconds']:.1f}", flush=True)
    return meta


def load_dataset(path, meta):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in DATA_KEYS}
    count = len(arrays["target"])
    if count != meta["rows"] or arrays["x"].shape != (count, len(FEATURES)) or not count:
        raise ValueError("Dataset dimensions differ from manifest")
    if any(not np.isfinite(a).all() or len(a) != count for a in arrays.values()):
        raise ValueError("Nonfinite or misaligned dataset")
    if any(arrays[key].shape != (count,) for key in DATA_KEYS if key != "x"):
        raise ValueError("Targets and provenance indices must be flat arrays")
    return arrays


def model_artifact(model, scaler, *, y_mean, y_scale, clip, model_type):
    if model_type == "ridge":
        weights = [model.coef_.reshape(-1, 1)]
        biases = [np.array([model.intercept_])]
    else:
        weights, biases = model.coefs_, model.intercepts_
    return {
        "schema_version": 1, "model_type": model_type, "features": list(FEATURES),
        "x_mean": scaler.mean_.tolist(), "x_scale": scaler.scale_.tolist(),
        "y_mean": float(y_mean), "y_scale": float(y_scale), "residual_clip_kelvin": clip,
        "weights": [w.tolist() for w in weights], "biases": [b.tolist() for b in biases],
        "hidden_activation": "relu", "output_activation": "identity",
    }


def predict_residual(artifact, x):
    """NumPy-only inference, including the same bounded correction used in evaluation."""
    if artifact["features"] != list(FEATURES):
        raise ValueError("Model feature schema differs")
    result = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 4096):
        hidden = (x[start:start + 4096] - np.array(artifact["x_mean"])) / np.array(artifact["x_scale"])
        for i, (weight, bias) in enumerate(zip(artifact["weights"], artifact["biases"])):
            hidden = hidden @ np.array(weight) + np.array(bias)
            if i + 1 < len(artifact["weights"]):
                hidden = np.maximum(hidden, 0)
        result[start:start + 4096] = hidden.ravel() * artifact["y_scale"] + artifact["y_mean"]
    return np.clip(result, -artifact["residual_clip_kelvin"], artifact["residual_clip_kelvin"])


def metrics(target, prediction):
    error = np.asarray(target) - np.asarray(prediction)
    return {"mae_k": float(np.mean(np.abs(error))), "rmse_k": float(np.sqrt(np.mean(error ** 2))),
            "p95_abs_error_k": float(np.quantile(np.abs(error), 0.95))}


def fit_models(design, train):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    x = np.concatenate([row["x"] for row in train])
    y = np.concatenate([row["target"] - row["physics"] for row in train])
    indices = np.arange(len(y))
    if len(indices) > design["max_training_rows"]:
        indices = np.sort(np.random.default_rng(design["random_seed"]).choice(
            len(y), design["max_training_rows"], replace=False))
    # Both the feature and target transforms are fitted ONLY to sampled train rows.
    x, y = x[indices].astype(np.float64), y[indices]
    scaler = StandardScaler().fit(x)
    scaled_x = scaler.transform(x)
    artifacts, training = {}, {}
    with threadpool_limits(limits=1):
        for name, parameters in design["models"].items():
            started = time.perf_counter()
            y_mean, y_scale = (float(y.mean()), max(float(y.std()), 1e-8)) if name == "mlp" else (0.0, 1.0)
            model = Ridge(**parameters) if name == "ridge" else MLPRegressor(
                **parameters, random_state=design["random_seed"], early_stopping=False)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(scaled_x, (y - y_mean) / y_scale)
            artifact = model_artifact(model, scaler, y_mean=y_mean, y_scale=y_scale,
                                      clip=design["residual_clip_kelvin"], model_type=name)
            expected = np.clip(model.predict(scaled_x[:512]) * y_scale + y_mean,
                               -design["residual_clip_kelvin"], design["residual_clip_kelvin"])
            difference = float(np.max(np.abs(predict_residual(artifact, x[:512]) - expected)))
            if difference > 1e-9:
                raise ValueError("Exported model differs from sklearn predictions")
            artifacts[name] = artifact
            training[name] = {"fit_rows": len(y), "seed": design["random_seed"],
                              "parameters": parameters, "seconds": time.perf_counter() - started,
                              "loss_curve": [float(v) for v in getattr(model, "loss_curve_", [])],
                              "loss_curve_units": "standardized-residual squared loss plus regularization",
                              "iterations": int(getattr(model, "n_iter_", 0) or 0),
                              "warnings": [str(w.message) for w in caught],
                              "export_max_abs_difference_k": difference}
    return artifacts, training


def train(design, manifest, output, datasets):
    rows = {split: [(meta, load_dataset(ROOT / meta["dataset"], meta))
                    for meta in datasets if meta["split"] == split] for split in ("train", "validation")}
    artifacts, training = fit_models(design, [data for _, data in rows["train"]])
    artifact_hashes = {}
    for name, artifact in artifacts.items():
        artifact["run_key"] = manifest["run_key"]
        artifact["training_datasets_sha256"] = [meta["dataset_sha256"] for meta, _ in rows["train"]]
        path = output / "artifacts" / f"{name}.json"
        atomic_json(path, artifact)
        artifact_hashes[name] = file_digest(path)
    evaluations = []
    for split, cases in rows.items():
        for meta, data in cases:
            predictions = {"persistence": data["persistence"], "physics": data["physics"],
                           **{name: data["physics"] + predict_residual(a, data["x"]) for name, a in artifacts.items()}}
            for name, prediction in predictions.items():
                evaluations.append({"split": split, "case": meta["case"], "model": name,
                                    "rows": meta["rows"], **metrics(data["target"], prediction)})
    averages = {split: {model: float(np.mean([r["mae_k"] for r in evaluations
                    if r["split"] == split and r["model"] == model]))
                for model in ("persistence", "physics", *artifacts)} for split in rows}
    best = min(artifacts, key=lambda name: (averages["validation"][name], name))
    baseline = averages["validation"]["physics"]
    improvement = 1 - averages["validation"][best] / baseline if baseline else 0.0
    passed = improvement >= design["min_relative_mae_improvement"]
    report = {
        "status": "complete", "stage": "prediction-pilot", "measured_at": timestamp(),
        "run_key": manifest["run_key"], "datasets": datasets, "training": training,
        "artifacts_sha256": artifact_hashes, "metrics": evaluations,
        "mean_scenario_mae_k": averages, "best_learned_predictor": best,
        "validation_relative_mae_improvement": improvement, "prediction_gate_passed": passed,
        "decision": "eligible-for-control-experiment" if passed else "retain-physics-predictor",
        "control_evaluated": False, "public_score": None,
        "limitations": [
            "One validation scenario on a different development building; not an untouched test.",
            f"{design['steps_per_scenario']}-step data collection, not a full-episode control comparison.",
            "Models evaluate on unchanged B0 trajectories with its causal online observer state.",
            "Action coverage comes only from B0; off-policy use and multi-step accuracy remain unmeasured.",
            "Predictors and scalers use no validation rows for fitting; validation selects between the fixed models.",
        ],
    }
    atomic_json(output / "results.json", report)
    lines = ["# Thermal residual training pilot", "", f"Experiment: `{design['id']}`. Status: complete.",
             "", "## Data and reproducibility", "",
             f"Seed: {design['random_seed']}. Steps/scenario: {design['steps_per_scenario']}.",
             "13 shared per-zone features; labels aligned with B0 applied[-2] before observer updates.",
             "Scalers and predictors fit only sampled training rows. Same sample indices for Ridge/MLP.", "",
             "| Split | Scenario | Rows | Action parity steps |", "|---|---|---:|---:|"]
    lines += [f"| {m['split']} | {m['case']} | {m['rows']} | {m['parity_steps']} |" for m in datasets]
    lines += ["", "## Prediction metrics", "", "| Split | Scenario | Model | MAE (K) | RMSE (K) | P95 (K) |",
              "|---|---|---|---:|---:|---:|"]
    lines += [f"| {r['split']} | {r['case']} | {r['model']} | {r['mae_k']:.6f} | {r['rmse_k']:.6f} | {r['p95_abs_error_k']:.6f} |" for r in evaluations]
    lines += ["", "## Training", ""]
    for name, info in training.items():
        lines += [f"- {name}: {info['fit_rows']} fit rows, {info['seconds']:.2f} s, seed {info['seed']}; export parity error {info['export_max_abs_difference_k']:.3g} K."]
        lines += [f"  Training warning: {message}" for message in info["warnings"]]
    lines += ["", "MLP loss history is stored in results.json and learning_curve.csv; its target is standardized.",
              "", "## Decision", "", f"Best learned predictor: **{best}**. Validation MAE change versus physics: {-improvement * 100:+.2f}%.",
              f"Prediction gate (at least {design['min_relative_mae_improvement'] * 100:g}% improvement): **{'PASS' if passed else 'FAIL'}**.",
              "No control candidate was promoted and no Kaggle score was measured.", "", "## Limitations", ""]
    lines += [f"- {value}" for value in report["limitations"]]
    atomic_bytes(output / "report.md", ("\n".join(lines) + "\n").encode("utf-8"))
    curve = "model,epoch,standardized_training_loss\n" + "".join(
        f"{name},{i + 1},{loss:.17g}\n" for name, info in training.items() for i, loss in enumerate(info["loss_curve"]))
    atomic_bytes(output / "learning_curve.csv", curve.encode("utf-8"))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "train", "run"))
    parser.add_argument("--design", type=Path, default=ROOT / "research/training/thermal-v1/design.json")
    args = parser.parse_args(argv)
    design, cases, manifest, output = experiment(args.design)
    with patch.dict(os.environ, {"MPLBACKEND": "Agg"}):
        datasets = []
        for split, selected in cases.items():
            for case in selected:
                if args.command == "train":
                    name = case["id"].replace("/", "--")
                    meta = read_json(ROOT / manifest["data_directory"] / f"{name}.json")
                    if (meta["run_key"] != manifest["run_key"] or meta["case"] != case["id"]
                            or meta["split"] != split
                            or file_digest(ROOT / meta["dataset"]) != meta["dataset_sha256"]):
                        raise ValueError("Dataset fingerprint mismatch")
                    datasets.append(meta)
                else:
                    datasets.append(collect_case(case, split, design, manifest))
        atomic_json(output / "datasets.json", {"run_key": manifest["run_key"], "datasets": datasets})
        if args.command != "collect":
            report = train(design, manifest, output, datasets)
            print(json.dumps({key: report[key] for key in (
                "status", "mean_scenario_mae_k", "best_learned_predictor",
                "prediction_gate_passed", "decision")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
