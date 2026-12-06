"""Run the frozen thermal collector with explicit, fingerprinted storage paths.

Separates storage configuration from the immutable thermal.py implementation.
Collection is sequential; completed scenarios are verified and reused on resume.
"""
import argparse
import json
import os
from pathlib import Path

for _thread in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_thread] = "1"

from . import project, thermal
from .scenarios import load_scenarios, validate_disjoint
from .storage import (ROOT, STARTER, atomic_bytes, atomic_json, exclusive_lock,
                      file_digest, object_digest, read_json, relative, timestamp)


def prepare(design_path, output, data_directory):
    design_path, output, data_directory = map(lambda p: Path(p).resolve(),
                                              (design_path, output, data_directory))
    if not output.is_relative_to(ROOT) or not data_directory.is_relative_to(ROOT):
        raise ValueError("Experiment storage must stay inside this repository")
    design = read_json(design_path)
    thermal.validate_design(design)
    doctor = project.doctor()
    if not doctor["ready"]:
        raise RuntimeError(f"Environment is not ready: {doctor['dependency_mismatches']}")
    if file_digest(project.B0) != project.BASELINE_HASH:
        raise ValueError("B0 source has changed")
    for reference in design.get("coverage_ablation", {}).values():
        if isinstance(reference, dict) and "sha256" in reference:
            if file_digest(ROOT / reference["path"]) != reference["sha256"]:
                raise ValueError("Frozen coverage-ablation artifact changed")
    config = {"splits": {f"thermal_{split}": design[split]
                         for split in ("train", "validation")}}
    cases = {split: load_scenarios(STARTER, f"thermal_{split}", config)
             for split in ("train", "validation")}
    validate_disjoint(cases["train"], cases["validation"])
    inputs = {}
    for case in cases["train"] + cases["validation"]:
        paths = [case["directory"] / name for name in
                 ("config.gin", "config.yaml", "floor_plan.npy", "zone_map.npy")]
        paths.append(case["weather_path"])
        inputs[case["id"]] = {relative(path): file_digest(path) for path in paths}
    manifest = {
        "schema_version": 2, "id": design["id"], "design": design,
        "design_sha256": file_digest(design_path),
        "code_sha256": file_digest(thermal.__file__),
        "execution_code_sha256": file_digest(__file__),
        "b0_sha256": file_digest(project.B0),
        "simulator_sha256": project.simulator_fingerprint(),
        "environment": doctor["environment"], "features": list(thermal.FEATURES),
        "inputs": inputs, "data_directory": relative(data_directory),
        "output_directory": relative(output), "workers": 1,
    }
    manifest["run_key"] = object_digest(manifest)
    previous = output / "manifest.json"
    if previous.exists() and read_json(previous)["run_key"] != manifest["run_key"]:
        raise ValueError("Design/code/environment/inputs/storage changed; use a new experiment")
    atomic_json(previous, manifest)
    return design, cases, manifest


def execute(command, design_path, output, data_directory):
    output, data_directory = Path(output).resolve(), Path(data_directory).resolve()
    with exclusive_lock(output / "execution.lock"):
        design, cases, manifest = prepare(design_path, output, data_directory)
        datasets = []
        total = sum(map(len, cases.values()))
        for split, selected in cases.items():
            for case in selected:
                atomic_json(output / "progress.json", {
                    "status": "collecting" if command != "train" else "loading",
                    "updated_at": timestamp(), "run_key": manifest["run_key"],
                    "current_case": case["id"], "completed_cases": len(datasets),
                    "expected_cases": total, "workers": 1,
                })
                if command == "train":
                    meta = read_json(data_directory / (case["id"].replace("/", "--") + ".json"))
                    if (meta["run_key"] != manifest["run_key"] or meta["case"] != case["id"]
                            or meta["split"] != split
                            or meta["dataset_sha256"] != file_digest(ROOT / meta["dataset"])):
                        raise ValueError("Dataset fingerprint mismatch")
                    thermal.load_dataset(ROOT / meta["dataset"], meta)
                else:
                    print(f"start {split} {case['id']} ({len(datasets)+1}/{total})", flush=True)
                    meta = thermal.collect_case(case, split, design, manifest)
                if (meta["rollout"]["total_steps"] != design["steps_per_scenario"]
                        or meta["rollout"]["action_contract_passed"] is not True
                        or meta["rollout"]["action_steps_checked"] != design["steps_per_scenario"]):
                    raise ValueError("Dataset rollout is incomplete")
                datasets.append(meta)
                atomic_json(output / "datasets.json", {"run_key": manifest["run_key"],
                                                        "datasets": datasets})
        if command != "collect":
            report = thermal.train(design, manifest, output, datasets)
            report["stage"] = design.get("stage", "prediction-development")
            report["limitations"][0] = (
                f"{len(cases['validation'])} validation scenarios on separate development buildings; not an untouched test.")
            if report["prediction_gate_passed"]:
                report["decision"] = "pending-additional-mode-and-coverage-review"
            atomic_json(output / "results.json", report)
            report_path = output / "report.md"
            text = report_path.read_text(encoding="utf-8").replace(
                "One validation scenario on a different development building; not an untouched test.",
                report["limitations"][0])
            atomic_bytes(report_path, text.encode("utf-8"))
            print(json.dumps({k: report[k] for k in (
                "mean_scenario_mae_k", "prediction_gate_passed", "decision")}, indent=2), flush=True)
        atomic_json(output / "progress.json", {
            "status": "collected" if command == "collect" else "trained-awaiting-review",
            "updated_at": timestamp(), "run_key": manifest["run_key"],
            "completed_cases": len(datasets), "expected_cases": total, "workers": 1,
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "train", "run"))
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-directory", required=True, type=Path)
    args = parser.parse_args()
    execute(args.command, args.design, args.output, args.data_directory)


if __name__ == "__main__":
    main()
