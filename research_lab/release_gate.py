"""Recheck paired control evidence before exporting a manual Kaggle submission.

No training, simulation, state promotion or Kaggle submission happens here.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from . import project, rounds
from .scenarios import validate_disjoint
from .scoring import compare_results
from .storage import ROOT, atomic_bytes, atomic_json, file_digest, read_json, relative, timestamp


def prediction_review(report_path):
    """A trained predictor report cannot stand in for a control experiment."""
    path = Path(report_path)
    report = read_json(path)
    return {"kind": "control-release-gate", "eligible": False,
            "source": relative(path), "source_sha256": file_digest(path),
            "stage": report.get("stage"), "control_evaluated": report.get("control_evaluated", False),
            "issues": ["Prediction MAE/RMSE does not establish paired 8640-step control improvement over B0."],
            "exports_created": 0, "manual_submission_only": True}


def review(round_id, candidate=None):
    report = {"kind": "control-release-gate", "round": round_id,
              "candidate": candidate, "eligible": False, "reviewed_at": timestamp(),
              "issues": [], "stages": {}, "manual_submission_only": True}
    try:
        manifest = rounds.load_round(round_id)
        if manifest.get("baseline"):
            raise ValueError("B0 is the reference, not a candidate that beats B0. Its existing notebook remains available.")
        design = rounds._design(manifest)
        decision = read_json(rounds.location(round_id) / "decision.json")
        name = candidate or manifest.get("confirmation_candidate")
        if (not name or manifest.get("status") != "closed" or decision.get("status") != "accepted"
                or decision.get("candidate") != name or decision.get("round") != round_id
                or manifest.get("confirmation_candidate") != name):
            raise ValueError("Export requires the closed, accepted and confirmed candidate for this round.")
        report["candidate"] = name
        source = manifest["policies"][name]
        control = manifest["policies"]["control"]
        baseline_name = "control" if (control["sha256"] == project.BASELINE_HASH
                                      and control["class"] == project.POLICY_CLASS) else "b0"
        baseline = manifest["policies"].get(baseline_name)
        if not baseline or baseline["sha256"] != project.BASELINE_HASH or baseline["class"] != project.POLICY_CLASS:
            raise ValueError("The measured B0 reference is missing or is not the immutable baseline.")
        if source["sha256"] == project.BASELINE_HASH:
            raise ValueError("The candidate is B0 itself, not an improvement over B0.")
        state = read_json(project.STATE)
        current = state.get("best_local")
        current_policy = current["policy"] if current else state["baseline"]
        already_promoted = bool(current and current.get("round") == round_id and current_policy == source)
        if current_policy != control and not already_promoted:
            raise ValueError("The reference control changed; compare against the current control before release.")
        stages = [manifest["stages"][stage] for stage in ("development", "confirmation")]
        validate_disjoint(stages[0]["scenarios"], stages[1]["scenarios"])
        checks = project.doctor()
        if not checks["ready"]:
            raise ValueError("Use the pinned CPython 3.12 environment before reviewing an export.")
        environment = checks["environment"]
        evidence = []
        for stage_name, stage in zip(("development", "confirmation"), stages):
            if stage.get("status") != "complete" or stage.get("steps") != project.FULL_STEPS:
                raise ValueError(f"{stage_name} must be complete at exactly 8640 steps per scenario.")
            if stage.get("environment") != environment:
                raise ValueError(f"{stage_name} environment differs from the current pinned environment.")
            rounds._check_runtime_inputs(manifest, stage)
            names = list(dict.fromkeys(("control", baseline_name, name)))
            measured = rounds.collect(manifest, stage_name, names)
            for policy, results in measured.items():
                for case, result in results.items():
                    if result["total_reward"] > 0:
                        raise ValueError(f"Unexpected positive reward: {policy}/{case}")
                    if result.get("policy_diagnostics", {}).get("guarded_steps", 0) != 0:
                        raise ValueError(f"Policy fallback occurred: {policy}/{case}")
            versus_control = compare_results(measured[name], measured["control"], stage["scenarios"])
            versus_b0 = compare_results(measured[name], measured[baseline_name], stage["scenarios"])
            protocol_passed = rounds.eligible(versus_control, design)
            beats_b0 = versus_b0["local_proxy"] < versus_b0["control_local_proxy"]
            report["stages"][stage_name] = {
                "scenario_count": len(stage["scenarios"]), "steps": stage["steps"],
                "candidate_local_proxy": versus_b0["local_proxy"],
                "b0_local_proxy": versus_b0["control_local_proxy"],
                "relative_improvement_over_b0": versus_b0["improvement_relative"],
                "beats_b0": beats_b0, "protocol_gates_passed": protocol_passed,
                "wins_over_b0": versus_b0["wins"], "ties_over_b0": versus_b0["ties"],
                "losses_to_b0": versus_b0["losses"],
                "worst_scenario_regression": versus_b0["worst_scenario_regression"],
            }
            if not protocol_passed:
                report["issues"].append(f"{stage_name}: protocol gates failed when recomputed from raw results.")
            if not beats_b0:
                report["issues"].append(f"{stage_name}: candidate does not beat B0 on the paired scenario set.")
            evidence += [{"path": relative(path), "sha256": file_digest(path)}
                         for _, _, _, path in rounds._jobs(manifest, stage_name, names)]
        report["frozen_policy"] = source
        report["baseline_policy"] = baseline
        report["simulator_sha256"] = manifest["simulator_sha256"]
        report["raw_evidence"] = evidence
        report["manifest_sha256"] = file_digest(rounds.location(round_id) / "manifest.json")
        report["design_sha256"] = manifest["design_sha256"]
        report["decision_sha256"] = file_digest(rounds.location(round_id) / "decision.json")
        report["eligible"] = not report["issues"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["issues"].append(str(exc))
    return report


def export(round_id, candidate=None, output=None):
    """Only publish an offline notebook after evidence passes; never submit it."""
    from . import kaggle

    assessment = review(round_id, candidate)
    if not assessment["eligible"]:
        raise ValueError("Notebook export blocked: " + "; ".join(assessment["issues"]))
    name = assessment["candidate"]
    output = Path(output) if output else rounds.location(round_id) / "exports" / f"{name}.ipynb"
    if output.suffix != ".ipynb" or output.resolve() == project.NOTEBOOK.resolve():
        raise ValueError("Choose a new .ipynb path away from the baseline notebook")
    frozen = assessment["frozen_policy"]
    source = ROOT / frozen["path"]
    source_bytes = source.read_bytes()
    from .storage import digest
    if digest(source_bytes) != frozen["sha256"]:
        raise ValueError("Frozen policy changed during review")
    # Export from an exact local snapshot; do not publish a partially checked file.
    with tempfile.TemporaryDirectory(prefix="release-gate-") as directory:
        directory = Path(directory)
        snapshot = directory / "policy.py"
        snapshot.write_bytes(source_bytes)
        staged = directory / output.name
        kaggle.export_notebook(project.NOTEBOOK, snapshot, frozen["class"], staged)
        checked = kaggle.validate_export(staged, expected_policy_sha256=frozen["sha256"])
        atomic_bytes(output, staged.read_bytes())
    checked = kaggle.validate_export(output, expected_policy_sha256=frozen["sha256"])
    atomic_json(output.with_suffix(".json"), checked)
    atomic_json(output.with_suffix(".release.json"), assessment)
    return {**checked, "path": relative(output), "gate_report": relative(output.with_suffix(".release.json")),
            "manual_submission_only": True}


def main(argv=None):
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("review", "export"):
        command = commands.add_parser(name)
        command.add_argument("round")
        command.add_argument("--candidate")
        command.add_argument("--output", type=Path)
    prediction = commands.add_parser("prediction")
    prediction.add_argument("report", type=Path)
    prediction.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export(args.round, args.candidate, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    result = prediction_review(args.report) if args.command == "prediction" else review(args.round, args.candidate)
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
