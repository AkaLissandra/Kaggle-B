"""Reproduce the registered cooling screen on the V1 trajectory."""

from concurrent.futures import ProcessPoolExecutor
from math import isfinite
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research_lab import project, rounds, simulator
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest, read_json


ROUND = "round-012-joint-cooling"
CANDIDATE = "joint-cooling"
PREFIX = "joint_cooling_"
PATH = rounds.location(ROUND)


def modeled_values(result):
    metrics = {key.removeprefix(PREFIX): value for key, value in result["policy_diagnostics"].items()
               if key.startswith(PREFIX)}
    if not metrics or not all(isfinite(value) for value in metrics.values()):
        raise ValueError("Modeled cooling diagnostics are missing or non-finite")
    return metrics


def check_action_contract(result, steps):
    if (result["total_steps"] != steps or result["action_steps_checked"] != steps
            or not result["action_contract_passed"] or result.get("truncated")
            or not isfinite(result["total_reward"])
            or result["policy_diagnostics"].get("occupancy_guarded_steps", 0)):
        raise ValueError("Incomplete rollout, invalid action or reward, or policy fallback")


def shadow_case(source, class_name, reference, scenario, steps):
    base = simulator._load_policy(source, class_name)

    class ShadowPolicy(base):
        APPLY_REFINEMENT = False

    with patch.object(simulator, "_load_policy", return_value=ShadowPolicy):
        result = simulator.run_scenario(STARTER, ROOT / scenario["directory"], source, class_name, steps)
    check_action_contract(result, steps)
    modeled = modeled_values(result)
    baseline = modeled["baseline_cost_w_samples"]
    return {
        "input_sha256": scenario["input_sha256"],
        "seed": scenario["seed"],
        "steps": steps,
        "v1_sha256": reference["sha256"],
        "modeled": modeled,
        "relative_modeled_savings": -modeled["cost_delta_w_samples"] / baseline if baseline else 0.0,
        "action_steps_checked": result["action_steps_checked"],
        "fallback_steps": result["policy_diagnostics"].get("occupancy_guarded_steps", 0),
        "total_reward": result["total_reward"],
        "runtime_seconds": result["runtime_seconds"],
    }


def screen(current, design):
    reference = design["development_reference"]
    previous = rounds.load_round(reference["round"])
    policy = previous["policies"][reference["candidate"]]
    source = ROOT / design["candidates"][CANDIDATE]["path"]
    original = ROOT / policy["path"]
    if file_digest(original) != reference["sha256"] or not source.read_bytes().startswith(original.read_bytes()):
        raise ValueError("Shadow policy does not extend the registered V1 bytes")
    stage = current["stages"]["development"]
    rules = design["shadow_screen"]
    rounds._check_runtime_inputs(current, stage)
    if project.doctor()["environment"] != previous["stages"][reference["stage"]]["environment"]:
        raise ValueError("Shadow environment differs from the V1 reference")
    cases = {case["id"]: case for case in stage["scenarios"]}
    with ProcessPoolExecutor(max_workers=len(rules["scenarios"])) as pool:
        pending = {
            case: pool.submit(shadow_case, source, design["candidates"][CANDIDATE]["class"], reference,
                              cases[case], rules["steps"])
            for case in rules["scenarios"]
        }
        measured = {case: job.result() for case, job in pending.items()}
    passing = [case for case, row in measured.items()
               if row["modeled"]["selected"] >= rules["min_selected_per_scenario"]
               and row["relative_modeled_savings"] >= rules["min_relative_modeled_savings_per_scenario"]]
    record = {"rules": rules, "policy_sha256": file_digest(source), "results": measured,
              "passing_scenarios": passing, "passed": len(passing) >= rules["min_passing_scenarios"],
              "simulator_sha256": current["simulator_sha256"], "adapter_sha256": current["adapter_sha256"]}
    atomic_json(PATH / "shadow-screen.json", record)
    print(f"Shadow screen passed: {record['passed']} ({len(passing)}/{len(measured)} scenarios)")


if __name__ == "__main__":
    manifest = rounds.load_round(ROUND)
    design = read_json(PATH / "design.json")
    if sys.argv[1:] != ["screen"]:
        raise SystemExit("Expected screen")
    screen(manifest, design)
