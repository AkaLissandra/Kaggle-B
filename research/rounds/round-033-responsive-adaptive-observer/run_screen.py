"""Run the registered adaptive observer screen, reusing matching Responsive rollouts."""

from concurrent.futures import ProcessPoolExecutor
import os

from research_lab import project, rounds
from research_lab.simulator import run_scenario
from research_lab.storage import ROOT, STARTER, atomic_json, read_json


ROUND = "round-033-responsive-adaptive-observer"
REFERENCE_ROUND = "round-031-responsive-pressure-reset"


def main():
    environment = project.environment()
    os.environ.update(environment["numeric_threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".research-cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".research-cache/xdg"))

    manifest = rounds.load_round(ROUND)
    screen = rounds._design(manifest)["screen"]
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    cases = {case["id"]: case for case in stage["scenarios"]}
    reference = read_json(rounds.location(REFERENCE_ROUND) / "screen.json")
    for field in ("simulator_sha256", "adapter_sha256"):
        if reference[field] != manifest[field]:
            raise ValueError(f"Reference {field} changed")
    if (reference["environment"] != environment or reference["steps"] != screen["steps"]
            or reference["policies"]["responsive"] != manifest["policies"]["responsive"]):
        raise ValueError("Reference environment, horizon or policy changed")
    for case in screen["cases"]:
        if reference["cases"][case]["input_sha256"] != cases[case]["input_sha256"]:
            raise ValueError(f"Reference input changed: {case}")

    candidate = manifest["policies"]["adaptive-observer"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {
            case: pool.submit(run_scenario, STARTER, ROOT / cases[case]["directory"],
                              ROOT / candidate["path"], candidate["class"], screen["steps"])
            for case in screen["cases"]
        }

    results = {}
    for case in screen["cases"]:
        baseline = reference["cases"][case]["results"]["responsive"]
        variant = futures[case].result()
        for result in (baseline, variant):
            guarded = result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
            if (result["total_steps"] != screen["steps"] or guarded or
                    not result["action_contract_passed"] or
                    result["action_steps_checked"] != screen["steps"]):
                raise ValueError(f"Incomplete or guarded rollout: {case}")
        control_proxy = abs(baseline["total_reward"] / screen["steps"])
        candidate_proxy = abs(variant["total_reward"] / screen["steps"])
        diagnostics = variant["policy_diagnostics"]
        count = diagnostics["bridge_checked"]
        if not count or diagnostics["bridge_base_abs_error"] <= 0:
            raise ValueError(f"No matched temperature forecast errors: {case}")
        base_mae = diagnostics["bridge_base_abs_error"] / count
        corrected_mae = diagnostics["bridge_corrected_abs_error"] / count
        results[case] = {
            "input_sha256": cases[case]["input_sha256"], "control_proxy": control_proxy,
            "candidate_proxy": candidate_proxy,
            "improvement_relative": (control_proxy - candidate_proxy) / control_proxy,
            "base_mae_k": base_mae, "corrected_mae_k": corrected_mae,
            "forecast_improvement_relative": (base_mae - corrected_mae) / base_mae,
            "results": {"responsive": baseline, "adaptive-observer": variant},
        }

    count = len(results)
    control_proxy = sum(result["control_proxy"] for result in results.values()) / count
    candidate_proxy = sum(result["candidate_proxy"] for result in results.values()) / count
    improvement = (control_proxy - candidate_proxy) / control_proxy
    wins = sum(result["improvement_relative"] > 0 for result in results.values())
    forecast_wins = sum(result["forecast_improvement_relative"] >= screen["min_forecast_improvement"]
                        for result in results.values())
    worst_regression = max(0.0, -min(result["improvement_relative"] for result in results.values()))
    passed = (forecast_wins >= screen["min_forecast_wins"] and improvement >= screen["min_mean_improvement"]
              and wins >= screen["min_wins"] and worst_regression <= screen["max_proxy_regression"])
    atomic_json(rounds.location(ROUND) / "screen.json", {
        "reference_round": REFERENCE_ROUND, "steps": screen["steps"], "environment": environment,
        "simulator_sha256": manifest["simulator_sha256"], "adapter_sha256": manifest["adapter_sha256"],
        "policies": {"responsive": manifest["policies"]["responsive"], "adaptive-observer": candidate},
        "cases": results, "passed": passed, "wins": wins, "forecast_wins": forecast_wins,
        "control_proxy": control_proxy, "candidate_proxy": candidate_proxy,
        "improvement_relative": improvement, "worst_regression": worst_regression,
    })
    print(f"screen passed={passed} improvement={improvement:.5%} wins={wins} forecast_wins={forecast_wins}")


if __name__ == "__main__":
    main()
