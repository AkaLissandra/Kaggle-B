"""Run the preregistered short pairs with the standard rollout adapter."""

from concurrent.futures import ProcessPoolExecutor
import os

from research_lab import project, rounds
from research_lab.simulator import run_scenario
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest, read_json


ROUND = "round-031-responsive-pressure-reset"


def main():
    environment = project.environment()
    os.environ.update(environment["numeric_threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".research-cache/matplotlib"))
    location = rounds.location(ROUND)
    manifest = rounds.load_round(ROUND)
    design = read_json(location / "design.json")
    screen = design["screen"]
    cases = {case["id"]: case for case in manifest["stages"]["development"]["scenarios"]}
    references = {name: manifest["policies"][name] for name in ("responsive", "pressure-reset")}
    for name, reference in references.items():
        if file_digest(ROOT / reference["path"]) != reference["sha256"]:
            raise ValueError(f"Policy changed after smoke: {name}")
    rounds._check_runtime_inputs(manifest, manifest["stages"]["development"])

    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = {
            (scenario, name): pool.submit(
                run_scenario, STARTER, ROOT / cases[scenario]["directory"],
                ROOT / reference["path"], reference["class"], screen["steps"]
            )
            for scenario in screen["cases"]
            for name, reference in references.items()
        }

    results = {}
    resets = 0
    wins = 0
    worst_regression = 0.0
    for scenario in screen["cases"]:
        outcomes = {name: futures[scenario, name].result() for name in references}
        for result in outcomes.values():
            guarded = result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
            if (result["total_steps"] != screen["steps"] or guarded or
                    not result["action_contract_passed"]):
                raise ValueError(f"Incomplete or guarded rollout: {scenario}")
        scores = {name: abs(result["total_reward"] / screen["steps"]) for name, result in outcomes.items()}
        improvement = (scores["responsive"] - scores["pressure-reset"]) / scores["responsive"]
        diagnostics = outcomes["pressure-reset"]["policy_diagnostics"]
        results[scenario] = {
            "input_sha256": cases[scenario]["input_sha256"], "proxy": scores,
            "improvement_relative": improvement,
            "static_pressure_resets": diagnostics["static_pressure_resets"],
            "fan_savings_estimated_wh": diagnostics["fan_savings_estimated_wh"],
            "results": outcomes,
        }
        resets += diagnostics["static_pressure_resets"]
        wins += int(improvement >= screen["min_proxy_improvement"])
        worst_regression = max(worst_regression, -improvement)

    passed = (resets >= screen["min_reset_steps"]
              and wins >= screen["min_wins"]
              and worst_regression <= screen["max_proxy_regression"])
    atomic_json(location / "screen.json", {
        "steps": screen["steps"], "policies": references,
        "simulator_sha256": manifest["simulator_sha256"], "adapter_sha256": manifest["adapter_sha256"],
        "environment": environment, "cases": results, "passed": passed,
        "static_pressure_resets": resets, "wins_at_threshold": wins,
        "worst_regression": worst_regression,
    })
    print(f"screen passed={passed} wins={wins} static pressure resets={resets}")


if __name__ == "__main__":
    main()
