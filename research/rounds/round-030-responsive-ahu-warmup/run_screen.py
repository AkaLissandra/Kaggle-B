"""Run the preregistered short pairs with the standard rollout adapter."""

from concurrent.futures import ProcessPoolExecutor
import os

from research_lab import project, rounds
from research_lab.simulator import run_scenario
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest, read_json


ROUND = "round-030-responsive-ahu-warmup"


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
    references = {name: manifest["policies"][name] for name in ("responsive", "ahu-warmup")}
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
    deferred_count = 0
    cold_wins = 0
    worst_regression = 0.0
    for scenario in screen["cases"]:
        outcomes = {name: futures[scenario, name].result() for name in references}
        for result in outcomes.values():
            guarded = result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
            if (result["total_steps"] != screen["steps"] or guarded or
                    not result["action_contract_passed"]):
                raise ValueError(f"Incomplete or guarded rollout: {scenario}")
        scores = {name: abs(result["total_reward"] / screen["steps"]) for name, result in outcomes.items()}
        improvement = (scores["responsive"] - scores["ahu-warmup"]) / scores["responsive"]
        deferred = outcomes["ahu-warmup"]["policy_diagnostics"]["deferred_ahu_steps"]
        results[scenario] = {
            "input_sha256": cases[scenario]["input_sha256"], "proxy": scores,
            "improvement_relative": improvement, "deferred_ahu_steps": deferred, "results": outcomes,
        }
        deferred_count += deferred
        if cases[scenario]["weather"].startswith("fairbanks") and improvement >= screen["min_cold_proxy_improvement"]:
            cold_wins += 1
        worst_regression = max(worst_regression, -improvement)

    passed = (deferred_count >= screen["min_deferred_ahu_steps"]
              and cold_wins >= screen["min_cold_wins"]
              and worst_regression <= screen["max_proxy_regression"])
    atomic_json(location / "screen.json", {
        "steps": screen["steps"], "policies": references,
        "simulator_sha256": manifest["simulator_sha256"], "adapter_sha256": manifest["adapter_sha256"],
        "environment": environment, "cases": results, "passed": passed,
        "deferred_ahu_steps": deferred_count, "cold_wins_at_threshold": cold_wins,
        "worst_regression": worst_regression,
    })
    print(f"screen passed={passed} cold wins={cold_wins} deferred AHU-steps={deferred_count}")


if __name__ == "__main__":
    main()
