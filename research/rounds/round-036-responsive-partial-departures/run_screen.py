"""Compare the audited vacancy rule with exact Responsive rollouts."""

from concurrent.futures import ProcessPoolExecutor
import os

from research_lab import project, rounds, simulator
from research_lab.storage import ROOT, STARTER, atomic_json, read_json


ROUND = "round-036-responsive-partial-departures"


def main():
    environment = project.environment()
    os.environ.update(environment["numeric_threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".research-cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".research-cache/xdg"))
    manifest = rounds.load_round(ROUND)
    configuration = rounds._design(manifest)["screen"]
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    audit = read_json(rounds.location(ROUND) / "audit.json")
    if (not audit["passed"] or audit["candidate"] != manifest["policies"]["partial-departures"]
            or audit["steps"] != configuration["steps"] or audit["environment"] != environment
            or audit["simulator_sha256"] != manifest["simulator_sha256"]
            or audit["adapter_sha256"] != manifest["adapter_sha256"]
            or audit["policies"]["responsive"] != manifest["policies"]["responsive"]):
        raise ValueError("Missing passing audit with matching policy, references and environment")
    candidate = manifest["policies"]["partial-departures"]
    steps = configuration["steps"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {}
        for case in stage["scenarios"]:
            ident = case["id"]
            older = audit["cases"][ident]
            if (case["input_sha256"] != older["input_sha256"] or older["action_steps_checked"] != steps
                    or older["reference_actions_identical"] is not True):
                raise ValueError(f"Reference inputs differ: {ident}")
            jobs[ident] = pool.submit(simulator.run_scenario, STARTER, ROOT / case["directory"],
                                      ROOT / candidate["path"], candidate["class"], steps)
        measured = {case: job.result() for case, job in jobs.items()}

    results = {}
    for case, result in measured.items():
        if (result["action_steps_checked"] != steps or not result["action_contract_passed"]
                or result["policy_diagnostics"].get("occupancy_guarded_steps")):
            raise ValueError(f"Invalid or guarded rollout: {case}")
        reference = abs(audit["cases"][case]["total_reward"]) / steps
        proxy = abs(result["total_reward"]) / steps
        results[case] = {
            "control_proxy": reference, "candidate_proxy": proxy,
            "improvement_relative": (reference - proxy) / reference, "result": result,
        }
    control = sum(row["control_proxy"] for row in results.values()) / len(results)
    proxy = sum(row["candidate_proxy"] for row in results.values()) / len(results)
    improvement = (control - proxy) / control
    wins = sum(row["improvement_relative"] > 0 for row in results.values())
    worst = max(0.0, -min(row["improvement_relative"] for row in results.values()))
    passed = (improvement >= configuration["min_mean_improvement"] and wins >= configuration["min_wins"]
              and worst <= configuration["max_proxy_regression"])
    atomic_json(rounds.location(ROUND) / "screen.json", {
        "candidate": candidate, "steps": steps, "environment": environment,
        "cases": results, "control_proxy": control, "candidate_proxy": proxy,
        "passed": passed, "improvement_relative": improvement, "wins": wins, "worst_regression": worst,
    })
    print(f"screen passed={passed} improvement={improvement:.5%} wins={wins}")


if __name__ == "__main__":
    main()
