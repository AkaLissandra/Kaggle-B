"""Evaluate the frozen MPC candidate against the submitted V1 on matched episodes."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

from research_lab import project, rounds
from research_lab.scoring import compare_results
from research_lab.storage import atomic_json, read_json


def main():
    manifest = rounds.load_round(FOLDER.name)
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    measured = rounds.collect(manifest, "development", ["mpc", "v1", "control"])
    reference = read_json(FOLDER.parent / "round-009-flow-matched-dispatch" / "public-score.json")
    assert manifest["policies"]["v1"]["sha256"] == reference["policy_sha256"]
    assert manifest["policies"]["control"]["sha256"] == project.BASELINE_HASH
    checks = rounds.compare(FOLDER.name, "development")["policies"]
    for name, score in checks.items():
        assert score["official_scorer_check"]["status"] == "verified"
        assert score["official_scorer_check"]["scenario_count"] == len(stage["scenarios"])
        assert all(r["policy_diagnostics"].get("occupancy_guarded_steps", 0) == 0
                   for r in measured[name].values())
    score = compare_results(measured["mpc"], measured["v1"], stage["scenarios"], stage["steps"])
    atomic_json(FOLDER / "v1-comparison.json", score)
    for reference_name, comparison in [("B0", checks["mpc"]), ("V1", score)]:
        print(reference_name, {key: comparison[key] for key in
              ("control_local_proxy", "local_proxy", "improvement_relative", "wins", "ties", "losses")})


if __name__ == "__main__":
    main()
