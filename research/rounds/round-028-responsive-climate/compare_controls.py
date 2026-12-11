"""Compare the candidate with both exact newer controls on matched measurements."""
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
    assert stage["status"] == "complete" and stage["steps"] == project.FULL_STEPS
    rounds._check_runtime_inputs(manifest, stage)
    uploaded = read_json(FOLDER / "input-notebook.json")
    assert manifest["policies"]["responsive"]["sha256"] == uploaded["policy_sha256"]
    assert manifest["policies"]["control"]["sha256"] == project.BASELINE_HASH

    names = ("control", "responsive", "climate-reference", "improved")
    measured = rounds.collect(manifest, "development", names)
    comparison = rounds.compare(FOLDER.name, "development")
    for name in names:
        score = comparison["policies"][name]
        assert score["official_scorer_check"]["status"] == "verified"
        assert score["official_scorer_check"]["scenario_count"] == len(stage["scenarios"])
        assert all(not r["policy_diagnostics"].get("occupancy_guarded_steps", 0)
                   for r in measured[name].values())

    all_pairs = {}
    for candidate, baseline in (("responsive", "climate-reference"), ("improved", "responsive"),
                                ("improved", "climate-reference")):
        score = compare_results(measured[candidate], measured[baseline], stage["scenarios"], stage["steps"])
        all_pairs[f"{candidate}_vs_{baseline}"] = score
        print(f"{candidate} vs {baseline}", {k: score[k] for k in (
            "local_proxy", "control_local_proxy", "improvement_relative", "wins", "ties", "losses",
        )})
    atomic_json(FOLDER / "matched-comparisons.json", all_pairs)


if __name__ == "__main__":
    main()
