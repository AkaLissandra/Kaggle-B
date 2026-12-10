"""Measure the exact Responsive baseline on the registered confirmation subset."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

from research_lab import project, rounds, simulator
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest, object_digest, read_json

CASES = ("building_train_7/fairbanks_7", "building_train_7/atlanta_8", "building_train_7/phoenix_3")


def measure(case, policy, signature):
    output = FOLDER / "confirmation-reference" / f"{case['id']}.json"
    key = object_digest({**signature, "case": case["id"], "input_sha256": case["input_sha256"]})
    if output.exists() and (old := read_json(output))["key"] == key:
        return case["id"], old["result"]["total_reward"]
    source = ROOT / policy["path"]
    assert rounds._input_hash(case) == case["input_sha256"] and file_digest(source) == policy["sha256"]
    result = simulator.run_scenario(STARTER, ROOT / case["directory"], source, policy["class"], project.FULL_STEPS)
    assert result["action_contract_passed"] and result["action_steps_checked"] == project.FULL_STEPS
    assert not result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
    assert rounds._input_hash(case) == case["input_sha256"] and file_digest(source) == policy["sha256"]
    atomic_json(output, {"key": key, "provenance": signature, "case": case["id"],
                         "input_sha256": case["input_sha256"], "result": result})
    return case["id"], result["total_reward"]


def main():
    manifest = rounds.load_round(FOLDER.name)
    assert manifest["confirmation_candidate"] == "improved"
    stage = manifest["stages"]["confirmation"]
    rounds._check_runtime_inputs(manifest, stage)
    policy = manifest["policies"]["responsive"]
    signature = {field: manifest[field] for field in ("simulator_sha256", "adapter_sha256")}
    signature.update(environment=project.environment(), policy_sha256=policy["sha256"], steps=project.FULL_STEPS)
    assert signature["environment"] == stage["environment"]
    cases = {case["id"]: case for case in stage["scenarios"]}
    with ProcessPoolExecutor(max_workers=1) as pool:
        futures = [pool.submit(measure, cases[case_id], policy, signature) for case_id in CASES]
        for future in as_completed(futures):
            print(*future.result(), flush=True)


if __name__ == "__main__":
    main()
