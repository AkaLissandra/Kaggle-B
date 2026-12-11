"""Run or resume the complete paired comparison against round 016."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

from research_lab import kaggle, project, rounds, simulator
from research_lab.scenarios import load_scenarios
from research_lab.scoring import compare_results, cross_check_scorer
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest, object_digest, read_json

COMPLETE_STEPS = 8640
PRIOR_ROUND = "round-016-cloud-empty-morning-heat"


def action_check(result):
    if (result["total_steps"] != COMPLETE_STEPS
            or result["action_steps_checked"] != COMPLETE_STEPS
            or result["action_contract_passed"] is not True
            or result["policy_diagnostics"].get("occupancy_guarded_steps", 0)):
        raise ValueError("Incomplete or invalid full episode")


def measure(case, policy, signature, folder):
    relative_result = Path("results") / policy["name"] / case["building"] / (case["weather"] + ".json")
    output = folder / relative_result
    if output.exists():
        previous = read_json(output)
        if previous["signature"] == signature:
            action_check(previous["result"])
            return previous["result"]
    previous_branch = FOLDER / relative_result
    if folder != FOLDER and policy["name"] == "baseline" and previous_branch.exists():
        previous = read_json(previous_branch)
        if previous["signature"] == signature:
            action_check(previous["result"])
            atomic_json(output, previous)
            return previous["result"]
    path = ROOT / policy["path"]
    if file_digest(path) != policy["sha256"]:
        raise ValueError("Policy hash differs from the frozen bytes")
    result = simulator.run_scenario(STARTER, ROOT / case["directory"], path, policy["class"], COMPLETE_STEPS)
    action_check(result)
    if file_digest(path) != policy["sha256"] or rounds._input_hash(case) != case["input_sha256"]:
        raise ValueError("Inputs changed while the episode was running")
    atomic_json(output, {"signature": signature, "result": result})
    return result


def compatible_previous(cases, baseline, provenance):
    manifest = rounds.load_round(PRIOR_ROUND)
    source = manifest["policies"]["empty-morning-heat"]
    stage = manifest["stages"]["development"]
    if (source["sha256"] != baseline["sha256"]
            or stage["environment"] != provenance["environment"]
            or manifest["simulator_sha256"] != provenance["simulator_sha256"]
            or manifest["adapter_sha256"] != provenance["adapter_sha256"]):
        return {}
    rounds._check_runtime_inputs(manifest, stage)
    historic = rounds.collect(manifest, "development", ["empty-morning-heat"])["empty-morning-heat"]
    original = {case["id"]: (case["input_sha256"], case["seed"]) for case in stage["scenarios"]}
    matched = {case["id"]: historic[case["id"]] for case in cases
               if original.get(case["id"]) == (case["input_sha256"], case["seed"])}
    for result in matched.values():
        action_check(result)
    return matched


def main(folder=FOLDER):
    config = read_json(folder / "design.json")
    selected = read_json(folder / "screen.json")["chosen"]
    if selected is None:
        raise SystemExit("The held-out screen did not nominate a full-episode candidate.")
    baseline = {"name": "baseline", **config["baseline"]}
    candidate_source = folder / "heating_lookahead.py"
    candidate = {"name": "candidate", "path": candidate_source.relative_to(ROOT).as_posix(),
                 "class": "HeatingLookaheadPolicy", "sha256": file_digest(candidate_source)}
    cases = [rounds._scenario_record(case) for case in load_scenarios(
        STARTER, "evaluation", {"splits": {"evaluation": config["development"]}})]
    checks = project.doctor()
    if not checks["ready"]:
        raise ValueError("Expected the pinned CPython environment")
    provenance = {
        "environment": checks["environment"], "simulator_sha256": project.simulator_fingerprint(),
        "adapter_sha256": project.text_digest(Path(simulator.__file__)),
    }
    measured = {"baseline": compatible_previous(cases, baseline, provenance), "candidate": {}}
    reused = sorted(measured["baseline"])
    print("Reused baseline scenarios:", *reused, flush=True)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        pending = {}
        for case in cases:
            for policy in (baseline, candidate):
                name = policy["name"]
                if case["id"] in measured[name]:
                    continue
                signature = object_digest({**provenance, "input": case["input_sha256"], "seed": case["seed"],
                                           "steps": COMPLETE_STEPS, "policy": policy})
                pending[pool.submit(measure, case, policy, signature, folder)] = name, case["id"]
        for job in as_completed(pending):
            name, case = pending[job]
            measured[name][case] = job.result()
            print(f"{name} {case}: 8640 steps", flush=True)
    result = compare_results(measured["candidate"], measured["baseline"], cases, COMPLETE_STEPS)
    result["official_scorer_check"] = cross_check_scorer(STARTER, measured["candidate"], result)
    evidence = {"strategy": selected, "provenance": provenance, "candidate": candidate,
                "baseline": baseline, "baseline_reused_from_round_016": reused, "comparison": result}
    if result["delta_absolute"] < 0.0:
        notebook = folder / "heating-lookahead.ipynb"
        evidence["notebook"] = kaggle.export_notebook(project.NOTEBOOK, candidate_source, candidate["class"], notebook)
        assert evidence["notebook"]["policy_sha256"] == candidate["sha256"]
        print(f"Kaggle notebook: {notebook}", flush=True)
    atomic_json(folder / "development.json", evidence)
    print(json.dumps({key: result[key] for key in
                      ("local_proxy", "control_local_proxy", "improvement_relative", "wins", "ties", "losses")}),
          flush=True)


if __name__ == "__main__":
    main()
