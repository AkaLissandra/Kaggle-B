"""Measure the vacant-morning setback and package a verified B0 improvement."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from datetime import timedelta
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

FILE = Path(__file__).resolve()
sys.path.insert(0, str(FILE.parents[3]))
sys.path.insert(0, str(FILE.parent.parent / "round-015-cloud-morning-heat"))

# The round-015 helpers verify exact simulator and RNG snapshot replays.
from experiment import advance, compare_window, local_time, rollout, snapshot_rollout

from research_lab import kaggle, project, rounds, simulator
from research_lab.scoring import compare_results
from research_lab.storage import CACHE, ROOT, STARTER, atomic_json, file_digest, object_digest, read_json


ROUND = "round-016-cloud-empty-morning-heat"
FOLDER = FILE.parent
CANDIDATE = "empty-morning-heat"
REFERENCE = "v1-reference"
SUPPORT = FILE.parent.parent / "round-015-cloud-morning-heat" / "experiment.py"


def collect_windows(case, policies, settings, provenance):
    import matplotlib

    cache = CACHE / ROUND / (case["id"].replace("/", "-") + ".json")
    signature = {"input_sha256": case["input_sha256"], **provenance, "settings": settings}
    if cache.exists():
        saved = read_json(cache)
        if saved["signature"] == signature:
            return saved

    start = perf_counter()
    matplotlib.use("Agg")
    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate

        directory = ROOT / case["directory"]
        env = evaluate.load_hybrid_environment(directory / "config.gin")
        env.metrics_path = None
        try:
            classes = {name: simulator._load_policy(ROOT / spec["path"], spec["class"])
                       for name, spec in policies.items()}
            policy = classes[REFERENCE](evaluate.create_building_meta_data(env, directory), env.action_spec())
            hvac = env.building.simulator._hvac
            rooms = [tuple(hvac.get_zones_for_vav(zone)) for zone in policy.zones]
            if any(len(room) != 1 for room in rooms) or len(set(rooms)) != len(rooms):
                raise ValueError("Expected the shipped one-to-one VAV-to-room mapping")
            zone_ids = [room[0] for room in rooms]

            observation, _ = env.reset()
            day_start = local_time(env).normalize() + timedelta(hours=policy.day_start)
            window_settings = settings["windows"][case["id"]]
            origins = sorted((offset, kind) for kind, days in window_settings.items() for offset in days)
            steps = settings["steps_per_branch"]
            results = []
            for offset, kind in origins:
                stamp = day_start + timedelta(days=offset, minutes=settings["minutes_from_comfort_start"])
                while local_time(env) < stamp:
                    observation, _, _ = advance(env, policy, observation)
                if local_time(env) != stamp:
                    raise ValueError(f"Cannot land on registered window {stamp}")
                v1_clone = snapshot_rollout(env, policy, observation, classes[REFERENCE], zone_ids, steps)
                improved = snapshot_rollout(env, policy, observation, classes[CANDIDATE], zone_ids, steps)
                observation, reference = rollout(env, policy, observation, zone_ids, steps)
                if reference != v1_clone:
                    raise ValueError(f"V1 snapshot replay differs from the reference at {stamp}")
                delta = compare_window(reference, improved)
                results.append({
                    "start": stamp.isoformat(), "kind": kind.removesuffix("_day_offsets"),
                    "steps": steps, "v1_reward": reference["reward"],
                    "v1_identical_replay_sha256": reference["trace_sha256"],
                    "relative_reward_improvement": delta["reward_gain"] / max(abs(reference["reward"]), 1e-12),
                    **delta,
                })
                print(f"{case['id']} {stamp}: {results[-1]['relative_reward_improvement']:+.4%}, "
                      f"{delta['relief_zone_steps']} zone-steps adjusted", flush=True)
        finally:
            env.close()
    record = {"scenario": case["id"], "signature": signature, "windows": results,
              "runtime_seconds": perf_counter() - start}
    atomic_json(cache, record)
    return record


def screen(manifest, design):
    policies = design["candidates"]
    reference = policies[REFERENCE]
    source = ROOT / reference["path"]
    extension = (FOLDER / "policy_extension.py").read_bytes()
    if file_digest(source) != reference["sha256"] or (
        ROOT / policies[CANDIDATE]["path"]
    ).read_bytes() != source.read_bytes() + b"\n\n" + extension:
        raise ValueError("Candidate does not extend the registered V1 source")
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    settings = design["snapshot_screen"]
    provenance = {
        "policies": {name: file_digest(ROOT / spec["path"]) for name, spec in policies.items()},
        "harness_sha256": file_digest(FILE),
        "snapshot_support_sha256": file_digest(SUPPORT),
        "adapter_sha256": manifest["adapter_sha256"],
        "simulator_sha256": manifest["simulator_sha256"],
        "environment_sha256": object_digest(project.environment()),
    }
    with ProcessPoolExecutor(max_workers=design["run_budget"]["workers"]) as pool:
        jobs = [pool.submit(collect_windows, case, policies, settings, provenance) for case in stage["scenarios"]]
        measured = {}
        for job in as_completed(jobs):
            result = job.result()
            measured[result["scenario"]] = result
    rows = [row for case in measured.values() for row in case["windows"]]
    vacant = [row for row in rows if row["kind"] == "vacant"]
    ordinary = [row for row in rows if row["kind"] == "ordinary"]
    vacant_pass = (
        max(row["relative_reward_improvement"] for row in vacant)
        >= settings["minimum_relative_improvement_on_one_vacant_window"]
        and min(row["relative_reward_improvement"] for row in vacant)
        >= -settings["maximum_relative_regression_on_vacant_window"]
    )
    ordinary_pass = all(
        row["relative_reward_improvement"] >= -settings["maximum_relative_regression_on_ordinary_window"]
        and row["reward_component_delta"]["normalized_productivity_regret"]
        >= -settings["maximum_productivity_regret_on_ordinary_window"]
        for row in ordinary
    )
    result = {"settings": settings, "provenance": provenance, "cases": measured,
              "vacant_pass": vacant_pass, "ordinary_pass": ordinary_pass,
              "passed": vacant_pass and ordinary_pass}
    atomic_json(FOLDER / "snapshot-screen.json", result)
    print(json.dumps({key: result[key] for key in ("vacant_pass", "ordinary_pass", "passed")}), flush=True)


def compare_and_export(manifest, include_v1):
    names = ("control", CANDIDATE, REFERENCE) if include_v1 else ("control", CANDIDATE)
    results = rounds.collect(manifest, "development", names)
    if any(result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
           for measurements in results.values() for result in measurements.values()):
        raise ValueError("Development comparison includes fallback actions")
    scores = rounds.compare(ROUND, "development", CANDIDATE)
    comparison = {"against_b0": scores["policies"][CANDIDATE],
                  "steps": scores["steps"], "scenario_count": scores["scenario_count"],
                  "policy": manifest["policies"][CANDIDATE]}
    if include_v1:
        scenarios = manifest["stages"]["development"]["scenarios"]
        comparison["against_v1"] = compare_results(results[CANDIDATE], results[REFERENCE], scenarios)

    if comparison["against_b0"]["delta_absolute"] < 0:
        frozen = manifest["policies"][CANDIDATE]
        source = ROOT / frozen["path"]
        if file_digest(source) != frozen["sha256"]:
            raise ValueError("Source differs from the measured policy")
        notebook = FOLDER / "exports" / f"{CANDIDATE}.ipynb"
        kaggle.export_notebook(project.NOTEBOOK, source, frozen["class"], notebook)
        comparison["notebook"] = kaggle.validate_export(notebook, expected_policy_sha256=frozen["sha256"])
        print(f"Kaggle notebook: {notebook}", flush=True)

    atomic_json(FOLDER / "development-comparison.json", comparison)
    fields = ("local_proxy", "control_local_proxy", "improvement_relative", "wins", "ties", "losses")
    print(json.dumps({name: {key: comparison[name][key] for key in fields}
                      for name in ("against_b0", "against_v1") if name in comparison}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "compare-b0", "compare-both"))
    args = parser.parse_args()
    manifest = rounds.load_round(ROUND)
    if args.mode == "screen":
        screen(manifest, rounds._design(manifest))
    else:
        compare_and_export(manifest, include_v1=args.mode == "compare-both")
