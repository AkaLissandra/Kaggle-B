"""Screen morning heating from exact simulator snapshots and finish the registered round."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path
import random
import sys
from time import perf_counter
from unittest.mock import patch

from numba import _helperlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research_lab import kaggle, project, rounds, simulator
from research_lab.scoring import compare_results
from research_lab.storage import CACHE, ROOT, STARTER, atomic_json, file_digest, object_digest, read_json


ROUND = "round-015-cloud-morning-heat"
FOLDER = rounds.location(ROUND)
CANDIDATES = ("heat-buffer", "heat-redistribution")
REFERENCE = "v1-reference"


def local_time(env):
    stamp = env.current_simulation_timestamp
    return stamp.tz_convert(env.time_zone) if stamp.tz is not None else stamp


def advance(env, policy, observation):
    action = policy.get_action(observation)
    simulator.validate_action(action, env.action_spec(), env.step_count)
    observation, reward, terminated, truncated, _ = env.step(action)
    if not isfinite(reward) or terminated or truncated or policy.stats.get("guarded_steps"):
        raise ValueError("Snapshot window encountered an invalid reward, early stop, or fallback action")
    return observation, float(reward), action


def rollout(env, policy, observation, zone_ids, steps):
    trace = sha256(observation.tobytes())
    shortfall = np.zeros(len(zone_ids))
    shifted = np.zeros(len(zone_ids), dtype=bool)
    totals = dict.fromkeys(simulator.REWARD_COMPONENTS, 0.0)
    total_reward = 0.0
    original_reward = env.get_reward_info_and_response
    reward_info = response = None

    def capture():
        nonlocal reward_info, response
        reward_info, response = original_reward()
        return reward_info, response

    with patch.object(env, "get_reward_info_and_response", capture):
        for _ in range(steps):
            reward_info = response = None
            observation, reward, action = advance(env, policy, observation)
            if response is None or reward != response.agent_reward_value:
                raise ValueError("Missing scoring response for the transition")
            trace.update(observation.tobytes())
            trace.update(action["continuous_action"].tobytes())
            trace.update(action["discrete_action"].tobytes())
            trace.update(reward.hex().encode("ascii"))
            total_reward += reward
            for key in totals:
                value = float(getattr(response, key))
                if not isfinite(value):
                    raise ValueError(f"Invalid reward component {key}")
                totals[key] += value
            adjustments = getattr(policy, "morning_adjusted", None)
            if adjustments is not None:
                shifted |= adjustments
            for index, zone in enumerate(zone_ids):
                row = reward_info.zone_reward_infos.get(zone)
                if row is None:
                    raise ValueError(f"Missing zone reward for {zone}")
                shortfall[index] += row.average_occupancy * max(
                    0.0, row.heating_setpoint_temperature - row.zone_air_temperature,
                    row.zone_air_temperature - row.cooling_setpoint_temperature,
                )

    return observation, {
        "reward": total_reward,
        "components": totals,
        "trace_sha256": trace.hexdigest(),
        "adjusted_zone_indices": np.flatnonzero(shifted).tolist(),
        "zone_occupied_deviation_k_steps": shortfall.tolist(),
        "relief_zone_steps": policy.stats.get("morning_relief_zone_steps", 0),
        "boost_zone_steps": policy.stats.get("morning_boost_zone_steps", 0),
    }


def snapshot_rollout(env, policy, observation, policy_type, zone_ids, steps):
    # Share only the read-only SuperLU factorization. Its solve calls return
    # independent arrays. The simulator's temperatures and solver caches are copied.
    factorization = env.building.simulator._solver._factorization
    copy_env, copy_policy = deepcopy((env, policy), {id(factorization): factorization})
    copy_policy.__class__ = policy_type
    # Occupancy RNG belongs to the copied environment. Convection uses the
    # process-local Numba RNG, so capture and restore it around each branch.
    numba_rng = _helperlib.rnd_get_np_state_ptr()
    numba_state = _helperlib.rnd_get_state(numba_rng)
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        _, result = rollout(copy_env, copy_policy, observation.copy(), zone_ids, steps)
        return result
    finally:
        copy_env.close()
        _helperlib.rnd_set_state(numba_rng, numba_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def morning_windows(start, hour, settings):
    first = start.normalize() + timedelta(hours=hour)
    while first.weekday() >= 5 or first + timedelta(
        minutes=min(settings["offset_minutes_from_comfort_start"])
    ) < start:
        first += timedelta(days=1)
    dates = [first]
    while len(dates) <= max(settings["weekday_offsets"]):
        following = dates[-1] + timedelta(days=1)
        while following.weekday() >= 5:
            following += timedelta(days=1)
        dates.append(following)
    return [
        dates[index] + timedelta(minutes=offset)
        for index in settings["weekday_offsets"]
        for offset in settings["offset_minutes_from_comfort_start"]
    ]


def compare_window(reference, candidate):
    delta = np.subtract(candidate["zone_occupied_deviation_k_steps"], reference["zone_occupied_deviation_k_steps"])
    adjusted = np.zeros(len(delta), dtype=bool)
    adjusted[candidate["adjusted_zone_indices"]] = True
    return {
        "reward": candidate["reward"],
        "reward_gain": candidate["reward"] - reference["reward"],
        "reward_component_delta": {
            key: candidate["components"][key] - reference["components"][key]
            for key in simulator.REWARD_COMPONENTS
        },
        "occupied_deviation_delta_adjusted_zones": float(delta[adjusted].sum()),
        "occupied_deviation_delta_other_zones": float(delta[~adjusted].sum()),
        "zones_adjusted": int(adjusted.sum()),
        "relief_zone_steps": candidate["relief_zone_steps"],
        "boost_zone_steps": candidate["boost_zone_steps"],
        "trace_sha256": candidate["trace_sha256"],
    }


def screen_case(case, policies, settings, provenance):
    import matplotlib

    cache = CACHE / ROUND / "screens" / (case["id"].replace("/", "-") + ".json")
    signature = {"input_sha256": case["input_sha256"], **provenance, "settings": settings}
    if cache.exists():
        saved = read_json(cache)
        if saved["signature"] == signature:
            return saved

    start_time = perf_counter()
    matplotlib.use("Agg")
    types = {
        name: simulator._load_policy(ROOT / definition["path"], definition["class"])
        for name, definition in policies.items()
    }
    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate

        directory = ROOT / case["directory"]
        env = evaluate.load_hybrid_environment(directory / "config.gin")
        env.metrics_path = None
        try:
            metadata = evaluate.create_building_meta_data(env, directory)
            policy = types[REFERENCE](metadata, env.action_spec())
            hvac = env.building.simulator._hvac
            rooms = [tuple(hvac.get_zones_for_vav(zone)) for zone in policy.zones]
            if any(len(room) != 1 for room in rooms) or len(set(rooms)) != len(rooms):
                raise ValueError("Expected the shipped one-to-one VAV-to-room mapping")
            zone_ids = [room[0] for room in rooms]
            observation, _ = env.reset()
            window_times = morning_windows(local_time(env), policy.day_start, settings)
            rows = []
            for stamp in window_times:
                while local_time(env) < stamp:
                    observation, _, _ = advance(env, policy, observation)
                if local_time(env) != stamp:
                    raise ValueError(f"Cannot land on registered snapshot {stamp}")
                steps = settings["steps_per_branch"]
                branches = {
                    name: snapshot_rollout(env, policy, observation, policy_type, zone_ids, steps)
                    for name, policy_type in types.items()
                }
                observation, reference = rollout(env, policy, observation, zone_ids, steps)
                if branches[REFERENCE] != reference:
                    raise ValueError(f"V1 snapshot branch failed identical replay at {stamp}")
                rows.append({
                    "start": stamp.isoformat(),
                    "max_steps": steps,
                    "v1_reward": reference["reward"],
                    "v1_reward_components": reference["components"],
                    "v1_identical_replay_sha256": reference["trace_sha256"],
                    "candidates": {name: compare_window(reference, branches[name]) for name in CANDIDATES},
                })
        finally:
            env.close()
    result = {"scenario": case["id"], "signature": signature, "windows": rows,
              "runtime_seconds": perf_counter() - start_time}
    atomic_json(cache, result)
    return result


def screen(manifest, design):
    settings = design["snapshot_screen"]
    policies = design["candidates"]
    reference = policies[REFERENCE]
    source = ROOT / reference["path"]
    extension = (FOLDER / "policy_extension.py").read_bytes()
    if file_digest(source) != reference["sha256"] or (
        ROOT / policies[CANDIDATES[0]]["path"]
    ).read_bytes() != source.read_bytes() + b"\n\n" + extension:
        raise ValueError("Candidate must extend the exact registered V1 source")
    rounds._check_runtime_inputs(manifest, manifest["stages"]["development"])
    provenance = {
        "policies": {name: file_digest(ROOT / policy["path"]) for name, policy in policies.items()},
        "harness_sha256": file_digest(Path(__file__).resolve()),
        "simulator_sha256": manifest["simulator_sha256"],
        "adapter_sha256": manifest["adapter_sha256"],
        "environment_sha256": object_digest(project.environment()),
    }
    measured = {}
    with ProcessPoolExecutor(max_workers=design["run_budget"]["workers"]) as pool:
        jobs = [
            pool.submit(screen_case, case, policies, settings, provenance)
            for case in manifest["stages"]["development"]["scenarios"]
        ]
        for job in as_completed(jobs):
            case = job.result()
            measured[case["scenario"]] = case
            print(f"{case['scenario']}: {len(case['windows'])} paired windows complete", flush=True)

    totals = {}
    for name in CANDIDATES:
        cases = {}
        for scenario, info in measured.items():
            windows = info["windows"]
            reference_reward = sum(row["v1_reward"] for row in windows)
            gain = sum(row["candidates"][name]["reward_gain"] for row in windows)
            cases[scenario] = {
                "v1_reward": reference_reward,
                "reward_gain": gain,
                "relative_reward_improvement": gain / abs(reference_reward) if reference_reward else 0.0,
                "relief_zone_steps": sum(row["candidates"][name]["relief_zone_steps"] for row in windows),
                "boost_zone_steps": sum(row["candidates"][name]["boost_zone_steps"] for row in windows),
            }
        improvements = [case["relative_reward_improvement"] for case in cases.values()]
        passing_cases = sum(value >= settings["minimum_relative_reward_improvement_per_case"]
                            for value in improvements)
        totals[name] = {
            "cases": cases,
            "cases_passing": passing_cases,
            "passed": passing_cases >= settings["minimum_improved_cases"]
            and min(improvements) >= -settings["maximum_relative_reward_regression_per_case"]
            and sum(case["reward_gain"] for case in cases.values()) > 0,
        }
    result = {"settings": settings, "provenance": provenance, "cases": measured, "summary": totals}
    atomic_json(FOLDER / "snapshot-screen.json", result)
    print(json.dumps(totals, indent=2), flush=True)


def development_comparison(candidate, manifest):
    scenarios = manifest["stages"]["development"]["scenarios"]
    names = ("control", REFERENCE, candidate)
    measurements = rounds.collect(manifest, "development", names)
    if any(result["policy_diagnostics"].get("occupancy_guarded_steps", 0)
           for results in measurements.values() for result in results.values()):
        raise ValueError("The paired development result includes fallback actions")
    b0 = rounds.compare(ROUND, "development", candidate)["policies"][candidate]
    v1 = compare_results(measurements[candidate], measurements[REFERENCE], scenarios)
    result = {"against_b0": b0, "against_v1": v1,
              "policy": manifest["policies"][candidate], "scenario_count": len(scenarios)}
    atomic_json(FOLDER / f"{candidate}-development.json", result)
    if b0["delta_absolute"] < 0:
        frozen = manifest["policies"][candidate]
        source = ROOT / frozen["path"]
        if file_digest(source) != frozen["sha256"]:
            raise ValueError("Policy bytes differ from paired evaluation")
        notebook = FOLDER / "exports" / f"{candidate}.ipynb"
        exported = kaggle.export_notebook(project.NOTEBOOK, source, frozen["class"], notebook)
        if exported["policy_sha256"] != frozen["sha256"]:
            raise ValueError("Export hash differs from measured policy")
        print(f"Kaggle notebook: {notebook}", flush=True)
    print(json.dumps({key: {field: result[key][field] for field in
                            ("local_proxy", "control_local_proxy", "improvement_relative", "wins", "ties", "losses")}
                      for key in ("against_b0", "against_v1")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("screen", "compare"))
    parser.add_argument("--candidate", choices=CANDIDATES)
    args = parser.parse_args()
    manifest = rounds.load_round(ROUND)
    if args.mode == "screen":
        screen(manifest, rounds._design(manifest))
    elif args.candidate:
        development_comparison(args.candidate, manifest)
    else:
        parser.error("compare requires --candidate")
