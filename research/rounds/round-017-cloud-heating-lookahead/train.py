"""Train and screen short-horizon heating plans from actual simulator rewards."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from datetime import timedelta
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))
sys.path.insert(0, str(FOLDER.parent / "round-015-cloud-morning-heat"))

from experiment import advance, local_time, rollout, snapshot_rollout
from research_lab import project, rounds, simulator
from research_lab.scenarios import load_scenarios, validate_disjoint
from research_lab.storage import CACHE, ROOT, STARTER, atomic_bytes, atomic_json, digest, file_digest, object_digest, read_json

ARMS = ("LookaheadSlowArm", "LookaheadFastArm", "LookaheadPrioritizeArm")
STRATEGIES = ("baseline", "slow", "fast", "prioritize", "learned")


def collect(case, days, settings, experiment_hash):
    import matplotlib

    cache = CACHE / FOLDER.name / (case["id"].replace("/", "-") + ".json")
    signature = {"experiment_sha256": experiment_hash, "input_sha256": case["input_sha256"], "days": days}
    if cache.exists():
        saved = read_json(cache)
        if saved["signature"] == signature:
            return saved
    start = perf_counter()
    matplotlib.use("Agg")
    snap_source = CACHE / FOLDER.name / "collector_policy.py"
    base = settings["baseline"]
    base_class = simulator._load_policy(ROOT / base["path"], base["class"])
    types = [simulator._load_policy(snap_source, arm) for arm in ARMS]
    feature_fn = sys.modules[types[-1].__module__].pace_features
    feature_names = sys.modules[types[-1].__module__].PACE_FEATURES
    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate

        directory = ROOT / case["directory"]
        env = evaluate.load_hybrid_environment(directory / "config.gin")
        env.metrics_path = None
        try:
            baseline = base_class(evaluate.create_building_meta_data(env, directory), env.action_spec())
            hvac = env.building.simulator._hvac
            rooms = [tuple(hvac.get_zones_for_vav(zone)) for zone in baseline.zones]
            if any(len(room) != 1 for room in rooms) or len(set(rooms)) != len(rooms):
                raise ValueError("Expected one-to-one VAV-to-room mapping")
            zone_ids = [room[0] for room in rooms]
            obs, _ = env.reset()
            morning = local_time(env).normalize() + timedelta(hours=baseline.day_start)
            rows = []
            steps = settings["window_steps"]
            for day in days:
                for minutes in settings["minutes_before_comfort"]:
                    stamp = morning + timedelta(days=day, minutes=-minutes)
                    while local_time(env) < stamp:
                        obs, _, _ = advance(env, baseline, obs)
                    if local_time(env) != stamp:
                        raise ValueError(f"Unable to reach planned snapshot {stamp}")
                    features = feature_fn(baseline, obs, minutes)
                    replay = snapshot_rollout(env, baseline, obs, base_class, zone_ids, steps)
                    variants = [snapshot_rollout(env, baseline, obs, arm, zone_ids, steps) for arm in types]
                    _, reference = snapshot_rollout_with_check(env, baseline, obs, base_class, zone_ids, steps, replay)
                    rows.append({
                        "start": stamp.isoformat(), "features": features.tolist(), "reference": reference["reward"],
                        "arms": [{"gain": arm["reward"] - reference["reward"],
                                  "productivity_delta": arm["components"]["normalized_productivity_regret"]
                                  - reference["components"]["normalized_productivity_regret"],
                                  "changed_trajectory": arm["trace_sha256"] != reference["trace_sha256"]}
                                 for arm in variants],
                        "baseline_replay_sha256": reference["trace_sha256"],
                    })
                    for _ in range(settings["intervention_steps"]):
                        obs, _, _ = advance(env, baseline, obs)
        finally:
            env.close()
    result = {"scenario": case["id"], "features": list(feature_names), "signature": signature, "rows": rows,
              "runtime_seconds": perf_counter() - start}
    atomic_json(cache, result)
    print(f"{case['id']}: {len(rows)} snapshots × {len(ARMS)} intervention arms", flush=True)
    return result


def snapshot_rollout_with_check(env, baseline, obs, baseline_type, zone_ids, steps, expected):
    # Windows overlap. Replay a fresh copy without advancing the original
    # farther than the next planned snapshot.
    result = snapshot_rollout(env, baseline, obs, baseline_type, zone_ids, steps)
    if result != expected:
        raise ValueError("Repeated baseline replay from the same snapshot is not identical")
    return obs, result


def collect_group(pool, cases, mapping, settings, fingerprint):
    futures = [pool.submit(collect, rounds._scenario_record(case), mapping[case["id"]], settings, fingerprint)
               for case in cases]
    by_case = {}
    for job in as_completed(futures):
        result = job.result()
        by_case[result["scenario"]] = result
    return [by_case[case["id"]] for case in cases]


def fit(data, threshold):
    start = perf_counter()
    rows = [row for case in data for row in case["rows"]]
    features = np.asarray([row["features"] for row in rows])
    gains = np.asarray([[arm["gain"] for arm in row["arms"]] for row in rows])
    scaler = StandardScaler().fit(features)
    estimator = Ridge(alpha=8.0).fit(scaler.transform(features), gains)
    weights = estimator.coef_ / scaler.scale_
    intercept = estimator.intercept_ - weights @ scaler.mean_
    np.testing.assert_allclose(features @ weights.T + intercept, estimator.predict(scaler.transform(features)),
                               rtol=1e-12, atol=1e-12)
    return {
        "weights": weights.tolist(), "intercept": intercept.tolist(), "threshold": threshold,
        "features": data[0]["features"], "fit_snapshots": len(rows), "labels": gains.size,
        "fit_seconds": perf_counter() - start,
    }


def score_screen(cases, model, threshold):
    summary = {}
    for case in cases:
        features = np.array([row["features"] for row in case["rows"]])
        predicted = features @ np.asarray(model["weights"]).T + model["intercept"]
        arms = np.argmax(predicted, axis=1)
        choices = np.where(np.max(predicted, axis=1) > model["threshold"], arms+1, 0)
        measured = np.array([[0.0, *[a["gain"] for a in row["arms"]]] for row in case["rows"]])
        initial = sum(row["reference"] for row in case["rows"])
        total = measured.sum(axis=0)
        selected = measured[np.arange(len(choices)), choices]
        summary[case["scenario"]] = {
            "baseline_penalty": abs(initial), "gains": dict(zip(STRATEGIES, [*total.tolist(), float(selected.sum())])),
            "oracle_gain": float(np.max(measured, axis=1).sum()),
            "learned_picks": dict(zip(STRATEGIES[:-1], np.bincount(choices, minlength=4).tolist())),
        }
    denominator = sum(row["baseline_penalty"] for row in summary.values())
    gains = {name: sum(row["gains"][name] for row in summary.values()) / denominator
             for name in STRATEGIES}
    passing = [name for name in STRATEGIES[1:] if gains[name] >= threshold
               and all(row["gains"][name] > 0.0 for row in summary.values())]
    chosen = max(passing, key=gains.__getitem__) if passing else None
    return {"scenarios": summary, "relative_gains": gains, "chosen": chosen}


def main():
    settings = read_json(FOLDER / "design.json")
    baseline = ROOT / settings["baseline"]["path"]
    if file_digest(baseline) != settings["baseline"]["sha256"]:
        raise ValueError("Round-016 baseline fingerprint has changed")
    source = baseline.read_bytes() + b"\n\n" + (FOLDER / "policy_extension.py").read_bytes()
    collector = CACHE / FOLDER.name / "collector_policy.py"
    atomic_bytes(collector, source)
    data_sets = {}
    for name in ("fit", "screen"):
        data_sets[name] = load_scenarios(STARTER, name, {"splits": {name: list(settings[name])}})
    validate_disjoint(data_sets["fit"], data_sets["screen"])
    fingerprint = object_digest({
        "code": file_digest(Path(__file__).resolve()), "source": digest(source),
        "simulator": project.simulator_fingerprint(), "environment": project.environment(),
        "snapshot_support": file_digest(FOLDER.parent / "round-015-cloud-morning-heat" / "experiment.py"),
        "design": settings,
    })
    with ProcessPoolExecutor(max_workers=settings["workers"]) as pool:
        training = collect_group(pool, data_sets["fit"], settings["fit"], settings, fingerprint)
        model = fit(training, settings["min_predicted_gain"])
        atomic_json(FOLDER / "training-data.json", training)
        atomic_json(FOLDER / "model.json", model)
        print(f"Cloud fit complete: {model['fit_snapshots']} snapshots, {model['labels']} paired rewards", flush=True)
        held = collect_group(pool, data_sets["screen"], settings["screen"], settings, fingerprint)
    screen = score_screen(held, model, settings["screen_min_relative_gain"])
    atomic_json(FOLDER / "held-out-data.json", held)
    atomic_json(FOLDER / "screen.json", screen)
    suffix = f"\nHeatingLookaheadPolicy.model = {model!r}\n"
    if screen["chosen"] in STRATEGIES[1:4]:
        suffix += f"HeatingLookaheadPolicy.forced_arm = {STRATEGIES.index(screen['chosen'])}\n"
    output = FOLDER / "heating_lookahead.py"
    code = source + suffix.encode()
    compile(code, str(output), "exec")
    atomic_bytes(output, code)
    print(screen, flush=True)


if __name__ == "__main__":
    main()
