"""Collect causal features and matching simulator labels on frozen V1 trajectories."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import chdir
from io import BytesIO
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from research_lab import project, rounds, simulator
from research_lab.scenarios import load_scenarios, validate_disjoint
from research_lab.storage import CACHE, ROOT, STARTER, atomic_bytes, atomic_json, digest, file_digest

ROUND = "round-013-cloud-occupancy-risk"
WORK = Path(__file__).resolve().parent
OUTPUT = CACHE / ROUND
EXTENSION = WORK / "policy_extension.py"


def collect(scenario, source, source_hash, steps, boundary, environment_hash,
            *, output_dir=OUTPUT, policy_class="OccupancyRiskPolicy"):
    import matplotlib

    output = output_dir / (scenario["id"].replace("/", "-") + ".npz")
    record = output.with_suffix(".json")
    signature = dict(
        input_sha256=scenario["input_sha256"], source_sha256=source_hash, steps=steps,
        boundary_margin_k=boundary, environment_sha256=environment_hash,
    )
    if record.exists() and output.exists():
        from research_lab.storage import read_json

        metadata = read_json(record)
        if metadata["signature"] == signature and metadata["data_sha256"] == file_digest(output):
            return metadata

    feature_blocks, label_blocks, transition_blocks = [], [], []
    base = simulator._load_policy(source, policy_class)
    feature_names = sys.modules[base.__module__].OCCUPANCY_FEATURES

    class Collector(base):
        boundary_margin_k = boundary

        def _risk_flags(self, zones, features):
            self.pending = zones, features
            return super()._risk_flags(zones, features)

    matplotlib.use("Agg")
    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate

        directory = ROOT / scenario["directory"]
        env = evaluate.load_hybrid_environment(directory / "config.gin")
        try:
            env.metrics_path = None
            action_spec = env.action_spec()
            policy = Collector(evaluate.create_building_meta_data(env, directory), action_spec)
            hvac = env.building.simulator._hvac
            rooms = [tuple(hvac.get_zones_for_vav(zone)) for zone in policy.zones]
            if any(len(items) != 1 for items in rooms) or len(set(rooms)) != policy.nz:
                raise ValueError("Training labels require the shipped one-to-one zone mapping")
            zone_ids = [items[0] for items in rooms]
            observation, _ = env.reset()
            get_reward = env.get_reward_info_and_response
            reward_info = None

            def capture():
                nonlocal reward_info
                reward_info, response = get_reward()
                return reward_info, response

            rewards = []
            with patch.object(env, "get_reward_info_and_response", capture):
                for step in range(steps):
                    policy.pending = None
                    reward_info = None
                    action = policy.get_action(observation)
                    simulator.validate_action(action, action_spec, step)
                    observation, reward, terminated, truncated, _ = env.step(action)
                    if terminated or truncated or reward_info is None or not np.isfinite(reward):
                        raise ValueError(f"Invalid training transition {step} in {scenario['id']}")
                    rewards.append(float(reward))
                    if policy.pending is None:
                        continue
                    zones, features = policy.pending
                    labels = [reward_info.zone_reward_infos[zone_ids[i]].average_occupancy for i in zones
                              if zone_ids[i] in reward_info.zone_reward_infos]
                    if len(labels) != zones.size or not np.isfinite(features).all():
                        raise ValueError("Missing zone labels or nonfinite decision features")
                    feature_blocks.append(features)
                    label_blocks.append(np.asarray(labels) > 0.0)
                    transition_blocks.append(np.full(zones.size, step, dtype=np.int32))
        finally:
            env.close()

    if policy.stats.get("guarded_steps") or policy.sense_dead:
        raise ValueError(f"V1 fell back in {scenario['id']}")
    features = np.concatenate(feature_blocks) if feature_blocks else np.empty((0, len(feature_names)))
    labels = np.concatenate(label_blocks) if label_blocks else np.empty(0, dtype=bool)
    transitions = np.concatenate(transition_blocks) if transition_blocks else np.empty(0, dtype=np.int32)
    if len(labels) != policy.risk_checks or policy.risk_restored:
        raise ValueError("Collector changed V1 control or missed eligible training rows")
    buffer = BytesIO()
    np.savez_compressed(buffer, features=features, labels=labels, transitions=transitions)
    data = buffer.getvalue()
    atomic_bytes(output, data)
    result = {
        "scenario": scenario["id"], "signature": signature, "data_sha256": digest(data),
        "features": list(feature_names), "rows": len(labels), "positive_rows": int(labels.sum()),
        "total_reward": float(np.sum(rewards)), "action_steps_checked": steps,
    }
    atomic_json(record, result)
    return result


def main():
    manifest = rounds.load_round(ROUND)
    design = rounds._design(manifest)
    training = design["training"]
    fit_ids = training["fit_scenarios"]
    holdout_ids = training["holdout_scenarios"]
    fitted = load_scenarios(STARTER, "fit", {"splits": {"fit": fit_ids}})
    held_out = manifest["stages"]["development"]["scenarios"]
    if [case["id"] for case in held_out] != holdout_ids:
        raise ValueError("The planned and configured holdout scenarios differ")
    validate_disjoint(fitted, held_out)
    validate_disjoint(fitted, manifest["stages"]["confirmation"]["scenarios"])
    reference = design["candidates"]["v1-reference"]
    original = ROOT / reference["path"]
    if file_digest(original) != reference["sha256"]:
        raise ValueError("V1 reference does not match the registered source")
    source = OUTPUT / "collector_policy.py"
    atomic_bytes(source, original.read_bytes() + b"\n\n" + EXTENSION.read_bytes())
    source_hash = file_digest(source)
    environment_hash = rounds.object_digest(project.environment())
    cases = [rounds._scenario_record(case) for case in fitted] + held_out
    with ProcessPoolExecutor(max_workers=design["run_budget"]["max_workers"]) as pool:
        jobs = [
            pool.submit(collect, case, source, source_hash, training["steps"],
                        training["boundary_margin_k"], environment_hash)
            for case in cases
        ]
        for job in as_completed(jobs):
            row = job.result()
            print(f"{row['scenario']}  {row['rows']} eligible rows  {row['positive_rows']} occupied", flush=True)


if __name__ == "__main__":
    main()
