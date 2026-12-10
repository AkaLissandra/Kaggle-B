"""Audit extra vacancy flags without changing the control trajectory."""

from concurrent.futures import ProcessPoolExecutor
import os
from unittest.mock import patch

import numpy as np

from research_lab import project, rounds, simulator
from research_lab.storage import ROOT, STARTER, atomic_json, read_json


ROUND = "round-036-responsive-partial-departures"


def audit_case(case, candidate, config):
    path = ROOT / candidate["path"]
    base = simulator._load_policy(path, candidate["class"])
    reference = simulator._load_policy(ROOT / "research/policies/responsive_dispatch.py",
                                       "ResponsiveDispatchPolicy")

    class Shadow(base):
        APPLY_PARTIAL_RELEASE = False

        def __init__(self, metadata, action_spec):
            super().__init__(metadata, action_spec)
            self.reference = reference(metadata, action_spec)

        def get_action(self, observation):
            action = super().get_action(observation)
            expected = self.reference.get_action(observation)
            for name, values in action.items():
                if not np.array_equal(values, expected[name]):
                    raise ValueError(f"Shadow changed {name} at transition {self.k}")
            return action

    counts = dict(flagged=0, occupied=0, near_band=0, occupied_near_band=0, new_release_events=0)
    original_rollout = simulator._rollout

    def instrumented_rollout(env, policy, action_spec, steps):
        hvac = env.building.simulator._hvac
        rooms = [tuple(hvac.get_zones_for_vav(zone)) for zone in policy.zones]
        if any(len(ids) != 1 for ids in rooms) or len(set(rooms)) != policy.nz:
            raise ValueError("Audit requires the shipped one-to-one zone mapping")
        room_ids = [ids[0] for ids in rooms]
        previous = np.zeros(policy.nz, dtype=bool)
        get_reward = env.get_reward_info_and_response

        def audit_reward():
            info, response = get_reward()
            flags = policy.partial_release
            counts["new_release_events"] += int(np.count_nonzero(flags & ~previous))
            previous[:] = flags
            zones = np.flatnonzero(flags)
            if zones.size:
                occupied = np.array([info.zone_reward_infos[room_ids[i]].average_occupancy > 0
                                     for i in zones])
                near_band = policy.partial_margin[zones] <= config["risk_margin_k"]
                counts["flagged"] += zones.size
                counts["occupied"] += int(occupied.sum())
                counts["near_band"] += int(near_band.sum())
                counts["occupied_near_band"] += int(np.count_nonzero(near_band & occupied))
            return info, response

        with patch.object(env, "get_reward_info_and_response", audit_reward):
            return original_rollout(env, policy, action_spec, steps)

    with patch.object(simulator, "_load_policy", return_value=Shadow),             patch.object(simulator, "_rollout", instrumented_rollout):
        result = simulator.run_scenario(STARTER, ROOT / case["directory"], path,
                                        candidate["class"], config["steps"])
    if result["policy_diagnostics"].get("occupancy_guarded_steps") or not result["action_contract_passed"]:
        raise ValueError(f"Invalid or guarded shadow rollout in {case['id']}")
    return {"input_sha256": case["input_sha256"], "action_steps_checked": result["action_steps_checked"],
            "reference_actions_identical": True, "total_reward": result["total_reward"],
            "partial_credit_count": result["policy_diagnostics"]["partial_credit_count"],
            **{name: int(value) for name, value in counts.items()}}


def main():
    environment = project.environment()
    os.environ.update(environment["numeric_threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".research-cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".research-cache/xdg"))
    manifest = rounds.load_round(ROUND)
    config = rounds._design(manifest)["audit"]
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    candidate = manifest["policies"]["partial-departures"]
    reference_path = rounds.location("round-031-responsive-pressure-reset") / "screen.json"
    known = read_json(reference_path)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {case["id"]: pool.submit(audit_case, case, candidate, config)
                for case in stage["scenarios"]}
        outcomes = {case: job.result() for case, job in jobs.items()}
    for case, outcome in outcomes.items():
        if case in known["cases"] and known["cases"][case]["input_sha256"] == outcome["input_sha256"]:
            expect = known["cases"][case]["results"]["responsive"]["total_reward"]
            if abs(expect - outcome["total_reward"]) > 1e-10:
                raise ValueError(f"Shadow reward differs from prior Responsive measurement: {case}")
    cold = [result for name, result in outcomes.items() if "/fairbanks_" in name]
    cold_vacant = sum(result["near_band"] - result["occupied_near_band"] for result in cold)
    cold_releases = sum(result["new_release_events"] for result in cold)
    false_near_band = sum(result["occupied_near_band"] for result in outcomes.values())
    passed = (cold_vacant >= config["cold_min_near_band"]
              and cold_releases >= config["cold_min_new_release_events"]
              and false_near_band <= config["max_occupied_near_band"])
    atomic_json(rounds.location(ROUND) / "audit.json", {
        "candidate": candidate, "policies": manifest["policies"], "steps": config["steps"],
        "simulator_sha256": manifest["simulator_sha256"], "adapter_sha256": manifest["adapter_sha256"],
        "environment": environment, "cases": outcomes, "cold_vacant_near_band": cold_vacant,
        "cold_new_release_events": cold_releases, "occupied_near_band": false_near_band, "passed": passed,
    })
    print(f"audit passed={passed} cold vacant near band={cold_vacant} "
          f"cold releases={cold_releases} occupied near band={false_near_band}")


if __name__ == "__main__":
    main()
