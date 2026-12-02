"""Run the starter-kit environment with an unmodified, file-backed policy."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import time
from collections.abc import Mapping
from contextlib import chdir
from numbers import Integral, Real
from pathlib import Path
from unittest.mock import patch


REWARD_COMPONENTS = (
    "normalized_productivity_regret",
    "normalized_energy_cost",
    "normalized_carbon_emission",
)


def _load_policy(path: Path, class_name: str):
    module_name = "research_policy_" + hashlib.sha256(str(path).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None:
        raise ValueError(f"Cannot import policy source: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Compile the exact source snapshot and avoid timestamp-based bytecode caches.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    policy = getattr(module, class_name, None)
    if not isinstance(policy, type):
        raise ValueError(f"Policy class {class_name!r} not found in {path}")
    return policy


def validate_action(action, action_spec, step: int) -> None:
    import numpy as np

    if not isinstance(action, Mapping) or action.keys() != action_spec.keys():
        raise ValueError(f"Step {step}: action must have exactly {list(action_spec)}")
    for key, space in action_spec.items():
        values = action[key]
        if not isinstance(values, np.ndarray):
            raise ValueError(f"Step {step}: {key} must be a numpy.ndarray")
        if values.shape != space.shape or values.dtype != space.dtype:
            raise ValueError(
                f"Step {step}: {key} has {values.shape}/{values.dtype}, "
                f"expected {space.shape}/{space.dtype}"
            )
        if (
            not np.isfinite(values).all()
            or np.any(values < space.low)
            or np.any(values > space.high)
        ):
            raise ValueError(f"Step {step}: {key} has nonfinite or out-of-bounds values")


def _accumulate(totals: dict, values: dict) -> None:
    for key, value in values.items():
        totals[key] = totals.get(key, 0) + value


def _policy_diagnostics(policy) -> dict:
    diagnostics = getattr(policy, "experiment_diagnostics", None)
    if not callable(diagnostics):
        return {}
    values = diagnostics()
    if not isinstance(values, Mapping):
        return {}
    return {
        str(key): int(value) if isinstance(value, Integral) else float(value)
        for key, value in values.items()
        if isinstance(value, Real) and math.isfinite(value)
    }


def run_scenario(
    starter: Path, scenario_dir: Path, policy_path: Path, policy_class: str, steps: int
) -> dict:
    """Return one headless episode summary. Parallel calls require separate processes.

    The shipped scorer counts 8640 action/reward transitions. The environment
    in the shipped source checks its terminal counter before incrementing it,
    so its terminal flag can first appear after one additional action.
    """
    import matplotlib
    if not isinstance(steps, int) or not 1 <= steps <= 8640:
        raise ValueError("steps must be an integer between 1 and 8640")
    starter = Path(starter).resolve()
    scenario_dir = Path(scenario_dir).resolve()
    policy_path = Path(policy_path).resolve()
    config = scenario_dir / "config.gin"
    if not config.is_file():
        raise FileNotFoundError(f"Missing scenario config: {config}")

    start_time = time.perf_counter()
    matplotlib.use("Agg")

    # Shipped configs resolve weather and floor-plan assets from the starter root.
    with patch.object(sys, "path", [str(starter), *sys.path]), chdir(starter):
        from smart_buildings import evaluate

        if not Path(evaluate.__file__).resolve().is_relative_to(starter):
            raise RuntimeError(f"Another starter kit is already loaded: {evaluate.__file__}")
        env = evaluate.load_hybrid_environment(config)
        try:
            env.metrics_path = None
            metadata = evaluate.create_building_meta_data(env, scenario_dir)
            action_spec = env.action_spec()
            policy_type = _load_policy(policy_path, policy_class)
            policy = policy_type(metadata, action_spec)
            summary = _rollout(env, policy, action_spec, steps)
        finally:
            env.close()

    summary["topology"] = {
        "num_ahus": len(metadata["ahu_zone_assignments"]),
        "num_zones": len(metadata["zone_temp_indices"]),
        "num_floors": metadata["num_floors"],
        "continuous_actions": metadata["n_continuous_action"],
        "discrete_actions": metadata["n_discrete_action"],
    }
    summary["policy_diagnostics"] = _policy_diagnostics(policy)
    summary["runtime_seconds"] = time.perf_counter() - start_time
    return summary


def _rollout(env, policy, action_spec, steps: int) -> dict:
    import numpy as np

    observation, _ = env.reset()
    reset_timestamp = env.current_simulation_timestamp.isoformat()
    configured_steps = int(env.steps_per_episode)
    if env.time_step_sec != 300:
        raise ValueError(f"Expected a 300-second simulation step, got {env.time_step_sec}")
    if configured_steps < steps or (steps == 8640 and configured_steps != steps):
        raise ValueError(f"Scenario has {configured_steps} configured steps, requested {steps}")

    response = None
    get_reward = env.get_reward_info_and_response

    def capture_reward():
        nonlocal response
        reward_info, response = get_reward()
        return reward_info, response

    rewards = []
    component_totals = {}
    by_local_hour = {}
    by_occupancy = {}
    first_timestamp = None

    # Capture the response already used by env.step without a second call into
    # the reward or occupancy model. Diagnostics never enter policy inputs.
    with patch.object(env, "get_reward_info_and_response", capture_reward):
        for step in range(1, steps + 1):
            response = None
            action = policy.get_action(observation)
            validate_action(action, action_spec, step)
            observation, reward, terminated, truncated, _ = env.step(action)
            reward = float(reward)
            if not math.isfinite(reward):
                raise ValueError(f"Step {step}: nonfinite environment reward ({reward})")
            if response is None or reward != response.agent_reward_value:
                raise RuntimeError(f"Step {step}: no matching environmental reward response")
            simulation_time = env.current_simulation_timestamp
            timestamp = simulation_time.isoformat()
            if first_timestamp is None:
                first_timestamp = timestamp
            components = {key: float(getattr(response, key)) for key in REWARD_COMPONENTS}
            if not all(math.isfinite(value) for value in components.values()):
                raise ValueError(f"Step {step}: nonfinite reward component")
            rewards.append(reward)
            _accumulate(component_totals, components)
            bucket = {"steps": 1, "total_reward": reward, **components}
            # Naive simulator time already denotes local wall time. Localizing
            # it only for diagnostics raises during DST gaps or repeated hours.
            local_time = simulation_time.tz_convert(env.time_zone) if simulation_time.tz is not None else simulation_time
            hour = f"{local_time.hour:02d}"
            occupancy = "occupied" if response.total_occupancy > 0 else "empty"
            _accumulate(by_local_hour.setdefault(hour, {}), bucket)
            _accumulate(by_occupancy.setdefault(occupancy, {}), bucket)
            if terminated or truncated:
                break

    if len(rewards) != steps or truncated:
        raise RuntimeError(
            f"Expected {steps} reward transitions, got {len(rewards)} "
            f"(terminated={terminated}, truncated={truncated})"
        )
    return {
        "total_steps": len(rewards),
        "total_reward": float(np.sum(rewards, dtype=np.float64)),
        "action_contract_passed": True,
        "action_steps_checked": len(rewards),
        "reward_components": component_totals,
        "by_local_hour": by_local_hour,
        "by_occupancy": by_occupancy,
        "configured_steps": configured_steps,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "reset_timestamp": reset_timestamp,
        "first_timestamp": first_timestamp,
        "last_timestamp": timestamp,
    }
