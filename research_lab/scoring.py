"""Validate and compare complete local episodes using the contest metric."""

from __future__ import annotations

from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import subprocess
import sys


FULL_STEPS = 8640


def _finite_number(value, label: str) -> float:
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _measurement(result: dict, scenario_id: str) -> tuple[float, float]:
    observed = result.get("total_steps")
    if type(observed) is not int or observed != FULL_STEPS or result.get("truncated"):
        raise ValueError(f"{scenario_id}: expected {FULL_STEPS} steps without truncation, got {observed}")
    if (
        result.get("action_contract_passed") is not True
        or type(result.get("action_steps_checked")) is not int
        or result["action_steps_checked"] != FULL_STEPS
    ):
        raise ValueError(f"{scenario_id}: action contract was not verified for every step")
    total_reward = _finite_number(result.get("total_reward"), f"{scenario_id} total_reward")
    runtime = _finite_number(result.get("runtime_seconds"), f"{scenario_id} runtime_seconds")
    if runtime < 0:
        raise ValueError(f"{scenario_id}: runtime_seconds cannot be negative")
    return abs(total_reward / FULL_STEPS), runtime


def _group_summary(groups: dict[str, list[float]]) -> dict[str, dict]:
    return {
        name: {"scenario_count": len(values), "local_proxy": fsum(values) / len(values)}
        for name, values in sorted(groups.items())
    }


def summarize_results(results: dict[str, dict], scenarios: list[dict], steps: int = FULL_STEPS) -> dict:
    """Apply the equal-weight local proxy after checking the exact manifest."""
    if type(steps) is not int or steps != FULL_STEPS:
        raise ValueError(f"Local scoring requires complete {FULL_STEPS}-step episodes")
    ids = [scenario["id"] for scenario in scenarios]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("The manifest must have nonempty, unique scenario IDs")
    missing = sorted(set(ids) - results.keys())
    extra = sorted(results.keys() - set(ids))
    if missing or extra:
        raise ValueError(f"Results differ from manifest (missing={missing}, extra={extra})")

    scores = {}
    runtimes = []
    buildings = defaultdict(list)
    stations = defaultdict(list)
    reward_components = defaultdict(list)
    for scenario in scenarios:
        scenario_id = scenario["id"]
        result = results[scenario_id]
        score, runtime = _measurement(result, scenario_id)
        scores[scenario_id] = score
        runtimes.append(runtime)
        buildings[scenario["building"]].append(score)
        station = scenario["weather_station"] or scenario.get("weather_source") or "unknown"
        stations[station].append(score)
        for name, value in result.get("reward_components", {}).items():
            reward_components[name].append(_finite_number(value, f"{scenario_id} {name}"))

    return {
        "local_proxy": fsum(scores.values()) / len(ids),
        "scenario_count": len(ids),
        "scenario_scores": scores,
        "by_building": _group_summary(buildings),
        "by_weather_station": _group_summary(stations),
        "total_runtime_seconds": fsum(runtimes),
        "reward_components": {name: fsum(values) for name, values in reward_components.items()},
        "reward_component_scenario_counts": {
            name: len(values) for name, values in reward_components.items()
        },
    }


def _relative_delta(new: float, previous: float) -> float | None:
    if new == previous:
        return 0.0
    if previous == 0:
        return None
    value = (new - previous) / previous
    return value if isfinite(value) else None


def compare_results(
    candidate: dict[str, dict], control: dict[str, dict], scenarios: list[dict], steps: int = FULL_STEPS
) -> dict:
    """Compare candidate minus control on the same full scenario manifest."""
    candidate_scores = summarize_results(candidate, scenarios, steps)
    control_scores = summarize_results(control, scenarios, steps)
    pairs = []
    for scenario_id, score in candidate_scores["scenario_scores"].items():
        baseline = control_scores["scenario_scores"][scenario_id]
        pairs.append({
            "scenario_id": scenario_id,
            "local_proxy": score,
            "control_local_proxy": baseline,
            "delta_absolute": score - baseline,
        })
    pairs.sort(key=lambda row: (-row["delta_absolute"], row["scenario_id"]))

    group_regressions = {}
    relative_changes = []
    zero_control_group_regression = False
    for grouping in ("by_building", "by_weather_station"):
        groups = {}
        for name, group in candidate_scores[grouping].items():
            score = group["local_proxy"]
            baseline = control_scores[grouping][name]["local_proxy"]
            relative = _relative_delta(score, baseline)
            relative_changes.append(relative)
            zero_control_group_regression |= baseline == 0 and score > 0
            groups[name] = {
                **group,
                "control_local_proxy": baseline,
                "delta_absolute": score - baseline,
                "relative_regression": relative,
            }
        group_regressions[grouping] = groups

    score = candidate_scores["local_proxy"]
    baseline = control_scores["local_proxy"]
    relative = _relative_delta(score, baseline)
    wins = sum(row["delta_absolute"] < 0 for row in pairs)
    losses = sum(row["delta_absolute"] > 0 for row in pairs)
    return {
        **candidate_scores,
        "control_local_proxy": baseline,
        "delta_absolute": score - baseline,
        "improvement_relative": -relative if relative is not None else None,
        "wins": wins,
        "ties": len(pairs) - wins - losses,
        "losses": losses,
        "worst_scenarios": pairs[:5],
        "worst_scenario_regression": max(0.0, pairs[0]["delta_absolute"]),
        "worst_relative_group_regression": (
            None if None in relative_changes else max(0.0, *relative_changes)
        ),
        "zero_control_group_regression": zero_control_group_regression,
        "group_regressions": group_regressions,
        "control_total_runtime_seconds": control_scores["total_runtime_seconds"],
        "control_reward_components": control_scores["reward_components"],
        "control_reward_component_scenario_counts": control_scores["reward_component_scenario_counts"],
    }


def cross_check_scorer(starter: Path, results: dict[str, dict], summary: dict | None = None) -> dict:
    """Check the common scenarios against the unmodified starter-kit scorer."""
    starter = Path(starter).resolve()
    baseline_path = starter / "baseline_returns.json"
    baselines = json.loads(baseline_path.read_text(encoding="utf-8"))
    scores = {scenario_id: _measurement(row, scenario_id)[0] for scenario_id, row in results.items()}
    if not scores:
        raise ValueError("No results to cross-check")
    if summary is not None and (
        summary["scenario_count"] != len(scores)
        or summary["local_proxy"] != fsum(scores.values()) / len(scores)
    ):
        raise ValueError("Summary does not match the cross-check results")

    supported = sorted(scores.keys() & baselines.keys())
    coverage = {
        "scenario_count": len(supported),
        "unsupported_scenarios": sorted(scores.keys() - baselines.keys()),
    }
    if not supported:
        return {"status": "unsupported", **coverage}

    with TemporaryDirectory(prefix="smart-buildings-score-") as directory:
        stage = Path(directory)
        selected_baselines = stage / "reference.json"
        selected_baselines.write_text(
            json.dumps({key: baselines[key] for key in supported}), encoding="utf-8"
        )
        for scenario_id in supported:
            if not re.fullmatch(r"building_[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", scenario_id):
                raise ValueError(f"Invalid upstream scenario ID: {scenario_id}")
            row_directory = stage / scenario_id / "policy"
            row_directory.mkdir(parents=True)
            (row_directory / "summary.json").write_text(json.dumps({
                "total_reward": results[scenario_id]["total_reward"], "total_steps": FULL_STEPS,
            }), encoding="utf-8")
        process = subprocess.run(
            [sys.executable, str(starter / "score_leaderboard.py"), str(stage),
             "--policy", "policy", "--baselines", str(selected_baselines), "--expect", str(len(supported))],
            text=True, capture_output=True, timeout=60,
        )

    match = re.search(r"LEADERBOARD SCORE = ([0-9]+\.[0-9]{5})\s+over ([0-9]+) scenarios", process.stdout)
    proxy = fsum(scores[key] for key in supported) / len(supported)
    # Match the starter's sum order when verifying its rounded display.
    upstream_display = f"{sum(scores[key] for key in supported) / len(supported):.5f}"
    # The shipped --expect option prints a warning and may still exit zero.
    if (
        process.returncode or "INCOMPLETE:" in process.stdout or match is None
        or int(match[2]) != len(supported) or match[1] != upstream_display
    ):
        raise ValueError(f"Starter-kit scorer disagreed with local proxy {proxy}:\n{process.stdout}{process.stderr}")
    return {
        "status": "verified", **coverage, "local_proxy": proxy,
        "starter_score_rounded": float(match[1]),
    }
