import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from research_lab.scoring import (
    FULL_STEPS,
    compare_results,
    cross_check_scorer,
    summarize_results,
)


TEST_SCENARIOS = [
    {"id": "building_a/sun", "building": "building_a", "weather_station": "warm"},
    {"id": "building_a/rain", "building": "building_a", "weather_station": "warm"},
    {"id": "building_b/snow", "building": "building_b", "weather_station": "cold"},
]


def measurement(proxy: float, **overrides) -> dict:
    return {
        "total_steps": FULL_STEPS,
        "total_reward": -proxy * FULL_STEPS,
        "runtime_seconds": 2.5,
        "action_contract_passed": True,
        "action_steps_checked": FULL_STEPS,
        "reward_components": {"normalized_energy_cost": 3.0},
        **overrides,
    }


def measured(proxies: list[float]) -> dict:
    return {
        scenario["id"]: measurement(proxy)
        for scenario, proxy in zip(TEST_SCENARIOS, proxies, strict=True)
    }


class ScoringTests(unittest.TestCase):
    def test_proxy_weights_scenarios_equally_and_uses_absolute_reward(self):
        summary = summarize_results(measured([0.1, -0.5, 0.6]), TEST_SCENARIOS)
        self.assertAlmostEqual(summary["local_proxy"], 0.4)
        self.assertAlmostEqual(summary["by_building"]["building_a"]["local_proxy"], 0.3)
        self.assertEqual(summary["scenario_count"], 3)
        self.assertEqual(summary["total_runtime_seconds"], 7.5)
        self.assertEqual(summary["reward_components"], {"normalized_energy_cost": 9.0})

    def test_manifest_coverage_and_exact_steps_are_enforced(self):
        results = measured([0.1, 0.2, 0.3])
        with self.assertRaisesRegex(ValueError, "unique"):
            summarize_results(results, [*TEST_SCENARIOS, TEST_SCENARIOS[0]])
        with self.assertRaisesRegex(ValueError, "missing"):
            summarize_results({}, TEST_SCENARIOS)
        with self.assertRaisesRegex(ValueError, "extra"):
            summarize_results({**results, "building_extra/weather": measurement(0.1)}, TEST_SCENARIOS)
        with self.assertRaisesRegex(ValueError, "complete"):
            summarize_results(results, TEST_SCENARIOS, steps=288)
        for invalid in (
            {"total_steps": 8641},
            {"truncated": True},
            {"action_steps_checked": 8639},
            {"action_contract_passed": False},
            {"total_reward": float("nan")},
            {"runtime_seconds": float("inf")},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize_results({**results, TEST_SCENARIOS[0]["id"]: measurement(0.1, **invalid)}, TEST_SCENARIOS)

    def test_paired_comparison_measures_win_loss_and_worst_group(self):
        comparison = compare_results(
            measured([0.1, 0.2, 0.6]), measured([0.2, 0.2, 0.5]), TEST_SCENARIOS,
        )
        self.assertAlmostEqual(comparison["delta_absolute"], 0.0)
        self.assertAlmostEqual(comparison["worst_relative_group_regression"], 0.2)
        self.assertAlmostEqual(comparison["worst_scenario_regression"], 0.1)
        self.assertEqual((comparison["wins"], comparison["ties"], comparison["losses"]), (1, 1, 1))
        self.assertEqual(comparison["worst_scenarios"][0]["scenario_id"], "building_b/snow")
        self.assertGreater(compare_results(measured([0.1] * 3), measured([0.2] * 3), TEST_SCENARIOS)["improvement_relative"], 0)

    def test_zero_control_regression_is_explicit_and_json_safe(self):
        comparison = compare_results(measured([0.0, 0.0, 0.1]), measured([0.1, 0.1, 0.0]), TEST_SCENARIOS)
        self.assertGreater(comparison["improvement_relative"], 0)
        self.assertIsNone(comparison["worst_relative_group_regression"])
        self.assertTrue(comparison["zero_control_group_regression"])
        json.dumps(comparison, allow_nan=False)
        tie = compare_results(measured([0.0] * 3), measured([0.0] * 3), TEST_SCENARIOS)
        self.assertEqual(tie["worst_relative_group_regression"], 0.0)

    def test_real_starter_scorer_checks_common_scenarios(self):
        starter = Path(__file__).resolve().parents[1] / "starter-kit"
        result = cross_check_scorer(starter, {
            "building_train_1/atlanta_2": measurement(0.009534321),
            "building_a/sun": measurement(0.1),
        })
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["scenario_count"], 1)
        self.assertAlmostEqual(result["local_proxy"], 0.009534321)
        self.assertEqual(result["starter_score_rounded"], 0.00953)
        self.assertEqual(result["unsupported_scenarios"], ["building_a/sun"])

    def test_upstream_incomplete_does_not_count_as_verified(self):
        starter = Path(__file__).resolve().parents[1] / "starter-kit"
        source = json.loads((starter / "baseline_returns.json").read_text(encoding="utf-8"))
        baseline_a, baseline_b = list(source)[:2]
        with TemporaryDirectory() as directory:
            staged = Path(directory)
            shutil.copyfile(starter / "score_leaderboard.py", staged / "score_leaderboard.py")
            (staged / "baseline_returns.json").write_text(
                json.dumps({baseline_a: source[baseline_a], baseline_b: {"bang_bang": -1}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "INCOMPLETE"):
                cross_check_scorer(staged, {baseline_a: measurement(0.1), baseline_b: measurement(0.2)})


if __name__ == "__main__":
    unittest.main()
