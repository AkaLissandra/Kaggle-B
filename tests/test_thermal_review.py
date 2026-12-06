import unittest

import numpy as np

from research_lab.thermal_review import assessment, mode_gate


class PredictionReviewTests(unittest.TestCase):
    def test_mean_has_equal_scenario_weights(self):
        rows = [{"physics_mae_k": 1, "model_mae_k": .5, "rows": 10000},
                {"physics_mae_k": 1, "model_mae_k": 1.5, "rows": 10}]
        result = assessment(rows, [], minimum_improvement=.05)
        self.assertEqual(result["equal_scenario_mean_mae_k"], 1)
        self.assertFalse(result["mean_gate_passed"])

    def test_absent_and_small_required_modes_are_unmeasured(self):
        target = np.zeros(5)
        rows = mode_gate(target, np.ones(5), np.zeros(5),
                         np.array(["idle"] * 4 + ["coil_heating"]),
                         minimum_rows=2, maximum_regression=.05)
        self.assertEqual([r["status"] for r in rows], ["passed", "unmeasured", "unmeasured"])
        result = assessment([{"physics_mae_k": 1, "model_mae_k": 0}], rows,
                            minimum_improvement=.05)
        self.assertTrue(result["mean_gate_passed"])
        self.assertFalse(result["prediction_review_passed"])
        self.assertEqual(result["unmeasured_mode_checks"], 2)

    def test_large_mode_regression_blocks_good_mean(self):
        target = np.zeros(6)
        rows = mode_gate(target, np.ones(6), np.array([1.1, 1.1, 0, 0, 0, 0]),
                         np.array(["idle", "idle", "coil_heating", "coil_heating", "air_cooling", "air_cooling"]),
                         minimum_rows=2, maximum_regression=.05)
        result = assessment([{"physics_mae_k": 1, "model_mae_k": 2.2 / 6}], rows,
                            minimum_improvement=.05)
        self.assertTrue(result["mean_gate_passed"])
        self.assertEqual(result["failed_mode_checks"], 1)
        self.assertFalse(result["prediction_review_passed"])

    def test_zero_error_physics_requires_zero_model_error(self):
        rows = mode_gate(np.zeros(3), np.zeros(3), np.array([0, .001, 0]),
                         np.array(["idle", "coil_heating", "air_cooling"]),
                         minimum_rows=1, maximum_regression=.05)
        self.assertEqual([r["status"] for r in rows], ["passed", "failed", "passed"])
        self.assertTrue(all(r["relative_mae_change"] is None for r in rows))

    def test_all_required_checks_and_mean_must_pass(self):
        rows = mode_gate(np.zeros(3), np.ones(3), np.full(3, .5),
                         np.array(["idle", "coil_heating", "air_cooling"]),
                         minimum_rows=1, maximum_regression=.05)
        result = assessment([{"physics_mae_k": 1, "model_mae_k": .5}], rows,
                            minimum_improvement=.05)
        self.assertTrue(result["prediction_review_passed"])


if __name__ == "__main__":
    unittest.main()
