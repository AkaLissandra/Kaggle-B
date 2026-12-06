import unittest

import numpy as np

from research_lab.thermal import FEATURES
from research_lab.thermal_diagnostics import audit_dataset, decision_hours, feature_shift, grouped_metrics, hvac_modes


class ThermalDiagnosticsTests(unittest.TestCase):
    def test_shift_uses_train_only_range_and_handles_constant_features(self):
        train = np.zeros((4, len(FEATURES)))
        train[:, 0] = [0, 1, 2, 3]
        validation = np.zeros((2, len(FEATURES)))
        validation[:, 0] = [1, 4]
        validation[:, 1] = [0, 1]
        shift, outside = feature_shift(train, validation)
        self.assertEqual(shift[0]["train_mean"], 1.5)
        self.assertAlmostEqual(shift[0]["standardized_mean_difference"], 1 / np.std([0, 1, 2, 3]))
        self.assertIsNone(shift[1]["standardized_mean_difference"])
        self.assertEqual(shift[1]["outside_train_range_fraction"], .5)
        np.testing.assert_array_equal(outside, [False, True])

    def test_hvac_mode_precedence_and_clock_wrap(self):
        x = np.zeros((5, len(FEATURES)))
        air, coil, delta = [FEATURES.index(n) for n in (
            "air_conductance_w_m2k", "coil_w_m2", "supply_minus_zone_k")]
        x[:, air] = [0, 1, 1, 1, 1]
        x[:, coil] = [0, 2, 0, 0, 0]
        x[:, delta] = [-5, -5, -5, 5, 0]
        np.testing.assert_array_equal(hvac_modes(x), ["idle", "coil_heating", "air_cooling", "air_warming", "neutral_ventilation"])
        np.testing.assert_array_equal(decision_hours([0, 12, 216, 288], "2023-01-01T06:00:00"), [6, 7, 0, 6])

    def test_group_metrics_reconcile_without_using_ids_as_features(self):
        x = np.zeros((4, len(FEATURES)))
        data = {"x": x, "target": np.array([1., 3., 5., 7.]),
                "step": np.array([2, 2, 3, 3]), "zone": np.array([0, 1, 0, 1])}
        meta = {"case": "building/strip", "split": "validation", "rollout": {"reset_timestamp": "2023-01-01T06:00:00"}}
        rows = grouped_metrics(data, meta, {"physics": np.array([2., 2., 4., 6.]), "mlp": data["target"]}, np.zeros(4, dtype=bool))
        zones = [r for r in rows if r["dimension"] == "zone" and r["model"] == "physics"]
        self.assertEqual(sum(r["rows"] for r in zones), 4)
        self.assertEqual(sum(r["mae_k"] * r["rows"] for r in zones) / 4, 1)
        self.assertTrue(all(r["mae_k"] == 0 for r in rows if r["model"] == "mlp"))

    def test_audit_rejects_duplicate_step_zone_pairs(self):
        meta = {"case": "building/strip", "zones": 2, "excluded_rows": 0, "rollout": {"total_steps": 4}}
        data = {"target": np.zeros(4), "step": np.array([2, 2, 3, 3]), "zone": np.array([0, 1, 0, 1])}
        self.assertEqual(audit_dataset(data, meta)["unique_step_zone_pairs"], 4)
        data["zone"][-1] = 0
        with self.assertRaisesRegex(ValueError, "Duplicate/missing"):
            audit_dataset(data, meta)


if __name__ == "__main__":
    unittest.main()
