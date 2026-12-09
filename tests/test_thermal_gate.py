from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research_lab import thermal, thermal_gate
from research_lab.storage import file_digest


def constant_artifact(value=.1):
    return {"features": list(thermal.FEATURES), "x_mean": [0.] * 13, "x_scale": [1.] * 13,
            "weights": [np.zeros((13, 1)).tolist()], "biases": [[value]], "y_mean": 0.,
            "y_scale": 1., "residual_clip_kelvin": 1.}


class RegimeGateTests(unittest.TestCase):
    def test_gate_uses_only_causal_applied_air_and_coil(self):
        x = np.zeros((5, 13))
        x[:, 6] = [0., 1., 1., 1., 0.]
        x[:, 8] = [0., 0., .01, 0., .01]
        x[:, 7] = [0., -10., -10., 10., 0.]
        np.testing.assert_array_equal(thermal_gate.active_rows(x), [True, False, True, False, True])
        np.testing.assert_array_equal(thermal_gate.gated_residual(constant_artifact(), x), [.1, 0., .1, 0., .1])

    def test_fallback_does_not_evaluate_backbone(self):
        x = np.zeros((4, 13))
        x[:, 6] = 1.
        with patch.object(thermal_gate, "predict_residual", side_effect=AssertionError("must not run")):
            np.testing.assert_array_equal(thermal_gate.gated_residual({}, x), np.zeros(4))

    def test_invalid_features_fail_explicitly(self):
        x = np.zeros((2, 13)); x[1, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid causal"):
            thermal_gate.active_rows(x)
        with self.assertRaisesRegex(ValueError, "Invalid causal"):
            thermal_gate.active_rows(np.zeros((2, 12)))

    def test_transition_features_match_unchanged_causal_collector(self):
        p = SimpleNamespace(nz=2, area=np.array([100., 200.]), gain=np.array([.001, .002]),
            coupling=np.array([80., 160.]), load=np.array([10., 20.]), mode_step=np.array([5., 10.]),
            noise=np.array([.01, .02]), seen=np.array([295., 296.]))
        record = (np.array([3., 4.]), np.array([285., 286.]), np.array([0., 100.]), True, np.array([294., 297.]))
        p.applied = [record, record]
        p._mode_load = lambda mode: p.load + (p.mode_step if mode else 0.)
        p._step_model = lambda t, r, load: (t + p.gain * (r[2] + r[0]*r[1] + p.coupling*r[4] + load)) / (1+p.gain*(r[0]+p.coupling))
        x, _, _ = thermal.prediction_snapshot(p)
        actual = thermal_gate.transition_features(p, p.seen, record, p._mode_load(True))
        np.testing.assert_array_equal(actual, x.astype(np.float32))

    def test_cohort_can_pass_without_claiming_absent_case_mode_passed(self):
        with tempfile.TemporaryDirectory() as tmp:
            metas = []
            for i in range(2):
                n = 1150
                x = np.zeros((n, 13)); x[:, 7] = -5.
                x[n//2:, 6] = 1.
                if i:
                    x[n//2:, 8] = 1.
                mask = thermal_gate.active_rows(x)
                physics = np.full(n, 295.)
                target = physics + .1 * mask
                path = Path(tmp) / f"case-{i}.npz"
                np.savez_compressed(path, x=x, target=target, physics=physics, persistence=physics,
                                    step=np.arange(2, 1152), zone=np.zeros(n, dtype=int))
                metas.append({"dataset": str(path), "dataset_sha256": file_digest(path),
                    "rows": n, "case": f"building_{i}/weather", "zones": 1, "excluded_rows": 0,
                    "parity_steps": 8, "rollout": {"total_steps": 1152, "action_contract_passed": True,
                    "action_steps_checked": 1152}})
            criteria = {"minimum_mode_rows_per_case": 100, "maximum_observed_mode_relative_mae_regression": .05,
                        "minimum_active_mode_rows_per_cohort": 100, "required_active_modes": ["idle", "coil_heating"],
                        "minimum_equal_scenario_mean_mae_improvement": .05}
            result = thermal_gate.evaluate_cohort(metas, constant_artifact(), criteria)
            self.assertTrue(result["gate_passed"])
            self.assertTrue(result["inactive_predictions_exactly_physics"])
            self.assertEqual(len(result["unmeasured_case_modes"]), 2)
            self.assertTrue(all(r["status"] == "unmeasured" for r in result["unmeasured_case_modes"]))
            criteria["minimum_active_mode_rows_per_cohort"] = 10000
            self.assertFalse(thermal_gate.evaluate_cohort(metas, constant_artifact(), criteria)["gate_passed"])


if __name__ == "__main__":
    unittest.main()
