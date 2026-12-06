"""Check causal labels, split isolation, portable model exports and cache integrity."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from research_lab import thermal
from research_lab.storage import atomic_json, file_digest


def observer():
    n = 3
    policy = SimpleNamespace(
        nz=n, seen=np.array([290., 295., 300.]), area=np.array([20., 40., 60.]),
        gain=np.array([0.001, 0.002, 0.003]), load=np.array([1., 2., 3.]),
        mode_step=np.array([70., 80., 90.]), coupling=np.array([2., 3., 4.]),
        noise=np.full(n, 0.03), k=5,
    )
    older = (np.array([2., 4., 6.]), np.array([280., 285., 290.]),
             np.array([100., 200., 300.]), True, np.full(n, 294.))
    latest = (np.full(n, 9.), np.full(n, 310.), np.full(n, 9000.), False, np.full(n, 320.))
    policy.applied = [older, latest]
    policy._mode_load = lambda mode: policy.load + (policy.mode_step if mode else 0)

    def step_model(temp, record, load):
        return (temp + policy.gain * (record[2] + record[0] * record[1]
                + policy.coupling * record[4] + load)) / (
                    1 + policy.gain * (record[0] + policy.coupling))
    policy._step_model = step_model
    return policy


def design():
    return {
        "id": "test-thermal", "steps_per_scenario": 12,
        "train": ["building_1/cold", "building_1/hot"],
        "validation": ["building_2/mild"], "random_seed": 42,
        "max_training_rows": 150, "residual_clip_kelvin": 1.,
        "min_relative_mae_improvement": .05,
        "models": {"ridge": {"alpha": .001}, "mlp": {
            "hidden_layer_sizes": [8], "max_iter": 3, "batch_size": 32}},
    }


class ThermalTests(unittest.TestCase):
    def test_snapshot_uses_delayed_action_without_mutating_observer(self):
        policy = observer()
        original = policy.seen.copy()
        x, physics, persistence = thermal.prediction_snapshot(policy)
        expected = policy._step_model(original, policy.applied[-2], policy._mode_load(True))
        np.testing.assert_array_equal(physics, expected)
        self.assertFalse(np.allclose(physics, policy._step_model(original, policy.applied[-1], policy._mode_load(False))))
        np.testing.assert_array_equal(policy.seen, original)
        np.testing.assert_array_equal(persistence, original)
        self.assertEqual(x.shape, (3, len(thermal.FEATURES)))
        self.assertIsNone(thermal.prediction_snapshot(SimpleNamespace(seen=None)))

    def test_collector_features_precede_assimilation_and_exclude_target(self):
        class Base:
            def _observe(self, reading):
                self.seen = reading.copy()
                self.load += reading * 2  # New target must not leak into X.

        cls = thermal.recording_policy(Base)
        recorded = []
        for reading in (np.array([291., 296., 301.]), np.array([310., 315., 320.])):
            policy = cls.__new__(cls)
            policy.__dict__.update(observer().__dict__)
            # Closures must refer to this instance, not the temporary observer.
            policy._mode_load = lambda mode, p=policy: p.load + (p.mode_step if mode else 0)
            policy.frames, policy.excluded_rows = [], 0
            policy.valid_sensor = np.array([True, False, True])
            policy._observe(reading)
            frame = policy.frames[0]
            self.assertEqual(policy.excluded_rows, 1)
            np.testing.assert_array_equal(frame["target"], reading[[0, 2]])
            np.testing.assert_array_equal(policy.seen, reading)
            recorded.append(frame)
        np.testing.assert_array_equal(recorded[0]["x"], recorded[1]["x"])
        self.assertFalse(np.array_equal(recorded[0]["target"], recorded[1]["target"]))

    def test_design_rejects_building_leakage_and_duplicate_cases(self):
        value = design()
        thermal.validate_design(value)
        value["validation"] = ["building_1/unseen_weather"]
        with self.assertRaisesRegex(ValueError, "disjoint buildings"):
            thermal.validate_design(value)
        value = design()
        value["train"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            thermal.validate_design(value)

    def test_train_only_scaling_reproducible_fit_and_export(self):
        value = design()
        rng = np.random.default_rng(91)
        x = rng.normal(size=(250, len(thermal.FEATURES))).astype(np.float32)
        physics = np.full(250, 295.)
        rows = [{"x": x, "physics": physics, "target": physics + .2 * x[:, 0]}]
        artifacts, info = thermal.fit_models(value, rows)
        indices = np.sort(np.random.default_rng(42).choice(250, 150, replace=False))
        np.testing.assert_allclose(artifacts["ridge"]["x_mean"], x[indices].astype(float).mean(axis=0))
        holdout_x = rng.normal(size=(80, len(thermal.FEATURES)))
        prediction = thermal.predict_residual(artifacts["ridge"], holdout_x)
        self.assertLess(np.abs(prediction - .2 * holdout_x[:, 0]).mean(), .001)
        repeated, _ = thermal.fit_models(value, rows)
        for name in artifacts:
            self.assertEqual(artifacts[name], repeated[name])
            restored = json.loads(json.dumps(artifacts[name]))
            np.testing.assert_array_equal(thermal.predict_residual(restored, holdout_x), thermal.predict_residual(artifacts[name], holdout_x))
            self.assertEqual(info[name]["fit_rows"], 150)
            self.assertLess(info[name]["export_max_abs_difference_k"], 1e-9)
        out = copy.deepcopy(artifacts["ridge"])
        out["biases"] = [[10000.]]
        np.testing.assert_array_equal(thermal.predict_residual(out, holdout_x), np.ones(80))

    def test_bad_dataset_or_cached_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "building_1--cold.npz"
            arrays = {"x": np.zeros((2, len(thermal.FEATURES))),
                      "target": np.full(2, 295.), "physics": np.full(2, 295.),
                      "persistence": np.full(2, 295.), "step": np.array([2, 3]), "zone": np.array([0, 0])}
            np.savez_compressed(path, **arrays)
            meta = {"rows": 2, "run_key": "key", "dataset_sha256": file_digest(path),
                    "case": "building_1/cold", "split": "validation", "dataset": str(path)}
            thermal.load_dataset(path, meta)
            atomic_json(path.with_suffix(".json"), meta)
            with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                thermal.collect_case({"id": "building_1/cold"}, "train", design(),
                                     {"data_directory": str(directory), "run_key": "key"})
            arrays["target"][0] = np.nan
            np.savez_compressed(path, **arrays)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                thermal.load_dataset(path, meta)


if __name__ == "__main__":
    unittest.main()
