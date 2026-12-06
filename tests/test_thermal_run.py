import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_lab import thermal_run
from research_lab.storage import atomic_json, read_json


class ThermalExecutionTests(unittest.TestCase):
    def test_rejects_storage_outside_repository(self):
        with self.assertRaisesRegex(ValueError, "inside this repository"):
            thermal_run.prepare("unused", thermal_run.ROOT.parent / "outside", thermal_run.ROOT)

    def test_frozen_reference_checked_before_collection(self):
        design = {"coverage_ablation": {"ridge": {"path": "old-model.json", "sha256": "expected"}}}
        with patch.object(thermal_run, "read_json", return_value=design), \
             patch.object(thermal_run.thermal, "validate_design"), \
             patch.object(thermal_run.project, "doctor", return_value={"ready": True, "environment": {}}), \
             patch.object(thermal_run, "file_digest", side_effect=[thermal_run.project.BASELINE_HASH, "changed"]), \
             patch.object(thermal_run, "load_scenarios") as load:
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                thermal_run.prepare("design.json", thermal_run.ROOT, thermal_run.ROOT)
            load.assert_not_called()

    def test_collect_records_each_case_without_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            cases = {"train": [{"id": "a/weather"}], "validation": [{"id": "b/weather"}]}
            manifest = {"run_key": "frozen"}
            def collected(case, split, design, actual_manifest):
                return {"case": case["id"], "split": split, "rollout": {
                    "total_steps": 12, "action_contract_passed": True, "action_steps_checked": 12}}
            with patch.object(thermal_run, "prepare", return_value=({"steps_per_scenario": 12}, cases, manifest)), \
                 patch.object(thermal_run.thermal, "collect_case", side_effect=collected) as collect, \
                 patch.object(thermal_run.thermal, "train") as train:
                thermal_run.execute("collect", "unused", output, Path(tmp) / "data")
            self.assertEqual(collect.call_count, 2)
            train.assert_not_called()
            self.assertEqual(read_json(output / "progress.json")["completed_cases"], 2)
            self.assertEqual(len(read_json(output / "datasets.json")["datasets"]), 2)

    def test_incomplete_episode_is_not_committed_as_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            cases = {"train": [{"id": "a/weather"}], "validation": []}
            partial = {"rollout": {"total_steps": 11, "action_contract_passed": True, "action_steps_checked": 11}}
            with patch.object(thermal_run, "prepare", return_value=({"steps_per_scenario": 12}, cases, {"run_key": "frozen"})), \
                 patch.object(thermal_run.thermal, "collect_case", return_value=partial):
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    thermal_run.execute("collect", "unused", output, Path(tmp) / "data")
            self.assertFalse((output / "datasets.json").exists())

    def test_train_rejects_wrong_dataset_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            atomic_json(data / "a--weather.json", {"run_key": "other"})
            cases = {"train": [{"id": "a/weather"}], "validation": []}
            with patch.object(thermal_run, "prepare", return_value=({"steps_per_scenario": 12}, cases, {"run_key": "frozen"})), \
                 patch.object(thermal_run.thermal, "train") as train:
                with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
                    thermal_run.execute("train", "unused", Path(tmp) / "output", data)
            train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
