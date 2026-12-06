"""An accepted summary cannot bypass raw paired control evidence or B0."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research_lab import project, release_gate, rounds
from research_lab.storage import atomic_json, file_digest, read_json


class ReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(rounds, "ROUNDS", self.directory / "rounds"))
        self.enterContext(patch.object(project, "STATE", self.directory / "state.json"))
        self.enterContext(patch.object(project, "STATE_LOCK", self.directory / "state.lock"))
        self.environment = project.environment()
        self.enterContext(patch.object(project, "doctor", return_value={"ready": True, "environment": self.environment}))
        self.baseline = {"path": "research/policies/b0.py", "class": project.POLICY_CLASS, "sha256": project.BASELINE_HASH}
        atomic_json(project.STATE, {"baseline": self.baseline, "best_local": None,
                                    "active_rounds": {}, "pending_submissions": [], "best_public": None})

    def fixture(self, *, worse_control=False, candidate_reward=-90.):
        if worse_control:
            path = self.directory / "old_control.py"
            path.write_text("class OldControl:\n    pass\n", encoding="utf-8")
            control = {"path": str(path), "class": "OldControl", "sha256": file_digest(path)}
            state = read_json(project.STATE)
            state["best_local"] = {"policy": control, "round": "older-round"}
            atomic_json(project.STATE, state)
        candidate = self.directory / "candidate.py"
        candidate.write_text("class CandidatePolicy:\n    pass\n", encoding="utf-8")
        design = {
            "hypothesis": "Fixture", "mechanism": "Fixture", "intervention": "Fixture", "stop": "Fixture",
            "min_relative_improvement": .01, "max_relative_group_regression": .05,
            "max_scenario_regression": 1.,
            "candidates": {"candidate": {"path": str(candidate), "class": "CandidatePolicy"}},
            "scenario_config": {"splits": {"development": ["building_train_1/atlanta_2"],
                                             "confirmation": ["building_train_8/atlanta_1"]}},
        }
        manifest = rounds.new_round(design, "gate-test")
        manifest["policies"]["candidate"] = {"path": str(candidate), "class": "CandidatePolicy", "sha256": file_digest(candidate)}
        manifest["confirmation_candidate"] = "candidate"
        manifest["status"] = "closed"
        names = list(manifest["policies"])
        for stage_name in ("development", "confirmation"):
            stage = manifest["stages"][stage_name]
            stage.update(status="complete", environment=deepcopy(self.environment))
            for key, scenario, name, output in rounds._jobs(manifest, stage_name, names):
                reward = candidate_reward if name == "candidate" else (-120. if name == "control" and worse_control else -100.)
                atomic_json(output, {"run_key": key, "scenario_id": scenario["id"], "result": {
                    "total_steps": 8640, "total_reward": reward, "runtime_seconds": 1.,
                    "action_contract_passed": True, "action_steps_checked": 8640,
                    "truncated": False, "policy_diagnostics": {"guarded_steps": 0}}})
        rounds.save_round(manifest)
        atomic_json(rounds.location("gate-test") / "decision.json", {
            "round": "gate-test", "status": "accepted", "candidate": "candidate",
            "scores": {"forged_summary": "not trusted"}})
        return manifest

    def test_accepted_candidate_is_recomputed_and_exported(self):
        self.fixture()
        result = release_gate.review("gate-test")
        self.assertTrue(result["eligible"], result["issues"])
        self.assertEqual(result["stages"]["confirmation"]["relative_improvement_over_b0"], .1)
        output = self.directory / "release.ipynb"
        exported = release_gate.export("gate-test", output=output)
        self.assertEqual(exported["policy_sha256"], file_digest(self.directory / "candidate.py"))
        self.assertTrue(output.exists())
        self.assertTrue(output.with_suffix(".release.json").exists())

    def test_better_than_current_control_but_worse_than_b0_is_blocked(self):
        self.fixture(worse_control=True, candidate_reward=-110.)
        result = release_gate.review("gate-test")
        self.assertFalse(result["eligible"])
        self.assertTrue(all(stage["protocol_gates_passed"] for stage in result["stages"].values()))
        self.assertTrue(any("does not beat B0" in issue for issue in result["issues"]))
        output = self.directory / "blocked.ipynb"
        with self.assertRaisesRegex(ValueError, "export blocked"):
            release_gate.export("gate-test", output=output)
        self.assertFalse(output.exists())

    def test_forged_acceptance_does_not_override_worse_raw_results(self):
        self.fixture(candidate_reward=-101.)
        result = release_gate.review("gate-test")
        self.assertFalse(result["eligible"])
        self.assertFalse(result["stages"]["development"]["beats_b0"])

    def test_short_horizon_and_missing_results_are_blocked(self):
        manifest = self.fixture()
        manifest["stages"]["confirmation"]["steps"] = 288
        rounds.save_round(manifest)
        self.assertTrue(any("exactly 8640" in issue for issue in release_gate.review("gate-test")["issues"]))
        manifest["stages"]["confirmation"]["steps"] = 8640
        rounds.save_round(manifest)
        _, _, _, path = next(rounds._jobs(manifest, "confirmation", ["candidate"]))
        path.unlink()
        self.assertTrue(any("Missing" in issue for issue in release_gate.review("gate-test")["issues"]))

    def test_source_environment_and_fallback_changes_block(self):
        manifest = self.fixture()
        source = self.directory / "candidate.py"
        original = source.read_bytes()
        source.write_bytes(original + b"# changed\n")
        self.assertTrue(any("source was modified" in issue for issue in release_gate.review("gate-test")["issues"]))
        source.write_bytes(original)
        manifest["stages"]["confirmation"]["environment"]["python"] = "different"
        rounds.save_round(manifest)
        self.assertTrue(any("environment differs" in issue for issue in release_gate.review("gate-test")["issues"]))
        manifest["stages"]["confirmation"]["environment"] = deepcopy(self.environment)
        rounds.save_round(manifest)
        _, _, _, path = next(rounds._jobs(manifest, "confirmation", ["candidate"]))
        row = read_json(path)
        row["result"]["policy_diagnostics"]["guarded_steps"] = 1
        atomic_json(path, row)
        self.assertTrue(any("fallback occurred" in issue for issue in release_gate.review("gate-test")["issues"]))

    def test_prediction_report_never_unlocks_export(self):
        path = self.directory / "prediction.json"
        atomic_json(path, {"stage": "prediction-pilot", "prediction_gate_passed": True,
                           "validation_relative_mae_improvement": .95, "control_evaluated": False})
        self.assertFalse(release_gate.prediction_review(path)["eligible"])


if __name__ == "__main__":
    unittest.main()
