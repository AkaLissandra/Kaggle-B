"""Lifecycle checks using isolated, deterministic results for the scheduler."""

import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from research_lab import kaggle, project, rounds
from research_lab.__main__ import execute, parse
from research_lab.storage import atomic_json, file_digest, read_json


class RoundTests(TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(directory)
        state = self.directory / "state.json"
        self.enterContext(patch.object(project, "STATE", state))
        self.enterContext(patch.object(project, "STATE_LOCK", self.directory / "state.lock"))
        self.enterContext(patch.object(project, "BASELINE_METADATA", self.directory / "b0.json"))
        self.enterContext(patch.object(project, "B0", self.directory / "b0.py"))
        self.enterContext(patch.object(rounds, "ROUNDS", self.directory / "rounds"))
        self.enterContext(patch.object(rounds, "CACHE", self.directory / "cache"))
        self.enterContext(patch.object(project, "doctor", return_value={
            "ready": True, "environment": {"profile": "test", "numeric_threads": {}},
        }))
        project.freeze_baseline()

    @staticmethod
    def make_result(key, scenario, steps, reward):
        return {"run_key": key, "scenario_id": scenario["id"], "result": {
            "total_steps": steps, "total_reward": reward, "action_contract_passed": True,
            "action_steps_checked": steps, "runtime_seconds": 1, "truncated": False,
        }}

    def simulate(self, round_data, stage_name, jobs, *_):
        steps = round_data["stages"][stage_name]["steps"]
        for key, scenario, policy, output in jobs:
            atomic_json(output, self.make_result(key, scenario, steps, -9 if policy == "control" else -8))
        return {"reused": 0, "executed": len(jobs), "stopped_for_budget": False}

    def test_resumes_without_recomputing_equivalent_jobs(self):
        rounds.new_round(None, "first", baseline=True)
        with patch.object(rounds, "_execute", side_effect=self.simulate):
            self.assertEqual(rounds.resume("first", "smoke")["completed_jobs"], 2)
        rounds.new_round(None, "second", baseline=True)
        with patch.object(rounds.subprocess, "Popen", side_effect=AssertionError("must reuse")):
            same_round = rounds.resume("first", "smoke")
            next_round = rounds.resume("second", "smoke")
        for stage in (same_round, next_round):
            self.assertEqual(stage["status"], "complete")
            self.assertEqual(stage["attempts"][-1]["reused"], 2)
            self.assertEqual(stage["attempts"][-1]["executed"], 0)

    def test_refuses_missing_or_wrong_steps(self):
        rounds.new_round(None, "baseline", baseline=True)
        with patch.object(rounds, "_execute", side_effect=self.simulate):
            rounds.resume("baseline", "pilot")
        manifest = rounds.load_round("baseline")
        key, scenario, _, output = next(rounds._jobs(manifest, "pilot", ["control"]))
        atomic_json(output, self.make_result(key, scenario, 8639, -9))
        with self.assertRaisesRegex(ValueError, "Wrong step count"):
            rounds.compare("baseline", "pilot")
        output.unlink()
        with self.assertRaisesRegex(ValueError, "Missing 1 measurements"):
            rounds.compare("baseline", "pilot")

    def test_candidate_round_uses_predeclared_design_and_promotes(self):
        candidate = self.directory / "candidate.py"
        design = {"hypothesis": "Candidate reduces losses", "mechanism": "Fixture", "intervention": "Fixture",
                  "stop": "Stop after confirmation", "min_relative_improvement": 0.05,
                  "max_relative_group_regression": 0.02,
                  "candidates": {"test": {"path": str(candidate), "class": "TestPolicy"}},
                  "scenario_config": {"splits": {
                      "development": ["building_train_1/atlanta_2"],
                      "confirmation": ["building_train_8/atlanta_1"],
                  }}}
        rounds.new_round(design, "candidate")
        self.assertFalse(candidate.exists())
        candidate.write_text("class TestPolicy:\n    pass\n", encoding="utf-8")
        frozen = self.directory / "frozen" / "test.py"
        frozen.parent.mkdir()
        frozen.write_bytes(candidate.read_bytes())
        with patch.object(project, "freeze_policy", return_value={
            "path": frozen.as_posix(), "class": "TestPolicy", "sha256": file_digest(frozen),
        }), patch.object(rounds, "_execute", side_effect=self.simulate):
            with self.assertRaisesRegex(ValueError, "no frozen measurements"):
                rounds.resume("candidate", "confirmation")
            rounds.resume("candidate", "smoke")
            output = self.directory / "candidate.ipynb"
            export = parse(["export", "candidate", "--candidate", "test",
                            "--better-than-b0", "--output", str(output)])
            with self.assertRaisesRegex(ValueError, "no measured results"):
                execute(export)
            self.assertFalse(output.exists())
            rounds.resume("candidate", "development")
            execute(export)
            kaggle.validate_export(output, expected_policy_sha256=file_digest(frozen))
            rounds.resume("candidate", "confirmation")
            decision = rounds.decide("candidate")
            rounds.new_round(design, "with-promoted-control")
            rounds.resume("with-promoted-control", "smoke")
            rounds.resume("with-promoted-control", "development")
            tied_output = self.directory / "tied-with-b0.ipynb"
            with self.assertRaisesRegex(ValueError, "did not improve on B0"):
                execute(parse(["export", "with-promoted-control", "--candidate", "test",
                               "--better-than-b0", "--output", str(tied_output)]))
            self.assertFalse(tied_output.exists())
        self.assertEqual(decision["status"], "accepted")
        self.assertEqual(read_json(project.STATE)["best_local"]["policy"]["sha256"], file_digest(frozen))
        self.assertEqual(rounds.load_round("candidate")["status"], "closed")
