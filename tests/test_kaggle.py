import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_lab import kaggle
from research_lab.storage import atomic_json


TEMPLATE = Path(__file__).resolve().parents[1] / "notebook-mau.ipynb"
KERNEL = "team/smart-buildings"
VERSION = 3
REF = 12345
EXPECTED_B0_HASH = "43c20dde6ed3a8d9c8afa4736e16a4dbc4e7ec39b43496e60ff9ef0189b33f0b"


class KaggleTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.ledger = self.root / "ledger"
        baseline = json.loads(TEMPLATE.read_bytes())
        policy = self.root / "b0.py"
        policy.write_bytes("".join(baseline["cells"][2]["source"]).encode("utf-8"))
        self.export = self.root / "b0.ipynb"
        self.manifest = kaggle.export_notebook(TEMPLATE, policy, "HeatBalanceDispatchPolicy", self.export)
        self.description = kaggle.submission_message(self.manifest["policy_sha256"], KERNEL, VERSION)

    def test_export_keeps_original_source_hash(self):
        self.assertEqual(self.manifest["policy_sha256"], EXPECTED_B0_HASH)
        saved_manifest = json.loads(self.export.with_suffix(".json").read_bytes())
        self.assertEqual(saved_manifest, self.manifest)
        notebook = json.loads(self.export.read_bytes())
        self.assertFalse(notebook["metadata"]["kaggle"]["isInternetEnabled"])
        self.assertIsNone(self.manifest["output_file"])
        self.assertIsNone(self.manifest["kaggle_runtime_seconds"])
        notebook["cells"][2]["source"].append("\n# edited after evaluation\n")
        atomic_json(self.export, notebook)
        with self.assertRaisesRegex(ValueError, "hash"):
            kaggle.validate_export(self.export, expected_policy_sha256=EXPECTED_B0_HASH)

    def _cli(self, *args):
        if args[:2] == ("kernels", "pull"):
            self.assertEqual(args[2], f"{KERNEL}/{VERSION}")
            destination = Path(args[4])
            (destination / "pulled.ipynb").write_bytes(self.export.read_bytes())
            atomic_json(destination / "kernel-metadata.json", {
                "enable_internet": False,
                "is_private": True,
                "competition_sources": [kaggle.COMPETITION],
            })
            return "Notebook downloaded\n"
        if args[:2] == ("kernels", "files"):
            return "name,size,creationDate\npractice-output,5,2026-12-02\n"
        if args[:2] == ("competitions", "submission-limits"):
            return "Submissions today: 0\nLifetime submissions: 1\nRemaining today: 1\n"
        if args[:2] == ("competitions", "submissions"):
            return "ref,status,description\n199,SubmissionStatus.COMPLETE,older experiment\n"
        if args[:2] == ("competitions", "submission"):
            self.assertEqual(args[2], str(REF))
            return (
                f"Submission Ref:  {REF}\nStatus:          COMPLETE\n"
                "Public Score:    0.008\nPrivate Score:\n"
                f"Description:     {self.description}\nSubmission Date: 2026-12-02 08:30:00\n"
            )
        if args[:2] == ("competitions", "submit"):
            self.assertEqual(args[2:], (
                kaggle.COMPETITION, "-k", KERNEL, "-v", str(VERSION), "-f", "practice-output",
                "-m", self.description,
            ))
            return f"Submission ref: {REF}\n"
        raise AssertionError(args)

    def test_manual_ref_requires_identity_before_score_attribution(self):
        record = kaggle.record_submission(self.ledger, self.export, REF, KERNEL, VERSION)
        self.assertEqual(record["submission_message"], self.description)
        self.assertEqual(record["status"], "PENDING")
        with patch.object(kaggle, "_run", side_effect=self._cli):
            row, = kaggle.sync_submissions(self.ledger)
        self.assertEqual(row["public_score"], 0.008)
        self.assertTrue(row["verified_public"])
        self.assertTrue(row["target_beaten"])

    def test_manual_ref_with_different_description_remains_unverified(self):
        kaggle.record_submission(self.ledger, self.export, REF, KERNEL, VERSION)
        self.description = "older unknown notebook"
        with patch.object(kaggle, "_run", side_effect=self._cli) as cli:
            row, = kaggle.sync_submissions(self.ledger)
        self.assertEqual(row["public_score"], 0.008)
        self.assertFalse(row["verified_public"])
        self.assertFalse(row["target_beaten"])
        self.assertEqual(cli.call_count, 1)

    def _submit(self, **kwargs):
        options = {
            "kernel": KERNEL,
            "version": VERSION,
            "output_file": "practice-output",
            "authorized": True,
            "rules_verified": True,
            **kwargs,
        }
        return kaggle.submit_notebook(self.ledger, self.export, **options)

    def test_submission_checks_authorization_and_does_not_retry_a_ref(self):
        with patch.object(kaggle, "_run", side_effect=self._cli) as cli:
            with self.assertRaisesRegex(ValueError, "authorization"):
                self._submit(authorized=False)
            cli.assert_not_called()
            row = self._submit(wait_seconds=1)
            with self.assertRaisesRegex(ValueError, "already have a recorded submission"):
                self._submit()
        submit_calls = [call for call in cli.call_args_list if call.args[:2] == ("competitions", "submit")]
        self.assertEqual(len(submit_calls), 1)
        self.assertTrue(row["verified_public"])

    def test_uncertain_attempt_is_reconciled_by_description(self):
        def offline_submit(*args):
            if args[:2] == ("competitions", "submit"):
                raise RuntimeError("response was lost")
            return self._cli(*args)

        with patch.object(kaggle, "_run", side_effect=offline_submit):
            with self.assertRaisesRegex(RuntimeError, "response was lost"):
                self._submit()
            with self.assertRaisesRegex(RuntimeError, "previous submission"):
                self._submit()
        self.assertTrue((self.ledger / kaggle.ATTEMPT_FILE).exists())

        def online_submit(*args):
            if args[:2] == ("competitions", "submissions"):
                return f"ref,status,description\n{REF},SubmissionStatus.COMPLETE,{self.description}\n"
            return self._cli(*args)

        with patch.object(kaggle, "_run", side_effect=online_submit):
            row, = kaggle.sync_submissions(self.ledger)
        self.assertEqual(row["submission_ref"], REF)
        self.assertTrue(row["verified_public"])
        self.assertFalse((self.ledger / kaggle.ATTEMPT_FILE).exists())
