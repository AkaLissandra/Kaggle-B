"""Build offline notebooks and track public scores for exact Kaggle versions."""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .storage import atomic_json, digest, exclusive_lock, read_json, timestamp

COMPETITION = "neurips-2026-smart-buildings"
COMPETITION_ID = 157303
PUBLIC_TARGET = 0.00953
TERMINAL_STATUSES = {"COMPLETE", "ERROR", "CANCELED", "CANCELLED"}
ATTEMPT_FILE = "submission-attempt.json"

_SETUP = f"""\
import sys
from pathlib import Path

roots = [
    Path('/kaggle/input/competitions/{COMPETITION}'),
    Path('/kaggle/input/{COMPETITION}'),
]
DATA_ROOT = next((root for root in roots if
                  (root / 'smart_buildings').is_dir() and
                  (root / 'kaggle_evaluation').is_dir()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))
"""


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def _code(notebook: dict) -> list[str]:
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


def _gateway(policy_class: str) -> str:
    return f"""\
from kaggle_evaluation import smart_buildings_inference_server

class SubmissionPolicy({policy_class}, smart_buildings_inference_server.Policy):
    pass

smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
    competition_data_folder=str(DATA_ROOT),
)
"""


def export_notebook(
    source_notebook: Path, policy_path: Path, policy_class: str, output: Path
) -> dict:
    """Export a submission notebook without importing the local policy or SDK."""
    if output.suffix != ".ipynb" or output.resolve() == source_notebook.resolve():
        raise ValueError("Choose a new .ipynb output path away from the template")
    source_bytes = source_notebook.read_bytes()
    template_metadata = json.loads(source_bytes)["metadata"]
    competition_source = {"sourceType": "competition", "sourceId": COMPETITION_ID}
    if competition_source not in template_metadata["kaggle"]["dataSources"]:
        raise ValueError("Template does not attach the expected Kaggle competition")
    policy_bytes = policy_path.read_bytes()
    policy_code = policy_bytes.decode("utf-8")
    policy_definitions = ast.parse(policy_code, filename=policy_path.name)
    if policy_class == "SubmissionPolicy" or not any(
        isinstance(node, ast.ClassDef) and node.name == policy_class
        for node in policy_definitions.body
    ):
        raise ValueError("The selected policy must be a top-level class in the policy file")
    compile(policy_code, policy_path.name, "exec")
    policy_hash = digest(policy_bytes)
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "metadata": {
            "kernelspec": template_metadata["kernelspec"],
            "language_info": {"name": "python"},
            "kaggle": {
                "dataSources": [competition_source],
                "isInternetEnabled": False,
                "isGpuEnabled": False,
                "language": "python",
                "sourceType": "notebook",
            },
            "smart_buildings_research": {
                "policy_class": policy_class,
                "policy_sha256": policy_hash,
                "template_sha256": digest(source_bytes),
            },
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Smart Buildings submission\n",
                    f"Policy `{policy_class}` · SHA-256 `{policy_hash}`\n",
                ],
            },
            _code_cell(_SETUP),
            _code_cell(policy_code),
            _code_cell(_gateway(policy_class)),
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, notebook)
    manifest = validate_export(output, expected_policy_sha256=policy_hash)
    atomic_json(output.with_suffix(".json"), manifest)
    return manifest


def validate_export(output: Path, *, expected_policy_sha256: str | None = None) -> dict:
    """Check the embedded policy, adapter, and configured data source."""
    data = output.read_bytes()
    notebook = json.loads(data)
    metadata = notebook["metadata"]
    research = metadata["smart_buildings_research"]
    kaggle = metadata["kaggle"]
    code_cells = _code(notebook)
    if len(code_cells) != 3 or code_cells[0] != _SETUP or code_cells[2] != _gateway(
        research["policy_class"]
    ):
        raise ValueError("Export does not contain the expected gateway and policy cells")
    if kaggle["isInternetEnabled"] is not False or kaggle["dataSources"] != [
        {"sourceType": "competition", "sourceId": COMPETITION_ID}
    ]:
        raise ValueError("Export must be offline with the competition data attached")
    for index, source in enumerate(code_cells, 1):
        compile(source, f"{output.name}:code:{index}", "exec")
    policy_hash = digest(code_cells[1].encode("utf-8"))
    if policy_hash != research["policy_sha256"] or (
        expected_policy_sha256 is not None and policy_hash != expected_policy_sha256
    ):
        raise ValueError("Exported policy hash does not match its run or source")
    return {
        "competition": COMPETITION,
        "competition_id": COMPETITION_ID,
        "notebook": output.name,
        "notebook_sha256": digest(data),
        "policy_class": research["policy_class"],
        "policy_sha256": policy_hash,
        "template_sha256": research["template_sha256"],
        "internet_enabled": False,
        "runtime_limit_hours": 9,
        "kaggle_runtime_seconds": None,
        "gateway_execution": "unverified",
        "output_file": None,
    }


def _run(*args: str) -> str:
    installed = Path(sys.executable).with_name("kaggle.exe" if os.name == "nt" else "kaggle")
    executable = str(installed) if installed.is_file() else shutil.which("kaggle")
    if executable is None:
        raise RuntimeError("Install the official Kaggle CLI in this environment or add it to PATH")
    # Never echo raw process output or credentials on failure.
    operation = " ".join(args[:2])
    try:
        result = subprocess.run(
            [executable, *args],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=45,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Kaggle CLI could not complete {operation}: {type(error).__name__}"
        ) from None
    if result.returncode:
        raise RuntimeError(
            f"Kaggle CLI {operation} exited {result.returncode}. "
            "Check CLI version, authentication, competition access, and connectivity."
        )
    return result.stdout


def _kernel_version(kernel: str, version: int) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9_-]*", kernel):
        raise ValueError("Specify a Kaggle kernel as owner/notebook-slug")
    if version <= 0:
        raise ValueError("Specify a positive, exact notebook version")
    return f"{kernel.lower()}/{version}"


def submission_message(policy_sha256: str, kernel: str, version: int) -> str:
    """Return a stable description a manual submission can opt into."""
    version_ref = _kernel_version(kernel, version)
    return "sb:" + digest(f"{COMPETITION}/{version_ref}/{policy_sha256}".encode("ascii"))


def _verified_kernel(export_path: Path, kernel: str, version: int) -> float | None:
    with tempfile.TemporaryDirectory(prefix="smart-buildings-kernel-") as directory:
        destination = Path(directory)
        _run("kernels", "pull", _kernel_version(kernel, version), "-p", directory, "-m")
        metadata = read_json(destination / "kernel-metadata.json")
        notebooks = list(destination.glob("*.ipynb"))
        if len(notebooks) != 1:
            raise ValueError("Kaggle did not return a single notebook for the requested version")
        pulled = read_json(notebooks[0])
        if _code(pulled) != _code(read_json(export_path)):
            raise ValueError("Kaggle's exact-version executable cells differ from this export")
        if str(metadata.get("enable_internet")).lower() != "false":
            raise ValueError("The Kaggle version must have Internet disabled")
        if str(metadata.get("is_private")).lower() != "true":
            raise ValueError("Use a private team notebook for unreleased research code")
        if COMPETITION not in metadata.get("competition_sources", []):
            raise ValueError("The Kaggle version has no Smart Buildings competition data attachment")
        execution = pulled["metadata"].get("papermill", {})
        duration = execution.get("duration")
        if (
            execution.get("end_time") and execution.get("exception") is None
            and type(duration) in (int, float) and math.isfinite(duration) and duration > 0
        ):
            return float(duration)
        return None


def _identity(export_path: Path, kernel: str, version: int) -> dict:
    version_ref = _kernel_version(kernel, version)
    export = validate_export(export_path)
    return {
        "competition": COMPETITION,
        "kernel": version_ref.rsplit("/", 1)[0],
        "notebook_version": version,
        "notebook_sha256": export["notebook_sha256"],
        "policy_sha256": export["policy_sha256"],
        "submission_message": submission_message(export["policy_sha256"], kernel, version),
    }


def _create_record(identity: dict, submission_ref: int, origin: str) -> dict:
    return {
        **identity,
        "submission_ref": submission_ref,
        "submission_origin": origin,
        "recorded_at": timestamp(),
        "kaggle_runtime_seconds": None,
        "status": "PENDING",
        "public_score": None,
        "identity_verified": origin == "kaggle_cli_submit",
        "verified_public": False,
        "target_beaten": False,
    }


def record_submission(
    ledger_dir: Path, export_path: Path, submission_ref: int, kernel: str, version: int
) -> dict:
    """Register the operator's exact notebook version and Kaggle submission ref."""
    if submission_ref <= 0:
        raise ValueError("The Kaggle submission ref must be a positive number")
    identity = _identity(export_path, kernel, version)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(ledger_dir / ".lock"):
        path = ledger_dir / f"{submission_ref}.json"
        if path.exists():
            existing = read_json(path)
            if any(existing.get(key) != value for key, value in identity.items()):
                raise ValueError("The submission ref is already bound to a different export")
            return existing
        record = _create_record(identity, submission_ref, "operator_recorded")
        record["export_path"] = Path(os.path.relpath(export_path, ledger_dir)).as_posix()
        atomic_json(path, record)
        return record


def _submission_rows() -> list[dict]:
    output = _run("competitions", "submissions", COMPETITION, "-v", "-q", "--page-size", "200")
    if output.strip() == "No submissions found":
        return []
    reader = csv.DictReader(io.StringIO(output))
    if not {"ref", "status", "description"}.issubset(reader.fieldnames or ()):
        raise RuntimeError("Kaggle CLI did not return the expected submission CSV")
    rows = list(reader)
    for row in rows:
        row["status"] = row["status"].rsplit(".", 1)[-1].upper()
    return rows


def _submission_details(submission_ref: int) -> dict:
    output = _run("competitions", "submission", str(submission_ref))
    details = dict(
        (match[1], match[2].strip())
        for match in re.finditer(r"^([A-Za-z ]+):[^\S\n]*([^\n]*)$", output, re.MULTILINE)
    )
    if details.get("Submission Ref") != str(submission_ref) or not details.get("Status"):
        raise RuntimeError("Kaggle CLI did not return the requested submission details")
    return details


def _reconcile_attempt(ledger_dir: Path, rows: list[dict]) -> None:
    attempt_path = ledger_dir / ATTEMPT_FILE
    attempt = read_json(attempt_path)
    identity = attempt["identity"]
    refs = [int(row["ref"]) for row in rows if row["description"] == identity["submission_message"]]
    if len(refs) == 1:
        path = ledger_dir / f"{refs[0]}.json"
        if path.exists():
            existing = read_json(path)
            if any(existing.get(key) != value for key, value in identity.items()):
                raise ValueError("The recovered Kaggle ref is bound to a different export")
        else:
            record = _create_record(identity, refs[0], "kaggle_cli_submit")
            record.update(
                output_file=attempt["output_file"],
                kaggle_runtime_seconds=attempt["kaggle_runtime_seconds"],
            )
            atomic_json(path, record)
        attempt_path.unlink()
    elif len(refs) > 1:
        raise RuntimeError("More than one Kaggle submission matches the open attempt")


def _verify_recorded_identity(ledger_dir: Path, record: dict, details: dict) -> None:
    if details.get("Description") != record["submission_message"]:
        return
    export_path = ledger_dir / record["export_path"]
    identity = _identity(export_path, record["kernel"], record["notebook_version"])
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("The recorded export changed since the reference was registered")
    record["kaggle_runtime_seconds"] = _verified_kernel(
        export_path, record["kernel"], record["notebook_version"]
    )
    record["identity_verified"] = True


def _settled(record: dict) -> bool:
    status = record["status"]
    return status in TERMINAL_STATUSES and (status != "COMPLETE" or record["public_score"] is not None)


def _sync(ledger_dir: Path, submission_ref: int | None) -> list[dict]:
    with exclusive_lock(ledger_dir / ".lock"):
        if (ledger_dir / ATTEMPT_FILE).exists():
            _reconcile_attempt(ledger_dir, _submission_rows())
        if submission_ref is None:
            paths = sorted(path for path in ledger_dir.glob("*.json") if path.stem.isdecimal())
        else:
            path = ledger_dir / f"{submission_ref}.json"
            if not path.exists():
                raise ValueError(f"Record Kaggle submission {submission_ref} before syncing it")
            paths = [path]
        records = []
        for path in paths:
            record = read_json(path)
            if submission_ref is None and _settled(record):
                records.append(record)
                continue
            details = _submission_details(record["submission_ref"])
            status = details["Status"].upper()
            score_text = details.get("Public Score", "")
            score = float(score_text) if status == "COMPLETE" and score_text else None
            if score is not None and (not math.isfinite(score) or score < 0):
                raise ValueError("Kaggle returned an invalid public score")
            if not record["identity_verified"]:
                _verify_recorded_identity(ledger_dir, record, details)
            confirmed = record["identity_verified"] and score is not None
            record.update(
                status=status,
                public_score=score,
                score_source="kaggle_submission" if score is not None else None,
                verified_public=confirmed,
                target_beaten=confirmed and score < PUBLIC_TARGET,
                kaggle_submission_date=details.get("Submission Date"),
                checked_at=timestamp(),
            )
            atomic_json(path, record)
            records.append(record)
        return records


def sync_submissions(
    ledger_dir: Path, *, submission_ref: int | None = None, wait_seconds: int = 0
) -> list[dict]:
    """Read Kaggle status until the requested wait ends or all refs finish."""
    if wait_seconds < 0:
        raise ValueError("Wait must be non-negative")
    if not ledger_dir.exists() and submission_ref is None:
        return []
    ledger_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait_seconds
    while True:
        records = _sync(ledger_dir, submission_ref)
        remaining = deadline - time.monotonic()
        if remaining <= 0 or all(_settled(record) for record in records):
            return records
        time.sleep(min(15, remaining))


def submit_notebook(
    ledger_dir: Path,
    export_path: Path,
    *,
    kernel: str,
    version: int,
    output_file: str,
    authorized: bool,
    rules_verified: bool,
    remaining_quota: int | None = None,
    wait_seconds: int = 0,
) -> dict:
    """Submit a private notebook version whose code and output are verified."""
    if authorized is not True or rules_verified is not True:
        raise ValueError("Submission needs explicit team authorization and verified competition rules/data")
    if (remaining_quota is not None and remaining_quota <= 0) or wait_seconds < 0:
        raise ValueError("Submission needs remaining quota and a non-negative wait")
    if not output_file or output_file.startswith(("-", "/")) or "\\" in output_file or ".." in output_file.split("/"):
        raise ValueError("Specify the submission output path verified from Kaggle Data and the notebook version")
    identity = _identity(export_path, kernel, version)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    attempt_path = ledger_dir / ATTEMPT_FILE
    with exclusive_lock(ledger_dir / ".lock"):
        rows = _submission_rows()
        if attempt_path.exists():
            _reconcile_attempt(ledger_dir, rows)
            if attempt_path.exists():
                raise RuntimeError("A previous submission has no confirmed ref. Reconcile it on Kaggle before retrying.")
        if any(row["description"] == identity["submission_message"] for row in rows):
            raise ValueError("Kaggle already lists a submission for this exact version and policy")
        if any(row["status"] not in TERMINAL_STATUSES for row in rows):
            raise ValueError("Wait for the pending Kaggle submissions for this team to finish")
        for path in ledger_dir.glob("*.json"):
            if not path.stem.isdecimal():
                continue
            record = read_json(path)
            if record["submission_message"] == identity["submission_message"]:
                raise ValueError("This notebook version and policy already have a recorded submission")
            if record["status"] not in TERMINAL_STATUSES:
                raise ValueError("Sync the pending submission in the team ledger before submitting")
        duration = _verified_kernel(export_path, kernel, version)
        if duration is not None and duration > 9 * 3600:
            raise ValueError("The measured notebook runtime exceeds Kaggle's nine-hour limit")
        files = _run("kernels", "files", _kernel_version(kernel, version), "-v", "--page-size", "200")
        reader = csv.DictReader(io.StringIO(files))
        if "name" not in (reader.fieldnames or ()) or not any(row["name"] == output_file for row in reader):
            raise ValueError("The specified output is absent from this exact Kaggle notebook version")
        limits = _run("competitions", "submission-limits", COMPETITION)
        quota = re.search(r"^Remaining today: (\d+)\b", limits, re.MULTILINE)
        if quota is None or int(quota[1]) <= 0:
            raise ValueError("Kaggle did not report a positive remaining team quota")

        atomic_json(attempt_path, {
            "identity": identity,
            "output_file": output_file,
            "kaggle_runtime_seconds": duration,
            "started_at": timestamp(),
        })
        output = _run(
            "competitions", "submit", COMPETITION, "-k", identity["kernel"], "-v",
            str(version), "-f", output_file, "-m", identity["submission_message"],
        )
        match = re.search(r"^Submission ref:\s*(\d+)\s*$", output, re.MULTILINE | re.IGNORECASE)
        if match is None:
            raise RuntimeError("Kaggle did not return a ref. Sync the open submission attempt before retrying.")
        ref = int(match[1])
        record = _create_record(identity, ref, "kaggle_cli_submit")
        record.update(output_file=output_file, kaggle_runtime_seconds=duration)
        atomic_json(ledger_dir / f"{ref}.json", record)
        attempt_path.unlink()
    if wait_seconds:
        return sync_submissions(ledger_dir, submission_ref=ref, wait_seconds=wait_seconds)[0]
    return record
