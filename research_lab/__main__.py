"""Command-line entry point for the research workspace."""

import argparse
import json
from pathlib import Path
import sys

from . import project
from .storage import RESEARCH, ROOT, atomic_json, exclusive_lock, file_digest, read_json, relative


LEDGER = RESEARCH / "submissions"


def parse(argv):
    parser = argparse.ArgumentParser(prog="python -m research_lab")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("doctor", "bootstrap", "status"):
        commands.add_parser(name)
    normalize = commands.add_parser("normalize-scenario")
    normalize.add_argument("directory", type=Path)
    plan = commands.add_parser("plan")
    mode = plan.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true")
    mode.add_argument("--design", type=Path)
    plan.add_argument("--id")
    for name in ("resume", "evaluate", "compare", "decide", "export"):
        command = commands.add_parser(name)
        command.add_argument("round")
        command.add_argument("--candidate")
        if name in ("resume", "evaluate", "compare"):
            command.add_argument("stage", choices=("smoke", "pilot", "full", "development", "confirmation"))
        if name in ("resume", "evaluate"):
            command.add_argument("--workers", type=int)
            command.add_argument("--budget-seconds", type=int)
            command.add_argument("--max-new-jobs", type=int)
        if name == "decide":
            command.add_argument("--inconclusive", action="store_true")
        if name == "export":
            command.add_argument("--output", type=Path)
            command.add_argument("--better-than-b0", action="store_true",
                                 help="Export a candidate that beats B0 on complete development episodes")
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    for field in ("round", "stage", "policy", "scenario", "run_key"):
        worker.add_argument(field)
    for name in ("submission-message", "record-submission", "submit"):
        command = commands.add_parser(name)
        command.add_argument("notebook", type=Path)
        command.add_argument("--kernel", required=True)
        command.add_argument("--version", type=int, required=True)
        if name == "record-submission":
            command.add_argument("--ref", type=int, required=True)
        if name == "submit":
            command.add_argument("--output-file", required=True)
            command.add_argument("--rules-verified", action="store_true")
            command.add_argument("--remaining-quota", type=int, required=True)
            command.add_argument("--wait-seconds", type=int)
    sync = commands.add_parser("sync-score")
    sync.add_argument("--ref", type=int)
    sync.add_argument("--wait-seconds", type=int, default=0)
    return parser.parse_args(argv)


def _submission_state(records):
    with exclusive_lock(project.STATE_LOCK):
        state = read_json(project.STATE)
        pending = set(state["pending_submissions"])
        for record in records:
            submission_ref = record["submission_ref"]
            score = record.get("public_score")
            completed = str(record.get("status", "")).lower() in ("complete", "error", "failed", "cancelled")
            if completed or score is not None:
                pending.discard(submission_ref)
            else:
                pending.add(submission_ref)
            if not record.get("verified_public") or score is None:
                continue
            best = state["best_public"]
            if best is None or score < best["public_score"]:
                state["best_public"] = {key: record[key] for key in
                                        ("submission_ref", "notebook_version", "policy_sha256", "kernel", "public_score")}
            if record["policy_sha256"] == project.BASELINE_HASH:
                metadata = read_json(project.BASELINE_METADATA)
                verified = {"score": score, "source": "kaggle_verified", "submission_ref": submission_ref,
                            "notebook_version": record["notebook_version"], "kernel": record["kernel"]}
                if "verified_public_score" not in metadata or score < metadata["verified_public_score"]["score"]:
                    metadata["verified_public_score"] = verified
                    atomic_json(project.BASELINE_METADATA, metadata)
        state["pending_submissions"] = sorted(pending)
        atomic_json(project.STATE, state)


def execute(args):
    command = args.command
    if command == "doctor":
        result = project.doctor()
        return result, 0 if result["ready"] else 1
    if command == "bootstrap":
        return project.freeze_baseline(), 0
    if command == "normalize-scenario":
        from .scenarios import normalize_generated_paths

        changed = normalize_generated_paths(project.STARTER, args.directory)
        return {"directory": relative(args.directory), "changed": changed}, 0

    from . import rounds

    if command == "status":
        return rounds.status(), 0
    if command == "plan":
        created = rounds.new_round(read_json(args.design) if args.design else None, args.id, baseline=args.baseline)
        return {"id": created["id"], "path": relative(rounds.location(created["id"])),
                "stages": {name: len(stage["scenarios"]) for name, stage in created["stages"].items()}}, 0
    if command in ("resume", "evaluate"):
        stage = rounds.resume(args.round, args.stage, candidate=args.candidate,
                              workers=args.workers, budget_seconds=args.budget_seconds,
                              max_new_jobs=args.max_new_jobs)
        return {key: stage[key] for key in ("status", "completed_jobs", "expected_jobs", "attempts")}, (0 if stage["status"] == "complete" else 2)
    if command == "_worker":
        rounds.worker(args.round, args.stage, args.policy, args.scenario, args.run_key)
        return None, 0
    if command == "compare":
        return rounds.compare(args.round, args.stage, args.candidate), 0
    if command == "decide":
        decision = rounds.decide(args.round, args.candidate, args.inconclusive)
        return {"status": decision["status"], "reason": decision["reason"],
                "report": relative(rounds.location(args.round) / "report.md")}, 0

    from . import kaggle

    if command == "export":
        manifest = rounds.load_round(args.round)
        if args.better_than_b0 and (manifest["baseline"] or not args.candidate):
            raise ValueError("--better-than-b0 requires a research round and --candidate")
        name = "control" if manifest["baseline"] else args.candidate or manifest.get("confirmation_candidate")
        frozen = manifest["policies"].get(name)
        if not frozen:
            raise ValueError("Select a measured candidate with --candidate")
        if args.better_than_b0:
            comparison = rounds.compare(args.round, "development", name)
            baseline_name = "b0" if "b0" in manifest["policies"] else "control"
            baseline = manifest["policies"][baseline_name]
            scores = comparison["policies"]
            if (baseline["sha256"] != project.BASELINE_HASH or baseline["class"] != project.POLICY_CLASS
                    or not comparison["scored"] or comparison["steps"] != project.FULL_STEPS):
                raise ValueError("Export requires complete paired development episodes against B0")
            if scores[name]["local_proxy"] >= scores[baseline_name]["local_proxy"]:
                raise ValueError("The candidate did not improve on B0 in development")
        elif not manifest["baseline"]:
            decision = read_json(rounds.location(args.round) / "decision.json")
            if decision["status"] != "accepted" or decision["candidate"] != name:
                raise ValueError("Export requires the accepted candidate for this round")
        source = ROOT / frozen["path"]
        if file_digest(source) != frozen["sha256"]:
            raise ValueError("Frozen policy source no longer matches the measured hash")
        output = args.output or rounds.location(args.round) / "exports" / f"{name}.ipynb"
        result = kaggle.export_notebook(project.NOTEBOOK, source, frozen["class"], output)
        return {**result, "path": relative(output)}, 0
    if command == "submission-message":
        exported = kaggle.validate_export(args.notebook)
        return kaggle.submission_message(exported["policy_sha256"], args.kernel, args.version), 0
    if command == "record-submission":
        record = kaggle.record_submission(LEDGER, args.notebook, args.ref, args.kernel, args.version)
        _submission_state([record])
        return record, 0
    if command == "submit":
        settings = project.settings()["kaggle"]
        if settings["auto_submit"] is True:
            exported = kaggle.validate_export(args.notebook)
            policy_hash = exported["policy_sha256"]
            for path in rounds.ROUNDS.glob("*/decision.json"):
                decision = read_json(path)
                name = decision.get("candidate", "control")
                if decision["status"] in {"accepted", "baseline_measured"}:
                    measured = rounds.load_round(decision["round"])["policies"][name]
                    if measured["sha256"] == policy_hash:
                        break
            else:
                raise ValueError("Submit requires a policy accepted by the local research workflow")
        record = kaggle.submit_notebook(LEDGER, args.notebook, kernel=args.kernel, version=args.version,
                                        output_file=args.output_file, authorized=settings["auto_submit"] is True,
                                        rules_verified=args.rules_verified, remaining_quota=args.remaining_quota,
                                        wait_seconds=settings["wait_seconds"] if args.wait_seconds is None else args.wait_seconds)
        _submission_state([record])
        return record, 0
    records = kaggle.sync_submissions(LEDGER, submission_ref=args.ref, wait_seconds=args.wait_seconds)
    _submission_state(records)
    return records, 0


def main(argv=None):
    args = parse(argv)
    try:
        result, exit_code = execute(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        if args.command == "_worker":
            raise
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if result is not None:
        print(result if isinstance(result, str) else json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
