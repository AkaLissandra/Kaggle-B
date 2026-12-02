"""Plan, execute, and close experiments with paired, reproducible rollouts."""

from datetime import datetime, timezone
from math import isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep
from uuid import uuid4

from . import project
from .scenarios import load_scenarios, validate_disjoint
from .storage import (
    CACHE, RESEARCH, ROOT, STARTER, atomic_bytes, atomic_json, exclusive_lock,
    file_digest, identifier, object_digest, read_json, relative, timestamp,
)


ROUNDS = RESEARCH / "rounds"
BASELINE_STAGES = ("smoke", "pilot", "full")
RESEARCH_STAGES = ("smoke", "development", "confirmation")


def location(round_id):
    return ROUNDS / identifier(round_id)


def load_round(round_id):
    return read_json(location(round_id) / "manifest.json")


def save_round(round_data):
    atomic_json(location(round_data["id"]) / "manifest.json", round_data)


def new_round(design, round_id=None, *, baseline=False):
    round_id = round_id or (datetime.now(timezone.utc).strftime("r-%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    path = location(round_id)
    state = read_json(project.STATE)
    control = (state["best_local"] or {"policy": state["baseline"]})["policy"]
    if baseline:
        control = state["baseline"]
        design = {"hypothesis": "Reproduce the notebook B0 and measure local performance",
                  "control": control}
        stages = {"smoke": load_scenarios(STARTER, "pilot"),
                  "pilot": load_scenarios(STARTER, "pilot")[:1],
                  "full": load_scenarios(STARTER, "full")}
    else:
        design = dict(design)
        for name in ("hypothesis", "mechanism", "intervention", "stop"):
            if not isinstance(design.get(name), str) or not design[name].strip():
                raise ValueError(f"Design requires nonempty {name}")
        _verify_thresholds(design)
        candidates = design.get("candidates")
        if not isinstance(candidates, dict) or not 1 <= len(candidates) <= 3:
            raise ValueError("Design requires one to three named candidates")
        for name, policy in candidates.items():
            if identifier(name) in ("b0", "control"):
                raise ValueError(f"Reserved policy name: {name}")
            if (not isinstance(policy, dict) or not isinstance(policy.get("path"), str)
                    or not isinstance(policy.get("class"), str) or not policy["class"].isidentifier()):
                raise ValueError(f"Candidate {name} requires a policy path and Python class name")
            policy["path"] = relative(ROOT / policy["path"])
        scenario_config = design.get("scenario_config", {})
        development = load_scenarios(STARTER, design.get("development_split", "development"), scenario_config)
        confirmation = load_scenarios(STARTER, design.get("confirmation_split", "confirmation"), scenario_config)
        validate_disjoint(development, confirmation)
        default_smoke = [item for item in load_scenarios(STARTER, "pilot")
                         if item["id"] in {case["id"] for case in development}]
        stages = {"smoke": default_smoke or development[:2], "development": development,
                  "confirmation": confirmation}
        design["control"] = control
    settings = project.settings()["local"]
    epoch = timestamp()
    stage_records = {
        name: {"steps": settings["smoke_steps"] if name == "smoke" else project.FULL_STEPS,
               "scenarios": [_scenario_record(item) for item in items], "status": "planned"}
        for name, items in stages.items()
    }
    design["local_budget"] = dict(settings)
    design["stage_scenarios"] = {name: [case["id"] for case in stage["scenarios"]]
                                 for name, stage in stage_records.items()}
    round_data = {
        "id": round_id, "created_at": epoch, "status": "planned", "baseline": baseline,
        "simulator_sha256": project.simulator_fingerprint(),
        "adapter_sha256": project.text_digest(Path(__file__).with_name("simulator.py")),
        "stages": stage_records, "policies": {"control": control},
        "design_sha256": object_digest(design),
    }
    if control["sha256"] != state["baseline"]["sha256"] or control["class"] != state["baseline"]["class"]:
        round_data["policies"]["b0"] = state["baseline"]
    with exclusive_lock(project.STATE_LOCK):
        path.mkdir(parents=True, exist_ok=False)
        atomic_json(path / "design.json", design)
        save_round(round_data)
        state = read_json(project.STATE)
        state["active_rounds"][round_id] = relative(path / "manifest.json")
        atomic_json(project.STATE, state)
    return round_data


def _verify_thresholds(design):
    bounds = {"min_relative_improvement": 0, "max_relative_group_regression": 0}
    if "max_scenario_regression" in design:
        bounds["max_scenario_regression"] = 0
    for key, lower in bounds.items():
        value = design.get(key)
        if type(value) not in (int, float) or not isfinite(value) or value < lower:
            raise ValueError(f"Design requires finite, nonnegative {key}")


def _scenario_record(item):
    record = dict(item)
    for key in ("building", "weather"):
        identifier(record[key])
    if record["steps"] != project.FULL_STEPS:
        raise ValueError(f"Unexpected configured horizon for {record['id']}: {record['steps']}")
    record["directory"] = relative(record["directory"])
    record["weather_path"] = relative(record["weather_path"])
    record["input_sha256"] = _input_hash(record)
    return record


def _input_hash(scenario):
    directory = ROOT / scenario["directory"]
    return object_digest({
        "weather": project.text_digest(ROOT / scenario["weather_path"]),
        **{name: project.text_digest(directory / name) for name in ("config.gin", "config.yaml")},
        **{name: file_digest(directory / name) for name in ("floor_plan.npy", "zone_map.npy")},
    })


def _design(round_data):
    design = read_json(location(round_data["id"]) / "design.json")
    if object_digest(design) != round_data["design_sha256"]:
        raise ValueError("Design changed after planning. Create a new round for a changed design")
    return design


def _jobs(round_data, stage_name, policy_names):
    stage = round_data["stages"][stage_name]
    for policy_name in policy_names:
        policy = round_data["policies"][policy_name]
        for scenario in stage["scenarios"]:
            key = object_digest({
                "simulator": round_data["simulator_sha256"], "adapter": round_data["adapter_sha256"],
                "environment": stage["environment"], "policy": policy["sha256"], "class": policy["class"],
                "scenario": scenario["id"], "data": scenario["input_sha256"], "seed": scenario["seed"],
                "steps": stage["steps"],
            })
            output = (location(round_data["id"]) / "results" / stage_name / policy_name /
                      scenario["building"] / (scenario["weather"] + ".json"))
            yield key, scenario, policy_name, output


def _validated(path, key, scenario, steps):
    record = read_json(path)
    if record["run_key"] != key or record["scenario_id"] != scenario["id"]:
        raise ValueError(f"Result provenance mismatch: {path}")
    result = record["result"]
    if (type(result["total_steps"]) is not int or result["total_steps"] != steps or result.get("truncated")
            or result["action_contract_passed"] is not True or type(result["action_steps_checked"]) is not int
            or result["action_steps_checked"] != steps
            or any(type(result[field]) not in (int, float) or not isfinite(result[field])
                   for field in ("total_reward", "runtime_seconds")) or result["runtime_seconds"] < 0):
        raise ValueError(f"Wrong step count, invalid action contract, or invalid metric: {path}")
    return result


def _usable(path, key, scenario, steps):
    try:
        _validated(path, key, scenario, steps)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


def _cache_index():
    index = {}
    for path in sorted(ROUNDS.glob("*/results/*/*/*/*.json")):
        try:
            record = read_json(path)
            index.setdefault(record["run_key"], []).append(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return index


def _check_runtime_inputs(round_data, stage):
    if project.simulator_fingerprint() != round_data["simulator_sha256"]:
        raise ValueError("Simulator fingerprint changed after planning")
    if project.text_digest(Path(__file__).with_name("simulator.py")) != round_data["adapter_sha256"]:
        raise ValueError("Runner adapter changed after planning")
    for scenario in stage["scenarios"]:
        if _input_hash(scenario) != scenario["input_sha256"]:
            raise ValueError(f"Scenario data changed: {scenario['id']}")
    for policy in round_data["policies"].values():
        if file_digest(ROOT / policy["path"]) != policy["sha256"]:
            raise ValueError(f"Frozen source was modified: {policy['path']}")


def _check_worker_inputs(round_data, policy, scenario):
    if (project.text_digest(Path(__file__).with_name("simulator.py")) != round_data["adapter_sha256"]
            or project.simulator_fingerprint() != round_data["simulator_sha256"]
            or file_digest(ROOT / policy["path"]) != policy["sha256"]
            or _input_hash(scenario) != scenario["input_sha256"]):
        raise ValueError(f"Measured inputs differ from the manifest for {scenario['id']}")


def _candidate_names(round_data, design, stage, candidate):
    candidates = design.get("candidates", {})
    if candidate is not None and candidate not in candidates:
        raise ValueError(f"Unknown candidate {candidate!r}")
    if round_data["baseline"]:
        return []
    if stage == "confirmation":
        choice = round_data.get("confirmation_candidate")
        candidate = candidate or choice or (next(iter(candidates)) if len(candidates) == 1 else None)
        if not candidate:
            raise ValueError("Choose one candidate for confirmation with --candidate")
        if choice and choice != candidate:
            raise ValueError(f"Confirmation has already been opened for {choice}")
        return [candidate]
    return [candidate] if candidate else list(candidates)


def resume(round_id, stage_name, *, candidate=None, workers=None, budget_seconds=None, max_new_jobs=None):
    path = location(round_id)
    checks = project.doctor()
    if not checks["ready"]:
        raise ValueError("Use the pinned CPython 3.12 environment. See `doctor` and README.md")
    with exclusive_lock(path / "round.lock.research"):
        round_data = load_round(round_id)
        design = _design(round_data)
        if round_data["status"] == "closed":
            raise ValueError(f"Round {round_id} is closed")
        stage = round_data["stages"].get(stage_name)
        if stage is None:
            raise ValueError(f"Unknown stage {stage_name!r}")
        names = _candidate_names(round_data, design, stage_name, candidate)
        if stage_name == "confirmation":
            development = compare(round_id, "development", names[0])
            if not development["policies"][names[0]]["eligible"]:
                raise ValueError("The candidate did not pass the development gates. Close the round with decide")
            round_data["confirmation_candidate"] = names[0]
            stage.setdefault("first_opened_at", timestamp())
        elif stage_name == "development":
            collect(round_data, "smoke", ["control", *names])
        for name in names:
            policy = project.freeze_policy(design["candidates"][name])
            if name in round_data["policies"] and round_data["policies"][name] != policy:
                raise ValueError(f"The source for {name} changed after freezing. Plan a new round")
            round_data["policies"][name] = policy
        _check_runtime_inputs(round_data, stage)
        env = checks["environment"]
        if "environment" in stage and stage["environment"] != env:
            raise ValueError("Environment differs from the recorded stage. Restore it or plan a new round")
        for previous_stage in round_data["stages"].values():
            if "environment" in previous_stage and previous_stage["environment"] != env:
                raise ValueError("The selected environment differs from an earlier stage of this round")
        stage["environment"] = env
        policy_names = [name for name in ("control", "b0") if name in round_data["policies"]] + names
        settings = design["local_budget"]
        workers = min(settings["workers"], os.cpu_count() or 1) if workers is None else workers
        budget_seconds = settings["budget_seconds"] if budget_seconds is None else budget_seconds
        if not 1 <= workers <= (os.cpu_count() or 1) or budget_seconds <= 0:
            raise ValueError("Workers must fit available CPUs and budget must be positive")
        if max_new_jobs is not None and max_new_jobs < 1:
            raise ValueError("--max-new-jobs must be positive")
        if stage_name in ("smoke", "pilot"):
            workers = min(workers, len(stage["scenarios"]) * len(policy_names))
        attempt = {"started_at": timestamp(), "budget_seconds": budget_seconds, "workers": workers,
                   "command": ["python", "-m", "research_lab", "resume", round_id, stage_name,
                               "--workers", str(workers), "--budget-seconds", str(budget_seconds)]}
        if candidate:
            attempt["command"] += ["--candidate", candidate]
        if max_new_jobs is not None:
            attempt["command"] += ["--max-new-jobs", str(max_new_jobs)]
        stage.setdefault("attempts", []).append(attempt)
        stage["status"] = "running"
        stage["policy_names"] = sorted(set(stage.get("policy_names", [])) | set(policy_names))
        round_data["status"] = "running"
        save_round(round_data)
        jobs = list(_jobs(round_data, stage_name, policy_names))
        try:
            attempt.update(_execute(round_data, stage_name, jobs, workers, budget_seconds, max_new_jobs))
        finally:
            all_jobs = list(_jobs(round_data, stage_name, stage["policy_names"]))
            available = sum(_usable(out, key, case, stage["steps"]) for key, case, _, out in all_jobs)
            stage.update({"completed_jobs": available, "expected_jobs": len(all_jobs),
                          "status": "complete" if available == len(all_jobs) else "partial"})
            attempt["finished_at"] = timestamp()
            round_data["status"] = "active" if stage["status"] == "complete" else "partial"
            save_round(round_data)
    return stage


def _execute(round_data, stage_name, jobs, workers, budget_seconds, max_new_jobs=None):
    stage = round_data["stages"][stage_name]
    cache = _cache_index()
    pending = []
    reused = 0
    for key, scenario, policy_name, output in jobs:
        previous = next((path for path in [output, *cache.get(key, [])]
                         if _usable(path, key, scenario, stage["steps"])), None)
        if previous is None:
            pending.append((key, scenario, policy_name, output))
        else:
            if previous != output:
                atomic_bytes(output, previous.read_bytes())
            reused += 1
    deferred = max(0, len(pending) - max_new_jobs) if max_new_jobs is not None else 0
    pending = pending[:max_new_jobs]
    active = {}
    failures = []
    executed = 0
    start = monotonic()
    env = os.environ.copy()
    env.update(stage["environment"]["numeric_threads"])
    env.update({"MPLBACKEND": "Agg", "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    logs = CACHE / "logs" / round_data["id"]
    logs.mkdir(parents=True, exist_ok=True)
    try:
        while pending or active:
            for process, (job, log) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                key, scenario, policy_name, output = job
                del active[process]
                success = code == 0 and _usable(output, key, scenario, stage["steps"])
                if success:
                    executed += 1
                else:
                    failures.append({"scenario": scenario["id"], "policy": policy_name, "exit": code,
                                     "log": relative(log)})
                print(f"{'Done' if success else 'Failed'} {policy_name} {scenario['id']}", file=sys.stderr, flush=True)
            if monotonic() - start >= budget_seconds:
                break
            while pending and len(active) < workers:
                job = pending.pop(0)
                key, scenario, policy_name, output = job
                log = logs / f"{stage_name}-{policy_name}-{scenario['building']}-{scenario['weather']}-{uuid4().hex[:8]}.log"
                command = [sys.executable, "-m", "research_lab", "_worker", round_data["id"], stage_name,
                           policy_name, scenario["id"], key]
                with log.open("wb") as handle:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                active[process] = (job, log)
            if active:
                sleep(0.25)
    finally:
        for process in active:
            if process.poll() is None:
                _stop_worker(process)
            process.wait()
    return {"reused": reused, "executed": executed, "failures": failures,
            "stopped_for_budget": bool(pending or active), "deferred_jobs": deferred,
            "wall_seconds": monotonic() - start}


def _stop_worker(process):
    # A Windows venv launcher can own a second CPython process. Stopping
    # the process tree prevents that child from continuing past the budget.
    if os.name == "nt":
        try:
            subprocess.run(["taskkill.exe", "/pid", str(process.pid), "/t", "/f"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.kill()


def worker(round_id, stage_name, policy_name, scenario_id, expected_key):
    from .simulator import run_scenario

    round_data = load_round(round_id)
    stage = round_data["stages"][stage_name]
    key, scenario, _, output = next(job for job in _jobs(round_data, stage_name, [policy_name])
                                     if job[1]["id"] == scenario_id)
    if key != expected_key:
        raise ValueError("Job fingerprint changed before launch")
    policy = round_data["policies"][policy_name]
    with exclusive_lock(output.with_suffix(".lock.research")):
        _check_worker_inputs(round_data, policy, scenario)
        if _usable(output, key, scenario, stage["steps"]):
            return
        result = run_scenario(STARTER, ROOT / scenario["directory"], ROOT / policy["path"],
                              policy["class"], stage["steps"])
        _check_worker_inputs(round_data, policy, scenario)
        atomic_json(output, {"run_key": key, "scenario_id": scenario_id, "measured_at": timestamp(),
                             "result": result})


def collect(round_data, stage_name, policy_names):
    stage = round_data["stages"][stage_name]
    if "environment" not in stage:
        raise ValueError(f"Stage {stage_name} has no measured results")
    measured = {name: {} for name in policy_names}
    missing = []
    expected = {}
    for key, scenario, policy_name, output in _jobs(round_data, stage_name, policy_names):
        expected.setdefault(policy_name, set()).add(output)
        try:
            measured[policy_name][scenario["id"]] = _validated(output, key, scenario, stage["steps"])
        except FileNotFoundError:
            missing.append(f"{policy_name}/{scenario['id']}")
    for name, paths in expected.items():
        result_root = location(round_data["id"]) / "results" / stage_name / name
        extras = set(result_root.rglob("*.json")) - paths
        if extras:
            raise ValueError(f"Unexpected result files for {name}: {sorted(map(str, extras))}")
    if missing:
        raise ValueError(f"Missing {len(missing)} measurements in {stage_name}: {', '.join(missing)}")
    return measured


def compare(round_id, stage_name, candidate=None):
    from .scoring import compare_results, cross_check_scorer, summarize_results

    round_data = load_round(round_id)
    design = _design(round_data)
    stage = round_data["stages"].get(stage_name)
    if stage is None:
        raise ValueError(f"Unknown stage {stage_name!r}")
    names = _candidate_names(round_data, design, stage_name, candidate)
    if set(names) - round_data["policies"].keys():
        raise ValueError("The requested candidate has no frozen measurements")
    policy_names = [name for name in ("control", "b0") if name in round_data["policies"]] + names
    measured = collect(round_data, stage_name, policy_names)
    scenarios, steps = stage["scenarios"], stage["steps"]
    if steps != project.FULL_STEPS:
        fields = ("total_steps", "total_reward", "action_contract_passed", "action_steps_checked", "runtime_seconds", "topology")
        smoke = {name: {case: {key: result[key] for key in fields if key in result}
                        for case, result in results.items()} for name, results in measured.items()}
        return {"stage": stage_name, "scored": False, "steps": steps,
                "scenario_count": len(scenarios), "policies": smoke}
    scores = {}
    for name, results in measured.items():
        scores[name] = (compare_results(results, measured["control"], scenarios, steps)
                        if name in names else summarize_results(results, scenarios, steps))
        scores[name]["official_scorer_check"] = cross_check_scorer(STARTER, results, scores[name])
        if name in names:
            scores[name]["eligible"] = eligible(scores[name], design)
            if "b0" in measured:
                b0 = compare_results(results, measured["b0"], scenarios, steps)
                scores[name]["vs_b0"] = {key: b0[key] for key in
                                         ("control_local_proxy", "delta_absolute", "improvement_relative",
                                          "wins", "ties", "losses", "worst_scenarios")}
            else:
                scores[name]["vs_b0"] = "same as control"
    return {"stage": stage_name, "scored": True, "steps": steps,
            "scenario_count": len(scenarios), "policies": scores}


def eligible(score, design):
    improvement = score["improvement_relative"]
    regression = score["worst_relative_group_regression"]
    return (improvement is not None and improvement > 0
            and improvement >= design["min_relative_improvement"] and regression is not None
            and regression <= design["max_relative_group_regression"]
            and score["worst_scenario_regression"] <= design.get("max_scenario_regression", float("inf")))


def decide(round_id, candidate=None, inconclusive=False):
    path = location(round_id)
    with exclusive_lock(path / "round.lock.research"):
        round_data = load_round(round_id)
        design = _design(round_data)
        decision_file = path / "decision.json"
        if round_data["status"] == "closed" and decision_file.exists():
            return read_json(decision_file)
        outcome = {"round": round_id, "status": "partial", "reason": "Chưa đủ số đo đã chốt",
                   "date": timestamp(), "scores": {}}
        promotion = None
        if round_data["baseline"]:
            for stage in ("pilot", "full"):
                if round_data["stages"][stage]["status"] == "complete":
                    outcome["scores"][stage] = compare(round_id, stage)
            if "full" in outcome["scores"]:
                outcome.update(status="baseline_measured", reason="Đã đo đủ 30 scenario đóng gói")
                promotion = {"policy": round_data["policies"]["control"], "round": round_id,
                             "stage": "full", "local_proxy": outcome["scores"]["full"]["policies"]["control"]["local_proxy"]}
        else:
            names = _candidate_names(round_data, design, "confirmation", candidate)
            name = names[0]
            outcome["candidate"] = name
            for stage in ("development", "confirmation"):
                if stage == "confirmation" and round_data.get("confirmation_candidate") != name:
                    break
                if round_data["stages"][stage]["status"] not in {"complete", "partial"}:
                    break
                try:
                    result = compare(round_id, stage, name)
                except FileNotFoundError:
                    break
                except ValueError as exc:
                    if str(exc).startswith(("Missing ", "The requested candidate")):
                        break
                    raise
                outcome["scores"][stage] = result
                if not result["policies"][name]["eligible"]:
                    outcome.update(status="rejected", reason=f"Chưa đạt tiêu chí đã chốt ở {stage}")
                    break
                if stage == "confirmation":
                    outcome.update(status="accepted", reason="Đạt tiêu chí ở cả development và confirmation")
                    promotion = {"policy": round_data["policies"][name], "round": round_id, "stage": stage,
                                 "local_proxy": result["policies"][name]["local_proxy"]}
            if inconclusive and outcome["status"] == "partial":
                outcome.update(status="inconclusive", reason="Hết ngân sách thử nghiệm khi bằng chứng còn thiếu")
        with exclusive_lock(project.STATE_LOCK):
            state = read_json(project.STATE)
            current = state["best_local"]
            current_policy = current["policy"] if current else state["baseline"]
            if promotion and round_data["baseline"] and current and current["round"] != round_id:
                promotion = None
            if promotion and current_policy != round_data["policies"]["control"]:
                if not current or current["round"] != round_id or current["policy"] != promotion["policy"]:
                    outcome.update(status="stale_control", reason="Policy tốt nhất đã đổi. Cần chạy cặp với control mới")
                    promotion = None
            atomic_json(decision_file, outcome)
            atomic_bytes(path / "report.md", _report(round_data, outcome).encode("utf-8"))
            if promotion:
                state["best_local"] = promotion
            if outcome["status"] in {"rejected", "accepted", "baseline_measured", "inconclusive", "stale_control"}:
                state["active_rounds"].pop(round_id, None)
                round_data["status"] = "closed"
            else:
                round_data["status"] = "partial"
            atomic_json(project.STATE, state)
            save_round(round_data)
    return outcome


def _report(round_data, outcome):
    lines = [f"# Vòng {round_data['id']}", "", f"Quyết định `{outcome['status']}`. {outcome['reason']}.",
             "", "| Giai đoạn | Job hợp lệ | Trạng thái |", "| --- | ---: | --- |"]
    for name, stage in round_data["stages"].items():
        total = stage.get("expected_jobs", len(stage["scenarios"]))
        lines.append(f"| {name} | {stage.get('completed_jobs', 0)}/{total} | {stage['status']} |")
    if outcome["status"] == "partial" and round_data["baseline"]:
        pending = [name for name in BASELINE_STAGES if round_data["stages"][name]["status"] != "complete"]
        lines += ["", "Lệnh tiếp tục theo thứ tự", "", "```powershell",
                  *(f"& $Python -m research_lab resume {round_data['id']} {name}" for name in pending),
                  f"& $Python -m research_lab decide {round_data['id']}", "```"]
    for stage, comparison in outcome["scores"].items():
        lines += ["", f"## {stage} · {comparison['scenario_count']} scenario", "",
                  "| Policy | Local proxy | Δ so với control | Tổng thời gian rollout (giây) |",
                  "| --- | ---: | ---: | ---: |"]
        for name, score in comparison["policies"].items():
            delta = f"{score['delta_absolute']:+.9f}" if "delta_absolute" in score else "—"
            lines.append(f"| `{name}` | {score['local_proxy']:.9f} | {delta} | {score['total_runtime_seconds']:.1f} |")
    lines += ["", "Xem `decision.json` để tra kết quả theo building, khí hậu, ca thoái lui, reward và đối chiếu scorer.", ""]
    if (location(round_data["id"]) / "validation.json").exists():
        lines += ["Đối chiếu evaluator gốc, kiểm tra notebook và chẩn đoán bổ sung trong [validation.json](validation.json).", ""]
    return "\n".join(lines)


def status():
    state = read_json(project.STATE)
    active = {}
    for round_id in state["active_rounds"]:
        manifest = load_round(round_id)
        running = any(stage["status"] == "running" for stage in manifest["stages"].values())
        locked = False
        if running:
            try:
                with exclusive_lock(location(round_id) / "round.lock.research"):
                    pass
            except RuntimeError:
                locked = True
        stage_status = {}
        for name, stage in manifest["stages"].items():
            status_name = "interrupted" if stage["status"] == "running" and not locked else stage["status"]
            current = {"status": status_name, "completed_jobs": 0,
                       "expected_jobs": len(stage["scenarios"])}
            if "environment" in stage and stage.get("policy_names"):
                jobs = list(_jobs(manifest, name, stage["policy_names"]))
                current.update(completed_jobs=sum(_usable(out, key, case, stage["steps"])
                                                   for key, case, _, out in jobs), expected_jobs=len(jobs))
            stage_status[name] = current
        active[round_id] = stage_status
    return {**state, "active_stage_status": active}
