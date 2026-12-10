"""Run the preregistered 1,440-step paired screen for Round 038 against Responsive."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os

from research_lab import project, rounds
from research_lab.simulator import run_scenario
from research_lab.storage import ROOT, STARTER, atomic_json, read_json


ROUND = "round-038-deadband-pulse-coast"
CANDIDATE = "pulse-coast"


def _run_batch(cases, case_ids, policy, steps, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            cid: pool.submit(
                run_scenario, STARTER, ROOT / cases[cid]["directory"],
                ROOT / policy["path"], policy["class"], steps,
            )
            for cid in case_ids
        }
        out = {}
        for cid in case_ids:
            res = futures[cid].result()
            guarded = res["policy_diagnostics"].get("occupancy_guarded_steps", 0)
            if (res["total_steps"] != steps or guarded
                    or not res["action_contract_passed"]
                    or res["action_steps_checked"] != steps):
                raise ValueError(f"Incomplete or guarded rollout: {cid}")
            out[cid] = res
            print(f"  done {policy['class']} {cid}: proxy={abs(res['total_reward']/steps):.6f} "
                  f"({res['runtime_seconds']:.1f}s)", flush=True)
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--only-ref", action="store_true")
    parser.add_argument("--only-candidate", action="store_true")
    args = parser.parse_args()

    environment = project.environment()
    os.environ.update(environment["numeric_threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".research-cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".research-cache/xdg"))

    manifest = rounds.load_round(ROUND)
    screen = rounds._design(manifest)["screen"]
    stage = manifest["stages"]["development"]
    rounds._check_runtime_inputs(manifest, stage)
    cases = {case["id"]: case for case in stage["scenarios"]}
    steps = screen["steps"]
    ref_path = rounds.location(ROUND) / "screen-references.json"

    ref_data = None
    if ref_path.is_file():
        existing = read_json(ref_path)
        if (existing.get("environment") == environment
                and existing.get("steps") == steps
                and existing.get("simulator_sha256") == manifest["simulator_sha256"]
                and existing.get("adapter_sha256") == manifest["adapter_sha256"]
                and existing.get("policy") == manifest["policies"]["responsive"]
                and all(existing.get("cases", {}).get(cid, {}).get("input_sha256") == cases[cid]["input_sha256"]
                        for cid in screen["cases"])):
            ref_data = existing

    if ref_data is None:
        if args.only_candidate:
            raise ValueError("Missing matching screen-references.json; run --only-ref first")
        print("Running Responsive 1440-step reference screen...", flush=True)
        ref_runs = _run_batch(cases, screen["cases"], manifest["policies"]["responsive"], steps, args.workers)
        ref_data = {
            "steps": steps, "environment": environment,
            "simulator_sha256": manifest["simulator_sha256"],
            "adapter_sha256": manifest["adapter_sha256"],
            "policy": manifest["policies"]["responsive"],
            "cases": {cid: {"input_sha256": cases[cid]["input_sha256"], "result": ref_runs[cid]}
                      for cid in screen["cases"]},
        }
        atomic_json(ref_path, ref_data)
    if args.only_ref:
        print("Saved screen-references.json", flush=True)
        return

    candidate = manifest["policies"][CANDIDATE]
    print(f"Running {CANDIDATE} 1440-step screen...", flush=True)
    cand_runs = _run_batch(cases, screen["cases"], candidate, steps, args.workers)

    results = {}
    for cid in screen["cases"]:
        baseline = ref_data["cases"][cid]["result"]
        variant = cand_runs[cid]
        c_proxy = abs(baseline["total_reward"] / steps)
        v_proxy = abs(variant["total_reward"] / steps)
        results[cid] = {
            "input_sha256": cases[cid]["input_sha256"],
            "control_proxy": c_proxy,
            "candidate_proxy": v_proxy,
            "improvement_relative": (c_proxy - v_proxy) / c_proxy,
            "results": {"responsive": baseline, CANDIDATE: variant},
        }

    count = len(results)
    control_proxy = sum(r["control_proxy"] for r in results.values()) / count
    candidate_proxy = sum(r["candidate_proxy"] for r in results.values()) / count
    improvement = (control_proxy - candidate_proxy) / control_proxy
    wins = sum(r["improvement_relative"] > 0 for r in results.values())
    worst_regression = max(0.0, -min(r["improvement_relative"] for r in results.values()))
    passed = (improvement >= screen["min_mean_improvement"]
              and wins >= screen["min_wins"]
              and worst_regression <= screen["max_proxy_regression"])
    atomic_json(rounds.location(ROUND) / "screen.json", {
        "steps": steps, "environment": environment,
        "simulator_sha256": manifest["simulator_sha256"],
        "adapter_sha256": manifest["adapter_sha256"],
        "policies": {"responsive": manifest["policies"]["responsive"], CANDIDATE: candidate},
        "cases": results, "passed": passed, "wins": wins,
        "control_proxy": control_proxy, "candidate_proxy": candidate_proxy,
        "improvement_relative": improvement, "worst_regression": worst_regression,
    })
    print(f"\nSCREEN SUMMARY: passed={passed} mean_imp={improvement:.4%} wins={wins}/{count} worst_reg={worst_regression:.4%}")
    for cid, row in results.items():
        rc_b = row["results"]["responsive"]["reward_components"]
        rc_v = row["results"][CANDIDATE]["reward_components"]
        diag = row["results"][CANDIDATE]["policy_diagnostics"]
        print(f"  {cid:30s}: resp={row['control_proxy']:.6f} cand={row['candidate_proxy']:.6f} "
              f"imp={row['improvement_relative']:+.4%} | "
              f"dProd={rc_v['normalized_productivity_regret']-rc_b['normalized_productivity_regret']:+.3f} "
              f"dE={rc_v['normalized_energy_cost']-rc_b['normalized_energy_cost']:+.2f} "
              f"dC={rc_v['normalized_carbon_emission']-rc_b['normalized_carbon_emission']:+.2f} | "
              f"pulses={diag.get('pulse_selected',0)} (H:{diag.get('pulse_heat_selected',0)} C:{diag.get('pulse_cool_selected',0)}) "
              f"coast={diag.get('pulse_coast_steps_planned',0)} trims={diag.get('static_pressure_trims',0)} cut={diag.get('terminal_cutoffs',0)}")


if __name__ == "__main__":
    main()
