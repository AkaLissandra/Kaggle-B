"""Run the preregistered 1,440-step paired closed-loop screen for Round 039 against Responsive."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

from research_lab import project, rounds
from research_lab.simulator import run_scenario
from research_lab.storage import ROOT, STARTER, atomic_json, read_json


ROUND = "round-039-ml-occupancy-attribution"
CANDIDATE = "ml-occupancy"
CACHED_REF = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d66a4a7f-726d-4fec-8cd3-ae5259d69ac6/scratch/screen-references-resp-1440.json")


def _run_batch(cases, case_ids, policy, steps, workers=2):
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

    ref_runs = None
    if CACHED_REF.is_file():
        ref_data = read_json(CACHED_REF)
        if (ref_data.get("environment") == environment
                and ref_data.get("steps") == steps
                and ref_data.get("simulator_sha256") == manifest["simulator_sha256"]
                and ref_data.get("adapter_sha256") == manifest["adapter_sha256"]
                and ref_data.get("policy") == manifest["policies"]["responsive"]
                and all(ref_data.get("cases", {}).get(cid, {}).get("input_sha256") == cases[cid]["input_sha256"]
                        for cid in screen["cases"])):
            ref_runs = {cid: ref_data["cases"][cid]["result"] for cid in screen["cases"]}
    if ref_runs is None:
        print("Running responsive 1440-step reference...", flush=True)
        ref_runs = _run_batch(cases, screen["cases"], manifest["policies"]["responsive"], steps, workers=2)

    candidate = manifest["policies"][CANDIDATE]
    print(f"Running {CANDIDATE} 1440-step closed-loop screen...", flush=True)
    cand_runs = _run_batch(cases, screen["cases"], candidate, steps, workers=2)

    results = {}
    for cid in screen["cases"]:
        baseline = ref_runs[cid]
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
    print(f"\nR039 SCREEN SUMMARY: passed={passed} mean_imp={improvement:+.4%} wins={wins}/{count} worst_reg={worst_regression:.4%}")
    for cid, row in results.items():
        rc_b = row["results"]["responsive"]["reward_components"]
        rc_v = row["results"][CANDIDATE]["reward_components"]
        diag = row["results"][CANDIDATE]["policy_diagnostics"]
        print(f"  {cid:30s}: resp={row['control_proxy']:.6f} cand={row['candidate_proxy']:.6f} "
              f"imp={row['improvement_relative']:+.4%} | "
              f"dProd={rc_v['normalized_productivity_regret']-rc_b['normalized_productivity_regret']:+.3f} "
              f"dE={rc_v['normalized_energy_cost']-rc_b['normalized_energy_cost']:+.2f} "
              f"dC={rc_v['normalized_carbon_emission']-rc_b['normalized_carbon_emission']:+.2f} | "
              f"ml_cred={diag.get('ml_credits',0)} ml_rel_z={diag.get('ml_released_zone_steps',0)} "
              f"revokes={diag.get('ml_contradictions',0)} trims={diag.get('static_pressure_trims',0)} cut={diag.get('terminal_cutoffs',0)}")


if __name__ == "__main__":
    main()
