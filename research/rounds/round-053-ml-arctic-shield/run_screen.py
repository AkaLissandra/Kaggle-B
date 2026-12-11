"""Paired 1,440-step closed-loop screen for Round 053 (ResponsiveMLArcticShieldPolicy vs ResponsiveDispatchPolicy, R051 & R052)
across 6 diverse development scenarios spanning 4 buildings and all 5 climates.
Supports --batch 1 / --batch 2 / --all so each batch finishes well under 600 s on 2 vCPUs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research_lab import project, scenarios
from research_lab.rounds import _scenario_record
from research_lab.simulator import run_scenario
from research_lab.storage import CACHE, STARTER, atomic_json, read_json

ROUND_DIR = Path(__file__).resolve().parent
PARTIAL_CACHE = CACHE / "r053-screen-partial.json"
R051_SCREEN = ROOT / "research/rounds/round-051-ml-twostage-occupancy/screen.json"
R052_SCREEN = ROOT / "research/rounds/round-052-ml-graph-denoised/screen.json"

BATCHES = {
    "1": [
        "building_train_2/fairbanks_2",
        "building_train_4/singapore_3",
        "building_train_4/denver_2",
    ],
    "2": [
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
        "building_train_1/atlanta_2",
    ],
}


def _run_job(role, cid, sdir, ppath, pclass, steps):
    res = run_scenario(STARTER, ROOT / sdir, ROOT / ppath, pclass, steps)
    print(
        f"done {role:18s} {cid:30s} proxy={abs(res['total_reward']/steps):.6f} ({res['runtime_seconds']:.1f}s)",
        flush=True,
    )
    return role, cid, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()

    design = read_json(ROUND_DIR / "design.json")
    screen = design["screen"]
    steps = int(screen["steps"])
    cases = list(screen["cases"])
    selected_cases = cases if args.batch == "all" else [c for c in BATCHES[args.batch] if c in cases]
    env = project.environment()
    os.environ.update(env["numeric_threads"])

    resp_pol = project.freeze_policy(design["candidates"]["responsive"])
    cand_pol = project.freeze_policy(design["candidates"]["ml-arctic-shield"])
    all_sc = {s["id"]: _scenario_record(s) for s in scenarios.load_scenarios(STARTER, "full")}

    results = {"responsive": {}, "ml-arctic-shield": {}}
    if R052_SCREEN.exists():
        r052_raw = read_json(R052_SCREEN)
        if r052_raw.get("policies", {}).get("responsive", {}).get("sha256") == resp_pol["sha256"] and r052_raw.get("steps") == steps:
            for cid, entry in r052_raw.get("cases", {}).items():
                if cid in all_sc and entry.get("input_sha256") == all_sc[cid]["input_sha256"]:
                    results["responsive"][cid] = entry["results"]["responsive"]

    if PARTIAL_CACHE.exists():
        partial = read_json(PARTIAL_CACHE)
        for role, pol in (("responsive", resp_pol), ("ml-arctic-shield", cand_pol)):
            for cid, entry in partial.get(role, {}).items():
                if (
                    cid in all_sc
                    and entry.get("policy_sha256") == pol["sha256"]
                    and entry.get("input_sha256") == all_sc[cid]["input_sha256"]
                    and entry.get("steps") == steps
                ):
                    results[role][cid] = entry["result"]

    def _save_partial():
        CACHE.mkdir(parents=True, exist_ok=True)
        payload = {"responsive": {}, "ml-arctic-shield": {}}
        for role, pol in (("responsive", resp_pol), ("ml-arctic-shield", cand_pol)):
            for cid, res in results[role].items():
                payload[role][cid] = {
                    "policy_sha256": pol["sha256"],
                    "input_sha256": all_sc[cid]["input_sha256"],
                    "steps": steps,
                    "result": res,
                }
        atomic_json(PARTIAL_CACHE, payload)

    jobs = []
    for cid in selected_cases:
        if cid not in results["responsive"]:
            jobs.append(("responsive", cid, all_sc[cid]["directory"], resp_pol["path"], resp_pol["class"], steps))
        if cid not in results["ml-arctic-shield"]:
            jobs.append(("ml-arctic-shield", cid, all_sc[cid]["directory"], cand_pol["path"], cand_pol["class"], steps))

    priority = {"building_train_2/fairbanks_2": 0, "building_train_4/singapore_3": 1, "building_train_4/denver_2": 2}
    jobs.sort(key=lambda j: priority.get(j[1], 3))
    print(
        f"R053 screen (batch={args.batch}): {len(jobs)} jobs to run "
        f"({len(results['responsive'])} resp cached, {len(results['ml-arctic-shield'])} cand cached)",
        flush=True,
    )
    if jobs:
        workers = min(int(design["local_budget"].get("workers", 2)), os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_job, *job) for job in jobs]
            for fut in as_completed(futs):
                role, cid, res = fut.result()
                results[role][cid] = res
                _save_partial()

    missing = [cid for cid in cases if cid not in results["responsive"] or cid not in results["ml-arctic-shield"]]
    if missing:
        print(f"Batch {args.batch} saved to partial cache. Still pending: {missing}", flush=True)
        return

    r051_cases = read_json(R051_SCREEN).get("cases", {}) if R051_SCREEN.exists() else {}
    r052_cases = read_json(R052_SCREEN).get("cases", {}) if R052_SCREEN.exists() else {}
    out_cases = {}
    tot_r = tot_c = tot_r51 = tot_r52 = 0.0
    wins = 0
    worst_reg = 0.0
    for cid in cases:
        rr = results["responsive"][cid]
        cr = results["ml-arctic-shield"][cid]
        rp = abs(rr["total_reward"] / steps)
        cp = abs(cr["total_reward"] / steps)
        imp = (rp - cp) / rp
        tot_r += rp
        tot_c += cp
        if imp > 0:
            wins += 1
        worst_reg = max(worst_reg, -imp)
        r_comp = rr["reward_components"]
        c_comp = cr["reward_components"]
        r51_imp = r52_imp = None
        notes = ""
        if cid in r051_cases:
            p51 = r051_cases[cid]["candidate_proxy"]
            tot_r51 += p51
            r51_imp = (p51 - cp) / p51
            notes += f" vsR051={r51_imp:+.4%}"
        if cid in r052_cases:
            p52 = r052_cases[cid]["candidate_proxy"]
            tot_r52 += p52
            r52_imp = (p52 - cp) / p52
            notes += f" vsR052={r52_imp:+.4%}"
        out_cases[cid] = {
            "input_sha256": all_sc[cid]["input_sha256"],
            "control_proxy": rp,
            "candidate_proxy": cp,
            "improvement_relative": imp,
            "improvement_vs_r051": r51_imp,
            "improvement_vs_r052": r52_imp,
            "delta_components": {
                k: float(c_comp[k] - r_comp[k])
                for k in ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
            },
            "results": {"responsive": rr, "ml-arctic-shield": cr},
        }
        print(
            f"[R053 SCREEN] {cid:30s} resp={rp:.6f} cand={cp:.6f} imp={imp:+.4%}{notes} "
            f"(dProd={c_comp['normalized_productivity_regret']-r_comp['normalized_productivity_regret']:+.4f} "
            f"dE={c_comp['normalized_energy_cost']-r_comp['normalized_energy_cost']:+.2f} "
            f"dC={c_comp['normalized_carbon_emission']-r_comp['normalized_carbon_emission']:+.2f})",
            flush=True,
        )

    mean_r = tot_r / len(cases)
    mean_c = tot_c / len(cases)
    mean_imp = (mean_r - mean_c) / mean_r
    mean_imp_r51 = ((tot_r51 / len(cases)) - mean_c) / (tot_r51 / len(cases)) if tot_r51 > 0 else None
    mean_imp_r52 = ((tot_r52 / len(cases)) - mean_c) / (tot_r52 / len(cases)) if tot_r52 > 0 else None
    passed = (
        mean_imp >= screen["min_mean_improvement"]
        and wins >= screen["min_wins"]
        and worst_reg <= screen["max_proxy_regression"]
    )
    payload = {
        "steps": steps,
        "simulator_sha256": project.simulator_fingerprint(),
        "adapter_sha256": project.text_digest(ROOT / "research_lab" / "simulator.py"),
        "environment": env,
        "policies": {"responsive": resp_pol, "ml-arctic-shield": cand_pol},
        "control_proxy": mean_r,
        "candidate_proxy": mean_c,
        "improvement_relative": mean_imp,
        "improvement_vs_r051": mean_imp_r51,
        "improvement_vs_r052": mean_imp_r52,
        "wins": wins,
        "scenario_count": len(cases),
        "worst_regression": worst_reg,
        "passed": passed,
        "cases": out_cases,
    }
    atomic_json(ROUND_DIR / "screen.json", payload)
    extra = ""
    if mean_imp_r51 is not None:
        extra += f" vsR051={mean_imp_r51:+.4%}"
    if mean_imp_r52 is not None:
        extra += f" vsR052={mean_imp_r52:+.4%}"
    print(
        f"\nR053 SCREEN SUMMARY: resp={mean_r:.6f} cand={mean_c:.6f} imp={mean_imp:+.4%}{extra} "
        f"wins={wins}/{len(cases)} worst_reg={worst_reg:.4%} PASSED={passed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
