"""Paired 1,440-step closed-loop screen for Round 051 (ResponsiveMLTwoStagePolicy vs ResponsiveDispatchPolicy)
across 6 diverse development scenarios spanning 4 buildings and all 5 climates.
Supports --batch 1 / --batch 2 / --all so each batch finishes well under 600 s on 2 vCPUs.
Incrementally caches completed rollouts by exact (policy_sha256, input_sha256, steps) for crash-proof resume,
and falls back to live paired rollouts whenever reference cache is absent.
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
PARTIAL_CACHE = CACHE / "r051-screen-partial.json"
R040_SCREEN = ROOT / "research/rounds/round-040-ml-hybrid-dispatch/screen.json"
REF_CACHE = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "d66a4a7f-726d-4fec-8cd3-ae5259d69ac6/scratch/screen-references-resp-1440.json"
)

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
        f"done {role:12s} {cid:30s} proxy={abs(res['total_reward']/steps):.6f} ({res['runtime_seconds']:.1f}s)",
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
    cand_pol = project.freeze_policy(design["candidates"]["ml-twostage"])
    all_sc = {s["id"]: _scenario_record(s) for s in scenarios.load_scenarios(STARTER, "full")}

    results = {"responsive": {}, "ml-twostage": {}}
    # Load verified Responsive 1,440-step references from R040 screen.json (in-repo) or scratch cache
    if R040_SCREEN.exists():
        r040_raw = read_json(R040_SCREEN)
        if r040_raw.get("policies", {}).get("responsive", {}).get("sha256") == resp_pol["sha256"] and r040_raw.get("steps") == steps:
            for cid, entry in r040_raw.get("cases", {}).items():
                if cid in all_sc and entry.get("input_sha256") == all_sc[cid]["input_sha256"]:
                    results["responsive"][cid] = entry["results"]["responsive"]
    if REF_CACHE.exists():
        raw = read_json(REF_CACHE)
        if raw.get("policy", {}).get("sha256") == resp_pol["sha256"] and raw.get("steps") == steps:
            for cid, entry in raw.get("cases", {}).items():
                if cid not in results["responsive"] and cid in all_sc and entry.get("input_sha256") == all_sc[cid]["input_sha256"]:
                    results["responsive"][cid] = entry["result"]

    if PARTIAL_CACHE.exists():
        partial = read_json(PARTIAL_CACHE)
        for role, pol in (("responsive", resp_pol), ("ml-twostage", cand_pol)):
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
        payload = {"responsive": {}, "ml-twostage": {}}
        for role, pol in (("responsive", resp_pol), ("ml-twostage", cand_pol)):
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
        if cid not in results["ml-twostage"]:
            jobs.append(("ml-twostage", cid, all_sc[cid]["directory"], cand_pol["path"], cand_pol["class"], steps))

    priority = {"building_train_2/fairbanks_2": 0, "building_train_4/singapore_3": 1, "building_train_4/denver_2": 2}
    jobs.sort(key=lambda j: priority.get(j[1], 3))
    print(
        f"R051 screen (batch={args.batch}): {len(jobs)} jobs to run "
        f"({len(results['responsive'])} resp cached, {len(results['ml-twostage'])} cand cached)",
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

    missing = [cid for cid in cases if cid not in results["responsive"] or cid not in results["ml-twostage"]]
    if missing:
        print(f"Batch {args.batch} saved to partial cache. Still pending: {missing}", flush=True)
        return

    r040_cases = read_json(R040_SCREEN).get("cases", {}) if R040_SCREEN.exists() else {}
    out_cases = {}
    tot_r = tot_c = tot_r40 = 0.0
    wins = 0
    worst_reg = 0.0
    for cid in cases:
        rr = results["responsive"][cid]
        cr = results["ml-twostage"][cid]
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
        r40_note = ""
        r40_imp = None
        if cid in r040_cases:
            p40 = r040_cases[cid]["candidate_proxy"]
            tot_r40 += p40
            r40_imp = (p40 - cp) / p40
            r40_note = f" vsR040={r40_imp:+.4%}"
        out_cases[cid] = {
            "input_sha256": all_sc[cid]["input_sha256"],
            "control_proxy": rp,
            "candidate_proxy": cp,
            "improvement_relative": imp,
            "improvement_vs_r040": r40_imp,
            "delta_components": {
                k: float(c_comp[k] - r_comp[k])
                for k in ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
            },
            "results": {"responsive": rr, "ml-twostage": cr},
        }
        print(
            f"[R051 SCREEN] {cid:30s} resp={rp:.6f} cand={cp:.6f} imp={imp:+.4%}{r40_note} "
            f"(dProd={c_comp['normalized_productivity_regret']-r_comp['normalized_productivity_regret']:+.4f} "
            f"dE={c_comp['normalized_energy_cost']-r_comp['normalized_energy_cost']:+.2f} "
            f"dC={c_comp['normalized_carbon_emission']-r_comp['normalized_carbon_emission']:+.2f})",
            flush=True,
        )

    mean_r = tot_r / len(cases)
    mean_c = tot_c / len(cases)
    mean_imp = (mean_r - mean_c) / mean_r
    mean_imp_r40 = ((tot_r40 / len(cases)) - mean_c) / (tot_r40 / len(cases)) if tot_r40 > 0 else None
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
        "policies": {"responsive": resp_pol, "ml-twostage": cand_pol},
        "control_proxy": mean_r,
        "candidate_proxy": mean_c,
        "improvement_relative": mean_imp,
        "improvement_vs_r040": mean_imp_r40,
        "wins": wins,
        "scenario_count": len(cases),
        "worst_regression": worst_reg,
        "passed": passed,
        "cases": out_cases,
    }
    atomic_json(ROUND_DIR / "screen.json", payload)
    r40_sum = f" vsR040={mean_imp_r40:+.4%}" if mean_imp_r40 is not None else ""
    print(
        f"\nR051 SCREEN SUMMARY: resp={mean_r:.6f} cand={mean_c:.6f} imp={mean_imp:+.4%}{r40_sum} "
        f"wins={wins}/{len(cases)} worst_reg={worst_reg:.4%} PASSED={passed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
