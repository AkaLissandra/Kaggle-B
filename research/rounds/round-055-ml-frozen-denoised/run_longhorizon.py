"""12-day (3,456-step) long-horizon stability verification for Round 055 vs Round 054
on fairbanks_1 (Arctic winter extremes) and phoenix_5 (hot-day cooling lead_scale cap).
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from research_lab import project, scenarios
from research_lab.rounds import _scenario_record
from research_lab.simulator import run_scenario
from research_lab.storage import STARTER, atomic_json, read_json

ROUND_DIR = Path(__file__).resolve().parent
STEPS = 3456  # 12 full days
CASES = ["building_train_1/fairbanks_1", "building_train_1/phoenix_5"]

R054_POLICY = {
    "class": "ResponsiveMLLongHorizonPolicy",
    "path": "research/policies/responsive_ml_longhorizon.py",
}
R055_POLICY = {
    "class": "ResponsiveMLFrozenDenoisedPolicy",
    "path": "research/policies/responsive_ml_frozen_denoised.py",
}


def _run_job(role, cid, sdir, ppath, pclass, steps):
    res = run_scenario(STARTER, ROOT / sdir, ROOT / ppath, pclass, steps)
    rc = res["reward_components"]
    print(
        f"done {role:8s} {cid:30s} proxy={abs(res['total_reward']/steps):.6f} "
        f"P={rc['normalized_productivity_regret']:+.4f} E={rc['normalized_energy_cost']:.2f} "
        f"C={rc['normalized_carbon_emission']:.2f} ({res['runtime_seconds']:.1f}s)",
        flush=True,
    )
    return role, cid, res


import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all")
    args = ap.parse_args()
    selected = CASES if args.case == "all" else [c for c in CASES if args.case in c]

    env = project.environment()
    os.environ.update(env["numeric_threads"])
    p54 = project.freeze_policy(R054_POLICY)
    p55 = project.freeze_policy(R055_POLICY)
    all_sc = {s["id"]: _scenario_record(s) for s in scenarios.load_scenarios(STARTER, "full")}

    out_path = ROUND_DIR / "long-horizon-12d.json"
    results = {"r054": {}, "r055": {}}
    if out_path.exists():
        prev = read_json(out_path)
        for cid, entry in prev.get("cases", {}).items():
            if cid in all_sc and entry.get("input_sha256") == all_sc[cid]["input_sha256"]:
                for role, pol in (("r054", p54), ("r055", p55)):
                    if prev.get("policies", {}).get(role, {}).get("sha256") == pol["sha256"] and role in entry.get("results", {}):
                        results[role][cid] = entry["results"][role]

    jobs = []
    for cid in selected:
        for role, pol in (("r054", p54), ("r055", p55)):
            if cid not in results[role]:
                jobs.append((role, cid, all_sc[cid]["directory"], pol["path"], pol["class"], STEPS))

    print(f"R055 12-day ({STEPS}-step) long-horizon check (case={args.case}): {len(jobs)} jobs to run", flush=True)
    if jobs:
        workers = min(2, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_job, *j) for j in jobs]
            for fut in as_completed(futs):
                role, cid, res = fut.result()
                results[role][cid] = res

    out_cases = {}
    for cid in CASES:
        if cid not in results["r054"] or cid not in results["r055"]:
            continue
        r4 = results["r054"][cid]
        r5 = results["r055"][cid]
        p4 = abs(r4["total_reward"] / STEPS)
        p5 = abs(r5["total_reward"] / STEPS)
        imp = (p4 - p5) / p4
        c4, c5 = r4["reward_components"], r5["reward_components"]
        out_cases[cid] = {
            "input_sha256": all_sc[cid]["input_sha256"],
            "r054_proxy": p4,
            "r055_proxy": p5,
            "improvement_vs_r054": imp,
            "delta_components": {
                k: float(c5[k] - c4[k])
                for k in ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
            },
            "results": {"r054": r4, "r055": r5},
        }
        print(
            f"[12D] {cid:30s} R054={p4:.6f} R055={p5:.6f} vsR054={imp:+.4%} "
            f"(dP={c5['normalized_productivity_regret']-c4['normalized_productivity_regret']:+.4f} "
            f"dE={c5['normalized_energy_cost']-c4['normalized_energy_cost']:+.2f} "
            f"dC={c5['normalized_carbon_emission']-c4['normalized_carbon_emission']:+.2f})",
            flush=True,
        )

    atomic_json(
        out_path,
        {
            "steps": STEPS,
            "simulator_sha256": project.simulator_fingerprint(),
            "policies": {"r054": p54, "r055": p55},
            "cases": out_cases,
        },
    )


if __name__ == "__main__":
    main()
