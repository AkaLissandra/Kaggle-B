"""12-day (3,456-step) head-to-head long-horizon check: R056 (ResponsiveMLArcticDenoisedPolicy) vs R053 (Kaggle LB 0.00922)
on fairbanks_1 (Arctic winter extremes) and phoenix_5 (hot-day cooling lead_scale cap).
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
from research_lab.storage import STARTER, atomic_json, read_json

ROUND_DIR = Path(__file__).resolve().parent
STEPS = 3456  # 12 full days
CASES = ["building_train_1/fairbanks_1", "building_train_1/phoenix_5"]

R053_POLICY = {
    "class": "ResponsiveMLArcticShieldPolicy",
    "path": "research/policies/responsive_ml_arctic_shield.py",
}
R056_POLICY = {
    "class": "ResponsiveMLArcticDenoisedPolicy",
    "path": "research/policies/responsive_ml_arctic_denoised.py",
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all")
    args = ap.parse_args()
    selected = CASES if args.case == "all" else [c for c in CASES if args.case in c]

    env = project.environment()
    os.environ.update(env["numeric_threads"])
    p53 = project.freeze_policy(R053_POLICY)
    p56 = project.freeze_policy(R056_POLICY)
    all_sc = {s["id"]: _scenario_record(s) for s in scenarios.load_scenarios(STARTER, "full")}

    out_path = ROUND_DIR / "long-horizon-12d.json"
    results = {"r053": {}, "r056": {}}
    if out_path.exists():
        prev = read_json(out_path)
        for cid, entry in prev.get("cases", {}).items():
            if cid in all_sc and entry.get("input_sha256") == all_sc[cid]["input_sha256"]:
                for role, pol in (("r053", p53), ("r056", p56)):
                    if prev.get("policies", {}).get(role, {}).get("sha256") == pol["sha256"] and role in entry.get("results", {}):
                        results[role][cid] = entry["results"][role]

    jobs = []
    for cid in selected:
        for role, pol in (("r053", p53), ("r056", p56)):
            if cid not in results[role]:
                jobs.append((role, cid, all_sc[cid]["directory"], pol["path"], pol["class"], STEPS))

    print(f"R056 12-day ({STEPS}-step) head-to-head vs R053 (case={args.case}): {len(jobs)} jobs to run", flush=True)
    if jobs:
        workers = min(2, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_job, *j) for j in jobs]
            for fut in as_completed(futs):
                role, cid, res = fut.result()
                results[role][cid] = res

    out_cases = {}
    for cid in CASES:
        if cid not in results["r053"] or cid not in results["r056"]:
            continue
        r3 = results["r053"][cid]
        r6 = results["r056"][cid]
        p3 = abs(r3["total_reward"] / STEPS)
        p6 = abs(r6["total_reward"] / STEPS)
        imp = (p3 - p6) / p3
        c3, c6 = r3["reward_components"], r6["reward_components"]
        out_cases[cid] = {
            "input_sha256": all_sc[cid]["input_sha256"],
            "r053_proxy": p3,
            "r056_proxy": p6,
            "improvement_vs_r053": imp,
            "delta_components": {
                k: float(c6[k] - c3[k])
                for k in ("normalized_productivity_regret", "normalized_energy_cost", "normalized_carbon_emission")
            },
            "results": {"r053": r3, "r056": r6},
        }
        print(
            f"[12D] {cid:30s} R053={p3:.6f} R056={p6:.6f} vsR053={imp:+.4%} "
            f"(dP={c6['normalized_productivity_regret']-c3['normalized_productivity_regret']:+.4f} "
            f"dE={c6['normalized_energy_cost']-c3['normalized_energy_cost']:+.2f} "
            f"dC={c6['normalized_carbon_emission']-c3['normalized_carbon_emission']:+.2f})",
            flush=True,
        )

    atomic_json(
        out_path,
        {
            "steps": STEPS,
            "simulator_sha256": project.simulator_fingerprint(),
            "policies": {"r053": p53, "r056": p56},
            "cases": out_cases,
        },
    )


if __name__ == "__main__":
    main()
