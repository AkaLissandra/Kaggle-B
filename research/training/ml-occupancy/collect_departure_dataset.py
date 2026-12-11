"""Collect strictly causal 2-step & 3-step thermal departure features + simulator ground-truth
labels across development buildings (building_train_1, _2, _4, _5) for Leave-One-Building-Out
ML training and held-out near-band false-positive evaluation.
"""
import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np

REPO = Path("/home/antigravity/Kaggle-B")
STARTER = REPO / "starter-kit"
POLICY_PATH = REPO / "research/policies/responsive_dispatch.py"

FEATURE_NAMES = [
    "p0", "p1", "p2", "persist2", "persist3",
    "rebound1", "rebound2", "min_p1_p2",
    "z0", "z_persist2", "z_persist3",
    "in_top_moved_p0", "in_top_moved_p2", "in_top_moved_p3",
    "gap_cutoff_p0", "gap_cutoff_p2", "gap_cutoff_p3",
    "dist_int_p2", "dist_one_p2", "dist_int_p3", "dist_one_p3",
    "spread0", "spread_p2", "spread_p3",
    "hvac_jump0", "hvac_jump1", "hvac_jump2",
    "zone_noise_person", "moved_frac", "log_moved", "rem_cap",
    "area_log", "count_frac", "next_step_dep1", "next_step_dep2",
    "load_drop2_norm", "load_drop3_norm", "ahu_size_log",
]


def _compute_surprise(policy, innovation, sensitivity):
    raw = -innovation / (policy.PERSON_W * sensitivity)
    surprise = raw - np.median(raw)
    for group in policy.members:
        if group.size >= 4:
            surprise[group] = raw[group] - np.median(raw[group])
    return surprise


def collect_scenario(args):
    scenario_id, steps = args
    t0_wall = time.perf_counter()
    sys.path.insert(0, str(REPO))
    from research_lab.simulator import _load_policy

    scenario_dir = STARTER / "smart_buildings/training_scenarios" / scenario_id
    config = scenario_dir / "config.gin"

    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate

        env = evaluate.load_hybrid_environment(config)
        try:
            env.metrics_path = None
            metadata = evaluate.create_building_meta_data(env, scenario_dir)
            action_spec = env.action_spec()
            cls = _load_policy(POLICY_PATH, "ResponsiveDispatchPolicy")
            policy = cls(metadata, action_spec)

            obs, _ = env.reset()
            captured = []
            orig_get = env.get_reward_info_and_response

            def hook():
                ri, rr = orig_get()
                captured.append((ri, rr))
                return ri, rr

            room_ids = [z.replace("VAV_", "room_") for z in policy.zones]
            ahu_sizes = np.array([policy.members[policy.zone_ahu[z]].size for z in range(policy.nz)], dtype=float)
            # Alignment:
            # At step k (timestamp T_k):
            #   obs_k.num_occupants = occ([T_{k-1}, T_k)) = occ_ri(step k-2)
            #   prev_count_1        = occ([T_{k-2}, T_{k-1})) = occ_ri(step k-3) = occ_3
            #   prev_count_2        = occ([T_{k-3}, T_{k-2})) = occ_ri(step k-4) = occ_4
            occ_1 = occ_2 = occ_3 = occ_4 = None

            # Queue of pending departure events waiting up to 2 follow-up steps (t0+1 and t0+2)
            pending_list = []
            prev_q_hvac = np.zeros(policy.nz)
            prev_load = np.zeros(policy.nz)

            rows_X = []
            rows_meta = []  # (step_t0, zone_idx, y_dep, y_occ_after, resp_credited, near_low, near_high, moved, cap, rem_cap, count_now, hour_int)

            with patch.object(env, "get_reward_info_and_response", hook):
                for step in range(1, steps + 1):
                    prev_count_1 = policy.count_1
                    prev_count_2 = policy.count_2
                    prev_dep = policy.departures.copy()
                    prev_rel = policy.released.copy()
                    prev_cred = policy.stats["departures_credited"]
                    load_before = policy.load.copy()

                    captured.clear()
                    action = policy.get_action(obs)

                    innov = None if policy.innovation is None else policy.innovation.copy()
                    sens = None if policy.sensitivity is None else policy.sensitivity.copy()
                    sig = float(np.median(policy.samples)) if len(policy.samples) >= 8 else None
                    resp_credited_now = (policy.stats["departures_credited"] > prev_cred)
                    load_after = policy.load.copy()

                    if len(policy.applied) >= 3 and policy.seen is not None:
                        rec = policy.applied[-3]
                        q_hvac = rec[2] + rec[0] * (rec[1] - policy.seen)
                    else:
                        q_hvac = np.zeros(policy.nz)

                    step_dep_now = float(max(0.0, (prev_count_2 - prev_count_1) if (prev_count_1 is not None and prev_count_2 is not None) else 0.0))
                    surp_now = None
                    if innov is not None and sens is not None and sig is not None and sig > 1e-3:
                        surp_now = _compute_surprise(policy, innov, sens) / sig

                    # Advance all pending events by 1 step
                    still_pending = []
                    for ev in pending_list:
                        age = step - ev["step_t0"]
                        if age == 1:
                            if surp_now is None:
                                continue
                            ev["p1"] = surp_now.copy()
                            ev["hvac_jump1"] = np.clip(np.abs(q_hvac - ev["q_hvac0"]) / 70.0, 0.0, 50.0)
                            ev["q_hvac1"] = q_hvac.copy()
                            ev["next_step_dep1"] = step_dep_now
                            ev["load_t1"] = load_after.copy()
                            still_pending.append(ev)
                        elif age == 2:
                            if surp_now is None:
                                continue
                            p0 = ev["p0"]
                            p1 = ev["p1"]
                            p2 = surp_now
                            p1_cap = np.minimum(p1, 0.35)
                            p2_cap = np.minimum(p2, 0.25)
                            persist2 = 0.84 * (p0 + p1_cap)
                            persist3 = 0.84 * (p0 + p1_cap + p2_cap)

                            ld2_raw = (ev["load_before0"] - ev["load_t1"]) / (policy.PERSON_W * ev["sig0"])
                            ld3_raw = (ev["load_before0"] - load_after) / (policy.PERSON_W * ev["sig0"])
                            ld2 = ld2_raw - np.median(ld2_raw)
                            ld3 = ld3_raw - np.median(ld3_raw)
                            for grp in policy.members:
                                if grp.size >= 4:
                                    ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])
                                    ld3[grp] = ld3_raw[grp] - np.median(ld3_raw[grp])

                            spread0 = ev["spread0"]
                            spread_p2 = 1.4826 * float(np.median(np.abs(persist2)))
                            spread_p3 = 1.4826 * float(np.median(np.abs(persist3)))
                            moved = ev["moved"]
                            nz = policy.nz
                            cut_idx = min(moved, nz - 1)
                            ord0 = np.argsort(-p0)
                            ord2 = np.argsort(-persist2)
                            ord3 = np.argsort(-persist3)
                            cut0, cut2, cut3 = float(p0[ord0[cut_idx]]), float(persist2[ord2[cut_idx]]), float(persist3[ord3[cut_idx]])
                            top0 = np.zeros(nz, dtype=bool); top0[ord0[:moved]] = True
                            top2 = np.zeros(nz, dtype=bool); top2[ord2[:moved]] = True
                            top3 = np.zeros(nz, dtype=bool); top3[ord3[:moved]] = True

                            hvac_jump2 = np.clip(np.abs(q_hvac - ev["q_hvac1"]) / 70.0, 0.0, 50.0)
                            count_now = float(obs[policy.count_col]) if policy.count_col is not None else 0.0
                            count_frac = count_now / max(policy.peak, 1.0)
                            est, low, high, _ = policy.debug

                            for z in range(nz):
                                if ev["resp_rel_before"][z]:
                                    continue
                                rcap = int(ev["rem_cap"][z])
                                if rcap <= 0:
                                    continue
                                p0_z, p1_z, p2_z = float(p0[z]), float(p1[z]), float(p2[z])
                                ps2_z, ps3_z = float(persist2[z]), float(persist3[z])
                                if p0_z < 0.20 and ps2_z < 0.25 and ev["y_dep"][z] == 0:
                                    continue
                                reb1 = float(np.clip(p1_z / max(p0_z, 0.25), -3.0, 3.0))
                                reb2 = float(np.clip(p2_z / max(p0_z, 0.25), -3.0, 3.0))
                                z0 = float(np.clip(p0_z / max(spread0, 0.04), -10.0, 50.0))
                                zp2 = float(np.clip(ps2_z / max(spread_p2, 0.04), -10.0, 50.0))
                                zp3 = float(np.clip(ps3_z / max(spread_p3, 0.04), -10.0, 50.0))
                                n2 = max(1.0, round(ps2_z))
                                n3 = max(1.0, round(ps3_z))
                                feat = [
                                    p0_z, p1_z, p2_z, ps2_z, ps3_z,
                                    reb1, reb2, float(min(p1_z, p2_z)),
                                    z0, zp2, zp3,
                                    float(top0[z]), float(top2[z]), float(top3[z]),
                                    float(p0_z - cut0), float(ps2_z - cut2), float(ps3_z - cut3),
                                    float(abs(ps2_z - n2)), float(abs(ps2_z - 1.0)),
                                    float(abs(ps3_z - n3)), float(abs(ps3_z - 1.0)),
                                    float(spread0), float(spread_p2), float(spread_p3),
                                    float(ev["hvac_jump0"][z]), float(ev["hvac_jump1"][z]), float(hvac_jump2[z]),
                                    float(ev["zone_noise_person"][z]),
                                    float(moved / nz), float(math.log1p(moved)), float(rcap),
                                    float(math.log(max(policy.area[z], 4.0) / 120.0)),
                                    float(count_frac), float(min(ev["next_step_dep1"], 10.0)), float(min(step_dep_now, 10.0)),
                                    float(np.clip(ld2[z], -5.0, 5.0)), float(np.clip(ld3[z], -5.0, 5.0)),
                                    float(math.log(max(ahu_sizes[z], 1.0))),
                                ]
                                rows_X.append(feat)
                                near_low = int((est[z] - low[z]) <= 0.6)
                                near_high = int((high[z] - est[z]) <= 0.6)
                                rows_meta.append([
                                    int(ev["step_t0"]), int(z), int(ev["y_dep"][z]), int(ev["y_occ_after"][z]),
                                    int(ev["resp_credited"]), near_low, near_high,
                                    int(moved), int(ev["cap"]), rcap, int(round(count_now)), int(ev["hour_int"]),
                                ])
                    pending_list = still_pending

                    # Register new departure event at step_t0 = step
                    if (prev_count_1 is not None and prev_count_2 is not None
                            and prev_count_1 < prev_count_2 and not policy.day_off and not policy.sense_dead
                            and surp_now is not None and occ_3 is not None and occ_4 is not None):
                        if int(round(occ_3.sum())) != int(round(prev_count_1)) or int(round(occ_4.sum())) != int(round(prev_count_2)):
                            raise RuntimeError(
                                f"Label alignment mismatch at step {step}: "
                                f"occ_3={occ_3.sum()} vs prev_count_1={prev_count_1}, "
                                f"occ_4={occ_4.sum()} vs prev_count_2={prev_count_2}"
                            )
                        moved = int(round(prev_count_2 - prev_count_1))
                        p0 = surp_now.copy()
                        spread0 = 1.4826 * float(np.median(np.abs(p0)))
                        y_dep = np.maximum(0, np.rint(occ_4 - occ_3).astype(int))
                        y_occ_after = np.rint(occ_3).astype(int)
                        cap = policy._capacity()
                        rem_cap = np.maximum(0, cap - prev_dep)
                        hvac_jump0 = np.clip(np.abs(q_hvac - prev_q_hvac) / 70.0, 0.0, 50.0)
                        znp = np.clip(policy.noise / np.maximum(policy.PERSON_W * sens * sig, 1e-4), 0.0, 10.0)
                        hr, _ = policy._clock(obs)
                        pending_list.append({
                            "step_t0": step, "p0": p0, "spread0": spread0, "moved": moved,
                            "y_dep": y_dep, "y_occ_after": y_occ_after,
                            "resp_credited": resp_credited_now,
                            "resp_rel_before": prev_rel,
                            "cap": cap, "rem_cap": rem_cap, "sig0": sig,
                            "hvac_jump0": hvac_jump0, "q_hvac0": q_hvac.copy(),
                            "load_before0": load_before.copy(),
                            "zone_noise_person": znp, "hour_int": int(hr),
                        })

                    prev_q_hvac = q_hvac
                    prev_load = load_after

                    obs, reward, term, trunc, _ = env.step(action)
                    ri, rr = captured[-1]
                    occ_now = np.array([float(ri.zone_reward_infos[r].average_occupancy) for r in room_ids])
                    occ_4, occ_3, occ_2, occ_1 = occ_3, occ_2, occ_1, occ_now

            X = np.asarray(rows_X, dtype=np.float32) if rows_X else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
            M = np.asarray(rows_meta, dtype=np.int32) if rows_meta else np.zeros((0, 12), dtype=np.int32)
            return scenario_id, X, M, time.perf_counter() - t0_wall
        finally:
            env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=2016)
    args = ap.parse_args()

    out_dir = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d66a4a7f-726d-4fec-8cd3-ae5259d69ac6/scratch/dep_dataset")
    out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        for sid, X, M, dt in ex.map(collect_scenario, [(s, args.steps) for s in args.scenarios]):
            safe = sid.replace("/", "__")
            np.savez_compressed(out_dir / f"{safe}.npz", X=X, M=M, feature_names=np.array(FEATURE_NAMES))
            pos = int((M[:, 2] >= 1).sum()) if len(M) else 0
            uncred_pos = int(((M[:, 2] >= 1) & (M[:, 4] == 0)).sum()) if len(M) else 0
            print(f"Collected {sid:30s}: rows={len(M):5d}, true_deps={pos:4d}, uncredited_true_deps={uncred_pos:4d} ({dt:.1f}s)", flush=True)
