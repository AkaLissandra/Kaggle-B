"""Collect strictly causal on-policy R051 thermal-residual + floorplan-graph + eligible-masked
departure datasets across 8 diverse development scenarios spanning all 4 development buildings
(building_train_1, _2, _4, _5). Never reads or touches confirmation buildings (_7, _8).

Saving per-event raw innovations + thermal features + floorplan neighbor stats enables
100% leak-free nested Leave-One-Building-Out (LOBO) training of:
  1. Causal Thermal Residual Denoiser GBDT (predicts systematic 1-step thermal model error),
  2. Eligible-masked, neighbor-aware, denoised Stage-1 (t0+1) & Stage-2 (t0+2) Occupancy GBDTs.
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

REPO = Path(__file__).resolve().parents[3]
STARTER = REPO / "starter-kit"
ALLOWED_BUILDINGS = {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}

BATCHES = {
    "A": [
        "building_train_2/fairbanks_2",
        "building_train_4/singapore_3",
        "building_train_1/fairbanks_1",
        "building_train_1/phoenix_5",
    ],
    "B": [
        "building_train_2/phoenix_6",
        "building_train_4/denver_2",
        "building_train_5/fairbanks_5",
        "building_train_5/phoenix_1",
    ],
}


def extract_floorplan_graph(zone_map, nz):
    """Extract normalized room-to-room shared wall adjacency weights and exterior wall fraction
    from public building_meta_data['zone_map']."""
    adj = np.zeros((nz, nz), dtype=np.float32)
    ext_frac = np.zeros(nz, dtype=np.float32)
    if zone_map is None:
        return adj, ext_frac
    grid = np.asarray(zone_map)
    if grid.ndim != 2 or grid.size > 6_000_000:
        return adj, ext_frac
    rows, cols = grid.shape
    interior = grid == 0
    label = np.zeros((rows, cols), dtype=np.int32)
    tag = 0
    for start in np.flatnonzero(interior.ravel()):
        r0, c0 = divmod(int(start), cols)
        if label[r0, c0]:
            continue
        tag += 1
        label[r0, c0] = tag
        stack = [(r0, c0)]
        while stack:
            r, c = stack.pop()
            for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                    label[rr, cc] = tag
                    stack.append((rr, cc))
    if tag != nz:
        return adj, ext_frac

    ext = np.zeros(nz, dtype=np.float32)
    wall_coords = np.argwhere(grid == 1)
    for r, c in wall_coords:
        if 0 < r < rows - 1:
            u, d = label[r - 1, c], label[r + 1, c]
            if u > 0 and d > 0 and u != d:
                adj[u - 1, d - 1] += 1.0
                adj[d - 1, u - 1] += 1.0
            elif u > 0 and grid[r + 1, c] == 2:
                ext[u - 1] += 1.0
            elif d > 0 and grid[r - 1, c] == 2:
                ext[d - 1] += 1.0
        if 0 < c < cols - 1:
            l, rg = label[r, c - 1], label[r, c + 1]
            if l > 0 and rg > 0 and l != rg:
                adj[l - 1, rg - 1] += 1.0
                adj[rg - 1, l - 1] += 1.0
            elif l > 0 and grid[r, c + 1] == 2:
                ext[l - 1] += 1.0
            elif rg > 0 and grid[r, c - 1] == 2:
                ext[rg - 1] += 1.0
    tot_perim = adj.sum(axis=1) + ext
    ext_frac = np.where(tot_perim > 0, ext / tot_perim, 0.0).astype(np.float32)
    row_sum = adj.sum(axis=1, keepdims=True)
    adj_norm = np.where(row_sum > 0, adj / np.maximum(row_sum, 1e-6), 0.0).astype(np.float32)
    return adj_norm, ext_frac


def build_thermal_features(seen_pre, mass_pre, amb, q_hvac, prev_q_hvac, noise_pre, prev_innov, load_pre, gain_ratio, area_log, hr, comfort, adj_norm, ext_frac):
    """Strictly causal 15-feature matrix (nz, 15) predicting systematic 1-step thermal residual."""
    nz = seen_pre.size
    nbr_tdiff = (adj_norm @ seen_pre) - seen_pre
    sin_h = math.sin(2.0 * math.pi * hr / 24.0)
    cos_h = math.cos(2.0 * math.pi * hr / 24.0)
    X = np.empty((nz, 15), dtype=np.float32)
    X[:, 0] = seen_pre - mass_pre
    X[:, 1] = seen_pre - amb
    X[:, 2] = q_hvac / 1000.0
    X[:, 3] = (q_hvac - prev_q_hvac) / 1000.0
    X[:, 4] = noise_pre
    X[:, 5] = prev_innov
    X[:, 6] = load_pre / 1000.0
    X[:, 7] = gain_ratio
    X[:, 8] = area_log
    X[:, 9] = sin_h
    X[:, 10] = cos_h
    X[:, 11] = seen_pre - comfort[0]
    X[:, 12] = comfort[1] - seen_pre
    X[:, 13] = nbr_tdiff
    X[:, 14] = ext_frac
    return X


def collect_one(args):
    sid, steps, out_dir = args
    bldg = sid.split("/")[0]
    if bldg not in ALLOWED_BUILDINGS:
        raise ValueError(f"Forbidden building: {bldg}")
    t0 = time.monotonic()
    sys.path.insert(0, str(REPO))
    from research.policies.responsive_ml_twostage import ResponsiveMLTwoStagePolicy

    sdir = STARTER / "smart_buildings/training_scenarios" / sid
    with patch.object(sys, "path", [str(STARTER), *sys.path]), chdir(STARTER):
        from smart_buildings import evaluate
        env = evaluate.load_hybrid_environment(sdir / "config.gin")
        try:
            env.metrics_path = None
            meta = evaluate.create_building_meta_data(env, sdir)
            spec = env.action_spec()
            pol = ResponsiveMLTwoStagePolicy(meta, spec)
            nz = pol.nz
            adj_norm, ext_frac = extract_floorplan_graph(meta.get("zone_map"), nz)
            room_ids = [z.replace("VAV_", "room_") for z in pol.zones]
            ahu_sizes = np.array([pol.members[pol.zone_ahu[z]].size for z in range(nz)], dtype=np.float32)
            area_log = np.log(np.maximum(pol.area, 4.0) / 120.0).astype(np.float32)

            obs, _ = env.reset()
            captured = []
            orig_get = env.get_reward_info_and_response
            def hook():
                ri, rr = orig_get()
                captured.append((ri, rr))
                return ri, rr

            occ_1 = occ_2 = occ_3 = occ_4 = None
            prev_innov = np.zeros(nz, dtype=np.float32)
            prev_q_hvac = np.zeros(nz, dtype=np.float32)

            # Thermal residual training rows (daytime occupied, subsampled every 2nd step)
            th_X_list = []
            th_y_list = []

            # Event-level records (each event stores all nz zones for t0, t0+1, t0+2)
            pending = []
            events = []

            with patch.object(env, "get_reward_info_and_response", hook):
                for step in range(1, steps + 1):
                    # Pre-step snapshot (causal state BEFORE processing obs at this step)
                    seen_pre = None if pol.seen is None else pol.seen.copy()
                    mass_pre = None if pol.mass is None else pol.mass.copy()
                    noise_pre = pol.noise.copy()
                    load_pre = pol.load.copy()
                    gain_ratio = (pol.gain / np.maximum(pol.gain0, 1e-9)).astype(np.float32)

                    prev_count_1 = pol.count_1
                    prev_count_2 = pol.count_2
                    prev_dep_tot = (pol.departures + pol.ml_departures).copy()
                    prev_rel_all = (
                        pol.released
                        | (
                            ~pol.ml_invalid
                            & (pol.ml_departures > 0)
                            & ((pol.departures + pol.ml_departures) >= pol._capacity())
                        )
                    ).copy()
                    prev_cred = pol.stats["departures_credited"]

                    captured.clear()
                    action = pol.get_action(obs)

                    innov = None if pol.innovation is None else pol.innovation.copy().astype(np.float32)
                    sens = None if pol.sensitivity is None else pol.sensitivity.copy().astype(np.float32)
                    load_after = pol.load.copy().astype(np.float32)
                    q_hvac = pol._q_hvac_now.copy().astype(np.float32)
                    hr = pol._cur_hour
                    resp_credited_now = pol.stats["departures_credited"] > prev_cred

                    # Outdoor temp from observation (strictly causal!)
                    outside_vals = [
                        pol._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
                        for c in pol.outside_col if c is not None
                    ]
                    amb_obs = float(np.mean(outside_vals)) if outside_vals else 290.0

                    # Build causal thermal features for THIS step's innovation (available when pol._observe ran)
                    th_feat_now = None
                    if seen_pre is not None and mass_pre is not None and innov is not None:
                        th_feat_now = build_thermal_features(
                            seen_pre, mass_pre, amb_obs, q_hvac, prev_q_hvac,
                            noise_pre, prev_innov, load_pre, gain_ratio,
                            area_log, hr, pol.comfort, adj_norm, ext_frac,
                        )
                        # Subsample occupied daytime steps for thermal residual denoiser training
                        # Exclude steps with known count change so denoiser learns pure thermal error, NOT occupancy steps!
                        no_occ_step = (
                            prev_count_1 is not None and prev_count_2 is not None
                            and abs(prev_count_1 - prev_count_2) < 0.5
                        )
                        if step % 2 == 0 and pol._cur_now and no_occ_step and (prev_count_1 or 0.0) > 0:
                            th_X_list.append(th_feat_now)
                            th_y_list.append(innov.copy())

                    # Sig estimate (use Bayesian shrunk sig if >=2 samples so we ALSO collect Day-2 fairbanks_2 events!)
                    n_s = len(pol.samples)
                    if n_s >= 8:
                        sig_now = float(np.median(pol.samples))
                    elif n_s >= 2:
                        sig_now = (n_s * float(np.median(pol.samples)) + 2.0 * 1.05) / (n_s + 2.0)
                    else:
                        sig_now = 1.05

                    step_dep_now = float(
                        max(0.0, (prev_count_2 - prev_count_1) if (prev_count_1 is not None and prev_count_2 is not None) else 0.0)
                    )
                    seen_now = pol.seen.copy().astype(np.float32) if pol.seen is not None else np.full(nz, 294.0, dtype=np.float32)

                    # Advance pending departure events
                    still = []
                    for ev in pending:
                        age = step - ev["step_t0"]
                        if age == 1:
                            if innov is None or sens is None or th_feat_now is None:
                                continue
                            ev["innov1"] = innov
                            ev["sens1"] = sens
                            ev["th1"] = th_feat_now
                            ev["q_hvac1"] = q_hvac
                            ev["load_t1"] = load_after
                            ev["seen1"] = seen_now
                            ev["next_step_dep1"] = step_dep_now
                            still.append(ev)
                        elif age == 2:
                            if innov is None or sens is None or th_feat_now is None:
                                continue
                            ev["innov2"] = innov
                            ev["sens2"] = sens
                            ev["th2"] = th_feat_now
                            ev["q_hvac2"] = q_hvac
                            ev["load_t2"] = load_after
                            ev["next_step_dep2"] = step_dep_now
                            count_now = float(obs[pol.count_col]) if pol.count_col is not None else 0.0
                            ev["count_frac"] = float(count_now / max(pol.peak, 1.0))
                            ev["count_now"] = int(round(count_now))
                            est, low, high, _ = pol.debug
                            ev["near_low"] = ((est - low) <= 0.6).astype(np.int8)
                            ev["near_high"] = ((high - est) <= 0.6).astype(np.int8)
                            events.append(ev)
                    pending = still

                    # Queue new daytime departure event (strictly hour < 19)
                    if (
                        prev_count_1 is not None and prev_count_2 is not None
                        and prev_count_1 < prev_count_2
                        and not pol.day_off and not pol.sense_dead
                        and int(hr) < 19
                        and innov is not None and sens is not None and th_feat_now is not None
                        and occ_3 is not None and occ_4 is not None
                    ):
                        if int(round(occ_3.sum())) != int(round(prev_count_1)) or int(round(occ_4.sum())) != int(round(prev_count_2)):
                            raise RuntimeError(f"Alignment mismatch in {sid} step {step}")
                        moved = int(round(prev_count_2 - prev_count_1))
                        y_dep = np.maximum(0, np.rint(occ_4 - occ_3).astype(np.int8))
                        y_occ_after = np.rint(occ_3).astype(np.int8)
                        cap = pol._capacity()
                        rem_cap = np.maximum(0, cap - prev_dep_tot).astype(np.int8)
                        eligible = ((~prev_rel_all) & (~pol.ml_invalid) & (rem_cap > 0)).astype(np.int8)
                        pending.append({
                            "step_t0": step,
                            "hour_int": int(hr),
                            "moved": moved,
                            "cap": int(cap),
                            "sig0": float(sig_now),
                            "resp_credited": int(resp_credited_now),
                            "innov0": innov,
                            "sens0": sens,
                            "th0": th_feat_now,
                            "noise0": pol.noise.copy().astype(np.float32),
                            "q_hvac0": q_hvac,
                            "prev_q_hvac0": prev_q_hvac.copy(),
                            "load_before0": load_pre.copy().astype(np.float32),
                            "seen0": seen_now,
                            "prev_rel_all": prev_rel_all.astype(np.int8),
                            "prev_dep_tot": prev_dep_tot.astype(np.int8),
                            "rem_cap": rem_cap,
                            "eligible": eligible,
                            "y_dep": y_dep,
                            "y_occ_after": y_occ_after,
                        })

                    if innov is not None:
                        prev_innov = innov.copy()
                    prev_q_hvac = q_hvac.copy()

                    obs, reward, term, trunc, _ = env.step(action)
                    ri, rr = captured[-1]
                    z_occ = np.zeros(nz, dtype=np.float32)
                    for i, rn in enumerate(room_ids):
                        zi = ri.zone_reward_infos.get(rn)
                        if zi is not None:
                            z_occ[i] = float(zi.average_occupancy)
                    occ_4, occ_3, occ_2, occ_1 = occ_3, occ_2, occ_1, z_occ

            # Pack arrays cleanly for fast leak-free LOBO
            n_ev = len(events)
            out_path = Path(out_dir) / f"{sid.replace('/', '__')}.npz"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_path,
                sid=sid,
                building=bldg,
                nz=nz,
                zone_ahu=pol.zone_ahu.astype(np.int32),
                ahu_sizes=ahu_sizes,
                area_log=area_log,
                adj_norm=adj_norm,
                ext_frac=ext_frac,
                th_X=np.vstack(th_X_list) if th_X_list else np.zeros((0, 15), dtype=np.float32),
                th_y=np.concatenate(th_y_list) if th_y_list else np.zeros((0,), dtype=np.float32),
                ev_step_t0=np.array([e["step_t0"] for e in events], dtype=np.int32),
                ev_hour=np.array([e["hour_int"] for e in events], dtype=np.int16),
                ev_moved=np.array([e["moved"] for e in events], dtype=np.int16),
                ev_cap=np.array([e["cap"] for e in events], dtype=np.int8),
                ev_sig0=np.array([e["sig0"] for e in events], dtype=np.float32),
                ev_resp_credited=np.array([e["resp_credited"] for e in events], dtype=np.int8),
                ev_count_frac=np.array([e["count_frac"] for e in events], dtype=np.float32),
                ev_count_now=np.array([e["count_now"] for e in events], dtype=np.int16),
                ev_next_dep1=np.array([e["next_step_dep1"] for e in events], dtype=np.float32),
                ev_next_dep2=np.array([e["next_step_dep2"] for e in events], dtype=np.float32),
                ev_innov0=np.stack([e["innov0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_innov1=np.stack([e["innov1"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_innov2=np.stack([e["innov2"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_sens0=np.stack([e["sens0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_sens1=np.stack([e["sens1"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_sens2=np.stack([e["sens2"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_th0=np.stack([e["th0"] for e in events]) if n_ev else np.zeros((0, nz, 15), dtype=np.float32),
                ev_th1=np.stack([e["th1"] for e in events]) if n_ev else np.zeros((0, nz, 15), dtype=np.float32),
                ev_th2=np.stack([e["th2"] for e in events]) if n_ev else np.zeros((0, nz, 15), dtype=np.float32),
                ev_noise0=np.stack([e["noise0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_q0=np.stack([e["q_hvac0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_pq0=np.stack([e["prev_q_hvac0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_q1=np.stack([e["q_hvac1"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_q2=np.stack([e["q_hvac2"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_lb0=np.stack([e["load_before0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_lt1=np.stack([e["load_t1"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_lt2=np.stack([e["load_t2"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_seen0=np.stack([e["seen0"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_seen1=np.stack([e["seen1"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.float32),
                ev_prev_rel=np.stack([e["prev_rel_all"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_prev_dep=np.stack([e["prev_dep_tot"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_rem_cap=np.stack([e["rem_cap"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_eligible=np.stack([e["eligible"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_y_dep=np.stack([e["y_dep"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_y_occ=np.stack([e["y_occ_after"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_near_low=np.stack([e["near_low"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
                ev_near_high=np.stack([e["near_high"] for e in events]) if n_ev else np.zeros((0, nz), dtype=np.int8),
            )
            tot_pos = int(sum((e["y_dep"] >= 1).sum() for e in events if e["resp_credited"] == 0))
            return sid, n_ev, tot_pos, len(th_X_list), time.monotonic() - t0
        finally:
            env.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", choices=["A", "B", "all"], required=True)
    ap.add_argument("--steps", type=int, default=1440)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    sids = BATCHES["A"] + BATCHES["B"] if args.batch == "all" else BATCHES[args.batch]
    jobs = [(s, args.steps, args.out_dir) for s in sids]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for sid, n_ev, tot_pos, n_th, dt in ex.map(collect_one, jobs):
            print(f"collected {sid:30s}: events={n_ev:3d} uncred_pos={tot_pos:3d} th_steps={n_th:3d} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
