"""Strict nested Leave-One-Building-Out (LOBO) trainer & ablation benchmark for R052:
1. Causal Thermal Residual Denoiser GBDT (15 features including floorplan neighbor temp diff & ext_frac)
   trained strictly on held-in buildings to remove systematic thermal model errors from `innovation`.
2. Eligible-only masked + floorplan-graph + thermal-denoised Stage-1 (t0+1) & Stage-2 (t0+2)
   Occupancy Departure GBDTs with near-band false-positive cost-aware weighting.
3. Also audits 2-person same-zone departure recovery (`y_dep >= 2` when `rem_cap >= 2` & `moved >= 2`).

Strictly uses development buildings ONLY (building_train_1, _2, _4, _5).
Never reads, trains, or tunes on confirmation buildings (building_train_7, _8).
"""
import argparse
import base64
import glob
import json
import math
import zlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

ALLOWED_BUILDINGS = {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}
PERSON_W = 70.0


def export_gbdt_clf(clf, feat_names):
    init_raw = float(clf.init_.class_prior_[1])
    init_logit = math.log(init_raw / max(1.0 - init_raw, 1e-12))
    trees = []
    for est in clf.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "f": [int(x) for x in t.feature.tolist()],
            "t": [round(float(x), 6) for x in t.threshold.tolist()],
            "l": [int(x) for x in t.children_left.tolist()],
            "r": [int(x) for x in t.children_right.tolist()],
            "v": [round(float(x), 6) for x in t.value[:, 0, 0].tolist()],
        })
    return {"init": round(init_logit, 6), "lr": float(clf.learning_rate), "features": list(feat_names), "trees": trees}


def export_gbdt_reg(reg, feat_names):
    init_val = float(reg.init_.constant_[0, 0])
    trees = []
    for est in reg.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "f": [int(x) for x in t.feature.tolist()],
            "t": [round(float(x), 6) for x in t.threshold.tolist()],
            "l": [int(x) for x in t.children_left.tolist()],
            "r": [int(x) for x in t.children_right.tolist()],
            "v": [round(float(x), 6) for x in t.value[:, 0, 0].tolist()],
        })
    return {"init": round(init_val, 6), "lr": float(reg.learning_rate), "features": list(feat_names), "trees": trees}


def predict_exported(model, X, is_clf=True):
    n = X.shape[0]
    raw = np.full(n, model["init"], dtype=np.float64)
    lr = model["lr"]
    for tr in model["trees"]:
        f, th, lf, rg, val = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(n):
            node = 0
            while lf[node] != -1:
                node = lf[node] if X[i, f[node]] <= th[node] else rg[node]
            raw[i] += lr * val[node]
    if is_clf:
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
    return raw


def _compute_surprise(innov, sens, members):
    raw = -innov / np.maximum(PERSON_W * sens, 1e-6)
    surp = raw - np.median(raw)
    for grp in members:
        if grp.size >= 4:
            surp[grp] = raw[grp] - np.median(raw[grp])
    return surp


def _eligible_stats(vals, el_mask, moved):
    """Rank & spread strictly among eligible (unreleased) zones."""
    el_idx = np.flatnonzero(el_mask)
    n_el = el_idx.size
    if n_el == 0:
        return 0.0, 9.9, np.zeros(vals.size, dtype=bool), 0.25
    v_el = vals[el_idx]
    spread = 1.4826 * float(np.median(np.abs(v_el)))
    ord_el = el_idx[np.argsort(-v_el)]
    top = np.zeros(vals.size, dtype=bool)
    top[ord_el[:min(moved, n_el)]] = True
    cut = float(vals[ord_el[moved]]) if n_el > moved else -1.0
    top1 = float(vals[ord_el[0]])
    return cut, spread, top, top1


def _all_stats(vals, moved):
    nz = vals.size
    spread = 1.4826 * float(np.median(np.abs(vals)))
    ord_a = np.argsort(-vals)
    top = np.zeros(nz, dtype=bool)
    top[ord_a[:min(moved, nz)]] = True
    cut = float(vals[ord_a[min(moved, nz - 1)]])
    return cut, spread, top


STAGE1_FEATURES = [
    # Core 25 features (now eligible-masked for top/cut/spread)
    "p0", "z0_el", "top0_el", "gap_cut0_el", "spread0_el",
    "hvac_jump0", "zone_noise_person",
    "moved_frac", "log_moved", "rem_cap",
    "area_log", "count_frac", "ahu_size_log",
    "p1", "persist2", "rebound1", "z_ps2_el", "top2_el",
    "gap_cut2_el", "dist_int_p2", "dist_one_p2",
    "spread_p2_el", "hvac_jump1", "next_dep1",
    "load_drop2_norm",
    # New eligible-context & relative ranking features (5)
    "n_el_over_moved", "p0_over_top1_el", "ps2_over_top1_el", "prev_dep_z", "spread0_all",
    # New floorplan graph wall-leakage features (5)
    "ext_frac", "nbr_rel_frac", "nbr_tdiff0", "nbr_dt1", "nbr_p0_mean",
    # New thermal-residual-denoised features (8)
    "p0_den", "p1_den", "persist2_den", "z_ps2_den_el",
    "gap_cut0_den_el", "gap_cut2_den_el", "top2_den_el", "spread0_den_el",
]

STAGE2_EXTRA_FEATURES = [
    "p2", "persist3", "rebound2", "min_p1_p2", "z_ps3_el",
    "top3_el", "gap_cut3_el", "dist_int_p3", "dist_one_p3",
    "spread_p3_el", "hvac_jump2", "next_dep2", "load_drop3_norm",
    "p2_den", "persist3_den", "z_ps3_den_el", "gap_cut3_den_el", "top3_den_el",
]

STAGE2_FEATURES = STAGE1_FEATURES + STAGE2_EXTRA_FEATURES


def build_event_matrices(item, th_reg):
    """Build Stage-1 (43-feat), Stage-2 (61-feat), R051-raw (25-feat), and meta arrays for one scenario."""
    nz = int(item["nz"])
    zone_ahu = item["zone_ahu"]
    na = int(zone_ahu.max()) + 1
    members = [np.flatnonzero(zone_ahu == a) for a in range(na)]
    ahu_size_log = np.log(np.maximum(item["ahu_sizes"], 1.0))
    area_log = item["area_log"]
    adj_norm = item["adj_norm"]
    ext_frac = item["ext_frac"]

    n_ev = len(item["ev_step_t0"])
    if n_ev == 0:
        return np.zeros((0, len(STAGE2_FEATURES)), np.float32), np.zeros((0, 25), np.float32), np.zeros((0, 12), np.float32)

    # Batch-predict thermal residual for all events at t0, t1, t2
    th0_hat = th_reg.predict(item["ev_th0"].reshape(-1, 15)).reshape(n_ev, nz)
    th1_hat = th_reg.predict(item["ev_th1"].reshape(-1, 15)).reshape(n_ev, nz)
    th2_hat = th_reg.predict(item["ev_th2"].reshape(-1, 15)).reshape(n_ev, nz)

    X_full = []
    X_r51 = []
    M_rows = []

    for e in range(n_ev):
        sig0 = float(item["ev_sig0"][e])
        if sig0 <= 1e-3:
            continue
        moved = int(item["ev_moved"][e])
        el = item["ev_eligible"][e] > 0
        n_el = int(el.sum())
        if n_el == 0:
            continue

        # Raw surprises
        p0 = _compute_surprise(item["ev_innov0"][e], item["ev_sens0"][e], members) / sig0
        p1 = _compute_surprise(item["ev_innov1"][e], item["ev_sens1"][e], members) / sig0
        p2 = _compute_surprise(item["ev_innov2"][e], item["ev_sens2"][e], members) / sig0
        ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
        ps3 = 0.84 * (p0 + np.minimum(p1, 0.35) + np.minimum(p2, 0.25))

        # Thermal-denoised surprises
        p0_d = _compute_surprise(item["ev_innov0"][e] - th0_hat[e], item["ev_sens0"][e], members) / sig0
        p1_d = _compute_surprise(item["ev_innov1"][e] - th1_hat[e], item["ev_sens1"][e], members) / sig0
        p2_d = _compute_surprise(item["ev_innov2"][e] - th2_hat[e], item["ev_sens2"][e], members) / sig0
        ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))
        ps3_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35) + np.minimum(p2_d, 0.25))

        # Eligible-only stats (raw + denoised)
        cut0_el, sp0_el, top0_el, top1_p0 = _eligible_stats(p0, el, moved)
        cut2_el, sp2_el, top2_el, top1_ps2 = _eligible_stats(ps2, el, moved)
        cut3_el, sp3_el, top3_el, _ = _eligible_stats(ps3, el, moved)

        cut0_d, sp0_d, _, _ = _eligible_stats(p0_d, el, moved)
        cut2_d, sp2_d, top2_d, _ = _eligible_stats(ps2_d, el, moved)
        cut3_d, sp3_d, top3_d, _ = _eligible_stats(ps3_d, el, moved)

        # All-zone stats (for apples-to-apples R051 baseline comparison!)
        cut0_all, sp0_all, top0_all = _all_stats(p0, moved)
        cut2_all, sp2_all, top2_all = _all_stats(ps2, moved)

        # Load drops
        ld2_raw = (item["ev_lb0"][e] - item["ev_lt1"][e]) / (PERSON_W * sig0)
        ld3_raw = (item["ev_lb0"][e] - item["ev_lt2"][e]) / (PERSON_W * sig0)
        ld2 = ld2_raw - np.median(ld2_raw)
        ld3 = ld3_raw - np.median(ld3_raw)
        for grp in members:
            if grp.size >= 4:
                ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])
                ld3[grp] = ld3_raw[grp] - np.median(ld3_raw[grp])

        hj0 = np.clip(np.abs(item["ev_q0"][e] - item["ev_pq0"][e]) / 70.0, 0.0, 50.0)
        hj1 = np.clip(np.abs(item["ev_q1"][e] - item["ev_q0"][e]) / 70.0, 0.0, 50.0)
        hj2 = np.clip(np.abs(item["ev_q2"][e] - item["ev_q1"][e]) / 70.0, 0.0, 50.0)
        znp = np.clip(item["ev_noise0"][e] / np.maximum(PERSON_W * item["ev_sens0"][e] * sig0, 1e-4), 0.0, 10.0)

        # Floorplan graph features
        seen0 = item["ev_seen0"][e]
        seen1 = item["ev_seen1"][e]
        nbr_rel = adj_norm @ item["ev_prev_rel"][e].astype(np.float32)
        nbr_td0 = (adj_norm @ seen0) - seen0
        nbr_dt1 = adj_norm @ (seen1 - seen0)
        nbr_p0 = adj_norm @ p0

        cf = float(item["ev_count_frac"][e])
        nd1 = float(min(item["ev_next_dep1"][e], 10.0))
        nd2 = float(min(item["ev_next_dep2"][e], 10.0))
        n_el_ratio = float(min(n_el / max(moved, 1), 20.0))

        y_dep = item["ev_y_dep"][e]
        y_occ = item["ev_y_occ"][e]
        rem_cap = item["ev_rem_cap"][e]
        prev_dep = item["ev_prev_dep"][e]
        nl = item["ev_near_low"][e]
        nh = item["ev_near_high"][e]

        for z in np.flatnonzero(el):
            p0z, p1z, p2z = float(p0[z]), float(p1[z]), float(p2[z])
            ps2z, ps3z = float(ps2[z]), float(ps3[z])
            p0dz, p1dz, p2dz = float(p0_d[z]), float(p1_d[z]), float(p2_d[z])
            ps2dz, ps3dz = float(ps2_d[z]), float(ps3_d[z])
            if p0z < 0.20 and ps2z < 0.25 and p0dz < 0.20 and ps2dz < 0.25 and y_dep[z] == 0:
                continue
            reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
            reb2 = float(np.clip(p2z / max(p0z, 0.25), -3.0, 3.0))
            z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
            zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
            zp3_el = float(np.clip(ps3z / max(sp3_el, 0.04), -10.0, 50.0))
            zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
            zp3_d = float(np.clip(ps3dz / max(sp3_d, 0.04), -10.0, 50.0))
            n2 = max(1.0, round(ps2z))
            n3 = max(1.0, round(ps3z))

            f_s1 = [
                p0z, z0_el, float(top0_el[z]), float(p0z - cut0_el), float(sp0_el),
                float(hj0[z]), float(znp[z]),
                float(moved / nz), float(math.log1p(moved)), float(rem_cap[z]),
                float(area_log[z]), cf, float(ahu_size_log[z]),
                p1z, ps2z, reb1, zp2_el, float(top2_el[z]),
                float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2_el), float(hj1[z]), nd1,
                float(np.clip(ld2[z], -5.0, 5.0)),
                n_el_ratio,
                float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                float(prev_dep[z]), float(sp0_all),
                float(ext_frac[z]), float(nbr_rel[z]), float(nbr_td0[z]), float(nbr_dt1[z]), float(nbr_p0[z]),
                p0dz, p1dz, ps2dz, zp2_d,
                float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
            ]
            f_s2 = [
                p2z, ps3z, reb2, float(min(p1z, p2z)), zp3_el,
                float(top3_el[z]), float(ps3z - cut3_el), float(abs(ps3z - n3)), float(abs(ps3z - 1.0)),
                float(sp3_el), float(hj2[z]), nd2, float(np.clip(ld3[z], -5.0, 5.0)),
                p2dz, ps3dz, zp3_d, float(ps3dz - cut3_d), float(top3_d[z]),
            ]
            X_full.append(f_s1 + f_s2)

            z0_all = float(np.clip(p0z / max(sp0_all, 0.04), -10.0, 50.0))
            zp2_all = float(np.clip(ps2z / max(sp2_all, 0.04), -10.0, 50.0))
            X_r51.append([
                p0z, z0_all, float(top0_all[z]), float(p0z - cut0_all), float(sp0_all),
                float(hj0[z]), float(znp[z]),
                float(moved / nz), float(math.log1p(moved)), float(rem_cap[z]),
                float(area_log[z]), cf, float(ahu_size_log[z]),
                p1z, ps2z, reb1, zp2_all, float(top2_all[z]),
                float(ps2z - cut2_all), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2_all), float(hj1[z]), nd1,
                float(np.clip(ld2[z], -5.0, 5.0)),
            ])
            M_rows.append([
                int(item["ev_step_t0"][e]), int(z), int(y_dep[z]), int(y_occ[z]),
                int(item["ev_resp_credited"][e]), int(nl[z]), int(nh[z]),
                int(moved), int(item["ev_cap"][e]), int(rem_cap[z]),
                int(item["ev_count_now"][e]), int(item["ev_hour"][e]),
            ])

    return (
        np.asarray(X_full, dtype=np.float32),
        np.asarray(X_r51, dtype=np.float32),
        np.asarray(M_rows, dtype=np.float32),
    )


def eval_2stage(X_list, M_list, p1_list, p2_list, fidx, thr1, thr2, dual_den_guard=False, sp_max=0.40, ps_max=1.65, sids=None):
    tot = tp = fp = nbs = nbfp = s2tp = s2fp = 0
    by_sc = {}
    for k, (X, M, pr1, pr2) in enumerate(zip(X_list, M_list, p1_list, p2_list)):
        if len(M) == 0:
            continue
        u = M[:, 4] == 0
        Xu, Mu, p1u, p2u = X[u], M[u], pr1[u], pr2[u]
        y = Mu[:, 2] >= 1
        nb = (Mu[:, 5] == 1) | (Mu[:, 6] == 1)
        znp = Xu[:, fidx["zone_noise_person"]]
        ps2 = Xu[:, fidx["persist2"]]
        ps3 = Xu[:, fidx["persist3"]]
        ps2d = Xu[:, fidx["persist2_den"]]
        ps3d = Xu[:, fidx["persist3_den"]]
        sp0 = Xu[:, fidx["spread0_el"]]
        sp_ok = sp0 <= sp_max
        g1 = (ps2 >= 0.55) & (ps2 <= ps_max) & (znp <= 0.65) & sp_ok
        g2 = (ps3 >= 0.55) & (ps3 <= ps_max) & (znp <= 0.65) & sp_ok
        if dual_den_guard:
            g1 = g1 & (ps2d >= 0.50) & (ps2d <= ps_max)
            g2 = g2 & (ps3d >= 0.50) & (ps3d <= ps_max)
        sel1 = np.zeros(len(Mu), dtype=bool)
        sel2 = np.zeros(len(Mu), dtype=bool)
        for st in np.unique(Mu[:, 0]):
            idx = np.flatnonzero(Mu[:, 0] == st)
            mv = int(Mu[idx[0], 7])
            c1 = idx[g1[idx] & (p1u[idx] >= thr1)]
            if c1.size > mv:
                c1 = c1[np.argsort(-p1u[c1])[:mv]]
            sel1[c1] = True
            lo = mv - int(c1.size)
            if lo > 0 and thr2 <= 1.0:
                rem = idx[~sel1[idx]]
                c2 = rem[g2[rem] & (p2u[rem] >= thr2)]
                if c2.size > lo:
                    c2 = c2[np.argsort(-p2u[c2])[:lo]]
                sel2[c2] = True
        sel = sel1 | sel2
        sc_tot = int(y.sum())
        sc_tp = int((sel & y).sum())
        sc_fp = int((sel & ~y).sum())
        sc_nbs = int((sel & nb).sum())
        sc_nbfp = int((sel & nb & ~y).sum())
        sc_s2tp = int((sel2 & y).sum())
        sc_s2fp = int((sel2 & ~y).sum())
        tot += sc_tot; tp += sc_tp; fp += sc_fp; nbs += sc_nbs; nbfp += sc_nbfp; s2tp += sc_s2tp; s2fp += sc_s2fp
        if sids is not None:
            by_sc[sids[k]] = {
                "uncredited_true_deps": sc_tot, "tp": sc_tp, "fp": sc_fp,
                "stage2_tp": sc_s2tp, "stage2_fp": sc_s2fp,
                "precision": sc_tp / max(1, sc_tp + sc_fp),
                "recall": sc_tp / max(1, sc_tot),
                "near_band_selected": sc_nbs, "near_band_fp": sc_nbfp,
                "near_band_fp_rate": sc_nbfp / max(1, sc_nbs),
            }
    return {
        "pooled": {
            "uncredited_true_deps": tot, "tp": tp, "fp": fp,
            "stage2_tp": s2tp, "stage2_fp": s2fp,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tot),
            "near_band_selected": nbs, "near_band_fp": nbfp,
            "near_band_fp_rate": nbfp / max(1, nbs),
        },
        "by_scenario": by_sc,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-model", default=None)
    ap.add_argument("--out-audit", default=None)
    args = ap.parse_args()

    items = []
    for f in sorted(glob.glob(str(Path(args.data_dir) / "*.npz"))):
        d = dict(np.load(f, allow_pickle=True))
        bldg = str(d["building"])
        if bldg not in ALLOWED_BUILDINGS:
            raise ValueError(f"Forbidden building: {bldg}")
        items.append(d)
    buildings = sorted(set(str(it["building"]) for it in items))
    print(f"Loaded {len(items)} dev scenarios across {len(buildings)} buildings: {buildings}", flush=True)

    fidx = {n: i for i, n in enumerate(STAGE2_FEATURES)}
    n_s1 = len(STAGE1_FEATURES)

    oof_sids, oof_X, oof_Xr51, oof_M = [], [], [], []
    oof_r51_p1 = []
    oof_s1_plain, oof_s2_plain = [], []
    th_maes = {}

    for hb in buildings:
        tr_thX = np.vstack([it["th_X"] for it in items if str(it["building"]) != hb])
        tr_thy = np.concatenate([it["th_y"] for it in items if str(it["building"]) != hb])
        if len(tr_thy) > 45000:
            rng = np.random.RandomState(42)
            sub = rng.choice(len(tr_thy), 45000, replace=False)
            tr_thX, tr_thy = tr_thX[sub], tr_thy[sub]
        th_reg = GradientBoostingRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.08,
            min_samples_leaf=40, subsample=0.80, random_state=42,
        ).fit(tr_thX, tr_thy)

        ho_thX = np.vstack([it["th_X"] for it in items if str(it["building"]) == hb])
        ho_thy = np.concatenate([it["th_y"] for it in items if str(it["building"]) == hb])
        raw_mae = float(np.mean(np.abs(ho_thy)))
        den_mae = float(np.mean(np.abs(ho_thy - th_reg.predict(ho_thX))))
        th_maes[hb] = {"raw_mae": raw_mae, "denoised_mae": den_mae, "reduction": 1.0 - den_mae / max(raw_mae, 1e-9)}
        print(f"  [LOBO {hb}] Thermal Denoiser MAE: {raw_mae:.5f} -> {den_mae:.5f} ({100*th_maes[hb]['reduction']:+.1f}%)", flush=True)

        tr_X, tr_Xr51, tr_M = [], [], []
        ho_sids, ho_X, ho_Xr51, ho_M = [], [], [], []
        for it in items:
            Xf, Xr, Mm = build_event_matrices(it, th_reg)
            if str(it["building"]) == hb:
                ho_sids.append(str(it["sid"]))
                ho_X.append(Xf); ho_Xr51.append(Xr); ho_M.append(Mm)
            else:
                tr_X.append(Xf); tr_Xr51.append(Xr); tr_M.append(Mm)

        trX = np.vstack(tr_X); trXr = np.vstack(tr_Xr51); trM = np.vstack(tr_M)
        try_ = (trM[:, 2] >= 1).astype(int)

        c_r51 = GradientBoostingClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42
        ).fit(trXr, try_)
        c1_pl = GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42
        ).fit(trX[:, :n_s1], try_)
        c2_pl = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42
        ).fit(trX, try_)

        for sid, Xf, Xr, Mm in zip(ho_sids, ho_X, ho_Xr51, ho_M):
            oof_sids.append(sid)
            oof_X.append(Xf); oof_Xr51.append(Xr); oof_M.append(Mm)
            oof_r51_p1.append(c_r51.predict_proba(Xr)[:, 1] if len(Xr) else np.zeros(0))
            oof_s1_plain.append(c1_pl.predict_proba(Xf[:, :n_s1])[:, 1] if len(Xf) else np.zeros(0))
            oof_s2_plain.append(c2_pl.predict_proba(Xf)[:, 1] if len(Xf) else np.zeros(0))

    print("\n=== STRICT NESTED 4-BUILDING LOBO (8 DEV SCENARIOS) ===", flush=True)
    fidx_r51 = dict(fidx)
    fidx_r51["spread0_el"] = fidx["spread0_all"]
    lobo_results = {}
    for name, p1l, p2l, fi_use, t1, t2, ddg, smax in [
        ("r051_raw25_0.88", oof_r51_p1, oof_r51_p1, fidx_r51, 0.88, 1.01, False, 0.40),
        ("r052_0.85_0.92_dual", oof_s1_plain, oof_s2_plain, fidx, 0.85, 0.92, True, 0.40),
        ("r052_0.86_0.93_dual", oof_s1_plain, oof_s2_plain, fidx, 0.86, 0.93, True, 0.40),
        ("r052_0.88_0.94_rawg", oof_s1_plain, oof_s2_plain, fidx, 0.88, 0.94, False, 0.40),
        ("r052_0.88_0.94_dual", oof_s1_plain, oof_s2_plain, fidx, 0.88, 0.94, True, 0.40),
        ("r052_0.90_0.95_dual", oof_s1_plain, oof_s2_plain, fidx, 0.90, 0.95, True, 0.40),
        ("r052_0.94_0.95_dual", oof_s1_plain, oof_s2_plain, fidx, 0.94, 0.95, True, 0.40),
        ("r052_0.975_0.98_dual", oof_s1_plain, oof_s2_plain, fidx, 0.975, 0.98, True, 0.40),
    ]:
        res = eval_2stage(oof_X, oof_M, p1l, p2l, fi_use, t1, t2, dual_den_guard=ddg, sp_max=smax, sids=oof_sids)
        lobo_results[name] = res
        p = res["pooled"]
        print(
            f"{name:24s}: TP={p['tp']:4d}/{p['uncredited_true_deps']:4d} ({100*p['recall']:5.2f}%, s2=+{p['stage2_tp']:2d}/fp{p['stage2_fp']}) "
            f"FP={p['fp']:2d} Prec={100*p['precision']:6.2f}% nbFP={p['near_band_fp']:2d}/{p['near_band_selected']:4d} ({100*p['near_band_fp_rate']:.3f}%)",
            flush=True,
        )

    print("\n--- Per-scenario breakdown (r052_0.88_0.94_dual vs r051_raw25_0.88) ---")
    for sid in oof_sids:
        a = lobo_results["r051_raw25_0.88"]["by_scenario"][sid]
        b = lobo_results["r052_0.88_0.94_dual"]["by_scenario"][sid]
        print(f"  {sid:30s}: R051 TP={a['tp']:3d}/{a['uncredited_true_deps']:3d} FP={a['fp']:2d} nbFP={a['near_band_fp']} | R052 TP={b['tp']:3d}/{b['uncredited_true_deps']:3d} FP={b['fp']:2d} nbFP={b['near_band_fp']}")

    if args.out_model:
        all_thX = np.vstack([it["th_X"] for it in items])
        all_thy = np.concatenate([it["th_y"] for it in items])
        if len(all_thy) > 55000:
            rng = np.random.RandomState(42)
            sub = rng.choice(len(all_thy), 55000, replace=False)
            all_thX, all_thy = all_thX[sub], all_thy[sub]
        th_final = GradientBoostingRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.08,
            min_samples_leaf=40, subsample=0.80, random_state=42,
        ).fit(all_thX, all_thy)
        all_Xf, all_M = [], []
        for it in items:
            Xf, _, Mm = build_event_matrices(it, th_final)
            all_Xf.append(Xf); all_M.append(Mm)
        X_all = np.vstack(all_Xf); M_all = np.vstack(all_M)
        y_all = (M_all[:, 2] >= 1).astype(int)
        c1_f = GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42
        ).fit(X_all[:, :n_s1], y_all)
        c2_f = GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42
        ).fit(X_all, y_all)

        m_th = export_gbdt_reg(th_final, [f"th_{i}" for i in range(15)])
        m_s1 = export_gbdt_clf(c1_f, STAGE1_FEATURES)
        m_s2 = export_gbdt_clf(c2_f, STAGE2_FEATURES)
        d_th = float(np.max(np.abs(th_final.predict(all_thX[:500]) - predict_exported(m_th, all_thX[:500], False))))
        d_s1 = float(np.max(np.abs(c1_f.predict_proba(X_all[:500, :n_s1])[:, 1] - predict_exported(m_s1, X_all[:500, :n_s1], True))))
        d_s2 = float(np.max(np.abs(c2_f.predict_proba(X_all[:500])[:, 1] - predict_exported(m_s2, X_all[:500], True))))
        b_th = base64.b64encode(zlib.compress(json.dumps(m_th, separators=(",", ":")).encode(), 9)).decode("ascii")
        b_s1 = base64.b64encode(zlib.compress(json.dumps(m_s1, separators=(",", ":")).encode(), 9)).decode("ascii")
        b_s2 = base64.b64encode(zlib.compress(json.dumps(m_s2, separators=(",", ":")).encode(), 9)).decode("ascii")
        Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_model).write_text(json.dumps({
            "thermal_denoiser": m_th, "stage1_2step": m_s1, "stage2_3step": m_s2,
            "thermal_zlib_b64": b_th, "stage1_zlib_b64": b_s1, "stage2_zlib_b64": b_s2,
            "max_diff_th": d_th, "max_diff_s1": d_s1, "max_diff_s2": d_s2,
        }, indent=2))
        print(f"Saved R052 plain 3-model stack -> {args.out_model} (b64={len(b_th)}+{len(b_s1)}+{len(b_s2)}, diffs={d_th:.2e}/{d_s1:.2e}/{d_s2:.2e})")

        if args.out_audit:
            Path(args.out_audit).write_text(json.dumps({
                "development_buildings": buildings,
                "scenarios": oof_sids,
                "thermal_denoiser_lobo": th_maes,
                "train_rows": int(len(y_all)),
                "train_positive_rows": int(y_all.sum()),
                "max_diff_th": d_th, "max_diff_s1": d_s1, "max_diff_s2": d_s2,
                "lobo": lobo_results,
            }, indent=2))
            print(f"Saved audit -> {args.out_audit}")


if __name__ == "__main__":
    main()

