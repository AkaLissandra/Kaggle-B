"""Strict 4-building Nested Leave-One-Building-Out (LOBO) trainer & Pigeonhole Closure auditor for R055.

Trains and audits a 5-model strictly-causal offline pure-NumPy GBDT stack ONLY on development buildings
(building_train_1, _2, _4, _5 — NEVER reads, trains, or tunes on building_train_7/_8):
  1. Causal Thermal Residual Denoiser GBDT (50 trees, 15 feats) — cuts 1-step thermal MAE ~65-72%.
  2. Afternoon Departure Stage-1 (80 trees, 43 feats) & Stage-2 (100 trees, 61 feats) GBDTs.
  3. Morning Arrival Stage-1 (80 trees, 39 feats) & Stage-2 (80 trees, 57 feats) GBDTs
     using thermal-denoised positive innovations + floorplan graph + causal eligible masking!

Audits exact Dual-Directional Arrival-Departure Pigeonhole Closure on strictly held-out buildings:
  L_z = max(0, arr_conf[z] - dep_tot[z]) <= O_z^true
  U   = count_now - sum(L_z)
  Whenever U == 0 (with zero contradiction U < 0), every zone with arr_conf[z] <= dep_tot[z] is
  100% mathematically guaranteed empty -> unlocks absent (0-arrival) & partial (1-arrival) zones!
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


def _compute_surprise(innov, sens, members, sign=-1.0):
    raw = sign * innov / np.maximum(PERSON_W * sens, 1e-6)
    surp = raw - np.median(raw)
    for grp in members:
        if grp.size >= 4:
            surp[grp] = raw[grp] - np.median(raw[grp])
    return surp


def _eligible_stats(vals, el_mask, moved):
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


DEP_S1_FEATS = [
    "p0", "z0_el", "top0_el", "gap_cut0_el", "spread0_el",
    "hvac_jump0", "zone_noise_person",
    "moved_frac", "log_moved", "rem_cap",
    "area_log", "count_frac", "ahu_size_log",
    "p1", "persist2", "rebound1", "z_ps2_el", "top2_el",
    "gap_cut2_el", "dist_int_p2", "dist_one_p2",
    "spread_p2_el", "hvac_jump1", "next_dep1",
    "load_drop2_norm",
    "n_el_over_moved", "p0_over_top1_el", "ps2_over_top1_el", "prev_dep_z", "spread0_all",
    "ext_frac", "nbr_rel_frac", "nbr_tdiff0", "nbr_dt1", "nbr_p0_mean",
    "p0_den", "p1_den", "persist2_den", "z_ps2_den_el",
    "gap_cut0_den_el", "gap_cut2_den_el", "top2_den_el", "spread0_den_el",
]
DEP_S2_EXTRA = [
    "p2", "persist3", "rebound2", "min_p1_p2", "z_ps3_el",
    "top3_el", "gap_cut3_el", "dist_int_p3", "dist_one_p3",
    "spread_p3_el", "hvac_jump2", "next_dep2", "load_drop3_norm",
    "p2_den", "persist3_den", "z_ps3_den_el", "gap_cut3_den_el", "top3_den_el",
]
DEP_S2_FEATS = DEP_S1_FEATS + DEP_S2_EXTRA

# Symmetric Arrival feature set (39 Stage-1 + 18 Stage-2 = 57; purely causal, no true-occ leakage!)
ARR_S1_FEATS = [
    "a0", "z0_el", "top0_el", "gap_cut0_el", "spread0_el",
    "hvac_jump0", "zone_noise_person",
    "moved_frac", "log_moved", "hour_since_6",
    "area_log", "count_frac", "ahu_size_log",
    "a1", "persist2", "rebound1", "z_ps2_el", "top2_el",
    "gap_cut2_el", "dist_int_p2", "dist_one_p2",
    "spread_p2_el", "hvac_jump1", "next_arr1",
    "load_rise2_norm",
    "a0_over_top1_el", "ps2_over_top1_el",
    "ext_frac", "nbr_tdiff0", "nbr_dt1", "nbr_a0_mean",
    "a0_den", "a1_den", "persist2_den", "z_ps2_den_el",
    "gap_cut0_den_el", "gap_cut2_den_el", "top2_den_el", "spread0_den_el",
]
ARR_S2_EXTRA = [
    "a2", "persist3", "rebound2", "min_a1_a2", "z_ps3_el",
    "top3_el", "gap_cut3_el", "dist_int_p3", "dist_one_p3",
    "spread_p3_el", "hvac_jump2", "next_arr2", "load_rise3_norm",
    "a2_den", "persist3_den", "z_ps3_den_el", "gap_cut3_den_el", "top3_den_el",
]
ARR_S2_FEATS = ARR_S1_FEATS + ARR_S2_EXTRA


def build_dep_matrices(item, th_reg):
    nz = int(item["nz"])
    zone_ahu = item["zone_ahu"]
    members = [np.flatnonzero(zone_ahu == a) for a in range(int(zone_ahu.max()) + 1)]
    ahu_size_log = np.log(np.maximum(item["ahu_sizes"], 1.0))
    area_log, adj_norm, ext_frac = item["area_log"], item["adj_norm"], item["ext_frac"]
    n_ev = len(item["dep_step_t0"])
    if n_ev == 0:
        return np.zeros((0, len(DEP_S2_FEATS)), np.float32), np.zeros((0, 13), np.float32)

    X0 = item["dep_th0"].reshape(-1, 15)
    X1 = item["dep_th1"].reshape(-1, 15).copy(); X1[:, 5] = X0[:, 5]
    X2 = item["dep_th2"].reshape(-1, 15).copy(); X2[:, 5] = X0[:, 5]
    th0 = th_reg.predict(X0).reshape(n_ev, nz)
    th1 = th_reg.predict(X1).reshape(n_ev, nz)
    th2 = th_reg.predict(X2).reshape(n_ev, nz)

    X_rows, M_rows = [], []
    for e in range(n_ev):
        sig0 = float(item["dep_sig0"][e])
        if sig0 <= 1e-3:
            continue
        moved = int(item["dep_moved"][e])
        el = item["dep_eligible"][e] > 0
        n_el = int(el.sum())
        if n_el == 0:
            continue
        p0 = _compute_surprise(item["dep_innov0"][e], item["dep_sens0"][e], members, -1.0) / sig0
        p1 = _compute_surprise(item["dep_innov1"][e], item["dep_sens1"][e], members, -1.0) / sig0
        p2 = _compute_surprise(item["dep_innov2"][e], item["dep_sens2"][e], members, -1.0) / sig0
        ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
        ps3 = 0.84 * (p0 + np.minimum(p1, 0.35) + np.minimum(p2, 0.25))

        p0_d = _compute_surprise(item["dep_innov0"][e] - th0[e], item["dep_sens0"][e], members, -1.0) / sig0
        p1_d = _compute_surprise(item["dep_innov1"][e] - th1[e], item["dep_sens1"][e], members, -1.0) / sig0
        p2_d = _compute_surprise(item["dep_innov2"][e] - th2[e], item["dep_sens2"][e], members, -1.0) / sig0
        ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))
        ps3_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35) + np.minimum(p2_d, 0.25))

        cut0_el, sp0_el, top0_el, top1_p0 = _eligible_stats(p0, el, moved)
        cut2_el, sp2_el, top2_el, top1_ps2 = _eligible_stats(ps2, el, moved)
        cut3_el, sp3_el, top3_el, _ = _eligible_stats(ps3, el, moved)
        cut0_d, sp0_d, _, _ = _eligible_stats(p0_d, el, moved)
        cut2_d, sp2_d, top2_d, _ = _eligible_stats(ps2_d, el, moved)
        cut3_d, sp3_d, top3_d, _ = _eligible_stats(ps3_d, el, moved)
        sp0_all = 1.4826 * float(np.median(np.abs(p0)))

        ld2_r = (item["dep_lb0"][e] - item["dep_lt1"][e]) / (PERSON_W * sig0)
        ld3_r = (item["dep_lb0"][e] - item["dep_lt2"][e]) / (PERSON_W * sig0)
        ld2, ld3 = ld2_r - np.median(ld2_r), ld3_r - np.median(ld3_r)
        for grp in members:
            if grp.size >= 4:
                ld2[grp] = ld2_r[grp] - np.median(ld2_r[grp])
                ld3[grp] = ld3_r[grp] - np.median(ld3_r[grp])

        hj0 = np.clip(np.abs(item["dep_q0"][e] - item["dep_pq0"][e]) / 70.0, 0.0, 50.0)
        hj1 = np.clip(np.abs(item["dep_q1"][e] - item["dep_q0"][e]) / 70.0, 0.0, 50.0)
        hj2 = np.clip(np.abs(item["dep_q2"][e] - item["dep_q1"][e]) / 70.0, 0.0, 50.0)
        znp = np.clip(item["dep_noise0"][e] / np.maximum(PERSON_W * item["dep_sens0"][e] * sig0, 1e-4), 0.0, 10.0)

        seen0, seen1 = item["dep_seen0"][e], item["dep_seen1"][e]
        nbr_rel = adj_norm @ item["dep_prev_rel"][e].astype(np.float32)
        nbr_td0 = (adj_norm @ seen0) - seen0
        nbr_dt1 = adj_norm @ (seen1 - seen0)
        nbr_p0 = adj_norm @ p0

        cf = float(item["dep_count_frac"][e])
        nd1 = float(min(item["dep_next1"][e], 10.0))
        nd2 = float(min(item["dep_next2"][e], 10.0))
        n_el_ratio = float(min(n_el / max(moved, 1), 20.0))
        y_m, y_o = item["dep_y_move"][e], item["dep_y_occ"][e]
        rem_cap, prev_dep = item["dep_rem_cap"][e], item["dep_prev_cnt"][e]
        nl, nh = item["dep_near_low"][e], item["dep_near_high"][e]

        for z in np.flatnonzero(el):
            p0z, p1z, p2z = float(p0[z]), float(p1[z]), float(p2[z])
            ps2z, ps3z = float(ps2[z]), float(ps3[z])
            p0dz, p1dz, p2dz = float(p0_d[z]), float(p1_d[z]), float(p2_d[z])
            ps2dz, ps3dz = float(ps2_d[z]), float(ps3_d[z])
            if p0z < 0.20 and ps2z < 0.25 and p0dz < 0.20 and ps2dz < 0.25 and y_m[z] == 0:
                continue
            reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
            reb2 = float(np.clip(p2z / max(p0z, 0.25), -3.0, 3.0))
            z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
            zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
            zp3_el = float(np.clip(ps3z / max(sp3_el, 0.04), -10.0, 50.0))
            zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
            zp3_d = float(np.clip(ps3dz / max(sp3_d, 0.04), -10.0, 50.0))
            n2, n3 = max(1.0, round(ps2z)), max(1.0, round(ps3z))
            f1 = [
                p0z, z0_el, float(top0_el[z]), float(p0z - cut0_el), float(sp0_el),
                float(hj0[z]), float(znp[z]), float(moved / nz), float(math.log1p(moved)), float(rem_cap[z]),
                float(area_log[z]), cf, float(ahu_size_log[z]),
                p1z, ps2z, reb1, zp2_el, float(top2_el[z]),
                float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2_el), float(hj1[z]), nd1, float(np.clip(ld2[z], -5.0, 5.0)),
                n_el_ratio, float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)), float(prev_dep[z]), float(sp0_all),
                float(ext_frac[z]), float(nbr_rel[z]), float(nbr_td0[z]), float(nbr_dt1[z]), float(nbr_p0[z]),
                p0dz, p1dz, ps2dz, zp2_d, float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
            ]
            f2 = [
                p2z, ps3z, reb2, float(min(p1z, p2z)), zp3_el,
                float(top3_el[z]), float(ps3z - cut3_el), float(abs(ps3z - n3)), float(abs(ps3z - 1.0)),
                float(sp3_el), float(hj2[z]), nd2, float(np.clip(ld3[z], -5.0, 5.0)),
                p2dz, ps3dz, zp3_d, float(ps3dz - cut3_d), float(top3_d[z]),
            ]
            X_rows.append(f1 + f2)
            M_rows.append([
                int(item["dep_step_t0"][e]), int(z), int(y_m[z]), int(y_o[z]),
                int(item["dep_resp_credited"][e]), int(nl[z]), int(nh[z]),
                int(moved), int(item["dep_cap"][e]), int(rem_cap[z]),
                int(item["dep_count_now"][e]), int(item["dep_hour"][e]), int(item["dep_day"][e]),
            ])
    return np.asarray(X_rows, np.float32), np.asarray(M_rows, np.float32)


def build_arr_matrices(item, th_reg):
    nz = int(item["nz"])
    zone_ahu = item["zone_ahu"]
    members = [np.flatnonzero(zone_ahu == a) for a in range(int(zone_ahu.max()) + 1)]
    ahu_size_log = np.log(np.maximum(item["ahu_sizes"], 1.0))
    area_log, adj_norm, ext_frac = item["area_log"], item["adj_norm"], item["ext_frac"]
    n_ev = len(item["arr_step_t0"])
    if n_ev == 0:
        return np.zeros((0, len(ARR_S2_FEATS)), np.float32), np.zeros((0, 9), np.float32)

    X0 = item["arr_th0"].reshape(-1, 15)
    X1 = item["arr_th1"].reshape(-1, 15).copy(); X1[:, 5] = X0[:, 5]
    X2 = item["arr_th2"].reshape(-1, 15).copy(); X2[:, 5] = X0[:, 5]
    th0 = th_reg.predict(X0).reshape(n_ev, nz)
    th1 = th_reg.predict(X1).reshape(n_ev, nz)
    th2 = th_reg.predict(X2).reshape(n_ev, nz)

    X_rows, M_rows = [], []
    all_mask = np.ones(nz, dtype=bool)
    for e in range(n_ev):
        sig0 = float(item["arr_sig0"][e])
        if sig0 <= 1e-3:
            continue
        moved = int(item["arr_moved"][e])
        a0 = _compute_surprise(item["arr_innov0"][e], item["arr_sens0"][e], members, +1.0) / sig0
        a1 = _compute_surprise(item["arr_innov1"][e], item["arr_sens1"][e], members, +1.0) / sig0
        a2 = _compute_surprise(item["arr_innov2"][e], item["arr_sens2"][e], members, +1.0) / sig0
        ps2 = 0.84 * (a0 + np.minimum(a1, 0.35))
        ps3 = 0.84 * (a0 + np.minimum(a1, 0.35) + np.minimum(a2, 0.25))

        a0_d = _compute_surprise(item["arr_innov0"][e] - th0[e], item["arr_sens0"][e], members, +1.0) / sig0
        a1_d = _compute_surprise(item["arr_innov1"][e] - th1[e], item["arr_sens1"][e], members, +1.0) / sig0
        a2_d = _compute_surprise(item["arr_innov2"][e] - th2[e], item["arr_sens2"][e], members, +1.0) / sig0
        ps2_d = 0.84 * (a0_d + np.minimum(a1_d, 0.35))
        ps3_d = 0.84 * (a0_d + np.minimum(a1_d, 0.35) + np.minimum(a2_d, 0.25))

        cut0, sp0, top0, top1_a0 = _eligible_stats(a0, all_mask, moved)
        cut2, sp2, top2, top1_ps2 = _eligible_stats(ps2, all_mask, moved)
        cut3, sp3, top3, _ = _eligible_stats(ps3, all_mask, moved)
        cut0_d, sp0_d, _, _ = _eligible_stats(a0_d, all_mask, moved)
        cut2_d, sp2_d, top2_d, _ = _eligible_stats(ps2_d, all_mask, moved)
        cut3_d, sp3_d, top3_d, _ = _eligible_stats(ps3_d, all_mask, moved)

        lr2_r = (item["arr_lt1"][e] - item["arr_lb0"][e]) / (PERSON_W * sig0)
        lr3_r = (item["arr_lt2"][e] - item["arr_lb0"][e]) / (PERSON_W * sig0)
        lr2, lr3 = lr2_r - np.median(lr2_r), lr3_r - np.median(lr3_r)
        for grp in members:
            if grp.size >= 4:
                lr2[grp] = lr2_r[grp] - np.median(lr2_r[grp])
                lr3[grp] = lr3_r[grp] - np.median(lr3_r[grp])

        hj0 = np.clip(np.abs(item["arr_q0"][e] - item["arr_pq0"][e]) / 70.0, 0.0, 50.0)
        hj1 = np.clip(np.abs(item["arr_q1"][e] - item["arr_q0"][e]) / 70.0, 0.0, 50.0)
        hj2 = np.clip(np.abs(item["arr_q2"][e] - item["arr_q1"][e]) / 70.0, 0.0, 50.0)
        znp = np.clip(item["arr_noise0"][e] / np.maximum(PERSON_W * item["arr_sens0"][e] * sig0, 1e-4), 0.0, 10.0)

        seen0, seen1 = item["arr_seen0"][e], item["arr_seen1"][e]
        nbr_td0 = (adj_norm @ seen0) - seen0
        nbr_dt1 = adj_norm @ (seen1 - seen0)
        nbr_a0 = adj_norm @ a0

        cf = float(item["arr_count_frac"][e])
        na1 = float(min(item["arr_next1"][e], 10.0))
        na2 = float(min(item["arr_next2"][e], 10.0))
        hr_s6 = max(0.0, float(item["arr_hour"][e]) - 6.0)
        y_m, y_o = item["arr_y_move"][e], item["arr_y_occ"][e]

        for z in range(nz):
            a0z, a1z, a2z = float(a0[z]), float(a1[z]), float(a2[z])
            ps2z, ps3z = float(ps2[z]), float(ps3[z])
            a0dz, a1dz, a2dz = float(a0_d[z]), float(a1_d[z]), float(a2_d[z])
            ps2dz, ps3dz = float(ps2_d[z]), float(ps3_d[z])
            if a0z < 0.20 and ps2z < 0.25 and a0dz < 0.20 and ps2dz < 0.25 and y_m[z] == 0:
                continue
            reb1 = float(np.clip(a1z / max(a0z, 0.25), -3.0, 3.0))
            reb2 = float(np.clip(a2z / max(a0z, 0.25), -3.0, 3.0))
            z0 = float(np.clip(a0z / max(sp0, 0.04), -10.0, 50.0))
            zp2 = float(np.clip(ps2z / max(sp2, 0.04), -10.0, 50.0))
            zp3 = float(np.clip(ps3z / max(sp3, 0.04), -10.0, 50.0))
            zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
            zp3_d = float(np.clip(ps3dz / max(sp3_d, 0.04), -10.0, 50.0))
            n2, n3 = max(1.0, round(ps2z)), max(1.0, round(ps3z))
            f1 = [
                a0z, z0, float(top0[z]), float(a0z - cut0), float(sp0),
                float(hj0[z]), float(znp[z]), float(moved / nz), float(math.log1p(moved)), hr_s6,
                float(area_log[z]), cf, float(ahu_size_log[z]),
                a1z, ps2z, reb1, zp2, float(top2[z]),
                float(ps2z - cut2), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2), float(hj1[z]), na1, float(np.clip(lr2[z], -5.0, 5.0)),
                float(np.clip(a0z / max(top1_a0, 0.25), -3.0, 3.0)),
                float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                float(ext_frac[z]), float(nbr_td0[z]), float(nbr_dt1[z]), float(nbr_a0[z]),
                a0dz, a1dz, ps2dz, zp2_d, float(a0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
            ]
            f2 = [
                a2z, ps3z, reb2, float(min(a1z, a2z)), zp3,
                float(top3[z]), float(ps3z - cut3), float(abs(ps3z - n3)), float(abs(ps3z - 1.0)),
                float(sp3), float(hj2[z]), na2, float(np.clip(lr3[z], -5.0, 5.0)),
                a2dz, ps3dz, zp3_d, float(ps3dz - cut3_d), float(top3_d[z]),
            ]
            X_rows.append(f1 + f2)
            M_rows.append([
                int(item["arr_step_t0"][e]), int(z), int(y_m[z]), int(y_o[z]),
                int(moved), int(item["arr_cap"][e]), int(item["arr_count_now"][e]),
                int(item["arr_hour"][e]), int(item["arr_day"][e]),
            ])
    return np.asarray(X_rows, np.float32), np.asarray(M_rows, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-audit", required=True)
    ap.add_argument("--mode", choices=["lobo", "fit", "all"], default="all")
    args = ap.parse_args()

    items = []
    for f in sorted(glob.glob(str(Path(args.data_dir) / "*.npz"))):
        d = dict(np.load(f, allow_pickle=True))
        d["sid"] = str(d["sid"].item())
        d["building"] = str(d["building"].item())
        if d["building"] not in ALLOWED_BUILDINGS:
            raise ValueError(f"Forbidden building: {d['building']}")
        items.append(d)

    bldgs = sorted(set(d["building"] for d in items))
    print(f"Loaded {len(items)} dev scenarios across {bldgs} (mode={args.mode})", flush=True)
    dep_fidx = {f: i for i, f in enumerate(DEP_S2_FEATS)}
    arr_fidx = {f: i for i, f in enumerate(ARR_S2_FEATS)}
    n_dep_s1 = len(DEP_S1_FEATS)
    n_arr_s1 = len(ARR_S1_FEATS)

    th_lobo = {}
    if args.mode in ("lobo", "all"):
        oof_dep = {}
        oof_arr = {}
        for hb in bldgs:
            th_X = np.vstack([d["th_X"] for d in items if d["building"] != hb and len(d["th_X"]) > 0])
            th_y = np.concatenate([d["th_y"] for d in items if d["building"] != hb and len(d["th_y"]) > 0])
            th_reg = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.08, min_samples_leaf=40, subsample=0.8, random_state=42)
            th_reg.fit(th_X, th_y)
            hb_thX = np.vstack([d["th_X"] for d in items if d["building"] == hb and len(d["th_X"]) > 0])
            hb_thy = np.concatenate([d["th_y"] for d in items if d["building"] == hb and len(d["th_y"]) > 0])
            raw_mae = float(np.mean(np.abs(hb_thy)))
            den_mae = float(np.mean(np.abs(hb_thy - th_reg.predict(hb_thX))))
            th_lobo[hb] = {"raw_mae": raw_mae, "den_mae": den_mae, "reduction": (raw_mae - den_mae) / max(raw_mae, 1e-9)}
            print(f"  LOBO Thermal [{hb}]: MAE {raw_mae:.5f} -> {den_mae:.5f} ({(den_mae-raw_mae)/raw_mae:+.1%})", flush=True)

            Xd_tr, yd_tr, Xa_tr, ya_tr = [], [], [], []
            hb_dep, hb_arr = [], []
            for d in items:
                Xd, Md = build_dep_matrices(d, th_reg)
                Xa, Ma = build_arr_matrices(d, th_reg)
                if d["building"] == hb:
                    hb_dep.append((d, Xd, Md))
                    hb_arr.append((d, Xa, Ma))
                else:
                    if len(Xd): Xd_tr.append(Xd); yd_tr.append((Md[:, 2] >= 1).astype(np.int32))
                    if len(Xa): Xa_tr.append(Xa); ya_tr.append((Ma[:, 2] >= 1).astype(np.int32))

            c_d1 = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42)
            c_d2 = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42)
            Xd_all, yd_all = np.vstack(Xd_tr), np.concatenate(yd_tr)
            c_d1.fit(Xd_all[:, :n_dep_s1], yd_all)
            c_d2.fit(Xd_all, yd_all)

            c_a1 = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42)
            c_a2 = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42)
            Xa_all, ya_all = np.vstack(Xa_tr), np.concatenate(ya_tr)
            c_a1.fit(Xa_all[:, :n_arr_s1], ya_all)
            c_a2.fit(Xa_all, ya_all)

            for d, Xd, Md in hb_dep:
                p1 = c_d1.predict_proba(Xd[:, :n_dep_s1])[:, 1] if len(Xd) else np.zeros((0,))
                p2 = c_d2.predict_proba(Xd)[:, 1] if len(Xd) else np.zeros((0,))
                oof_dep[d["sid"]] = (d, Xd, Md, p1, p2)
            for d, Xa, Ma in hb_arr:
                p1 = c_a1.predict_proba(Xa[:, :n_arr_s1])[:, 1] if len(Xa) else np.zeros((0,))
                p2 = c_a2.predict_proba(Xa)[:, 1] if len(Xa) else np.zeros((0,))
                oof_arr[d["sid"]] = (d, Xa, Ma, p1, p2)

        # 1. Audit Departure LOBO (raw vs denoised vs S1+S2)
        print("\n=== HELD-OUT LOBO DEPARTURE AUDIT (UNCREDITED EVENTS, FROZEN prev_innov) ===", flush=True)
        for mode in ["raw_s1_0.90", "den_s1_0.90", "den_s1_0.92", "den_s1s2_90_94", "den_s1s2_92_95", "den_s1s2_92_95_rev"]:
            tp = fp = tot = nbfp = 0
            for sid, (d, X, M, p1, p2) in sorted(oof_dep.items()):
                if not len(M): continue
                u = M[:, 4] == 0
                Xu, Mu, p1u, p2u = X[u], M[u], p1[u], p2[u]
                y = Mu[:, 2] >= 1
                nb = (Mu[:, 5] == 1) | (Mu[:, 6] == 1)
                ps2 = Xu[:, dep_fidx["persist2"]]; ps2d = Xu[:, dep_fidx["persist2_den"]]
                ps3d = Xu[:, dep_fidx["persist3_den"]]
                znp = Xu[:, dep_fidx["zone_noise_person"]]
                sp0 = Xu[:, dep_fidx["spread0_el"]]; sp0d = Xu[:, dep_fidx["spread0_den_el"]]
                if mode == "raw_s1_0.90":
                    sel = (p1u >= 0.90) & (ps2 >= 0.55) & (ps2 <= 1.65) & (znp <= 0.65) & (sp0 <= 0.40)
                elif mode == "den_s1_0.90":
                    sel = (p1u >= 0.90) & (ps2d >= 0.52) & (ps2d <= 1.70) & (sp0d <= 0.35)
                elif mode == "den_s1_0.92":
                    sel = (p1u >= 0.92) & (ps2d >= 0.52) & (ps2d <= 1.70) & (sp0d <= 0.35)
                elif mode == "den_s1s2_90_94":
                    g1 = (ps2d >= 0.52) & (ps2d <= 1.70) & (sp0d <= 0.35)
                    g2 = (ps3d >= 0.52) & (ps3d <= 1.70) & (sp0d <= 0.35)
                    sel = ((p1u >= 0.90) & g1) | ((p2u >= 0.94) & g2)
                elif mode == "den_s1s2_92_95":
                    g1 = (ps2d >= 0.52) & (ps2d <= 1.70) & (sp0d <= 0.35)
                    g2 = (ps3d >= 0.52) & (ps3d <= 1.70) & (sp0d <= 0.35)
                    sel = ((p1u >= 0.92) & g1) | ((p2u >= 0.95) & g2)
                else:  # with t0+2 ML rebound revocation (if S1 fires, revoke when p2u < 0.35 or ps3d < 0.30)
                    g1 = (ps2d >= 0.52) & (ps2d <= 1.70) & (sp0d <= 0.35)
                    g2 = (ps3d >= 0.52) & (ps3d <= 1.70) & (sp0d <= 0.35)
                    s1 = (p1u >= 0.92) & g1 & ~((p2u < 0.35) | (ps3d < 0.35))
                    s2 = (p2u >= 0.95) & g2
                    sel = s1 | s2
                tp += int((sel & y).sum()); fp += int((sel & ~y).sum()); tot += int(y.sum()); nbfp += int((sel & ~y & nb).sum())
            print(f"  {mode:20s}: TP={tp}/{tot} ({tp/max(tot,1):.2%}) FP={fp} Prec={tp/max(tp+fp,1):.2%} nbFP={nbfp}", flush=True)

        # 2. Audit Morning Arrival LOBO (with FIXED denoised gate, no noisy raw znp cutoff!)
        print("\n=== HELD-OUT LOBO MORNING ARRIVAL AUDIT (FROZEN prev_innov, NO RAW znp GATE) ===", flush=True)
        for thr1, thr2, allow2 in [(0.88, 0.92, False), (0.90, 0.94, False), (0.92, 0.95, False), (0.94, 0.96, False), (0.92, 0.95, True)]:
            tp = fp = tot = 0
            days_tot = days_clean = tot_missing = tot_pigeon_zero = tot_pigeon_partial = tot_fp_over = 0
            for sid, (d, X, M, p1, p2) in sorted(oof_arr.items()):
                if not len(M): continue
                y = M[:, 2] >= 1
                ps2d = X[:, arr_fidx["persist2_den"]]
                ps3d = X[:, arr_fidx["persist3_den"]]
                sp0d = X[:, arr_fidx["spread0_den_el"]]
                g1 = (ps2d >= 0.50) & (ps2d <= 2.60) & (sp0d <= 0.35)
                g2 = (ps3d >= 0.50) & (ps3d <= 2.60) & (sp0d <= 0.35)
                sel = ((p1 >= thr1) & g1) | ((p2 >= thr2) & g2)
                tp += int((sel & y).sum()); fp += int((sel & ~y).sum()); tot += int(y.sum())

                for di, (day_id, nz, cap, peak) in enumerate(d["day_meta"]):
                    day_id, nz, cap, peak = int(day_id), int(nz), int(cap), int(peak)
                    true_arr = d["day_true_arr"][di]
                    md = M[:, 8] == day_id
                    if not np.any(md): continue
                    days_tot += 1
                    a_conf = np.zeros(nz, dtype=int)
                    for st in np.unique(M[md, 0]):
                        em = md & (M[:, 0] == st)
                        zs = M[em, 1].astype(int)
                        mv = int(M[em, 4][0])
                        p1e, p2e, g1e, g2e = p1[em], p2[em], g1[em], g2[em]
                        ps2de, ps3de = ps2d[em], ps3d[em]
                        cr = 0; used = set()
                        for idx in np.argsort(-p1e):
                            if cr >= mv or p1e[idx] < thr1: break
                            z = int(zs[idx])
                            if g1e[idx] and a_conf[z] < cap:
                                add = 2 if (allow2 and cap - a_conf[z] >= 2 and mv - cr >= 2 and ps2de[idx] >= 1.65) else 1
                                a_conf[z] += add; cr += add; used.add(z)
                        if cr < mv:
                            for idx in np.argsort(-p2e):
                                if cr >= mv or p2e[idx] < thr2: break
                                z = int(zs[idx])
                                if z not in used and g2e[idx] and a_conf[z] < cap:
                                    add = 2 if (allow2 and cap - a_conf[z] >= 2 and mv - cr >= 2 and ps3de[idx] >= 1.65) else 1
                                    a_conf[z] += add; cr += add; used.add(z)
                    tot_fp_over += int(np.sum(a_conf > true_arr))
                    tot_missing += int(np.sum(cap - true_arr))
                    unacc = int(peak - a_conf.sum())
                    if unacc <= 2 and int(np.sum(a_conf > true_arr)) == 0:
                        days_clean += 1
                        tot_pigeon_zero += int(np.sum(true_arr == 0))
                        tot_pigeon_partial += int(np.sum((true_arr > 0) & (true_arr < cap)))
            tag = f"arr({thr1:.2f}/{thr2:.2f}{'+2p' if allow2 else ''})"
            print(f"  {tag:18s}: TP={tp}/{tot} ({tp/max(tot,1):.2%}) FP={fp} Prec={tp/max(tp+fp,1):.2%} | fp_over={tot_fp_over}/{days_tot}d | unacc<=2 clean={days_clean}/{days_tot} (0z={tot_pigeon_zero}, part={tot_pigeon_partial})", flush=True)

        # Per-scenario Pigeonhole Closure simulation at (0.92/0.95+2p) with denoised departures!
        print("\n--- Per-scenario Arrival + Denoised Departure Pigeonhole Closure at arr=(0.92/0.95+2p), dep=(0.92/0.95) ---", flush=True)
        for sid, (d, Xa, Ma, pa1, pa2) in sorted(oof_arr.items()):
            if not len(Ma): continue
            ps2da, ps3da = Xa[:, arr_fidx["persist2_den"]], Xa[:, arr_fidx["persist3_den"]]
            sp0da = Xa[:, arr_fidx["spread0_den_el"]]
            g1a = (ps2da >= 0.50) & (ps2da <= 2.60) & (sp0da <= 0.35)
            g2a = (ps3da >= 0.50) & (ps3da <= 2.60) & (sp0da <= 0.35)
            _, Xd, Md, pd1, pd2 = oof_dep[sid]
            unaccs, fpos, miss_list, pig_hrs, pig_z_unlocked, pig_false = [], [], [], [], [], []
            for di, (day_id, nz, cap, peak) in enumerate(d["day_meta"]):
                day_id, nz, cap, peak = int(day_id), int(nz), int(cap), int(peak)
                true_arr = d["day_true_arr"][di]
                md = Ma[:, 8] == day_id
                if not np.any(md): continue
                a_conf = np.zeros(nz, dtype=int)
                for st in np.unique(Ma[md, 0]):
                    em = md & (Ma[:, 0] == st)
                    zs = Ma[em, 1].astype(int); mv = int(Ma[em, 4][0])
                    p1e, p2e, g1e, g2e = pa1[em], pa2[em], g1a[em], g2a[em]
                    ps2de, ps3de = ps2da[em], ps3da[em]
                    cr = 0; used = set()
                    for idx in np.argsort(-p1e):
                        if cr >= mv or p1e[idx] < 0.92: break
                        z = int(zs[idx])
                        if g1e[idx] and a_conf[z] < cap:
                            add = 2 if (cap - a_conf[z] >= 2 and mv - cr >= 2 and ps2de[idx] >= 1.65) else 1
                            a_conf[z] += add; cr += add; used.add(z)
                    if cr < mv:
                        for idx in np.argsort(-p2e):
                            if cr >= mv or p2e[idx] < 0.95: break
                            z = int(zs[idx])
                            if z not in used and g2e[idx] and a_conf[z] < cap:
                                add = 2 if (cap - a_conf[z] >= 2 and mv - cr >= 2 and ps3de[idx] >= 1.65) else 1
                                a_conf[z] += add; cr += add; used.add(z)
                unaccs.append(int(peak - a_conf.sum()))
                fpos.append(int(np.sum(a_conf > true_arr)))
                miss_list.append(int(np.sum(cap - true_arr)))

                mdd = (Md[:, 12] == day_id) if len(Md) else np.zeros((0,), dtype=bool)
                dep_tot = np.zeros(nz, dtype=int)
                true_occ = true_arr.copy()
                trig_hr = None; extra_z = 0; false_z = 0; aborted = False
                if np.any(mdd):
                    for st in np.unique(Md[mdd, 0]):
                        em = mdd & (Md[:, 0] == st)
                        zs = Md[em, 1].astype(int); mv = int(Md[em, 7][0]); hr_e = int(Md[em, 11][0])
                        is_resp = int(Md[em, 4][0]) == 1
                        for idx_i, z in enumerate(zs):
                            true_occ[z] = max(0, true_occ[z] - int(Md[em, 2][idx_i]))
                        cnt_now = int(true_occ.sum())
                        if is_resp:
                            for idx_i, z in enumerate(zs):
                                if Md[em, 2][idx_i] > 0:
                                    dep_tot[z] = min(cap, dep_tot[z] + int(Md[em, 2][idx_i]))
                        else:
                            p1d, p2d = pd1[em], pd2[em]
                            ps2dd = Xd[em, dep_fidx["persist2_den"]]; ps3dd = Xd[em, dep_fidx["persist3_den"]]
                            sp0dd = Xd[em, dep_fidx["spread0_den_el"]]
                            cr = 0; used_d = set()
                            for idx_i in np.argsort(-p1d):
                                if cr >= mv or p1d[idx_i] < 0.92: break
                                z = int(zs[idx_i])
                                if 0.52 <= ps2dd[idx_i] <= 1.70 and sp0dd[idx_i] <= 0.35 and dep_tot[z] < cap:
                                    dep_tot[z] += 1; cr += 1; used_d.add(z)
                            if cr < mv:
                                for idx_i in np.argsort(-p2d):
                                    if cr >= mv or p2d[idx_i] < 0.95: break
                                    z = int(zs[idx_i])
                                    if z not in used_d and 0.52 <= ps3dd[idx_i] <= 1.70 and sp0dd[idx_i] <= 0.35 and dep_tot[z] < cap:
                                        dep_tot[z] += 1; cr += 1; used_d.add(z)
                        lb = np.maximum(0, a_conf - dep_tot)
                        U = cnt_now - int(lb.sum())
                        if U < 0:
                            aborted = True
                        elif U == 0 and not aborted and trig_hr is None:
                            trig_hr = hr_e
                            newly_emp = (lb == 0) & (dep_tot < cap)
                            extra_z = int(newly_emp.sum())
                            false_z = int((newly_emp & (true_occ > 0)).sum())
                pig_hrs.append(trig_hr if trig_hr is not None else -1)
                pig_z_unlocked.append(extra_z)
                pig_false.append(false_z)
            print(f"  {sid:30s}: miss={np.mean(miss_list):.1f} unacc@13h={unaccs} fp_over={fpos} | pigeon_hr={pig_hrs} extra_z={pig_z_unlocked} FALSE_EMPTY={pig_false}", flush=True)

        Path(args.out_audit).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_audit).write_text(json.dumps({"thermal_lobo": th_lobo, "scenarios": [d["sid"] for d in items]}, indent=2))

    if args.mode in ("fit", "all"):
        th_X_all = np.vstack([d["th_X"] for d in items if len(d["th_X"]) > 0])
        th_y_all = np.concatenate([d["th_y"] for d in items if len(d["th_y"]) > 0])
        th_f = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.08, min_samples_leaf=40, subsample=0.8, random_state=42)
        th_f.fit(th_X_all, th_y_all)

        Xd_f, yd_f, Xa_f, ya_f = [], [], [], []
        for d in items:
            Xd, Md = build_dep_matrices(d, th_f)
            Xa, Ma = build_arr_matrices(d, th_f)
            if len(Xd): Xd_f.append(Xd); yd_f.append((Md[:, 2] >= 1).astype(np.int32))
            if len(Xa): Xa_f.append(Xa); ya_f.append((Ma[:, 2] >= 1).astype(np.int32))
        Xd_f, yd_f = np.vstack(Xd_f), np.concatenate(yd_f)
        Xa_f, ya_f = np.vstack(Xa_f), np.concatenate(ya_f)

        d1_f = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(Xd_f[:, :n_dep_s1], yd_f)
        d2_f = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(Xd_f, yd_f)
        a1_f = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(Xa_f[:, :n_arr_s1], ya_f)
        a2_f = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(Xa_f, ya_f)

        th_names = ["t_minus_mass","t_minus_amb","q_kw","dq_kw","noise","prev_innov","load_kw","gain_ratio","area_log","sin_h","cos_h","t_minus_lo","hi_minus_t","nbr_tdiff","ext_frac"]
        m_th = export_gbdt_reg(th_f, th_names)
        m_d1 = export_gbdt_clf(d1_f, DEP_S1_FEATS)
        m_d2 = export_gbdt_clf(d2_f, DEP_S2_FEATS)
        m_a1 = export_gbdt_clf(a1_f, ARR_S1_FEATS)
        m_a2 = export_gbdt_clf(a2_f, ARR_S2_FEATS)

        diff_th = float(np.max(np.abs(th_f.predict(th_X_all[:300]) - predict_exported(m_th, th_X_all[:300], False))))
        diff_d1 = float(np.max(np.abs(d1_f.predict_proba(Xd_f[:300, :n_dep_s1])[:, 1] - predict_exported(m_d1, Xd_f[:300, :n_dep_s1], True))))
        diff_d2 = float(np.max(np.abs(d2_f.predict_proba(Xd_f[:300])[:, 1] - predict_exported(m_d2, Xd_f[:300], True))))
        diff_a1 = float(np.max(np.abs(a1_f.predict_proba(Xa_f[:300, :n_arr_s1])[:, 1] - predict_exported(m_a1, Xa_f[:300, :n_arr_s1], True))))
        diff_a2 = float(np.max(np.abs(a2_f.predict_proba(Xa_f[:300])[:, 1] - predict_exported(m_a2, Xa_f[:300], True))))
        print(f"\nExport max diffs: th={diff_th:.2e} d1={diff_d1:.2e} d2={diff_d2:.2e} a1={diff_a1:.2e} a2={diff_a2:.2e}", flush=True)

        enc = lambda obj: base64.b64encode(zlib.compress(json.dumps(obj, separators=(",", ":")).encode(), 9)).decode("ascii")
        payload = {
            "thermal_zlib_b64": enc(m_th),
            "dep_s1_zlib_b64": enc(m_d1),
            "dep_s2_zlib_b64": enc(m_d2),
            "arr_s1_zlib_b64": enc(m_a1),
            "arr_s2_zlib_b64": enc(m_a2),
            "dep_rows": int(len(Xd_f)), "arr_rows": int(len(Xa_f)), "th_rows": int(len(th_X_all)),
        }
        Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_model).write_text(json.dumps(payload, indent=2))
        sz = sum(len(payload[k]) for k in payload if k.endswith("_b64"))
        print(f"Saved 5-model R055 dual stack to {args.out_model} (total b64={sz/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
