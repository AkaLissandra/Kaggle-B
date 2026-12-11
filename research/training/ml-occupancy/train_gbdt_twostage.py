"""Train and Leave-One-Building-Out (LOBO) audit the 2-stage guarded GBDT departure models
for R051 (Stage-1 fast 2-step @t0+1 + Stage-2 tight-guarded 3-step gray-zone @t0+2).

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
from sklearn.ensemble import GradientBoostingClassifier

ALLOWED_BUILDINGS = {"building_train_1", "building_train_2", "building_train_4", "building_train_5"}
STEP3_ONLY = {
    "p2", "persist3", "rebound2", "min_p1_p2", "z_persist3",
    "in_top_moved_p3", "gap_cutoff_p3", "dist_int_p3", "dist_one_p3",
    "spread_p3", "hvac_jump2", "next_step_dep2", "load_drop3_norm",
}


def export_gbdt(clf, feat_names):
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


def predict_exported(model, X):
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
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-audit", required=True)
    args = ap.parse_args()

    items = []
    for f in sorted(glob.glob(str(Path(args.data_dir) / "*.npz"))):
        d = np.load(f, allow_pickle=True)
        sid = Path(f).stem.replace("__", "/")
        bldg = sid.split("/")[0]
        if bldg not in ALLOWED_BUILDINGS:
            raise ValueError(f"Forbidden building in training data: {bldg}")
        M_raw = d["M"].astype(np.float32)
        keep = M_raw[:, 11] < 19
        items.append({
            "sid": sid,
            "building": bldg,
            "X": d["X"][keep].astype(np.float32),
            "M": M_raw[keep],
            "feature_names": [str(x) for x in d["feature_names"]],
        })

    fnames = items[0]["feature_names"]
    fidx = {n: i for i, n in enumerate(fnames)}
    # Match exact 25-feature ordering of R040 Stage-1 model + full 38-feature ordering of Stage-2 model
    f2_names = [
        "p0", "z0", "in_top_moved_p0", "gap_cutoff_p0", "spread0",
        "hvac_jump0", "zone_noise_person",
        "moved_frac", "log_moved", "rem_cap",
        "area_log", "count_frac", "ahu_size_log",
        "p1", "persist2", "rebound1", "z_persist2", "in_top_moved_p2",
        "gap_cutoff_p2", "dist_int_p2", "dist_one_p2",
        "spread_p2", "hvac_jump1", "next_step_dep1",
        "load_drop2_norm",
    ]
    f2_idx = [fidx[n] for n in f2_names]
    buildings = sorted(set(it["building"] for it in items))

    p2_map, p3_map = {}, {}
    for hb in buildings:
        trX2 = np.vstack([it["X"][:, f2_idx] for it in items if it["building"] != hb])
        trX3 = np.vstack([it["X"] for it in items if it["building"] != hb])
        try_ = np.concatenate([(it["M"][:, 2] >= 1).astype(int) for it in items if it["building"] != hb])
        c2 = GradientBoostingClassifier(
            n_estimators=60, max_depth=3, learning_rate=0.08,
            min_samples_leaf=15, subsample=0.85, random_state=42,
        ).fit(trX2, try_)
        c3 = GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.08,
            min_samples_leaf=15, subsample=0.85, random_state=42,
        ).fit(trX3, try_)
        for it in items:
            if it["building"] == hb:
                p2_map[it["sid"]] = c2.predict_proba(it["X"][:, f2_idx])[:, 1]
                p3_map[it["sid"]] = c3.predict_proba(it["X"])[:, 1]

    lobo_results = {}
    for label, thr2, thr3 in [
        ("stage1_only_0.88", 0.88, 1.01),
        ("twostage_0.88_0.94", 0.88, 0.94),
        ("twostage_0.88_0.95", 0.88, 0.95),
        ("twostage_0.94_0.95", 0.94, 0.95),
        ("twostage_0.975_0.98", 0.975, 0.98),
    ]:
        tot = tp = fp = nbs = nbfp = s2_tp = s2_fp = 0
        by_sc = {}
        for it in items:
            X = it["X"]; M = it["M"]; pr2 = p2_map[it["sid"]]; pr3 = p3_map[it["sid"]]
            u = (M[:, 4] == 0)
            Xu = X[u]; Mu = M[u]; p2u = pr2[u]; p3u = pr3[u]
            y = (Mu[:, 2] >= 1); nb = (Mu[:, 5] == 1) | (Mu[:, 6] == 1)
            sp0 = Xu[:, fidx["spread0"]]; ps2 = Xu[:, fidx["persist2"]]; ps3 = Xu[:, fidx["persist3"]]; znp = Xu[:, fidx["zone_noise_person"]]
            g2 = (ps2 >= 0.55) & (ps2 <= 1.65) & (znp <= 0.65) & (sp0 <= 0.40)
            g3 = (ps3 >= 0.55) & (ps3 <= 1.65) & (znp <= 0.65) & (sp0 <= 0.40)
            sel2 = np.zeros(len(Mu), dtype=bool)
            sel3 = np.zeros(len(Mu), dtype=bool)
            for st in np.unique(Mu[:, 0]):
                idx = np.flatnonzero(Mu[:, 0] == st)
                mv = int(Mu[idx[0], 7])
                c2_idx = idx[g2[idx] & (p2u[idx] >= thr2)]
                if c2_idx.size > mv:
                    c2_idx = c2_idx[np.argsort(-p2u[c2_idx])[:mv]]
                sel2[c2_idx] = True
                leftover = mv - int(c2_idx.size)
                if leftover > 0 and thr3 <= 1.0:
                    rem = idx[~sel2[idx]]
                    c3_idx = rem[g3[rem] & (p3u[rem] >= thr3)]
                    if c3_idx.size > leftover:
                        c3_idx = c3_idx[np.argsort(-p3u[c3_idx])[:leftover]]
                    sel3[c3_idx] = True
            sel = sel2 | sel3
            sc_tot = int(y.sum())
            sc_tp = int((sel & y).sum()); sc_fp = int((sel & ~y).sum())
            sc_nbs = int((sel & nb).sum()); sc_nbfp = int((sel & nb & ~y).sum())
            sc_s2tp = int((sel3 & y).sum()); sc_s2fp = int((sel3 & ~y).sum())
            tot += sc_tot; tp += sc_tp; fp += sc_fp; nbs += sc_nbs; nbfp += sc_nbfp; s2_tp += sc_s2tp; s2_fp += sc_s2fp
            by_sc[it["sid"]] = {
                "uncredited_true_deps": sc_tot, "tp": sc_tp, "fp": sc_fp,
                "stage2_tp": sc_s2tp, "stage2_fp": sc_s2fp,
                "precision": sc_tp / max(1, sc_tp + sc_fp),
                "recall": sc_tp / max(1, sc_tot),
                "near_band_selected": sc_nbs, "near_band_fp": sc_nbfp,
                "near_band_fp_rate": sc_nbfp / max(1, sc_nbs),
            }
        lobo_results[label] = {
            "pooled": {
                "uncredited_true_deps": tot, "tp": tp, "fp": fp,
                "stage2_tp": s2_tp, "stage2_fp": s2_fp,
                "precision": tp / max(1, tp + fp),
                "recall": tp / max(1, tot),
                "near_band_selected": nbs, "near_band_fp": nbfp,
                "near_band_fp_rate": nbfp / max(1, nbs),
            },
            "by_scenario": by_sc,
        }
        p = lobo_results[label]["pooled"]
        print(f"LOBO {label:22s}: TP={p['tp']}/{p['uncredited_true_deps']} ({100*p['recall']:.2f}%, s2=+{p['stage2_tp']}/fp{p['stage2_fp']}) FP={p['fp']} Prec={100*p['precision']:.2f}% nbFP={p['near_band_fp']}/{p['near_band_selected']} ({100*p['near_band_fp_rate']:.3f}%)")

    # Fit final models on all 4 dev buildings (daytime hours < 19 only)
    all_X2 = np.vstack([it["X"][:, f2_idx] for it in items])
    all_X3 = np.vstack([it["X"] for it in items])
    all_y = np.concatenate([(it["M"][:, 2] >= 1).astype(int) for it in items])
    clf2 = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(all_X2, all_y)
    clf3 = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.08, min_samples_leaf=15, subsample=0.85, random_state=42).fit(all_X3, all_y)
    m2 = export_gbdt(clf2, f2_names)
    m3 = export_gbdt(clf3, fnames)
    diff2 = float(np.max(np.abs(clf2.predict_proba(all_X2[:500])[:, 1] - predict_exported(m2, all_X2[:500]))))
    diff3 = float(np.max(np.abs(clf3.predict_proba(all_X3[:500])[:, 1] - predict_exported(m3, all_X3[:500]))))

    b64_2 = base64.b64encode(zlib.compress(json.dumps(m2, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")
    b64_3 = base64.b64encode(zlib.compress(json.dumps(m3, separators=(",", ":")).encode("utf-8"), 9)).decode("ascii")

    Path(args.out_model).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_model).write_text(json.dumps({
        "stage1_2step": m2,
        "stage2_3step": m3,
        "stage1_zlib_b64": b64_2,
        "stage2_zlib_b64": b64_3,
        "max_export_prob_diff_stage1": diff2,
        "max_export_prob_diff_stage2": diff3,
    }, indent=2))

    audit = {
        "development_buildings": buildings,
        "scenarios": [it["sid"] for it in items],
        "physics_guards": {
            "persist_min": 0.55, "persist_max": 1.65,
            "zone_noise_person_max": 0.65, "spread0_max": 0.40,
        },
        "train_rows": int(len(all_y)),
        "train_positive_rows": int(all_y.sum()),
        "max_export_prob_diff_stage1": diff2,
        "max_export_prob_diff_stage2": diff3,
        "stage1_zlib_b64_len": len(b64_2),
        "stage2_zlib_b64_len": len(b64_3),
        "lobo": lobo_results,
    }
    Path(args.out_audit).write_text(json.dumps(audit, indent=2))
    print(f"Saved model -> {args.out_model} (s1_b64={len(b64_2)}, s2_b64={len(b64_3)}, diffs={diff2:.2e}, {diff3:.2e})")


if __name__ == "__main__":
    main()
