"""Train, Leave-One-Building-Out validate, and export compact pure-NumPy GBDT
for 2-step thermal-persistence departure attribution (Round 039).

Uses ONLY simulated labels from the 4 development buildings (building_train_1, _2, _4, _5).
Never reads confirmation buildings (building_train_7, _8).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

DEFAULT_DATA_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/d66a4a7f-726d-4fec-8cd3-ae5259d69ac6/scratch/dep_dataset")
OUT_DIR = Path(__file__).resolve().parents[2] / "rounds/round-039-ml-occupancy-attribution"
DATA_DIR = DEFAULT_DATA_DIR

# Exact 25 strictly causal 2-step features (available at t0 + 1, 5 min after departure)
STEP2_FEATS = [
    "p0", "z0", "in_top_moved_p0", "gap_cutoff_p0", "spread0",
    "hvac_jump0", "zone_noise_person", "moved_frac", "log_moved",
    "rem_cap", "area_log", "count_frac", "ahu_size_log",
    "p1", "persist2", "rebound1", "z_persist2", "in_top_moved_p2",
    "gap_cutoff_p2", "dist_int_p2", "dist_one_p2", "spread_p2",
    "hvac_jump1", "next_step_dep1", "load_drop2_norm",
]


def export_gbdt(clf: GradientBoostingClassifier, n_features: int) -> dict:
    init_score = float(clf._raw_predict_init(np.zeros((1, n_features), dtype=np.float32))[0, 0])
    lr = float(clf.learning_rate)
    trees = []
    for est in clf.estimators_[:, 0]:
        t = est.tree_
        trees.append({
            "f": [int(v) for v in t.feature],
            "t": [round(float(v), 6) for v in t.threshold],
            "l": [int(v) for v in t.children_left],
            "r": [int(v) for v in t.children_right],
            "v": [round(float(v), 6) for v in t.value.reshape(-1)],
        })
    return {"features": STEP2_FEATS, "init": round(init_score, 6), "lr": lr, "trees": trees}


def predict_numpy_gbdt(X: np.ndarray, model: dict) -> np.ndarray:
    n = X.shape[0]
    raw = np.full(n, model["init"], dtype=np.float64)
    lr = model["lr"]
    for tr in model["trees"]:
        f = tr["f"]
        th = tr["t"]
        lf = tr["l"]
        rg = tr["r"]
        val = tr["v"]
        for i in range(n):
            node = 0
            while lf[node] != -1:
                if X[i, f[node]] <= th[node]:
                    node = lf[node]
                else:
                    node = rg[node]
            raw[i] += lr * val[node]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))


def make_clf():
    return GradientBoostingClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.08,
        min_samples_leaf=15,
        subsample=0.85,
        random_state=42,
    )


def eval_scenario(M: np.ndarray, probs: np.ndarray, thr: float) -> dict:
    u = M[:, 4] == 0
    Mu = M[u]
    pu = probs[u]
    y = Mu[:, 2] >= 1
    nb = (Mu[:, 5] == 1) | (Mu[:, 6] == 1)
    sel = np.zeros(len(Mu), dtype=bool)
    for st in np.unique(Mu[:, 0]):
        idx = np.flatnonzero(Mu[:, 0] == st)
        mv = int(Mu[idx[0], 7])
        c = idx[pu[idx] >= thr]
        if c.size > mv:
            c = c[np.argsort(-pu[c])[:mv]]
        sel[c] = True
    tp = int((sel & y).sum())
    fp = int((sel & ~y).sum())
    nbfp = int((sel & ~y & nb).sum())
    nbsel = int((sel & nb).sum())
    pos = int(y.sum())
    return {
        "uncredited_true_deps": pos,
        "tp": tp,
        "fp": fp,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(pos, 1),
        "near_band_selected": nbsel,
        "near_band_fp": nbfp,
        "near_band_fp_rate": nbfp / max(nbsel, 1),
    }


def main():
    global DATA_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = ap.parse_args()
    DATA_DIR = args.data_dir
    ds = {}
    names = None
    for p in sorted(DATA_DIR.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        names = list(z["feature_names"])
        sid = p.stem.replace("__", "/")
        M = z["M"]
        # Strictly daytime comfort departure events (exclude 19:00 eco mode switch)
        keep = M[:, 11] < 19
        ds[sid] = {"building": sid.split("/")[0], "X": z["X"][keep], "M": M[keep]}

    fidx = [names.index(k) for k in STEP2_FEATS]
    buildings = sorted({d["building"] for d in ds.values()})
    print(f"Loaded {len(ds)} scenarios across {len(buildings)} development buildings: {buildings}")

    # 1. Strict Leave-One-Building-Out Cross-Validation across all 4 development buildings
    lobo_summary = {}
    for thr in (0.90, 0.95, 0.97, 0.98, 0.99):
        per_case = {}
        for hb in buildings:
            Xtr = np.concatenate([d["X"][:, fidx] for d in ds.values() if d["building"] != hb])
            ytr = (np.concatenate([d["M"] for d in ds.values() if d["building"] != hb])[:, 2] >= 1).astype(int)
            clf = make_clf().fit(Xtr, ytr)
            for sid, d in sorted(ds.items()):
                if d["building"] != hb:
                    continue
                probs = clf.predict_proba(d["X"][:, fidx])[:, 1]
                per_case[sid] = eval_scenario(d["M"], probs, thr)
        tp = sum(v["tp"] for v in per_case.values())
        fp = sum(v["fp"] for v in per_case.values())
        pos = sum(v["uncredited_true_deps"] for v in per_case.values())
        nbfp = sum(v["near_band_fp"] for v in per_case.values())
        nbsel = sum(v["near_band_selected"] for v in per_case.values())
        lobo_summary[f"{thr:.2f}"] = {
            "pooled": {
                "uncredited_true_deps": pos,
                "tp": tp, "fp": fp,
                "precision": tp / max(tp + fp, 1),
                "recall": tp / max(pos, 1),
                "near_band_selected": nbsel,
                "near_band_fp": nbfp,
                "near_band_fp_rate": nbfp / max(nbsel, 1),
            },
            "by_scenario": per_case,
        }
        p_ = lobo_summary[f"{thr:.2f}"]["pooled"]
        print(f"LOBO @{thr:.2f}: TP={p_['tp']:3d}/{p_['uncredited_true_deps']:3d} ({p_['recall']:5.1%}) "
              f"FP={p_['fp']:2d} Prec={p_['precision']:6.2%} | nbFP={p_['near_band_fp']}/{p_['near_band_selected']} ({p_['near_band_fp_rate']:.2%})")

    print("\nLOBO per-held-out-scenario breakdown at thr=0.95 and 0.98:")
    for sid in sorted(ds):
        r95 = lobo_summary["0.95"]["by_scenario"][sid]
        r98 = lobo_summary["0.98"]["by_scenario"][sid]
        print(f"  {sid:30s} (pos={r95['uncredited_true_deps']:3d}) | "
              f"@0.95: TP={r95['tp']:3d} FP={r95['fp']:2d} ({r95['precision']:6.2%}, rec={r95['recall']:5.1%}, nbFP={r95['near_band_fp']}/{r95['near_band_selected']}) | "
              f"@0.98: TP={r98['tp']:3d} FP={r98['fp']:2d} ({r98['precision']:6.2%}, rec={r98['recall']:5.1%}, nbFP={r98['near_band_fp']}/{r98['near_band_selected']})")

    # 2. Fit final model on all 4 development buildings (still 100% disjoint from confirmation buildings 7 & 8!)
    X_all = np.concatenate([d["X"][:, fidx] for d in ds.values()])
    y_all = (np.concatenate([d["M"] for d in ds.values()])[:, 2] >= 1).astype(int)
    final_clf = make_clf().fit(X_all, y_all)
    exported = export_gbdt(final_clf, len(STEP2_FEATS))
    # Verify pure-NumPy inference matches sklearn bit-close
    p_sk = final_clf.predict_proba(X_all)[:, 1]
    p_np = predict_numpy_gbdt(X_all, exported)
    max_diff = float(np.max(np.abs(p_sk - p_np)))
    assert max_diff < 1e-4, f"Export mismatch: {max_diff}"
    print(f"\nExported 60-tree depth-3 GBDT verified: max_prob_diff={max_diff:.2e}, "
          f"train_rows={len(y_all)}, train_pos={int(y_all.sum())}, "
          f"json_bytes={len(json.dumps(exported, separators=(',', ':')))}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "gbdt-model.json").write_text(json.dumps(exported, separators=(",", ":")))
    (OUT_DIR / "lobo-audit.json").write_text(json.dumps({
        "development_buildings": buildings,
        "scenarios": sorted(ds.keys()),
        "train_rows": int(len(y_all)),
        "train_positive_rows": int(y_all.sum()),
        "max_export_prob_diff": max_diff,
        "lobo": lobo_summary,
    }, indent=2))
    print(f"Saved model and LOBO audit to {OUT_DIR}")


if __name__ == "__main__":
    main()
