"""Train, strict 4-building Leave-One-Building-Out validate (with physics plausibility guards),
and export compact pure-NumPy 60-tree depth-3 GBDT for Round 040 (ResponsiveMLHybridPolicy).

Uses ONLY simulated labels from the 4 development buildings (building_train_1, _2, _4, _5).
Never reads or inspects confirmation buildings (building_train_7, _8).
"""
import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

DEFAULT_DATA_DIR = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "d66a4a7f-726d-4fec-8cd3-ae5259d69ac6/scratch/dep_dataset"
)
OUT_DIR = Path(__file__).resolve().parents[2] / "rounds/round-040-ml-hybrid-dispatch"

# Exact 25 strictly causal 2-step features (available at t0 + 1, 5 min after departure)
STEP2_FEATS = [
    "p0", "z0", "in_top_moved_p0", "gap_cutoff_p0", "spread0",
    "hvac_jump0", "zone_noise_person", "moved_frac", "log_moved",
    "rem_cap", "area_log", "count_frac", "ahu_size_log",
    "p1", "persist2", "rebound1", "z_persist2", "in_top_moved_p2",
    "gap_cutoff_p2", "dist_int_p2", "dist_one_p2", "spread_p2",
    "hvac_jump1", "next_step_dep1", "load_drop2_norm",
]

# Explicit physics plausibility guards (eliminate out-of-distribution thermal noise spikes)
PERSIST2_MIN = 0.55
PERSIST2_MAX = 1.65
ZNP_MAX = 0.65
SPREAD0_MAX = 0.40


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
        f, th, lf, rg, val = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(n):
            node = 0
            while lf[node] != -1:
                node = lf[node] if X[i, f[node]] <= th[node] else rg[node]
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


def eval_scenario(X: np.ndarray, M: np.ndarray, probs: np.ndarray, thr: float,
                  ps2_idx: int, znp_idx: int, sp0_idx: int) -> dict:
    u = M[:, 4] == 0
    Mu = M[u]
    Xu = X[u]
    pu = probs[u]
    guard = (
        (Xu[:, ps2_idx] >= PERSIST2_MIN)
        & (Xu[:, ps2_idx] <= PERSIST2_MAX)
        & (Xu[:, znp_idx] <= ZNP_MAX)
        & (Xu[:, sp0_idx] <= SPREAD0_MAX)
    )
    pu = np.where(guard, pu, 0.0)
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    ds = {}
    names = None
    for p in sorted(args.data_dir.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        names = list(z["feature_names"])
        sid = p.stem.replace("__", "/")
        M = z["M"]
        keep = M[:, 11] < 19
        ds[sid] = {"building": sid.split("/")[0], "X": z["X"][keep], "M": M[keep]}

    fidx = [names.index(k) for k in STEP2_FEATS]
    ps2_i = STEP2_FEATS.index("persist2")
    znp_i = STEP2_FEATS.index("zone_noise_person")
    sp0_i = STEP2_FEATS.index("spread0")
    buildings = sorted({d["building"] for d in ds.values()})
    print(f"Loaded {len(ds)} scenarios across {len(buildings)} dev buildings: {buildings}")

    # Fit each LOBO fold ONCE and evaluate all thresholds
    fold_preds = {}
    for hb in buildings:
        Xtr = np.concatenate([d["X"][:, fidx] for d in ds.values() if d["building"] != hb])
        ytr = (np.concatenate([d["M"] for d in ds.values() if d["building"] != hb])[:, 2] >= 1).astype(int)
        clf = make_clf().fit(Xtr, ytr)
        for sid, d in sorted(ds.items()):
            if d["building"] == hb:
                fold_preds[sid] = clf.predict_proba(d["X"][:, fidx])[:, 1]

    lobo_summary = {}
    for thr in (0.85, 0.88, 0.90, 0.94, 0.975):
        per_case = {}
        for sid, d in sorted(ds.items()):
            per_case[sid] = eval_scenario(d["X"][:, fidx], d["M"], fold_preds[sid], thr, ps2_i, znp_i, sp0_i)
        tp = sum(v["tp"] for v in per_case.values())
        fp = sum(v["fp"] for v in per_case.values())
        pos = sum(v["uncredited_true_deps"] for v in per_case.values())
        nbfp = sum(v["near_band_fp"] for v in per_case.values())
        nbsel = sum(v["near_band_selected"] for v in per_case.values())
        lobo_summary[f"{thr:.3f}"] = {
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
        p_ = lobo_summary[f"{thr:.3f}"]["pooled"]
        print(
            f"Guarded LOBO @{thr:.3f}: TP={p_['tp']:3d}/{p_['uncredited_true_deps']:3d} ({p_['recall']:5.1%}) "
            f"FP={p_['fp']:2d} Prec={p_['precision']:6.2%} | nbFP={p_['near_band_fp']}/{p_['near_band_selected']} ({p_['near_band_fp_rate']:.2%})"
        )

    X_all = np.concatenate([d["X"][:, fidx] for d in ds.values()])
    y_all = (np.concatenate([d["M"] for d in ds.values()])[:, 2] >= 1).astype(int)
    final_clf = make_clf().fit(X_all, y_all)
    exported = export_gbdt(final_clf, len(STEP2_FEATS))
    p_sk = final_clf.predict_proba(X_all)[:, 1]
    p_np = predict_numpy_gbdt(X_all, exported)
    max_diff = float(np.max(np.abs(p_sk - p_np)))
    assert max_diff < 1e-4, f"Export mismatch: {max_diff}"
    model_json = json.dumps(exported, separators=(",", ":"))
    b64_blob = base64.b64encode(zlib.compress(model_json.encode("utf-8"), 9)).decode("ascii")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gbdt-model.json").write_text(model_json)
    (args.out_dir / "lobo-audit.json").write_text(json.dumps({
        "development_buildings": buildings,
        "scenarios": sorted(ds.keys()),
        "physics_guards": {
            "persist2_min": PERSIST2_MIN,
            "persist2_max": PERSIST2_MAX,
            "zone_noise_person_max": ZNP_MAX,
            "spread0_max": SPREAD0_MAX,
        },
        "train_rows": int(len(y_all)),
        "train_positive_rows": int(y_all.sum()),
        "max_export_prob_diff": max_diff,
        "model_zlib_b64_len": len(b64_blob),
        "lobo": lobo_summary,
    }, indent=2))
    print(f"Saved guarded LOBO audit & model ({len(model_json)} B raw, {len(b64_blob)} B zlib+b64, max_diff={max_diff:.2e}) to {args.out_dir}")


if __name__ == "__main__":
    main()
