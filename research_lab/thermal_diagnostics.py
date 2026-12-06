"""Read-only analysis of thermal-v1 data and frozen predictors; never refit."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
import time

import numpy as np

from .storage import ROOT, atomic_bytes, atomic_json, file_digest, read_json, relative, timestamp
from .thermal import FEATURES, load_dataset, metrics, predict_residual


def feature_shift(train_x, validation_x, *, tolerance=1e-6):
    """Descriptive shift against training-only moments and full training ranges."""
    train_x = np.asarray(train_x, dtype=float)
    validation_x = np.asarray(validation_x, dtype=float)
    low, high = train_x.min(axis=0), train_x.max(axis=0)
    mean, std = train_x.mean(axis=0), train_x.std(axis=0)
    val_mean, val_std = validation_x.mean(axis=0), validation_x.std(axis=0)
    outside = (validation_x < low - tolerance) | (validation_x > high + tolerance)
    rows = []
    for i, feature in enumerate(FEATURES):
        constant = std[i] <= tolerance
        # A changed constant feature has no finite standardized shift.
        shift = float((val_mean[i] - mean[i]) / std[i]) if not constant else None
        rows.append({"feature": feature, "train_mean": float(mean[i]), "train_std": float(std[i]),
                     "train_min": float(low[i]), "train_max": float(high[i]),
                     "validation_mean": float(val_mean[i]), "validation_std": float(val_std[i]),
                     "standardized_mean_difference": shift, "constant_on_train": bool(constant),
                     "outside_train_range_fraction": float(outside[:, i].mean())})
    return rows, outside.any(axis=1)


def hvac_modes(x):
    columns = {name: np.asarray(x)[:, i] for i, name in enumerate(FEATURES)}
    air = columns["air_conductance_w_m2k"]
    coil = columns["coil_w_m2"]
    delta = columns["supply_minus_zone_k"]
    return np.select(
        [(air <= 1e-8) & (coil <= 1e-6), coil > 1e-6, delta < -.001, delta > .001],
        ["idle", "coil_heating", "air_cooling", "air_warming"], default="neutral_ventilation")


def decision_hours(steps, reset_timestamp):
    reset = datetime.fromisoformat(reset_timestamp)
    return np.array([(reset + timedelta(seconds=int(step) * 300)).hour for step in steps])


def grouped_metrics(data, meta, predictions, outside, *, minimum_rows=100):
    groups = {
        "zone": data["zone"],
        "decision_hour": decision_hours(data["step"], meta["rollout"]["reset_timestamp"]),
        "episode_day": data["step"] // 288,
        "comfort_mode": data["x"][:, FEATURES.index("comfort_mode")].astype(int),
        "hvac_mode": hvac_modes(data["x"]),
        "support": np.where(outside, "outside_train_range", "inside_train_range"),
    }
    rows = []
    for dimension, labels in groups.items():
        for label in np.unique(labels):
            mask = labels == label
            baseline = metrics(data["target"][mask], predictions["physics"][mask])["mae_k"]
            for model, predicted in predictions.items():
                values = metrics(data["target"][mask], predicted[mask])
                rows.append({"split": meta["split"], "case": meta["case"],
                             "dimension": dimension, "group": str(label), "model": model,
                             "rows": int(mask.sum()), "small_group": bool(mask.sum() < minimum_rows), **values,
                             "bias_k": float(np.mean(predicted[mask] - data["target"][mask])),
                             "relative_mae_change_vs_physics": values["mae_k"] / baseline - 1 if baseline else None})
    return rows


def audit_dataset(data, meta):
    n = len(data["target"])
    pairs = np.column_stack((data["step"], data["zone"]))
    expected = (meta["rollout"]["total_steps"] - 2) * meta["zones"] - meta["excluded_rows"]
    if n != expected or len(np.unique(pairs, axis=0)) != n:
        raise ValueError("Duplicate/missing observer transitions")
    if data["step"].min() != 2 or data["step"].max() != meta["rollout"]["total_steps"] - 1:
        raise ValueError("Unexpected observation-delay range")
    return {"case": meta["case"], "rows": n, "unique_step_zone_pairs": n,
            "step_min": int(data["step"].min()), "step_max": int(data["step"].max()),
            "excluded_rows": meta["excluded_rows"]}


def analyze(report_path):
    started = time.perf_counter()
    report_path = Path(report_path).resolve()
    source = read_json(report_path)
    spec_path = report_path.parent.parent / "diagnostics-spec.json"
    spec = read_json(spec_path)
    manifest_path = report_path.parent / "manifest.json"
    manifest = read_json(manifest_path)
    if source["run_key"] != manifest["run_key"]:
        raise ValueError("Source report and manifest differ")
    models = {}
    for model, digest in source["artifacts_sha256"].items():
        path = report_path.parent / "artifacts" / f"{model}.json"
        if file_digest(path) != digest:
            raise ValueError(f"Frozen model changed: {model}")
        models[model] = read_json(path)
        if models[model]["run_key"] != source["run_key"]:
            raise ValueError("Model and dataset experiment differ")
    datasets = []
    for meta in source["datasets"]:
        path = ROOT / meta["dataset"]
        if meta["run_key"] != source["run_key"] or file_digest(path) != meta["dataset_sha256"]:
            raise ValueError(f"Dataset changed: {meta['case']}")
        datasets.append((meta, load_dataset(path, meta)))
    train_x = np.concatenate([d["x"] for m, d in datasets if m["split"] == "train"])
    validation_x = np.concatenate([d["x"] for m, d in datasets if m["split"] == "validation"])
    tolerance = spec["feature_range_tolerance"]
    shifts, _ = feature_shift(train_x, validation_x, tolerance=tolerance)
    all_rows, audit, reproduced, amplitudes = [], [], [], []
    expected = {(r["case"], r["model"]): r for r in source["metrics"]}
    for meta, data in datasets:
        _, outside = feature_shift(train_x, data["x"], tolerance=tolerance)
        predicted = {"physics": data["physics"], "persistence": data["persistence"]}
        for name, artifact in models.items():
            correction = predict_residual(artifact, data["x"])
            predicted[name] = data["physics"] + correction
            amplitudes.append({"case": meta["case"], "split": meta["split"], "model": name,
                               "mean_abs_correction_k": float(np.abs(correction).mean()),
                               "clipped_fraction": float(np.mean(np.abs(correction) >= artifact["residual_clip_kelvin"] - 1e-10))})
        for model, values in predicted.items():
            actual = metrics(data["target"], values)
            reference = expected[(meta["case"], model)]
            if any(not np.isclose(actual[k], reference[k], atol=1e-12, rtol=0) for k in actual):
                raise ValueError("Predictions no longer reproduce the original report")
            reproduced.append({"case": meta["case"], "model": model, **actual})
        all_rows.extend(grouped_metrics(data, meta, predicted, outside,
                                       minimum_rows=spec["minimum_group_rows"]))
        audit.append(audit_dataset(data, meta))
    contributions = []
    for row in all_rows:
        if row["split"] != "validation" or row["dimension"] != "hvac_mode" or row["model"] in ("physics", "persistence"):
            continue
        base = next(r for r in all_rows if r["case"] == row["case"] and r["dimension"] == row["dimension"]
                    and r["group"] == row["group"] and r["model"] == "physics")
        count = next(m["rows"] for m, _ in datasets if m["case"] == row["case"])
        contributions.append({"case": row["case"], "model": row["model"], "mode": row["group"],
                              "rows": row["rows"], "fraction": row["rows"] / count,
                              "contribution_to_case_mae_change_k": (row["mae_k"] - base["mae_k"]) * row["rows"] / count})
    return {
        "status": "complete", "stage": "exploratory-diagnostics", "measured_at": timestamp(),
        "source_report": relative(report_path), "source_report_sha256": file_digest(report_path),
        "source_manifest_sha256": file_digest(manifest_path), "code_sha256": file_digest(__file__),
        "spec_sha256": file_digest(spec_path), "spec": spec,
        "source_run_key": source["run_key"], "refit_models": False, "additional_rollouts": 0,
        "models_sha256": source["artifacts_sha256"], "audit": audit,
        "reproduced_metrics": reproduced, "feature_shift": shifts,
        "validation_outside_training_range_fraction": float(feature_shift(train_x, validation_x, tolerance=tolerance)[1].mean()),
        "groups": all_rows, "correction_amplitudes": amplitudes,
        "validation_mode_contributions": contributions,
        "wall_seconds": time.perf_counter() - started,
        "limitations": [
            "Exploratory analysis of an already inspected development validation scenario.",
            "Feature shift and group errors are associations, not causal attribution.",
            "Hourly labels are decision-local wall time, not sensor acquisition timestamps.",
            "Row counts are correlated zone-time samples; no independence or significance claim.",
            "Outside-range flags are descriptive and not calibrated uncertainty estimates.",
        ],
    }


def save_diagnostics(result, output):
    output = Path(output)
    atomic_json(output / "diagnostics.json", result)
    for key in ("groups", "feature_shift"):
        buffer = StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(result[key][0]))
        writer.writeheader()
        writer.writerows(result[key])
        atomic_bytes(output / f"{key}.csv", buffer.getvalue().encode("utf-8"))
    top = sorted(result["feature_shift"], key=lambda r: abs(r["standardized_mean_difference"] or 0), reverse=True)
    validation = [r for r in result["groups"] if r["split"] == "validation"]
    mode_rows = [r for r in validation if r["dimension"] == "hvac_mode"]
    zones = sorted((r for r in validation if r["dimension"] == "zone" and r["model"] == "mlp"), key=lambda r:r["mae_k"], reverse=True)[:10]
    lines = ["# Chẩn đoán thermal-v1", "", "Phân tích từ dataset và model đã đóng băng; không train lại và không chạy rollout mới.",
             "", "## Kiểm tra dữ liệu", "", "Hash dataset/model khớp báo cáo gốc; MAE/RMSE/P95 tái tạo khớp trong 1e-12 K.",
             f"Tổng số mẫu: {sum(r['rows'] for r in result['audit']):,}. Không có cặp bước-zone trùng hoặc thiếu.",
             "", "## Khác biệt feature train-validation", "",
             f"{result['validation_outside_training_range_fraction']:.2%} mẫu validation có ít nhất một feature ngoài min/max của toàn bộ train.",
             "Đây là chỉ báo mô tả, không phải xác suất model sai.", "",
             "| Feature | Chênh trung bình / std train | Ngoài khoảng train |", "|---|---:|---:|"]
    lines += [f"| {r['feature']} | {r['standardized_mean_difference']:+.3f} | {r['outside_train_range_fraction']:.2%} |"
              if r["standardized_mean_difference"] is not None else f"| {r['feature']} | Hằng trên train | {r['outside_train_range_fraction']:.2%} |" for r in top]
    lines += ["", "## Lỗi validation theo chế độ HVAC", "",
              "Chế độ được suy ra từ action đã áp dụng trong feature, không đọc trạng thái ẩn của simulator.",
              "| Mode | Model | Mẫu | MAE (K) | Thay đổi so physics |", "|---|---|---:|---:|---:|"]
    for r in mode_rows:
        change = f"{r['relative_mae_change_vs_physics']:+.2%}" if r["relative_mae_change_vs_physics"] is not None else "Không xác định"
        label = r["group"] + (" (ít mẫu)" if r["small_group"] else "")
        lines.append(f"| {label} | {r['model']} | {r['rows']} | {r['mae_k']:.7f} | {change} |")
    lines += ["", "## Zone có lỗi MLP lớn nhất trên validation", "",
              "Zone là chỉ số local để chẩn đoán, không phải feature của model.",
              "| Zone | Mẫu | MAE MLP (K) | Thay đổi so physics |", "|---|---:|---:|---:|"]
    for r in zones:
        change = f"{r['relative_mae_change_vs_physics']:+.2%}" if r["relative_mae_change_vs_physics"] is not None else "Không xác định"
        lines.append(f"| {r['group']} | {r['rows']} | {r['mae_k']:.7f} | {change} |")
    lines += ["", "## Thời điểm và chế độ comfort", "",
              "Bảng đầy đủ theo decision_hour, episode_day, comfort_mode và support nằm trong groups.csv/diagnostics.json.",
              "Giờ được tính từ reset_timestamp + step × 300 giây; không coi đó là timestamp thu nhận cảm biến.",
              "", "## Giới hạn", ""]
    lines += [f"- {value}" for value in result["limitations"]]
    lines += ["", "Không thay B0, model, best_local hoặc kết quả control. Mọi design mới được ghi riêng ở thermal-v2."]
    atomic_bytes(output / "REPORT.md", ("\n".join(lines) + "\n").encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "research/training/thermal-v1/outputs/results.json")
    parser.add_argument("--output", type=Path, default=ROOT / "research/training/thermal-v1/outputs/diagnostics")
    args = parser.parse_args(argv)
    result = analyze(args.report)
    save_diagnostics(result, args.output)
    print(f"Diagnostics complete: {sum(r['rows'] for r in result['audit'])} rows; no refit or new rollout.")
    print(relative(args.output / "REPORT.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
