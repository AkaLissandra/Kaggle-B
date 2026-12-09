"""Collect, fit, and screen the registered vacancy model."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK.parent / "cloud-occupancy-risk"))

from collect import collect, project, rounds
from fit import probabilities, classification_metrics
from research_lab.scenarios import load_scenarios, validate_disjoint
from research_lab.storage import CACHE, ROOT, STARTER, atomic_bytes, atomic_json, digest, object_digest

ROUND = "round-014-cloud-vacancy"
OUTPUT = CACHE / ROUND
CANDIDATE = "cloud-vacancy"


def load_case(record):
    filename = record["scenario"].replace("/", "-") + ".npz"
    with np.load(OUTPUT / filename, allow_pickle=False) as data:
        return data["features"], ~data["labels"], data["transitions"]


def collect_group(executor, cases, collector, source_hash, params, environment_hash):
    jobs = [
        executor.submit(collect, case, collector, source_hash, params["steps"],
                        params["boundary_margin_k"], environment_hash,
                        output_dir=OUTPUT, policy_class="CloudVacancyPolicy")
        for case in cases
    ]
    records = []
    for job in jobs:
        record = job.result()
        records.append(record)
        print(f"{record['scenario']}: {record['rows']} rows, "
              f"{record['rows'] - record['positive_rows']} empty", flush=True)
    return records


def fit(records, params, folder):
    fit_cases = [load_case(record) for record in records]
    features = np.concatenate([case[0] for case in fit_cases])
    labels = np.concatenate([case[1] for case in fit_cases])
    if np.unique(labels).size != 2:
        raise ValueError("Vacancy training needs both occupied and vacant labels")
    start = perf_counter()
    learner = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    learner.fit(features, labels)
    fit_seconds = perf_counter() - start
    scaler, estimator = learner.steps[0][1], learner.steps[1][1]
    weights = estimator.coef_[0] / scaler.scale_
    model = {
        "features": records[0]["features"],
        "weights": weights.tolist(),
        "intercept": float(estimator.intercept_[0] - scaler.mean_ @ weights),
        "threshold": params["threshold"],
        "training_rows": len(labels),
        "training_vacant_rows": int(labels.sum()),
        "fit_scenarios": records,
    }
    np.testing.assert_allclose(
        probabilities(features, model), learner.predict_proba(features)[:, 1], rtol=1e-12, atol=1e-12
    )
    atomic_json(folder / "model.json", model)
    atomic_json(folder / "fit-timing.json", {"fit_seconds": fit_seconds})
    print(f"Fitted logistic regression on {len(labels)} rows ({int(labels.sum())} empty) in {fit_seconds:.3f}s",
          flush=True)
    return model


def screen(records, params, model):
    results = {}
    rules = {**params, "screen_min_positive_rows": 1}
    for record in records:
        features, labels, transitions = load_case(record)
        result = classification_metrics(labels, probabilities(features, model), transitions, rules)
        result["vacant_rows"] = result.pop("occupied_rows")
        result["passed"] = result["passed"] and result["marked_rows"] >= params["screen_min_flags"]
        result["collection"] = record
        results[record["scenario"]] = result
    return {"passed": all(row["passed"] for row in results.values()), "results": results}


def main():
    manifest = rounds.load_round(ROUND)
    design = rounds._design(manifest)
    params = design["training"]
    folder = rounds.location(ROUND)
    fitted = load_scenarios(STARTER, "fit", {"splits": {"fit": params["fit_scenarios"]}})
    holdout = manifest["stages"]["development"]["scenarios"]
    if [case["id"] for case in holdout] != params["holdout_scenarios"]:
        raise ValueError("The planned and configured holdout scenarios differ")
    validate_disjoint(fitted, holdout)
    validate_disjoint(fitted, manifest["stages"]["confirmation"]["scenarios"])
    reference = design["candidates"]["v1-reference"]
    v1 = (ROOT / reference["path"]).read_bytes()
    if digest(v1) != reference["sha256"]:
        raise ValueError("The source differs from the registered V1")
    source = v1 + b"\n\n" + (WORK / "policy_extension.py").read_bytes()
    settings_suffix = "".join(
        f"\nCloudVacancyPolicy.{name} = {params[name]!r}"
        for name in ("boundary_margin_k", "occupancy_fraction_max", "setback_k")
    ).encode() + b"\n"
    source += settings_suffix
    collector = OUTPUT / "collector_policy.py"
    atomic_bytes(collector, source)
    source_hash = digest(source)
    environment_hash = object_digest(project.environment())
    with ProcessPoolExecutor(max_workers=design["run_budget"]["max_workers"]) as executor:
        training_cases = [rounds._scenario_record(case) for case in fitted]
        training_records = collect_group(executor, training_cases, collector, source_hash, params, environment_hash)
        model = fit(training_records, params, folder)
        weights = {key: model[key] for key in ("weights", "intercept", "threshold")}
        policy = source + f"\nCloudVacancyPolicy.model = {weights!r}\n".encode()
        target = ROOT / design["candidates"][CANDIDATE]["path"]
        compile(policy, str(target), "exec")
        atomic_bytes(target, policy)
        holdout_records = collect_group(executor, holdout, collector, source_hash, params, environment_hash)
    result = {"policy_sha256": digest(policy), **screen(holdout_records, params, model)}
    atomic_json(folder / "screen.json", result)
    for name, row in result["results"].items():
        print(f"{name}: precision={row['precision']:.4f}, recall={row['recall']:.4f}, "
              f"flags={row['marked_rows']}, passes={row['passed']}")
    print(f"Passes holdout screen: {result['passed']}", flush=True)


if __name__ == "__main__":
    main()
