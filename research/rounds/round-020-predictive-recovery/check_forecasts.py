"""Compare scheduled temperature forecasts and persistence on a separate building."""
from pathlib import Path
import sys

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[2]))

import numpy as np
from research.policies.predictive_recovery import PredictiveRecoveryPolicy
from research_lab import project, rounds, simulator
from research_lab.scenarios import load_scenarios
from research_lab.storage import ROOT, STARTER, atomic_json, file_digest

SCENARIO = "building_train_5/fairbanks_5"
ROUND = FOLDER.name


class ForecastAudit(PredictiveRecoveryPolicy):
    def reset(self):
        super().reset()
        self.persistence = {}

    def _recovery_plan(self, estimate, opening, steps, obs):
        target = super()._recovery_plan(estimate, opening, steps, obs)
        reading = self._zone_temperatures(obs)
        for horizon in (6, 12, 24):
            if steps >= horizon:
                self.persistence.setdefault(self.k + horizon + 1, []).append((horizon, reading.copy()))
        return target

    def _targets(self, obs, estimate, hour, day):
        for horizon, prediction in self.persistence.pop(self.k, []):
            prefix = f"persistence_{horizon * 5}min"
            error = np.abs(self._zone_temperatures(obs) - prediction)
            self.stats[prefix] = self.stats.get(prefix, 0.0) + float(error.sum())
        return super()._targets(obs, estimate, hour, day)


def main():
    manifest = rounds.load_round(ROUND)
    policy = ROOT / "research/policies/predictive_recovery.py"
    assert file_digest(policy) == manifest["policies"]["mpc"]["sha256"]
    case = next(c for c in load_scenarios(STARTER, "development") if c["id"] == SCENARIO)
    assert SCENARIO not in {c["id"] for c in manifest["stages"]["development"]["scenarios"]}
    outcome = simulator.run_scenario(STARTER, case["directory"], Path(__file__), "ForecastAudit", 2016)
    diag = outcome["policy_diagnostics"]
    horizons = {}
    for minutes in (30, 60, 120):
        count = diag[f"occupancy_forecast_{minutes}min_zone_count"]
        horizons[minutes] = {
            "zone_forecasts": count,
            "planned_trajectory_mae_k": diag[f"occupancy_forecast_{minutes}min_absolute_error_k"] / count,
            "persistence_mae_k": diag[f"occupancy_persistence_{minutes}min"] / count,
        }
    result = {"scenario": SCENARIO, "steps": outcome["total_steps"], "horizons_minutes": horizons,
              "source_sha256": file_digest(policy), "input_sha256": rounds._scenario_record(case)["input_sha256"],
              "action_steps_checked": outcome["action_steps_checked"],
              "guarded_steps": diag.get("occupancy_guarded_steps", 0)}
    atomic_json(FOLDER / "forecast-check.json", result)
    print(result)


if __name__ == "__main__":
    main()
