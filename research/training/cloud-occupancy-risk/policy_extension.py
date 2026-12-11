# This fragment is appended to the frozen V1 before local policy evaluation.

OCCUPANCY_FEATURES = (
    "occupancy_fraction", "hours_in_comfort", "minutes_since_release",
    "latest_credit_people", "thermal_innovation_over_noise",
    "load_w_per_m2", "comfort_margin_k", "airflow_m3_s_per_m2",
)


class OccupancyRiskPolicy(FlowMatchedDispatchPolicy):
    """Restore V1's usual comfort target in selected released zones."""

    name = "cloud_occupancy_risk"
    model = None
    boundary_margin_k = 0.5

    def reset(self):
        super().reset()
        self.release_started = np.full(self.nz, -1, dtype=int)
        self.latest_credit = np.zeros(self.nz, dtype=int)
        self.risk_checks = 0
        self.risk_restored = 0

    def _sense(self, obs):
        before = self.departures.copy()
        super()._sense(obs)
        credit = np.maximum(self.departures - before, 0)
        np.copyto(self.latest_credit, credit, where=credit > 0)
        self.latest_credit[~self.released] = 0
        self.release_started[~self.released] = -1
        new_release = self.released & (self.release_started < 0)
        self.release_started[new_release] = self.k

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not (now and engaged and self.count_1 is not None):
            return low, high, now, engaged

        comfort_margin = np.minimum(estimate - self.comfort[0], self.comfort[1] - estimate)
        zones = np.flatnonzero(
            self.released
            & (low == self.comfort[0] - self.OCC_RELEASE_COLD)
            & (comfort_margin <= self.boundary_margin_k)
            & (self.release_started >= 0)
        )
        if not zones.size:
            return low, high, now, engaged

        innovation = np.zeros(zones.size)
        if self.innovation is not None:
            innovation = self.innovation[zones] / np.maximum(self.noise[zones], 0.001)
        elapsed = (hour - self.day_start) % 24.0
        features = np.column_stack((
            np.full(zones.size, self.count_1 / max(self.peak, 1.0)),
            np.full(zones.size, elapsed),
            5 * (self.k - self.release_started[zones]),
            self.latest_credit[zones],
            innovation,
            self.load[zones] / self.area[zones],
            comfort_margin[zones],
            self.last_flow[zones] / self.area[zones],
        ))
        self.risk_checks += zones.size
        selected = zones[self._risk_flags(zones, features)]
        if selected.size:
            margin = np.clip(
                self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise[selected],
                self.BASE_MARGIN,
                self.MAX_MARGIN,
            )
            low[selected] = self.comfort[0] + margin
            high[selected] = self.comfort[1] - margin
            self.risk_restored += selected.size
        return low, high, now, engaged

    def _risk_flags(self, zones, features):
        model = self.model
        if model is None:
            return np.zeros(zones.size, dtype=bool)
        logits = features @ np.asarray(model["weights"]) + model["intercept"]
        threshold = model["threshold"]
        return np.isfinite(logits) & (logits >= math.log(threshold / (1.0 - threshold)))

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "occupancy_risk_eligible_zone_steps": self.risk_checks,
            "occupancy_risk_restored_zone_steps": self.risk_restored,
        }
