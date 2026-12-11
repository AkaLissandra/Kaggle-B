# Appended to the registered V1 source for data collection and offline execution.

OCCUPANCY_FEATURES = (
    "occupancy_fraction", "hours_in_comfort", "credited_departure_fraction",
    "thermal_innovation_over_noise", "zone_load_w_per_m2", "comfort_margin_k",
    "airflow_m3_s_per_m2", "relative_zone_area",
)


class CloudVacancyPolicy(FlowMatchedDispatchPolicy):
    """Apply a half-kelvin setback to selected zones still kept comfortable by V1."""

    name = "cloud_vacancy"
    model = None
    boundary_margin_k = 0.5
    occupancy_fraction_max = 0.55
    setback_k = 0.5

    def reset(self):
        super().reset()
        self.risk_checks = 0
        self.risk_restored = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        if not (now and engaged and self.leaving and not self.day_off and not self.sense_dead
                and self.count_1 is not None and self.count_1 > 0):
            return low, high, now, engaged
        occupancy_fraction = self.count_1 / max(self.peak, 1.0)
        if occupancy_fraction > self.occupancy_fraction_max:
            return low, high, now, engaged

        comfort_margin = np.minimum(estimate - self.comfort[0], self.comfort[1] - estimate)
        zones = np.flatnonzero(~self.released & (comfort_margin <= self.boundary_margin_k))
        if not zones.size:
            return low, high, now, engaged

        innovation = np.zeros(zones.size)
        if self.innovation is not None:
            innovation = self.innovation[zones] / np.maximum(self.noise[zones], 0.001)
        features = np.column_stack((
            np.full(zones.size, occupancy_fraction),
            np.full(zones.size, (hour - self.day_start) % 24.0),
            self.departures[zones] / self._capacity(),
            innovation,
            self.load[zones] / self.area[zones],
            comfort_margin[zones],
            self.last_flow[zones] / self.area[zones],
            self.area[zones] / np.median(self.area),
        ))
        self.risk_checks += zones.size
        selected = zones[self._risk_flags(zones, features)]
        low[selected] -= self.setback_k
        high[selected] += self.setback_k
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
            "vacancy_eligible_zone_steps": self.risk_checks,
            "vacancy_setback_zone_steps": self.risk_restored,
        }
