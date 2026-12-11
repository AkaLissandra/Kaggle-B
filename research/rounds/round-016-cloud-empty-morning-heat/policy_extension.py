# Appended to V1 for self-contained Kaggle inference.


class EmptyMorningHeatPolicy(FlowMatchedDispatchPolicy):
    """Allow a small heating setback when the first arrivals have not occurred."""

    name = "empty_morning_heat"

    def reset(self):
        super().reset()
        self.empty_morning_samples = 0

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.morning_adjusted = None
        if not now:
            self.empty_morning_samples = 0
            return low, high, now, engaged

        elapsed_minutes = round((hour - self.day_start) % 24.0 * 60)
        if not engaged or elapsed_minutes >= 60 or self.count_col is None:
            return low, high, now, engaged
        count = obs[self.count_col]
        if not np.isfinite(count) or count != 0.0:
            self.empty_morning_samples = -1
            return low, high, now, engaged
        if self.empty_morning_samples < 0:
            return low, high, now, engaged

        self.empty_morning_samples += 1
        if self.empty_morning_samples < 6 or elapsed_minutes < 25:
            return low, high, now, engaged
        outside = [
            self._kelvin(obs[index], "outside_air_temperature_sensor", 290.0)
            for index in self.outside_col if index is not None
        ]
        if not outside or np.median(outside) > 285.15:
            return low, high, now, engaged

        setback_low = np.minimum(low, self.comfort[0] - 0.40)
        self.morning_adjusted = setback_low < low
        adjusted = int(np.count_nonzero(self.morning_adjusted))
        self.stats["morning_relief_zone_steps"] = self.stats.get("morning_relief_zone_steps", 0) + adjusted
        self.stats["morning_setback_steps"] = self.stats.get("morning_setback_steps", 0) + int(adjusted > 0)
        return setback_low, high, now, engaged
