# Appended to the registered V1 source to make a standalone Kaggle policy.


class MorningHeatBufferPolicy(FlowMatchedDispatchPolicy):
    """Let zones coast when recent conditions can sustain nominal comfort."""

    name = "morning_heat_buffer"
    reallocates_heat = False

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        self.morning_adjusted = None
        if not engaged or not self.applied:
            return low, high, now, engaged

        if now:
            in_window = (hour - self.day_start) % 24.0 < 3.0
        else:
            in_window = self._hours_to_start(hour, day) <= 1.5
        if not in_window:
            return low, high, now, engaged

        outside = [
            self._kelvin(obs[index], "outside_air_temperature_sensor", 290.0)
            for index in self.outside_col if index is not None
        ]
        if not outside or np.median(outside) > 285.15:
            return low, high, now, engaged

        flow, supply = self.applied[-1][:2]
        mass = self.mass + self.MASS_RATE * (estimate - self.mass)
        tie = self.coupling + flow
        pull = self.coupling * mass + self._mode_load(now) + flow * supply
        decay = 1.0 / (1.0 + self.gain * tie)
        stable = np.divide(pull, tie)
        first = stable + decay * (estimate - stable)
        after_six = stable + decay ** 6 * (estimate - stable)

        comfort_floor = self.comfort[0]
        safe_floor = comfort_floor + 0.02
        safe = np.minimum(np.minimum(estimate, first), after_six) >= safe_floor
        relief = np.where(safe, np.clip(low - np.maximum(first, safe_floor), 0.0, 0.15), 0.0)

        boost = np.zeros_like(relief)
        if self.reallocates_heat and np.any(relief > 0.0):
            at_risk = (estimate <= comfort_floor + 0.15) & (low >= comfort_floor - 0.5)
            proposed = np.where(
                at_risk,
                np.minimum(np.clip(0.25 * (comfort_floor - 0.25 - after_six), 0.0, 0.12), high - low),
                0.0,
            )
            watts_per_kelvin = 1.0 / self.gain + tie
            for group in self.members:
                available = 0.5 * float(np.dot(relief[group], watts_per_kelvin[group]))
                requested = float(np.dot(proposed[group], watts_per_kelvin[group]))
                if available > 0.0 and requested > 0.0:
                    boost[group] = proposed[group] * min(1.0, available / requested)

        if np.any(relief > 0.0):
            self.morning_adjusted = (relief > 0.0) | (boost > 0.0)
            self.stats["morning_relief_zone_steps"] = (
                self.stats.get("morning_relief_zone_steps", 0) + int(np.count_nonzero(relief))
            )
            self.stats["morning_boost_zone_steps"] = (
                self.stats.get("morning_boost_zone_steps", 0) + int(np.count_nonzero(boost))
            )
        return low - relief + boost, high, now, engaged


class MorningHeatRedistributionPolicy(MorningHeatBufferPolicy):
    """Use some of the saved thermal demand for at-risk zones on the same AHU."""

    name = "morning_heat_redistribution"
    reallocates_heat = True
