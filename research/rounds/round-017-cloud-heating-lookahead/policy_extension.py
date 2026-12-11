# Appended to the frozen round-016 policy. Inference requires only NumPy.


PACE_MINUTES = (90, 60, 30)
PACE_NAMES = ("baseline", "slow", "fast", "prioritize")
PACE_FEATURES = (
    "minutes_to_comfort", "outside_k", "mean_deficit_k", "max_deficit_k",
    "fraction_below_comfort", "mean_recent_reheat_w_per_m2",
)


def pace_features(policy, obs, minutes):
    reading = policy._zone_temperatures(obs)
    gap = np.maximum(policy.comfort[0] - reading, 0.0)
    outside = [
        policy._kelvin(obs[index], "outside_air_temperature_sensor", 290.0)
        for index in policy.outside_col if index is not None
    ]
    recent_coil = policy.applied[-1][2] if policy.applied else np.zeros_like(gap)
    return np.array([
        minutes, np.median(outside) if outside else 290.0, gap.mean(), gap.max(),
        np.mean(gap > 0.0), np.mean(recent_coil / policy.area),
    ])


class HeatingLookaheadPolicy(EmptyMorningHeatPolicy):
    name = "heating_lookahead"
    model = None
    forced_arm = None
    max_blocks = None

    def reset(self):
        super().reset()
        self.pace_arm = 0
        self.pace_until = -1
        self.pace_blocks = 0

    def choose(self, features):
        if self.forced_arm is not None:
            return self.forced_arm
        if self.model is None or not np.all(np.isfinite(features)):
            return 0
        gains = np.asarray(self.model["weights"]) @ features + self.model["intercept"]
        index = int(np.argmax(gains))
        return index + 1 if gains[index] > self.model["threshold"] else 0

    def get_action(self, obs):
        values = np.asarray(obs, dtype=float).reshape(-1)
        if self.k >= getattr(self, "pace_until", -1):
            self.pace_arm = 0
            self.pace_until = -1
            used = getattr(self, "pace_blocks", 0)
            if self.max_blocks is None or used < self.max_blocks:
                hour, day = self._clock(values)
                minutes = self._hours_to_start(hour, day) * 60
                marker = next((point for point in PACE_MINUTES if abs(minutes - point) < 0.20), None)
                now = self.now_col is not None and values[self.now_col] > 0.5
                if marker is not None and not now:
                    self.pace_arm = self.choose(pace_features(self, values, marker))
                    self.pace_until = self.k + 6
                    self.pace_blocks = used + 1
        return super().get_action(obs)

    def _targets(self, obs, estimate, hour, day):
        low, high, now, engaged = super()._targets(obs, estimate, hour, day)
        arm = getattr(self, "pace_arm", 0)
        if now or not engaged or arm == 0:
            return low, high, now, engaged
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        desired = self.comfort[0] + margin
        gap = np.maximum(desired - estimate, 0.0)
        initial_step = np.maximum(low - estimate, 0.0)
        if arm == 3:
            pace = np.ones(self.nz)
            for group in self.members:
                positive = group[gap[group] > 0.0]
                if positive.size:
                    pace[positive] = np.where(gap[positive] >= np.median(gap[positive]), 1.50, 0.75)
        else:
            pace = (0.65, 1.45)[arm - 1]
        moved = np.minimum(desired, estimate + initial_step * pace)
        target = np.where(gap > 0.0, moved, low)
        changed = int(np.count_nonzero(target != low))
        self.stats["lookahead_changed_zone_steps"] = self.stats.get("lookahead_changed_zone_steps", 0) + changed
        return target, high, now, engaged


class LookaheadSlowArm(HeatingLookaheadPolicy):
    forced_arm = 1
    max_blocks = 1


class LookaheadFastArm(HeatingLookaheadPolicy):
    forced_arm = 2
    max_blocks = 1


class LookaheadPrioritizeArm(HeatingLookaheadPolicy):
    forced_arm = 3
    max_blocks = 1
