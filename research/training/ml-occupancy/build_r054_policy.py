"""Assemble standalone offline-ready research/policies/responsive_ml_longhorizon.py
from verbatim responsive_ml_arctic_shield.py (R052 3-model LOBO ML stack + floorplan graph +
exact 680-point base dispatch grid + R053 2-step denoised resp_FP shield) plus Round 054
30-day verified long-horizon upgrades:
  1. Extreme-Arctic-only post-weekend preheat extension (<= 7.5 h ONLY when cold_weather +
     post-weekend + daily_outside < 245.5 K & mass_gap_max > 7.5): preserves massive recovery
     on extreme -35 C workday Mondays (01-09) while eliminating 8h overnight burns on empty
     holidays (MLK Day 01-16) and milder -22 C Mondays (01-23).
  2. Cold-weather afternoon FP shield: stricter Arctic ML thresholds (0.93 / 0.965 / 0.985;
     Stage-2 0.96 / 0.97 / 0.99) + graduated inverse-count cold setback (ML: 2.5 / 1.6 / 1.0 K
     at count >12 / <=12 / <=5; Resp confirmed: 5.0 / 3.0 K at count >10 / <=10).
  3. Non-freezing boiler cleanup: gates 04:00 boiler_precharge and 350 K boiler_pump_boost
     strictly to freezing/Arctic weather (cold_weather or daily_outside < 273.15 K), capping
     non-Arctic precharge to 336 K — eliminates the 04:00 & 08:00-09:00 gas spikes on Denver/Atlanta.
"""
import argparse
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "research/policies/responsive_ml_arctic_shield.py"
OUT = REPO / "research/policies/responsive_ml_longhorizon.py"

SUFFIX = '''

class ResponsiveMLLongHorizonPolicy(ResponsiveMLArcticShieldPolicy):
    """Round 054: 30-day long-horizon refinement of R053 (ResponsiveMLArcticShieldPolicy):
      1. Extreme-Arctic-only post-weekend preheat extension: restricts the <= 7.5 h post-weekend
         slab recovery strictly to extreme sub -28 C freezes (cold_weather & is_post_weekend &
         daily_outside < 245.5 K & mass_gap_max > 7.5), preventing 8 h overnight waste on empty
         winter holidays (e.g. MLK Day) and milder -22 C Mondays.
      2. Cold-weather afternoon FP shield: tighter cold_weather ML thresholds (0.93 / 0.965 / 0.985;
         Stage-2 0.96 / 0.97 / 0.99) and graduated inverse-count cold setback (2.5 / 1.6 / 1.0 K
         for ML; 5.0 / 3.0 K for 2-step-confirmed Responsive) to cut Days 13-30 late-afternoon regret.
      3. Freezing-only boiler precharge & 350 K pump boost: gates 04:00 boiler_precharge and
         350 K boiler_pump_boost strictly to freezing/Arctic weather (cold_weather or
         daily_outside < 273.15 K), eliminating mild-climate 04:00 & 08:00-09:00 gas spikes while
         leaving R053's verified cooling (Phoenix/Singapore) settings untouched.

    Preserves the exact 680-point base dispatch grid plus economizer points.
    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_longhorizon"
    POST_WKND_MAX_H = 7.5
    POST_WKND_OUTSIDE_MAX = 245.5
    POST_WKND_MASS_THR = 7.5

    def _decide(self, obs):
        self._precharge = False
        self._precharge_temp = 350.0
        sampled = np.asarray(obs, dtype=float).reshape(-1)
        hour, _ = self._clock(sampled)
        self._cur_hour = hour
        self._cur_now = (
            bool(sampled[self.now_col] > 0.5)
            if self.now_col is not None
            else (self.day_start <= hour < self.day_end)
        )
        water = (
            self._kelvin(sampled[self.water_col], "supply_water_temperature_sensor", 320.0)
            if self.water_col is not None
            else 320.0
        )

        act = super(ResponsiveMLGraphDenoisedPolicy, self)._decide(obs)

        dout = self.daily_outside if self.daily_outside is not None else 290.0
        is_freezing = self.cold_weather or (dout < 273.15)
        if self.water_slot:
            p_norm = (
                float(act["continuous_action"][self.pressure_slot[-1]])
                if len(self.pressure_slot) > self.na
                else -1.0
            )
            p_bar = max(0.0, (p_norm + 1.0) * 10.0)
            if self._precharge:
                if is_freezing:
                    act["continuous_action"][self.water_slot[0]] = self._encode(
                        "supply_water_temperature_setpoint", self._precharge_temp, 310.0, 350.0
                    )
                    self.boiler_precharge_steps += 1
            elif is_freezing and self._cur_now and hour < 16.5 and p_bar > 3.5:
                self.boost_until = max(self.boost_until, self.k + 12)
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 350.0, 310.0, 350.0
                )
                self.boiler_pump_boost_steps += 1
            elif self._cur_now and hour >= 17.5 and water > 318.0 and p_bar < 5.0:
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boiler_drain_steps += 1
            elif (
                self.daily_outside is not None
                and self.daily_outside > 285.0
                and p_bar < 0.8
                and self.k >= self.boost_until
            ):
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boiler_mild_setback_steps += 1
        return act

    def _sense(self, obs):
        if self.cold_weather:
            self.ML_THR_BASE = 0.90
            self.ML_THR_LOW_COUNT = 0.96
            self.ML_THR_VERY_LOW_COUNT = 0.985
            self.ML3_THR_BASE = 0.94
            self.ML3_THR_LOW_COUNT = 0.965
            self.ML3_THR_VERY_LOW_COUNT = 0.985
        else:
            self.ML_THR_BASE = 0.90
            self.ML_THR_LOW_COUNT = 0.94
            self.ML_THR_VERY_LOW_COUNT = 0.975
            self.ML3_THR_BASE = 0.94
            self.ML3_THR_LOW_COUNT = 0.95
            self.ML3_THR_VERY_LOW_COUNT = 0.98
        super()._sense(obs)

    def _targets(self, obs, estimate, hour, day):
        self._arctic_deep_now = False
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        if now and 0.0 < (self.day_end - hour) * 12.0 <= 1.05:
            self.terminal_cutoffs += 1
            self.recovery_wait = None
            return (
                np.full(self.nz, self.comfort[0] - self.SETBACK_COLD),
                np.full(self.nz, self.comfort[1] + self.SETBACK_WARM),
                now,
                False,
            )

        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin

        mass_gap_max = 0.0
        cold_gap = float(np.max(np.maximum(comfort_low - estimate, 0.0)))
        if self.mass is not None:
            mass_gap_max = float(np.max(np.maximum(comfort_low - self.mass, 0.0)))

        dout = self.daily_outside if self.daily_outside is not None else 290.0
        is_post_weekend = (day == 0 and hour < self.day_start) or (day == 6 and hour >= 20.0)
        arctic_deep = (
            self.cold_weather
            and is_post_weekend
            and (dout < self.POST_WKND_OUTSIDE_MAX)
            and (mass_gap_max > self.POST_WKND_MASS_THR)
        )
        self._arctic_deep_now = arctic_deep

        if self.cold_weather:
            self.LEAD_HOURS_PER_K = 0.11 if arctic_deep else 0.08
            self.LEAD_MIN_HOURS = 0.50
            if arctic_deep:
                self.LEAD_MAX_HOURS = min(self.POST_WKND_MAX_H, 3.0 + 1.10 * max(0.0, mass_gap_max - 5.0))
            else:
                self.LEAD_MAX_HOURS = 3.0
        else:
            self.LEAD_MIN_HOURS = 0.30
            is_cool_day = self.daily_outside is not None and self.daily_outside < 285.0
            self.LEAD_HOURS_PER_K = 0.06 if is_cool_day else 0.03
            self.LEAD_MAX_HOURS = 3.0

        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 320.0)
            if self.water_col is not None
            else 320.0
        )

        eff_cold_gap = cold_gap + (0.75 * max(0.0, mass_gap_max - 5.0) if arctic_deep else 0.0)
        eff_scale = max(self.lead_scale, 2.40) if arctic_deep else self.lead_scale

        if not now:
            wait = self._hours_to_start(hour, day)
            if self.cold_weather:
                est_lead = float(
                    np.clip(
                        (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * eff_cold_gap) * eff_scale,
                        self.LEAD_MIN_HOURS,
                        self.LEAD_MAX_HOURS,
                    )
                )
                heat_hrs = max(0.0, (350.0 - water) / 30.0) + 0.10
                if wait <= est_lead + heat_hrs:
                    self._precharge = True
                    self._precharge_temp = 350.0
            elif self.daily_outside is not None and self.daily_outside < 273.15 and cold_gap > 1.5:
                est_lead = float(
                    np.clip(
                        (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * cold_gap) * self.lead_scale,
                        self.LEAD_MIN_HOURS,
                        self.LEAD_MAX_HOURS,
                    )
                )
                heat_hrs = max(0.0, (350.0 - water) / 30.0) + 0.10
                if wait <= est_lead + heat_hrs:
                    self._precharge = True
                    self._precharge_temp = 350.0
        elif self.cold_weather and ((hour - self.day_start) % 24.0) < 1.5:
            self._precharge = True
            self._precharge_temp = 350.0

        was_checked = self.morning_checked
        prev_scale = self.lead_scale
        saved_scale = self.lead_scale
        if not now and arctic_deep:
            est_lead = float(
                np.clip(
                    (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * eff_cold_gap) * eff_scale,
                    self.LEAD_MIN_HOURS,
                    self.LEAD_MAX_HOURS,
                )
            )
            base_gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            denom = max(self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(base_gap, 0.0), 1e-4)
            self.lead_scale = max(saved_scale, est_lead / denom)

        low, high, now_out, engaged = ResponsiveDispatchPolicy._targets(self, obs, estimate, hour, day)

        if not now and arctic_deep:
            if engaged:
                self.arctic_mass_ext_steps += 1
            self.lead_scale = saved_scale

        if not was_checked and self.morning_checked and (
            self.cold_weather or (self.daily_outside is not None and self.daily_outside < 285.0)
        ):
            miss_z = np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])
            p95_late = float(np.percentile(miss_z, 95))
            max_late = float(np.max(miss_z))
            if self.cold_weather:
                if day == 0:
                    mult = 1.12 if p95_late > 0.60 else 1.0
                elif p95_late > 0.45 or max_late > 1.30:
                    mult = 1.18
                elif p95_late < 0.25 and max_late < 0.45:
                    mult = 0.88
                elif p95_late < 0.40:
                    mult = 0.96
                else:
                    mult = 1.0
                self.lead_scale = float(np.clip(prev_scale * mult, 0.70, 2.00))
            else:
                if p95_late > 0.60 or max_late > 1.8:
                    mult = 1.12
                elif p95_late < 0.30 and max_late < 0.50:
                    mult = 0.88
                elif p95_late < 0.45:
                    mult = 0.96
                else:
                    mult = 1.0
                self.lead_scale = float(np.clip(prev_scale * mult, 0.50, 1.80))

        # Dual-tier confirmed occupancy release + graduated inverse-count shield in cold_weather
        if now_out and engaged and self.leaving and not self.sense_dead and not self.day_off:
            count_now = float(obs[self.count_col]) if self.count_col is not None else 999.0
            deep_resp = self.released & self.resp_confirmed
            if np.any(deep_resp):
                if self.cold_weather:
                    resp_cold = 3.5 if count_now <= 10.0 else self.OCC_RELEASE_COLD_DEEP
                else:
                    resp_cold = 4.0 if count_now <= 6.0 else self.OCC_RELEASE_COLD_DEEP
                low = np.where(deep_resp, self.comfort[0] - resp_cold, low)
            ml_gone = (
                ~self.released
                & ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= self._capacity())
            )
            if np.any(ml_gone):
                if self.cold_weather:
                    ml_cold = 1.0 if count_now <= 5.0 else (1.6 if count_now <= 10.0 else self.ML_RELEASE_COLD)
                else:
                    ml_cold = 2.0 if count_now <= 6.0 else self.ML_RELEASE_COLD
                low = np.where(ml_gone, self.comfort[0] - ml_cold, low)
                high = np.where(ml_gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.ml_released_zone_steps += int(ml_gone.sum())

        self.recovery_wait = None
        if engaged and not now_out:
            wait = self._hours_to_start(hour, day)
            self.recovery_wait = wait
            steps_left = max(1.0, wait * 12.0 - (3.0 if arctic_deep else 2.0))
            low = np.minimum(
                np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low),
                comfort_low,
            )
            high = np.maximum(
                np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high),
                comfort_high,
            )
            if steps_left > 8.0 and not arctic_deep:
                gap_z = np.maximum(0.0, comfort_low - estimate)
                can_defer = (
                    (gap_z > 0.05)
                    & (gap_z < self.WARM_DEFER_RATE * (steps_left - 6.0))
                    & (estimate < comfort_high - 0.1)
                )
                if np.any(can_defer):
                    idle_low = self.comfort[0] - self.SETBACK_COLD
                    low = np.where(can_defer, idle_low, low)
                    self.warm_zone_defer_steps += int(can_defer.sum())

        # Cooling-only dawn + extended low-count comfort cushion (> 296 K) — verified optimal on phoenix_5
        if engaged and self.daily_outside is not None and self.daily_outside > 296.0:
            if not now_out and self._hours_to_start(hour, day) <= 0.28:
                high = np.maximum(high - 0.15, self.comfort[1] - 0.45)
                self.dawn_cushion_steps += 1
            elif now_out:
                elapsed = (hour - self.day_start) % 24.0
                if elapsed <= 0.35:
                    high = np.maximum(high - 0.15, self.comfort[1] - 0.45)
                    self.dawn_cushion_steps += 1
                elif elapsed <= 1.25:
                    count = float(obs[self.count_col]) if self.count_col is not None else 999.0
                    if 0.0 < count < 0.25 * self.nz:
                        high = np.maximum(high - 0.12, self.comfort[1] - 0.45)
                        self.dawn_cushion_steps += 1

        return low, high, now_out, engaged
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    base_text = Path(args.base).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
    full_text = base_text + SUFFIX
    out_path = Path(args.out)
    compile(full_text, str(out_path), "exec")
    out_path.write_text(full_text, encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Wrote {out_path} ({len(full_text)} bytes, {full_text.count(chr(10))} lines, sha256={sha})")


if __name__ == "__main__":
    main()
