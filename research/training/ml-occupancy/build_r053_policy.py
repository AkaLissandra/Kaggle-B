"""Assemble standalone offline-ready research/policies/responsive_ml_arctic_shield.py
from verbatim responsive_ml_graph_denoised.py (R052 3-model LOBO ML stack + floorplan graph +
exact 680-point base dispatch grid) plus Round 053 verified long-horizon Arctic & FP shields:
  1. 2-step thermal-denoised confirmation & rebound revocation shield on Responsive's own
     1-step occupancy credits (keeps base OCC_RELEASE_COLD = 3.0 K, unlocks 6.0 K ONLY after
     t0+1 denoised persistence confirms; revokes sharp rebound glitches).
  2. Inverse-count late-afternoon cold-setback scaling (caps cold release to 4.0 K / 2.0 K
     when count_now <= 6 to guard against the simulator's 1/count_now quadratic regret amplifier).
  3. Surgical post-weekend Arctic deep-freeze mass-aware preheat extension (up to 8.0 h ONLY on
     cold_weather post-weekend slab freeze with mass_gap_med > 5.0 or mass_gap_max > 6.5, with
     per-AHU _dispatch deferral cleanly bypassed during active recovery, leaving Tue-Fri and all
     non-Arctic climates untouched on R052's proven economic p95 lead_scale).
"""
import argparse
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "research/policies/responsive_ml_graph_denoised.py"
OUT = REPO / "research/policies/responsive_ml_arctic_shield.py"

SUFFIX = '''

class ResponsiveMLArcticShieldPolicy(ResponsiveMLGraphDenoisedPolicy):
    """Round 053: R052 3-model causal ML stack (Thermal Denoiser + Floorplan Graph + Eligible-Masked
    Stage-1 & Stage-2 GBDTs) upgraded with long-horizon Arctic & False-Positive Shields:
      1. 2-step thermal-denoised confirmation & rebound revocation on Responsive's own 1-step
         occupancy credits: base OCC_RELEASE_COLD stays safe 3.0 K and only unlocks deep 6.0 K
         after t0+1 confirms both raw and denoised persistence; sharp rebounds are revoked.
      2. Inverse-count late-afternoon cold-setback scaling (count_now <= 6 -> 4.0 K Resp / 2.0 K ML)
         matching the simulator's 1/count_now normalized productivity regret amplification.
      3. Surgical post-weekend Arctic deep-freeze preheat extension (cold_weather + post-weekend +
         slab mass_gap_med > 5.0 or mass_gap_max > 6.5 -> up to 8.0 h preheat with _dispatch
         per-AHU deferral bypassed during recovery), while keeping normal Tue-Fri nights and
         non-Arctic climates on R052's proven economic p95 lead_scale controller.

    Preserves the exact 680-point base dispatch grid plus economizer points.
    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_arctic_shield"
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_COLD_DEEP = 6.0
    POST_WKND_MAX_H = 8.0
    POST_WKND_MASS_THR = 6.5

    def reset(self):
        super().reset()
        self.resp_confirmed = np.zeros(self.nz, dtype=bool)
        self.resp_pending = []
        self.resp_revocations = 0
        self.arctic_mass_ext_steps = 0
        self._arctic_deep_now = False

    def _sense(self, obs):
        prev_dep = self.departures.copy()
        prev_count_1 = self.count_1

        super()._sense(obs)

        if self.sense_dead or self.day_off or (self.count_1 == 0.0 and prev_count_1 == 0.0):
            self.resp_confirmed.fill(False)
            self.resp_pending = []
            return

        new_resp = self.departures - prev_dep
        has_new = bool(np.any(new_resp > 0))
        sig = self._get_sig()
        surp_now = None
        surp_den_now = None
        if (
            (self.resp_pending or has_new)
            and self.innovation is not None
            and self.sensitivity is not None
            and sig is not None
            and sig > 1e-3
        ):
            hour, _ = self._clock(obs)
            surp_now = self._compute_surprise(self.innovation, self.sensitivity) / sig
            th_hat = self._predict_thermal_resid(obs, hour)
            surp_den_now = self._compute_surprise(self.innovation - th_hat, self.sensitivity) / sig

        # 1. Verify pending Responsive 1-step credits at t0+1 using raw + thermal-denoised persistence
        if self.resp_pending and surp_now is not None and surp_den_now is not None:
            cap = self._capacity()
            for z, delta, p0_z, p0_d_z in self.resp_pending:
                p1_z = float(surp_now[z])
                p1_d_z = float(surp_den_now[z])
                ps2_z = 0.84 * (p0_z + min(p1_z, 0.35))
                ps2_d_z = 0.84 * (p0_d_z + min(p1_d_z, 0.35))
                if (p1_z < -0.45 and ps2_d_z < 0.40) or (ps2_z < 0.25 and ps2_d_z < 0.30):
                    self.departures[z] = max(0, int(self.departures[z]) - delta)
                    self.released[z] = bool(self.departures[z] >= cap)
                    self.resp_confirmed[z] = False
                    self.resp_revocations += 1
                elif ps2_z >= 0.55 and ps2_d_z >= 0.45 and p1_z >= -0.25:
                    if self.released[z]:
                        self.resp_confirmed[z] = True
            self.resp_pending = []

        # 2. Queue newly credited Responsive zones for t0+1 verification
        if has_new and surp_now is not None and surp_den_now is not None:
            for z in np.flatnonzero(new_resp > 0):
                zi = int(z)
                self.resp_pending.append((zi, int(new_resp[zi]), float(surp_now[zi]), float(surp_den_now[zi])))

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

        mass_gap_med = 0.0
        mass_gap_max = 0.0
        cold_gap = float(np.max(np.maximum(comfort_low - estimate, 0.0)))
        if self.mass is not None:
            mg = np.maximum(comfort_low - self.mass, 0.0)
            mass_gap_med = float(np.median(mg))
            mass_gap_max = float(np.max(mg))

        # Strictly isolate post-weekend deep Arctic slab freeze (NEVER fires on normal Tue-Fri nights)
        is_post_weekend = (day == 0 and hour < self.day_start) or (day == 6 and hour >= 20.0)
        arctic_deep = (
            self.cold_weather
            and is_post_weekend
            and (mass_gap_med > 5.0 or mass_gap_max > self.POST_WKND_MASS_THR)
        )
        self._arctic_deep_now = arctic_deep

        if self.cold_weather:
            self.LEAD_HOURS_PER_K = 0.11 if arctic_deep else 0.08
            self.LEAD_MIN_HOURS = 0.50
            if arctic_deep:
                self.LEAD_MAX_HOURS = min(self.POST_WKND_MAX_H, 3.0 + 1.15 * max(0.0, mass_gap_max - 5.0))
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
            elif self.daily_outside is not None and self.daily_outside < 285.0 and cold_gap > 1.5:
                target_t = 350.0 if self.daily_outside < 273.15 else 340.0
                est_lead = float(
                    np.clip(
                        (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * cold_gap) * self.lead_scale,
                        self.LEAD_MIN_HOURS,
                        self.LEAD_MAX_HOURS,
                    )
                )
                heat_hrs = max(0.0, (target_t - water) / 30.0) + 0.10
                if wait <= est_lead + heat_hrs:
                    self._precharge = True
                    self._precharge_temp = target_t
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

        # Economic p95 lead_scale controller on heating/cool days (protects Arctic floor 0.70,
        # prevents Monday ratcheting, keeps non-Arctic cool days on proven [0.50, 1.80])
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

        # Dual-tier confirmed occupancy release + inverse-count safety shield
        if now_out and engaged and self.leaving and not self.sense_dead and not self.day_off:
            count_now = float(obs[self.count_col]) if self.count_col is not None else 999.0
            deep_resp = self.released & self.resp_confirmed
            if np.any(deep_resp):
                resp_cold = 4.0 if count_now <= 6.0 else self.OCC_RELEASE_COLD_DEEP
                low = np.where(deep_resp, self.comfort[0] - resp_cold, low)
            ml_gone = (
                ~self.released
                & ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= self._capacity())
            )
            if np.any(ml_gone):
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

        # Cooling-only dawn + extended low-count comfort cushion (> 296 K)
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

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        # Bypass per-AHU pre-recovery deferral during active post-weekend Arctic deep freeze
        if self._arctic_deep_now:
            saved_wait = self.recovery_wait
            self.recovery_wait = None
            plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
            self.recovery_wait = saved_wait
            return plan
        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "resp_revocations": self.resp_revocations,
            "arctic_mass_ext_steps": self.arctic_mass_ext_steps,
        }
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
