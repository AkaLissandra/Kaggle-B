"""Assemble standalone offline-ready research/policies/responsive_ml_hybrid.py
from verbatim responsive_dispatch.py + verified Round 040 GBDT weights."""
import base64
import json
import textwrap
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "research/policies/responsive_dispatch.py"
MODEL = REPO / "research/rounds/round-040-ml-hybrid-dispatch/gbdt-model.json"
OUT = REPO / "research/policies/responsive_ml_hybrid.py"

model_bytes = MODEL.read_bytes()
b64_blob = base64.b64encode(zlib.compress(model_bytes, 9)).decode("ascii")
wrapped = "\n".join(f'        "{chunk}"' for chunk in textwrap.wrap(b64_blob, 100))

SUFFIX = '''

import base64 as _b64
import json as _json
import zlib as _zlib


class ResponsiveMLHybridPolicy(ResponsiveDispatchPolicy):
    """Hybrid physics + physics-guarded 2-step thermal-persistence GBDT departure attribution,
    AHUs-OFF boiler pre-charge, pump-optimal boost & late-day tank drain, mild-weather 310 K
    boiler setback, universal adaptive lead time with per-AHU pre-recovery deferral,
    cooling-only dawn comfort cushion, 18:55 terminal cutoff, and exact R032 static pressure trim.

    Preserves the exact 680-point base dispatch grid plus economizer points.
    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_hybrid"
    HOT_WATER_ACTIVE = 320.0
    HOT_WATER_IDLE = 310.0
    ML_THR_BASE = 0.88
    ML_THR_LOW_COUNT = 0.94
    ML_THR_VERY_LOW_COUNT = 0.975
    ML_PERSIST2_MIN = 0.55
    ML_PERSIST2_MAX = 1.65
    ML_ZNP_MAX = 0.65
    ML_SPREAD0_MAX = 0.40
    ML_PEAK_FRAC_MIN = 0.50
    ML_MODEL_ZLIB_B64 = (
__WRAPPED__
    )

    def __init__(self, building_meta_data, action_spec=None):
        self._ml_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_MODEL_ZLIB_B64)).decode("utf-8"))
        super().__init__(building_meta_data, action_spec)
        self._ahu_sizes = np.array(
            [self.members[self.zone_ahu[z]].size for z in range(self.nz)], dtype=float
        )
        self._area_log = np.log(np.maximum(self.area, 4.0) / 120.0)
        self._ahu_size_log = np.log(np.maximum(self._ahu_sizes, 1.0))

    def reset(self):
        super().reset()
        self.ml_departures = np.zeros(self.nz, dtype=int)
        self.ml_invalid = np.zeros(self.nz, dtype=bool)
        self.ml_pending = None
        self._load_before_obs = np.zeros(self.nz)
        self._q_hvac_now = np.zeros(self.nz)
        self._prev_q_hvac = np.zeros(self.nz)
        self.recovery_wait = None
        self._precharge = False
        self._precharge_temp = 350.0
        self._cur_hour = 6.0
        self._cur_now = False
        # Diagnostics
        self.ml_credits = 0
        self.ml_released_zone_steps = 0
        self.ml_contradictions = 0
        self.terminal_cutoffs = 0
        self.static_pressure_trims = 0
        self.fan_savings_estimated_wh = 0.0
        self.boiler_precharge_steps = 0
        self.boiler_pump_boost_steps = 0
        self.boiler_drain_steps = 0
        self.boiler_mild_setback_steps = 0
        self.ahu_deferral_steps = 0
        self.dawn_cushion_steps = 0

    def _compute_surprise(self, innovation, sensitivity):
        raw = -innovation / (self.PERSON_W * sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        return surprise

    def _predict_ml_probs(self, X):
        n = X.shape[0]
        model = self._ml_model
        raw = np.full(n, model["init"], dtype=np.float64)
        lr = model["lr"]
        for tr in model["trees"]:
            f = tr["f"]
            th = tr["t"]
            lf = tr["l"]
            rg = tr["r"]
            val = tr["v"]
            for i in range(n):
                node = 0
                while lf[node] != -1:
                    if X[i, f[node]] <= th[node]:
                        node = lf[node]
                    else:
                        node = rg[node]
                raw[i] += lr * val[node]
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))

    def _observe(self, reading):
        self._load_before_obs = self.load.copy()
        super()._observe(reading)
        if len(self.applied) >= 2 and self.seen is not None:
            rec = self.applied[-2]
            self._q_hvac_now = rec[2] + rec[0] * (rec[1] - self.seen)
        else:
            self._q_hvac_now = np.zeros(self.nz)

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

        act = super()._decide(obs)

        if self.water_slot:
            p_norm = (
                float(act["continuous_action"][self.pressure_slot[-1]])
                if len(self.pressure_slot) > self.na
                else -1.0
            )
            p_bar = max(0.0, (p_norm + 1.0) * 10.0)
            if self._precharge:
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self._precharge_temp, 310.0, 350.0
                )
                self.boiler_precharge_steps += 1
            elif self._cur_now and hour < 16.5 and p_bar > 3.5:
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
        prev_count_1 = self.count_1
        prev_count_2 = self.count_2
        prev_cred = self.stats["departures_credited"]
        load_after = self.load.copy()
        q_hvac = self._q_hvac_now

        super()._sense(obs)

        if self.sense_dead or self.day_off or (self.count_1 == 0.0 and prev_count_1 == 0.0):
            self.ml_departures.fill(0)
            self.ml_invalid.fill(False)
            self.ml_pending = None
            self._prev_q_hvac = q_hvac.copy()
            return

        resp_credited_now = self.stats["departures_credited"] > prev_cred
        sig = float(np.median(self.samples)) if len(self.samples) >= self.OCC_MIN_SAMPLES else None
        surp_now = None
        if self.innovation is not None and self.sensitivity is not None and sig is not None and sig > 1e-3:
            surp_now = self._compute_surprise(self.innovation, self.sensitivity) / sig

        step_dep_now = float(
            max(0.0, (prev_count_2 - prev_count_1) if (prev_count_1 is not None and prev_count_2 is not None) else 0.0)
        )
        capacity = self._capacity()
        count_now = float(obs[self.count_col]) if self.count_col is not None else 0.0

        # 1. Finalize pending uncredited departure event from t0 using strictly causal t0+1 confirmation
        if self.ml_pending is not None:
            ev = self.ml_pending
            self.ml_pending = None
            if surp_now is not None and self.leaving and not self.day_off:
                p0 = ev["p0"]
                p1 = surp_now
                p1_cap = np.minimum(p1, 0.35)
                persist2 = 0.84 * (p0 + p1_cap)

                ld2_raw = (ev["load_before0"] - load_after) / (self.PERSON_W * ev["sig0"])
                ld2 = ld2_raw - np.median(ld2_raw)
                for grp in self.members:
                    if grp.size >= 4:
                        ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])

                spread0 = ev["spread0"]
                spread_p2 = 1.4826 * float(np.median(np.abs(persist2)))
                moved = ev["moved"]
                nz = self.nz
                cut_idx = min(moved, nz - 1)
                ord0 = np.argsort(-p0)
                ord2 = np.argsort(-persist2)
                cut0 = float(p0[ord0[cut_idx]])
                cut2 = float(persist2[ord2[cut_idx]])
                top0 = np.zeros(nz, dtype=bool)
                top0[ord0[:moved]] = True
                top2 = np.zeros(nz, dtype=bool)
                top2[ord2[:moved]] = True

                hvac_jump1 = np.clip(np.abs(q_hvac - ev["q_hvac0"]) / 70.0, 0.0, 50.0)
                count_frac = count_now / max(self.peak, 1.0)
                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)

                cand_zones = []
                feats = []
                cand_ps2 = []
                cand_znp = []
                for z in range(nz):
                    if self.released[z] or self.ml_invalid[z] or cur_rem[z] <= 0:
                        continue
                    p0_z = float(p0[z])
                    ps2_z = float(persist2[z])
                    if p0_z < 0.20 and ps2_z < 0.25:
                        continue
                    p1_z = float(p1[z])
                    reb1 = float(np.clip(p1_z / max(p0_z, 0.25), -3.0, 3.0))
                    z0 = float(np.clip(p0_z / max(spread0, 0.04), -10.0, 50.0))
                    zp2 = float(np.clip(ps2_z / max(spread_p2, 0.04), -10.0, 50.0))
                    n2 = max(1.0, round(ps2_z))
                    znp_z = float(ev["zone_noise_person"][z])
                    cand_zones.append(z)
                    cand_ps2.append(ps2_z)
                    cand_znp.append(znp_z)
                    feats.append([
                        p0_z, z0, float(top0[z]), float(p0_z - cut0), float(spread0),
                        float(ev["hvac_jump0"][z]), znp_z,
                        float(moved / nz), float(math.log1p(moved)), float(cur_rem[z]),
                        float(self._area_log[z]), float(count_frac), float(self._ahu_size_log[z]),
                        p1_z, ps2_z, reb1, zp2, float(top2[z]),
                        float(ps2_z - cut2), float(abs(ps2_z - n2)), float(abs(ps2_z - 1.0)),
                        float(spread_p2), float(hvac_jump1[z]), float(min(step_dep_now, 10.0)),
                        float(np.clip(ld2[z], -5.0, 5.0)),
                    ])

                if feats:
                    X_cand = np.asarray(feats, dtype=np.float32)
                    probs = self._predict_ml_probs(X_cand)
                    if count_now < 5.0:
                        thr = self.ML_THR_VERY_LOW_COUNT
                    elif count_now < 12.0:
                        thr = self.ML_THR_LOW_COUNT
                    else:
                        thr = self.ML_THR_BASE
                    order = np.argsort(-probs)
                    credited_here = 0
                    for idx in order:
                        if credited_here >= moved or probs[idx] < thr:
                            break
                        if not (self.ML_PERSIST2_MIN <= cand_ps2[idx] <= self.ML_PERSIST2_MAX):
                            continue
                        if cand_znp[idx] > self.ML_ZNP_MAX:
                            continue
                        z = cand_zones[int(idx)]
                        if self.departures[z] + self.ml_departures[z] < capacity:
                            self.ml_departures[z] += 1
                            self.ml_credits += 1
                            credited_here += 1

        # 2. Enforce strict capacity & building-wide conservation consistency
        total_dep = self.departures + self.ml_departures
        over = total_dep > capacity
        if np.any(over):
            self.ml_invalid |= over
            self.ml_departures[over] = 0
            self.ml_contradictions += int(over.sum())
            total_dep = self.departures + self.ml_departures
        if self.ml_departures.any():
            remaining_slots = int(np.maximum(0, capacity - total_dep).sum())
            if remaining_slots < int(round(count_now)):
                self.ml_departures.fill(0)
                self.ml_contradictions += 1

        # 3. Queue new uncredited daytime departure event for 1-step causal confirmation
        hour, _ = self._clock(obs)
        if (
            prev_count_1 is not None
            and prev_count_2 is not None
            and prev_count_1 < prev_count_2
            and not resp_credited_now
            and int(hour) < int(self.day_end)
            and surp_now is not None
            and self.peak >= self.ML_PEAK_FRAC_MIN * self.nz
        ):
            moved = int(round(prev_count_2 - prev_count_1))
            p0 = surp_now.copy()
            spread0 = 1.4826 * float(np.median(np.abs(p0)))
            if np.isfinite(spread0) and spread0 <= self.ML_SPREAD0_MAX:
                hvac_jump0 = np.clip(np.abs(q_hvac - self._prev_q_hvac) / 70.0, 0.0, 50.0)
                znp = np.clip(self.noise / np.maximum(self.PERSON_W * self.sensitivity * sig, 1e-4), 0.0, 10.0)
                self.ml_pending = {
                    "p0": p0,
                    "spread0": spread0,
                    "moved": moved,
                    "sig0": sig,
                    "hvac_jump0": hvac_jump0,
                    "q_hvac0": q_hvac.copy(),
                    "load_before0": self._load_before_obs.copy(),
                    "zone_noise_person": znp,
                }

        self._prev_q_hvac = q_hvac.copy()

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        # 18:55 terminal cutoff (action effects appear at 19:00 eco transition)
        if now and 0.0 < (self.day_end - hour) * 12.0 <= 1.05:
            self.terminal_cutoffs += 1
            self.recovery_wait = None
            return (
                np.full(self.nz, self.comfort[0] - self.SETBACK_COLD),
                np.full(self.nz, self.comfort[1] + self.SETBACK_WARM),
                now,
                False,
            )

        # Universal adaptive lead parameters
        if self.cold_weather:
            self.LEAD_HOURS_PER_K = 0.08
        else:
            self.LEAD_MIN_HOURS = 0.30
            is_cool_day = self.daily_outside is not None and self.daily_outside < 285.0
            self.LEAD_HOURS_PER_K = 0.06 if is_cool_day else 0.03

        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 320.0)
            if self.water_col is not None
            else 320.0
        )

        # Boiler tank pre-charge while AHUs stay OFF (zero cold ventilation intake during tank heat-up)
        if not now:
            wait = self._hours_to_start(hour, day)
            cold_gap = float(np.max(np.maximum(self.comfort[0] + margin - estimate, 0.0)))
            if self.cold_weather:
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

        low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)

        # Dual-band ML vacancy release during occupied afternoon
        if now_out and engaged and self.leaving and not self.sense_dead and not self.day_off:
            ml_gone = (
                ~self.released
                & ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= self._capacity())
            )
            if np.any(ml_gone):
                low = np.where(ml_gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(ml_gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.ml_released_zone_steps += int(ml_gone.sum())

        # Tighter pre-recovery ramp (finish 2 steps before start instead of 3) + per-AHU deferral wait
        self.recovery_wait = None
        if engaged and not now_out:
            wait = self._hours_to_start(hour, day)
            self.recovery_wait = wait
            comfort_low = self.comfort[0] + margin
            comfort_high = self.comfort[1] - margin
            steps_left = max(1.0, wait * 12.0 - 2.0)
            low = np.minimum(
                np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low),
                comfort_low,
            )
            high = np.maximum(
                np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high),
                comfort_high,
            )

        # Cooling-only dawn low-count comfort cushion (05:45-06:20 when hot outside > 296 K)
        if engaged and self.daily_outside is not None and self.daily_outside > 296.0:
            if not now_out and self._hours_to_start(hour, day) <= 0.28:
                high = np.maximum(high - 0.15, self.comfort[1] - 0.45)
                self.dawn_cushion_steps += 1
            elif now_out and ((hour - self.day_start) % 24.0) <= 0.35:
                high = np.maximum(high - 0.15, self.comfort[1] - 0.45)
                self.dawn_cushion_steps += 1

        return low, high, now_out, engaged

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        # Per-AHU pre-recovery deferral (warm/satisfied AHUs stay OFF until their local lead window)
        wait = self.recovery_wait
        if wait is not None and engaged:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise[group], self.BASE_MARGIN, self.MAX_MARGIN)
            if self.cold_weather and wait > 1.0:
                upper = self.comfort[1] - margin
                pull = load + self.coupling[group] * mass
                floating = (temp + self.gain[group] * pull) / (1.0 + self.gain[group] * self.coupling[group])
                if not np.any(np.maximum(temp, floating) > upper):
                    cold_gap = max(0.0, float(np.max(self.comfort[0] + margin - temp)))
                    local_lead = float(
                        np.clip(
                            (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * cold_gap) * self.lead_scale,
                            self.LEAD_MIN_HOURS,
                            self.LEAD_MAX_HOURS,
                        )
                    )
                    if wait > local_lead + 0.25:
                        self.ahu_deferral_steps += 1
                        return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged=False)
            elif not self.cold_weather and wait > 0.30:
                local_gap = float(
                    np.max(np.maximum(self.comfort[0] + margin - temp, temp - (self.comfort[1] - margin)))
                )
                local_lead = float(
                    np.clip(
                        (self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(local_gap, 0.0)) * self.lead_scale,
                        self.LEAD_MIN_HOURS,
                        self.LEAD_MAX_HOURS,
                    )
                )
                if wait > local_lead + 0.10:
                    self.ahu_deferral_steps += 1
                    return super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged=False)

        # Exact 680-point (+ economizer) Responsive dispatch + exact flow-preserving R032 static pressure trim
        plan = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        pressure = plan["pressure"]
        if not plan["run"] or pressure <= self.PRESSURE_FLOOR:
            return plan
        damper = plan["damper"]
        opening_ratio = float(damper.max()) / 0.995
        trim = max(self.PRESSURE_FLOOR, pressure * opening_ratio ** 2)
        if pressure - trim < 1.0:
            return plan
        self.static_pressure_trims += 1
        flow = float(plan["conductance"].sum()) / self.AIR_WK
        saved_w = flow * (pressure - trim) * (2.0 - plan["recirc"]) / self.FAN_EFFICIENCY
        self.fan_savings_estimated_wh += saved_w * self.STEP_SECONDS / 3600.0
        return {
            **plan,
            "pressure": trim,
            "damper": np.clip(damper * math.sqrt(pressure / trim), self.DAMPER_FLOOR, 1.0),
        }

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "ml_credits": self.ml_credits,
            "ml_released_zone_steps": self.ml_released_zone_steps,
            "ml_contradictions": self.ml_contradictions,
            "terminal_cutoffs": self.terminal_cutoffs,
            "static_pressure_trims": self.static_pressure_trims,
            "fan_savings_estimated_wh": self.fan_savings_estimated_wh,
            "boiler_precharge_steps": self.boiler_precharge_steps,
            "boiler_pump_boost_steps": self.boiler_pump_boost_steps,
            "boiler_drain_steps": self.boiler_drain_steps,
            "boiler_mild_setback_steps": self.boiler_mild_setback_steps,
            "ahu_deferral_steps": self.ahu_deferral_steps,
            "dawn_cushion_steps": self.dawn_cushion_steps,
        }
'''

base_text = BASE.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
full_text = base_text + SUFFIX.replace("__WRAPPED__", wrapped)
compile(full_text, str(OUT), "exec")
OUT.write_text(full_text, encoding="utf-8")
print(f"Wrote {OUT} ({len(full_text)} bytes, {full_text.count(chr(10))} lines)")
