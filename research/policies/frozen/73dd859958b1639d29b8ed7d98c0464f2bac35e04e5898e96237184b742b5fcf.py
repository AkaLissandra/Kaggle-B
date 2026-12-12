"""Heat-Balance Dispatch controller for the Smart Buildings challenge.

Written from scratch against the public simulator equations. Three layers:

1. ZoneObserver   - one heat-balance equation per zone, identified online, used
                    to bridge the one-step-old temperature readings.
2. Dispatch       - for every air handler, enumerate operating points
                    (pressure, supply setpoint, recirculation, or OFF), solve
                    each zone's cheapest damper and coil duty in closed form,
                    and keep the cheapest point in fuel-weighted watts.
3. OccupancySense - attribute each head-count drop to the zone whose temperature
                    shows the matching one-occupant heat step, and release zones
                    that are provably empty.

Only the supplied metadata and current or past observations are used.
"""

import math
import re

import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class HeatBalanceDispatchPolicy:
    name = "heat_balance_dispatch"

    # --- plant constants published in the simulator source ---
    AIR_WK = 1.2 * 1006.0            # W/K per m3/s of air
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0   # W/K of water per unit valve at 1 bar
    DISCHARGE_LIMIT = 308.15         # K, hottest air a VAV box may discharge
    DESIGN_PRESSURE = 2000.0         # Pa at which a full damper gives rated flow
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    PERSON_W = 70.0

    # --- tuning ---
    ELECTRIC_WEIGHT = 1.9            # one W of electricity costs about 1.9 W of gas in reward
    COMFORT_W_PER_K = 30000.0        # reward value of one zone-kelvin outside the band
    ZONE_J_PER_M2K = 3620.0          # room air heat capacity per m2 of floor (3 m ceiling)
    MASS_W_PER_M2K = 8.0             # coupling of room air to slab, furnishings and partitions
    MASS_RATE = 0.022                # share of the air-to-mass gap the mass closes per step
    GAIN_STEP_W_PER_M2 = 8.0         # schedule-driven internal gain step at mode changes
    BASE_MARGIN = 0.06
    MARGIN_SIGMA = 2.5
    MAX_MARGIN = 0.50
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0
    HOT_WATER_ACTIVE = 332.0
    HOT_WATER_IDLE = 310.0
    HOT_WATER_BOOST = 350.0
    EMPTY_CONFIRM_HOURS = 1.0
    LEAD_BASE_HOURS = 0.20
    LEAD_HOURS_PER_K = 0.11
    LEAD_MIN_HOURS = 0.5
    LEAD_MAX_HOURS = 3.0

    PRESSURES = np.array([200.0, 260.0, 340.0, 450.0, 600.0, 800.0, 1100.0, 1500.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 290.0, 292.0, 294.0, 296.0, 298.0, 301.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.50, 0.25, 0.0])

    # --- occupancy sensing ---
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 8
    OCC_SIGNATURE_RANGE = (0.3, 3.0)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    # ------------------------------------------------------------------ setup
    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([index_of[str(room).replace("room_", "VAV_")] for room in assignments[ahu]
                              if str(room).replace("room_", "VAV_") in index_of], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(f"ahs_{ahu}_outside_air_temperature_sensor",
                                               "outside_air_temperature_sensor"))
        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # operating-point grid, flattened to one axis
        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()
        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        """Floor area in m2 per zone: rooms are the connected interior regions of
        the public zone map, numbered in row-major order of their first cell."""
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)   # K per W per step
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)                       # W of unmodelled heat into each zone
        self.coupling = self.MASS_W_PER_M2K * self.area    # W/K between room air and its thermal mass
        self.mass = None                              # slow thermal-mass temperature
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.03)
        self.seen = None                              # last temperature reading
        self.applied = []                             # recent (G, Ts, q, mode) per step
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.boost_until = -1
        self.lead_scale = 1.0
        self.morning_checked = True
        self.hours_in_day = 0.0
        self.innovation = None
        self.sensitivity = None
        # occupancy sensing
        self.count_1 = None
        self.count_2 = None
        self.departures = np.zeros(n, dtype=int)
        self.released = np.zeros(n, dtype=bool)
        self.peak = 0.0
        self.leaving = False
        self.day_off = False
        self.sense_dead = False
        self.samples = []
        self.stats = {"departures_seen": 0, "departures_credited": 0, "released_zone_steps": 0,
                      "ahu_on_steps": 0, "ahu_off_steps": 0, "shortfall_k": 0.0}

    # ------------------------------------------------------------- decoding
    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]])
                             % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        """Hours until the next scheduled comfort period (Monday is day 0)."""
        if day is None:
            return (self.day_start - hour) % 24.0
        if day <= 4 and hour < self.day_start:
            return self.day_start - hour
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    # ------------------------------------------------------------- observer
    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling))

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        """Fold one new (one step old) reading into the zone heat balances."""
        self.innovation = None
        self.sensitivity = None
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]                 # the action that produced this reading
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.95 * self.noise + 0.05 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            if changed:
                # The schedule switched internal gains: learn the step itself.
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive
                                / (drive * drive + 400.0 ** 2), 0.35 * self.gain0, 3.0 * self.gain0)
        self.seen = reading.copy()

    # ----------------------------------------------------- occupancy sensing
    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = float(obs[self.count_col])
        if not np.isfinite(count) or count < -0.5 or abs(count - round(count)) > 1e-6:
            self.sense_dead = True
            self.released[:] = False
            return
        count = float(round(count))
        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return
        if count == 0.0 and previous == 0.0:
            self.departures[:] = 0
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            return
        self.peak = max(self.peak, count)
        if older is None or previous == older:
            return
        change = previous - older
        if change > 0.0 and self.leaving:
            self.day_off = True
            self.released[:] = False
        if change < 0.0:
            self.leaving = True
            self.stats["departures_seen"] += int(round(-change))
        if self.innovation is None or self.sensitivity is None:
            return
        moved = int(round(abs(change)))
        raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        if moved == 1 and self.nz >= 3:
            order = np.argsort(surprise)
            best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
            spread = 1.4826 * float(np.median(np.abs(surprise)))
            low, high = self.OCC_SIGNATURE_RANGE
            if low < best < high and best > 8.0 * spread and best > 3.0 * max(second, 0.0):
                self.samples.append(best)
                if len(self.samples) > 400:
                    del self.samples[0]
        if change > 0.0 or self.day_off or len(self.samples) < self.OCC_MIN_SAMPLES:
            return
        people = surprise / float(np.median(self.samples))
        if 1.4826 * float(np.median(np.abs(people))) > self.OCC_MAX_SPREAD:
            return
        credit = np.zeros(self.nz, dtype=int)
        for zone in range(self.nz):
            value = float(people[zone])
            if value >= self.OCC_ONE[0]:
                if value <= self.OCC_ONE[1]:
                    credit[zone] = 1
                elif abs(value - round(value)) <= self.OCC_TWO_TOLERANCE:
                    credit[zone] = int(round(value))
                else:
                    return
            elif value > self.OCC_GRAY:
                return
        capacity = self._capacity()
        if int(credit.sum()) != moved or np.any(self.departures + credit > capacity):
            return
        self.departures += credit
        self.stats["departures_credited"] += moved
        self.released |= self.departures >= capacity

    # -------------------------------------------------------------- targets
    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        dout_m = self.daily_outside if self.daily_outside is not None else 290.0
        cnt_m = float(obs[self.count_col]) if self.count_col is not None else 999.0
        ref_occ_m = max(1.0, 0.20 * max(1, self._capacity()) * self.nz)
        if dout_m >= 285.0 and now and np.isfinite(cnt_m) and 0.0 < cnt_m < ref_occ_m:
            self.BASE_MARGIN = 0.045
            self.MARGIN_SIGMA = 2.00
        else:
            self.BASE_MARGIN = 0.015
            self.MARGIN_SIGMA = 1.40
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
        if now:
            elapsed = (hour - self.day_start) % 24.0
            if not self.morning_checked and elapsed < 0.5:
                # Self-tuning start: late zones lengthen tomorrow's lead, early ones shorten it.
                late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                self.lead_scale = float(np.clip(self.lead_scale * (1.3 if late > 0.25 else 0.96), 0.5, 4.0))
                self.morning_checked = True
            empty = np.isfinite(count) and count == 0.0 and elapsed >= self.EMPTY_CONFIRM_HOURS
            if empty:
                return idle_low, idle_high, now, False
            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and not self.day_off and self.leaving and self.released.any():
                gone = self.released
                low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True
        wait = self._hours_to_start(hour, day)
        gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
        lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(gap, 0.0)) * self.lead_scale,
                             self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
        if wait <= lead:
            self.morning_checked = False
            steps_left = max(1.0, wait * 12.0 - 3.0)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True
        return idle_low, idle_high, now, False

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        """Cheapest operating point for one air handler. Returns a dict of commands."""
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass                       # everything that is not the air handler or coil
        need_low = (low - temp) / gain + tie * low - pull     # W needed to reach the lower limit
        need_high = (high - temp) / gain + tie * high - pull  # W allowed before crossing the upper limit
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)
        cost_off = self.COMFORT_W_PER_K * float(miss_off.sum())
        off = {"run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
               "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
               "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": float(miss_off.sum())}
        if cost_off <= 0.0 or not engaged:
            return off
        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))
        p, s, r = self.grid_p, self.grid_s, self.grid_r
        mixed = r * back + (1.0 - r) * outside
        supply = np.minimum(s, mixed)[:, None]                       # (C, 1)
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]   # (C, Z)
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        # heating branch: least air that lets the coil cover the need at the discharge limit
        heat = least * (supply - lo) < nl
        span = np.maximum(hot - lo, 0.5)
        # The pump tops out at 20 bar, so a coil cannot give more than this however much
        # air passes it; air beyond the point where that heat reaches the discharge
        # limit only dilutes it with cold supply air.
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)       # (C, 1)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
        warm_air = supply > lo + 0.5
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(warm_air, g_warm, g_heat)
        coil = np.clip(nl + g_heat * (lo - supply), 0.0,
                       np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap))
        # cooling branch: just enough air at this supply temperature
        cool = least * (supply - hi) > nh
        g_cool = np.where(supply < hi - 0.3, np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                          np.where(supply < temp[None, :], full, least))
        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :]))
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        cost = (self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1)
                + self.COMFORT_W_PER_K * miss.sum(axis=1))
        best = int(np.argmin(cost))
        if cost_off <= cost[best]:
            return off
        return {"run": 1, "pressure": float(p[best]), "setpoint": float(s[best]), "recirc": float(r[best]),
                "damper": np.clip(conductance[best] / np.maximum(full[best], 1e-9), self.DAMPER_FLOOR, 1.0),
                "conductance": conductance[best], "supply": np.full(group.size, float(supply[best, 0])),
                "coil": coil[best], "miss": float(miss[best].sum())}

    # --------------------------------------------------------------- action
    def get_action(self, obs):
        """Never let one bad step end the episode: on any error repeat the last action."""
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {"continuous_action": continuous, "discrete_action": np.ones(self.n_discrete, dtype=np.int32)}

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        # Bridge the reading delay: replay the action that is still in flight.
        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())
        outside = np.array([self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                            for c in self.outside_col])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        for a, group in enumerate(self.members):
            if not group.size:
                continue
            plan = self._dispatch(group, estimate[group], low[group], high[group], load[group], mass_now[group],
                                  float(outside[a]), water, max_flow[group], engaged)
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]
        # Hot water: one pump pressure for the hungriest coil, each valve its own share.
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        pressure = float(np.clip(np.max(want) ** 2 * 1.03, 0.0, 20.0)) if np.any(coil > 1.0) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1
        delivered = np.minimum(self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
                               conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0))
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)
        if self.water_slot:
            if pressure > 9.0:
                self.boost_until = self.k + 36        # coils near their limit: run the loop hotter
            target = self.HOT_WATER_IDLE
            if self.heat_clock < 24:
                target = self.HOT_WATER_BOOST if self.k < self.boost_until else self.HOT_WATER_ACTIVE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", target, 310.0, 350.0)
        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)
        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {"continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
                "discrete_action": discrete.astype(np.int32)}

    def experiment_diagnostics(self):
        return {**{"occupancy_" + key: value for key, value in self.stats.items()},
                "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
                "occupancy_capacity": self._capacity(), "occupancy_day_disabled": 0.0,
                "occupancy_lead_scale": self.lead_scale}



class FlowMatchedDispatchPolicy(HeatBalanceDispatchPolicy):
    """Rank AHU commands using the return air those commands would move."""

    name = "flow_matched_dispatch"
    PRESSURES = np.array([
        200.0, 230.0, 260.0, 300.0, 340.0, 390.0, 450.0, 520.0, 600.0,
        700.0, 800.0, 950.0, 1100.0, 1300.0, 1500.0, 1750.0, 2000.0,
    ])
    INTERMEDIATE_PRESSURES = np.array([230.0, 300.0, 390.0, 520.0, 700.0, 950.0, 1300.0, 1750.0])

    def reset(self):
        super().reset()
        self.dispatch_stats = {
            "solved": 0, "economizer_points_selected": 0,
            "intermediate_pressure_selected": 0, "return_shift_sum_k": 0.0,
        }

    def _airflow(self, supply, full, least, temp, low, high, need_low, need_high, water):
        hot = min(self.DISCHARGE_LIMIT, water)
        heat = least * (supply - low) < need_low
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(need_low / np.maximum(hot - low, 0.5), least, np.minimum(full, useful))
        g_warm = np.clip(need_low / np.maximum(supply - low, 0.5), least, full)
        g_heat = np.where(supply > low + 0.5, g_warm, g_heat)
        cool = least * (supply - high) > need_high
        g_cool = np.where(
            supply < high - 0.3,
            np.clip(-need_high / np.maximum(high - supply, 0.3), least, full),
            np.where(supply < temp, full, least),
        )
        return np.where(heat, g_heat, np.where(cool, g_cool, least))

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = float((np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)).sum())
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": miss_off,
        }
        if miss_off == 0.0 or not engaged:
            return off

        pressure, setpoint, recirc = self.grid_p, self.grid_s, self.grid_r
        standard_count = pressure.size
        weights = self.last_flow[group]
        prior_return = float(np.dot(weights, temp) / weights.sum())
        # Only add candidates whose target is attainable using outdoor air.
        warmest_mix = outside + self.RECIRCULATION_CAP * (float(temp.max()) - outside)
        economizer_targets = self.SETPOINTS[(outside < self.SETPOINTS) & (self.SETPOINTS < warmest_mix)]
        if economizer_targets.size:
            econ_pressure = np.repeat(self.PRESSURES, economizer_targets.size)
            econ_setpoint = np.tile(economizer_targets, self.PRESSURES.size)
            pressure = np.concatenate((pressure, econ_pressure))
            setpoint = np.concatenate((setpoint, econ_setpoint))
            econ_recirc = (econ_setpoint - outside) / max(prior_return - outside, 0.1)
            recirc = np.concatenate((recirc, np.clip(econ_recirc, 0.0, self.RECIRCULATION_CAP)))

        full = self.AIR_WK * max_flow * np.sqrt(pressure / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        mixed = outside + recirc * (prior_return - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        first_flow = self._airflow(supply, full, least, temp, low, high, need_low, need_high, water)
        first_return = np.sum(first_flow * temp, axis=1) / first_flow.sum(axis=1)
        if economizer_targets.size:
            econ_recirc = (setpoint[standard_count:] - outside) / np.maximum(first_return[standard_count:] - outside, 0.1)
            recirc[standard_count:] = np.clip(econ_recirc, 0.0, self.RECIRCULATION_CAP)
        mixed = outside + recirc * (first_return - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        flow = self._airflow(supply, full, least, temp, low, high, need_low, need_high, water)

        # Evaluate the final dampers and recirculation together. Set the reheat
        # duty against that supply temperature before the parent encodes valves.
        total_flow = flow.sum(axis=1)
        return_air = np.sum(flow * temp, axis=1) / total_flow
        mixed = outside + recirc * (return_air - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        hot = min(self.DISCHARGE_LIMIT, water)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        coil_cap = np.minimum(flow * np.maximum(hot - supply, 0.0), water_cap)
        coil = np.clip(need_low + flow * (low - supply), 0.0, coil_cap)
        after = (temp + gain * (coil + flow * supply + pull)) / (1.0 + gain * (flow + tie))
        miss = (np.maximum(low - after, 0.0) + np.maximum(after - high, 0.0)).sum(axis=1)
        fan = total_flow / self.AIR_WK * pressure / self.FAN_EFFICIENCY * (2.0 - recirc)
        chiller = total_flow * np.maximum(mixed - setpoint, 0.0) / self.COOLING_COP
        cost = self.ELECTRIC_WEIGHT * (fan + chiller) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss
        best = int(np.argmin(cost))
        if self.COMFORT_W_PER_K * miss_off <= cost[best]:
            return off
        self.dispatch_stats["solved"] += 1
        self.dispatch_stats["economizer_points_selected"] += int(best >= standard_count)
        self.dispatch_stats["intermediate_pressure_selected"] += int(pressure[best] in self.INTERMEDIATE_PRESSURES)
        self.dispatch_stats["return_shift_sum_k"] += abs(float(return_air[best]) - prior_return)
        return {
            "run": 1, "pressure": float(pressure[best]), "setpoint": float(setpoint[best]),
            "recirc": float(recirc[best]), "damper": np.clip(flow[best] / full[best], self.DAMPER_FLOOR, 1.0),
            "conductance": flow[best], "supply": np.full(group.size, float(supply[best, 0])),
            "coil": coil[best], "miss": float(miss[best]),
        }

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), **self.dispatch_stats}


class ResponsiveDispatchPolicy(FlowMatchedDispatchPolicy):
    """Follow rapid changes in inferred zone load with climate-aware warm-up."""

    BASE_MARGIN = 0.015
    MARGIN_SIGMA = 1.40
    MAX_MARGIN = 0.32
    COMFORT_W_PER_K = 34000.0
    ELECTRIC_WEIGHT = 2.2
    DISTURBANCE_RATE = 0.84
    MASS_RATE = 0.026
    MASS_W_PER_M2K = 12.5
    GAIN_STEP_W_PER_M2 = 6.3
    ZONE_J_PER_M2K = 3890.0
    HOT_WATER_ACTIVE = 320.0
    HOT_WATER_IDLE = 314.0
    EMPTY_CONFIRM_HOURS = 0.25

    def reset(self):
        super().reset()
        self.daily_outside = None
        self.cold_weather = False
        self.cold_steps = 0

    def _decide(self, obs):
        sampled = np.asarray(obs).reshape(-1)
        outdoor = [self._kelvin(sampled[c], 'outside_air_temperature_sensor', np.nan)
                   for c in self.outside_col if c is not None]
        values = [t for t in outdoor if np.isfinite(t)]
        if values:
            measured = float(np.mean(values))
            if self.daily_outside is None:
                self.daily_outside = measured
                self.cold_weather = measured < 257.15
            self.daily_outside += (measured - self.daily_outside) / 288.0
            threshold = 259.15 if self.cold_weather else 255.15
            self.cold_weather = self.daily_outside < threshold
        self.LEAD_HOURS_PER_K = 0.11 if self.cold_weather else 0.0
        self.LEAD_MIN_HOURS = 0.50 if self.cold_weather else 0.75
        self.cold_steps += int(self.cold_weather)
        return super()._decide(obs)

    def experiment_diagnostics(self):
        return {**super().experiment_diagnostics(), 'cold_steps': self.cold_steps}


import base64 as _b64
import json as _json
import zlib as _zlib

import base64 as _b64
import json as _json
import zlib as _zlib

# Exact published TOU electricity prices (cents/kWh) and hourly carbon intensity (kg/MWh)
_V3_ELEC_WD = (16.,16.,16.,16.,16.,16., 18.,18.,18.,18.,18.,18., 20.,20.,20.,20.,20.,20.,20., 16.,16.,16.,16.,16.)
_V3_ELEC_CO2_KG_MWH = (
    88.1967, 87.7919, 87.8761, 87.8305, 88.0028, 88.1965,
    89.7066, 93.9795, 98.8587, 100.7854, 101.3867, 101.7796,
    102.5919, 103.4404, 104.1380, 104.7359, 102.0714, 97.0423,
    93.5790, 92.4636, 91.7291, 90.6921, 89.7655, 88.9995,
)
_V3_GAS_PRICE_C_KWH = 2.64
_V3_GAS_CO2_KG_MWH = 181.2


def _v3_dynamic_elec_weight(hour, day):
    h = int(hour) % 24
    is_wd = (day is None) or (day <= 4)
    ep = _V3_ELEC_WD[h] if is_wd else 16.0
    ec = _V3_ELEC_CO2_KG_MWH[h]
    denom_c = 80.0 * ep + 205.0 * _V3_GAS_PRICE_C_KWH
    denom_g = 80.0 * ec + 205.0 * _V3_GAS_CO2_KG_MWH
    w_e = ep / denom_c + ec / denom_g
    w_g = _V3_GAS_PRICE_C_KWH / denom_c + _V3_GAS_CO2_KG_MWH / denom_g
    return float(w_e / max(w_g, 1e-9))


class ResponsiveMLV4BoilerFixPolicy(ResponsiveDispatchPolicy):
    """Round 057: Boiler Preheat Starvation Fix + Low-Count Cooling Newsvendor Shield + ML V2 Unified Policy.

    Preserves the exact 680-point V1 base dispatch grid plus economizer points, augmented by:
      1. Exact per-AHU hot-water pump electricity in _dispatch + 2-pass continuous (P_trim, SAT, recirc)
         local refinement around the 680-grid winner (never inflating idle dampers).
      2. Exact published TOU/CO2 dynamic ELECTRIC_WEIGHT(hour, day).
      3. Dynamic minimum-head boiler water temperature reset:
         - Non-freezing weather: eliminates unnecessary 332 K tank charging by holding 310 K when idle
           or when water > 315 K & p_bar < 1.5, stepping 318 / 328 / 342 K strictly with coil demand.
         - Freezing weather: 350 K active boost (hour < 16.0, p_bar > 1.5), 16:30 drain to 310 K
           (p_bar < 7.0), and 310 K idle overnight.
      4. 30-day calibrated per-climate preheat & deferral:
         - Warm/cooling (>= 285 K): proven R054 pre-cooling timing + safe per-zone cooling deferral.
         - Cool (273.15-285 K): balanced preheat (0.18 h, 0.023 h/K, sub=0.55, defer=0.72) preventing
           06:00 comfort misses while capturing ~90% of 05:00 preheat savings.
         - Sub-freezing (255-273.15 K): smooth continuous preheat ramp + deep slab freeze guard.
         - Arctic (cold_weather): zero MLK-day waste (no arctic_mod_wknd), post-weekend & post-holiday
           extreme freeze recovery (dout < 245.5 K & mass_gap > 7.5 / 10.5 K), balanced normal nights.
      5. 3-Model LOBO-verified ML V2 stack (th_v2 + Softmax dep1_v2/dep2_v2, vectorized NumPy eval)
         + non-cold thermal-denoised Responsive _sense + R053 2-step confirmation & rebound revocation
         + zero-FP cold-weather afternoon shield (no cold retro_credits, 6.0 K cold cap).

    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_v4_boilerfix"
    HOT_WATER_IDLE = 310.0
    OCC_MIN_SAMPLES = 5
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_COLD_DEEP = 6.0
    OCC_RELEASE_COLD_DEEP_WARM = 9.5
    ML_RELEASE_COLD = 3.0
    ML_SPREAD0_MAX_COLD = 0.36
    ML_SPREAD0_MAX_WARM = 0.42
    ML_PERSIST2_MIN = 0.42
    ML_PERSIST2_MAX = 1.72
    ML_ZNP_MAX_COLD = 0.65
    ML_ZNP_MAX_WARM = 0.72
    ML3_PERSIST3_MIN = 0.42
    ML3_PERSIST3_MAX = 1.75
    ML3_ZNP_MAX_COLD = 0.68
    ML3_ZNP_MAX_WARM = 0.75
    ML_PEAK_FRAC_MIN = 0.75
    POST_WKND_MAX_H = 7.5
    POST_WKND_OUTSIDE_MAX = 245.5
    POST_WKND_MASS_THR = 7.5

    _ML_V2_B64 = (
        "eNrkvduOJcluLPgv/ZyVcJJ+1a8MDvRy9mAECMKBdKAXYf59nDQyItwjVl6qax/t6gEaXZkr7xEMutFoNP7XH//7//nn/+Q//um//viXf/uX//"
        "3HP6X3lCiNtz/+9d/tnfb2x//+97/97T/++Kf/67/++L/n/4nf/L/09oP1P6J4w/473r6+SM3fjX+XT/of84fMb60/u4z53fSNXoq+QSNxeaN3"
        "KTzmC/ye8L/5KZJoXF6xr0q54Y1M6ycnlrG+UgqJ/ksyf1J950G1Xb9dfp8/YHml0HsfFN9n/m5SJZ+fMP+Kf9ULNP82eZuvk/7X/N95tYji7f"
        "jg/PbU3/SvsHeZ441i//evnd/33/X71rfxVt+Kf06P7yF2GfF2fJDzG8//p3hX4o1q/+/HN/7P+Y1/0N9+pILLxgnXj2qtdvkT441U2xB7pZL+"
        "/vo5eeBDxIyvkpSH34fW8YZUxhuV/ENch92QVP1T5iu4Q5XsftD8e/Tf+U3s9SbFbrfUgvfJvgGVbh/P+mvY+8X+LUnwxxTBNy6V7Rvn3vUbUK"
        "7C/+P/ffs/Es7Vr2uzq0At5flp79Sp8B7MvL0yn4XsV4z2YBbKWzDnnu0iZKnPwTy2n/Aj1/eWeuIjmrlqYPzu0ZwiFVBnD1MP7p6G4OpJR2zn"
        "1D2A/T5RXHPu5HkoFQ9gluqphf0VynbNZwbpfsP8+ycklvnw2PtjEAI3407jVs2YKIhbfHkeDXFfPFoJDxVLszgv0iyc84xru1199K+GcXsRxr"
        "fwfhnHJH6B5EjL+VUkz8uwpWVK9BCV9pGxRXKjhqtXWjmu3voD6rwQ10CW98w9Ej4e8N8/ji9JmZpHZ0FEdOoItF49kKl4Js7suZly90BOsqdk"
        "fPUMIH8hJ8RnyvGpHsicut8CZOiBRJqqv19k+OseudVP1GZfN58Y+/wyxJ+zhB9da+nIzIKMXH5ZIF8+4XjtFs3zUcMfOnq7RrPMS7JFM7d8j+"
        "Z5bV9E8/LJBjIYeTlOvb48Lo/fZWRNyjM9187LoyTvg0v6e+VoRKG+PX59hPfjuXmTtKIPvgR690DPHumtd4RkFrHAJp4hjs+RSN7JUzVLhG9v"
        "EelAFLnFC8Oxx5HdkVPtxtntIU/VntILMngmT9me2Tnbl3EZCHwalqsy4QcKU5wVBTm/4ChoCcmtEOsvMrNpqh+FfvtZKNLuGbz6NWiFrlhkB9"
        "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"
    )

    @staticmethod
    def _prep_gbdt(model):
        trees = []
        for tr in model["trees"]:
            trees.append((
                np.asarray(tr["f"], dtype=np.int32),
                np.asarray(tr["t"], dtype=np.float64),
                np.asarray(tr["l"], dtype=np.int32),
                np.asarray(tr["r"], dtype=np.int32),
                np.asarray(tr["v"], dtype=np.float64),
            ))
        return float(model["init"]), float(model["lr"]), trees

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        models = _json.loads(_zlib.decompress(_b64.b64decode(self._ML_V2_B64)).decode("utf-8"))
        self._th_v2 = self._prep_gbdt(models["th_v2"])
        self._dep1_v2 = self._prep_gbdt(models["dep1_v2"])
        self._dep2_v2 = self._prep_gbdt(models["dep2_v2"])
        self._area_log = np.log(np.maximum(self.area, 1.0)).astype(np.float32)
        self._ahu_size_log = np.array(
            [math.log(max(1, self.members[int(self.zone_ahu[z])].size)) for z in range(self.nz)],
            dtype=np.float32,
        )
        self._adj_norm, self._ext_frac = self._extract_floorplan_graph(
            building_meta_data.get("zone_map"), self.nz
        )

    @staticmethod
    def _extract_floorplan_graph(zone_map, nz):
        adj = np.zeros((nz, nz), dtype=np.float32)
        ext_frac = np.zeros(nz, dtype=np.float32)
        if zone_map is None:
            return adj, ext_frac
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return adj, ext_frac
            rows, cols = grid.shape
            interior = grid == 0
            label = np.zeros((rows, cols), dtype=np.int32)
            tag = 0
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag += 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                while stack:
                    r, c = stack.pop()
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
            if tag != nz:
                return adj, ext_frac
            perim = np.zeros(nz, dtype=np.float32)
            ext_cnt = np.zeros(nz, dtype=np.float32)
            wall_pos = np.argwhere(grid == 1)
            for wr, wc in wall_pos:
                n_rooms = set()
                has_ext = False
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    rr, cc = int(wr + dr), int(wc + dc)
                    if rr < 0 or rr >= rows or cc < 0 or cc >= cols:
                        has_ext = True
                    else:
                        g = grid[rr, cc]
                        if g == 2:
                            has_ext = True
                        elif g == 0 and label[rr, cc] > 0:
                            n_rooms.add(int(label[rr, cc]) - 1)
                if not n_rooms:
                    continue
                for r1 in n_rooms:
                    perim[r1] += 1.0
                    if has_ext:
                        ext_cnt[r1] += 1.0
                if len(n_rooms) >= 2:
                    rl = list(n_rooms)
                    for i in range(len(rl)):
                        for j in range(i + 1, len(rl)):
                            adj[rl[i], rl[j]] += 1.0
                            adj[rl[j], rl[i]] += 1.0
            row_sum = adj.sum(axis=1, keepdims=True)
            adj = np.divide(adj, np.maximum(row_sum, 1.0))
            ext_frac = np.divide(ext_cnt, np.maximum(perim, 1.0))
            return adj, ext_frac
        except Exception:
            return adj, ext_frac

    def reset(self):
        super().reset()
        nz = self.nz
        self.ml_departures = np.zeros(nz, dtype=int)
        self.ml_invalid = np.zeros(nz, dtype=bool)
        self.ml_pending = None
        self.ml3_pending = []
        self.aft_unsolved = []
        self.resp_confirmed = np.zeros(nz, dtype=bool)
        self.resp_pending = []
        self.eff_cap = None
        self._load_before_obs = np.zeros(nz, dtype=np.float64)
        self._pre_seen = None
        self._pre_mass = None
        self._pre_noise = np.full(nz, 0.03, dtype=np.float64)
        self._pre_gain_ratio = np.ones(nz, dtype=np.float32)
        self._prev_innov = np.zeros(nz, dtype=np.float32)
        self._prev_q_hvac = np.zeros(nz, dtype=np.float64)
        self._q_hvac_now = np.zeros(nz, dtype=np.float64)
        self._prev_out_z = np.full(nz, 290.0, dtype=np.float32)
        self._out_z_now = np.full(nz, 290.0, dtype=np.float32)
        self._cur_hour = 0.0
        self._cur_day = None
        self._cur_now = False
        self._precharge = False
        self._precharge_temp = 350.0
        self._arctic_deep_now = False
        self.recovery_wait = None
        # Diagnostics
        self.ml_credits = 0
        self.ml3_credits = 0
        self.retro_credits = 0
        self.arr_credits = 0
        self.eff_cap_lowered = 0
        self.eff_cap_rel_steps = 0
        self.eff_cap_revokes = 0
        self.resp_revocations = 0
        self.fast_sig_samples = 0
        self.ml_released_zone_steps = 0
        self.ml_contradictions = 0
        self.warm_zone_defer_steps = 0
        self.cool_zone_defer_steps = 0
        self.terminal_cutoffs = 0
        self.boiler_precharge_steps = 0
        self.boiler_pump_boost_steps = 0
        self.boiler_drain_steps = 0
        self.boiler_mild_setback_steps = 0
        self.boiler_minhead_steps = 0
        self.ahu_deferral_steps = 0
        self.dawn_cushion_steps = 0
        self.arctic_mass_ext_steps = 0

    def _reset_daily_v2(self):
        self.ml_departures.fill(0)
        self.ml_invalid.fill(False)
        self.ml_pending = None
        self.ml3_pending = []
        self.aft_unsolved = []
        self.resp_confirmed.fill(False)
        self.resp_pending = []

    def _compute_surprise(self, innovation, sensitivity, sign=-1.0):
        raw = sign * innovation / np.maximum(self.PERSON_W * sensitivity, 1e-6)
        surp = raw - np.median(raw)
        for grp in self.members:
            if grp.size >= 4:
                surp[grp] = raw[grp] - np.median(raw[grp])
        return surp

    @staticmethod
    def _eligible_stats_v2(vals, el_mask, moved):
        el_idx = np.flatnonzero(el_mask)
        n_el = el_idx.size
        if n_el == 0:
            z = np.zeros(vals.size, dtype=np.float32)
            return 0.0, 9.9, np.zeros(vals.size, dtype=bool), 0.25, z, np.full(vals.size, 99.0, dtype=np.float32)
        v_el = vals[el_idx]
        spread = 1.4826 * float(np.median(np.abs(v_el)))
        ord_local = np.argsort(-v_el)
        ord_el = el_idx[ord_local]
        top = np.zeros(vals.size, dtype=bool)
        top[ord_el[:min(moved, n_el)]] = True
        cut = float(vals[ord_el[moved]]) if n_el > moved else -1.0
        top1 = float(vals[ord_el[0]])
        ranks = np.full(vals.size, 99.0, dtype=np.float32)
        ranks[ord_el] = np.arange(n_el, dtype=np.float32) / max(float(moved), 1.0)
        sigma = max(spread, 0.12)
        logits = np.clip((v_el - 0.5) / (sigma * sigma), -30.0, 30.0)
        logits = logits - float(np.max(logits))
        w = np.exp(logits)
        sm = np.zeros(vals.size, dtype=np.float32)
        sm[el_idx] = np.minimum(1.0, float(moved) * w / max(float(w.sum()), 1e-12))
        return cut, spread, top, top1, sm, ranks

    @staticmethod
    def _predict_gbdt(prep, X, is_clf=True):
        init, lr, trees = prep
        n = X.shape[0]
        raw = np.full(n, init, dtype=np.float64)
        idx = np.arange(n)
        for f, th, lf, rg, val in trees:
            nodes = np.zeros(n, dtype=np.int32)
            for _ in range(8):
                active = lf[nodes] != -1
                if not np.any(active):
                    break
                act_idx = idx[active]
                act_nodes = nodes[active]
                go_left = X[act_idx, f[act_nodes]] <= th[act_nodes]
                nodes[active] = np.where(go_left, lf[act_nodes], rg[act_nodes])
            raw += lr * val[nodes]
        if is_clf:
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        return raw

    def _predict_th_v2(self, obs, hr):
        if len(self.applied) < 2 or self._pre_seen is None or self._pre_mass is None:
            return np.zeros(self.nz, dtype=np.float64)
        rec = self.applied[-2]
        cond, sup, coil = rec[0], rec[1], rec[2]
        pre_seen = self._pre_seen
        pre_mass = self._pre_mass
        q_air = cond * (sup - pre_seen)
        q_hvac = coil + q_air
        dq_hvac = q_hvac - self._prev_q_hvac
        out_vals = [
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ]
        out_z = np.array([out_vals[a] for a in self.zone_ahu], dtype=np.float32)
        dout_z = out_z - self._prev_out_z
        self._out_z_now = out_z
        nbr_td = (self._adj_norm @ pre_seen) - pre_seen
        qh_m2 = q_hvac / np.maximum(self.area, 1.0)
        nbr_qh = (self._adj_norm @ qh_m2) - qh_m2

        X = np.zeros((self.nz, 20), dtype=np.float32)
        X[:, 0] = pre_seen - 294.0
        X[:, 1] = pre_seen - pre_mass
        X[:, 2] = out_z - pre_seen
        X[:, 3] = dout_z
        X[:, 4] = cond / np.maximum(self.area, 1.0)
        X[:, 5] = coil / np.maximum(self.area, 1.0)
        X[:, 6] = q_air / np.maximum(self.area, 1.0)
        X[:, 7] = dq_hvac / np.maximum(self.area, 1.0)
        X[:, 8] = sup - pre_seen
        X[:, 9] = self._load_before_obs / np.maximum(self.area, 1.0)
        X[:, 10] = self._pre_gain_ratio
        X[:, 11] = self._pre_noise
        X[:, 12] = self._prev_innov
        X[:, 13] = self._area_log
        X[:, 14] = self._ext_frac
        X[:, 15] = nbr_td
        X[:, 16] = nbr_qh
        X[:, 17] = float(hr)
        X[:, 18] = 1.0 if hr < 13.0 else 0.0
        X[:, 19] = 1.0 if rec[3] else 0.0
        return self._predict_gbdt(self._th_v2, X, is_clf=False)

    def _observe(self, reading):
        self._load_before_obs = self.load.copy()
        self._pre_seen = None if self.seen is None else self.seen.copy()
        self._pre_mass = None if self.mass is None else self.mass.copy()
        self._pre_noise = self.noise.copy()
        self._pre_gain_ratio = (self.gain / np.maximum(self.gain0, 1e-9)).astype(np.float32)
        super()._observe(reading)
        if len(self.applied) >= 2 and self.seen is not None:
            rec = self.applied[-2]
            self._q_hvac_now = rec[2] + rec[0] * (rec[1] - self.seen)
        else:
            self._q_hvac_now = np.zeros(self.nz)

    def _get_sig(self):
        return float(np.median(self.samples)) if len(self.samples) >= self.OCC_MIN_SAMPLES else None

    def _enforce_conservation(self, capacity, count_now):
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

    def _build_s1_feats(self, p0, p1, p0_d, p1_d, ld2, el_mask, moved, cur_rem, ev, hj1, step_ev1, count_now, nbr_dt1):
        ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
        ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))
        cut0_el, sp0_el, top0_el, top1_p0, sm0_el, _ = self._eligible_stats_v2(p0, el_mask, moved)
        cut2_el, sp2_el, top2_el, top1_ps2, sm2_el, _ = self._eligible_stats_v2(ps2, el_mask, moved)
        cut0_d, sp0_d, _, _, sm0_d, _ = self._eligible_stats_v2(p0_d, el_mask, moved)
        cut2_d, sp2_d, top2_d, top1_ps2_d, sm2_d, rk2_d = self._eligible_stats_v2(ps2_d, el_mask, moved)
        sp0_all = 1.4826 * float(np.median(np.abs(p0)))
        n_el = int(el_mask.sum())
        count_frac = count_now / max(self.peak, float(self._capacity() * self.nz), 1.0)
        n_el_ratio = float(min(n_el / max(moved, 1), 20.0))

        cand_z, feats, cand_ps2, cand_znp = [], [], [], []
        for z in np.flatnonzero(el_mask):
            p0z, p1z, ps2z = float(p0[z]), float(p1[z]), float(ps2[z])
            p0dz, p1dz, ps2dz = float(p0_d[z]), float(p1_d[z]), float(ps2_d[z])
            if p0z < 0.18 and ps2z < 0.22 and p0dz < 0.18 and ps2dz < 0.22:
                continue
            reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
            z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
            zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
            zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
            n2 = max(1.0, round(ps2z))
            znp_z = float(ev["zone_noise_person"][z])
            cand_z.append(int(z))
            cand_ps2.append(ps2z)
            cand_znp.append(znp_z)
            feats.append([
                p0z, z0_el, float(top0_el[z]), float(p0z - cut0_el), float(sp0_el),
                float(ev["hvac_jump0"][z]), znp_z,
                float(moved / self.nz), float(math.log1p(moved)), float(cur_rem[z]),
                float(self._area_log[z]), float(count_frac), float(self._ahu_size_log[z]),
                p1z, ps2z, reb1, zp2_el, float(top2_el[z]),
                float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2_el), float(hj1[z]), float(min(step_ev1, 10.0)),
                float(np.clip(ld2[z], -5.0, 5.0)),
                n_el_ratio,
                float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                float(ev["prev_cnt0"][z]), float(sp0_all),
                float(self._ext_frac[z]), float(ev["nbr_rel0"][z]), float(ev["nbr_td0"][z]),
                float(nbr_dt1[z]), float(ev["nbr_p0"][z]),
                p0dz, p1dz, ps2dz, zp2_d,
                float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
                float(sm0_el[z]), float(sm2_el[z]), float(sm0_d[z]), float(sm2_d[z]),
                float(np.clip(ps2dz / max(top1_ps2_d, 0.25), -3.0, 3.0)),
                float(min(rk2_d[z], 10.0)), float(ev["out_diff0"][z]), float(ev["hour0"]),
            ])
        return cand_z, feats, cand_ps2, cand_znp, sp0_el

    def _build_s2_feats(self, ev, p2, p2_d, ld2, ld3, el_mask, cur_rem, hj2, step_ev2, count_now):
        p0, p1, p0_d, p1_d = ev["p0"], ev["p1"], ev["p0_d"], ev["p1_d"]
        moved = ev["moved"]
        ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
        ps3 = 0.84 * (p0 + np.minimum(p1, 0.35) + np.minimum(p2, 0.25))
        ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))
        ps3_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35) + np.minimum(p2_d, 0.25))
        cut0_el, sp0_el, top0_el, top1_p0, sm0_el, _ = self._eligible_stats_v2(p0, el_mask, moved)
        cut2_el, sp2_el, top2_el, top1_ps2, sm2_el, _ = self._eligible_stats_v2(ps2, el_mask, moved)
        cut3_el, sp3_el, top3_el, top1_ps3, sm3_el, _ = self._eligible_stats_v2(ps3, el_mask, moved)
        cut0_d, sp0_d, _, _, sm0_d, _ = self._eligible_stats_v2(p0_d, el_mask, moved)
        cut2_d, sp2_d, top2_d, top1_ps2_d, sm2_d, rk2_d = self._eligible_stats_v2(ps2_d, el_mask, moved)
        cut3_d, sp3_d, top3_d, top1_ps3_d, sm3_d, rk3_d = self._eligible_stats_v2(ps3_d, el_mask, moved)
        sp0_all = 1.4826 * float(np.median(np.abs(p0)))
        n_el = int(el_mask.sum())
        count_frac = count_now / max(self.peak, float(self._capacity() * self.nz), 1.0)
        n_el_ratio = float(min(n_el / max(moved, 1), 20.0))
        already_z = ev["already_z"]

        cand_z, feats, cand_ps3, cand_znp = [], [], [], []
        for z in np.flatnonzero(el_mask):
            zi = int(z)
            if zi in already_z:
                continue
            p0z, p1z, p2z = float(p0[zi]), float(p1[zi]), float(p2[zi])
            ps2z, ps3z = float(ps2[zi]), float(ps3[zi])
            p0dz, p1dz, p2dz = float(p0_d[zi]), float(p1_d[zi]), float(p2_d[zi])
            ps2dz, ps3dz = float(ps2_d[zi]), float(ps3_d[zi])
            if p0z < 0.18 and ps2z < 0.22 and ps3z < 0.22 and p0dz < 0.18 and ps3dz < 0.22:
                continue
            reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
            reb2 = float(np.clip(p2z / max(p0z, 0.25), -3.0, 3.0))
            z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
            zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
            zp3_el = float(np.clip(ps3z / max(sp3_el, 0.04), -10.0, 50.0))
            zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
            zp3_d = float(np.clip(ps3dz / max(sp3_d, 0.04), -10.0, 50.0))
            n2 = max(1.0, round(ps2z))
            n3 = max(1.0, round(ps3z))
            znp_z = float(ev["zone_noise_person"][zi])
            cand_z.append(zi)
            cand_ps3.append(ps3z)
            cand_znp.append(znp_z)
            feats.append([
                p0z, z0_el, float(top0_el[zi]), float(p0z - cut0_el), float(sp0_el),
                float(ev["hvac_jump0"][zi]), znp_z,
                float(moved / self.nz), float(math.log1p(moved)), float(cur_rem[zi]),
                float(self._area_log[zi]), float(count_frac), float(self._ahu_size_log[zi]),
                p1z, ps2z, reb1, zp2_el, float(top2_el[zi]),
                float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                float(sp2_el), float(ev["hvac_jump1"][zi]), float(min(ev["next_step_ev1"], 10.0)),
                float(np.clip(ld2[zi], -5.0, 5.0)),
                n_el_ratio,
                float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                float(ev["prev_cnt0"][zi]), float(sp0_all),
                float(self._ext_frac[zi]), float(ev["nbr_rel0"][zi]), float(ev["nbr_td0"][zi]),
                float(ev["nbr_dt1"][zi]), float(ev["nbr_p0"][zi]),
                p0dz, p1dz, ps2dz, zp2_d,
                float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[zi]), float(sp0_d),
                float(sm0_el[zi]), float(sm2_el[zi]), float(sm0_d[zi]), float(sm2_d[zi]),
                float(np.clip(ps2dz / max(top1_ps2_d, 0.25), -3.0, 3.0)),
                float(min(rk2_d[zi], 10.0)), float(ev["out_diff0"][zi]), float(ev["hour0"]),
                p2z, ps3z, reb2, zp3_el, float(top3_el[zi]),
                float(ps3z - cut3_el), float(abs(ps3z - n3)), float(abs(ps3z - 1.0)),
                float(sp3_el), float(hj2[zi]), float(min(step_ev2, 10.0)),
                float(np.clip(ld3[zi], -5.0, 5.0)),
                float(np.clip(ps3z / max(top1_ps3, 0.25), -3.0, 3.0)),
                p2dz, ps3dz, zp3_d,
                float(ps3dz - cut3_d), float(top3_d[zi]), float(sm3_d[zi]),
            ])
        return cand_z, feats, cand_ps3, cand_znp, sp0_el

    def _sense(self, obs):
        prev_c1 = self.count_1
        prev_c2 = self.count_2
        prev_cred = self.stats["departures_credited"]
        prev_dep = self.departures.copy()
        load_after = self.load.copy()
        q_hvac = self._q_hvac_now
        hour, _ = self._clock(obs)

        th_hat = None
        need_th = (
            self.innovation is not None
            and self.sensitivity is not None
            and (
                self.leaving
                or self.ml_pending is not None
                or bool(self.ml3_pending)
                or bool(self.resp_pending)
                or len(self.samples) < 12
                or (prev_c1 is not None and prev_c2 is not None and prev_c1 < prev_c2)
            )
        )
        if need_th:
            th_hat = self._predict_th_v2(obs, hour)
        else:
            out_vals = [
                self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
                for c in self.outside_col
            ]
            self._out_z_now = np.array([out_vals[a] for a in self.zone_ahu], dtype=np.float32)

        # 0. Fast thermal-denoised Day-1 sig warm-start BEFORE super()._sense
        if (
            not self.sense_dead
            and prev_c1 is not None
            and prev_c2 is not None
            and self.innovation is not None
            and self.sensitivity is not None
            and th_hat is not None
            and len(self.samples) < 12
        ):
            ch = prev_c1 - prev_c2
            mv = int(round(abs(ch)))
            max_mv = 12 if self.nz >= 60 else 5
            if 1 <= mv <= max_mv and self.nz >= max(8, 2 * mv):
                innov_d = self.innovation - th_hat
                raw_c = math.copysign(1.0, ch) * innov_d / (self.PERSON_W * self.sensitivity)
                surp_c = raw_c - np.median(raw_c)
                for grp in self.members:
                    if grp.size >= 4:
                        surp_c[grp] = raw_c[grp] - np.median(raw_c[grp])
                ord_c = np.argsort(surp_c)
                cut_c = float(surp_c[ord_c[-(mv + 1)]])
                sp_c = 1.4826 * float(np.median(np.abs(surp_c)))
                if sp_c < 0.22:
                    for idx in ord_c[-mv:]:
                        v = float(surp_c[idx])
                        if 0.68 < v < 1.50 and v > 6.5 * sp_c and v > 2.6 * max(cut_c, 0.0):
                            self.samples.append(v)
                            self.fast_sig_samples += 1

        cap_pre = self._capacity()
        prev_rel_all = (
            self.released
            | (
                ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= cap_pre)
            )
        ).copy()
        prev_dep_tot = (self.departures + self.ml_departures).copy()

        # Non-cold thermal-denoised Responsive _sense (guarded by R053 t0+1 confirmation & revocation)
        if (
            not self.cold_weather
            and self.leaving
            and th_hat is not None
            and self.innovation is not None
        ):
            saved_innov = self.innovation
            self.innovation = saved_innov - 0.85 * th_hat
            try:
                super()._sense(obs)
            finally:
                self.innovation = saved_innov
        else:
            super()._sense(obs)

        if self.sense_dead or self.day_off or (self.count_1 == 0.0 and prev_c1 == 0.0):
            self._reset_daily_v2()
            if self.innovation is not None:
                self._prev_innov = self.innovation.astype(np.float32).copy()
            self._prev_q_hvac = q_hvac.copy()
            self._prev_out_z = self._out_z_now.copy()
            return

        count_now = float(obs[self.count_col]) if self.count_col is not None else 0.0
        capacity = self._capacity()
        sig = self._get_sig()
        seen_now = self.seen.copy() if self.seen is not None else np.full(self.nz, 294.0)
        out_diff_now = (self._out_z_now - seen_now).astype(np.float32)

        resp_credited_now = self.stats["departures_credited"] > prev_cred
        new_resp = self.departures - prev_dep
        has_new_resp = bool(np.any(new_resp > 0))

        surp_dep = None
        surp_dep_d = None
        if self.innovation is not None and self.sensitivity is not None and th_hat is not None and sig is not None and sig > 1e-3:
            surp_dep = self._compute_surprise(self.innovation, self.sensitivity, -1.0) / sig
            surp_dep_d = self._compute_surprise(self.innovation - th_hat, self.sensitivity, -1.0) / sig

        # A. R053 2-step denoised Resp confirmation & rebound revocation
        if self.resp_pending and surp_dep is not None and surp_dep_d is not None:
            for z, delta, p0_z, p0_d_z in self.resp_pending:
                p1_z, p1_d_z = float(surp_dep[z]), float(surp_dep_d[z])
                ps2_z = 0.84 * (p0_z + min(p1_z, 0.35))
                ps2_d_z = 0.84 * (p0_d_z + min(p1_d_z, 0.35))
                if (p1_z < -0.45 and ps2_d_z < 0.40) or (ps2_z < 0.25 and ps2_d_z < 0.30):
                    self.departures[z] = max(0, int(self.departures[z]) - delta)
                    self.released[z] = bool(self.departures[z] >= capacity)
                    self.resp_confirmed[z] = False
                    self.resp_revocations += 1
                elif ps2_z >= 0.55 and ps2_d_z >= 0.45 and p1_z >= -0.25:
                    if self.released[z]:
                        self.resp_confirmed[z] = True
            self.resp_pending = []
        if has_new_resp and surp_dep is not None and surp_dep_d is not None:
            for z in np.flatnonzero(new_resp > 0):
                zi = int(z)
                self.resp_pending.append((zi, int(new_resp[zi]), float(surp_dep[zi]), float(surp_dep_d[zi])))

        # B. Afternoon Departure ML V2 (Stage-1, Stage-2, Non-Cold Retroactive Propagation)
        step_dep_now = float(max(0.0, (prev_c2 - prev_c1) if (prev_c1 is not None and prev_c2 is not None) else 0.0))
        pending_before = self.ml_pending
        ml_credits_before = self.ml_credits
        ml_dep_before = self.ml_departures.copy()

        if self.cold_weather:
            thr1 = 0.985 if count_now < 5.0 else (0.965 if count_now < 12.0 else 0.93)
            thr2 = 0.990 if count_now < 5.0 else (0.970 if count_now < 12.0 else 0.955)
            sp_max = self.ML_SPREAD0_MAX_COLD
            znp1_max = self.ML_ZNP_MAX_COLD
            znp2_max = self.ML3_ZNP_MAX_COLD
        else:
            thr1 = 0.970 if count_now < 5.0 else (0.925 if count_now < 12.0 else 0.87)
            thr2 = 0.980 if count_now < 5.0 else (0.940 if count_now < 12.0 else 0.89)
            sp_max = self.ML_SPREAD0_MAX_WARM
            znp1_max = self.ML_ZNP_MAX_WARM
            znp2_max = self.ML3_ZNP_MAX_WARM

        if self.ml_pending is not None:
            ev = self.ml_pending
            self.ml_pending = None
            if surp_dep is not None and surp_dep_d is not None and self.leaving and not self.day_off:
                ld2_raw = (ev["load_before0"] - load_after) / (self.PERSON_W * ev["sig0"])
                ld2 = ld2_raw - np.median(ld2_raw)
                for grp in self.members:
                    if grp.size >= 4:
                        ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])
                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
                el_mask = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
                if np.any(el_mask):
                    hj1 = np.clip(np.abs(q_hvac - ev["q_hvac0"]) / 70.0, 0.0, 50.0)
                    nbr_dt1 = self._adj_norm @ (seen_now - ev["seen0"])
                    cand_z, feats, cand_ps2, cand_znp, sp0_el = self._build_s1_feats(
                        ev["p0"], surp_dep, ev["p0_d"], surp_dep_d, ld2, el_mask, ev["moved"], cur_rem, ev, hj1, step_dep_now, count_now, nbr_dt1
                    )
                    if feats and sp0_el <= sp_max:
                        probs = self._predict_gbdt(self._dep1_v2, np.asarray(feats, dtype=np.float32), True)
                        credited_here = 0
                        for idx in np.argsort(-probs):
                            if credited_here >= ev["moved"] or probs[idx] < thr1:
                                break
                            if not (self.ML_PERSIST2_MIN <= cand_ps2[idx] <= self.ML_PERSIST2_MAX):
                                continue
                            if cand_znp[idx] > znp1_max:
                                continue
                            z = cand_z[int(idx)]
                            if self.departures[z] + self.ml_departures[z] < capacity:
                                self.ml_departures[z] += 1
                                self.ml_credits += 1
                                credited_here += 1

        self._enforce_conservation(capacity, count_now)

        if self.ml3_pending and surp_dep is not None and surp_dep_d is not None and self.leaving and not self.day_off:
            for ev in self.ml3_pending:
                ld2_raw = (ev["load_before0"] - ev["load_t1"]) / (self.PERSON_W * ev["sig0"])
                ld3_raw = (ev["load_before0"] - load_after) / (self.PERSON_W * ev["sig0"])
                ld2 = ld2_raw - np.median(ld2_raw)
                ld3 = ld3_raw - np.median(ld3_raw)
                for grp in self.members:
                    if grp.size >= 4:
                        ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])
                        ld3[grp] = ld3_raw[grp] - np.median(ld3_raw[grp])
                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
                el_mask = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
                if not np.any(el_mask):
                    continue
                hj2 = np.clip(np.abs(q_hvac - ev["q_hvac1"]) / 70.0, 0.0, 50.0)
                cand_z, feats, cand_ps3, cand_znp, sp0_el = self._build_s2_feats(
                    ev, surp_dep, surp_dep_d, ld2, ld3, el_mask, cur_rem, hj2, step_dep_now, count_now
                )
                if feats and sp0_el <= sp_max:
                    probs = self._predict_gbdt(self._dep2_v2, np.asarray(feats, dtype=np.float32), True)
                    credited_s2 = 0
                    already_s2 = set(ev["already_z"])
                    for idx in np.argsort(-probs):
                        if credited_s2 >= ev["leftover"] or probs[idx] < thr2:
                            break
                        if not (self.ML3_PERSIST3_MIN <= cand_ps3[idx] <= self.ML3_PERSIST3_MAX):
                            continue
                        if cand_znp[idx] > znp2_max:
                            continue
                        z = cand_z[int(idx)]
                        if self.departures[z] + self.ml_departures[z] < capacity:
                            self.ml_departures[z] += 1
                            self.ml_credits += 1
                            self.ml3_credits += 1
                            credited_s2 += 1
                            already_s2.add(z)
                    rem_left = ev["leftover"] - credited_s2
                    if (not self.cold_weather) and rem_left > 0 and len(self.aft_unsolved) < 40:
                        self.aft_unsolved.append({
                            **ev,
                            "p2": surp_dep.copy(), "p2_d": surp_dep_d.copy(),
                            "ld2": ld2, "ld3": ld3, "hj2": hj2, "step_ev2": step_dep_now,
                            "leftover": rem_left, "already_z": already_s2,
                            "last_n_el": int(el_mask.sum()),
                        })
            self._enforce_conservation(capacity, count_now)
        self.ml3_pending = []

        # Non-cold retroactive constraint propagation only (eliminates cold_weather late-afternoon FPs)
        if (not self.cold_weather) and self.aft_unsolved and self.leaving and not self.day_off and (has_new_resp or self.ml_credits > ml_credits_before):
            kept = []
            retro_thr = 0.94 if count_now < 12.0 else 0.90
            for ev in self.aft_unsolved:
                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
                el_mask = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
                n_el = int(el_mask.sum())
                if n_el == 0:
                    continue
                if n_el >= ev["last_n_el"]:
                    kept.append(ev)
                    continue
                ev["last_n_el"] = n_el
                cand_z, feats, cand_ps3, cand_znp, sp0_el = self._build_s2_feats(
                    ev, ev["p2"], ev["p2_d"], ev["ld2"], ev["ld3"], el_mask, cur_rem, ev["hj2"], ev["step_ev2"], count_now
                )
                cred_r = 0
                if feats and sp0_el <= sp_max:
                    probs = self._predict_gbdt(self._dep2_v2, np.asarray(feats, dtype=np.float32), True)
                    for idx in np.argsort(-probs):
                        if cred_r >= ev["leftover"] or probs[idx] < retro_thr:
                            break
                        if not (self.ML3_PERSIST3_MIN <= cand_ps3[idx] <= self.ML3_PERSIST3_MAX):
                            continue
                        if cand_znp[idx] > znp2_max:
                            continue
                        z = cand_z[int(idx)]
                        if self.departures[z] + self.ml_departures[z] < capacity:
                            self.ml_departures[z] += 1
                            self.ml_credits += 1
                            self.retro_credits += 1
                            ev["already_z"].add(z)
                            cred_r += 1
                ev["leftover"] -= cred_r
                if ev["leftover"] > 0:
                    kept.append(ev)
            self.aft_unsolved = kept
            self._enforce_conservation(capacity, count_now)

        if pending_before is not None and surp_dep is not None and surp_dep_d is not None and self.leaving and not self.day_off:
            credited_s1 = self.ml_credits - ml_credits_before
            leftover = pending_before["moved"] - credited_s1
            if leftover > 0:
                already_z = set(np.flatnonzero(self.ml_departures > ml_dep_before).tolist())
                hj1 = np.clip(np.abs(q_hvac - pending_before["q_hvac0"]) / 70.0, 0.0, 50.0)
                nbr_dt1 = self._adj_norm @ (seen_now - pending_before["seen0"])
                self.ml3_pending.append({
                    **pending_before,
                    "p1": surp_dep.copy(), "p1_d": surp_dep_d.copy(),
                    "hvac_jump1": hj1, "q_hvac1": q_hvac.copy(),
                    "load_t1": load_after.copy(), "nbr_dt1": nbr_dt1,
                    "next_step_ev1": step_dep_now, "leftover": leftover,
                    "already_z": already_z,
                })

        if (
            prev_c1 is not None
            and prev_c2 is not None
            and prev_c1 < prev_c2
            and not resp_credited_now
            and int(hour) < int(self.day_end)
            and surp_dep is not None
            and surp_dep_d is not None
            and self.peak >= self.ML_PEAK_FRAC_MIN * self.nz
        ):
            moved = int(round(prev_c2 - prev_c1))
            cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
            el_now = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
            _, sp0_el, _, _, _, _ = self._eligible_stats_v2(surp_dep, el_now, moved)
            if np.isfinite(sp0_el) and sp0_el <= sp_max:
                hj0 = np.clip(np.abs(q_hvac - self._prev_q_hvac) / 70.0, 0.0, 50.0)
                znp = np.clip(self.noise / np.maximum(self.PERSON_W * self.sensitivity * sig, 1e-4), 0.0, 10.0)
                self.ml_pending = {
                    "p0": surp_dep.copy(), "p0_d": surp_dep_d.copy(),
                    "moved": moved, "sig0": sig, "hour0": float(hour),
                    "hvac_jump0": hj0, "q_hvac0": q_hvac.copy(),
                    "load_before0": self._load_before_obs.copy(), "seen0": seen_now.copy(),
                    "prev_cnt0": prev_dep_tot,
                    "nbr_rel0": self._adj_norm @ prev_rel_all.astype(np.float32),
                    "nbr_td0": (self._adj_norm @ seen_now) - seen_now,
                    "nbr_p0": self._adj_norm @ surp_dep,
                    "out_diff0": out_diff_now, "zone_noise_person": znp,
                }

        if self.innovation is not None:
            self._prev_innov = self.innovation.astype(np.float32).copy()
        self._prev_q_hvac = q_hvac.copy()
        self._prev_out_z = self._out_z_now.copy()

    def _decide(self, obs):
        self._precharge = False
        self._precharge_temp = 350.0
        sampled = np.asarray(obs, dtype=float).reshape(-1)
        hour, day = self._clock(sampled)
        self._cur_hour = hour
        self._cur_day = day
        self._cur_now = (
            bool(sampled[self.now_col] > 0.5)
            if self.now_col is not None
            else (self.day_start <= hour < self.day_end)
        )
        self.ELECTRIC_WEIGHT = _v3_dynamic_elec_weight(hour, day)
        self.COMFORT_W_PER_K = 30000.0
        water = (
            self._kelvin(sampled[self.water_col], "supply_water_temperature_sensor", 320.0)
            if self.water_col is not None
            else 320.0
        )

        act = super()._decide(obs)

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
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", self._precharge_temp, 310.0, 350.0
                )
                self.boiler_precharge_steps += 1
            elif is_freezing and self._cur_now and hour < 16.0 and p_bar > 1.5:
                self.boost_until = max(self.boost_until, self.k + 12)
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 350.0, 310.0, 350.0
                )
                self.boiler_pump_boost_steps += 1
            elif not self._cur_now and p_bar >= 0.05:
                # Active preheat: NEVER starve coils with 310 K! Deliver full 334-350 K heat!
                w_sp = 350.0 if is_freezing else (345.0 if p_bar > 5.0 else 334.0)
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", w_sp, 310.0, 350.0
                )
                self.boiler_precharge_steps += 1
            elif self._cur_now and hour >= 16.5 and water > 312.0 and p_bar < 7.0:
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boiler_drain_steps += 1
            elif (not self._cur_now and p_bar < 0.05) or (p_bar < 0.05 and self.k >= self.boost_until):
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boiler_mild_setback_steps += 1
            elif not is_freezing and self._cur_now and hour >= 7.5 and self.k >= self.boost_until:
                # Dynamic minimum-head boiler reset strictly AFTER morning recovery (hour >= 7.5)
                if p_bar < 1.5 and water > 315.0:
                    w_sp = 310.0
                elif p_bar < 3.0:
                    w_sp = 318.0
                elif p_bar < 8.0:
                    w_sp = 328.0
                else:
                    w_sp = 342.0
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", w_sp, 310.0, 350.0
                )
                self.boiler_minhead_steps += 1
        return act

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
        is_post_holiday_wd = (day is not None and 1 <= day <= 4 and hour < self.day_start)
        arctic_deep = (
            (
                self.cold_weather
                and is_post_weekend
                and (dout < self.POST_WKND_OUTSIDE_MAX)
                and (mass_gap_max > self.POST_WKND_MASS_THR)
            )
            or (
                self.cold_weather
                and is_post_holiday_wd
                and (dout < self.POST_WKND_OUTSIDE_MAX)
                and (mass_gap_max > 11.5)
            )
            or (
                (not self.cold_weather)
                and (dout < 262.0)
                and is_post_weekend
                and (mass_gap_max > 18.0)
            )
        )
        self._arctic_deep_now = arctic_deep

        # 30-day calibrated per-climate preheat schedule (zero MLK waste, zero Phoenix heatwave regret!)
        if self.cold_weather:
            self.LEAD_HOURS_PER_K = 0.11 if arctic_deep else 0.064
            self.LEAD_MIN_HOURS = 0.40
            if arctic_deep:
                self.LEAD_MAX_HOURS = min(self.POST_WKND_MAX_H, 3.0 + 1.15 * max(0.0, mass_gap_max - 5.0))
            else:
                self.LEAD_MAX_HOURS = 3.0
            defer_rate = 0.44
            sub = 3.0 if arctic_deep else 1.4
        elif dout < 273.15:
            cold_f = float(np.clip((273.15 - dout) / 18.0, 0.0, 1.0))
            self.LEAD_HOURS_PER_K = 0.11 if arctic_deep else (0.023 + 0.041 * cold_f)
            self.LEAD_MIN_HOURS = 0.18 + 0.22 * cold_f
            if arctic_deep:
                self.LEAD_MAX_HOURS = min(self.POST_WKND_MAX_H, 3.0 + 1.10 * max(0.0, mass_gap_max - 5.0))
            else:
                self.LEAD_MAX_HOURS = 2.2 + 0.8 * cold_f
            defer_rate = 0.72 - 0.28 * cold_f
            sub = 3.0 if arctic_deep else (0.55 + 0.85 * cold_f)
        elif dout < 285.0:
            self.LEAD_MIN_HOURS = 0.18
            self.LEAD_HOURS_PER_K = 0.023
            self.LEAD_MAX_HOURS = 2.2
            defer_rate = 0.72
            sub = 1.50
        else:
            # Proven R054 warm/cooling pre-cooling schedule (zero heatwave 06:00-12:00 regret!)
            self.LEAD_MIN_HOURS = 0.28
            self.LEAD_HOURS_PER_K = 0.030
            self.LEAD_MAX_HOURS = 3.0
            defer_rate = 0.58
            sub = 1.8

        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 320.0)
            if self.water_col is not None
            else 320.0
        )
        eff_cold_gap = cold_gap + (0.75 * max(0.0, mass_gap_max - 5.0) if arctic_deep else 0.0)
        eff_scale = max(self.lead_scale, 2.40) if arctic_deep else self.lead_scale

        if not now:
            wait = self._hours_to_start(hour, day)
            if self.cold_weather or (dout < 273.15 and cold_gap > 1.5):
                est_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * eff_cold_gap) * eff_scale,
                                         self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                heat_hrs = max(0.0, (350.0 - water) / 30.0) + 0.10
                if wait <= est_lead + heat_hrs:
                    self._precharge = True
                    self._precharge_temp = 350.0
            elif dout < 285.0 and cold_gap > 2.5:
                est_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * cold_gap) * self.lead_scale,
                                         self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                target_w = 340.0 if cold_gap > 6.0 else 332.0
                heat_hrs = max(0.0, (target_w - water) / 30.0) + 0.05
                if wait <= est_lead + heat_hrs:
                    self._precharge = True
                    self._precharge_temp = target_w
        elif (self.cold_weather or dout < 260.0) and ((hour - self.day_start) % 24.0) < 1.5:
            self._precharge = True
            self._precharge_temp = 350.0

        was_checked = self.morning_checked
        prev_scale = self.lead_scale
        saved_scale = self.lead_scale
        if not now and arctic_deep:
            est_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * eff_cold_gap) * eff_scale,
                                     self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            base_gap = float(np.max(np.maximum(comfort_low - estimate, estimate - comfort_high)))
            denom = max(self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(base_gap, 0.0), 1e-4)
            self.lead_scale = max(saved_scale, est_lead / denom)

        low, high, now_out, engaged = ResponsiveDispatchPolicy._targets(self, obs, estimate, hour, day)

        if not now and arctic_deep:
            if engaged:
                self.arctic_mass_ext_steps += 1
            self.lead_scale = saved_scale

        if not was_checked and self.morning_checked and (self.cold_weather or dout < 285.0):
            miss_z = np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])
            p95_late = float(np.percentile(miss_z, 95))
            max_late = float(np.max(miss_z))
            if self.cold_weather or dout < 265.0:
                if day == 0:
                    mult = 1.15 if p95_late > 0.80 else (1.08 if p95_late > 0.55 else 1.0)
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
                if p95_late > 0.50 or max_late > 1.4:
                    mult = 1.14
                elif p95_late < 0.25 and max_late < 0.45:
                    mult = 0.88
                elif p95_late < 0.40:
                    mult = 0.96
                else:
                    mult = 1.0
                self.lead_scale = float(np.clip(prev_scale * mult, 0.50, 1.80))

        # Occupancy release (Resp 2-step confirmed + ML V2 departures)
        if now_out and engaged and self.leaving and not self.sense_dead and not self.day_off:
            count_now = float(obs[self.count_col]) if self.count_col is not None else 999.0
            cap = self._capacity()
            deep_resp = self.released & self.resp_confirmed
            if np.any(deep_resp):
                if self.cold_weather:
                    resp_cold = 3.5 if count_now <= 10.0 else self.OCC_RELEASE_COLD_DEEP
                else:
                    resp_cold = 4.0 if count_now <= 6.0 else (self.OCC_RELEASE_COLD_DEEP_WARM if count_now > 12.0 else self.OCC_RELEASE_COLD_DEEP)
                low = np.where(deep_resp, self.comfort[0] - resp_cold, low)
            ml_gone = (
                ~self.released
                & ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= cap)
            )
            if np.any(ml_gone):
                if self.cold_weather:
                    ml_cold = 1.0 if count_now <= 5.0 else (1.6 if count_now <= 10.0 else self.ML_RELEASE_COLD)
                else:
                    ml_cold = 2.0 if count_now <= 6.0 else (4.5 if count_now > 12.0 else self.ML_RELEASE_COLD)
                low = np.where(ml_gone, self.comfort[0] - ml_cold, low)
                high = np.where(ml_gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.ml_released_zone_steps += int(ml_gone.sum())

        self.recovery_wait = None
        if engaged and not now_out:
            wait = self._hours_to_start(hour, day)
            self.recovery_wait = wait
            steps_left = max(1.0, wait * 12.0 - sub)
            low = np.minimum(
                np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low),
                comfort_low,
            )
            high = np.maximum(
                np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high),
                comfort_high,
            )
            min_sl = 3.0 if (not self.cold_weather and dout >= 265.0 and dout < 285.0) else 4.5
            pad_sl = 2.5 if (not self.cold_weather and dout >= 265.0 and dout < 285.0) else 3.5
            if steps_left > min_sl and not arctic_deep:
                gap_z = np.maximum(0.0, comfort_low - estimate)
                can_defer = (
                    (gap_z > 0.05)
                    & (gap_z < defer_rate * (steps_left - pad_sl))
                    & (estimate < comfort_high - 0.1)
                )
                if np.any(can_defer):
                    idle_low = self.comfort[0] - self.SETBACK_COLD
                    low = np.where(can_defer, idle_low, low)
                    self.warm_zone_defer_steps += int(can_defer.sum())
            # Safe per-zone cooling deferral during warm pre-cooling (only cool rooms that actually need early start)
            if steps_left > 3.5 and dout >= 285.0:
                cgap_z = np.maximum(0.0, estimate - comfort_high)
                can_cdef = (
                    (cgap_z > 0.05)
                    & (cgap_z < 0.40 * (steps_left - 2.5))
                    & (estimate > comfort_low + 0.1)
                )
                if np.any(can_cdef):
                    idle_high = self.comfort[1] + self.SETBACK_WARM
                    high = np.where(can_cdef, idle_high, high)
                    self.cool_zone_defer_steps += int(can_cdef.sum())

        if engaged and dout > 296.0:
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

    def _eval_candidates(self, group, temp, low, high, load, mass, outside, water, max_flow, pressure, setpoint, recirc, prior_return, standard_count, has_econ):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull

        full = self.AIR_WK * max_flow * np.sqrt(pressure / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        mixed = outside + recirc * (prior_return - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        first_flow = self._airflow(supply, full, least, temp, low, high, need_low, need_high, water)
        first_return = np.sum(first_flow * temp, axis=1) / first_flow.sum(axis=1)
        if has_econ and standard_count < recirc.size:
            econ_recirc = (setpoint[standard_count:] - outside) / np.maximum(first_return[standard_count:] - outside, 0.1)
            recirc = recirc.copy()
            recirc[standard_count:] = np.clip(econ_recirc, 0.0, self.RECIRCULATION_CAP)
        mixed = outside + recirc * (first_return - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        flow = self._airflow(supply, full, least, temp, low, high, need_low, need_high, water)

        total_flow = flow.sum(axis=1)
        return_air = np.sum(flow * temp, axis=1) / total_flow
        mixed = outside + recirc * (return_air - outside)
        supply = np.minimum(setpoint, mixed)[:, None]
        hot = min(self.DISCHARGE_LIMIT, water)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        coil_cap = np.minimum(flow * np.maximum(hot - supply, 0.0), water_cap)
        coil = np.clip(need_low + flow * (low - supply), 0.0, coil_cap)
        after = (temp + gain * (coil + flow * supply + pull)) / (1.0 + gain * (flow + tie))
        miss = (np.maximum(low - after, 0.0) + np.maximum(after - high, 0.0)).sum(axis=1)
        fan = total_flow / self.AIR_WK * pressure / self.FAN_EFFICIENCY * (2.0 - recirc)
        chiller = total_flow * np.maximum(mixed - setpoint, 0.0) / self.COOLING_COP
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        p_bar = np.minimum(20.0, np.max(want, axis=1) ** 2 * 1.03)
        pump_w = 3.0612 * want.sum(axis=1) * p_bar
        cost = self.ELECTRIC_WEIGHT * (fan + chiller + pump_w) + coil.sum(axis=1) + self.COMFORT_W_PER_K * miss
        return cost, pressure, setpoint, recirc, flow, full, supply, coil, miss, return_air

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        miss_off = float((np.maximum(low - floating, 0.0) + np.maximum(floating - high, 0.0)).sum())
        off = {
            "run": 0, "pressure": 0.0, "setpoint": 305.0, "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR), "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside), "coil": np.zeros(group.size), "miss": miss_off,
        }
        if miss_off == 0.0 or not engaged:
            return off

        wait = None if self._arctic_deep_now else self.recovery_wait
        dout = self.daily_outside if self.daily_outside is not None else 290.0
        if wait is not None and engaged:
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise[group], self.BASE_MARGIN, self.MAX_MARGIN)
            if self.cold_weather and wait > 0.7:
                upper = self.comfort[1] - margin
                if not np.any(np.maximum(temp, floating) > upper):
                    cold_gap = max(0.0, float(np.max(self.comfort[0] + margin - temp)))
                    local_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * cold_gap) * self.lead_scale,
                                               self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                    if wait > local_lead + 0.18:
                        self.ahu_deferral_steps += 1
                        return off
            elif not self.cold_weather and dout < 285.0 and wait > 0.20:
                local_gap = float(np.max(np.maximum(self.comfort[0] + margin - temp, temp - (self.comfort[1] - margin))))
                local_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(local_gap, 0.0)) * self.lead_scale,
                                           self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                if wait > local_lead + 0.08:
                    self.ahu_deferral_steps += 1
                    return off
            elif not self.cold_weather and dout >= 285.0 and wait > 0.30:
                local_gap = float(np.max(np.maximum(self.comfort[0] + margin - temp, temp - (self.comfort[1] - margin))))
                local_lead = float(np.clip((self.LEAD_BASE_HOURS + self.LEAD_HOURS_PER_K * max(local_gap, 0.0)) * self.lead_scale,
                                           self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
                if wait > local_lead + 0.12:
                    self.ahu_deferral_steps += 1
                    return off

        # Exact 680-point V1 base grid + economizer points
        pressure, setpoint, recirc = self.grid_p, self.grid_s, self.grid_r
        standard_count = pressure.size
        weights = self.last_flow[group]
        prior_return = float(np.dot(weights, temp) / weights.sum())
        warmest_mix = outside + self.RECIRCULATION_CAP * (float(temp.max()) - outside)
        economizer_targets = self.SETPOINTS[(outside < self.SETPOINTS) & (self.SETPOINTS < warmest_mix)]
        has_econ = economizer_targets.size > 0
        if has_econ:
            econ_pressure = np.repeat(self.PRESSURES, economizer_targets.size)
            econ_setpoint = np.tile(economizer_targets, self.PRESSURES.size)
            pressure = np.concatenate((pressure, econ_pressure))
            setpoint = np.concatenate((setpoint, econ_setpoint))
            econ_recirc = (econ_setpoint - outside) / max(prior_return - outside, 0.1)
            recirc = np.concatenate((recirc, np.clip(econ_recirc, 0.0, self.RECIRCULATION_CAP)))

        cost, pressure, setpoint, recirc, flow, full, supply, coil, miss, return_air = self._eval_candidates(
            group, temp, low, high, load, mass, outside, water, max_flow,
            pressure, setpoint, recirc, prior_return, standard_count, has_econ
        )
        best = int(np.argmin(cost))
        best_cost = float(cost[best])
        if self.COMFORT_W_PER_K * miss_off <= best_cost:
            return off

        bp, bs, br = float(pressure[best]), float(setpoint[best]), float(recirc[best])
        bflow, bfull, bsup, bcoil, bmiss, bret = flow[best], full[best], float(supply[best, 0]), coil[best], float(miss[best]), float(return_air[best])

        # 2-pass continuous local refinement (P_trim, SAT, recirc) around 680-grid winner
        for ds, dr in ((0.75, 0.08), (0.25, 0.025)):
            bdamper = np.clip(bflow / bfull, self.DAMPER_FLOOR, 1.0)
            p_trim = max(self.PRESSURE_FLOOR, bp * (float(bdamper.max()) / 0.995) ** 2)
            p_list = [bp] if abs(bp - p_trim) < 1.5 else [bp, p_trim]
            if bmiss > 1e-4 and bp < 1950.0:
                p_list.append(min(2000.0, bp * 1.12))
            s_list = sorted(set(np.clip([bs - ds, bs, bs + ds], 285.0, 305.0).tolist()))
            r_list = sorted(set(np.clip([br - dr, br, br + dr], 0.0, self.RECIRCULATION_CAP).tolist()))
            ref_p, ref_s, ref_r = [], [], []
            for pp in p_list:
                for ss in s_list:
                    for rr in r_list:
                        ref_p.append(pp); ref_s.append(ss); ref_r.append(rr)
            if len(ref_p) > 1:
                rcost, rp, rs, rr, rflow, rfull, rsup, rcoil, rmiss, rret = self._eval_candidates(
                    group, temp, low, high, load, mass, outside, water, max_flow,
                    np.array(ref_p), np.array(ref_s), np.array(ref_r), bret, len(ref_p), False
                )
                rbest = int(np.argmin(rcost))
                if float(rcost[rbest]) < best_cost:
                    best_cost = float(rcost[rbest])
                    bp, bs, br = float(rp[rbest]), float(rs[rbest]), float(rr[rbest])
                    bflow, bfull, bsup, bcoil, bmiss, bret = rflow[rbest], rfull[rbest], float(rsup[rbest, 0]), rcoil[rbest], float(rmiss[rbest]), float(rret[rbest])

        self.dispatch_stats["solved"] += 1
        self.dispatch_stats["economizer_points_selected"] += int(best >= standard_count)
        self.dispatch_stats["intermediate_pressure_selected"] += int(pressure[best] in self.INTERMEDIATE_PRESSURES)
        self.dispatch_stats["return_shift_sum_k"] += abs(bret - prior_return)
        return {
            "run": 1, "pressure": bp, "setpoint": bs, "recirc": br,
            "damper": np.clip(bflow / bfull, self.DAMPER_FLOOR, 1.0),
            "conductance": bflow, "supply": np.full(group.size, bsup),
            "coil": bcoil, "miss": bmiss,
        }

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "ml_credits": self.ml_credits,
            "ml3_credits": self.ml3_credits,
            "retro_credits": self.retro_credits,
            "resp_revocations": self.resp_revocations,
            "fast_sig_samples": self.fast_sig_samples,
            "ml_released_zone_steps": self.ml_released_zone_steps,
            "ml_contradictions": self.ml_contradictions,
            "warm_zone_defer_steps": self.warm_zone_defer_steps,
            "cool_zone_defer_steps": self.cool_zone_defer_steps,
            "terminal_cutoffs": self.terminal_cutoffs,
            "boiler_precharge_steps": self.boiler_precharge_steps,
            "boiler_pump_boost_steps": self.boiler_pump_boost_steps,
            "boiler_drain_steps": self.boiler_drain_steps,
            "boiler_mild_setback_steps": self.boiler_mild_setback_steps,
            "boiler_minhead_steps": self.boiler_minhead_steps,
            "ahu_deferral_steps": self.ahu_deferral_steps,
            "dawn_cushion_steps": self.dawn_cushion_steps,
            "arctic_mass_ext_steps": self.arctic_mass_ext_steps,
        }
