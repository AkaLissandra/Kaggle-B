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


class ResponsivePulseCoastPolicy(ResponsiveDispatchPolicy):
    """Deadband pulse-and-coast on the 680-point grid with terminal cutoff and pressure trim."""

    PULSE_HORIZONS = (1, 2, 3, 4, 6)
    PULSE_SAVING_RATIO = 0.94
    PULSE_CAP_MARGIN = 0.12
    PULSE_NOISE_SCALE = 0.35
    PULSE_BASE_BUF = 0.03
    PULSE_VERIFY_BUF = 0.015
    PULSE_COND_HEAT = 0.025
    PULSE_COND_COOL = 0.016
    PULSE_MAX_PUMP_BAR = 8.5

    def reset(self):
        super().reset()
        self.allow_pulse = False
        self.steps_left_today = 0
        self.terminal_cutoffs = 0
        self.static_pressure_trims = 0
        self.fan_savings_estimated_wh = 0.0
        self.pulse_selected = 0
        self.pulse_heat_selected = 0
        self.pulse_cool_selected = 0
        self.pulse_coast_steps_planned = 0

    def _targets(self, obs, estimate, hour, day):
        now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        self.allow_pulse = False
        self.steps_left_today = 0
        if now:
            steps_to_end = (self.day_end - hour) * 12.0
            if 0.0 < steps_to_end <= 1.05:
                # Action applied now is scored at the next timestamp (>= day_end),
                # which is in eco mode with zero occupancy.
                idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
                idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)
                self.terminal_cutoffs += 1
                return idle_low, idle_high, now, False
            self.steps_left_today = max(0, int(math.floor(steps_to_end + 1e-6)) - 1)
        low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)
        count = float(obs[self.count_col]) if self.count_col is not None else 1.0
        self.allow_pulse = bool(
            now_out and engaged and np.isfinite(count) and count > 0.0 and self.steps_left_today >= 1
        )
        return low, high, now_out, engaged

    def _trim_pressure(self, plan):
        pressure = plan["pressure"]
        if not plan["run"] or pressure <= self.PRESSURE_FLOOR:
            return plan, False, 0.0
        damper = plan["damper"]
        opening_ratio = float(damper.max()) / 0.995
        trim = max(self.PRESSURE_FLOOR, pressure * opening_ratio ** 2)
        if pressure - trim < 1.0:
            return plan, False, 0.0
        flow = float(plan["conductance"].sum()) / self.AIR_WK
        saved_w = flow * (pressure - trim) * (2.0 - plan["recirc"]) / self.FAN_EFFICIENCY
        trimmed = {**plan, "pressure": trim, "damper": np.clip(damper * math.sqrt(pressure / trim), self.DAMPER_FLOOR, 1.0)}
        return trimmed, True, saved_w * self.STEP_SECONDS / 3600.0

    def _pump_bar_and_power(self, coil, supply, water):
        if not np.any(coil > 1.0):
            return 0.0, 0.0
        lift = np.maximum(water - supply, 1.0)
        want = coil / (self.COIL_WK * lift)
        bar = min(float(np.max(want)) ** 2 * 1.03, 20.0)
        flow_m3s = float(np.sum(want)) * 0.108 / 3600.0
        pump_w = 100000.0 * flow_m3s * bar / 0.98
        return bar, pump_w

    def _plan_energy_cost(self, plan, temp, outside, water):
        flow = plan["conductance"]
        total_flow = float(flow.sum())
        if total_flow <= 0.0:
            return 0.0
        return_air = float(np.dot(flow, temp) / total_flow)
        recirc = plan["recirc"]
        mixed = outside + recirc * (return_air - outside)
        fan = total_flow / self.AIR_WK * plan["pressure"] / self.FAN_EFFICIENCY * (2.0 - recirc)
        chiller = total_flow * max(mixed - plan["setpoint"], 0.0) / self.COOLING_COP
        _, pump_w = self._pump_bar_and_power(plan["coil"], plan["supply"], water)
        return self.ELECTRIC_WEIGHT * (fan + chiller + pump_w) + float(plan["coil"].sum())

    def _passive_affine(self, gain, tie, load, mass, max_k):
        """Exact 2-state (air + thermal mass) passive propagation: T(t) = t_ref(t) + dt(t) * (T0 - 295)."""
        a_m = self.MASS_RATE
        denom = 1.0 + gain * tie
        t_cur = np.full(gain.size, 295.0)
        m_cur = mass + a_m * (t_cur - mass)
        dt_cur = np.ones(gain.size)
        dm_cur = np.full(gain.size, a_m)
        t_seq = np.empty((max_k, gain.size))
        dt_seq = np.empty((max_k, gain.size))
        for idx in range(max_k):
            t_next = (t_cur + gain * (load + tie * m_cur)) / denom
            m_next = m_cur + a_m * (t_next - m_cur)
            dt_next = (dt_cur + gain * tie * dm_cur) / denom
            dm_next = dm_cur + a_m * (dt_next - dm_cur)
            t_seq[idx] = t_next
            dt_seq[idx] = dt_next
            t_cur, m_cur = t_next, m_next
            dt_cur, dm_cur = dt_next, dm_next
        return t_seq, dt_seq

    def _dispatch(self, group, temp, low, high, load, mass, outside, water, max_flow, engaged):
        stats_before = self.dispatch_stats.copy()
        plan0 = super()._dispatch(group, temp, low, high, load, mass, outside, water, max_flow, engaged)
        if not plan0["run"]:
            return plan0

        stats_after_0 = self.dispatch_stats.copy()
        trimmed0, did_trim0, saved0 = self._trim_pressure(plan0)
        if not self.allow_pulse or plan0["miss"] > 0.05 or self.steps_left_today < 1:
            if did_trim0:
                self.static_pressure_trims += 1
                self.fan_savings_estimated_wh += saved0
            return trimmed0

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)
        heating_need = bool(np.any(floating < low)) and not bool(np.any(floating > high))
        cooling_need = bool(np.any(floating > high)) and not bool(np.any(floating < low))
        if not heating_need and not cooling_need:
            if did_trim0:
                self.static_pressure_trims += 1
                self.fan_savings_estimated_wh += saved0
            return trimmed0

        cost0 = self._plan_energy_cost(trimmed0, temp, outside, water)
        if cost0 <= 1.0:
            if did_trim0:
                self.static_pressure_trims += 1
                self.fan_savings_estimated_wh += saved0
            return trimmed0

        after0 = (temp + gain * (plan0["coil"] + plan0["conductance"] * plan0["supply"] + pull)) / (
            1.0 + gain * (plan0["conductance"] + tie)
        )
        p0_bar, _ = self._pump_bar_and_power(plan0["coil"], plan0["supply"], water)
        max_k = min(self.PULSE_HORIZONS[-1], self.steps_left_today)
        t_seq, dt_seq = self._passive_affine(gain, tie, load, mass, max_k)
        noise_g = self.noise[group]

        best_plan = trimmed0
        best_did_trim = did_trim0
        best_saved_wh = saved0
        best_stats = stats_after_0
        best_rate = cost0
        best_k = 0
        best_keff = 0

        for k_try in self.PULSE_HORIZONS:
            if k_try > max_k:
                break
            steps_arr = np.sqrt(np.arange(1, k_try + 1, dtype=float))[:, None]
            buf = (self.PULSE_BASE_BUF + self.PULSE_NOISE_SCALE * noise_g[None, :]) * steps_arr
            if heating_need:
                req = np.max(295.0 + (low[None, :] + buf - t_seq[:k_try]) / np.maximum(dt_seq[:k_try], 1e-6), axis=0)
                cap_hi = np.maximum(low, high - self.PULSE_CAP_MARGIN)
                pulse_low = np.clip(np.maximum(low, req), low, cap_hi)
                pulse_high = high
            else:
                req = np.min(295.0 + (high[None, :] - buf - t_seq[:k_try]) / np.maximum(dt_seq[:k_try], 1e-6), axis=0)
                cap_lo = np.minimum(high, low + self.PULSE_CAP_MARGIN)
                pulse_low = low
                pulse_high = np.clip(np.minimum(high, req), cap_lo, high)

            self.dispatch_stats = stats_before.copy()
            plan_k = super()._dispatch(group, temp, pulse_low, pulse_high, load, mass, outside, water, max_flow, engaged)
            stats_k = self.dispatch_stats.copy()
            if not plan_k["run"]:
                continue

            after_k = (temp + gain * (plan_k["coil"] + plan_k["conductance"] * plan_k["supply"] + pull)) / (
                1.0 + gain * (plan_k["conductance"] + tie)
            )
            miss_orig = float((np.maximum(low - after_k, 0.0) + np.maximum(after_k - high, 0.0)).sum())
            if miss_orig > plan0["miss"] + 1e-4:
                continue

            if heating_need and p0_bar <= self.PULSE_MAX_PUMP_BAR:
                pk_bar, _ = self._pump_bar_and_power(plan_k["coil"], plan_k["supply"], water)
                if pk_bar > self.PULSE_MAX_PUMP_BAR:
                    continue

            # Verify exact consecutive passive coast steps achieved inside [low, high].
            k_eff = 0
            delta0 = after_k - 295.0
            for t_idx in range(k_try):
                t_pred = t_seq[t_idx] + dt_seq[t_idx] * delta0
                vbuf = self.PULSE_VERIFY_BUF * math.sqrt(t_idx + 1)
                if np.all(t_pred >= low + vbuf) and np.all(t_pred <= high - vbuf):
                    k_eff = t_idx + 1
                else:
                    break
            if k_eff < 1:
                continue

            trimmed_k, did_trim_k, saved_k = self._trim_pressure(plan_k)
            cost_k = self._plan_energy_cost(trimmed_k, temp, outside, water)
            cond_coeff = self.PULSE_COND_HEAT if heating_need else self.PULSE_COND_COOL
            cond_pen = cond_coeff * k_eff * float(np.sum(np.abs(after_k - after0) / gain))
            rate_k = (cost_k + cond_pen) / (1.0 + k_eff)
            threshold = best_rate * self.PULSE_SAVING_RATIO if best_k == 0 else best_rate
            if rate_k < threshold:
                best_plan = trimmed_k
                best_did_trim = did_trim_k
                best_saved_wh = saved_k
                best_stats = stats_k
                best_rate = rate_k
                best_k = k_try
                best_keff = k_eff

        self.dispatch_stats = best_stats
        if best_did_trim:
            self.static_pressure_trims += 1
            self.fan_savings_estimated_wh += best_saved_wh
        if best_k > 0:
            self.pulse_selected += 1
            if heating_need:
                self.pulse_heat_selected += 1
            else:
                self.pulse_cool_selected += 1
            self.pulse_coast_steps_planned += best_keff
        return best_plan

    def experiment_diagnostics(self):
        return {
            **super().experiment_diagnostics(),
            "terminal_cutoffs": self.terminal_cutoffs,
            "static_pressure_trims": self.static_pressure_trims,
            "fan_savings_estimated_wh": self.fan_savings_estimated_wh,
            "pulse_selected": self.pulse_selected,
            "pulse_heat_selected": self.pulse_heat_selected,
            "pulse_cool_selected": self.pulse_cool_selected,
            "pulse_coast_steps_planned": self.pulse_coast_steps_planned,
        }
