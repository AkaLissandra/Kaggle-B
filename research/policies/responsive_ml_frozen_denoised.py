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


import base64 as _b64
import json as _json
import zlib as _zlib


class ResponsiveMLFrozenDenoisedPolicy(ResponsiveDispatchPolicy):
    """Round 055: Frozen-prev_innov Causal 3-Model ML Stack + Vectorized NumPy GBDT + Safe Boiler/Lead Shields.

    Built directly on R054's proven backbone (R053 Kaggle LB 0.00922, R054 10/10 held-out confirmation +3.56% vs B0),
    upgraded with four strictly LOBO-audited and long-horizon-verified improvements:
      1. Frozen-prev_innov Thermal Denoiser & 10-Scenario Retrained 3-Model ML Stack (4 dev buildings _1,_2,_4,_5):
         - Eliminates the t0+1/t0+2 prev_innov self-cancellation bug by freezing prev_innov at its pre-event t0-1
           snapshot during multi-step persistence confirmation (for Stage-1 ML, Stage-2 ML, and Responsive verification).
         - Nested 4-building LOBO thermal MAE reduction: -64.8% to -68.9%; uncredited departure recall jumps from
           85.25% (R052/R054) to 96.07% (1125/1171) at 99.56% precision with 7.4x lower near-boundary FP rate (0.17%).
         - Adds thermal-denoised fast_sig warm-start (Day-0 large-building wake-up) and t0+2 ML rebound revocation.
         - Climate-aware dual physical guard: sharp denoised gate (sp0_d <= 0.35, 0.52 <= ps2_d <= 1.70) on non-Arctic
           climates; strict dual raw+denoised guard (sp0_el <= 0.40, znp <= 0.65, 0.55 <= ps2 <= 1.65, ML_THR=0.93)
           in cold_weather verified on 12-day Arctic runs.
         - Vectorized pure-NumPy depth-3 GBDT inference (0.00e+00 numerical diff vs scalar traversal, ~25x faster).
      2. Strictly Non-Freezing (daily_outside >= 273.15 K) Boiler Night-Off & 16:00 Safe Drain:
         - Fixes the 19:00-21:00 empty-tank boiler reheat bug (forces 310 K & clears boost_until when unoccupied and
           not precharging) and starts safe 16:00 tank drain when water > 316 K & p_bar < 4.5 bar, strictly gated
           to non-freezing weather so Arctic coils and Saturday day-0 cold transitions stay 100% protected.
      3. Hot-Day Upper lead_scale Cap (<= 1.60 when daily_outside >= 285 K):
         - Prevents 30-day hot-climate lead_scale ratcheting (e.g. 2.62 on Phoenix) without ever shrinking below 1.0.
      4. Full R054 Long-Horizon Shields & Exact 680-Point Base Grid (+ economizer) + R032 Static Pressure Trim:
         - Extreme-Arctic-only post-weekend shield (cold_weather & daily_outside < 245.5 K & mass_gap_max > 7.5),
           graduated inverse-count cold setback shield, freezing-only boiler precharge/pump boost, warm-zone morning
           deferral, 18:55 terminal cutoff, and cooling dawn cushion (> 296 K).

    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_frozen_denoised"
    HOT_WATER_ACTIVE = 320.0
    HOT_WATER_IDLE = 310.0
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_COLD_DEEP = 6.0
    ML_RELEASE_COLD = 3.0

    # Stage-1 (t0+1) & Stage-2 (t0+2) frozen-prev_innov GBDT parameters
    ML_THR_BASE = 0.92
    ML_THR_LOW_COUNT = 0.95
    ML_THR_VERY_LOW_COUNT = 0.98
    ML3_THR_BASE = 0.95
    ML3_THR_LOW_COUNT = 0.96
    ML3_THR_VERY_LOW_COUNT = 0.985
    ML_DEN_PS2_MIN = 0.52
    ML_DEN_PS2_MAX = 1.70
    ML_DEN_SP0_MAX = 0.35
    # Additional strict raw physical guards enforced in cold_weather
    ML_RAW_PS2_MIN = 0.55
    ML_RAW_PS2_MAX = 1.65
    ML_RAW_ZNP_MAX = 0.65
    ML_RAW_SP0_MAX = 0.40
    ML_PEAK_FRAC_MIN = 0.50

    # Morning recovery & Arctic shield parameters (from R054)
    WARM_DEFER_RATE = 0.22
    POST_WKND_MAX_H = 7.5
    POST_WKND_OUTSIDE_MAX = 245.5
    POST_WKND_MASS_THR = 7.5
    HOT_LEAD_SCALE_MAX = 1.60

    ML_THERMAL_ZLIB_B64 = (
        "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"
        "ooqJ7CrpyaKcj+lO8HPic+ISOpNySwveF2XZd31iawOsyiymyu9QktOaIqHxk7OYu+nWaa9e8LzplkaDWIfVi+5KWqF0wsnjSh2a"
        "rbCRJkOcPbcYO0DMdvbgmLF/ZCwSB33tdLj24qEzXKT4bgOSekxf4kgIafyU3Xw60RuUWvt6M2t9YtaF1vC7XINZSLrvFeRUXnvS"
        "7Dd/PVl/Ul/WBoI6uMhLYMhuMoNZS0TIfI0WgOilksawB6jxubaNmf7RMEj6KHs2xHMgaGDn8jtkz9bYEC98wss1chGtI4GY2DMo"
        "ydhiCW7nQ4nOH5iPU3sZeqTYThVqsT47gyYs5dap7VqJNOwJJWt+dT1zfcgoEpc+6Nh85Cyu3bh1E0fGuXqO1iItHJ/UMwfznxt6"
        "mHzocWdFVZGdlKmaNr1i0Foq0TSVwpi8oLpM4uXZsuWo44YMGmgS2/Zp2qSMS2MnKdHYCsIdp6VB6vowDaWSPZ4UDY88xCQrIrOx"
        "ys0Yr155FKpy0JMvPaBSMvy2xablLYTnTi1Ltu4HjLvsgJdyu8WjuCIs+m2n3KMfn9NA3ljlYHteiZd25dL/oUDDPuvY5owjF5cr"
        "nIeDM09Hra3hCK8unqF3t77jguiDcxFbjIjlWYtca/rXy8CbAnQpIHshPEsfgfkEVqc6X13EokAY3kpKa85Zs+SSa0CSh5qj6FpS"
        "KBsyDwQsDFU67DvhnmWfKT41tiQbUysHeWPttObTp33YYHzEHEcXdWiaVlqrV0Ty/Ah1lnxl3kyRC/t+Vsu576WEHIy08K2PDKKR"
        "WXVphMWdqwoAijoT36EZN3O7Rt84RY763jJU6MB/TKO0eMuj8Vk5LSLBwDK2q9lnHrG6FoI6dmBgwadE2OyhrmEkREd6DRsSWLxk"
        "973wi/S0wcwluMyGYG3QCtgonngkh0wlggclqZ1+wDTrfg7yaA6AQOpNrrVpBahjcVE4cuDXmQK7k+kVjHwp2weaFbuePBkEqLVG"
        "OUIybTzZevMXfIzpri7lxDZyS8kaD3YIq9XRUbfaPsozDgYN8XUJwWWVXXt+zGOqcZUKcJ/NQ5bpDIaE5PuqEODJtzjrstHvMkxG"
        "Ax9rpE86dRBDfqwxkLfL1nnmvhpwOSRlfz6lyFbCa62QeQAHFCHROykMPrTBoD9xzhoSg9T77sHZMgRPZ/YBOM+bnZHMBVBLeleb"
        "1cAjAYNLwJtZEBrQuqJRxRQy/rA83pD+B82ANBLdICILaUAQxG0BEB6GNabJunUk0F5xT0QAvzqEZD1rLt4Fio/svvcZXo8Cx26W"
        "HWtpcctjfk11u7/gYh2r0lqIXumCLC2y5OajTu1ourRoeibMqhPf2sGZ69/rdHCyuwgvbmNSzGSbA9Oita1SgzHszMYt0Ja6nybz"
        "QM6EgHA619h4abN4WRsstusZK3tp4Rg3xN7yJZZ339ycW+3J89TbeaClXEYn07t6o69TVXnZgR6Jr4iDzKRP43iK7yKpyywU0TJE"
        "5LaY0s6vHfd5qLZjRPVcUT+pbF1aS6aU38qlbuqhut4RGb2P3JIjTtoBRRtKLntYbDtyLxHkWOZAGJUy0AFZGsxVSF1p9J+qnLXz"
        "jVWE1HZSlNHTSovDrtU2E7gdB16TftufWe8/tb3RdvBjN5Gm157eFHmJX1n9mkzLAq/aKHSBtkzBl+Tdkcbs0yrkGXN6sB5N6UBn"
        "9gO5QdNCOMjymlLJj06EWFMgpWfOdRXsz7CtUwAmMAbfuoiQ5MvWufcEKo29Mym4tYHHIYx4DVEr9H7Us+q6O04bIXukasu5kHoP"
        "IkU7bwLlnI/Oimm0zpc2HxGfxQCHAbrkZbYBGux2mnulraipn7HIgyriMBJ4smwDeTTC6ENR4NHAThvH0tqXF3tsMLfVOiHtrGxP"
        "Okr4zL3+izG/epPaTw7RlCRwLmMLi5YdVoUKAxbKfDTFD3ASJZfGYTppNdx+OVY6As2K+KVV9IN7+2mwmOHAd00eypFeU+r4pkUv"
        "wn1PmGeyy3m4W4DU1lMARx01MHppcYTUS+dE1pOUB2egovQDma1nkmztdSvvF1lQxCVX+/+FjS7AXT3LKL3ecVTotdHsiTJOJaQy"
        "csNzHEzHI5PKGLS0meotYJNpnA/3QfVItN3Jp73m44M3JWXDo0Ly1yfNJkA9d8makXsjtznoctE+MjnrnJs0SHNHLahXIPEWCOqI"
        "H/LmPNKzpaW9STlvjYUs8vTAWLST18uki/YWVi2qeVdnMuVXba25lOiV0u3Y1F0T8g1vUP/iKIAMi4qs9pwKT5KcPNPoyFTQOHgX"
        "W4iWxnJrM7+aulhOWqyFAxKidnVhr9VJPrOfSgHn0d9QeHAq4v/csVz+pwpv3bfl1P5zY7S1yryDoO76omNWY9pBbt2WIz7A3BL/"
        "fk68Gp2m1LhjnYVt1ml8VTO7bKJy8LPZ4z+O/DG42cq87L75tMswMFlWmaMX9GxvOGR51N/qtKVPMfZLEGctRlplN+fSbtxVXp5O"
        "UcBQx+XYESzUD3/9H5Iaf8E="
    )

    ML_STAGE1_ZLIB_B64 = (
        "eNrNXeuOG8fRfRf9XhNd1V19yasExkKx1ok+yJKwko3AQd79O3WZK4fkKtFSQQx7yB2SM2eqTp26dOdfb95/fP/1zV9+SieRXlN5"
        "ePPh+c1f0in1hze/Pr39+vvz05c3f/nrm8/pzcObP9Pj0wf89+unz3H097efH3/5/Wu8+vL5+entu3jxjz/e/vL4f7//5p/89PHp"
        "8eOn91+eHj8/PX/59BHv/fbpj6d3j78+v/0FLz58+vujvYHj56ffHn95+xlHb/F9j/gTDn/59PvHr9PZb//x++OX938+xd8+k/4L"
        "3/v+y1e2L/gbzn6n7/75+PkLz1fNm6uOV+/wqcf3+PLPPL3Sq7VXfkeP0wfne9Kv/vj0z6+P757s+MMnnPXuWX/h46fn3/Sv+MQj"
        "buh5vi1gZq9xHeRfp5e2f+v56Q/90sc/V3i+/aB/0p+L+//4t+fHZ3z/6uXXd+9//TXFi3dfKY7wo789vf3oP//uyQ5oOgjE4qVD"
        "hePdo92/szrHIJ1fTZcbb/yMvz8/mfn8682v+HceD1ke+sNPrP/kvDmYXuqncC4sMFHC6enUC9XcHvjEZYwkOOeU4l96Vmem7XvU"
        "euKxnCKJiJdT8Asf8Av0gB99+In0nxr/HfovIn+F8+AKf+0P8lDi7y3+S8n+zfOJf+BEu5rUW9YfzdIHNzuq3Fh/6CQt5dL1vUo0"
        "pODeGEd6qelUaIxScJdllDQ6/lZ5EBxSb6gPyaRv5dL6A75pVKoKSSud88//fjgEeIt0HucAd3GASy50BDCXU62FU9sBnKVIgK74"
        "9pLr6+Nr8NZuaOWcWoqjUsjQTdyKIQ64Mylc3OxxsB2QIU8VmCry0ip1e1SJS2Z7q8PQFN7MXXA6nzKeSes7fFkC1xnadMN02wn4"
        "1rpBcYKSW+U+QVlwV+m6qU4ojQ2IdQUi/ukLiFvzLExunkl4VD/qSQFUeyvczFBLkcq4rdOQ1hwaHmM0fdgld1brlCxEBtbA54DK"
        "iaQmkQvGSLJBjM8gK7mVetXbAU/NY+f+K9/Gg6+9lXwnT+dRRC+BO4xs+FGprD8ATHrr5rot1aGWwFnYfSyPpp5Jp1QTw/dxW33U"
        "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"
        "pfYsvjcb7gd65Od//z++pmNB"
    )

    ML_STAGE2_ZLIB_B64 = (
        "eNrFXeuO22aSfRf/bje+uny3eZXBoOGNO7NZJLbhOIPFLObd99SFEklRcjtxy0DgUGrdWKw6derK/3vzy4dfvrz529vyWOtoRR/e"
        "/Pr5zd/KYxkPb35+fvflj8/Pv7/529/ffCpvHt78uzw9/4r/f/n4KY/++e7T009/fMlHv3/6/PzufT7473+9++npf/74Ld758cPz"
        "04ePv/z+/PTp+fPvHz/gud8+/uv5/dPPn9/9hAe/fvznkz+B48/Pvz399O4Tjt7h857wJxz+9PGPD1+WV7/77z+efv/l38/5t09k"
        "/+Bzf/n9C/sH/Bde/d6e/ffTp9/59Kt586vz0Xu86+kXfPgnXh7Zr/VHcUZPyxtP52Qf/eH5f788vX/2418/4lXvP9s3fPj4+Tf7"
        "K97xhBP6fDotyMwf43dQfJz9tP1Tn5//ZR/69O+VPN/9an+yr8vz//Bfn58+4/NXD7+8/+Xnn0s+eP+F8ghf+tvzuw/x9e+f/YCW"
        "g5RYPgxR4Xh3affPrF7jIj09Wn7u6QkXYX6LnK+LPfvbLx+e8EP8FfbFcvpA2XyZ7K+RbK6RrK6R7K4Rr64Rr6+RLNfoE28lIStJ"
        "yMV5y+a8T4/+gYefn91K/u/Nz/hX5oPUh/Hwlu0/kc3B8tDehdfC0AoVvLw8DqUm/YEfWecsFa95LPmPvWow0/Y56qPwPL+kFiI+"
        "vwTf8Cu+gR7wpQ9vyf5r+f9p/xDFI7wOFv/38VAfNP/e8/9U/F8+vfBfeKH/mjK62JdKHZO7HzXubF/0WHsRHfZcI5pVcW6MI/up"
        "5VFpTlWcpU4tc+BvjScBd+yExqxC9pRoHw/4pNmomUi6DpZ//OfhUMBbScu8FPCoIWAVpSMBsz62plz6TsBStabQTb5Dpb2+fF28"
        "bbi0REoveaRKLt3CXV3iELeQiYu7Xw72A3LJU4NMTfK1Nxp+qQqrsD81oGgmXuFR8XJ+FFyTPnby5ZpyPYm2fEV1+yPk29pGioso"
        "uTceiygVZ1Vuq+oipbkRYlsJEf+NsxC36qlMoZ6l8mxxNIoJ0PRNubuiqtbGOK3HWXsP0fCcs9vFVhls2lmlErmwJt4HqTxSbaXW"
        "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"
        "ZhD3j//8P7eYRd8="
    )

    def __init__(self, building_meta_data, action_spec=None):
        self._th_model = self._compile_gbdt(self._decode_b64(self.ML_THERMAL_ZLIB_B64))
        self._ml_model = self._compile_gbdt(self._decode_b64(self.ML_STAGE1_ZLIB_B64))
        self._ml3_model = self._compile_gbdt(self._decode_b64(self.ML_STAGE2_ZLIB_B64))
        super().__init__(building_meta_data, action_spec)
        self._area_log = np.log(np.maximum(self.area, 4.0) / 120.0)
        self._ahu_size_log = np.array(
            [math.log(max(self.members[self.zone_ahu[z]].size, 1)) for z in range(self.nz)],
            dtype=np.float64,
        )
        self._adj_norm, self._ext_frac = self._extract_floorplan_graph(
            building_meta_data.get("zone_map"), self.nz
        )

    @staticmethod
    def _decode_b64(blob):
        return _json.loads(_zlib.decompress(_b64.b64decode(blob.encode("ascii"))).decode("utf-8"))

    @staticmethod
    def _compile_gbdt(model):
        trees = []
        for tr in model["trees"]:
            trees.append((
                np.asarray(tr["f"], dtype=np.int32),
                np.asarray(tr["t"], dtype=np.float64),
                np.asarray(tr["l"], dtype=np.int32),
                np.asarray(tr["r"], dtype=np.int32),
                np.asarray(tr["v"], dtype=np.float64),
            ))
        return {"init": float(model["init"]), "lr": float(model["lr"]), "trees": trees}

    @staticmethod
    def _predict_gbdt(cmodel, X, is_clf=True):
        """Vectorized pure-NumPy depth-3 GBDT inference (bit-exact with scalar traversal)."""
        n = X.shape[0]
        raw = np.full(n, cmodel["init"], dtype=np.float64)
        lr = cmodel["lr"]
        rows = np.arange(n, dtype=np.int32)
        for f, th, lf, rg, val in cmodel["trees"]:
            nodes = np.zeros(n, dtype=np.int32)
            for _ in range(4):
                is_int = lf[nodes] != -1
                if not np.any(is_int):
                    break
                feat_idx = np.maximum(f[nodes], 0)
                go_l = X[rows, feat_idx] <= th[nodes]
                nodes = np.where(is_int, np.where(go_l, lf[nodes], rg[nodes]), nodes)
            raw += lr * val[nodes]
        if is_clf:
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        return raw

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
            ext = np.zeros(nz, dtype=np.float32)
            for r, c in np.argwhere(grid == 1):
                if 0 < r < rows - 1:
                    u, d = label[r - 1, c], label[r + 1, c]
                    if u > 0 and d > 0 and u != d:
                        adj[u - 1, d - 1] += 1.0
                        adj[d - 1, u - 1] += 1.0
                    elif u > 0 and grid[r + 1, c] == 2:
                        ext[u - 1] += 1.0
                    elif d > 0 and grid[r - 1, c] == 2:
                        ext[d - 1] += 1.0
                if 0 < c < cols - 1:
                    l, rg = label[r, c - 1], label[r, c + 1]
                    if l > 0 and rg > 0 and l != rg:
                        adj[l - 1, rg - 1] += 1.0
                        adj[rg - 1, l - 1] += 1.0
                    elif l > 0 and grid[r, c + 1] == 2:
                        ext[l - 1] += 1.0
                    elif rg > 0 and grid[r, c - 1] == 2:
                        ext[rg - 1] += 1.0
            tot_perim = adj.sum(axis=1) + ext
            ext_frac = np.where(tot_perim > 0, ext / tot_perim, 0.0).astype(np.float32)
            row_sum = adj.sum(axis=1, keepdims=True)
            adj_norm = np.where(row_sum > 0, adj / np.maximum(row_sum, 1e-6), 0.0).astype(np.float32)
            return adj_norm, ext_frac
        except Exception:
            return adj, ext_frac

    def reset(self):
        super().reset()
        self.ml_departures = np.zeros(self.nz, dtype=int)
        self.ml_invalid = np.zeros(self.nz, dtype=bool)
        self.ml_pending = None
        self.ml3_pending = []
        self.ml_s1_verify = []
        self.resp_confirmed = np.zeros(self.nz, dtype=bool)
        self.resp_pending = []
        self._load_before_obs = np.zeros(self.nz)
        self._pre_seen = None
        self._pre_mass = None
        self._pre_noise = np.zeros(self.nz)
        self._pre_gain_ratio = np.ones(self.nz, dtype=np.float32)
        self._prev_innov = np.zeros(self.nz, dtype=np.float32)
        self._q_hvac_now = np.zeros(self.nz)
        self._prev_q_hvac = np.zeros(self.nz)
        self.recovery_wait = None
        self._precharge = False
        self._precharge_temp = 350.0
        self._cur_hour = 6.0
        self._cur_now = False
        self._arctic_deep_now = False
        # Diagnostics
        self.ml_credits = 0
        self.ml3_credits = 0
        self.ml_revocations = 0
        self.resp_revocations = 0
        self.fast_sig_samples = 0
        self.ml_released_zone_steps = 0
        self.ml_contradictions = 0
        self.warm_zone_defer_steps = 0
        self.terminal_cutoffs = 0
        self.static_pressure_trims = 0
        self.fan_savings_estimated_wh = 0.0
        self.boiler_precharge_steps = 0
        self.boiler_pump_boost_steps = 0
        self.boiler_drain_steps = 0
        self.boiler_night_off_steps = 0
        self.boiler_mild_setback_steps = 0
        self.ahu_deferral_steps = 0
        self.dawn_cushion_steps = 0
        self.arctic_mass_ext_steps = 0

    def _compute_surprise(self, innovation, sensitivity):
        raw = -innovation / np.maximum(self.PERSON_W * sensitivity, 1e-6)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        return surprise

    @staticmethod
    def _eligible_stats(vals, el_mask, moved):
        el_idx = np.flatnonzero(el_mask)
        n_el = el_idx.size
        if n_el == 0:
            return 0.0, 9.9, np.zeros(vals.size, dtype=bool), 0.25
        v_el = vals[el_idx]
        spread = 1.4826 * float(np.median(np.abs(v_el)))
        ord_el = el_idx[np.argsort(-v_el)]
        top = np.zeros(vals.size, dtype=bool)
        top[ord_el[:min(moved, n_el)]] = True
        cut = float(vals[ord_el[moved]]) if n_el > moved else -1.0
        top1 = float(vals[ord_el[0]])
        return cut, spread, top, top1

    def _predict_thermal_resid(self, obs, hr, prev_innov_override=None):
        """Predict 1-step thermal residual; supports frozen prev_innov from t0-1 at t0+1/t0+2."""
        if self._pre_seen is None or self._pre_mass is None:
            return np.zeros(self.nz, dtype=np.float64)
        outside_vals = [
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
            for c in self.outside_col
            if c is not None
        ]
        amb_obs = float(np.mean(outside_vals)) if outside_vals else 290.0
        seen_pre = self._pre_seen
        nbr_tdiff = (self._adj_norm @ seen_pre) - seen_pre
        sin_h = math.sin(2.0 * math.pi * hr / 24.0)
        cos_h = math.cos(2.0 * math.pi * hr / 24.0)
        pi = self._prev_innov if prev_innov_override is None else prev_innov_override
        X = np.empty((self.nz, 15), dtype=np.float32)
        X[:, 0] = seen_pre - self._pre_mass
        X[:, 1] = seen_pre - amb_obs
        X[:, 2] = self._q_hvac_now / 1000.0
        X[:, 3] = (self._q_hvac_now - self._prev_q_hvac) / 1000.0
        X[:, 4] = self._pre_noise
        X[:, 5] = pi
        X[:, 6] = self._load_before_obs / 1000.0
        X[:, 7] = self._pre_gain_ratio
        X[:, 8] = self._area_log
        X[:, 9] = sin_h
        X[:, 10] = cos_h
        X[:, 11] = seen_pre - self.comfort[0]
        X[:, 12] = self.comfort[1] - seen_pre
        X[:, 13] = nbr_tdiff
        X[:, 14] = self._ext_frac
        return self._predict_gbdt(self._th_model, X, is_clf=False)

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

    def _get_sig(self):
        return float(np.median(self.samples)) if len(self.samples) >= self.OCC_MIN_SAMPLES else None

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
            elif not is_freezing and not self._cur_now:
                # Non-freezing night-off fix: never reheat empty boiler tank at 19:00-21:00
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boost_until = -1
                self.boiler_night_off_steps += 1
            elif is_freezing and self._cur_now and hour < 16.5 and p_bar > 3.5:
                self.boost_until = max(self.boost_until, self.k + 12)
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 350.0, 310.0, 350.0
                )
                self.boiler_pump_boost_steps += 1
            elif not is_freezing and self._cur_now and hour >= 16.0 and water > 316.0 and p_bar < 4.5:
                # Non-freezing safe early tank drain (16:00+)
                act["continuous_action"][self.water_slot[0]] = self._encode(
                    "supply_water_temperature_setpoint", 310.0, 310.0, 350.0
                )
                self.boiler_drain_steps += 1
            elif is_freezing and self._cur_now and hour >= 17.5 and water > 318.0 and p_bar < 5.0:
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
        # Climate-aware ML probability thresholds (strict in cold_weather)
        if self.cold_weather:
            thr_base, thr_low, thr_vlow = 0.93, 0.965, 0.985
            thr3_base, thr3_low, thr3_vlow = 0.96, 0.975, 0.99
        else:
            thr_base, thr_low, thr_vlow = self.ML_THR_BASE, self.ML_THR_LOW_COUNT, self.ML_THR_VERY_LOW_COUNT
            thr3_base, thr3_low, thr3_vlow = self.ML3_THR_BASE, self.ML3_THR_LOW_COUNT, self.ML3_THR_VERY_LOW_COUNT

        prev_dep_resp = self.departures.copy()
        prev_count_1 = self.count_1
        prev_count_2 = self.count_2
        prev_cred = self.stats["departures_credited"]
        hour, _ = self._clock(obs)
        q_hvac = self._q_hvac_now
        load_after = self.load.copy()

        # 0. Thermal-denoised fast_sig warm-start (wakes up large/noisy buildings on Day 0 morning)
        if (
            not self.sense_dead
            and len(self.samples) < self.OCC_MIN_SAMPLES
            and prev_count_1 is not None
            and prev_count_2 is not None
            and prev_count_1 != prev_count_2
            and self.innovation is not None
            and self.sensitivity is not None
        ):
            chg = prev_count_1 - prev_count_2
            mv = int(round(abs(chg)))
            if 1 <= mv <= 8 and self.nz >= mv + 2:
                th_hat_fs = self._predict_thermal_resid(obs, hour)
                raw_c = math.copysign(1.0, chg) * (self.innovation - th_hat_fs) / np.maximum(
                    self.PERSON_W * self.sensitivity, 1e-6
                )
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
                        if 0.70 < v < 1.50 and v > 6.5 * sp_c and v > 2.6 * max(cut_c, 0.0):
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

        super()._sense(obs)

        if self.sense_dead or self.day_off or (self.count_1 == 0.0 and prev_count_1 == 0.0):
            self.ml_departures.fill(0)
            self.ml_invalid.fill(False)
            self.ml_pending = None
            self.ml3_pending = []
            self.ml_s1_verify = []
            self.resp_confirmed.fill(False)
            self.resp_pending = []
            if self.innovation is not None:
                self._prev_innov = self.innovation.astype(np.float32).copy()
            self._prev_q_hvac = q_hvac.copy()
            return

        new_resp = self.departures - prev_dep_resp
        has_new_resp = bool(np.any(new_resp > 0))
        resp_credited_now = self.stats["departures_credited"] > prev_cred
        sig = self._get_sig()
        surp_now = None
        surp_den_now = None
        need_any = (
            self.ml_pending is not None
            or bool(self.ml3_pending)
            or bool(self.ml_s1_verify)
            or bool(self.resp_pending)
            or has_new_resp
            or (
                prev_count_1 is not None
                and prev_count_2 is not None
                and prev_count_1 < prev_count_2
                and not resp_credited_now
                and int(hour) < int(self.day_end)
            )
        )
        if need_any and self.innovation is not None and self.sensitivity is not None and sig is not None and sig > 1e-3:
            surp_now = self._compute_surprise(self.innovation, self.sensitivity) / sig
            th_hat_now = self._predict_thermal_resid(obs, hour)
            surp_den_now = self._compute_surprise(self.innovation - th_hat_now, self.sensitivity) / sig

        capacity = self._capacity()
        count_now = float(obs[self.count_col]) if self.count_col is not None else 0.0
        seen_now = self.seen.copy() if self.seen is not None else np.full(self.nz, 294.0)
        step_dep_now = float(
            max(0.0, (prev_count_2 - prev_count_1) if (prev_count_1 is not None and prev_count_2 is not None) else 0.0)
        )

        # A. Verify pending Responsive 1-step credits at t0+1 with frozen prev_innov
        if self.resp_pending and surp_now is not None:
            for z, delta, p0_z, p0_d_z, pi0 in self.resp_pending:
                th1_r = self._predict_thermal_resid(obs, hour, prev_innov_override=pi0)
                surp1_d_r = self._compute_surprise(self.innovation - th1_r, self.sensitivity) / sig
                p1_z = float(surp_now[z])
                p1_d_z = float(surp1_d_r[z])
                ps2_z = 0.84 * (p0_z + min(p1_z, 0.35))
                ps2_d_z = 0.84 * (p0_d_z + min(p1_d_z, 0.35))
                if (p1_z < -0.45 and ps2_d_z < 0.40) or (ps2_z < 0.25 and ps2_d_z < 0.30):
                    self.departures[z] = max(0, int(self.departures[z]) - delta)
                    self.released[z] = bool(self.departures[z] >= capacity)
                    self.resp_confirmed[z] = False
                    self.resp_revocations += 1
                elif ps2_d_z >= 0.50 and p1_d_z >= -0.20 and (not self.cold_weather or (ps2_z >= 0.55 and p1_z >= -0.25)):
                    if self.released[z]:
                        self.resp_confirmed[z] = True
            self.resp_pending = []

        if has_new_resp and surp_now is not None and surp_den_now is not None:
            pi0_snap = self._prev_innov.copy()
            for z in np.flatnonzero(new_resp > 0):
                zi = int(z)
                self.resp_pending.append((zi, int(new_resp[zi]), float(surp_now[zi]), float(surp_den_now[zi]), pi0_snap))

        # B. Stage-1 t0+2 ML rebound revocation (frozen prev_innov)
        if self.ml_s1_verify and surp_now is not None:
            for z, ps2_d_z, pi0 in self.ml_s1_verify:
                th2_v = self._predict_thermal_resid(obs, hour, prev_innov_override=pi0)
                s2_d_v = self._compute_surprise(self.innovation - th2_v, self.sensitivity) / sig
                p2_d_z = float(s2_d_v[z])
                ps3_d_z = ps2_d_z + 0.84 * min(p2_d_z, 0.25)
                if p2_d_z < -0.45 and ps3_d_z < 0.40 and self.ml_departures[z] > 0:
                    self.ml_departures[z] -= 1
                    self.ml_revocations += 1
            self.ml_s1_verify = []

        # 1. Stage-1 (t0+1): Frozen-prev_innov denoised 43-feat GBDT
        pending_before = self.ml_pending
        ml_credits_before = self.ml_credits
        ml_dep_before = self.ml_departures.copy()
        p1_d_frozen = None
        if self.ml_pending is not None:
            ev = self.ml_pending
            self.ml_pending = None
            if surp_now is not None and self.leaving and not self.day_off:
                th1_f = self._predict_thermal_resid(obs, hour, prev_innov_override=ev["prev_innov0"])
                p1_d_frozen = self._compute_surprise(self.innovation - th1_f, self.sensitivity) / sig
                p0, p1 = ev["p0"], surp_now
                p0_d, p1_d = ev["p0_d"], p1_d_frozen
                ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
                ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))

                ld2_raw = (ev["load_before0"] - load_after) / (self.PERSON_W * ev["sig0"])
                ld2 = ld2_raw - np.median(ld2_raw)
                for grp in self.members:
                    if grp.size >= 4:
                        ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])

                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
                el_mask = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
                n_el = int(el_mask.sum())
                moved = ev["moved"]
                if n_el > 0:
                    cut0_el, sp0_el, top0_el, top1_p0 = self._eligible_stats(p0, el_mask, moved)
                    cut2_el, sp2_el, top2_el, top1_ps2 = self._eligible_stats(ps2, el_mask, moved)
                    cut0_d, sp0_d, _, _ = self._eligible_stats(p0_d, el_mask, moved)
                    cut2_d, sp2_d, top2_d, _ = self._eligible_stats(ps2_d, el_mask, moved)
                    sp0_all = 1.4826 * float(np.median(np.abs(p0)))
                    hj1 = np.clip(np.abs(q_hvac - ev["q_hvac0"]) / 70.0, 0.0, 50.0)
                    count_frac = count_now / max(self.peak, 1.0)
                    n_el_ratio = float(min(n_el / max(moved, 1), 20.0))
                    nbr_dt1 = self._adj_norm @ (seen_now - ev["seen0"])

                    cand_zones, feats, cand_ps2, cand_ps2_d, cand_znp = [], [], [], [], []
                    for z in np.flatnonzero(el_mask):
                        p0z, p1z, ps2z = float(p0[z]), float(p1[z]), float(ps2[z])
                        p0dz, p1dz, ps2dz = float(p0_d[z]), float(p1_d[z]), float(ps2_d[z])
                        if p0z < 0.20 and ps2z < 0.25 and p0dz < 0.20 and ps2dz < 0.25:
                            continue
                        reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
                        z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
                        zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
                        zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
                        n2 = max(1.0, round(ps2z))
                        znp_z = float(ev["zone_noise_person"][z])
                        cand_zones.append(int(z))
                        cand_ps2.append(ps2z)
                        cand_ps2_d.append(ps2dz)
                        cand_znp.append(znp_z)
                        feats.append([
                            p0z, z0_el, float(top0_el[z]), float(p0z - cut0_el), float(sp0_el),
                            float(ev["hvac_jump0"][z]), znp_z,
                            float(moved / self.nz), float(math.log1p(moved)), float(cur_rem[z]),
                            float(self._area_log[z]), float(count_frac), float(self._ahu_size_log[z]),
                            p1z, ps2z, reb1, zp2_el, float(top2_el[z]),
                            float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                            float(sp2_el), float(hj1[z]), float(min(step_dep_now, 10.0)),
                            float(np.clip(ld2[z], -5.0, 5.0)),
                            n_el_ratio,
                            float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                            float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                            float(ev["prev_dep0"][z]), float(sp0_all),
                            float(self._ext_frac[z]), float(ev["nbr_rel0"][z]), float(ev["nbr_td0"][z]),
                            float(nbr_dt1[z]), float(ev["nbr_p0"][z]),
                            p0dz, p1dz, ps2dz, zp2_d,
                            float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
                        ])
                    spread_ok = (sp0_d <= self.ML_DEN_SP0_MAX) and (
                        (not self.cold_weather) or (sp0_el <= self.ML_RAW_SP0_MAX)
                    )
                    if feats and spread_ok:
                        probs = self._predict_gbdt(self._ml_model, np.asarray(feats, dtype=np.float32), True)
                        thr = thr_vlow if count_now < 5.0 else (thr_low if count_now < 12.0 else thr_base)
                        credited_here = 0
                        for idx in np.argsort(-probs):
                            if credited_here >= moved or probs[idx] < thr:
                                break
                            if not (self.ML_DEN_PS2_MIN <= cand_ps2_d[idx] <= self.ML_DEN_PS2_MAX):
                                continue
                            if self.cold_weather:
                                if not (self.ML_RAW_PS2_MIN <= cand_ps2[idx] <= self.ML_RAW_PS2_MAX):
                                    continue
                                if cand_znp[idx] > self.ML_RAW_ZNP_MAX:
                                    continue
                            z = cand_zones[int(idx)]
                            if self.departures[z] + self.ml_departures[z] < capacity:
                                self.ml_departures[z] += 1
                                self.ml_credits += 1
                                credited_here += 1
                                self.ml_s1_verify.append((z, cand_ps2_d[idx], ev["prev_innov0"]))

        self._enforce_conservation(capacity, count_now)

        # 2. Stage-2 (t0+2): Frozen-prev_innov denoised 61-feat GBDT on leftover slots
        if self.ml3_pending and surp_now is not None and self.leaving and not self.day_off:
            for ev in self.ml3_pending:
                th2_f = self._predict_thermal_resid(obs, hour, prev_innov_override=ev["prev_innov0"])
                p2_d_f = self._compute_surprise(self.innovation - th2_f, self.sensitivity) / sig
                p0, p1, p2 = ev["p0"], ev["p1"], surp_now
                p0_d, p1_d, p2_d = ev["p0_d"], ev["p1_d"], p2_d_f
                ps2 = 0.84 * (p0 + np.minimum(p1, 0.35))
                ps3 = 0.84 * (p0 + np.minimum(p1, 0.35) + np.minimum(p2, 0.25))
                ps2_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35))
                ps3_d = 0.84 * (p0_d + np.minimum(p1_d, 0.35) + np.minimum(p2_d, 0.25))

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
                n_el = int(el_mask.sum())
                moved = ev["moved"]
                leftover = ev["leftover"]
                already_z = ev["already_z"]
                if n_el == 0:
                    continue

                cut0_el, sp0_el, top0_el, top1_p0 = self._eligible_stats(p0, el_mask, moved)
                cut2_el, sp2_el, top2_el, top1_ps2 = self._eligible_stats(ps2, el_mask, moved)
                cut3_el, sp3_el, top3_el, _ = self._eligible_stats(ps3, el_mask, moved)
                cut0_d, sp0_d, _, _ = self._eligible_stats(p0_d, el_mask, moved)
                cut2_d, sp2_d, top2_d, _ = self._eligible_stats(ps2_d, el_mask, moved)
                cut3_d, sp3_d, top3_d, _ = self._eligible_stats(ps3_d, el_mask, moved)
                sp0_all = 1.4826 * float(np.median(np.abs(p0)))
                hj2 = np.clip(np.abs(q_hvac - ev["q_hvac1"]) / 70.0, 0.0, 50.0)
                count_frac = count_now / max(self.peak, 1.0)
                n_el_ratio = float(min(n_el / max(moved, 1), 20.0))

                cand_z, feats, cand_ps3, cand_ps3_d, cand_znp = [], [], [], [], []
                for z in np.flatnonzero(el_mask):
                    if int(z) in already_z:
                        continue
                    p0z, p1z, p2z = float(p0[z]), float(p1[z]), float(p2[z])
                    ps2z, ps3z = float(ps2[z]), float(ps3[z])
                    p0dz, p1dz, p2dz = float(p0_d[z]), float(p1_d[z]), float(p2_d[z])
                    ps2dz, ps3dz = float(ps2_d[z]), float(ps3_d[z])
                    if p0z < 0.20 and ps2z < 0.25 and p0dz < 0.20 and ps2dz < 0.25:
                        continue
                    reb1 = float(np.clip(p1z / max(p0z, 0.25), -3.0, 3.0))
                    reb2 = float(np.clip(p2z / max(p0z, 0.25), -3.0, 3.0))
                    z0_el = float(np.clip(p0z / max(sp0_el, 0.04), -10.0, 50.0))
                    zp2_el = float(np.clip(ps2z / max(sp2_el, 0.04), -10.0, 50.0))
                    zp3_el = float(np.clip(ps3z / max(sp3_el, 0.04), -10.0, 50.0))
                    zp2_d = float(np.clip(ps2dz / max(sp2_d, 0.04), -10.0, 50.0))
                    zp3_d = float(np.clip(ps3dz / max(sp3_d, 0.04), -10.0, 50.0))
                    n2, n3 = max(1.0, round(ps2z)), max(1.0, round(ps3z))
                    znp_z = float(ev["zone_noise_person"][z])
                    cand_z.append(int(z))
                    cand_ps3.append(ps3z)
                    cand_ps3_d.append(ps3dz)
                    cand_znp.append(znp_z)
                    feats.append([
                        p0z, z0_el, float(top0_el[z]), float(p0z - cut0_el), float(sp0_el),
                        float(ev["hvac_jump0"][z]), znp_z,
                        float(moved / self.nz), float(math.log1p(moved)), float(cur_rem[z]),
                        float(self._area_log[z]), float(count_frac), float(self._ahu_size_log[z]),
                        p1z, ps2z, reb1, zp2_el, float(top2_el[z]),
                        float(ps2z - cut2_el), float(abs(ps2z - n2)), float(abs(ps2z - 1.0)),
                        float(sp2_el), float(ev["hvac_jump1"][z]), float(min(ev["next_step_dep1"], 10.0)),
                        float(np.clip(ld2[z], -5.0, 5.0)),
                        n_el_ratio,
                        float(np.clip(p0z / max(top1_p0, 0.25), -3.0, 3.0)),
                        float(np.clip(ps2z / max(top1_ps2, 0.25), -3.0, 3.0)),
                        float(ev["prev_dep0"][z]), float(sp0_all),
                        float(self._ext_frac[z]), float(ev["nbr_rel0"][z]), float(ev["nbr_td0"][z]),
                        float(ev["nbr_dt1"][z]), float(ev["nbr_p0"][z]),
                        p0dz, p1dz, ps2dz, zp2_d,
                        float(p0dz - cut0_d), float(ps2dz - cut2_d), float(top2_d[z]), float(sp0_d),
                        p2z, ps3z, reb2, float(min(p1z, p2z)), zp3_el,
                        float(top3_el[z]), float(ps3z - cut3_el), float(abs(ps3z - n3)), float(abs(ps3z - 1.0)),
                        float(sp3_el), float(hj2[z]), float(min(step_dep_now, 10.0)),
                        float(np.clip(ld3[z], -5.0, 5.0)),
                        p2dz, ps3dz, zp3_d, float(ps3dz - cut3_d), float(top3_d[z]),
                    ])
                spread_ok = (sp0_d <= self.ML_DEN_SP0_MAX) and (
                    (not self.cold_weather) or (sp0_el <= self.ML_RAW_SP0_MAX)
                )
                if feats and spread_ok:
                    probs = self._predict_gbdt(self._ml3_model, np.asarray(feats, dtype=np.float32), True)
                    thr3 = thr3_vlow if count_now < 5.0 else (thr3_low if count_now < 12.0 else thr3_base)
                    credited_s2 = 0
                    for idx in np.argsort(-probs):
                        if credited_s2 >= leftover or probs[idx] < thr3:
                            break
                        if not (self.ML_DEN_PS2_MIN <= cand_ps3_d[idx] <= self.ML_DEN_PS2_MAX):
                            continue
                        if self.cold_weather:
                            if not (self.ML_RAW_PS2_MIN <= cand_ps3[idx] <= self.ML_RAW_PS2_MAX):
                                continue
                            if cand_znp[idx] > self.ML_RAW_ZNP_MAX:
                                continue
                        z = cand_z[int(idx)]
                        if self.departures[z] + self.ml_departures[z] < capacity:
                            self.ml_departures[z] += 1
                            self.ml_credits += 1
                            self.ml3_credits += 1
                            credited_s2 += 1
            self._enforce_conservation(capacity, count_now)
        self.ml3_pending = []

        # 3. Promote Stage-1 leftover to Stage-2 (preserving frozen prev_innov0)
        if pending_before is not None and surp_now is not None and p1_d_frozen is not None and self.leaving and not self.day_off:
            credited_s1 = self.ml_credits - ml_credits_before
            leftover = pending_before["moved"] - credited_s1
            if leftover > 0:
                already_z = set(np.flatnonzero(self.ml_departures > ml_dep_before).tolist())
                hj1 = np.clip(np.abs(q_hvac - pending_before["q_hvac0"]) / 70.0, 0.0, 50.0)
                nbr_dt1 = self._adj_norm @ (seen_now - pending_before["seen0"])
                self.ml3_pending.append({
                    **pending_before,
                    "p1": surp_now.copy(),
                    "p1_d": p1_d_frozen.copy(),
                    "hvac_jump1": hj1,
                    "q_hvac1": q_hvac.copy(),
                    "load_t1": load_after.copy(),
                    "nbr_dt1": nbr_dt1,
                    "next_step_dep1": step_dep_now,
                    "leftover": leftover,
                    "already_z": already_z,
                })

        # 4. Queue new uncredited daytime departure event
        if (
            prev_count_1 is not None
            and prev_count_2 is not None
            and prev_count_1 < prev_count_2
            and not resp_credited_now
            and int(hour) < int(self.day_end)
            and surp_now is not None
            and surp_den_now is not None
            and self.peak >= self.ML_PEAK_FRAC_MIN * self.nz
        ):
            moved = int(round(prev_count_2 - prev_count_1))
            p0 = surp_now.copy()
            p0_d = surp_den_now.copy()
            cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
            el_now = (~self.released) & (~self.ml_invalid) & (cur_rem > 0)
            _, sp0_el, _, _ = self._eligible_stats(p0, el_now, moved)
            _, sp0_d, _, _ = self._eligible_stats(p0_d, el_now, moved)
            q_ok = np.isfinite(sp0_d) and sp0_d <= self.ML_DEN_SP0_MAX and (
                (not self.cold_weather) or (np.isfinite(sp0_el) and sp0_el <= self.ML_RAW_SP0_MAX)
            )
            if q_ok:
                hj0 = np.clip(np.abs(q_hvac - self._prev_q_hvac) / 70.0, 0.0, 50.0)
                znp = np.clip(self.noise / np.maximum(self.PERSON_W * self.sensitivity * sig, 1e-4), 0.0, 10.0)
                self.ml_pending = {
                    "p0": p0,
                    "p0_d": p0_d,
                    "prev_innov0": self._prev_innov.copy(),
                    "moved": moved,
                    "sig0": sig,
                    "hvac_jump0": hj0,
                    "q_hvac0": q_hvac.copy(),
                    "load_before0": self._load_before_obs.copy(),
                    "seen0": seen_now.copy(),
                    "prev_dep0": prev_dep_tot,
                    "nbr_rel0": self._adj_norm @ prev_rel_all.astype(np.float32),
                    "nbr_td0": (self._adj_norm @ seen_now) - seen_now,
                    "nbr_p0": self._adj_norm @ p0,
                    "zone_noise_person": znp,
                }

        if self.innovation is not None:
            self._prev_innov = self.innovation.astype(np.float32).copy()
        self._prev_q_hvac = q_hvac.copy()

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

        low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)

        if not now and arctic_deep:
            if engaged:
                self.arctic_mass_ext_steps += 1
            self.lead_scale = saved_scale

        # Economic p95 lead_scale controller on heating/cool days + upper cap <= 1.60 on hot days
        if not was_checked and self.morning_checked:
            if self.cold_weather or (self.daily_outside is not None and self.daily_outside < 285.0):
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
            elif self.daily_outside is not None and self.daily_outside >= 285.0:
                self.lead_scale = min(self.lead_scale, self.HOT_LEAD_SCALE_MAX)

        # Dual-tier confirmed occupancy release + graduated inverse-count safety shield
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
        wait = self.recovery_wait
        if not self._arctic_deep_now and wait is not None and engaged:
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
            "ml3_credits": self.ml3_credits,
            "ml_revocations": self.ml_revocations,
            "resp_revocations": self.resp_revocations,
            "fast_sig_samples": self.fast_sig_samples,
            "ml_released_zone_steps": self.ml_released_zone_steps,
            "ml_contradictions": self.ml_contradictions,
            "warm_zone_defer_steps": self.warm_zone_defer_steps,
            "terminal_cutoffs": self.terminal_cutoffs,
            "static_pressure_trims": self.static_pressure_trims,
            "fan_savings_estimated_wh": self.fan_savings_estimated_wh,
            "boiler_precharge_steps": self.boiler_precharge_steps,
            "boiler_pump_boost_steps": self.boiler_pump_boost_steps,
            "boiler_drain_steps": self.boiler_drain_steps,
            "boiler_night_off_steps": self.boiler_night_off_steps,
            "boiler_mild_setback_steps": self.boiler_mild_setback_steps,
            "ahu_deferral_steps": self.ahu_deferral_steps,
            "dawn_cushion_steps": self.dawn_cushion_steps,
            "arctic_mass_ext_steps": self.arctic_mass_ext_steps,
        }
