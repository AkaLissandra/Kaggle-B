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
        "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"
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
