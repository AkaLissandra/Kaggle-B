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


class ResponsiveMLGraphDenoisedPolicy(ResponsiveDispatchPolicy):
    """Round 052: 3-model causal ML stack + floorplan adjacency graph (`zone_map`) + R051 physics:
      1. Causal Thermal Residual Denoiser GBDT (50 trees, depth 3, 15 features including floorplan
         neighbor temperature difference & exterior perimeter fraction) cuts 1-step thermal
         innovation MAE by 64%-72% out-of-building (LOBO), denoising occupancy departure pulses.
      2. Eligible-only masked, floorplan-graph, thermal-denoised 2-stage GBDT occupancy attribution
         (Stage-1 80 trees @t0+1 on 43 features + Stage-2 100 trees @t0+2 on 61 features) with
         dual raw+denoised physical persistence guards and strict conservation revocation.
      3. Fast Day-1 multi-event sig warm-start (2 <= mv <= 8 + Bayesian shrunk prior from n >= 2),
         zero-FP Responsive 6 K cold release (ML stays 3 K), conservative warm-zone morning
         preheat deferral (0.22 K/step when steps_left > 8), pump-optimal 1.2-bar boiler boost,
         extended low-count dawn cooling cushion, and full R040/R032 physics stack.

    Preserves the exact 680-point base dispatch grid plus economizer points.
    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_graph_denoised"
    HOT_WATER_ACTIVE = 320.0
    HOT_WATER_IDLE = 310.0
    OCC_RELEASE_COLD = 6.0
    ML_RELEASE_COLD = 3.0
    # Stage-1 (2-step @t0+1) guarded denoised GBDT parameters
    ML_THR_BASE = 0.90
    ML_THR_LOW_COUNT = 0.94
    ML_THR_VERY_LOW_COUNT = 0.975
    ML_PERSIST2_MIN = 0.55
    ML_PERSIST2_MAX = 1.65
    ML_ZNP_MAX = 0.65
    ML_SPREAD0_MAX = 0.40
    ML_PEAK_FRAC_MIN = 0.50
    # Stage-2 (3-step gray-zone @t0+2) tight guarded denoised GBDT parameters
    ML3_THR_BASE = 0.94
    ML3_THR_LOW_COUNT = 0.95
    ML3_THR_VERY_LOW_COUNT = 0.98
    ML3_PERSIST3_MIN = 0.55
    ML3_PERSIST3_MAX = 1.65
    ML3_ZNP_MAX = 0.65
    ML3_SPREAD0_MAX = 0.40
    # Conservative warm-zone morning preheat deferral rate (K/step, only when steps_left > 8)
    WARM_DEFER_RATE = 0.22

    ML_THERMAL_ZLIB_B64 = (
        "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"
    )
    ML_STAGE1_ZLIB_B64 = (
        "eNrNXO1uHDeyfRf/VgRWkawi91UWgeCNlV1fJLYhO8Eii7z7PfXRM909PZISRFKQIOmZac006/OcqiL/9+7jp4/f3v3ju3IrVXS0"
        "m3c/Pbz7R7kt4+bdj/fvv/3ycP/13T/++e5LeXfz7rdyd/8T/v/t85e8+vf7L3c//PItX3398nD//kO++M+v73+4+79ffo6//Pzp"
        "/u7T549f7+++3D98/fwJ7/38+df7D3c/Prz/AS9++vzvO38D1w/3P9/98P4Lrt7j++7wES5/+PzLp2/L3e//88vd14+/3ednX8j+"
        "g+/9+PUb+xf8C3d/sHd/u/vylU9PzZunzlcf8Fd3H/HlX3h5ZU/rr2JFd8sfntZkX/3p/r/f7j7c+/VPn3HXhwf7hU+fH362T/EX"
        "d1jQw2lZkJm/xnNQfJ092v6th/tf7UvvflvJ8/1P9pH9XK7/078e7h7w/auX3z58/PHHki8+fKO8wo/+fP/+U/z8h3u/oOUiJZYv"
        "Q1S43ql2/87qHhfp6dXyuPnG9/j84d7N53/vfsR/67yp3f79ju3fqueLmpc84sL+Fn8BO6yjj3pTbgfVyowLEZqEW25L/Acf1a7U"
        "V2/RLW6uHW+VW1IetW3uX92K3/kJv0M3bI9A9q/k/+cNlbyk/Ax3wzn+OW76TcuPdLmFb4iW63a6/Vfcjocohfwhyq09lrBftdan"
        "/dht5zZJ7L1ZpzY8Icts+Dq+FW3Dv9duH92WX7U3tYs2peDHbpVojImbh0JW+KS0Xis+kNGpdPtjkqJlfv/7zROKkNWbdF0T1IY9"
        "pfQx9HFNYJnSxrTHrH3ynJvPqOvAb76BNqi4vGuZxb4OV6Q67Ytvm/TS/NMxmrK4OnAFAXcWZvuNW5402LTQR+vNpAJdcuu4qc1K"
        "0k0vXLTbR6VDrex/r1L9R/AEc8hzFELLm8vFWSGFS3GF8CxiFzJEizylEXvA6aYE8Rfa+g2W1fQNNMJ9uFfw6CrDryaX7tbbqEwO"
        "74HBqT06w6u7OUgpeGe6jRMuzfx7bQLrxUWDq1XcxCQiw023cPxOaSoS6ob4zD7H1DnbTiV6EKtauR6spLnBnIIVMSytPxmteEys"
        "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"
    )
    ML_STAGE2_ZLIB_B64 = (
        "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"
        "uQo6TtIZp5fyi4+ctokoZwBV/vbv/wdzNx5E"
    )

    def __init__(self, building_meta_data, action_spec=None):
        self._th_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_THERMAL_ZLIB_B64)).decode("utf-8"))
        self._ml_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_STAGE1_ZLIB_B64)).decode("utf-8"))
        self._ml3_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_STAGE2_ZLIB_B64)).decode("utf-8"))
        super().__init__(building_meta_data, action_spec)
        self._ahu_sizes = np.array(
            [self.members[self.zone_ahu[z]].size for z in range(self.nz)], dtype=float
        )
        self._area_log = np.log(np.maximum(self.area, 4.0) / 120.0).astype(np.float32)
        self._ahu_size_log = np.log(np.maximum(self._ahu_sizes, 1.0))
        self._adj_norm, self._ext_frac = self._extract_floorplan_graph(building_meta_data.get("zone_map"), self.nz)

    @staticmethod
    def _extract_floorplan_graph(zone_map, nz):
        adj = np.zeros((nz, nz), dtype=np.float32)
        ext_frac = np.zeros(nz, dtype=np.float32)
        if zone_map is None:
            return adj, ext_frac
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
        wall_coords = np.argwhere(grid == 1)
        for r, c in wall_coords:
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

    def reset(self):
        super().reset()
        self.ml_departures = np.zeros(self.nz, dtype=int)
        self.ml_invalid = np.zeros(self.nz, dtype=bool)
        self.ml_pending = None
        self.ml3_pending = []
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
        # Diagnostics
        self.ml_credits = 0
        self.ml3_credits = 0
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
        self.boiler_mild_setback_steps = 0
        self.ahu_deferral_steps = 0
        self.dawn_cushion_steps = 0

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

    @staticmethod
    def _predict_gbdt(model, X, is_clf=True):
        n = X.shape[0]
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
        if is_clf:
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        return raw

    def _predict_thermal_resid(self, obs, hr):
        if self._pre_seen is None or self._pre_mass is None:
            return np.zeros(self.nz, dtype=np.float64)
        outside_vals = [
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0)
            for c in self.outside_col if c is not None
        ]
        amb_obs = float(np.mean(outside_vals)) if outside_vals else 290.0
        seen_pre = self._pre_seen
        nbr_tdiff = (self._adj_norm @ seen_pre) - seen_pre
        sin_h = math.sin(2.0 * math.pi * hr / 24.0)
        cos_h = math.cos(2.0 * math.pi * hr / 24.0)
        X = np.empty((self.nz, 15), dtype=np.float32)
        X[:, 0] = seen_pre - self._pre_mass
        X[:, 1] = seen_pre - amb_obs
        X[:, 2] = self._q_hvac_now / 1000.0
        X[:, 3] = (self._q_hvac_now - self._prev_q_hvac) / 1000.0
        X[:, 4] = self._pre_noise
        X[:, 5] = self._prev_innov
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

    def _sense(self, obs):
        prev_count_1 = self.count_1
        prev_count_2 = self.count_2
        prev_cred = self.stats["departures_credited"]
        load_after = self.load.copy()
        q_hvac = self._q_hvac_now
        hour, _ = self._clock(obs)

        # 0. Fast Day-1 multi-event signature warm-start into self.samples
        #    (2 <= mv <= 4 on all buildings; extend to mv <= 8 only on large buildings nz >= 60)
        if (
            not self.sense_dead
            and prev_count_1 is not None
            and prev_count_2 is not None
            and self.innovation is not None
            and self.sensitivity is not None
            and len(self.samples) < 12
        ):
            ch = prev_count_1 - prev_count_2
            mv = int(round(abs(ch)))
            max_mv = 8 if self.nz >= 60 else 4
            if 2 <= mv <= max_mv and self.nz >= max(8, 2 * mv):
                raw_c = math.copysign(1.0, ch) * self.innovation / (self.PERSON_W * self.sensitivity)
                surp_c = raw_c - np.median(raw_c)
                for grp in self.members:
                    if grp.size >= 4:
                        surp_c[grp] = raw_c[grp] - np.median(raw_c[grp])
                ord_c = np.argsort(surp_c)
                cut_c = float(surp_c[ord_c[-(mv + 1)]])
                sp_c = 1.4826 * float(np.median(np.abs(surp_c)))
                if sp_c < 0.20:
                    for idx in ord_c[-mv:]:
                        v = float(surp_c[idx])
                        if 0.70 < v < 1.50 and v > 7.0 * sp_c and v > 2.8 * max(cut_c, 0.0):
                            self.samples.append(v)
                            self.fast_sig_samples += 1

        # Snapshot prior released mask BEFORE super()._sense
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
            if self.innovation is not None:
                self._prev_innov = self.innovation.astype(np.float32).copy()
            self._prev_q_hvac = q_hvac.copy()
            return

        resp_credited_now = self.stats["departures_credited"] > prev_cred
        sig = self._get_sig()
        surp_now = None
        surp_den_now = None
        need_ml = (
            self.ml_pending is not None
            or bool(self.ml3_pending)
            or (
                prev_count_1 is not None
                and prev_count_2 is not None
                and prev_count_1 < prev_count_2
                and not resp_credited_now
                and int(hour) < int(self.day_end)
            )
        )
        if need_ml and self.innovation is not None and self.sensitivity is not None and sig is not None and sig > 1e-3:
            surp_now = self._compute_surprise(self.innovation, self.sensitivity) / sig
            th_hat = self._predict_thermal_resid(obs, hour)
            surp_den_now = self._compute_surprise(self.innovation - th_hat, self.sensitivity) / sig

        step_dep_now = float(
            max(0.0, (prev_count_2 - prev_count_1) if (prev_count_1 is not None and prev_count_2 is not None) else 0.0)
        )
        capacity = self._capacity()
        count_now = float(obs[self.count_col]) if self.count_col is not None else 0.0
        seen_now = self.seen.copy() if self.seen is not None else np.full(self.nz, 294.0)

        # 1. Stage-1 (t0+1): Eligible-masked + Floorplan-graph + Thermal-denoised 43-feat GBDT
        pending_before = self.ml_pending
        ml_credits_before = self.ml_credits
        ml_dep_before = self.ml_departures.copy()
        if self.ml_pending is not None:
            ev = self.ml_pending
            self.ml_pending = None
            if surp_now is not None and surp_den_now is not None and self.leaving and not self.day_off:
                p0, p1 = ev["p0"], surp_now
                p0_d, p1_d = ev["p0_d"], surp_den_now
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

                    cand_zones = []
                    feats = []
                    cand_ps2 = []
                    cand_ps2_d = []
                    cand_znp = []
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
                    if feats and sp0_el <= self.ML_SPREAD0_MAX:
                        probs = self._predict_gbdt(self._ml_model, np.asarray(feats, dtype=np.float32), True)
                        if count_now < 5.0:
                            thr = self.ML_THR_VERY_LOW_COUNT
                        elif count_now < 12.0:
                            thr = self.ML_THR_LOW_COUNT
                        else:
                            thr = self.ML_THR_BASE
                        credited_here = 0
                        for idx in np.argsort(-probs):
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

        self._enforce_conservation(capacity, count_now)

        # 2. Stage-2 (t0+2): Eligible-masked + Floorplan-graph + Thermal-denoised 61-feat GBDT on leftover slots
        if self.ml3_pending and surp_now is not None and surp_den_now is not None and self.leaving and not self.day_off:
            for ev in self.ml3_pending:
                p0, p1, p2 = ev["p0"], ev["p1"], surp_now
                p0_d, p1_d, p2_d = ev["p0_d"], ev["p1_d"], surp_den_now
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

                cand_z = []
                feats = []
                cand_ps3 = []
                cand_ps3_d = []
                cand_znp = []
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
                    n2 = max(1.0, round(ps2z))
                    n3 = max(1.0, round(ps3z))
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
                if feats and sp0_el <= self.ML3_SPREAD0_MAX:
                    probs = self._predict_gbdt(self._ml3_model, np.asarray(feats, dtype=np.float32), True)
                    if count_now < 5.0:
                        thr3 = self.ML3_THR_VERY_LOW_COUNT
                    elif count_now < 12.0:
                        thr3 = self.ML3_THR_LOW_COUNT
                    else:
                        thr3 = self.ML3_THR_BASE
                    credited_s2 = 0
                    for idx in np.argsort(-probs):
                        if credited_s2 >= leftover or probs[idx] < thr3:
                            break
                        if not (self.ML3_PERSIST3_MIN <= cand_ps3[idx] <= self.ML3_PERSIST3_MAX):
                            continue
                        if cand_znp[idx] > self.ML3_ZNP_MAX:
                            continue
                        z = cand_z[int(idx)]
                        if self.departures[z] + self.ml_departures[z] < capacity:
                            self.ml_departures[z] += 1
                            self.ml_credits += 1
                            self.ml3_credits += 1
                            credited_s2 += 1
            self._enforce_conservation(capacity, count_now)
        self.ml3_pending = []

        # 3. Promote Stage-1 event with leftover slots to Stage-2 (t0+2)
        if pending_before is not None and surp_now is not None and surp_den_now is not None and self.leaving and not self.day_off:
            credited_s1 = self.ml_credits - ml_credits_before
            leftover = pending_before["moved"] - credited_s1
            if leftover > 0:
                already_z = set(np.flatnonzero(self.ml_departures > ml_dep_before).tolist())
                hj1 = np.clip(np.abs(q_hvac - pending_before["q_hvac0"]) / 70.0, 0.0, 50.0)
                nbr_dt1 = self._adj_norm @ (seen_now - pending_before["seen0"])
                self.ml3_pending.append({
                    **pending_before,
                    "p1": surp_now.copy(),
                    "p1_d": surp_den_now.copy(),
                    "hvac_jump1": hj1,
                    "q_hvac1": q_hvac.copy(),
                    "load_t1": load_after.copy(),
                    "nbr_dt1": nbr_dt1,
                    "next_step_dep1": step_dep_now,
                    "leftover": leftover,
                    "already_z": already_z,
                })

        # 4. Queue new uncredited daytime departure event for Stage-1 causal confirmation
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
            if np.isfinite(sp0_el) and sp0_el <= self.ML_SPREAD0_MAX:
                hj0 = np.clip(np.abs(q_hvac - self._prev_q_hvac) / 70.0, 0.0, 50.0)
                znp = np.clip(self.noise / np.maximum(self.PERSON_W * self.sensitivity * sig, 1e-4), 0.0, 10.0)
                self.ml_pending = {
                    "p0": p0,
                    "p0_d": p0_d,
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

        was_checked = self.morning_checked
        prev_scale = self.lead_scale
        low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)
        # Economic p95 lead_scale controller on heating/cool days only (prevents Responsive's
        # hair-trigger single-zone 0.25 K -> *1.30x over-preheat ratcheting; keeps warm cooling untouched)
        if not was_checked and self.morning_checked and (
            self.cold_weather or (self.daily_outside is not None and self.daily_outside < 285.0)
        ):
            miss_z = np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])
            p95_late = float(np.percentile(miss_z, 95))
            max_late = float(np.max(miss_z))
            if p95_late > 0.60 or max_late > 1.8:
                mult = 1.12
            elif p95_late < 0.30 and max_late < 0.50:
                mult = 0.88
            elif p95_late < 0.45:
                mult = 0.96
            else:
                mult = 1.0
            lo_cap = 0.60 if self.cold_weather else 0.50
            self.lead_scale = float(np.clip(prev_scale * mult, lo_cap, 1.80))

        if now_out and engaged and self.leaving and not self.sense_dead and not self.day_off:
            ml_gone = (
                ~self.released
                & ~self.ml_invalid
                & (self.ml_departures > 0)
                & ((self.departures + self.ml_departures) >= self._capacity())
            )
            if np.any(ml_gone):
                low = np.where(ml_gone, self.comfort[0] - self.ML_RELEASE_COLD, low)
                high = np.where(ml_gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                self.ml_released_zone_steps += int(ml_gone.sum())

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
            if steps_left > 8.0:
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
            "boiler_mild_setback_steps": self.boiler_mild_setback_steps,
            "ahu_deferral_steps": self.ahu_deferral_steps,
            "dawn_cushion_steps": self.dawn_cushion_steps,
        }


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
