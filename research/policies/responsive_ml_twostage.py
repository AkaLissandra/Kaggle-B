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


class ResponsiveMLTwoStagePolicy(ResponsiveDispatchPolicy):
    """Round 051: 2-stage causal ML departure attribution (Stage-1 fast 2-step @t0+1 +
    Stage-2 tight-guarded 3-step gray-zone @t0+2) + fast Day-1 multi-event signature
    warm-start + zero-FP Responsive 6 K cold release (ML stays 3 K) + conservative
    per-zone warm-zone morning preheat deferral + full R040 physics stack (AHUs-OFF
    boiler pre-charge, pump-optimal 350 K boost, 17:30 tank drain, mild-weather 310 K
    boiler setback, universal adaptive lead with per-AHU deferral, cooling-only dawn
    comfort cushion, 18:55 terminal cutoff, and exact R032 static pressure trim).

    Preserves the exact 680-point base dispatch grid plus economizer points.
    Strictly causal at runtime; self-contained offline pure-NumPy implementation.
    """

    name = "responsive_ml_twostage"
    HOT_WATER_ACTIVE = 320.0
    HOT_WATER_IDLE = 310.0
    # Zero-FP Responsive-confirmed cold release raised to 6 K; ML release stays at safe 3 K.
    OCC_RELEASE_COLD = 6.0
    ML_RELEASE_COLD = 3.0
    # Stage-1 (2-step @t0+1) guarded GBDT parameters
    ML_THR_BASE = 0.88
    ML_THR_LOW_COUNT = 0.94
    ML_THR_VERY_LOW_COUNT = 0.975
    ML_PERSIST2_MIN = 0.55
    ML_PERSIST2_MAX = 1.65
    ML_ZNP_MAX = 0.65
    ML_SPREAD0_MAX = 0.40
    ML_PEAK_FRAC_MIN = 0.50
    # Stage-2 (3-step gray-zone @t0+2) tight-guarded GBDT parameters (0 extra LOBO FPs)
    ML3_THR_BASE = 0.94
    ML3_THR_LOW_COUNT = 0.95
    ML3_THR_VERY_LOW_COUNT = 0.98
    ML3_PERSIST3_MIN = 0.55
    ML3_PERSIST3_MAX = 1.65
    ML3_ZNP_MAX = 0.65
    ML3_SPREAD0_MAX = 0.40
    # Conservative warm-zone morning preheat deferral rate (K/step, only when steps_left > 8)
    WARM_DEFER_RATE = 0.22

    ML_STAGE1_ZLIB_B64 = (
        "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"
    )
    ML_STAGE2_ZLIB_B64 = (
        "eNrNXe2OG0eufRf/VgZFsljF2ldZBAPfZLLri8Q2bCe4yCLvfg/Jaqm71RpPsp6Z3A2SHqkldfHj8PCj6v7nzbv37768+cd35U5b"
        "b6c3P396849yV+z05qeHt19+/fTw+c0//vnmY3lzevOR/F/s/3r49Pnd5y+rS8Hlp4f/+fDr+x/pcuk3/PLu/f1Huo/P/e5f8/v9"
        "6uPnP/wLcOeXDx/vf/nw28OP9/GT21f46hX/1L/efrz/4dcvH376KT+z/pt3f/v9P+LX7t+9/5Lvxl8f3j+s/or3ZPOe//X546eH"
        "tz+W81V+Yrn2O/7929sf7v/311/iMc5/0PqPWLN/5fsP7z4/xOI/vHcpxXp++vT2B/zx84d/5QJDkr/c//D2I67e4ofu8RYuf4Bw"
        "vyx3v3/4vy/3n788fLz/8SF+bPMCx/fhCX/89OEj42c//bJ+RZZX3v771/vP735/iF/4/vTmy6eHUP1/3vyEf1M9lRO303fs/9D8"
        "L3e8mpfCeeGfxP2woEK9jFO5s1IK479jdLWBW+5K/qvc1VbEbP8SC+GiFe0im/dgoFJWt+O3fvZnO+HnT9+R/9Pmf8eJyryk+R7u"
        "hmn/0056qvOtvtyCJdFyXc+3/4bbv/OVsDU8eLkT6YPzStsg/zgeisivsMB8cC4mRU58p9r7UL+nNqtafVFciFwYTahUvxuvM8TE"
        "d11FDfK8IyV8HN+HT9eq/kVlcBvf/3F6oi58CTtdcK3iutCB77qhjEF8UxnErW5vFzy/tVdQRu0txC2QpEsBV9yahjLqwCPHuzqg"
        "BBc5G9VWIUVpVBr7XVCjSdiTNXYT1T56SKUXUb+3Fu6qrgwZzfyZ73j00dqJ7gY1vLnVxiJ5vSiD7LY2dp7RBgS/kzx+lsYNZTBD"
        "V38PZXCvYatsXWsqAy7dQmJVeu3qr1kdrGHbVs2NnahYaaGLCjdxIShzaaEMYQaa4CbtFnqqVEOVBf7gVoivhuisQhl9iJLdcA3W"
        "s1rO2uD6V3DKXXwr8d6KLw7a6DbWoneTgyyKvoY2uFpoo9VCIXnu8OrAILFulQNX8O4I44ZPy3ApYgmFQrC194ClHnaPC7OGdZL7"
        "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"
    )

    def __init__(self, building_meta_data, action_spec=None):
        self._ml_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_STAGE1_ZLIB_B64)).decode("utf-8"))
        self._ml3_model = _json.loads(_zlib.decompress(_b64.b64decode(self.ML_STAGE2_ZLIB_B64)).decode("utf-8"))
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
        self.ml3_pending = []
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
        raw = -innovation / (self.PERSON_W * sensitivity)
        surprise = raw - np.median(raw)
        for group in self.members:
            if group.size >= 4:
                surprise[group] = raw[group] - np.median(raw[group])
        return surprise

    @staticmethod
    def _predict_gbdt_probs(model, X):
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

    def _sense(self, obs):
        prev_count_1 = self.count_1
        prev_count_2 = self.count_2
        prev_cred = self.stats["departures_credited"]
        load_after = self.load.copy()
        q_hvac = self._q_hvac_now

        # 0. Fast Day-1 multi-event signature warm-start (2 <= mv <= 4) into self.samples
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
            if 2 <= mv <= 4 and self.nz >= 8:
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

        super()._sense(obs)

        if self.sense_dead or self.day_off or (self.count_1 == 0.0 and prev_count_1 == 0.0):
            self.ml_departures.fill(0)
            self.ml_invalid.fill(False)
            self.ml_pending = None
            self.ml3_pending = []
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

        # 1. Stage-1 (t0+1): Finalize pending uncredited departure event with fast 2-step GBDT
        pending_before = self.ml_pending
        ml_credits_before = self.ml_credits
        ml_dep_before = self.ml_departures.copy()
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
                    probs = self._predict_gbdt_probs(self._ml_model, X_cand)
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

        self._enforce_conservation(capacity, count_now)

        # 2. Stage-2 (t0+2): Finalize any leftover gray-zone events using tight-guarded 3-step GBDT
        if self.ml3_pending and surp_now is not None and self.leaving and not self.day_off:
            for ev in self.ml3_pending:
                p0 = ev["p0"]
                p1 = ev["p1"]
                p2 = surp_now
                p1_cap = np.minimum(p1, 0.35)
                p2_cap = np.minimum(p2, 0.25)
                persist2 = 0.84 * (p0 + p1_cap)
                persist3 = 0.84 * (p0 + p1_cap + p2_cap)

                ld2_raw = (ev["load_before0"] - ev["load_t1"]) / (self.PERSON_W * ev["sig0"])
                ld3_raw = (ev["load_before0"] - load_after) / (self.PERSON_W * ev["sig0"])
                ld2 = ld2_raw - np.median(ld2_raw)
                ld3 = ld3_raw - np.median(ld3_raw)
                for grp in self.members:
                    if grp.size >= 4:
                        ld2[grp] = ld2_raw[grp] - np.median(ld2_raw[grp])
                        ld3[grp] = ld3_raw[grp] - np.median(ld3_raw[grp])

                spread0 = ev["spread0"]
                spread_p2 = 1.4826 * float(np.median(np.abs(persist2)))
                spread_p3 = 1.4826 * float(np.median(np.abs(persist3)))
                moved = ev["moved"]
                nz = self.nz
                cut_idx = min(moved, nz - 1)
                ord0 = np.argsort(-p0)
                ord2 = np.argsort(-persist2)
                ord3 = np.argsort(-persist3)
                cut0 = float(p0[ord0[cut_idx]])
                cut2 = float(persist2[ord2[cut_idx]])
                cut3 = float(persist3[ord3[cut_idx]])
                top0 = np.zeros(nz, dtype=bool)
                top0[ord0[:moved]] = True
                top2 = np.zeros(nz, dtype=bool)
                top2[ord2[:moved]] = True
                top3 = np.zeros(nz, dtype=bool)
                top3[ord3[:moved]] = True

                hvac_jump2 = np.clip(np.abs(q_hvac - ev["q_hvac1"]) / 70.0, 0.0, 50.0)
                count_frac = count_now / max(self.peak, 1.0)
                cur_rem = np.maximum(0, capacity - self.departures - self.ml_departures)
                leftover = ev["leftover"]
                already_z = ev["already_z"]

                cand_z = []
                feats = []
                cand_ps3 = []
                cand_znp = []
                for z in range(nz):
                    if z in already_z or self.released[z] or self.ml_invalid[z] or cur_rem[z] <= 0:
                        continue
                    p0_z = float(p0[z])
                    p1_z = float(p1[z])
                    p2_z = float(p2[z])
                    ps2_z = float(persist2[z])
                    ps3_z = float(persist3[z])
                    if p0_z < 0.20 and ps2_z < 0.25:
                        continue
                    reb1 = float(np.clip(p1_z / max(p0_z, 0.25), -3.0, 3.0))
                    reb2 = float(np.clip(p2_z / max(p0_z, 0.25), -3.0, 3.0))
                    z0 = float(np.clip(p0_z / max(spread0, 0.04), -10.0, 50.0))
                    zp2 = float(np.clip(ps2_z / max(spread_p2, 0.04), -10.0, 50.0))
                    zp3 = float(np.clip(ps3_z / max(spread_p3, 0.04), -10.0, 50.0))
                    n2 = max(1.0, round(ps2_z))
                    n3 = max(1.0, round(ps3_z))
                    znp_z = float(ev["zone_noise_person"][z])
                    cand_z.append(z)
                    cand_ps3.append(ps3_z)
                    cand_znp.append(znp_z)
                    feats.append([
                        p0_z, p1_z, p2_z, ps2_z, ps3_z,
                        reb1, reb2, float(min(p1_z, p2_z)),
                        z0, zp2, zp3,
                        float(top0[z]), float(top2[z]), float(top3[z]),
                        float(p0_z - cut0), float(ps2_z - cut2), float(ps3_z - cut3),
                        float(abs(ps2_z - n2)), float(abs(ps2_z - 1.0)),
                        float(abs(ps3_z - n3)), float(abs(ps3_z - 1.0)),
                        float(spread0), float(spread_p2), float(spread_p3),
                        float(ev["hvac_jump0"][z]), float(ev["hvac_jump1"][z]), float(hvac_jump2[z]),
                        znp_z, float(moved / nz), float(math.log1p(moved)), float(cur_rem[z]),
                        float(self._area_log[z]), float(count_frac),
                        float(min(ev["next_step_dep1"], 10.0)), float(min(step_dep_now, 10.0)),
                        float(np.clip(ld2[z], -5.0, 5.0)), float(np.clip(ld3[z], -5.0, 5.0)),
                        float(self._ahu_size_log[z]),
                    ])
                if feats:
                    probs = self._predict_gbdt_probs(self._ml3_model, np.asarray(feats, dtype=np.float32))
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

        # 3. Promote Stage-1 event with leftover uncredited slots to Stage-2 (t0+2)
        if pending_before is not None and surp_now is not None and self.leaving and not self.day_off:
            credited_s1 = self.ml_credits - ml_credits_before
            leftover = pending_before["moved"] - credited_s1
            if leftover > 0 and pending_before["spread0"] <= self.ML3_SPREAD0_MAX:
                already_z = set(np.flatnonzero(self.ml_departures > ml_dep_before).tolist())
                hvac_jump1 = np.clip(np.abs(q_hvac - pending_before["q_hvac0"]) / 70.0, 0.0, 50.0)
                self.ml3_pending.append({
                    **pending_before,
                    "p1": surp_now.copy(),
                    "hvac_jump1": hvac_jump1,
                    "q_hvac1": q_hvac.copy(),
                    "load_t1": load_after.copy(),
                    "next_step_dep1": step_dep_now,
                    "leftover": leftover,
                    "already_z": already_z,
                })

        # 4. Queue new uncredited daytime departure event for Stage-1 causal confirmation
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

        # Responsive._targets applies OCC_RELEASE_COLD=6.0 to zero-FP self.released zones
        low, high, now_out, engaged = super()._targets(obs, estimate, hour, day)

        # Dual-band ML vacancy release during occupied afternoon (safe 3.0 K cold setback)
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

        # Tighter pre-recovery ramp + conservative warm-zone preheat deferral + per-AHU deferral wait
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
