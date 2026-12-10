"""Assemble standalone offline-ready research/policies/responsive_ml_graph_denoised.py
from verbatim responsive_dispatch.py + verified Round 052 3-model ML stack
(Causal Thermal Residual Denoiser GBDT + Eligible-Masked Floorplan-Graph Stage-1 & Stage-2 GBDTs)."""
import argparse
import json
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "research/policies/responsive_dispatch.py"
DEFAULT_MODEL = REPO / "research/rounds/round-052-ml-graph-denoised/r052-ml-stack.json"
OUT = REPO / "research/policies/responsive_ml_graph_denoised.py"

SUFFIX = '''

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
__WRAPPED_TH__
    )
    ML_STAGE1_ZLIB_B64 = (
__WRAPPED_S1__
    )
    ML_STAGE2_ZLIB_B64 = (
__WRAPPED_S2__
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
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    payload = json.loads(Path(args.model).read_text(encoding="utf-8"))
    w_th = "\n".join(f'        "{chunk}"' for chunk in textwrap.wrap(payload["thermal_zlib_b64"], 100))
    w_s1 = "\n".join(f'        "{chunk}"' for chunk in textwrap.wrap(payload["stage1_zlib_b64"], 100))
    w_s2 = "\n".join(f'        "{chunk}"' for chunk in textwrap.wrap(payload["stage2_zlib_b64"], 100))

    base_text = BASE.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
    full_text = (
        base_text
        + SUFFIX.replace("__WRAPPED_TH__", w_th).replace("__WRAPPED_S1__", w_s1).replace("__WRAPPED_S2__", w_s2)
    )
    out_path = Path(args.out)
    compile(full_text, str(out_path), "exec")
    out_path.write_text(full_text, encoding="utf-8")
    print(f"Wrote {out_path} ({len(full_text)} bytes, {full_text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
