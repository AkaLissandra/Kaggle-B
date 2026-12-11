"""Unit tests for Round 056 ResponsiveMLArcticDenoisedPolicy."""
import math
import unittest
import numpy as np

from research.policies.responsive_ml_arctic_denoised import (
    FlowMatchedDispatchPolicy,
    ResponsiveMLArcticDenoisedPolicy,
)


def _make_meta(nz=10, na=2, with_dow=True, with_water=True, with_count=True, zone_map=None):
    obs_names = []
    for z in range(1, nz + 1):
        obs_names += [f"VAV_{z}_zone_air_temperature_sensor", f"VAV_{z}_supply_air_flowrate_setpoint"]
    for a in range(1, na + 1):
        obs_names.append(f"ahs_ahu_{a}_outside_air_temperature_sensor")
    if with_water:
        obs_names.append("hws_supply_water_temperature_sensor")
    obs_names += ["comfort_mode_now", "hod_sin_000", "hod_cos_000"]
    if with_dow:
        obs_names += ["dow_sin_000", "dow_cos_000"]
    if with_count:
        obs_names.append("num_occupants")
    z_act = {
        f"VAV_{z}": {
            "supply_air_damper_percentage_command": z - 1,
            "reheat_valve_percentage_command": nz + z - 1,
        }
        for z in range(1, nz + 1)
    }
    ahus = {
        f"ahu_{a}": [f"room_{z}" for z in range(1, nz + 1) if (z - 1) % na == a - 1]
        for a in range(1, na + 1)
    }
    base = 2 * nz
    return {
        "n_continuous_action": base + 3 * na + (2 if with_water else 1),
        "n_discrete_action": na + 1,
        "observation_field_names": obs_names,
        "zone_action_indices": z_act,
        "ahu_zone_assignments": ahus,
        "temp_indices": [base + i for i in range(na)],
        "pressure_indices": [base + na + i for i in range(na)] + [base + 3 * na],
        "recirculation_indices": [base + 2 * na + i for i in range(na)],
        "water_indices": [base + 3 * na + 1] if with_water else [],
        "comfort_temp_window": [294.0, 297.0],
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "zone_map": zone_map,
    }


def _make_obs(meta, hr=12.0, day=1, outside=290.0, zone_t=295.0, water=325.0, occ=10.0, now=None):
    names = meta["observation_field_names"]
    obs = np.zeros(len(names), dtype=float)
    if now is None:
        now = 6.0 <= hr < 19.0
    for i, nm in enumerate(names):
        if "zone_air_temperature" in nm:
            obs[i] = zone_t
        elif "flowrate" in nm:
            obs[i] = 0.6
        elif "outside_air" in nm:
            obs[i] = outside
        elif "water_temperature" in nm:
            obs[i] = water
        elif nm == "comfort_mode_now":
            obs[i] = 1.0 if now else 0.0
        elif nm == "hod_sin_000":
            obs[i] = math.sin(2.0 * math.pi * hr / 24.0)
        elif nm == "hod_cos_000":
            obs[i] = math.cos(2.0 * math.pi * hr / 24.0)
        elif nm == "dow_sin_000":
            obs[i] = math.sin(2.0 * math.pi * day / 7.0)
        elif nm == "dow_cos_000":
            obs[i] = math.cos(2.0 * math.pi * day / 7.0)
        elif nm == "num_occupants":
            obs[i] = occ
    return obs


def _scalar_predict(raw_model, X, is_clf=True):
    n = X.shape[0]
    raw = np.full(n, raw_model["init"], dtype=np.float64)
    lr = raw_model["lr"]
    for tr in raw_model["trees"]:
        f, th, lf, rg, val = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
        for i in range(n):
            node = 0
            while lf[node] != -1:
                node = lf[node] if X[i, f[node]] <= th[node] else rg[node]
            raw[i] += lr * val[node]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0))) if is_clf else raw


class TestR056Policy(unittest.TestCase):
    def test_exact_680_base_grid_preserved(self):
        meta = _make_meta()
        pol = ResponsiveMLArcticDenoisedPolicy(meta)
        self.assertEqual(pol.grid_p.size, 680)
        self.assertTrue(np.array_equal(pol.PRESSURES, FlowMatchedDispatchPolicy.PRESSURES))
        self.assertTrue(np.array_equal(pol.SETPOINTS, FlowMatchedDispatchPolicy.SETPOINTS))
        self.assertTrue(np.array_equal(pol.RECIRCULATIONS, FlowMatchedDispatchPolicy.RECIRCULATIONS))

    def test_vectorized_gbdt_bit_exact_with_scalar(self):
        rng = np.random.default_rng(7)
        for blob, n_feats, is_clf in [
            (ResponsiveMLArcticDenoisedPolicy.ML_THERMAL_ZLIB_B64, 15, False),
            (ResponsiveMLArcticDenoisedPolicy.ML_STAGE1_ZLIB_B64, 43, True),
        ]:
            raw_m = ResponsiveMLArcticDenoisedPolicy._decode_b64(blob)
            comp_m = ResponsiveMLArcticDenoisedPolicy._compile_gbdt(raw_m)
            X = rng.normal(size=(64, n_feats)).astype(np.float32)
            p_scalar = _scalar_predict(raw_m, X, is_clf=is_clf)
            p_vec = ResponsiveMLArcticDenoisedPolicy._predict_gbdt(comp_m, X, is_clf=is_clf)
            self.assertLess(float(np.max(np.abs(p_scalar - p_vec))), 1e-12)

    def test_r053_generalizable_post_weekend_arctic_fires_at_minus_22c(self):
        meta = _make_meta()
        pol = ResponsiveMLArcticDenoisedPolicy(meta)
        pol.cold_weather = True
        pol.daily_outside = 251.15  # -22 C (above R054's overfit 245.5 K cutoff!)
        pol.mass = np.full(pol.nz, 286.5)  # mass_gap ~ 7.5 K > 6.5 K
        obs = _make_obs(meta, hr=1.5, day=0, outside=251.15, zone_t=287.0, water=320.0, occ=0.0, now=False)
        pol._targets(obs, np.full(pol.nz, 287.0), 1.5, 0)
        self.assertTrue(pol._arctic_deep_now)
        self.assertGreater(pol.LEAD_MAX_HOURS, 3.0)

    def test_r053_cool_day_precharge_enabled_and_no_night_off(self):
        meta = _make_meta()
        pol = ResponsiveMLArcticDenoisedPolicy(meta)
        pol.daily_outside = 280.0  # +7 C non-freezing cool day
        pol.cold_weather = False
        obs_pre = _make_obs(meta, hr=4.8, day=1, outside=279.0, zone_t=291.5, water=312.0, occ=0.0, now=False)
        pol._targets(obs_pre, np.full(pol.nz, 291.5), 4.8, 1)
        self.assertTrue(pol._precharge)
        self.assertAlmostEqual(pol._precharge_temp, 340.0, places=3)
        obs_night = _make_obs(meta, hr=19.5, day=1, outside=280.0, zone_t=295.0, water=335.0, occ=0.0, now=False)
        pol.get_action(obs_night)
        self.assertEqual(pol.boiler_night_off_steps, 0)

    def test_hot_day_lead_scale_capped_at_160(self):
        meta = _make_meta()
        pol = ResponsiveMLArcticDenoisedPolicy(meta)
        pol.daily_outside = 305.0
        pol.cold_weather = False
        pol.morning_checked = False
        pol.lead_scale = 1.50
        obs = _make_obs(meta, hr=6.1, outside=298.0, zone_t=298.5, occ=5.0, now=True)
        pol._targets(obs, np.full(pol.nz, 298.5), 6.1, 1)
        self.assertAlmostEqual(pol.lead_scale, 1.60, places=6)

    def test_edge_cases_zero_guarded_steps_and_determinism(self):
        for kw in [
            dict(with_dow=True, with_water=True, with_count=True),
            dict(with_dow=False, with_water=True, with_count=True),
            dict(with_dow=True, with_water=False, with_count=True),
            dict(with_dow=True, with_water=True, with_count=False),
            dict(nz=2, na=1),
        ]:
            with self.subTest(kw=kw):
                meta = _make_meta(**kw)
                p1 = ResponsiveMLArcticDenoisedPolicy(meta)
                p2 = ResponsiveMLArcticDenoisedPolicy(meta)
                for st in range(60):
                    hr = (6.0 + st / 12.0) % 24.0
                    obs = _make_obs(
                        meta, hr=hr, day=1,
                        outside=248.0 if st % 2 == 0 else 296.0,
                        zone_t=293.0 + (st % 4) * 0.5,
                        occ=float(max(0, 8 - max(0, int(hr) - 13))) if 6 <= hr < 19 else 0.0,
                    )
                    a1, a2 = p1.get_action(obs), p2.get_action(obs)
                    self.assertTrue(np.all(np.isfinite(a1["continuous_action"])))
                    self.assertTrue(np.array_equal(a1["continuous_action"], a2["continuous_action"]))
                    self.assertTrue(np.array_equal(a1["discrete_action"], a2["discrete_action"]))
                self.assertEqual(p1.stats.get("guarded_steps", 0), 0)
                self.assertFalse(p1.sense_dead)


if __name__ == "__main__":
    unittest.main()
