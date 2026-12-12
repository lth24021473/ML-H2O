"""Unit & Gate P0 tests for Task 18 — V22 SHE-MPC (H1 & H2 independent verification)."""
from __future__ import annotations

import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml_rl import REPO_ROOT
from ml_rl.eval.task18_v22_she_mpc import (
    BOILER_TANK_CAP_J_PER_K,
    BOILER_TANK_UA_W_PER_K,
    DT_SEC,
    V22SHEMPCPolicy,
    _boiler_tank_step,
)
from submissions.registry import compute_sha256, load_policy_module

V13_FROZEN_SHA = "3eabc07cac2f3ef11a4c66d16fa4aa7395db3dd1d7432f8a05883b5bc8f899e4"


def _synthetic_meta_and_spec(
    ahu_zones: dict[str, list[str]] | None = None,
    morning_start: float = 6.0,
    evening_start: float = 19.0,
):
    """Build a minimal valid competition building_meta_data + action_spec (uneven K, V)."""
    if ahu_zones is None:
        ahu_zones = {"ahu_1": ["room_1", "room_2", "room_3"], "ahu_2": ["room_4", "room_5"]}
    rooms = [r for rs in ahu_zones.values() for r in rs]
    n_ahus = len(ahu_zones)
    n_zones = len(rooms)

    field_names = [
        "hod_sin_000",
        "hod_cos_000",
        "dow_sin_000",
        "dow_cos_000",
        "comfort_mode_now",
        "comfort_mode_soon",
        "num_occupants",
        "hws_supply_water_temperature_sensor",
    ]
    for aid in ahu_zones:
        field_names.append(f"ahs_{aid}_outside_air_temperature_sensor")
    for r in rooms:
        vav = r.replace("room_", "VAV_")
        field_names.append(f"{vav}_zone_air_temperature_sensor")

    temp_indices = list(range(0, n_ahus))
    pressure_indices = list(range(n_ahus, 2 * n_ahus)) + [3 * n_ahus + 1]
    recirc_indices = list(range(2 * n_ahus, 3 * n_ahus))
    water_indices = [3 * n_ahus]
    cursor = 3 * n_ahus + 2
    zone_action_indices = {}
    for r in rooms:
        vav = r.replace("room_", "VAV_")
        zone_action_indices[vav] = {
            "supply_air_damper_percentage_command": cursor,
            "reheat_valve_percentage_command": cursor + 1,
        }
        cursor += 2

    # Simple 2D floor plan with perimeter + core geometry (0=air, 1=wall, 2=exterior)
    fp = np.full((24, 24), 2, dtype=np.int32)
    fp[2:22, 2:22] = 0
    fp[2, 2:22] = 1
    fp[21, 2:22] = 1
    fp[2:22, 2] = 1
    fp[2:22, 21] = 1
    zm = np.zeros((24, 24), dtype=np.int32)
    # Assign rooms across interior bands; last room in ahu_1 is a core room
    slices = [
        (3, 12, 3, 10),
        (12, 21, 3, 10),
        (7, 16, 10, 15),  # core
        (3, 12, 15, 21),
        (12, 21, 15, 21),
    ]
    for i, r in enumerate(rooms):
        rnum = int(r.split("_")[1])
        r0, r1, c0, c1 = slices[i % len(slices)]
        zm[r0:r1, c0:c1] = rnum

    meta = {
        "n_discrete_action": n_ahus + 1,
        "n_continuous_action": cursor,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirc_indices,
        "water_indices": water_indices,
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": ahu_zones,
        "observation_field_names": field_names,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (285.0, 305.0),
        "morning_start_hour": morning_start,
        "evening_start_hour": evening_start,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 5.0},
            "outside_air_temperature_sensor": {"sample_mean": 295.0, "sample_std": 10.0},
        },
        "action_normalization_metadata": {
            "supply_air_temperature_setpoint": {"min_native_value": 285.0, "max_native_value": 305.0},
            "supply_air_static_pressure_setpoint": {"min_native_value": 0.0, "max_native_value": 2000.0},
            "supply_water_temperature_setpoint": {"min_native_value": 310.0, "max_native_value": 350.0},
            "differential_pressure_setpoint": {"min_native_value": 0.0, "max_native_value": 20.0},
        },
        "floor_plan": fp,
        "zone_map": zm,
    }
    spec = {
        "continuous_action": SimpleNamespace(shape=(cursor,), dtype=np.float32),
        "discrete_action": SimpleNamespace(shape=(n_ahus + 1,), dtype=np.int32),
    }
    return meta, spec


def _make_obs(
    meta: dict,
    hour_f: float,
    day_i: int,
    oat_k: float,
    zone_temps_k: list[float],
    tw_k: float = 340.0,
    occ: float = 10.0,
    comfort_now: float = 1.0,
    comfort_soon: float = 1.0,
) -> np.ndarray:
    fnames = meta["observation_field_names"]
    obs = np.zeros(len(fnames), dtype=np.float64)
    idx = {n: i for i, n in enumerate(fnames)}
    ang_h = 2.0 * math.pi * (hour_f / 24.0)
    ang_d = 2.0 * math.pi * (day_i / 7.0)
    obs[idx["hod_sin_000"]] = math.sin(ang_h)
    obs[idx["hod_cos_000"]] = math.cos(ang_h)
    obs[idx["dow_sin_000"]] = math.sin(ang_d)
    obs[idx["dow_cos_000"]] = math.cos(ang_d)
    obs[idx["comfort_mode_now"]] = comfort_now
    obs[idx["comfort_mode_soon"]] = comfort_soon
    obs[idx["num_occupants"]] = occ / 125.0
    obs[idx["hws_supply_water_temperature_sensor"]] = tw_k
    for aid in meta["ahu_zone_assignments"]:
        obs[idx[f"ahs_{aid}_outside_air_temperature_sensor"]] = (oat_k - 295.0) / 10.0
    rooms = [r for rs in meta["ahu_zone_assignments"].values() for r in rs]
    for r, tk in zip(rooms, zone_temps_k, strict=True):
        vav = r.replace("room_", "VAV_")
        obs[idx[f"{vav}_zone_air_temperature_sensor"]] = (tk - 295.0) / 5.0
    return obs


class TestTask18V22SHEMPC(unittest.TestCase):
    def test_v13_frozen_checksum_unchanged(self) -> None:
        v13_path = REPO_ROOT / "submissions/physics/adaptive_empc/v_13_physics.py"
        self.assertEqual(compute_sha256(v13_path), V13_FROZEN_SHA)

    def test_p0_all_flags_off_exact_parity_with_v13(self) -> None:
        meta, spec = _synthetic_meta_and_spec()
        v13_mod = load_policy_module("v_13_physics")
        p_v13 = v13_mod.TransferPolicy(meta, spec)
        p_v22 = V22SHEMPCPolicy(meta, spec, v22_config={"she_h1": 0, "she_h2": 0, "she_antiphase": 0, "she_pooled_id": 0})

        schedule = [
            (4.5, 0, 255.0, [285.0, 286.0, 293.0, 287.0, 288.0], 335.0, 0.0, 0.0, 0.0),
            (5.25, 0, 255.0, [286.0, 287.0, 293.5, 288.0, 289.0], 342.0, 0.0, 0.0, 1.0),
            (6.0, 0, 256.0, [293.5, 294.2, 296.0, 293.8, 294.5], 348.0, 12.0, 1.0, 1.0),
            (9.0, 0, 260.0, [294.0, 294.1, 296.5, 294.0, 295.0], 346.0, 15.0, 1.0, 1.0),
            (14.0, 0, 275.0, [294.3, 295.0, 296.8, 295.0, 296.0], 340.0, 15.0, 1.0, 1.0),
            (18.75, 0, 270.0, [294.2, 294.6, 296.5, 294.8, 295.2], 330.0, 8.0, 1.0, 0.0),
            (19.5, 0, 265.0, [293.0, 293.5, 295.5, 293.5, 294.0], 325.0, 0.0, 0.0, 0.0),
        ]
        for args in schedule:
            obs = _make_obs(meta, *args)
            a13 = p_v13.get_action(obs)
            a22 = p_v22.get_action(obs)
            np.testing.assert_array_equal(a22["discrete_action"], a13["discrete_action"])
            np.testing.assert_array_equal(a22["continuous_action"], a13["continuous_action"])
        self.assertEqual(p_v22.action_fallbacks, 0)

    def test_h1_exact_column_sensitivity_differs_from_simultaneous_perturbation(self) -> None:
        meta, spec = _synthetic_meta_and_spec()
        pol = V22SHEMPCPolicy(meta, spec, v22_config={"she_h1": 1})
        obs = _make_obs(meta, 10.0, 0, 260.0, [294.2, 294.3, 296.2, 294.4, 295.0], 345.0, 12.0, 1.0, 1.0)
        pol.get_action(obs)
        ctrl = pol.ahu_controllers[0]
        # Force strong inter-zone coupling to confirm column-by-column != simultaneous perturbation
        ctrl["adj_sub"][:] = np.array([[0.0, 40.0, 40.0], [40.0, 0.0, 40.0], [40.0, 40.0, 0.0]])
        zi = ctrl["zone_indices"]
        pol.adj_g[np.ix_(zi, zi)] = ctrl["adj_sub"]
        w_e, w_h = pol._energy_weights(10.0, True, 260.0)
        ctx = pol._compute_step_context(obs, 260.0, 345.0, 10.0, 0, True, True, True, w_e, w_h)
        ctx["internal_gain_now"] = pol._internal_gain(True, 12)
        ctx["internal_gain_rollout"] = ctx["internal_gain_now"]
        lp = pol._ahu_local_params(ctrl, ctx)
        oat_seq = np.full(5, 260.0)
        ta_base, diag_sens = pol._compute_exact_post_on_diag_sensitivity(
            lp, lp["ta0"], lp["tm0"], lp["te0"], 3, oat_seq, lp["q_int_roll"], eps=0.5
        )
        # Verify exact match against scalar finite-difference on zone 0 alone
        eps = 0.5
        ta_p = lp["ta0"].copy()
        tm_p = lp["tm0"].copy()
        te_p = lp["te0"].copy()
        ta_p[0] += eps
        tm_p[0] += lp["gamma_m"][0] * eps
        if lp["has_ext"][0]:
            te_p[0] += lp["alpha_e"][0] * eps
        zeros = np.zeros(lp["n_z"])
        for s in range(3):
            ta_p, tm_p, te_p = pol._step_ahu_3r3c(lp, ta_p, tm_p, te_p, 260.0, lp["q_int_roll"], zeros, 294.0, zeros)
            self.assertAlmostEqual(diag_sens[s, 0], (ta_p[0] - ta_base[s, 0]) / eps, places=10)
        # Simultaneous all-zone perturbation must produce strictly LARGER sensitivity due to positive coupling
        ta_all = lp["ta0"] + eps
        tm_all = lp["tm0"] + lp["gamma_m"] * eps
        te_all = lp["te0"] + np.where(lp["has_ext"], lp["alpha_e"] * eps, 0.0)
        for s in range(3):
            ta_all, tm_all, te_all = pol._step_ahu_3r3c(lp, ta_all, tm_all, te_all, 260.0, lp["q_int_roll"], zeros, 294.0, zeros)
        simul_sens_last = (ta_all[0] - ta_base[2, 0]) / eps
        self.assertGreater(simul_sens_last, diag_sens[2, 0] + 1e-3)

    def test_h1_energy_conservation_and_non_canceling_terminal(self) -> None:
        meta, spec = _synthetic_meta_and_spec()
        pol = V22SHEMPCPolicy(meta, spec, v22_config={"she_h1": 1})
        obs = _make_obs(meta, 10.0, 0, 260.0, [294.2, 294.3, 296.2, 294.4, 295.0], 340.0, 12.0, 1.0, 1.0)
        pol.get_action(obs)
        ctrl = pol.ahu_controllers[0]
        w_e, w_h = pol._energy_weights(10.0, True, 260.0)
        ctx = pol._compute_step_context(obs, 260.0, 340.0, 10.0, 0, True, True, True, w_e, w_h)
        ctx["internal_gain_now"] = pol._internal_gain(True, 12)
        ctx["internal_gain_rollout"] = ctx["internal_gain_now"]
        lp = pol._ahu_local_params(ctrl, ctx)

        # Energy conservation check on ON step
        sol = pol._solve_executable_pulse_on(
            lp, lp["ta0"], lp["tm0"], lp["te0"], 340.0,
            lp["ta0"] + np.array([1.0, 0.8, 0.0]), np.array([True, True, False]), np.array([False, False, False]),
            260.0, 260.0, lp["q_int_now"], w_e, w_h, True,
        )
        ev = pol._sim_ahu_step(lp, lp["ta0"], lp["tm0"], lp["te0"], 340.0, sol, 260.0, 260.0, lp["q_int_now"], w_e, w_h, True)
        loss_share = BOILER_TANK_UA_W_PER_K * max(0.0, 340.0 - 260.0) / pol.num_ahus
        lhs = ev["gas_cost_w"] * DT_SEC - (ev["tw"] - 340.0) * BOILER_TANK_CAP_J_PER_K
        rhs = (ev["q_rh_sum"] + loss_share) * DT_SEC
        self.assertAlmostEqual(lhs, rhs, delta=1e-3)

        # Non-canceling terminal check: zone 0 colder by 1 K & zone 1 warmer by 1 K must yield positive net penalty!
        # Give zones 0 & 1 identical realistic perimeter envelope parameters so both drift cold at OAT=260 K
        lp["ca_dt"][:2] = 600.0
        lp["u_ext"][:2] = 65.0
        lp["c_e_te"][:2] = 55.0
        lp["c_e_oat"][:2] = 35.0
        lp["has_ext"][:2] = True
        lp["k_base"][:2] = 900.0
        base_end = {"ta": np.array([294.5, 294.5, 296.0]), "tm": np.array([294.5, 294.5, 296.0]), "te": np.array([280.0, 280.0, 296.0]), "tw": 340.0}
        sw_end = {"ta": np.array([293.5, 295.5, 296.0]), "tm": np.array([294.5, 294.5, 296.0]), "te": np.array([280.0, 280.0, 296.0]), "tw": 340.0}
        dpsi = pol._asymmetric_terminal_delta(lp, sw_end, base_end, 260.0, w_e, w_h, rem_occ_after=30, is_cold_all_day=True)
        self.assertGreater(dpsi, 0.0)

    def test_h1_coast_dual_bound_abort_and_eod_reset(self) -> None:
        meta, spec = _synthetic_meta_and_spec()
        pol = V22SHEMPCPolicy(meta, spec, v22_config={"she_h1": 1})
        # Warm up observer
        obs0 = _make_obs(meta, 10.0, 0, 270.0, [295.5, 295.5, 295.5, 295.5, 295.5], 340.0, 12.0, 1.0, 1.0)
        pol.get_action(obs0)
        # Artificially put AHU 0 in coasting state and push zone 0 above upper bound -> MUST abort!
        pol.coast_rem[0] = 3
        obs_hot = _make_obs(meta, 10.1, 0, 295.0, [297.8, 295.5, 295.5, 295.5, 295.5], 340.0, 12.0, 1.0, 1.0)
        pol.t_air_est[0] = 297.8
        pol.get_action(obs_hot)
        self.assertGreaterEqual(pol.h1_coast_aborts, 1)
        self.assertEqual(int(pol.coast_rem[0]), 0)

        # Transition to non-COMFORT (EOD) must reset coast_rem to 0
        pol.coast_rem[0] = 2
        obs_eod = _make_obs(meta, 19.5, 0, 270.0, [295.5, 295.5, 295.5, 295.5, 295.5], 340.0, 0.0, 0.0, 0.0)
        pol.get_action(obs_eod)
        self.assertEqual(int(pol.coast_rem[0]), 0)

    def test_h2_midnight_wrap_holiday_start_tw_and_infeasible_start(self) -> None:
        # Custom morning_start_hour = 5.0 tests midnight wrap-around from Sunday 23:30 (330 min <= 360)
        meta, spec = _synthetic_meta_and_spec(morning_start=5.0)
        pol = V22SHEMPCPolicy(meta, spec, v22_config={"she_h2": 1})
        mins_sun = pol._compute_mins_to_next_comfort_start(23.5, 6, False, False, False, False)
        self.assertAlmostEqual(mins_sun, 330.0, places=5)
        # Holiday guard within 60 min: comfort_soon == False must suppress preheat
        self.assertIsNone(pol._compute_mins_to_next_comfort_start(4.5, 0, False, False, False, False))
        # Valid weekday within 60 min with comfort_soon == True
        self.assertAlmostEqual(pol._compute_mins_to_next_comfort_start(4.5, 0, False, True, False, False), 30.0, places=5)

        # Start-of-step Tw effect & infeasible-even-on-start-now check (realistic large cold perimeter zone)
        obs_cold = _make_obs(meta, 4.5, 0, 250.0, [274.0, 290.0, 294.0, 290.0, 291.0], 312.0, 0.0, 0.0, 1.0)
        pol.get_action(obs_cold)
        pol.c_air[0] = 6.0e5
        pol.c_mass[0] = 1.8e7
        pol.g_am[0] = 900.0
        pol.u_ext[0] = 180.0
        pol.zone_ext_area[0] = 90.0
        pol.t_air_est[:] = np.array([274.0, 290.0, 294.0, 290.0, 291.0])
        pol.t_mass_est[:] = np.array([275.0, 290.0, 294.0, 290.0, 291.0])
        pol.te_est[:] = np.array([262.0, 282.0, 294.0, 282.0, 284.0])
        ctrl0 = pol.ahu_controllers[0]
        oat_seq = np.full(10, 250.0)
        ta_bg = pol._rollout_building_free_drift(6, oat_seq)
        goal_lo = np.full(5, 294.2)

        ta_low_tw, def_low, ok_low = pol._h2_rollout_ahu_to_deadline(ctrl0, 6, 0, 312.0, False, ta_bg, oat_seq, goal_lo)
        ta_hi_tw, def_hi, _ = pol._h2_rollout_ahu_to_deadline(ctrl0, 6, 0, 350.0, True, ta_bg, oat_seq, goal_lo)
        # Higher start-of-step Tw MUST deliver strictly warmer zone air at deadline!
        self.assertGreater(ta_hi_tw[0], ta_low_tw[0] + 0.5)
        self.assertFalse(ok_low)
        self.assertGreater(float(def_low[0]), float(def_hi[0]))

        # Even when start-now is infeasible (274 K with 30 min left), H2 must wake PRE_ACTIVE immediately!
        act = pol.get_action(obs_cold)
        self.assertEqual(int(act["discrete_action"][0]), 1)
        self.assertGreaterEqual(pol.h2_infeasible_start_steps, 1)
        self.assertEqual(pol.action_fallbacks, 0)
        self.assertEqual(act["continuous_action"].dtype, np.float32)
        self.assertEqual(act["discrete_action"].dtype, np.int32)
        self.assertTrue(np.all(np.isfinite(act["continuous_action"])))
        self.assertTrue(np.all(np.abs(act["continuous_action"]) <= 1.0))

    def test_boiler_tank_step_matches_simulator_equation(self) -> None:
        tw_n, burn = _boiler_tank_step(340.0, 350.0, 10000.0, 260.0, 310.0, 350.0, False)
        self.assertAlmostEqual(tw_n, 342.5, places=6)
        self.assertGreater(burn, 10000.0)
        # Idle cooldown (sp=310, draw=0 -> burn=0, drops by standing loss)
        tw_idle, burn_idle = _boiler_tank_step(340.0, 310.0, 0.0, 260.0, 310.0, 350.0, False)
        self.assertEqual(burn_idle, 0.0)
        self.assertLess(tw_idle, 340.0)


if __name__ == "__main__":
    unittest.main()
