"""Task 18 — V22 SHE-MPC (Switched Hybrid Economic MPC + Capacity-Constrained Reachability Preheat).

Clean research/ablation implementation wrapping frozen v_13_physics.TransferPolicy
WITHOUT modifying v_13_physics.py, simulator, reward, or registry.

Ablation flags (via constructor `v22_config` or `V22_TUNE` JSON env var):
  - she_h1 (0/1): Task 18.1 — Switched AHU ON/OFF duty-cycling (M in {0,1,2,3,5})
  - she_h2 (0/1): Task 18.2 — Capacity-constrained 3R3C reachability preheat
  - she_antiphase (0/1): Optional Task 18.3 (OFF by default)
  - she_pooled_id (0/1): Optional Task 18.3 (OFF by default)

Gate P0 guarantee: when all four flags are 0, every call delegates directly to
frozen v_13_physics.TransferPolicy with exact 0.0 bit-for-bit parity.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from submissions.registry import load_policy_module

_V13_MOD = load_policy_module("v_13_physics")

DT_SEC = float(_V13_MOD.DT_SEC)
AIR_RHO_CP = float(_V13_MOD.AIR_RHO_CP)
WATER_RHO_CP = float(_V13_MOD.WATER_RHO_CP)
AHU_MAX_FLOW = float(_V13_MOD.AHU_MAX_FLOW)
VAV_MAX_FLOW = float(_V13_MOD.VAV_MAX_FLOW)
VAV_MIN_DAMPER = float(_V13_MOD.VAV_MIN_DAMPER)
VAV_MAX_DISCHARGE_K = float(_V13_MOD.VAV_MAX_DISCHARGE_K)
VAV_REHEAT_KV = float(_V13_MOD.VAV_REHEAT_KV)
MIN_STATIC_PRESSURE_PA = float(_V13_MOD.MIN_STATIC_PRESSURE_PA)
MAX_STATIC_PRESSURE_PA = float(_V13_MOD.MAX_STATIC_PRESSURE_PA)
MAX_RECIRCULATION = float(_V13_MOD.MAX_RECIRCULATION)
COOLING_COP = float(_V13_MOD.COOLING_COP)
FAN_EFFICIENCY = float(_V13_MOD.FAN_EFFICIENCY)
ECON_K_PER_PA = float(_V13_MOD.ECON_K_PER_PA)
PUMP_EFFICIENCY = float(_V13_MOD.PUMP_EFFICIENCY)
PASCALS_PER_BAR = float(_V13_MOD.PASCALS_PER_BAR)
BOILER_HEAT_RATE_K_PER_STEP = float(_V13_MOD.BOILER_HEAT_RATE_K_PER_STEP)
BOILER_TANK_CAP_J_PER_K = float(_V13_MOD.BOILER_TANK_CAP_J_PER_K)
BOILER_TANK_UA_W_PER_K = float(_V13_MOD.BOILER_TANK_UA_W_PER_K)
HYDRAULIC_CAP_COEFF = float(_V13_MOD.HYDRAULIC_CAP_COEFF)

_V22_DEFAULTS: dict[str, int] = {
    "she_h1": 0,
    "she_h2": 0,
    "she_antiphase": 0,
    "she_pooled_id": 0,
}


def resolve_v22_config(overrides: Mapping[str, Any] | None = None) -> dict[str, int]:
    cfg = dict(_V22_DEFAULTS)
    raw = os.environ.get("V22_TUNE", "").strip()
    if raw:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("V22_TUNE must be a JSON object")
        unknown = set(parsed.keys()) - set(cfg.keys())
        if unknown:
            raise ValueError(f"Unknown V22_TUNE keys: {sorted(unknown)}")
        for k, v in parsed.items():
            cfg[k] = int(v)
    if overrides:
        unknown = set(overrides.keys()) - set(cfg.keys())
        if unknown:
            raise ValueError(f"Unknown v22_config keys: {sorted(unknown)}")
        for k, v in overrides.items():
            cfg[k] = int(v)
    for k, v in cfg.items():
        if v not in (0, 1):
            raise ValueError(f"Flag {k} must be 0 or 1, got {v}")
    return cfg


def _boiler_tank_step(
    tw: float,
    tw_sp: float,
    coil_heat_w: float,
    oat_k: float,
    water_min: float,
    water_max: float,
    is_ashp: bool,
) -> tuple[float, float]:
    """Exact simulator boiler.py:165-179 tank energy balance (returns tw_next, burner_w)."""
    if is_ashp:
        return float(np.clip(tw_sp, water_min, water_max)), max(0.0, float(coil_heat_w))
    loss = BOILER_TANK_UA_W_PER_K * max(0.0, tw - oat_k)
    needed = BOILER_TANK_CAP_J_PER_K * (tw_sp - tw) / DT_SEC + coil_heat_w + loss
    max_rate = max(coil_heat_w, 0.0) + loss + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
    burn = min(max(needed, 0.0), max_rate)
    tw_next = tw + (burn - coil_heat_w - loss) * DT_SEC / BOILER_TANK_CAP_J_PER_K
    return float(np.clip(tw_next, water_min, water_max)), float(burn)


class V22SHEMPCPolicy(_V13_MOD.TransferPolicy):
    """V22 SHE-MPC wrapping frozen V13 with isolated H1 & H2 modules."""

    name = "v_22_she_mpc"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        v22_config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(building_meta_data, action_spec)
        self.v22_cfg = resolve_v22_config(v22_config)
        self.she_h1 = bool(self.v22_cfg["she_h1"])
        self.she_h2 = bool(self.v22_cfg["she_h2"])
        self.she_antiphase = bool(self.v22_cfg["she_antiphase"])
        self.she_pooled_id = bool(self.v22_cfg["she_pooled_id"])

        # Per-AHU H1 coast tracking & diagnostics
        self.coast_rem = np.zeros(self.num_ahus, dtype=np.int32)
        self.h1_cycles_selected = 0
        self.h1_coast_steps_executed = 0
        self.h1_coast_aborts = 0
        self.h1_infeasible_rejects = 0
        self.h2_pre_active_steps = 0
        self.h2_pre_wait_steps = 0
        self.h2_infeasible_start_steps = 0

    # =========================================================================
    # Shared Physics Helpers (Exact 3R3C, Timing, Boiler & Terminal Valuation)
    # =========================================================================

    def _ahu_local_params(self, ctrl: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        z_idx = ctrl["zone_indices"]
        ta = self.t_air_est[z_idx]
        tm = self.t_mass_est[z_idx]
        te = self.te_est[z_idx]
        g_m_eff, gamma_m, k_base = self._implicit_coeffs()
        _, c_e_te, c_e_oat, alpha_e, beta_e, gamma_eo, has_ext = self._ext_coeffs()
        adj_sub = ctrl["adj_sub"]
        q_inter_z = self.adj_g[z_idx] @ self.t_air_est
        q_inter_ext_z = q_inter_z - (adj_sub @ ta)
        q_int_now = ctx["internal_gain_now"][z_idx] if "internal_gain_now" in ctx else (
            self.zone_area[z_idx] * (10.0 if ctx["comfort_end"] else 2.0) + (100.0 if ctx["comfort_end"] else 0.0)
        )
        q_int_roll = ctx["internal_gain_rollout"][z_idx] if "internal_gain_rollout" in ctx else q_int_now
        return {
            "z_idx": z_idx,
            "n_z": len(z_idx),
            "ta0": ta.copy(),
            "tm0": tm.copy(),
            "te0": te.copy(),
            "ca_dt": self.c_air[z_idx] / DT_SEC,
            "cm_dt": self.c_mass[z_idx] / DT_SEC,
            "ce_dt": np.maximum(1.0, self.zone_ext_area[z_idx] * 1.65e5) / DT_SEC,
            "g_am": self.g_am[z_idx],
            "g_m_eff": g_m_eff[z_idx],
            "gamma_m": gamma_m[z_idx],
            "k_base": k_base[z_idx],
            "u_ext": self.u_ext[z_idx],
            "c_e_te": c_e_te[z_idx],
            "c_e_oat": c_e_oat[z_idx],
            "alpha_e": alpha_e[z_idx],
            "beta_e": beta_e[z_idx],
            "gamma_eo": gamma_eo[z_idx],
            "has_ext": has_ext[z_idx],
            "adj_sub": adj_sub,
            "q_inter_ext": q_inter_ext_z,
            "q_bias": self.q_bias[z_idx],
            "q_int_now": q_int_now,
            "q_int_roll": q_int_roll,
            "lo": ctx["band_lo"][z_idx],
            "hi": ctx["band_hi"][z_idx],
            "t_lo": ctx["target_lo"][z_idx],
            "t_hi": ctx["target_hi"][z_idx],
            "ow": ctx["occ_weight"][z_idx],
        }

    def _step_ahu_3r3c(
        self,
        lp: dict[str, Any],
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        oat_k: float,
        q_int: np.ndarray,
        g_air: np.ndarray,
        t_sup: float,
        q_rh: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_ext = lp["c_e_te"] * te + lp["c_e_oat"] * oat_k
        q_inter = (lp["adj_sub"] @ ta) + lp["q_inter_ext"]
        n_vec = lp["ca_dt"] * ta + lp["g_m_eff"] * tm + q_ext + q_inter + q_int + lp["q_bias"]
        ta_next = (n_vec + q_rh + g_air * t_sup) / (lp["k_base"] + g_air)
        tm_next = (1.0 - lp["gamma_m"]) * tm + lp["gamma_m"] * ta_next
        te_next = np.where(lp["has_ext"], lp["alpha_e"] * ta_next + lp["beta_e"] * te + lp["gamma_eo"] * oat_k, ta_next)
        return ta_next, tm_next, te_next

    def _sim_ahu_step(
        self,
        lp: dict[str, Any],
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        tw: float,
        sol: dict[str, Any],
        oat_start: float,
        oat_end: float,
        q_int: np.ndarray,
        we_s: float,
        wh_s: float,
        is_cold_all_day: bool,
    ) -> dict[str, Any]:
        """Exact single-step forward physics & official-aligned C/E/G evaluation for one AHU."""
        run = int(sol["run"])
        n_z = lp["n_z"]
        tw_avail = self.water_max if self.is_ashp else float(np.clip(tw, self.water_min, self.water_max))

        if run == 0:
            zeros = np.zeros(n_z, dtype=np.float64)
            ta_next, tm_next, te_next = self._step_ahu_3r3c(lp, ta, tm, te, oat_start, q_int, zeros, 294.0, zeros)
            p_fan = 0.0
            p_chill = 0.0
            p_pump = 0.0
            q_rh_act = zeros
            q_draw_ahu = 0.0
            # Exact per-AHU energy-conserving boiler tank step (1/K share of standing loss, full C_w)
            if self.is_ashp:
                tw_next = self.water_max
                gas_cost_w = 0.0
            else:
                loss_share = BOILER_TANK_UA_W_PER_K * max(0.0, tw_avail - oat_start) / float(max(1, self.num_ahus))
                tw_next = float(np.clip(tw_avail - loss_share * DT_SEC / BOILER_TANK_CAP_J_PER_K, self.water_min, self.water_max))
                gas_cost_w = 0.0
        else:
            f_act = np.asarray(sol["f_act"], dtype=np.float64)
            f_sum = float(np.sum(f_act))
            r_use = float(sol["recirc"])
            p_static = float(sol["p_static"])
            t_cmd = float(sol["t_sup_cmd"])
            # Start-of-step thermal delivery uses flow-weighted T_ret(t) and oat_start
            t_ret_start = float(np.dot(f_act, ta) / max(f_sum, 1e-6)) if f_sum > 1e-6 else float(np.mean(ta))
            t_mix_start = r_use * t_ret_start + (1.0 - r_use) * oat_start
            t_sup_start = min(t_mix_start, t_cmd)
            g_air = AIR_RHO_CP * f_act

            # Enforce start-of-step hydraulic & air discharge caps on actual reheat
            q_hyd_cap = HYDRAULIC_CAP_COEFF * max(0.0, tw_avail - t_sup_start)
            q_air_cap = g_air * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_start)
            q_rh_act = np.clip(np.asarray(sol["reheat_w"], dtype=np.float64), 0.0, np.minimum(q_air_cap, q_hyd_cap))

            ta_next, tm_next, te_next = self._step_ahu_3r3c(
                lp, ta, tm, te, oat_start, q_int, g_air, t_sup_start, q_rh_act
            )

            # End-of-step chiller billing matches simulator_flexible_floor_plan.py!
            t_ret_end = float(np.dot(f_act, ta_next) / max(f_sum, 1e-6)) if f_sum > 1e-6 else float(np.mean(ta_next))
            t_mix_end = r_use * t_ret_end + (1.0 - r_use) * oat_end
            t_sup_end = min(t_mix_end, t_cmd)
            p_chill = f_sum * AIR_RHO_CP * max(0.0, t_mix_end - t_sup_end) / COOLING_COP
            p_fan = f_sum * p_static * (2.0 - r_use) / FAN_EFFICIENCY

            q_draw_ahu = float(np.sum(q_rh_act))
            if q_draw_ahu > 20.0:
                dt_coil = max(2.0, tw_avail - t_sup_start)
                fw = q_rh_act / (WATER_RHO_CP * dt_coil)
                dp_bar = float(np.clip((float(np.max(fw)) * 3600.0 / (0.99 * VAV_REHEAT_KV)) ** 2, 0.005, self.dp_max))
                p_pump = float(np.sum(fw)) * dp_bar * PASCALS_PER_BAR / PUMP_EFFICIENCY
            else:
                p_pump = 0.0

            # Exact energy-conserving boiler tank step: burn_w*dt - (tw_next-tw)*C_w == (q_draw + loss_share)*dt
            if self.is_ashp:
                tw_next = self.water_max
                gas_cost_w = q_draw_ahu
            else:
                if q_draw_ahu > 20.0:
                    t_need = float(np.max(t_sup_start + q_rh_act / max(HYDRAULIC_CAP_COEFF * 0.94, 1.0)))
                    tw_sp = float(
                        np.clip(
                            max(tw_avail, t_need + 0.4) if is_cold_all_day else (t_need + 0.4),
                            self.water_min,
                            self.water_max,
                        )
                    )
                else:
                    tw_sp = self.water_min
                loss_share = BOILER_TANK_UA_W_PER_K * max(0.0, tw_avail - oat_start) / float(max(1, self.num_ahus))
                needed = BOILER_TANK_CAP_J_PER_K * (tw_sp - tw_avail) / DT_SEC + q_draw_ahu + loss_share
                max_rate = q_draw_ahu + loss_share + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
                burn_w = min(max(needed, 0.0), max_rate)
                tw_next = float(
                    np.clip(
                        tw_avail + (burn_w - q_draw_ahu - loss_share) * DT_SEC / BOILER_TANK_CAP_J_PER_K,
                        self.water_min,
                        self.water_max,
                    )
                )
                gas_cost_w = burn_w

        regret = float(np.sum(lp["ow"] * self._comfort_regret(ta_next, lp["lo"], lp["hi"])))
        step_cost = regret + we_s * (p_fan + p_chill + p_pump) + wh_s * gas_cost_w
        return {
            "ta": ta_next,
            "tm": tm_next,
            "te": te_next,
            "tw": tw_next,
            "regret": regret,
            "step_cost": step_cost,
            "q_rh_sum": q_draw_ahu,
            "p_fan": p_fan,
            "p_chill": p_chill,
            "p_pump": p_pump,
            "gas_cost_w": gas_cost_w,
        }

    def _compute_exact_post_on_diag_sensitivity(
        self,
        lp: dict[str, Any],
        ta_post0: np.ndarray,
        tm_post0: np.ndarray,
        te_post0: np.ndarray,
        M_max: int,
        oat_seq: np.ndarray,
        q_int: np.ndarray,
        eps: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact post-ON column-by-column 3R3C diagonal sensitivity S[s, j] = dT_a,j(t+1+s)/dT_a,j(t+1).

        Vectorized across all n_z single-zone perturbations (one row per zone j, NEVER simultaneous!).
        Couples air perturbation +eps on zone j to its slab (+gamma_m[j]*eps) and exterior wall
        (+alpha_e[j]*eps when has_ext[j]) exactly as produced by an implicit ON step.
        """
        n_z = lp["n_z"]
        ca_dt = lp["ca_dt"][None, :]
        g_m_eff = lp["g_m_eff"][None, :]
        gamma_m = lp["gamma_m"][None, :]
        one_m_g = 1.0 - gamma_m
        inv_kb = (1.0 / lp["k_base"])[None, :]
        c_e_te = lp["c_e_te"][None, :]
        c_e_oat = lp["c_e_oat"][None, :]
        alpha_e = lp["alpha_e"][None, :]
        beta_e = lp["beta_e"][None, :]
        gamma_eo = lp["gamma_eo"][None, :]
        has_ext = lp["has_ext"][None, :]
        adj_t = lp["adj_sub"].T
        q_fix = (lp["q_inter_ext"] + q_int + lp["q_bias"])[None, :]

        # Row 0 = baseline unperturbed post-ON state; rows 1..n_z = individual zone j perturbed by +eps
        ta = np.repeat(ta_post0[None, :], n_z + 1, axis=0)
        tm = np.repeat(tm_post0[None, :], n_z + 1, axis=0)
        te = np.repeat(te_post0[None, :], n_z + 1, axis=0)
        idx = np.arange(n_z)
        ta[1 + idx, idx] += eps
        tm[1 + idx, idx] += lp["gamma_m"] * eps
        te[1 + idx, idx] += np.where(lp["has_ext"], lp["alpha_e"] * eps, 0.0)

        ta_off_base = np.empty((M_max, n_z), dtype=np.float64)
        diag_sens = np.empty((M_max, n_z), dtype=np.float64)

        for s in range(M_max):
            oat_s = float(oat_seq[min(s + 1, len(oat_seq) - 1)])
            n_vec = ca_dt * ta + g_m_eff * tm + c_e_te * te + c_e_oat * oat_s + (ta @ adj_t) + q_fix
            ta_n = n_vec * inv_kb
            tm_n = one_m_g * tm + gamma_m * ta_n
            te_n = np.where(has_ext, alpha_e * ta_n + beta_e * te + gamma_eo * oat_s, ta_n)
            ta, tm, te = ta_n, tm_n, te_n
            ta_off_base[s] = ta[0]
            diag_sens[s] = (ta[1 + idx, idx] - ta[0]) / eps

        return ta_off_base, diag_sens

    def _build_greedy_v13_step_sol(
        self,
        lp: dict[str, Any],
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        tw: float,
        oat_start: float,
        oat_end: float,
        q_int: np.ndarray,
        we_s: float,
        wh_s: float,
        prev_on: int,
        is_cold_all_day: bool,
    ) -> dict[str, Any]:
        """Fast faithful 1-step V13 closed-loop proxy inside baseline rollout (includes valid OFF + switch_pen)."""
        n_z = lp["n_z"]
        zeros = np.zeros(n_z, dtype=np.float64)
        ta_f, _, _ = self._step_ahu_3r3c(lp, ta, tm, te, oat_start, q_int, zeros, 294.0, zeros)
        need_h = ta_f < lp["t_lo"]
        need_c = ta_f > lp["t_hi"]

        off_sol = {
            "run": 0,
            "recirc": MAX_RECIRCULATION,
            "t_sup_cmd": self.sup_air_max,
            "t_sup_actual": float(np.mean(ta)),
            "p_static": MIN_STATIC_PRESSURE_PA,
            "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
            "g_air": zeros,
            "f_act": zeros,
            "reheat_w": zeros,
            "t_ret": float(np.mean(ta)),
            "tw_future_need": self.water_min,
        }
        if not (bool(need_h.any()) or bool(need_c.any())):
            return off_sol

        t_goal = np.where(need_h, lp["t_lo"] + 0.02, np.where(need_c, lp["t_hi"] - 0.02, ta_f))
        on_sol = self._solve_executable_pulse_on(
            lp, ta, tm, te, tw, t_goal, need_h, need_c, oat_start, oat_end, q_int, we_s, wh_s, is_cold_all_day
        )
        # Compare valid V13 OFF candidate vs ON candidate with V13's exact switch_pen = 5e-5
        eval_off = self._sim_ahu_step(lp, ta, tm, te, tw, off_sol, oat_start, oat_end, q_int, we_s, wh_s, is_cold_all_day)
        eval_on = self._sim_ahu_step(lp, ta, tm, te, tw, on_sol, oat_start, oat_end, q_int, we_s, wh_s, is_cold_all_day)
        sw_pen = 5e-5
        if prev_on == 1:
            choose_on = eval_on["step_cost"] <= eval_off["step_cost"] + sw_pen
        else:
            choose_on = eval_on["step_cost"] + sw_pen < eval_off["step_cost"]
        return on_sol if choose_on else off_sol

    def _solve_executable_pulse_on(
        self,
        lp: dict[str, Any],
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        tw: float,
        t_target: np.ndarray,
        active_h: np.ndarray,
        active_c: np.ndarray,
        oat_start: float,
        oat_end: float,
        q_int: np.ndarray,
        we_s: float,
        wh_s: float,
        is_cold_all_day: bool,
    ) -> dict[str, Any]:
        """Build physically executable ON action respecting start-of-step Tw, C_hyd, T_dis_max, d_min, P_min, F_max."""
        n_z = lp["n_z"]
        tw_avail = self.water_max if self.is_ashp else float(np.clip(tw, self.water_min, self.water_max))
        t_ret_init = float(np.mean(ta))
        any_c = bool(np.any(active_c))
        any_h = bool(np.any(active_h))

        # Supply air & recirculation candidate pairs
        t_mix_cap = MAX_RECIRCULATION * t_ret_init + (1.0 - MAX_RECIRCULATION) * oat_start
        tc_pairs: list[tuple[float, float]] = []
        if not any_c:
            tc_pairs.append((float(np.clip(max(self.sup_air_max, t_mix_cap + 0.5), self.sup_air_min, self.sup_air_max)), MAX_RECIRCULATION))
        else:
            t_cool_cmd = float(np.clip(min(t_mix_cap, 286.0), self.sup_air_min, self.sup_air_max))
            tc_pairs.append((t_cool_cmd, MAX_RECIRCULATION))
            econ_adv = t_ret_init - oat_start
            if econ_adv > MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA:
                r_ec = float(np.clip((t_cool_cmd - oat_start) / max(econ_adv, 1e-6), 0.0, MAX_RECIRCULATION))
                if abs(r_ec - MAX_RECIRCULATION) > 0.03:
                    tc_pairs.append((t_cool_cmd, r_ec))
            if any_h:
                tc_pairs.append((float(np.clip(t_mix_cap, self.sup_air_min, self.sup_air_max)), MAX_RECIRCULATION))

        q_ext = lp["c_e_te"] * te + lp["c_e_oat"] * oat_start
        q_inter = (lp["adj_sub"] @ ta) + lp["q_inter_ext"]
        n_vec = lp["ca_dt"] * ta + lp["g_m_eff"] * tm + q_ext + q_inter + q_int + lp["q_bias"]
        ta_free = n_vec / lp["k_base"]

        best_sol: dict[str, Any] | None = None
        best_score = float("inf")

        for t_cmd, r_use in tc_pairs:
            t_mix0 = r_use * t_ret_init + (1.0 - r_use) * oat_start
            t_sup0 = min(t_mix0, t_cmd)
            q_hyd0 = HYDRAULIC_CAP_COEFF * max(0.0, tw_avail - t_sup0)

            # Analytical required airflow per zone to hit t_target
            g_req = np.zeros(n_z, dtype=np.float64)
            if any_h:
                q_def = np.maximum(0.0, lp["k_base"] * (t_target - ta_free))
                free_h = active_h & (t_sup0 > t_target + 0.12)
                g_fh = np.where(free_h, q_def / np.maximum(0.15, t_sup0 - t_target), 0.0)
                g_ch = np.where(active_h & (~free_h), q_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - t_target), 0.0)
                g_hcap = max(60.0, q_hyd0 / max(1.5, VAV_MAX_DISCHARGE_K - t_sup0))
                g_req = np.where(active_h, np.maximum(g_fh, np.minimum(g_ch, g_hcap)), g_req)
            if any_c:
                can_c = active_c & (t_sup0 < t_target - 0.12)
                g_cc = np.where(can_c, lp["k_base"] * (ta_free - t_target) / np.maximum(0.15, t_target - t_sup0), 0.0)
                g_req = np.where(can_c, np.maximum(g_req, g_cc), g_req)

            f_req = g_req / AIR_RHO_CP
            f_sorted = np.sort(f_req)
            p_cands = {float(self._p_min_eff)}
            for f_anc in (f_sorted[-1], f_sorted[-2] if n_z >= 2 else f_sorted[-1]):
                p_anc = float(np.clip(MAX_STATIC_PRESSURE_PA * (f_anc / VAV_MAX_FLOW) ** 2, self._p_min_eff, self._p_max_eff))
                p_cands.add(p_anc)
            if len(p_cands) >= 2:
                p_cands.add(0.5 * (min(p_cands) + max(p_cands)))

            for p_st in sorted(p_cands):
                f_max_p = VAV_MAX_FLOW * math.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
                dampers = np.clip(f_req / max(f_max_p, 1e-4), VAV_MIN_DAMPER, 1.0)
                f_unr = dampers * f_max_p
                f_act = f_unr * min(1.0, AHU_MAX_FLOW / max(float(np.sum(f_unr)), 1e-6))
                f_sum = float(np.sum(f_act))
                g_air = AIR_RHO_CP * f_act
                # Recompute EXACT flow-weighted T_ret & T_sup
                t_ret_f = float(np.dot(f_act, ta) / max(f_sum, 1e-6)) if f_sum > 1e-6 else t_ret_init
                t_mix_f = r_use * t_ret_f + (1.0 - r_use) * oat_start
                t_sup_f = min(t_mix_f, t_cmd)
                q_hyd_f = HYDRAULIC_CAP_COEFF * max(0.0, tw_avail - t_sup_f)
                q_air_cap = g_air * max(0.0, VAV_MAX_DISCHARGE_K - t_sup_f)

                # Exact reheat for active_h zones + tempering protection for non-heating zones
                q_rh_h = np.where(
                    active_h,
                    np.maximum(0.0, (lp["k_base"] + g_air) * t_target - n_vec - g_air * t_sup_f),
                    0.0,
                )
                ta_no_rh = (n_vec + g_air * t_sup_f) / (lp["k_base"] + g_air)
                q_rh_temp = np.where(
                    (~active_h) & (ta_no_rh < lp["t_lo"]),
                    np.maximum(0.0, (lp["k_base"] + g_air) * lp["t_lo"] - n_vec - g_air * t_sup_f),
                    0.0,
                )
                q_rh = np.clip(q_rh_h + q_rh_temp, 0.0, np.minimum(q_air_cap, q_hyd_f))

                sol = {
                    "run": 1,
                    "recirc": r_use,
                    "t_sup_cmd": t_cmd,
                    "t_sup_actual": t_sup_f,
                    "p_static": p_st,
                    "dampers": dampers,
                    "g_air": g_air,
                    "f_act": f_act,
                    "reheat_w": q_rh,
                    "t_ret": t_ret_f,
                    "tw_future_need": float(
                        np.clip(
                            float(np.max(t_sup_f + q_rh / max(HYDRAULIC_CAP_COEFF * 0.90, 1.0))) if float(np.sum(q_rh)) > 20.0 else self.water_min,
                            self.water_min,
                            self.water_max,
                        )
                    ),
                }
                ev = self._sim_ahu_step(lp, ta, tm, te, tw, sol, oat_start, oat_end, q_int, we_s, wh_s, is_cold_all_day)
                # Penalize shortfall from t_target on active zones + step cost to pick cleanest anchor
                shortfall = np.where(active_h, np.maximum(0.0, t_target - ev["ta"]), 0.0) + np.where(
                    active_c, np.maximum(0.0, ev["ta"] - t_target), 0.0
                )
                rank = ev["step_cost"] + float(np.sum(lp["ow"] * shortfall * 0.25))
                if rank < best_score:
                    best_score = rank
                    best_sol = sol

        assert best_sol is not None
        return best_sol

    def _asymmetric_terminal_delta(
        self,
        lp: dict[str, Any],
        sw_end: dict[str, Any],
        base_end: dict[str, Any],
        oat_end: float,
        we_end: float,
        wh_end: float,
        rem_occ_after: int,
        is_cold_all_day: bool,
    ) -> float:
        """Non-canceling asymmetric terminal value DeltaPsi(x_sw(L), x_base(L)).

        Distinguishes heating vs cooling per zone, includes air + slab + exterior wall + boiler tank,
        and NEVER allows surplus heat in one zone to cancel a deficit in another zone.
        """
        if rem_occ_after <= 1:
            return 0.0

        # Determine each zone's free-drift direction at horizon end from base_end
        zeros = np.zeros(lp["n_z"], dtype=np.float64)
        ta_b_next, _, _ = self._step_ahu_3r3c(
            lp, base_end["ta"], base_end["tm"], base_end["te"], oat_end, lp["q_int_roll"], zeros, 294.0, zeros
        )
        drift = ta_b_next - base_end["ta"]
        is_heat_z = drift < -0.005
        is_cool_z = drift > 0.005

        eta_air = lp["ca_dt"] / lp["k_base"]
        tau_m = (lp["cm_dt"] * DT_SEC) / np.maximum(lp["g_am"], 1.0)
        t_rem_s = float(rem_occ_after) * DT_SEC
        u_rem = 1.0 - np.exp(-t_rem_s / np.maximum(tau_m, DT_SEC))
        frac_keep = lp["g_am"] / np.maximum(lp["g_am"] + lp["u_ext"], 1.0)
        eta_mass = eta_air * frac_keep * u_rem
        # Interior-facing fraction of exterior wall stored energy
        eta_wall = np.where(lp["has_ext"], 0.35 * eta_air * (1.0 - np.exp(-t_rem_s / 3600.0)), 0.0)

        # Effective marginal heating score per W (including OA enthalpy factor!)
        t_ret_b = float(np.mean(base_end["ta"]))
        t_mix_b = MAX_RECIRCULATION * t_ret_b + (1.0 - MAX_RECIRCULATION) * oat_end
        oa_mult_h = float(np.clip((VAV_MAX_DISCHARGE_K - t_mix_b) / max(1.0, VAV_MAX_DISCHARGE_K - t_ret_b), 1.0, 2.5))
        c_h = wh_end * oa_mult_h

        cool_free = (t_ret_b - oat_end) > (MIN_STATIC_PRESSURE_PA * ECON_K_PER_PA) and (t_mix_b <= 286.15)
        if cool_free:
            c_c = 0.0 if is_cold_all_day else 0.08 * (we_end / COOLING_COP)
        else:
            oa_mult_c = float(np.clip(max(0.0, t_mix_b - 285.0) / max(1.0, t_ret_b - 285.0), 0.5, 2.5))
            c_c = (we_end / COOLING_COP) * oa_mult_c

        # Per-zone deficits (+) and surpluses (-) without cross-zone cancellation
        d_ta = base_end["ta"] - sw_end["ta"]  # >0 means sw is COLDER than base
        d_tm = base_end["tm"] - sw_end["tm"]
        d_te = base_end["te"] - sw_end["te"]

        e_def_h = (
            eta_air * lp["ca_dt"] * np.maximum(0.0, d_ta)
            + eta_mass * lp["cm_dt"] * np.maximum(0.0, d_tm)
            + eta_wall * lp["ce_dt"] * np.maximum(0.0, d_te)
        )
        # Cap credited surplus to recoverable band headroom so overcharging isn't over-credited
        head_h = np.maximum(0.0, lp["hi"] - base_end["ta"])
        e_sur_h = (
            eta_air * lp["ca_dt"] * np.minimum(np.maximum(0.0, -d_ta), head_h)
            + eta_mass * lp["cm_dt"] * np.minimum(np.maximum(0.0, -d_tm), 1.5)
            + eta_wall * lp["ce_dt"] * np.minimum(np.maximum(0.0, -d_te), 1.5)
        )
        term_h = float(np.sum(np.where(is_heat_z, c_h * (1.05 * e_def_h - 0.85 * e_sur_h), 0.0)))

        # Cooling regime: sw WARMER than base (d_ta < 0) is a deficit
        e_def_c = (
            eta_air * lp["ca_dt"] * np.maximum(0.0, -d_ta)
            + eta_mass * lp["cm_dt"] * np.maximum(0.0, -d_tm)
            + eta_wall * lp["ce_dt"] * np.maximum(0.0, -d_te)
        )
        head_c = np.maximum(0.0, base_end["ta"] - lp["lo"])
        e_sur_c = (
            eta_air * lp["ca_dt"] * np.minimum(np.maximum(0.0, d_ta), head_c)
            + eta_mass * lp["cm_dt"] * np.minimum(np.maximum(0.0, d_tm), 1.5)
            + eta_wall * lp["ce_dt"] * np.minimum(np.maximum(0.0, d_te), 1.5)
        )
        term_c = float(np.sum(np.where(is_cool_z, c_c * (1.05 * e_def_c - 0.85 * e_sur_c), 0.0)))

        # Boiler tank terminal energy difference (full C_w/dt matching _sim_ahu_step conservation)
        term_tank = 0.0
        if not self.is_ashp:
            d_tw = base_end["tw"] - sw_end["tw"]  # >0 means sw depleted tank more than base
            tank_w_eq = BOILER_TANK_CAP_J_PER_K / DT_SEC
            if d_tw > 0.0:
                term_tank = wh_end * 1.05 * tank_w_eq * d_tw
            else:
                term_tank = -wh_end * 0.85 * tank_w_eq * (-d_tw)

        return term_h + term_c + term_tank

    # =========================================================================
    # Task 18.1 — H1 Independent Implementation (Switched AHU Duty-Cycling)
    # =========================================================================

    def _optimize_ahu(
        self,
        ctrl: dict[str, Any],
        oat_k: float,
        water_temp_now: float,
        ctx: dict[str, Any],
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        # Gate P0 exact parity when H1 is disabled
        if not self.she_h1:
            return super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)

        a_idx = ctrl["ahu_idx"]
        z_idx = ctrl["zone_indices"]
        n_z = len(z_idx)
        ahu_mode = ctx["ahu_modes"][a_idx] if a_idx < len(ctx["ahu_modes"]) else ctx["mode"]
        rem_occ = int(ctx.get("rem_occ_steps", 0))

        # Reset coasting outside COMFORT or near end-of-day / empty AHU
        if ahu_mode != "COMFORT" or rem_occ < 2 or n_z == 0:
            self.coast_rem[a_idx] = 0
            return super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)

        lp = self._ahu_local_params(ctrl, ctx)
        zeros = np.zeros(n_z, dtype=np.float64)
        ta_free_1, _, _ = self._step_ahu_3r3c(
            lp, lp["ta0"], lp["tm0"], lp["te0"], oat_k, lp["q_int_now"], zeros, 294.0, zeros
        )
        safe_both_bounds = bool(np.all((ta_free_1 >= lp["t_lo"]) & (ta_free_1 <= lp["t_hi"])))

        # Step 0: Active closed-loop coast execution with instant dual-bound abort!
        if self.coast_rem[a_idx] > 0:
            if safe_both_bounds:
                self.coast_rem[a_idx] -= 1
                self.h1_coast_steps_executed += 1
                f_prev = self.prev_zone_f_act[z_idx]
                f_prev_sum = float(np.sum(f_prev))
                t_ret_init = float(np.dot(f_prev, lp["ta0"]) / f_prev_sum) if f_prev_sum > 1e-4 else float(np.mean(lp["ta0"]))
                return {
                    "run": 0,
                    "recirc": MAX_RECIRCULATION,
                    "t_sup_cmd": self.sup_air_max,
                    "t_sup_actual": t_ret_init,
                    "p_static": MIN_STATIC_PRESSURE_PA,
                    "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
                    "g_air": zeros,
                    "f_act": zeros,
                    "reheat_w": zeros,
                    "t_ret": t_ret_init,
                    "tw_future_need": self.water_min,
                }
            self.coast_rem[a_idx] = 0
            self.h1_coast_aborts += 1

        # Compute exact V13 baseline decision FIRST (preserving V13 OFF candidate & switch_pen!)
        v13_sol = super()._optimize_ahu(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)

        # If V13 already chose OFF, respect V13 strictly!
        if int(v13_sol["run"]) == 0:
            return v13_sol

        # Quick skip for pure heavy-cooling regimes (where d_min waste is negligible and cooling needs continuous flow)
        if oat_k > float(np.mean(lp["hi"])) + 1.0 and float(np.sum(v13_sol["reheat_w"])) <= 1.0:
            return v13_sol

        M_cands = [M for M in (1, 2, 3, 5) if (1 + M) <= rem_occ]
        if not M_cands:
            return v13_sol
        L_max = 1 + max(M_cands)

        # Common forcing & tariffs across L_max steps
        oat_fut = self._forecast_oat_seq(oat_k, L_max, max_delta=4.0)
        oat_seq = np.concatenate([[oat_k], oat_fut])  # length L_max + 1
        we_fut, wh_fut = self._future_tariff_seq(ctx["hour_f"], ctx["day_i"], oat_fut)
        we_seq = np.concatenate([[w_elec], we_fut])
        wh_seq = np.concatenate([[w_heat], wh_fut])
        is_cold_all_day = bool(ctx.get("is_cold_all_day", True))

        # Step 1: Roll forward full V13 baseline over L_max steps (step 0 = exact v13_sol, steps >=1 = V13 with OFF + switch_pen)
        base_cum_cost = np.zeros(L_max + 1, dtype=np.float64)
        base_cum_reg = np.zeros(L_max + 1, dtype=np.float64)
        base_states: list[dict[str, Any]] = [{}] * (L_max + 1)

        ta_b, tm_b, te_b, tw_b = lp["ta0"].copy(), lp["tm0"].copy(), lp["te0"].copy(), float(water_temp_now)
        prev_on_b = int(self.prev_ahu_on[a_idx])
        post0_state: dict[str, Any] | None = None

        for s in range(L_max):
            q_int_s = lp["q_int_now"] if s == 0 else lp["q_int_roll"]
            if s == 0:
                sol_b = v13_sol
            else:
                sol_b = self._build_greedy_v13_step_sol(
                    lp, ta_b, tm_b, te_b, tw_b, float(oat_seq[s]), float(oat_seq[s + 1]),
                    q_int_s, float(we_seq[s]), float(wh_seq[s]), prev_on_b, is_cold_all_day,
                )
            ev_b = self._sim_ahu_step(
                lp, ta_b, tm_b, te_b, tw_b, sol_b, float(oat_seq[s]), float(oat_seq[s + 1]),
                q_int_s, float(we_seq[s]), float(wh_seq[s]), is_cold_all_day,
            )
            ta_b, tm_b, te_b, tw_b = ev_b["ta"], ev_b["tm"], ev_b["te"], ev_b["tw"]
            prev_on_b = int(sol_b["run"])
            base_cum_cost[s + 1] = base_cum_cost[s] + ev_b["step_cost"]
            base_cum_reg[s + 1] = base_cum_reg[s] + ev_b["regret"]
            base_states[s + 1] = {"ta": ta_b.copy(), "tm": tm_b.copy(), "te": te_b.copy(), "tw": tw_b}
            if s == 0:
                post0_state = base_states[1]

        assert post0_state is not None
        # Step 2: Exact post-ON column-by-column 3R3C sensitivity from post0_state!
        M_max = max(M_cands)
        ta_off_base, diag_sens = self._compute_exact_post_on_diag_sensitivity(
            lp, post0_state["ta"], post0_state["tm"], post0_state["te"], M_max, oat_seq, lp["q_int_roll"], eps=0.5
        )

        # Base V-scaled Newsvendor margin already carried by (t_lo - lo) and (hi - t_hi)
        m_lo_base = np.maximum(0.015, lp["t_lo"] - lp["lo"])
        m_hi_base = np.maximum(0.015, lp["hi"] - lp["t_hi"])

        best_win: dict[str, Any] | None = None
        off_sol_template = {
            "run": 0,
            "recirc": MAX_RECIRCULATION,
            "t_sup_cmd": self.sup_air_max,
            "t_sup_actual": float(np.mean(lp["ta0"])),
            "p_static": MIN_STATIC_PRESSURE_PA,
            "dampers": np.full(n_z, VAV_MIN_DAMPER, dtype=np.float64),
            "g_air": zeros,
            "f_act": zeros,
            "reheat_w": zeros,
            "t_ret": float(np.mean(lp["ta0"])),
            "tw_future_need": self.water_min,
        }

        for M in M_cands:
            L = 1 + M
            growth = math.sqrt(1.0 + 0.35 * M)
            m_coast_lo = np.clip(m_lo_base * growth, m_lo_base, 0.45)
            m_coast_hi = np.clip(m_hi_base * growth, m_hi_base, 0.45)
            t_floor = lp["lo"] + m_coast_lo
            t_ceil = lp["hi"] - m_coast_hi

            # Compute exact required post-ON target temperature per zone WITHOUT fake sensitivity floor!
            t_req = post0_state["ta"].copy()
            active_h = np.zeros(n_z, dtype=bool)
            active_c = np.zeros(n_z, dtype=bool)
            infeasible = False

            for j in range(n_z):
                dh_max = 0.0
                dc_max = 0.0
                for s in range(M):
                    sens_sj = float(diag_sens[s, j])
                    def_h = float(t_floor[j] - ta_off_base[s, j])
                    exc_c = float(ta_off_base[s, j] - t_ceil[j])
                    if def_h > 0.0:
                        if sens_sj <= 1e-4:
                            infeasible = True
                            break
                        dh_max = max(dh_max, def_h / sens_sj)
                    if exc_c > 0.0:
                        if sens_sj <= 1e-4:
                            infeasible = True
                            break
                        dc_max = max(dc_max, exc_c / sens_sj)
                if infeasible:
                    break
                if dh_max > 0.0 and dc_max > 0.0:
                    infeasible = True
                    break
                if dh_max > 0.0:
                    t_cand = float(post0_state["ta"][j]) + dh_max
                    if t_cand > float(t_ceil[j]):
                        infeasible = True
                        break
                    t_req[j] = t_cand
                    active_h[j] = True
                elif dc_max > 0.0:
                    t_cand = float(post0_state["ta"][j]) - dc_max
                    if t_cand < float(t_floor[j]):
                        infeasible = True
                        break
                    t_req[j] = t_cand
                    active_c[j] = True

            if infeasible or not (bool(active_h.any()) or bool(active_c.any())):
                if infeasible:
                    self.h1_infeasible_rejects += 1
                continue

            # Step 3: Build real executable ON pulse action under all physical constraints
            pulse_sol = self._solve_executable_pulse_on(
                lp, lp["ta0"], lp["tm0"], lp["te0"], float(water_temp_now),
                t_req, active_h, active_c, float(oat_seq[0]), float(oat_seq[1]),
                lp["q_int_now"], float(we_seq[0]), float(wh_seq[0]), is_cold_all_day,
            )

            # Step 4: Full-cycle verification rollout over all L = 1 + M steps!
            ev0 = self._sim_ahu_step(
                lp, lp["ta0"], lp["tm0"], lp["te0"], float(water_temp_now), pulse_sol,
                float(oat_seq[0]), float(oat_seq[1]), lp["q_int_now"], float(we_seq[0]), float(wh_seq[0]), is_cold_all_day,
            )
            ta_s, tm_s, te_s, tw_s = ev0["ta"], ev0["tm"], ev0["te"], ev0["tw"]
            sw_cost = ev0["step_cost"]
            sw_reg = ev0["regret"]

            # Verify both bounds on step 0 and every OFF step 1..M
            violated = bool(np.any(ta_s < lp["lo"] + 0.5 * m_lo_base) or np.any(ta_s > lp["hi"] - 0.5 * m_hi_base))
            for s in range(1, L):
                if violated:
                    break
                ev_off = self._sim_ahu_step(
                    lp, ta_s, tm_s, te_s, tw_s, off_sol_template,
                    float(oat_seq[s]), float(oat_seq[s + 1]), lp["q_int_roll"],
                    float(we_seq[s]), float(wh_seq[s]), is_cold_all_day,
                )
                ta_s, tm_s, te_s, tw_s = ev_off["ta"], ev_off["tm"], ev_off["te"], ev_off["tw"]
                sw_cost += ev_off["step_cost"]
                sw_reg += ev_off["regret"]
                if bool(np.any(ta_s < lp["lo"] + 0.5 * m_lo_base) or np.any(ta_s > lp["hi"] - 0.5 * m_hi_base)):
                    violated = True
                    break

            if violated or sw_reg > float(base_cum_reg[L]) + 1e-7:
                self.h1_infeasible_rejects += 1
                continue

            # Step 5: Equal-horizon comparison with asymmetric non-canceling terminal valuation
            sw_end = {"ta": ta_s, "tm": tm_s, "te": te_s, "tw": tw_s}
            delta_psi = self._asymmetric_terminal_delta(
                lp, sw_end, base_states[L], float(oat_seq[L]), float(we_seq[L - 1]), float(wh_seq[L - 1]),
                rem_occ - L, is_cold_all_day,
            )
            j_sw_L = sw_cost + delta_psi
            j_base_L = float(base_cum_cost[L])

            rel_gain = (j_base_L - j_sw_L) / max(j_base_L, 1e-9)
            if rel_gain > 0.015:
                gain_per_step = (j_base_L - j_sw_L) / float(L)
                if best_win is None or gain_per_step > best_win["gain_per_step"]:
                    best_win = {"M": M, "sol": pulse_sol, "gain_per_step": gain_per_step}

        if best_win is not None:
            self.coast_rem[a_idx] = int(best_win["M"])
            self.h1_cycles_selected += 1
            return best_win["sol"]

        # Strict fallback to exact V13 action!
        return v13_sol

    # =========================================================================
    # Task 18.2 — H2 Independent Implementation (Capacity-Constrained Reachability Preheat)
    # =========================================================================

    def _compute_mins_to_next_comfort_start(
        self,
        hour_f: float,
        day_i: int,
        comfort_end: bool,
        comfort_soon: bool,
        empty_holiday: bool,
        early_departed: bool,
    ) -> float | None:
        """General pre-comfort countdown (minutes) handling weekday, Sunday evening, midnight wrap & holidays."""
        if comfort_end or empty_holiday or early_departed:
            return None

        m_start = float(self.morning_start_hour)
        is_weekday_now = day_i < 5
        next_day_weekday = ((day_i + 1) % 7) < 5

        mins: float | None = None
        if is_weekday_now and hour_f < m_start:
            mins = (m_start - hour_f) * 60.0
        elif next_day_weekday:
            # Wrap across midnight (e.g., Sunday evening or weekday late night before next morning_start_hour)
            wrap_mins = (24.0 - hour_f + m_start) * 60.0
            if 0.0 < wrap_mins <= 360.0:
                mins = wrap_mins

        if mins is None or mins <= 0.0 or mins > 360.0:
            return None

        # Respect comfort_mode_soon within 60 min of morning_start (holiday / custom schedule guard)
        if self.comfort_soon_idx is not None and mins <= 60.0 and not comfort_soon:
            return None
        return mins

    def _rollout_building_free_drift(self, n_steps: int, oat_seq: np.ndarray) -> np.ndarray:
        """Full-building free-drift background trajectory (eco internal gains, zero HVAC)."""
        ta = self.t_air_est.copy()
        tm = self.t_mass_est.copy()
        te = self.te_est.copy()
        traj = np.empty((n_steps + 1, self.num_zones), dtype=np.float64)
        traj[0] = ta
        q_int_eco = self.zone_area * 2.0
        zeros = np.zeros(self.num_zones, dtype=np.float64)
        for s in range(n_steps):
            oat_s = float(oat_seq[min(s, len(oat_seq) - 1)])
            ta, tm, te = self._step_3state_implicit(ta, tm, te, oat_s, q_int_eco, zeros, ta, zeros)
            traj[s + 1] = ta
        return traj

    def _h2_rollout_ahu_batch_to_deadline(
        self,
        ctrl: dict[str, Any],
        n_rem: int,
        specs: list[tuple[int, float, bool]],
        ta_bg_traj: np.ndarray,
        oat_seq: np.ndarray,
        goal_lo_all: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rollout of B=(wait_steps, tw_init, prewarm_during_wait) specs ALL the way to deadline.

        - NO early break: runs every step s = 0..n_rem-1 to exact comfort start.
        - Uses START-OF-STEP Tw(s) for hydraulic coil capacity.
        - Includes tempering protection for non-cold zones whenever AHU is ON (matching real VAV physics).
        - Updates Tw(s+1) via exact boiler.py:165-179 tank balance.
        """
        zi = ctrl["zone_indices"]
        n_z = len(zi)
        b_cnt = len(specs)
        ta = np.repeat(self.t_air_est[zi][None, :], b_cnt, axis=0)
        tm = np.repeat(self.t_mass_est[zi][None, :], b_cnt, axis=0)
        te = np.repeat(self.te_est[zi][None, :], b_cnt, axis=0)
        wait_arr = np.asarray([s[0] for s in specs], dtype=np.int32)
        tw = np.asarray([float(np.clip(s[1], self.water_min, self.water_max)) for s in specs], dtype=np.float64)
        pre_arr = np.asarray([bool(s[2]) for s in specs], dtype=bool)

        g_m_eff_all, gamma_m_all, k_base_all = self._implicit_coeffs()
        _, c_e_te_all, c_e_oat_all, alpha_e_all, beta_e_all, gamma_eo_all, has_ext_all = self._ext_coeffs()
        ca_dt = (self.c_air[zi] / DT_SEC)[None, :]
        g_m_z = g_m_eff_all[zi][None, :]
        gamma_z = gamma_m_all[zi][None, :]
        one_m_g = 1.0 - gamma_z
        k_base_z = k_base_all[zi][None, :]
        inv_kb = 1.0 / k_base_z
        c_e_te_z = c_e_te_all[zi][None, :]
        c_e_oat_z = c_e_oat_all[zi][None, :]
        alpha_z = alpha_e_all[zi][None, :]
        beta_z = beta_e_all[zi][None, :]
        gamma_eo_z = gamma_eo_all[zi][None, :]
        has_ext_z = has_ext_all[zi][None, :]
        adj_sub_t = ctrl["adj_sub"].T
        cross_mask = np.ones(self.num_zones, dtype=bool)
        cross_mask[zi] = False
        has_cross = bool(cross_mask.any())
        adj_cross = self.adj_g[zi][:, cross_mask] if has_cross else None
        q_int_eco = (self.zone_area[zi] * 2.0 + self.q_bias[zi])[None, :]
        goal_z = goal_lo_all[zi][None, :]
        inv_nz = 1.0 / max(1, n_z)
        inv_vav = 1.0 / VAV_MAX_FLOW
        p_cap_sprint = min(self._p_max_eff, 1200.0)
        min_wait = int(wait_arr.min())

        for s in range(n_rem):
            oat_s = float(oat_seq[min(s, len(oat_seq) - 1)])
            q_cross = (adj_cross @ ta_bg_traj[s][cross_mask])[None, :] if has_cross else 0.0
            n_vec = ca_dt * ta + g_m_z * tm + c_e_te_z * te + c_e_oat_z * oat_s + (ta @ adj_sub_t) + q_cross + q_int_eco
            ta_free = n_vec * inv_kb

            tw_eff_s = np.full(b_cnt, self.water_max, dtype=np.float64) if self.is_ashp else tw
            q_draw_s = np.zeros(b_cnt, dtype=np.float64)

            if s < min_wait:
                ta_next = ta_free
            else:
                cold_mask = ta_free < goal_z
                run_row = (s >= wait_arr) & cold_mask.any(axis=1)
                if not bool(run_row.any()):
                    ta_next = ta_free
                else:
                    t_ret_0 = ta.sum(axis=1) * inv_nz
                    t_mix_0 = MAX_RECIRCULATION * t_ret_0 + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_0 = np.minimum(t_mix_0, self.sup_air_max)[:, None]
                    q_hyd_0 = 0.90 * HYDRAULIC_CAP_COEFF * np.maximum(0.0, tw_eff_s[:, None] - t_sup_0)
                    q_def = np.where(cold_mask, np.maximum(0.0, k_base_z * (goal_z - ta_free)), 0.0)
                    g_need = q_def / np.maximum(0.5, VAV_MAX_DISCHARGE_K - goal_z)
                    g_hyd_lim = np.maximum(60.0, q_hyd_0 / np.maximum(1.5, VAV_MAX_DISCHARGE_K - t_sup_0))
                    f_req = np.where(cold_mask, np.minimum(g_need, g_hyd_lim) * (1.0 / AIR_RHO_CP), 0.0)
                    f_peak = f_req.max(axis=1)
                    p_st = np.clip(MAX_STATIC_PRESSURE_PA * (f_peak * inv_vav) ** 2, self._p_min_eff, p_cap_sprint)[:, None]
                    f_max_p = VAV_MAX_FLOW * np.sqrt(p_st / MAX_STATIC_PRESSURE_PA)
                    dampers = np.clip(f_req / np.maximum(f_max_p, 1e-4), VAV_MIN_DAMPER, 1.0)
                    f_unr = dampers * f_max_p
                    f_act = f_unr * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(f_unr.sum(axis=1, keepdims=True), 1e-6))
                    f_sum = f_act.sum(axis=1)
                    g_air = AIR_RHO_CP * f_act
                    t_ret_f = np.where(f_sum > 1e-6, (f_act * ta).sum(axis=1) / np.maximum(f_sum, 1e-6), t_ret_0)
                    t_mix_f = MAX_RECIRCULATION * t_ret_f + (1.0 - MAX_RECIRCULATION) * oat_s
                    t_sup_f = np.minimum(t_mix_f, self.sup_air_max)[:, None]
                    q_hyd_f = 0.90 * HYDRAULIC_CAP_COEFF * np.maximum(0.0, tw_eff_s[:, None] - t_sup_f)
                    q_air_cap = g_air * np.maximum(0.0, VAV_MAX_DISCHARGE_K - t_sup_f)
                    # Heat cold zones AND temper non-cold zones that would dip below goal_z under d_min!
                    q_rh_need = np.maximum(0.0, (k_base_z + g_air) * goal_z - n_vec - g_air * t_sup_f)
                    q_rh = np.clip(q_rh_need, 0.0, np.minimum(q_air_cap, q_hyd_f))
                    ta_act = (n_vec + q_rh + g_air * t_sup_f) / (k_base_z + g_air)
                    ta_next = np.where(run_row[:, None], ta_act, ta_free)
                    q_draw_s = np.where(run_row, q_rh.sum(axis=1), 0.0)

            tm = one_m_g * tm + gamma_z * ta_next
            te = np.where(has_ext_z, alpha_z * ta_next + beta_z * te + gamma_eo_z * oat_s, ta_next)
            ta = ta_next

            # Exact boiler.py:165-179 tank energy balance AFTER step s!
            if self.is_ashp:
                tw[:] = self.water_max
            else:
                fire = (s >= wait_arr) | pre_arr
                tw_sp_s = np.where(fire, self.water_max, self.water_min)
                loss = BOILER_TANK_UA_W_PER_K * np.maximum(0.0, tw - oat_s)
                needed = BOILER_TANK_CAP_J_PER_K * (tw_sp_s - tw) / DT_SEC + q_draw_s + loss
                max_rate = np.maximum(q_draw_s, 0.0) + loss + BOILER_TANK_CAP_J_PER_K * BOILER_HEAT_RATE_K_PER_STEP / DT_SEC
                burn = np.minimum(np.maximum(needed, 0.0), max_rate)
                tw = np.clip(tw + (burn - q_draw_s - loss) * DT_SEC / BOILER_TANK_CAP_J_PER_K, self.water_min, self.water_max)

        deficit = np.maximum(0.0, goal_z - ta)
        ok_all = np.all(deficit <= 1e-3, axis=1)
        return ta, deficit, ok_all

    def _h2_rollout_ahu_to_deadline(
        self,
        ctrl: dict[str, Any],
        n_rem: int,
        wait_steps: int,
        tw_init: float,
        prewarm_during_wait: bool,
        ta_bg_traj: np.ndarray,
        oat_seq: np.ndarray,
        goal_lo_all: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        ta_b, def_b, ok_b = self._h2_rollout_ahu_batch_to_deadline(
            ctrl, n_rem, [(wait_steps, tw_init, prewarm_during_wait)], ta_bg_traj, oat_seq, goal_lo_all
        )
        return ta_b[0], def_b[0], bool(ok_b[0])

    def _compute_step_context(
        self,
        obs: np.ndarray,
        oat_k: float,
        water_temp_now: float,
        hour_f: float,
        day_i: int,
        comfort_now: bool,
        comfort_soon: bool,
        has_people: bool,
        w_elec: float,
        w_heat: float,
    ) -> dict[str, Any]:
        base_ctx = super()._compute_step_context(
            obs=obs,
            oat_k=oat_k,
            water_temp_now=water_temp_now,
            hour_f=hour_f,
            day_i=day_i,
            comfort_now=comfort_now,
            comfort_soon=comfort_soon,
            has_people=has_people,
            w_elec=w_elec,
            w_heat=w_heat,
        )
        if not self.she_h2:
            return base_ctx

        comfort_end = bool(base_ctx.get("comfort_end", False))
        is_weekday_now = day_i < 5
        in_work_now = is_weekday_now and (self.morning_start_hour <= hour_f < self.evening_start_hour)
        empty_holiday = bool((base_ctx["mode"] == "IDLE") and in_work_now and (not has_people))
        early_departed = bool(in_work_now and self.workday_seen_occ and (not has_people) and (hour_f >= 13.0))

        mins_to_start = self._compute_mins_to_next_comfort_start(
            hour_f=hour_f,
            day_i=day_i,
            comfort_end=comfort_end,
            comfort_soon=comfort_soon,
            empty_holiday=empty_holiday,
            early_departed=early_departed,
        )
        if mins_to_start is None:
            return base_ctx

        c_lo_def, c_hi_def = self.comfort_window
        c_lo_arr, c_hi_arr = self._read_custom_zone_bands(obs, c_lo_def, c_hi_def, True)
        # Check capacity reachability against true comfort floor c_lo (+ tiny 0.08 K guard)
        reach_target = c_lo_arr + np.clip(self.err_ema, 0.05, 0.15)
        n_rem = max(1, int(math.ceil(mins_to_start / 5.0)))

        # Fast physical lower bound: if no zone is > 3 K below c_lo and > 60 min remain,
        # capacity saturation cannot bind yet -> delegate directly to V13 in 0.05 ms!
        max_cold_now = float(np.max(np.maximum(0.0, c_lo_arr - self.t_air_est)))
        if max_cold_now < 2.0 or (n_rem > 12 and max_cold_now < 5.0):
            return base_ctx

        oat_seq = self._forecast_oat_seq(oat_k, n_rem + 24, max_delta=8.0)
        ta_bg_traj = self._rollout_building_free_drift(n_rem, oat_seq)
        heat_need_at_deadline = ta_bg_traj[n_rem] < reach_target
        if not bool(heat_need_at_deadline.any()):
            return base_ctx

        # Evaluate ONLY AHUs with substantial heating deficit via 1 vectorized batch rollout (3 specs):
        #   spec 0: wait=1, tw=water_temp_now, prewarm=False (can we wait WITHOUT even prewarming boiler?)
        #   spec 1: wait=1, tw=water_temp_now, prewarm=True  (can we wait if boiler prewarms?)
        #   spec 2: wait=0, tw=water_temp_now, prewarm=True  (what if we start sprint NOW?)
        #   spec 3 (boiler JIT lookahead): wait=max(1, n_blr+1), tw=water_temp_now, prewarm=False
        #          -> if waiting (n_blr+1) steps without boiler prewarm fails, boiler must start prewarming NOW!
        ahu_modes = list(base_ctx.get("ahu_modes", ["PRE_WAIT"] * self.num_ahus))
        eco_lo = float(self.eco_window[0])
        pre_t_lo = np.asarray(base_ctx["target_lo"], dtype=np.float64).copy()
        pre_band_lo = np.asarray(base_ctx["band_lo"], dtype=np.float64).copy()
        pre_t_hi = np.asarray(base_ctx["target_hi"], dtype=np.float64).copy()
        pre_band_hi = np.asarray(base_ctx["band_hi"], dtype=np.float64).copy()
        occ_w_pre = np.asarray(base_ctx["occ_weight"], dtype=np.float64).copy()
        ow_base = 0.6 / max(1, self.num_zones)
        n_blr = 0 if self.is_ashp else int(math.ceil(max(0.0, self.water_max - water_temp_now) / BOILER_HEAT_RATE_K_PER_STEP))
        need_blr_h2 = False
        any_h2_override = False

        for ctrl in self.ahu_controllers:
            ai = ctrl["ahu_idx"]
            zi = ctrl["zone_indices"]
            if len(zi) == 0 or not bool(heat_need_at_deadline[zi].any()):
                continue
            # Skip AHUs with mild deficit (< 3 K) when plenty of time (> 45 min) remains
            if n_rem > 9 and float(np.max(np.maximum(0.0, c_lo_arr[zi] - self.t_air_est[zi]))) < 3.0:
                continue

            w_blr_check = min(n_rem, max(1, n_blr + 1))
            specs = [
                (1, water_temp_now, False),
                (1, water_temp_now, True),
                (0, water_temp_now, True),
                (w_blr_check, water_temp_now, False),
            ]
            _, defs, oks = self._h2_rollout_ahu_batch_to_deadline(
                ctrl, n_rem, specs, ta_bg_traj, oat_seq, reach_target
            )
            ok_wait_no_pre = bool(oks[0])
            ok_wait_pre = bool(oks[1])
            ok_now = bool(oks[2])
            ok_blr_delay = bool(oks[3])
            def_wait = defs[1]
            def_now = defs[2]

            # Boiler JIT prewarm ONLY if delaying prewarm by (n_blr+1) steps actually fails reachability!
            if (not ok_blr_delay) and (not ok_wait_no_pre or n_blr > 0):
                # Also verify current tank isn't already enough when waiting 1 step without prewarm
                if (not ok_wait_no_pre) or (not ok_blr_delay and float(np.max(defs[3])) > 0.25):
                    need_blr_h2 = True

            # Capacity-constrained override: ONLY override V13 to full-capacity PRE_SPRINT when
            # waiting 1 step genuinely leaves a material deficit (> 0.15 K below reach_target at 06:00)
            # AND starting now actually improves reachability!
            if (not ok_wait_pre) and float(np.max(def_wait)) > 0.15 and (ok_now or float(np.sum(def_now)) < float(np.sum(def_wait)) - 1e-4):
                ahu_modes[ai] = "PRE_ACTIVE"
                any_h2_override = True
                self.h2_pre_active_steps += 1
                if not ok_now:
                    self.h2_infeasible_start_steps += 1
                b_mask = def_wait > 0.05
                pre_t_lo[zi] = np.where(b_mask, reach_target[zi], eco_lo)
                pre_band_lo[zi] = np.where(b_mask, c_lo_arr[zi], eco_lo)
                pre_t_hi[zi] = c_hi_arr[zi]
                pre_band_hi[zi] = c_hi_arr[zi]
                occ_w_pre[zi] = np.where(b_mask, ow_base * 6.0, 0.0)
            else:
                # Unconstrained morning: keep V13's own economic preheat decision untouched!
                self.h2_pre_wait_steps += 1

        if not any_h2_override:
            if need_blr_h2 and not bool(base_ctx.get("need_boiler_prewarm", False)):
                updated = dict(base_ctx)
                updated["need_boiler_prewarm"] = True
                updated["prewarm_water_sp"] = self.water_max
                return updated
            return base_ctx

        we_pre, wh_pre = self._future_tariff_seq(hour_f, day_i, oat_seq[:2])
        day_occ_steps = max(1, int(round((self.evening_start_hour - self.morning_start_hour) * 12.0)))
        need_blr_final = bool(base_ctx.get("need_boiler_prewarm", False)) or need_blr_h2
        return {
            "mode": "PRE_ACTIVE",
            "ahu_modes": ahu_modes,
            "comfort_end": False,
            "band_lo": pre_band_lo,
            "band_hi": pre_band_hi,
            "occ_weight": occ_w_pre,
            "target_lo": pre_t_lo,
            "target_hi": pre_t_hi,
            "need_boiler_prewarm": need_blr_final,
            "prewarm_water_sp": self.water_max if need_blr_final else self.water_min,
            "rem_occ_steps": n_rem,
            "rem_day_heat_steps": n_rem + day_occ_steps,
            "horizon_steps": 2,
            "oat_k": oat_k,
            "hour_f": hour_f,
            "day_i": day_i,
            "w_elec": w_elec,
            "w_heat": w_heat,
            "oat_day_max": float(base_ctx.get("oat_day_max", oat_k + 6.0)),
            "is_cold_all_day": bool(base_ctx.get("is_cold_all_day", True)),
            "oat_seq": oat_seq[:2],
            "we_seq": we_pre,
            "wh_seq": wh_pre,
            "low_p_cap": None,
        }


def make_v22_policy(
    building_meta_data: Mapping[str, Any],
    action_spec: Any,
    v22_config: Mapping[str, Any] | None = None,
) -> V22SHEMPCPolicy:
    return V22SHEMPCPolicy(building_meta_data, action_spec, v22_config=v22_config)
