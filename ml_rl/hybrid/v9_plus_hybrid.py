"""Hybrid Physics (frozen v_9_plus) + Clean Causal OAT Forecaster + Bounded Contextual Residual RL.

Design invariants:
- Never modifies frozen `submissions/physics/adaptive_empc/v_9_plus.py` byte-for-byte.
- Exact zero-residual identity: when `oat_alpha == 0.0` and `res_W == 0`, every action output is
  bit-for-bit identical to frozen `v_9_plus` (`max_abs_diff = 0.0`).
- Exact internal history synchronization: all bounded residuals modulate high-level economic &
  setpoint decisions inside `v_9_plus` BEFORE actuator solve, keeping `v_9_plus`'s 3R3C Kalman
  observer, RLS ID, `hist_km1`, `prev_ahu_on`, `last_water_sp_cmd`, and `prev_zone_f_act`
  100% synchronized with executed actions.
- Strictly comfort-band-safe margin clamps: COMFORT `target_lo >= band_lo + 0.005` and
  `target_hi <= band_hi - 0.005` so bounded residuals cannot cause runaway comfort violations.
- 100% scale-free across arbitrary K AHUs and V zones; strictly causal; zero building/weather IDs.
- Pure stdlib + NumPy at inference (zero PyTorch).
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from submissions.registry import load_policy_module

OAT_HORIZONS: tuple[int, ...] = (3, 6, 12, 24, 48, 72, 144)  # 15m, 30m, 1h, 2h, 4h, 6h, 12h
OAT_FEATURE_DIM = 16

# 8 bounded, scale-free physical residual levers (all exact 0.0 at identity)
RESIDUAL_NAMES: tuple[str, ...] = (
    "u_lo_margin",     # [-0.15, +0.15] K shift on COMFORT target_lo (clamped >= band_lo + 0.005)
    "u_hi_margin",     # [-0.25, +0.15] K shift on COMFORT target_hi (clamped <= band_hi - 0.005)
    "u_ow_log_scale",  # [-0.45, +0.45] log multiplier on COMFORT occ_weight (Comfort vs Energy/Carbon Pareto)
    "u_bank_scale",    # [-0.60, +1.00] relative shift on terminal thermal-banking valuation
    "u_sw_hurdle",     # [-4e-5, +5e-4] additive hurdle on AHU ON vs OFF rollout cost (fut[1:])
    "u_pre_ow_log",    # [-0.60, +0.60] log multiplier on PRE_ACTIVE occ_weight (morning preheat/precool)
    "u_pre_t_shift",   # [-0.30, +0.30] K shift on PRE_ACTIVE target_lo / -target_hi
    "u_boiler_bias",   # [-0.50, +0.50] relative shift on boiler rem_day_heat_steps (tank charge/drain)
)
RESIDUAL_LO = np.array([-0.15, -0.25, -0.45, -0.60, -4e-5, -0.60, -0.30, -0.50], dtype=np.float64)
RESIDUAL_HI = np.array([+0.15, +0.15, +0.45, +1.00, +5e-4, +0.60, +0.30, +0.50], dtype=np.float64)

# 14 strictly causal, scale-free context features for residual policy
CONTEXT_FEATURE_NAMES: tuple[str, ...] = (
    "bias_one",          # 1.0
    "oat_cold_regime",   # clip((band_lo - oat_k) / 15.0, 0, 2)
    "oat_hot_regime",    # clip((oat_k - band_hi) / 15.0, 0, 2)
    "oat_mild_regime",   # 1 if band_lo - 4 <= oat_k <= band_hi + 4 else 0
    "oat_pred_3h_delta", # clip(oat_pred_3h - oat_k, -8, 8) / 5.0
    "is_peak_12_19",     # 1.0 during weekday 12:00-19:00 (20c elec + high carbon)
    "is_prepeak_8_12",   # ramp 0..1 from 08:00 to 12:00 on weekday
    "is_early_morn_6_9", # 1.0 during weekday 06:00-09:00
    "is_late_eod_17_19", # 1.0 during weekday 17:00-19:00
    "is_pre_morning",    # 1.0 during PRE_* window
    "mean_zone_err",     # clip((mean(t_air) - band_mid) / 3.0, -2, 2)
    "slab_air_diff",     # clip((mean(t_mass) - mean(t_air)) / 3.0, -2, 2)
    "occ_frac",          # clip(occ_per_zone_est / 1.5, 0, 1.5)
    "is_cold_all_day",   # 1.0 if is_cold_all_day else 0.0
)
CONTEXT_DIM = len(CONTEXT_FEATURE_NAMES)  # 14
N_RESIDUALS = len(RESIDUAL_NAMES)         # 8

# Structured 20-parameter compact basis (subset of (residual, context) pairs) for sample-efficient
# zero-overfit closed-loop RL on CPU. Every pair maps directly into res_W[r_idx, c_idx].
STRUCTURED_PARAM_SPEC: tuple[tuple[str, str], ...] = (
    # Heating comfort margin (global, cold severity, early morning, EOD)
    ("u_lo_margin", "bias_one"),
    ("u_lo_margin", "oat_cold_regime"),
    ("u_lo_margin", "is_early_morn_6_9"),
    ("u_lo_margin", "is_late_eod_17_19"),
    # Cooling comfort margin (global, hot severity, pre-peak 8-12, peak 12-19)
    ("u_hi_margin", "bias_one"),
    ("u_hi_margin", "oat_hot_regime"),
    ("u_hi_margin", "is_prepeak_8_12"),
    ("u_hi_margin", "is_peak_12_19"),
    # Comfort vs Energy/Carbon Pareto slope (global, cold, hot, peak)
    ("u_ow_log_scale", "bias_one"),
    ("u_ow_log_scale", "oat_cold_regime"),
    ("u_ow_log_scale", "oat_hot_regime"),
    ("u_ow_log_scale", "is_peak_12_19"),
    # Terminal thermal banking valuation (global, cold, hot)
    ("u_bank_scale", "bias_one"),
    ("u_bank_scale", "oat_cold_regime"),
    ("u_bank_scale", "oat_hot_regime"),
    # AHU ON/OFF switching hurdle (global, mild/part-load)
    ("u_sw_hurdle", "bias_one"),
    ("u_sw_hurdle", "oat_mild_regime"),
    # Pre-morning wake-up & target (cold/shoulder)
    ("u_pre_ow_log", "bias_one"),
    ("u_pre_t_shift", "bias_one"),
    # Boiler EOD charge/drain reserve
    ("u_boiler_bias", "bias_one"),
)


def default_zero_hybrid_weights() -> dict[str, Any]:
    """Return exact zero-residual configuration (bit-for-bit identical to frozen v_9_plus)."""
    return {
        "schema_version": 1,
        "oat_alpha": 0.0,
        "oat_W": np.zeros((OAT_FEATURE_DIM + 1, len(OAT_HORIZONS)), dtype=np.float64).tolist(),
        "res_W": np.zeros((N_RESIDUALS, CONTEXT_DIM), dtype=np.float64).tolist(),
        "res_active": False,
    }


def theta_to_hybrid_weights(
    theta: np.ndarray,
    *,
    oat_W: list[list[float]],
    oat_alpha: float,
) -> dict[str, Any]:
    """Map compact 20-dim RL parameter vector theta -> canonical hybrid_weights dict."""
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    if th.shape[0] != len(STRUCTURED_PARAM_SPEC):
        raise ValueError(f"Expected theta len {len(STRUCTURED_PARAM_SPEC)}, got {th.shape[0]}")
    R = np.zeros((N_RESIDUALS, CONTEXT_DIM), dtype=np.float64)
    for k, (r_name, c_name) in enumerate(STRUCTURED_PARAM_SPEC):
        R[RESIDUAL_NAMES.index(r_name), CONTEXT_FEATURE_NAMES.index(c_name)] = float(th[k])
    return {
        "schema_version": 1,
        "oat_alpha": float(np.clip(oat_alpha, 0.0, 1.0)),
        "oat_W": oat_W,
        "res_W": R.tolist(),
        "res_active": bool(np.any(np.abs(R) > 1e-12)),
    }


def hybrid_weights_sha256(weights: Mapping[str, Any]) -> str:
    blob = json.dumps(weights, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _map_bounded_residual(raw: np.ndarray) -> np.ndarray:
    """Smoothly map unbounded raw -> [RESIDUAL_LO, RESIDUAL_HI] with f(0) == 0 exact."""
    t = np.tanh(raw)
    return np.where(t >= 0.0, t * RESIDUAL_HI, -t * RESIDUAL_LO)


def _extract_oat_features_seq(
    oat_k: np.ndarray, hod_sin: np.ndarray, hod_cos: np.ndarray
) -> np.ndarray:
    T = len(oat_k)
    feats = np.zeros((T, OAT_FEATURE_DIM), dtype=np.float64)
    ema_fast = oat_k[0]
    ema_slow = oat_k[0]
    a_fast = 2.0 / 13.0
    a_slow = 2.0 / 73.0
    for t in range(T):
        o = oat_k[t]
        if t > 0:
            ema_fast = (1.0 - a_fast) * ema_fast + a_fast * o
            ema_slow = (1.0 - a_slow) * ema_slow + a_slow * o
        d15 = o - oat_k[max(0, t - 3)]
        d30 = o - oat_k[max(0, t - 6)]
        d1h = o - oat_k[max(0, t - 12)]
        d3h = o - oat_k[max(0, t - 36)]
        d6h = o - oat_k[max(0, t - 72)]
        w24 = oat_k[max(0, t - 287) : t + 1]
        m24 = float(np.mean(w24))
        s24 = float(np.std(w24))
        has24 = 1.0 if t >= 288 else 0.0
        lag1h = (oat_k[t - 288 + 12] - oat_k[t - 288]) if t >= 288 else 0.0
        lag3h = (oat_k[t - 288 + 36] - oat_k[t - 288]) if t >= 288 else 0.0
        lag6h = (oat_k[t - 288 + 72] - oat_k[t - 288]) if t >= 288 else 0.0
        hs, hc = hod_sin[t], hod_cos[t]
        hs2 = 2.0 * hs * hc
        feats[t] = [
            (o - 293.15) / 20.0,
            d15 / 5.0,
            d30 / 5.0,
            d1h / 5.0,
            d3h / 10.0,
            d6h / 10.0,
            (o - ema_fast) / 5.0,
            (o - ema_slow) / 10.0,
            (o - m24) / 10.0,
            s24 / 10.0,
            has24 * lag1h / 5.0,
            has24 * lag3h / 10.0,
            has24 * lag6h / 10.0,
            hs,
            hc,
            hs2,
        ]
    return feats


def train_clean_oat_forecaster(
    dataset_dir: Path | None = None,
    *,
    exclude_buildings: tuple[str, ...] = (),
    ridge_lambda: float = 50.0,
) -> dict[str, Any]:
    """Fit a zero-leakage causal multi-horizon OAT Ridge forecaster strictly on training_set."""
    from ml_rl.data.dataset import OfflineTrajectoryDataset

    ds_path = dataset_dir or Path("results/ml_rl_datasets/train_bc_v9_7d")
    ds = OfflineTrajectoryDataset(ds_path, verify_sha256=False)
    excl = set(exclude_buildings)

    X_list, Y_list = [], []
    used_episodes = []
    max_h = max(OAT_HORIZONS)

    for i in range(len(ds)):
        rec = ds.episode_records[i]
        if rec["split"] != "training_set":
            raise ValueError(f"Leakage guard: non-training_set episode {rec['episode_id']}!")
        if rec["building"] in excl:
            continue
        ep = ds.get_episode(i)
        gf = ep.global_features[:-1]
        oat_k = gf[:, 0].astype(np.float64) * 20.0 + 293.15
        hs = gf[:, 10].astype(np.float64)
        hc = gf[:, 11].astype(np.float64)
        F = _extract_oat_features_seq(oat_k, hs, hc)
        valid_T = len(oat_k) - max_h
        Y = np.column_stack([oat_k[h : h + valid_T] - oat_k[:valid_T] for h in OAT_HORIZONS])
        X_list.append(F[:valid_T])
        Y_list.append(Y)
        used_episodes.append(f"{rec['building']}/{rec['weather']}")

    X = np.vstack(X_list)
    Y = np.vstack(Y_list)
    Xb = np.hstack([X, np.ones((len(X), 1), dtype=np.float64)])
    reg = ridge_lambda * np.eye(Xb.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
    return {
        "oat_W": W.tolist(),
        "horizons": list(OAT_HORIZONS),
        "ridge_lambda": float(ridge_lambda),
        "n_samples": int(len(X)),
        "used_episodes": used_episodes,
    }


_V9_PLUS_MOD: Any = None


def _get_v9_plus_module() -> Any:
    global _V9_PLUS_MOD
    if _V9_PLUS_MOD is None:
        _V9_PLUS_MOD = load_policy_module("v_9_plus")
    return _V9_PLUS_MOD


class HybridV9PlusResidualPolicy:
    """Frozen v_9_plus base augmented with Clean Causal OAT + Bounded Contextual Residual RL."""

    name = "hybrid_v9_plus_res_v1"

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        hybrid_weights: Mapping[str, Any] | None = None,
    ) -> None:
        v9m = _get_v9_plus_module()
        self._v9m = v9m
        self.base = v9m.TransferPolicy(building_meta_data, action_spec)

        w = dict(default_zero_hybrid_weights() if hybrid_weights is None else hybrid_weights)
        self.oat_alpha = float(np.clip(float(w.get("oat_alpha", 0.0)), 0.0, 1.0))
        self.oat_W = np.asarray(w["oat_W"], dtype=np.float64)
        self.res_W = np.asarray(w["res_W"], dtype=np.float64)
        self.res_active = bool(w.get("res_active", False)) or bool(np.any(np.abs(self.res_W) > 1e-12))

        self._oat_ema_fast: float | None = None
        self._oat_ema_slow: float | None = None
        self._cur_hod_sin: float = 0.0
        self._cur_hod_cos: float = 1.0
        self._cur_u = np.zeros(N_RESIDUALS, dtype=np.float64)
        self._oat_knots = np.array([0.0] + [float(h) for h in OAT_HORIZONS], dtype=np.float64)

        if self.oat_alpha > 0.0 or self.res_active:
            self._install_hooks()

    def _compute_oat_features_now(self, oat_now: float) -> np.ndarray:
        hist = self.base.oat_hist_24h
        n = len(hist)
        arr = np.asarray(hist, dtype=np.float64) if n > 0 else np.array([oat_now], dtype=np.float64)
        ef = oat_now if self._oat_ema_fast is None else self._oat_ema_fast
        es = oat_now if self._oat_ema_slow is None else self._oat_ema_slow
        d15 = oat_now - float(arr[max(0, n - 4)])
        d30 = oat_now - float(arr[max(0, n - 7)])
        d1h = oat_now - float(arr[max(0, n - 13)])
        d3h = oat_now - float(arr[max(0, n - 37)])
        d6h = oat_now - float(arr[max(0, n - 73)])
        m24 = float(np.mean(arr))
        s24 = float(np.std(arr))
        has24 = 1.0 if n >= 288 else 0.0
        lag1h = (float(arr[12]) - float(arr[0])) if n >= 288 else 0.0
        lag3h = (float(arr[36]) - float(arr[0])) if n >= 288 else 0.0
        lag6h = (float(arr[72]) - float(arr[0])) if n >= 288 else 0.0
        hs = self._cur_hod_sin
        hc = self._cur_hod_cos
        hs2 = 2.0 * hs * hc
        return np.array(
            [
                (oat_now - 293.15) / 20.0,
                d15 / 5.0,
                d30 / 5.0,
                d1h / 5.0,
                d3h / 10.0,
                d6h / 10.0,
                (oat_now - ef) / 5.0,
                (oat_now - es) / 10.0,
                (oat_now - m24) / 10.0,
                s24 / 10.0,
                has24 * lag1h / 5.0,
                has24 * lag3h / 10.0,
                has24 * lag6h / 10.0,
                hs,
                hc,
                hs2,
                1.0,
            ],
            dtype=np.float64,
        )

    def _predict_clean_oat_deltas(self, oat_now: float) -> np.ndarray:
        x = self._compute_oat_features_now(oat_now)
        return x @ self.oat_W

    def _compute_context_features(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        mode: str,
        is_cold_all_day: bool,
    ) -> np.ndarray:
        c_lo, c_hi = self.base.comfort_window
        c_mid = 0.5 * (c_lo + c_hi)
        oat_cold = float(np.clip((c_lo - oat_k) / 15.0, 0.0, 2.0))
        oat_hot = float(np.clip((oat_k - c_hi) / 15.0, 0.0, 2.0))
        oat_mild = 1.0 if (c_lo - 4.0 <= oat_k <= c_hi + 4.0) else 0.0

        if np.any(self.oat_W != 0.0):
            deltas = self._predict_clean_oat_deltas(oat_k)
            d3h = 0.5 * (float(deltas[3]) + float(deltas[4]))
        else:
            d3h = float(self.base.d_oat_ema * 3.6)
        oat_pred_3h = float(np.clip(d3h, -8.0, 8.0)) / 5.0

        is_wd = day_i < 5
        is_peak = 1.0 if (is_wd and 12.0 <= hour_f < 19.0) else 0.0
        is_prepeak = float(np.clip((hour_f - 8.0) / 4.0, 0.0, 1.0)) if (is_wd and 8.0 <= hour_f < 12.0) else 0.0
        is_early = 1.0 if (is_wd and 6.0 <= hour_f < 9.0) else 0.0
        is_eod = 1.0 if (is_wd and 17.0 <= hour_f < 19.0) else 0.0
        is_pre = 1.0 if mode.startswith("PRE") else 0.0

        ta_m = float(np.mean(self.base.t_air_est)) if self.base.num_zones > 0 else c_mid
        tm_m = float(np.mean(self.base.t_mass_est)) if self.base.num_zones > 0 else c_mid
        mean_err = float(np.clip((ta_m - c_mid) / 3.0, -2.0, 2.0))
        slab_diff = float(np.clip((tm_m - ta_m) / 3.0, -2.0, 2.0))
        occ_f = float(np.clip(self.base.occ_per_zone_est / 1.5, 0.0, 1.5))
        cold_day = 1.0 if is_cold_all_day else 0.0

        return np.array(
            [
                1.0,
                oat_cold,
                oat_hot,
                oat_mild,
                oat_pred_3h,
                is_peak,
                is_prepeak,
                is_early,
                is_eod,
                is_pre,
                mean_err,
                slab_diff,
                occ_f,
                cold_day,
            ],
            dtype=np.float64,
        )

    def _install_hooks(self) -> None:
        base = self.base
        orig_forecast = base._forecast_oat_seq
        orig_ctx = base._compute_step_context
        orig_roll = base._rollout_future_closed_loop
        orig_hws = base._solve_hot_water_system
        hybrid = self

        # 1. Clean Causal OAT Forecaster blend (exact v_9_plus when oat_alpha == 0)
        if hybrid.oat_alpha > 0.0:
            def _hybrid_forecast_oat_seq(oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
                base_seq = orig_forecast(oat_now, n_steps, max_delta=max_delta)
                if n_steps <= 0:
                    return base_seq
                deltas = hybrid._predict_clean_oat_deltas(oat_now)
                y_knots = np.concatenate([[0.0], deltas])
                ks = np.arange(1, n_steps + 1, dtype=np.float64)
                ml_delta = np.interp(ks, hybrid._oat_knots, y_knots)
                ml_seq = oat_now + np.clip(ml_delta, -max_delta, max_delta)
                a = hybrid.oat_alpha
                return (1.0 - a) * base_seq + a * ml_seq

            base._forecast_oat_seq = _hybrid_forecast_oat_seq

        if not hybrid.res_active:
            return

        # 2. Contextual Residual modulation on _compute_step_context (strictly inside comfort band!)
        def _hybrid_ctx(*args, **kwargs):
            ctx = orig_ctx(*args, **kwargs)
            mode = str(ctx.get("mode", "IDLE"))
            oat_k = float(ctx.get("oat_k", base.prev_oat))
            hour_f = float(ctx.get("hour_f", 12.0))
            day_i = int(ctx.get("day_i", 0))
            is_cold_all_day = bool(ctx.get("is_cold_all_day", False))

            phi = hybrid._compute_context_features(oat_k, hour_f, day_i, mode, is_cold_all_day)
            u = _map_bounded_residual(hybrid.res_W @ phi)
            hybrid._cur_u = u

            if mode == "COMFORT":
                u_lo = float(u[0])
                u_hi = float(u[1])
                u_ow = float(u[2])
                if abs(u_lo) > 1e-9 or abs(u_hi) > 1e-9 or abs(u_ow) > 1e-9:
                    ctx = dict(ctx)
                    blo = ctx["band_lo"]
                    bhi = ctx["band_hi"]
                    tlo = ctx["target_lo"].copy()
                    thi = ctx["target_hi"].copy()
                    if abs(u_lo) > 1e-9:
                        tlo = np.clip(tlo + u_lo, blo + 0.005, bhi - 0.25)
                    if abs(u_hi) > 1e-9:
                        thi = np.clip(thi + u_hi, blo + 0.25, bhi - 0.005)
                    tlo = np.minimum(tlo, thi - 0.15)
                    thi = np.maximum(thi, tlo + 0.15)
                    ctx["target_lo"] = tlo
                    ctx["target_hi"] = thi
                    if abs(u_ow) > 1e-9:
                        ctx["occ_weight"] = ctx["occ_weight"] * math.exp(u_ow)
            elif mode == "PRE_ACTIVE":
                u_pre_ow = float(u[5])
                u_pre_t = float(u[6])
                if abs(u_pre_ow) > 1e-9 or abs(u_pre_t) > 1e-9:
                    ctx = dict(ctx)
                    if abs(u_pre_ow) > 1e-9:
                        ctx["occ_weight"] = ctx["occ_weight"] * math.exp(u_pre_ow)
                    if abs(u_pre_t) > 1e-9:
                        eco_lo, eco_hi = base.eco_window
                        c_lo, c_hi = base.comfort_window
                        tlo = ctx["target_lo"].copy()
                        thi = ctx["target_hi"].copy()
                        # Shift only active preheat/precool zones (those moved away from eco window)
                        act_h = tlo > (eco_lo + 0.5)
                        act_c = thi < (eco_hi - 0.5)
                        if np.any(act_h):
                            tlo = np.where(act_h, np.clip(tlo + u_pre_t, eco_lo, c_lo + 0.40), tlo)
                        if np.any(act_c):
                            thi = np.where(act_c, np.clip(thi - u_pre_t, c_hi - 0.40, eco_hi), thi)
                        ctx["target_lo"] = tlo
                        ctx["target_hi"] = thi
            return ctx

        base._compute_step_context = _hybrid_ctx

        # 3. Terminal thermal banking + AHU ON/OFF hurdle inside _rollout_future_closed_loop
        def _hybrid_roll(*args, **kwargs):
            fut, twp = orig_roll(*args, **kwargs)
            u_bank = float(hybrid._cur_u[3])
            u_sw = float(hybrid._cur_u[4])
            if (abs(u_bank) > 1e-9 or abs(u_sw) > 1e-9) and len(fut) > 1:
                fut = fut.copy()
                if abs(u_bank) > 1e-9:
                    ta_start = args[0]
                    lo = args[21]
                    hi = args[22]
                    ca_dt = args[8]
                    d_ta = ta_start - ta_start[0:1]
                    we_last = float(args[4][-1]) if len(args[4]) > 0 else 0.0
                    wh_last = float(args[5][-1]) if len(args[5]) > 0 else 0.0
                    oat_last = float(args[3][-1]) if len(args[3]) > 0 else 293.0
                    if oat_last < float(np.mean(lo)):
                        stored = wh_last * (ca_dt[None, :] * np.maximum(0.0, d_ta).clip(0.0, 2.0)).sum(1)
                    elif oat_last > float(np.mean(hi)):
                        stored = (we_last / 3.5) * (ca_dt[None, :] * np.maximum(0.0, -d_ta).clip(0.0, 2.0)).sum(1)
                    else:
                        stored = 0.0
                    fut = fut - u_bank * 0.5 * stored
                if abs(u_sw) > 1e-9:
                    fut[1:] += u_sw
            return fut, twp

        base._rollout_future_closed_loop = _hybrid_roll

        # 4. Boiler reserve / EOD drain modulation inside _solve_hot_water_system
        def _hybrid_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx):
            u_blr = float(hybrid._cur_u[7])
            if abs(u_blr) > 1e-9 and ctx.get("mode") == "COMFORT":
                ctx2 = dict(ctx)
                rem_d = int(ctx.get("rem_day_heat_steps", 0))
                ctx2["rem_day_heat_steps"] = max(0, int(round(rem_d * (1.0 + u_blr))))
                return orig_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx2)
            return orig_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx)

        base._solve_hot_water_system = _hybrid_hws

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if self.oat_alpha > 0.0 or self.res_active:
            obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
            b = self.base
            if b.hod_sin_idx is not None and b.hod_cos_idx is not None:
                self._cur_hod_sin = float(obs_arr[b.hod_sin_idx])
                self._cur_hod_cos = float(obs_arr[b.hod_cos_idx])
            if b.global_oat_idx is not None:
                oat_k = b._to_kelvin(float(obs_arr[b.global_oat_idx]), b.oat_mean, b.oat_std)
            else:
                oat_k = b.prev_oat
            if self._oat_ema_fast is None:
                self._oat_ema_fast = oat_k
                self._oat_ema_slow = oat_k
            else:
                self._oat_ema_fast = (1.0 - 2.0 / 13.0) * self._oat_ema_fast + (2.0 / 13.0) * oat_k
                self._oat_ema_slow = (1.0 - 2.0 / 73.0) * self._oat_ema_slow + (2.0 / 73.0) * oat_k
        return self.base.get_action(obs)
