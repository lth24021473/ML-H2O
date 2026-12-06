"""Shared causal feature extraction and pure-NumPy inference helpers.

All functions in this module use only Python stdlib + NumPy so they can be
imported during offline training AND copied/embedded directly into
submissions/ without train-serve skew or heavy runtime dependencies.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

DT_SEC = 300.0
OAT_HORIZONS = (3, 6, 12, 24, 48, 72, 108, 144)  # 15m, 30m, 1h, 2h, 4h, 6h, 9h, 12h

OAT_FEATURE_NAMES: tuple[str, ...] = (
    "d_15m",
    "d_1h",
    "d_3h",
    "d_6h",
    "oat_rel_mean_24h",
    "oat_std_24h",
    "y_delta_3",
    "y_delta_6",
    "y_delta_12",
    "y_delta_24",
    "y_delta_48",
    "y_delta_72",
    "y_delta_108",
    "y_delta_144",
    "sin_hod_1",
    "cos_hod_1",
    "sin_hod_2",
    "cos_hod_2",
)

RESIDUAL_FEATURE_NAMES: tuple[str, ...] = (
    "ta_minus_tm_div5",
    "ta_minus_te_div10",
    "ta_minus_oat_div20",
    "ta_minus_tnbr_div5",
    "ext_ratio",
    "int_ratio",
    "g_air_norm",
    "q_rh_norm",
    "is_comfort_mode",
    "off_steps_norm",
    "err_ema",
    "sin_hod",
    "cos_hod",
    "d_ta_prev_div2",
)

VALUE_FEATURE_NAMES: tuple[str, ...] = (
    "mean_ta_minus_clo_div5",
    "min_ta_minus_clo_div5",
    "max_ta_minus_chi_div5",
    "mean_tm_minus_clo_div5",
    "mean_te_minus_clo_div10",
    "oat_minus_clo_div20",
    "oat_fc24_delta_div10",
    "oat_fc72_delta_div10",
    "oat_day_max_minus_clo_div20",
    "rem_occ_norm",
    "mins_morn_norm",
    "is_pre",
    "w_elec_scaled",
    "w_heat_scaled",
    "ua_tau",
    "e_bank_heat_weighted",
    "e_bank_cool_weighted",
    "num_ahus",
)

PRIOR_FEATURE_NAMES: tuple[str, ...] = (
    "log1p_zone_area_div50",
    "ext_ratio",
    "int_ratio",
    "num_floors_div4",
    "num_zones_div50",
    "mean_dT_1h",
    "dT_per_dOAT_1h",
    "std_dT_1h",
)


def extract_oat_features_batch(
    oat_arr: np.ndarray,
    t_idx: np.ndarray,
    sec_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 18 causal scale-free OAT features and 8 multi-horizon targets at t_idx.

    Assumes ``t_idx >= 288`` and ``t_idx + max(OAT_HORIZONS) < len(oat_arr)``.
    The 24h rolling window at step ``t`` uses ``[t - 287 .. t]`` inclusive (288 steps),
    while yesterday's diurnal baseline is ``oat[t - 288]``.
    """
    oat = np.asarray(oat_arr, dtype=np.float64)
    idx = np.asarray(t_idx, dtype=np.int64)
    sec = np.asarray(sec_arr, dtype=np.float64)

    now = oat[idx]
    d_15m = now - oat[idx - 3]
    d_1h = now - oat[idx - 12]
    d_3h = now - oat[idx - 36]
    d_6h = now - oat[idx - 72]

    win = np.lib.stride_tricks.sliding_window_view(oat, 288)[idx - 287]
    mean_24h = np.mean(win, axis=1)
    std_24h = np.std(win, axis=1)
    oat_rel_mean = now - mean_24h

    y_base = oat[idx - 288]
    y_deltas = [oat[idx - 288 + h] - y_base for h in OAT_HORIZONS]

    hod_rad = ((sec[idx] % 86400.0) / 86400.0) * (2.0 * math.pi)
    X = np.column_stack([
        d_15m,
        d_1h,
        d_3h,
        d_6h,
        oat_rel_mean,
        std_24h,
        *y_deltas,
        np.sin(hod_rad),
        np.cos(hod_rad),
        np.sin(2.0 * hod_rad),
        np.cos(2.0 * hod_rad),
    ])
    Y = np.column_stack([oat[idx + h] - now for h in OAT_HORIZONS])
    return X.astype(np.float64), Y.astype(np.float64)


def extract_oat_features_online(
    oat_hist_24h: np.ndarray,
    oat_now: float,
    hour_utc: float,
) -> np.ndarray:
    """Exact 1-step online equivalent of ``extract_oat_features_batch``.

    ``oat_hist_24h`` must be a chronological 1D array of length >= 289 where
    ``oat_hist_24h[-1]`` is ``oat_now`` (step t) and ``oat_hist_24h[-289]`` is
    step ``t - 288`` (24 hours prior).
    """
    arr = np.asarray(oat_hist_24h, dtype=np.float64).ravel()
    if len(arr) < 289:
        raise ValueError(f"Expected oat_hist_24h length >= 289, got {len(arr)}")

    now = float(oat_now)
    d_15m = now - float(arr[-4])
    d_1h = now - float(arr[-13])
    d_3h = now - float(arr[-37])
    d_6h = now - float(arr[-73])

    win_288 = arr[-288:]
    mean_24h = float(np.mean(win_288))
    std_24h = float(np.std(win_288))
    oat_rel_mean = now - mean_24h

    y_base = float(arr[-289])
    y_deltas = [float(arr[-289 + h]) - y_base for h in OAT_HORIZONS]

    hod_rad = ((float(hour_utc) % 24.0) / 24.0) * (2.0 * math.pi)
    return np.array(
        [
            d_15m,
            d_1h,
            d_3h,
            d_6h,
            oat_rel_mean,
            std_24h,
            *y_deltas,
            math.sin(hod_rad),
            math.cos(hod_rad),
            math.sin(2.0 * hod_rad),
            math.cos(2.0 * hod_rad),
        ],
        dtype=np.float64,
    )


def extract_residual_features(
    ta_k: np.ndarray,
    tm_k: np.ndarray,
    te_est: np.ndarray,
    oat_k: float,
    t_nbr: np.ndarray,
    ext_ratio: np.ndarray,
    int_ratio: np.ndarray,
    g_air: np.ndarray,
    q_rh: np.ndarray,
    k_base: np.ndarray,
    is_comf: bool | float,
    off_z: np.ndarray,
    err_ema: np.ndarray,
    hour_f: float,
    d_ta_prev: np.ndarray,
) -> np.ndarray:
    """Build scale-free per-zone (n_zones, 14) feature matrix for thermal residual ML."""
    n_z = len(ta_k)
    hod_rad = (float(hour_f) / 24.0) * (2.0 * math.pi)
    comf_val = 1.0 if bool(is_comf) else 0.0
    return np.column_stack([
        (ta_k - tm_k) / 5.0,
        (ta_k - te_est) / 10.0,
        (ta_k - float(oat_k)) / 20.0,
        (ta_k - t_nbr) / 5.0,
        np.clip(ext_ratio, 0.0, 2.0),
        np.clip(int_ratio, 0.0, 4.0),
        np.clip(g_air / np.maximum(k_base, 1.0), 0.0, 5.0),
        np.clip(q_rh / np.maximum(k_base * 5.0, 1.0), 0.0, 3.0),
        np.full(n_z, comf_val, dtype=np.float64),
        np.clip(off_z, 0.0, 2.0),
        np.clip(err_ema, 0.0, 1.5),
        np.full(n_z, math.sin(hod_rad), dtype=np.float64),
        np.full(n_z, math.cos(hod_rad), dtype=np.float64),
        np.clip(d_ta_prev, -3.0, 3.0) / 2.0,
    ]).astype(np.float64)


def extract_value_features(
    ta_z: np.ndarray,
    tm_z: np.ndarray,
    te_z: np.ndarray,
    c_lo: float,
    c_hi: float,
    oat_k: float,
    oat_fc_24: float,
    oat_fc_72: float,
    oat_day_max: float,
    rem_occ: float,
    mins_morn: float,
    is_pre: float,
    w_elec: float,
    w_heat: float,
    u_ext_z: np.ndarray,
    c_air_z: np.ndarray,
    num_ahus: int,
) -> np.ndarray:
    """Build scale-free per-AHU (18,) feature vector for terminal value ML."""
    ua_tau = float(np.mean(u_ext_z / np.maximum(c_air_z / DT_SEC, 1.0)))
    e_bank_h = float(
        np.sum((c_air_z / DT_SEC) * np.clip(ta_z - c_lo, 0.0, 2.5))
    )
    e_bank_c = float(
        np.sum((c_air_z / DT_SEC) * np.clip(c_hi - ta_z, 0.0, 2.5))
    )
    return np.array(
        [
            float(np.mean(ta_z - c_lo)) / 5.0,
            float(np.min(ta_z - c_lo)) / 5.0,
            float(np.max(ta_z - c_hi)) / 5.0,
            float(np.mean(tm_z - c_lo)) / 5.0,
            float(np.mean(te_z - c_lo)) / 10.0,
            (float(oat_k) - float(c_lo)) / 20.0,
            (float(oat_fc_24) - float(oat_k)) / 10.0,
            (float(oat_fc_72) - float(oat_k)) / 10.0,
            (float(oat_day_max) - float(c_lo)) / 20.0,
            float(rem_occ) / 156.0,
            float(mins_morn) / 120.0,
            float(is_pre),
            float(w_elec) * 1e6,
            float(w_heat) * 1e6,
            ua_tau,
            e_bank_h * float(w_heat),
            e_bank_c * (float(w_elec) / 3.5),
            float(num_ahus),
        ],
        dtype=np.float64,
    )


def extract_prior_features(
    zone_area: np.ndarray,
    ext_ratio: np.ndarray,
    int_ratio: np.ndarray,
    num_floors: int,
    num_zones: int,
    ta_hist_1h: np.ndarray,
    oat_hist_1h: np.ndarray,
) -> np.ndarray:
    """Build scale-free per-zone (n_zones, 8) feature matrix for Day-1 prior ML."""
    ta_h = np.asarray(ta_hist_1h, dtype=np.float64)
    oat_h = np.asarray(oat_hist_1h, dtype=np.float64).ravel()
    n_z = len(zone_area)
    if ta_h.ndim != 2 or ta_h.shape[0] < 2 or ta_h.shape[1] != n_z:
        raise ValueError(f"Expected ta_hist_1h shape (T>=2, {n_z}), got {ta_h.shape}")
    d_ta = np.diff(ta_h, axis=0)
    mean_dt = np.clip(np.mean(d_ta, axis=0), -2.0, 2.0)
    std_dt = np.clip(np.std(d_ta, axis=0), 0.0, 2.0)
    gap_oat = np.maximum(np.abs(np.mean(ta_h, axis=0) - float(np.mean(oat_h))), 1.0)
    dt_per_doat = np.clip((ta_h[-1] - ta_h[0]) / gap_oat, -2.0, 2.0)
    return np.column_stack([
        np.log1p(np.maximum(zone_area, 1.0) / 50.0),
        np.clip(ext_ratio, 0.0, 2.0),
        np.clip(int_ratio, 0.0, 4.0),
        np.full(n_z, float(num_floors) / 4.0, dtype=np.float64),
        np.full(n_z, float(num_zones) / 50.0, dtype=np.float64),
        mean_dt,
        dt_per_doat,
        std_dt,
    ]).astype(np.float64)


def predict_linear_or_mlp(
    X: np.ndarray,
    model: dict[str, Any],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """Evaluate an exported Ridge, compact tanh-MLP, or 'none' model in pure NumPy."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr

    kind = model.get("kind", "none")
    if kind == "none":
        out_dim = int(model.get("out_dim", len(model.get("horizons", [])) or 1))
        if out_dim == 1:
            out = np.zeros(X2.shape[0], dtype=np.float64)
        else:
            out = np.zeros((X2.shape[0], out_dim), dtype=np.float64)
    elif kind == "ridge":
        W = np.asarray(model["W"], dtype=np.float64)
        b = np.asarray(model["b"], dtype=np.float64)
        if W.ndim == 1:
            out = X2 @ W + float(b)
        else:
            out = X2 @ W.T + b[None, :]
    elif kind == "mlp":
        xm = np.asarray(model["x_mean"], dtype=np.float64)
        xs = np.maximum(np.asarray(model["x_scale"], dtype=np.float64), 1e-12)
        W1 = np.asarray(model["W1"], dtype=np.float64)
        b1 = np.asarray(model["b1"], dtype=np.float64)
        W2 = np.asarray(model["W2"], dtype=np.float64)
        b2 = np.asarray(model["b2"], dtype=np.float64)
        Xs = (X2 - xm[None, :]) / xs[None, :]
        h = np.tanh(Xs @ W1 + b1[None, :])
        if W2.ndim == 1:
            out = h @ W2 + float(b2)
        else:
            out = h @ W2 + b2[None, :]
    else:
        raise ValueError(f"Unsupported model kind: {kind!r}")

    if clip_min is not None or clip_max is not None:
        out = np.clip(
            out,
            -np.inf if clip_min is None else float(clip_min),
            np.inf if clip_max is None else float(clip_max),
        )

    if is_1d:
        return out[0]
    return out


def predict_oat_seq(
    oat_now: float,
    x_feat: np.ndarray,
    model: dict[str, Any],
    n_steps: int,
    max_delta: float = 12.0,
) -> np.ndarray:
    """Predict a multi-step OAT sequence using an exported OAT model."""
    if n_steps <= 0:
        return np.empty(0, dtype=np.float64)
    horizons = np.asarray(model.get("horizons", OAT_HORIZONS), dtype=np.float64)
    pred_deltas = np.asarray(
        predict_linear_or_mlp(np.asarray(x_feat, dtype=np.float64), model),
        dtype=np.float64,
    ).ravel()
    if len(pred_deltas) != len(horizons):
        raise ValueError(
            f"OAT prediction length {len(pred_deltas)} != horizons {len(horizons)}"
        )
    xp = np.concatenate([[0.0], horizons])
    fp = np.concatenate([[0.0], pred_deltas])
    ks = np.arange(1, n_steps + 1, dtype=np.float64)
    delta = np.interp(ks, xp, fp)
    return float(oat_now) + np.clip(delta, -float(max_delta), float(max_delta))
