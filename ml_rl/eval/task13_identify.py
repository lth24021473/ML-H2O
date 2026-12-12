"""Constrained inverse identification from lag-aligned causal V13 history."""

from __future__ import annotations

import numpy as np


HORIZONS = (1, 6, 12, 36)
FIT_STEPS = 96
CHECK_STEPS = 48
ANCHOR_STRIDE = 6
DT = 300.0
MAX_LOG_MOVE = np.log(1.25)
MIN_UNIQUE_FRACTION = 0.10
MIN_TEMPERATURE_SIGNAL_K = 0.01
DERIVATIVE_STEP = 1.0e-20
PARAMETERS = ("c_mass", "g_am", "c_air", "u_ext", "adj_g", "wall_prior")
BIAS_STEP_W = 100.0
_REQUIRED = ("t_air", "t_mass", "t_ext", "t_air_next", "q_int", "q_rh", "g_air", "t_sup")


def _history_arrays(model, rows):
    if any(current["step"] != previous["step"] + 1 for previous, current in zip(rows, rows[1:])):
        raise ValueError("Identification requires consecutive aligned transitions")
    anchors = np.arange(0, len(rows) - HORIZONS[-1] + 1, ANCHOR_STRIDE)
    steps = anchors[:, None] + np.arange(HORIZONS[-1])
    arrays = {key: np.asarray([r[key] for r in rows], dtype=float) for key in _REQUIRED}
    air, mass, ext = (arrays[key][anchors] for key in ("t_air", "t_mass", "t_ext"))
    bias = np.asarray([rows[k].get("q_bias", model["q_bias"]) for k in anchors], dtype=float)
    if bias.ndim == 1:
        bias = np.broadcast_to(bias[:, None], air.shape).copy()
    forcing = {key: arrays[key][steps] for key in ("q_int", "q_rh", "g_air", "t_sup")}
    forcing["oat"] = np.asarray([r["oat"] for r in rows], dtype=float)[steps, None]
    target = np.stack([arrays["t_air_next"][anchors + h - 1] for h in HORIZONS])
    if not all(np.isfinite(x).all() for x in (air, mass, ext, bias, target, *forcing.values())):
        raise ValueError("Nonfinite observation or action history")
    return (air, mass, ext, bias, forcing), target


def _predict(model, history, direction=None, delta=0.0):
    """Frozen V13 3R3C. A log perturbation preserves positive parameters."""
    air, mass, wall, bias, forcing = history
    multiplier = np.exp(delta)

    def coefficient(name):
        return model[name] * multiplier if name == direction else model[name]

    ca = coefficient("c_air") / DT
    cm = coefficient("c_mass") / DT
    gm = coefficient("g_am")
    ue = coefficient("u_ext")
    graph = coefficient("adj_g")
    wall_area = model["zone_ext_area"]
    has_wall = wall_area > 0.1
    ce = np.maximum(1.0, 1.65e5 * wall_area) / DT
    if direction == "wall_prior":
        ce = ce * multiplier
    if direction == "bias":
        bias = bias + BIAS_STEP_W * delta

    gamma_m = gm / (cm + gm)
    gm_eff = cm * gamma_m
    ge = 2.0 * ue
    denominator = ce + 2.0 * ge
    alpha = ge / denominator
    beta = ce / denominator
    wall_in = np.where(has_wall, ge * beta, 0.0)
    outside_in = np.where(has_wall, ge * alpha, ue)
    wall_load = np.where(has_wall, ge * (ce + ge) / denominator, ue)
    diagonal = ca + gm_eff + wall_load + graph.sum(axis=1)
    prediction = []
    for index in range(HORIZONS[-1]):
        oat = forcing["oat"][:, index, :]
        ga = forcing["g_air"][:, index, :]
        q = forcing["q_int"][:, index, :] + forcing["q_rh"][:, index, :] + bias
        air = (ca * air + gm_eff * mass + wall_in * wall + outside_in * oat + air @ graph.T
               + q + ga * forcing["t_sup"][:, index, :]) / (diagonal + ga)
        mass = (1.0 - gamma_m) * mass + gamma_m * air
        wall = np.where(has_wall, alpha * (air + oat) + beta * wall, air)
        if index + 1 in HORIZONS:
            prediction.append(air)
    return np.stack(prediction)


def _response(values, variant):
    # The slow estimator uses change beyond six steps to suppress biases that
    # act immediately and estimate the mass time constant with fixed G_am.
    return np.diff(values[1:], axis=0) if variant == "A" else values


def _profile_offset(values, offset):
    """Remove one constant unmetered heat-input response per zone from fit."""
    if values.ndim == 4:
        offset = offset[..., None]
    squared = np.sum(np.square(offset), axis=(0, 1))
    cross = np.sum(values * offset, axis=(0, 1))
    scale = np.divide(cross, squared, out=np.zeros_like(cross), where=squared > 1e-12)
    return values - offset * scale


def _distinguishable_columns(jac):
    sample_count = jac.shape[0]
    raw = np.linalg.norm(jac, axis=0)
    independent = []
    for i in range(jac.shape[1]):
        others = np.delete(jac, i, axis=1)
        value = jac[:, i]
        coefficients, *_ = np.linalg.lstsq(others, value, rcond=1e-9)
        independent.append(float(np.linalg.norm(value - others @ coefficients)))
    unique = np.asarray(independent)
    fraction = np.divide(unique, raw, out=np.zeros_like(raw), where=raw > 1e-12)
    signal = unique * MAX_LOG_MOVE / np.sqrt(sample_count)
    return fraction, signal


def _past_mae(model, packed, target, variant):
    return float(np.mean(np.abs(_response(_predict(model, packed) - target, variant))))


def identify(model, rows, *, variant):
    """Propose one bounded update and validate it on later, still-past data."""
    if variant not in ("A", "B"):
        raise ValueError(f"Unknown identification variant {variant!r}")
    count = FIT_STEPS + CHECK_STEPS
    if len(rows) < count:
        raise ValueError(f"Identification needs at least {count} past transitions")
    rows = rows[-count:]
    past, target = _history_arrays(model, rows[:FIT_STEPS])
    check, check_target = _history_arrays(model, rows[FIT_STEPS:])
    estimate = _predict(model, past)
    error = _response(estimate - target, variant)

    def sensitivity(key):
        return _response(_predict(model, past, key, 1j * DERIVATIVE_STEP).imag / DERIVATIVE_STEP, variant)

    jac = np.stack([sensitivity(key) for key in PARAMETERS], axis=-1)
    unknown_heat = sensitivity("bias")
    residual = _profile_offset(error, unknown_heat)
    jac = _profile_offset(jac, unknown_heat)
    flat_jac = jac.reshape(-1, len(PARAMETERS))
    fraction, signal = _distinguishable_columns(flat_jac)
    singular = np.linalg.svd(flat_jac, compute_uv=False)
    eligible = ("c_mass",) if variant == "A" else ("g_am", "c_air", "u_ext")
    choices = [p for p in eligible if fraction[PARAMETERS.index(p)] >= MIN_UNIQUE_FRACTION
               and signal[PARAMETERS.index(p)] >= MIN_TEMPERATURE_SIGNAL_K]
    choices = sorted(choices, key=lambda p: signal[PARAMETERS.index(p)], reverse=True)[:2]
    validation_mae = _past_mae(model, check, check_target, variant)
    diag = {
        "past_proposal_start": int(rows[0]["step"]), "past_proposal_end": int(rows[FIT_STEPS - 1]["step"]),
        "past_check_start": int(rows[FIT_STEPS]["step"]), "past_check_end": int(rows[-1]["step"]),
        "proposal_anchors": int(past[0].shape[0]), "check_anchors": int(check[0].shape[0]),
        "active_air_steps": sum(bool(np.any(np.asarray(r["g_air"]) > 20.0)) for r in rows),
        "raw_fit_mae_k": float(np.mean(np.abs(error))), "profiled_fit_mae_k": float(np.mean(np.abs(residual))),
        "singular_values_k_per_log_parameter_rms": (singular / np.sqrt(flat_jac.shape[0])).tolist(),
        "unique_column_fraction": dict(zip(PARAMETERS, fraction.tolist())),
        "conditioned_signal_at_max_move_k": dict(zip(PARAMETERS, signal.tolist())),
        "eligible_selected": choices, "past_check_baseline_mae_k": validation_mae,
        "past_check_candidate_mae_k": validation_mae, "accepted_log_updates": {},
    }
    if not choices:
        diag["status"] = "insufficient_independent_temperature_response"
        return model, diag

    # Dampen outliers in the historical residual. The scale is derived before
    # applying either update and does not use the subsequent forecast window.
    scale = max(0.01, float(np.median(np.abs(residual))) * 1.4826)
    weight = np.sqrt(np.minimum(1.0, 3.0 * scale / np.maximum(1e-9, np.abs(residual.reshape(-1)))))
    selected = [PARAMETERS.index(p) for p in choices]
    design = flat_jac[:, selected] * weight[:, None]
    reg = 0.01 * np.diag(design.T @ design)
    direction = np.linalg.solve(design.T @ design + np.diag(reg), -(design.T @ (residual.flatten() * weight)))
    direction = np.clip(direction, -MAX_LOG_MOVE, MAX_LOG_MOVE)
    proposed = dict(model)
    for name, move in zip(choices, direction):
        value = model[name] * np.exp(move)
        if name in model.get("parameter_bounds", {}):
            value = np.clip(value, *model["parameter_bounds"][name])
        proposed[name] = value
    trial_mae = _past_mae(proposed, check, check_target, variant)
    diag["past_check_candidate_mae_k"] = trial_mae
    if not np.isfinite(trial_mae) or trial_mae >= validation_mae - 1e-8:
        diag["status"] = "past_check_rejected"
        return model, diag
    diag["status"] = "past_check_accepted"
    diag["accepted_log_updates"] = {key: float(np.median(np.log(proposed[key] / model[key]))) for key in choices}
    return proposed, diag
