"""Frozen-coefficient training replay of two structural thermal ablations."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

from ml_rl.eval.task12_geometry import wall_capacity


DT_S = 300.0
VARIANTS = ("baseline", "coupled", "wall")


def snapshot(policy):
    """Freeze one causal V13 estimate before entering any forecast window."""
    fields = ("c_air", "c_mass", "g_am", "u_ext", "zone_ext_area", "adj_g", "q_bias")
    model = {name: np.array(getattr(policy, name), dtype=np.float64, copy=True) for name in fields}
    model["initial"] = np.array([policy.t_air_est, policy.t_mass_est, policy.te_est], dtype=np.float64)
    model["wall_capacity"] = wall_capacity(policy)
    return model


def local_wall_observability(model, horizon=36):
    """Condition of the local no-flow air measurement over a frozen time window.

    Neighbors and outside temperature are known inputs for this diagnostic.
    This tests observability of state, without claiming that the parameters
    of the state transition are independently identifiable.
    """
    outer = model["zone_ext_area"] > 0.1
    if not np.any(outer):
        return {"exterior_zones": 0}
    count = int(outer.sum())
    g_am = model["g_am"][outer]
    g_wall = 2.0 * model["u_ext"][outer]
    adjacent = model["adj_g"].sum(axis=1)[outer]
    diag = np.stack((model["c_air"][outer], model["c_mass"][outer], model["wall_capacity"][outer]), axis=1) / DT_S
    capacity_rate = diag[:, :, None] * np.eye(3)
    conductance = np.zeros((count, 3, 3))
    conductance[:, 0, 0] = g_am + g_wall + adjacent
    conductance[:, 1, 1] = g_am
    conductance[:, 2, 2] = 2.0 * g_wall
    conductance[:, 0, 1] = conductance[:, 1, 0] = -g_am
    conductance[:, 0, 2] = conductance[:, 2, 0] = -g_wall
    transition = np.linalg.solve(capacity_rate + conductance, capacity_rate)
    row = np.broadcast_to(np.array([[1.0, 0.0, 0.0]]), (count, 1, 3)).copy()
    outputs = [row[:, 0, :]]
    for _ in range(horizon):
        row = row @ transition
        outputs.append(row[:, 0, :])
    singular = np.linalg.svd(np.stack(outputs, axis=1), compute_uv=False)
    relative = singular[:, -1] / singular[:, 0]
    return {
        "exterior_zones": count,
        "full_local_state_rank_zones": int(np.count_nonzero(relative > 1e-12)),
        "smallest_to_largest_singular_ratio_min": float(relative.min()),
        "smallest_to_largest_singular_ratio_median": float(np.median(relative)),
    }


def forecast(model, forcing, *, variant, return_balance=False):
    """Roll from a single initial estimate. No measurement corrections are applied."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    adj = model["adj_g"]
    if np.any(adj < 0.0) or not np.allclose(adj, adj.T, rtol=0.0, atol=1e-12):
        raise ValueError("The zone graph needs nonnegative symmetric conductances")
    graph = csc_matrix(adj) if variant == "coupled" else None
    has_wall = model["zone_ext_area"] > 0.1
    wall_c = (model["wall_capacity"] if variant == "wall"
              else np.maximum(1.0, model["zone_ext_area"] * 1.65e5))
    wall_c = np.where(has_wall, wall_c, 0.0)
    ca, cm = model["c_air"], model["c_mass"]
    if np.any(ca <= 0.0) or np.any(cm <= 0.0) or np.any(wall_c[has_wall] <= 0.0):
        raise ValueError("Thermal nodes need positive capacitance")
    ca_dt, cm_dt, ce_dt = ca / DT_S, cm / DT_S, wall_c / DT_S
    g_am, u = model["g_am"], model["u_ext"]
    if np.any(g_am < 0.0) or np.any(u < 0.0):
        raise ValueError("The thermal network needs nonnegative conductance")
    gamma_m = g_am / (cm_dt + g_am)
    g_m = cm_dt * gamma_m
    g_wall = 2.0 * u
    ext_den = np.maximum(ce_dt + 2.0 * g_wall, 1e-9)
    a_e = np.where(has_wall, g_wall / ext_den, 0.0)
    b_e = np.where(has_wall, ce_dt / ext_den, 0.0)
    c_e = a_e
    g_e_self = np.where(has_wall, g_wall * (ce_dt + g_wall) / ext_den, u)
    g_e_old = g_wall * b_e
    g_o = np.where(has_wall, g_wall * c_e, u)
    diagonal = ca_dt + g_m + g_e_self + adj.sum(axis=1)

    air, mass, wall = model["initial"].copy()
    prediction, residual = [], []
    for row in forcing:
        oat = float(row["oat"])
        air_hvac = np.asarray(row["g_air"], dtype=np.float64)
        sat = np.asarray(row["t_sup"], dtype=np.float64)
        q = np.asarray(row["q_int"]) + row["q_rh"] + row.get("q_bias", model["q_bias"])
        rhs = ca_dt * air + g_m * mass + g_e_old * wall + g_o * oat + q + air_hvac * sat
        if graph is None:
            air_next = (rhs + adj @ air) / (diagonal + air_hvac)
        else:
            air_next = spsolve(diags(diagonal + air_hvac, format="csc") - graph, rhs)
        mass_next = (1.0 - gamma_m) * mass + gamma_m * air_next
        wall_next = np.where(has_wall, a_e * air_next + b_e * wall + c_e * oat, air_next)
        if return_balance:
            storage = ca @ (air_next - air) + cm @ (mass_next - mass) + wall_c @ (wall_next - wall)
            boundary = np.where(has_wall, g_wall * (oat - wall_next), u * (oat - air_next))
            external = np.sum(boundary + q + air_hvac * (sat - air_next))
            residual.append(float(storage / DT_S - external))
        air, mass, wall = air_next, mass_next, wall_next
        prediction.append(air_next)
    values = np.asarray(prediction)
    return (values, np.asarray(residual)) if return_balance else values
