"""Batch inverse for V13 damper allocation at self-consistent supply air."""

import numpy as np

from submissions.physics.adaptive_empc.v_13_physics import (
    AHU_MAX_FLOW,
    AIR_RHO_CP,
    HYDRAULIC_CAP_COEFF,
    VAV_MAX_DISCHARGE_K,
    VAV_MIN_DAMPER,
)


# Begin inline helpers
_SUPPLY_MATCH_K = 1e-5


def _inverse_airside_at_supply(
    supply, air, oat, recirculation, max_flow, cool_goal, heat_goal,
    need_cool, need_heat, cooling_w, heating_w, coil_g, water_k,
):
    """Apply V13's flow map and return the forward mixed-air temperature."""
    cool_gap = cool_goal - supply
    cooling = np.where(
        need_cool & (supply < (cool_goal - 0.12)),
        cooling_w / np.maximum(0.15, cool_gap),
        0.0,
    )
    heat_gap = supply - heat_goal
    hydraulic_w = HYDRAULIC_CAP_COEFF * np.maximum(0.0, water_k - supply)
    coil_cap = np.maximum(60.0, hydraulic_w / np.maximum(1.5, VAV_MAX_DISCHARGE_K - supply))
    heating = np.where(
        supply > (heat_goal + 0.12),
        heating_w / np.maximum(0.15, heat_gap),
        np.minimum(coil_g, coil_cap),
    )
    demand = np.where(need_cool, cooling, np.where(need_heat, heating, 0.0)) / AIR_RHO_CP
    damper = np.clip(demand / np.maximum(max_flow, 1e-4), VAV_MIN_DAMPER, 1.0)
    unrestricted = damper * max_flow
    total = unrestricted.sum(axis=1, keepdims=True)
    flow = unrestricted * np.minimum(1.0, AHU_MAX_FLOW / np.maximum(total, 1e-6))
    # The same AHU cap multiplies all its VAV flows, so it cancels in the
    # return-temperature weights. Keep the cap in the emitted airflow.
    return_air = (unrestricted @ air)[:, None] / np.maximum(total, 1e-6)
    mixed = recirculation * return_air + (1.0 - recirculation) * oat
    return damper, flow, mixed


def solve_supply_inverse(
    air, oat, command, recirculation, max_flow, initial_supply, base,
    free_air, cool_goal, heat_goal, need_cool, need_heat, water_k,
):
    """Return changed, converged V13 candidate rows and their forward outputs.

    For one AHU, ``air`` is a [zone] vector and the weather and water
    temperatures are scalars. Command, recirculation, maximum VAV flow at
    the candidate pressure, and initial supply are [candidate, 1]. The
    remaining thermal inputs are [1, zone]. The returned indices refer to
    the original candidate order. Damper fractions and realized airflow have
    one column per zone. Mixed and supply temperatures have one column each.
    """
    empty_zone = np.empty((0, len(air)), dtype=np.float64)
    empty_row = np.empty((0, 1), dtype=np.float64)
    empty = (np.empty(0, dtype=np.intp), empty_zone, empty_zone, empty_row, empty_row)
    if not air.size or not command.size:
        return empty

    cooling_w = base * (free_air - cool_goal)
    heating_w = np.maximum(0.0, base * (heat_goal - free_air))
    coil_g = heating_w / np.maximum(0.5, VAV_MAX_DISCHARGE_K - heat_goal)
    thermal = (cool_goal, heat_goal, need_cool, need_heat, cooling_w, heating_w, coil_g, water_k)
    _, seed_flow, seed_mixed = _inverse_airside_at_supply(
        initial_supply, air, oat, recirculation, max_flow, *thermal,
    )
    seed_residual = np.minimum(command, seed_mixed) - initial_supply
    active = (max_flow[:, 0] > 0.0) & (np.abs(seed_residual[:, 0]) > _SUPPLY_MATCH_K)
    rows = np.flatnonzero(active)
    if not rows.size:
        return empty

    command, recirculation, max_flow, initial_supply = (
        values[rows] for values in (command, recirculation, max_flow, initial_supply)
    )
    seed_residual = seed_residual[rows]
    outdoor = (1.0 - recirculation) * oat
    lower = np.minimum(command, outdoor + recirculation * air.min())
    upper = np.minimum(command, outdoor + recirculation * air.max())
    inside = (lower <= initial_supply) & (initial_supply <= upper)
    lower = np.where(inside & (seed_residual > 0.0), initial_supply, lower)
    upper = np.where(inside & (seed_residual < 0.0), initial_supply, upper)

    # A candidate whose command is achievable is an exact fixed point at the
    # upper bound. Other rows follow a sign bracket, without assuming that
    # clipping or a change of heating branch makes the residual monotonic.
    _, _, mixed_upper = _inverse_airside_at_supply(
        upper, air, oat, recirculation, max_flow, *thermal,
    )
    upper_residual = np.minimum(command, mixed_upper) - upper
    lower = np.where(np.abs(upper_residual) <= _SUPPLY_MATCH_K, upper, lower)
    for _ in range(20):
        if np.all(lower == upper):
            break
        midpoint = (lower + upper) * 0.5
        _, _, mixed = _inverse_airside_at_supply(
            midpoint, air, oat, recirculation, max_flow, *thermal,
        )
        residual = np.minimum(command, mixed) - midpoint
        converged = np.abs(residual) <= _SUPPLY_MATCH_K
        lower = np.where(converged | (residual > 0.0), midpoint, lower)
        upper = np.where(converged | (residual <= 0.0), midpoint, upper)

    trial_supply = (lower + upper) * 0.5
    damper, flow, mixed = _inverse_airside_at_supply(
        trial_supply, air, oat, recirculation, max_flow, *thermal,
    )
    supply = np.minimum(command, mixed)
    # A thermal branch jump can bracket a sign change without a fixed point.
    # Verify the exact forward temperature and omit unchanged allocations.
    converged = np.abs(supply[:, 0] - trial_supply[:, 0]) <= _SUPPLY_MATCH_K
    cool_edge = cool_goal - 0.12
    heat_edge = heat_goal + 0.12
    cooling_branch = ~need_cool | ((trial_supply < cool_edge) == (supply < cool_edge))
    heating_branch = ~need_heat | ((trial_supply > heat_edge) == (supply > heat_edge))
    same_branch = np.all(cooling_branch & heating_branch, axis=1)
    changed = np.any(np.abs(flow - seed_flow[rows]) > 1e-8, axis=1)
    keep = converged & same_branch & changed
    return rows[keep], damper[keep], flow[keep], mixed[keep], supply[keep]
