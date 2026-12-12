"""Causal observer ablations using V13's unchanged reduced thermal network."""

from __future__ import annotations

from collections import deque

import numpy as np


DT = 300.0
LOAD_UNIT_W = 100.0
PERSON_HEAT_W = 70.0
INFORMATION_STEPS = 36
PERSISTENCE_HISTORY = 72
PERSISTENCE_FIT_STEPS = 48
MODE_COUNT = 4


def thermal_step(model, state, forcing, external_load, exchange=0.0):
    """Return the V13 thermal mean, Jacobian blocks, and heat responses.

    Interzone temperatures are inputs to each local covariance block, while
    the mean uses the full V13 interzone graph. ``exchange`` is positive into
    air and negative into its slab in the same physical interval.
    """
    ta, tm, te = state
    ca = model["c_air"] / DT
    cm = model["c_mass"] / DT
    g_am = model["g_am"]
    mass_denominator = cm + g_am
    gamma = g_am / mass_denominator
    gm = cm * gamma

    wall_area = model["zone_ext_area"]
    has_wall = wall_area > 0.1
    ce = np.maximum(1.0, 1.65e5 * wall_area) / DT
    u = model["u_ext"]
    ge = 2.0 * u
    wall_denominator = ce + 2.0 * ge
    alpha = np.where(has_wall, ge / wall_denominator, 1.0)
    beta = np.where(has_wall, ce / wall_denominator, 0.0)
    outdoor_gain = np.where(has_wall, ge * ge / wall_denominator, u)
    wall_gain = ge * beta
    wall_loss = np.where(has_wall, ge * (ce + ge) / wall_denominator, u)
    graph = model["adj_g"]
    g_air = forcing["g_air"]
    denominator = ca + gm + wall_loss + graph.sum(axis=1) + g_air
    oat = forcing["oat"]
    known_heat = forcing["q_int"] + forcing["q_rh"]
    ta_next = (
        ca * ta + gm * tm + wall_gain * te + outdoor_gain * oat + graph @ ta + known_heat
        + external_load + (1.0 - gamma) * exchange + g_air * forcing["t_sup"]
    ) / denominator
    tm_next = (1.0 - gamma) * tm + gamma * ta_next - exchange / mass_denominator
    te_next = alpha * ta_next + beta * te + np.where(has_wall, alpha * oat, 0.0)

    air_row = np.column_stack((ca, gm, wall_gain)) / denominator[:, None]
    transition = np.stack((air_row, gamma[:, None] * air_row, alpha[:, None] * air_row), axis=1)
    transition[:, 1, 1] += 1.0 - gamma
    transition[:, 2, 2] += beta
    heat_response = np.column_stack((np.ones(len(ta)), gamma, alpha)) / denominator[:, None]
    exchange_response = (1.0 - gamma[:, None]) * heat_response
    exchange_response[:, 1] -= 1.0 / mass_denominator
    return np.stack((ta_next, tm_next, te_next)), transition, heat_response, exchange_response


def conditional_observability(transition, variance, measurement_variance, horizon=INFORMATION_STEPS):
    """Information on the last state after profiling the other initial states.

    The local forecast freezes coefficients and neighbors. This diagnoses
    observability under the assumed model and finite measurement window.
    """
    zones, dimension, _ = transition.shape
    row = np.zeros((zones, 1, dimension))
    row[:, 0, 0] = 1.0
    rows = [row[:, 0]]
    for _ in range(horizon):
        row = row @ transition
        rows.append(row[:, 0])
    operator = np.stack(rows, axis=1)
    source = operator[:, :, -1]
    nuisance = operator[:, :, :-1]
    u, sigma, _ = np.linalg.svd(nuisance, full_matrices=False)
    coordinates = np.einsum("ndi,nd->ni", u, source)
    coordinates = np.where(sigma > sigma[:, :1] * 1e-10, coordinates, 0.0)
    independent_power = np.maximum(0.0, np.sum(source * source, axis=1) - np.sum(coordinates**2, axis=1))
    information = independent_power * variance / measurement_variance
    return information / (1.0 + information)


def joseph_update(prediction, covariance, measurement, measurement_variance, weak_state_weight):
    """One delayed measurement update, with PSD covariance for a limited gain."""
    innovation = measurement - prediction[:, 0]
    gain = covariance[:, :, 0] / (covariance[:, 0, 0] + measurement_variance)[:, None]
    gain[:, -1] *= weak_state_weight
    transition = np.broadcast_to(np.eye(prediction.shape[1]), covariance.shape).copy()
    transition[:, :, 0] -= gain
    posterior = transition @ covariance @ np.swapaxes(transition, 1, 2)
    posterior += measurement_variance * gain[:, :, None] * gain[:, None, :]
    posterior = (posterior + np.swapaxes(posterior, 1, 2)) * 0.5
    correction = gain * np.clip(innovation, -6.0, 6.0)[:, None]
    return prediction + correction, posterior, innovation, correction


def _squared_fit(previous, observed, mask):
    power = np.sum(mask * previous**2, axis=0)
    cross = np.sum(mask * previous * observed, axis=0)
    slope = np.divide(cross, power, out=np.ones_like(power), where=power > 1e-9)
    return np.clip(slope, 0.0, 1.0)


class Observer:
    """Single delayed correction then an uncorrected bridge to control time.

    A replaces the wall covariance treatment and follows V13's disturbance
    and direct-kick tape. B keeps V13's local wall-gain convention but uses
    one joint air/slab/external-load update and an internal exchange noise
    direction. It has no independent constant exchange state.
    """

    def __init__(self, variant, initial_lag_state, initial_bias):
        if variant not in ("A", "B"):
            raise ValueError(variant)
        self.variant = variant
        self.lag = np.asarray(initial_lag_state, dtype=float).copy()
        self.bias = np.asarray(initial_bias, dtype=float).copy()
        self.current_bias = self.bias.copy()
        self.size = len(self.bias)
        diagonal = (0.25, 1.5, 1.5) if variant == "A" else (0.25, 1.5, 1.0)
        self.covariance = np.broadcast_to(np.diag(diagonal), (self.size, 3, 3)).copy()
        self.persistence = np.ones((MODE_COUNT, self.size))
        self.forecast_persistence = np.ones(self.size)
        self.history = deque(maxlen=PERSISTENCE_HISTORY)
        self.weight = np.ones(self.size)
        self.count = 0
        self.previous_mode = np.full(self.size, -1, dtype=int)

    def _mode_ids(self, mode):
        ids = np.broadcast_to(np.asarray(mode, dtype=int), (self.size,))
        if np.any((ids < 0) | (ids >= MODE_COUNT)):
            raise ValueError("Invalid measured operating mode")
        return ids

    def _rho(self, mode):
        return self.persistence[mode, np.arange(self.size)]

    def _learn_persistence(self):
        if len(self.history) < PERSISTENCE_HISTORY or (self.count + 1) % INFORMATION_STEPS:
            return
        start, end, modes = map(np.stack, zip(*self.history))
        for mode in range(MODE_COUNT):
            same = modes == mode
            fit = slice(0, PERSISTENCE_FIT_STEPS)
            check = slice(PERSISTENCE_FIT_STEPS, None)
            rho = _squared_fit(start[fit], end[fit], same[fit])
            error = end[check] - start[check] * rho
            hold_error = end[check] - start[check]
            improvement = np.sum(same[check] * (hold_error**2 - error**2), axis=0)
            supported = (same[fit].sum(axis=0) >= 6) & (same[check].sum(axis=0) >= 6) & (improvement > 0.0)
            self.persistence[mode] = np.where(supported, rho, 1.0)

    def step(self, model, t_meas, forcing_km2, forcing_km1, mode_km2, mode_km1):
        measurement = np.asarray(t_meas, dtype=float)
        q_air = float(model.get("kf_q_air", 0.025))
        q_mass = float(model.get("kf_q_mass", 0.020))
        r = float(model.get("kf_r_meas", 1e-4))
        has_wall = model["zone_ext_area"] > 0.1
        old_bias = self.bias.copy()
        input_bias = forcing_km2.get("q_bias", model["q_bias"]) if self.variant == "A" else old_bias
        thermal, jac, heat, exchange = thermal_step(model, self.lag, forcing_km2, input_bias)
        noise = np.zeros_like(self.covariance)
        noise[:, 0, 0] = q_air
        if self.variant == "A":
            prediction = thermal.T
            transition = jac
            noise[:, 1, 1] = q_mass
            # Propagate the existing air-model uncertainty through the wall
            # link as a conservative prior on wall process variance.
            alpha = np.divide(heat[:, 2], heat[:, 0])
            noise[:, 2, 2] = alpha**2 * q_air
            noise[~has_wall, 2, 0] = noise[~has_wall, 0, 2] = q_air
        else:
            mode = self._mode_ids(mode_km2)
            rho = self._rho(mode)
            prediction = np.column_stack((thermal[:2].T, old_bias * rho / LOAD_UNIT_W))
            transition = np.zeros_like(jac)
            transition[:, :2, :2] = jac[:, :2, :2]
            transition[:, :2, 2] = LOAD_UNIT_W * heat[:, :2]
            transition[:, 2, 2] = rho
            # A one-person uniform uncertainty in the outside heat balance.
            noise[:, 2, 2] = (PERSON_HEAT_W / (np.sqrt(12.0) * LOAD_UNIT_W)) ** 2
            # Reuse the existing slab-temperature uncertainty as equivalent
            # flux G_am*sqrt(q_mass) through one conservative internal link.
            vector = exchange[:, :2] * (model["g_am"] * np.sqrt(q_mass))[:, None]
            noise[:, :2, :2] += vector[:, :, None] * vector[:, None, :]

        covariance = transition @ self.covariance @ np.swapaxes(transition, 1, 2) + noise
        if self.count % INFORMATION_STEPS == 0:
            self.weight = conditional_observability(transition, self.covariance[:, 2, 2], r)
        posterior, self.covariance, innovation, correction = joseph_update(
            prediction, covariance, measurement, r, self.weight,
        )
        if self.variant == "A":
            self.lag = posterior.T.copy()
            self.lag[2, ~has_wall] = self.lag[0, ~has_wall]
            projection_bias = np.asarray(forcing_km1.get("q_bias", model["q_bias"]))
            self.bias = projection_bias.copy()
            self.current_bias = self.bias.copy()
        else:
            # Keep the existing local wall mean correction in B. It is tied
            # to the single air correction, not an independent residual.
            wall = np.where(has_wall, thermal[2] + 0.08 * correction[:, 0], posterior[:, 0])
            self.lag = np.stack((posterior[:, 0], posterior[:, 1], wall))
            limit = model.get("q_bias_limit", np.inf)
            self.bias = np.clip(LOAD_UNIT_W * posterior[:, 2], -limit, limit)
            projection_bias = self.bias
            self.history.append((old_bias, self.bias.copy(), np.where(mode == self.previous_mode, mode, -1)))
            self.previous_mode = mode.copy()
            self._learn_persistence()
            self.forecast_persistence = self._rho(self._mode_ids(mode_km1)).copy()
            self.current_bias = self.forecast_persistence * projection_bias
        current, *_ = thermal_step(model.get("projection_model", model), self.lag, forcing_km1, projection_bias)
        if self.variant == "A" and "air_kick" in forcing_km1:
            current[0] += forcing_km1["air_kick"]
        self.count += 1
        diagnostics = {
            "min_covariance_eigenvalue": float(np.linalg.eigvalsh(self.covariance).min()),
            "min_conditional_weight": float(np.min(self.weight)),
            "median_conditional_weight": float(np.median(self.weight)),
            "mean_persistence": float(np.mean(self.forecast_persistence)),
            "innovation_mae_k": float(np.mean(np.abs(innovation))),
        }
        return {"initial": current, "preinnovation_air": prediction[:, 0].copy(),
                "q_bias": self.current_bias.copy(), "diagnostics": diagnostics}

    def rollout(self, model, initial, forcing, *, include_bias=True):
        """Use anchored state and bias dynamics with no future sensor updates."""
        state = np.array(initial, dtype=float, copy=True)
        bias = self.current_bias.copy() if include_bias else np.zeros(self.size)
        air = []
        for row in forcing:
            state, *_ = thermal_step(model, state, row, bias)
            air.append(state[0])
            bias *= self.forecast_persistence
        return np.asarray(air)
