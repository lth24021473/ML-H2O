"""Training-only direct control oracle. Never imported by a submission policy."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from ml_rl.eval.task10_equipment import AIR_CAPACITY, OracleEquipment


MAX_ITERATIONS = 24
DISCRETE_ITERATIONS = 12
TRUST_RADIUS = 0.30  # Normalized action units around the V13 trajectory.
GRAD_SCALE = 10000.0
COMPLEX_STEP = 1e-20


def positive(value):
    return np.where(value.real > 0.0, value, 0.0)


def positive_huber(value, width):
    return np.where(value.real < width, positive(value) ** 2 / (2.0 * width), value - width / 2.0)


class ShootingProblem:
    """Eliminate 3R3C shooting constraints by propagation and differentiate locally."""

    def __init__(self, policy, equipment, warmup_state, trace):
        self.equipment = equipment
        self.trace = trace
        self.zones = policy.num_zones
        self.n_state = 3 * self.zones + 1
        self.continuous = np.stack([row["continuous"] for row in trace]).astype(float)
        self.discrete = np.stack([row["discrete"] for row in trace]).copy()
        self.dt = float(trace[0]["dt_s"])
        if any(float(row["dt_s"]) != self.dt for row in trace):
            raise ValueError("The direct oracle requires a fixed simulation interval")

        self.adj = csr_matrix(policy.adj_g)
        self.ca_dt = policy.c_air / self.dt
        self.g_m, self.gamma_m, self.k_base = policy._implicit_coeffs()
        _, self.g_e, self.g_o, self.alpha_e, self.beta_e, self.gamma_o, self.has_wall = policy._ext_coeffs()
        self.thermal_capacity = np.r_[policy.c_air, policy.c_mass, np.where(
            self.has_wall, policy.zone_ext_area * 1.65e5, 0.0,
        )]
        self.initial = np.r_[warmup_state["zone_air"], policy.t_mass_est, policy.te_est, warmup_state["tank_k"]]
        zero_correction = np.zeros_like(self.initial)
        self.biases = []
        self.baseline_states = [self.initial]
        predictions = []
        self.oat = np.array([row["oat_before"] for row in trace], dtype=float)
        self.oat_next = np.array([row["oat_after"] for row in trace], dtype=float)
        self.heat_gain = np.stack([np.broadcast_to(row.get("internal_gain_w", 0.0), self.zones) for row in trace])
        self.heat_gain += policy.q_bias
        self.low = np.stack([np.broadcast_to(row["comfort_lo"], self.zones) for row in trace])
        self.high = np.stack([np.broadcast_to(row["comfort_hi"], self.zones) for row in trace])
        self.comfort = np.stack([np.broadcast_to(row["zone_comfort_weight"], self.zones) for row in trace])
        self.comfort_ref = np.array([row.get("comfort_deviation_ref", 5.0) for row in trace])
        self.electric = np.array([row["electric_energy_weight"] + row["electric_carbon_weight"] for row in trace])
        self.gas = np.array([row["gas_energy_weight"] + row["gas_carbon_weight"] for row in trace])
        self.heating = float(self.oat.mean()) < float(self.low.mean())
        self.terminal_thermal_weight = float(self.gas[-1] if self.heating else self.electric[-1] / 3.5)
        self.tank_capacity = 0.0 if equipment.is_heat_pump else equipment.tank_capacity

        for k, row in enumerate(trace):
            x, d = self.continuous[k], self.discrete[k]
            state = self.baseline_states[-1]
            raw, _ = self.advance(k, state, x, d, zero_correction)
            correction = zero_correction.copy()
            correction[:self.zones] = np.asarray(row["zone_air_after"]) - raw[:self.zones]
            correction[-1] = float(row["tank_after"]) - raw[-1]
            anchored, anchored_watts = self.advance(k, state, x, d, correction)
            self.biases.append(correction)
            self.baseline_states.append(anchored)
            predictions.append(anchored_watts)
        self.terminal_reference = self.baseline_states[-1]
        self.meter_predictions = np.asarray(predictions)

    def advance(self, k, state, action, discrete, correction):
        z = self.zones
        air, mass, wall = state[..., :z], state[..., z:2*z], state[..., 2*z:3*z]
        flow, sat, reheat, fan, pump, gas, tank_next, aux = self.equipment.predict(
            action, discrete, air, self.oat[k], state[..., -1],
        )
        air_g = AIR_CAPACITY * flow
        air_next = (
            self.ca_dt * air + self.g_m * mass + self.g_e * wall + self.g_o * self.oat[k]
            + (self.adj @ air.T).T + self.heat_gain[k] + reheat + air_g * sat
        ) / (self.k_base + air_g) + correction[:z]
        mass_next = (1.0 - self.gamma_m) * mass + self.gamma_m * air_next
        wall_next = np.where(
            self.has_wall, self.alpha_e * air_next + self.beta_e * wall + self.gamma_o * self.oat[k], air_next,
        )
        tank_next = tank_next + correction[-1]
        chiller = self.equipment.chiller(aux, air_next, self.oat_next[k])
        heat_pump = self.equipment.heat_pump(aux, self.oat_next[k])
        after = np.concatenate((air_next, mass_next, wall_next, tank_next[..., None]), axis=-1)
        return after, (fan, chiller, pump, gas, heat_pump)

    def stage(self, k, state, action, discrete):
        after, (fan, chiller, pump, gas, heat_pump) = self.advance(k, state, action, discrete, self.biases[k])
        air = after[..., :self.zones]
        deviation = (positive(self.low[k] - air) + positive(air - self.high[k])) / self.comfort_ref[k]
        regret = np.where(deviation.real <= 1.0, deviation, 1.0 + (deviation - 1.0) ** 2)
        loss = regret @ self.comfort[k] + self.electric[k] * (fan + chiller + pump + heat_pump) + self.gas[k] * gas
        return after, loss

    def terminal_value(self, state):
        delta = state - self.terminal_reference
        bad_direction = -1.0 if self.heating else 1.0
        building_debt = positive_huber(bad_direction * delta[..., :-1], 0.02) @ self.thermal_capacity
        tank_debt = self.tank_capacity * positive_huber(-delta[..., -1], 0.02)
        return (self.terminal_thermal_weight * building_debt + self.gas[-1] * tank_debt) / self.dt

    def rollout(self, controls, schedule):
        states = [self.initial]
        loss = 0.0
        for k, (action, discrete) in enumerate(zip(controls, schedule)):
            after, step_loss = self.stage(k, states[-1], action, discrete)
            states.append(after)
            loss += step_loss
        return states, loss, self.terminal_value(states[-1])

    def objective(self, controls_flat, schedule):
        controls = controls_flat.reshape(self.continuous.shape)
        states, operating, terminal = self.rollout(controls, schedule)
        terminal_inputs = states[-1].astype(complex) + COMPLEX_STEP * 1j * np.eye(self.n_state)
        adjoint = self.terminal_value(terminal_inputs).imag / COMPLEX_STEP
        gradient = np.zeros_like(controls)
        for k in range(len(controls) - 1, -1, -1):
            # The full trajectory Jacobian need not be assembled. Each complex
            # row differentiates an active smooth branch of one equipment/3R3C step.
            variables = np.r_[states[k], controls[k]]
            perturbed = variables.astype(complex) + COMPLEX_STEP * 1j * np.eye(len(variables))
            after, loss = self.stage(k, perturbed[:, :self.n_state], perturbed[:, self.n_state:], schedule[k])
            derivative = (loss.imag + after.imag @ adjoint) / COMPLEX_STEP
            adjoint, gradient[k] = derivative[:self.n_state], derivative[self.n_state:]
        return float(operating + terminal), gradient.ravel()

    def fidelity(self):
        meter_fields = ("measured_fan_w", "measured_chiller_w", "measured_pump_w", "measured_gas_w", "measured_heat_pump_w")
        report = {
            "air_correction_rmse_k": float(np.sqrt(np.mean(np.square(np.array(self.biases)[:, :self.zones])))),
            "tank_correction_rmse_k": float(np.sqrt(np.mean(np.square(np.array(self.biases)[:, -1])))),
        }
        for name, predicted in zip(meter_fields, self.meter_predictions.T):
            if all(name in row for row in self.trace):
                measured = np.array([row[name] for row in self.trace])
                report[name + "_rmse"] = float(np.sqrt(np.mean((predicted - measured)**2)))
        return report


def optimize_continuous(problem, schedule, warm, maxiter):
    """Bounded sequential quadratic approximations of the condensed NLP."""
    original = problem.continuous
    lower = np.maximum(-1.0, np.minimum(original, warm) - TRUST_RADIUS)
    upper = np.minimum(1.0, np.maximum(original, warm) + TRUST_RADIUS)

    def loss_and_grad(flat_controls):
        objective, gradient = problem.objective(flat_controls, schedule)
        return GRAD_SCALE * objective, GRAD_SCALE * gradient

    sol = minimize(
        loss_and_grad, warm.ravel(), method="L-BFGS-B", jac=True,
        bounds=list(zip(lower.ravel(), upper.ravel())),
        options={"maxiter": maxiter, "maxls": 16, "ftol": 1e-9, "gtol": 1e-5, "maxcor": 8},
    )
    result = sol.x.reshape(warm.shape)
    _, cost_warm, debt_warm = problem.rollout(warm, schedule)
    _, operating, terminal = problem.rollout(result, schedule)
    keep_iterate = np.isfinite(operating + terminal) and operating + terminal <= cost_warm + debt_warm
    return (result if keep_iterate else warm), {
        "solver_success": bool(sol.success), "solver_status": int(sol.status), "solver_message": str(sol.message),
        "iterations": int(sol.nit), "objective_evaluations": int(sol.nfev), "accepted_finite_iterate": bool(keep_iterate),
    }


def solve_window(policy, metadata, env, warmup_state, trace):
    """Pick a local candidate by surrogate score before a fresh actual replay."""
    started = time.perf_counter()
    equipment = OracleEquipment(policy, env)
    problem = ShootingProblem(policy, equipment, warmup_state, trace)
    original = problem.continuous
    schedule = problem.discrete
    _, reference, reference_debt = problem.rollout(original, schedule)
    warm = np.stack([equipment.flow_preserving_seed(x, d) for x, d in zip(original, schedule)])
    solution, solver = optimize_continuous(problem, schedule, warm, MAX_ITERATIONS)
    _, opex, debt = problem.rollout(solution, schedule)
    selected = (solution, schedule, opex, debt, "v13_discrete_schedule")
    if opex + debt >= reference + reference_debt:
        selected = (original, schedule, reference, reference_debt, "v13_reference")

    # Explore a finite set of short AHU interruptions. Only refine the best
    # modeled switch; all competing final plans still require actual replay.
    best_switch = None
    best_switch_value = float(opex + debt)
    trials = 0
    for k in range(0, len(trace) - 1, 3):
        for ctrl in policy.ahu_controllers:
            channel = ctrl["run_discrete_idx"]
            if not schedule[k:k + 2, channel].all():
                continue
            alternate = schedule.copy()
            alternate[k:k + 2, channel] = 0
            _, candidate_cost, candidate_debt = problem.rollout(solution, alternate)
            trials += 1
            if candidate_cost + candidate_debt < best_switch_value:
                best_switch, best_switch_value = alternate, float(candidate_cost + candidate_debt)

    switch_solver = None
    if best_switch is not None:
        switch_solution, switch_solver = optimize_continuous(problem, best_switch, solution, DISCRETE_ITERATIONS)
        _, switch_cost, switch_debt = problem.rollout(switch_solution, best_switch)
        if switch_cost + switch_debt < selected[2] + selected[3]:
            selected = (switch_solution, best_switch, switch_cost, switch_debt, "local_ahu_off_window")

    controls, on_off, operating, terminal, schedule_name = selected
    actions = [{"continuous_action": x.astype(np.float32), "discrete_action": d.astype(np.int32)}
               for x, d in zip(controls, on_off)]
    return actions, {
        "method": "condensed_direct_shooting_with_bounded_quasi_newton_and_active_branch_adjoint",
        "window_steps": len(trace), "iteration_budget": [MAX_ITERATIONS, DISCRETE_ITERATIONS],
        "trust_radius_normalized": TRUST_RADIUS,
        "baseline_model_operating_loss": float(reference), "candidate_model_operating_loss": float(operating),
        "candidate_model_terminal_penalty": float(terminal),
        "selected_schedule": schedule_name, "discrete_interruptions_screened": trials,
        "selected_discrete_changes": int(np.count_nonzero(on_off != schedule)),
        "baseline_model_fidelity": problem.fidelity(), "continuous_solver": solver,
        "alternate_schedule_solver": switch_solver, "solve_seconds": time.perf_counter() - started,
    }
