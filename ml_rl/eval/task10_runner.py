"""Sequential, resumable simulator replay for the Task 10 training-only oracle."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time

for _thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_thread_variable] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits
from ml_rl.eval.physics_headroom import HeadroomObserver, meter_powers, meter_weights
from ml_rl.experiments.logger import compute_simulator_fingerprint, get_memory_stats_mb
from submissions.registry import compute_sha256


@dataclass(frozen=True)
class Case:
    building: str
    weather: str
    prefix: int
    hour: int
    weekday: int

    @property
    def identifier(self):
        return f"{self.building}/{self.weather}"


CASES = (
    Case("building_train_1", "fairbanks_1", 576, 6, 1),
    Case("building_train_1", "phoenix_5", 396, 15, 0),
    Case("building_train_2", "fairbanks_2", 288, 6, 0),
    Case("building_train_2", "phoenix_6", 396, 15, 0),
)
ACTIVE_STEPS = 18
TAIL_STEPS = 72
RANDOM_SEED = 42
OCCUPANCY_SEED = 17321
BASELINE_ID = "v_13_physics"
OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task10_local_oracle"
MIN_RAM_MIB = 250
V13_SOURCE_SHA256 = "3eabc07cac2f3ef11a4c66d16fa4aa7395db3dd1d7432f8a05883b5bc8f899e4"


def require_ram():
    available = get_memory_stats_mb()["system_avail_ram_mb"]
    if available is not None and available < MIN_RAM_MIB:
        raise MemoryError(f"{available:.0f} MiB available, need {MIN_RAM_MIB} MiB. Resume with --resume.")


def array_hash(*arrays):
    sha = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        sha.update(str((data.shape, data.dtype.str)).encode("ascii"))
        sha.update(data.tobytes(order="C"))
    return sha.hexdigest()


def write_checkpoint(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Cannot store {type(obj).__name__} in the oracle checkpoint")

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False, default=convert) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


@contextmanager
def replay_environment(config):
    gc.collect()
    require_ram()
    import gin
    from absl import logging
    from smart_buildings import evaluate

    logging.set_verbosity(logging.ERROR)
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(config / "config.gin"))
        gin.bind_parameter(
            "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", OCCUPANCY_SEED
        )
    env = evaluate.hybrid_action_environment.HybridActionEnvironment()
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        yield env, evaluate
    finally:
        env.close()
        del env
        gc.collect()


def checked_action(evaluate, action, spec):
    for key in ("continuous_action", "discrete_action"):
        if np.asarray(action[key]).dtype != spec[key].dtype:
            raise ValueError(f"{key} dtype must match the official action spec")
    cont, disc = np.asarray(action["continuous_action"]), np.asarray(action["discrete_action"])
    if not np.all(np.isfinite(cont)) or np.any(np.abs(cont) > 1.0):
        raise ValueError("Continuous command outside [-1, 1]")
    if np.any((disc != 0) & (disc != 1)):
        raise ValueError("Discrete command outside {0, 1}")
    return evaluate.validate_action(action, spec)


def advance(env, action):
    obs, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated or not np.isfinite(reward):
        raise RuntimeError("Simulator terminated early or produced a nonfinite reward")
    return obs, float(reward)


def observe_physics(env, zone_ids):
    sim = env.building.simulator
    zones = sim.building.get_zone_average_temps()
    return {
        "zone_air": np.asarray([zones[zone] for zone in zone_ids], dtype=np.float64),
        "tank_k": float(sim.hvac.hot_water_system.supply_water_temperature_sensor),
        "oat_k": float(sim.weather_controller.get_current_temp(sim.current_timestamp)),
        "timestamp": str(sim.current_timestamp),
    }


def snapshot(env, obs, zone_ids, step, stock_observer):
    state = observe_physics(env, zone_ids)
    grid = np.array(env.building.simulator.building.temp, copy=True)
    state.update(obs=np.array(obs, copy=True), thermal_grid=grid, step=step)
    state["hash"] = array_hash(obs, grid, [state["tank_k"], state["oat_k"]])
    state["building_stock_kwh"] = stock_observer.stock_kwh(env.building.simulator.building)
    return state


def state_report(state):
    return {
        "timestamp": state["timestamp"],
        "state_sha256": state["hash"],
        "tank_k": state["tank_k"],
        "building_stock_kwh": state["building_stock_kwh"],
        "zone_air": state["zone_air"].tolist(),
    }


def c_e_g(response):
    return np.array([
        -response.productivity_weight * response.normalized_productivity_regret,
        response.energy_cost_weight * response.normalized_energy_cost,
        response.carbon_emission_weight * response.normalized_carbon_emission,
    ])


def trace_step(env, step, zone_ids, action, before, info, response, cost, internal_gain):
    after = observe_physics(env, zone_ids)
    zone_info = [info.zone_reward_infos[zone] for zone in zone_ids]
    lo = np.array([z.heating_setpoint_temperature for z in zone_info])
    hi = np.array([z.cooling_setpoint_temperature for z in zone_info])
    air = np.array([z.zone_air_temperature for z in zone_info])
    occ = np.array([z.average_occupancy for z in zone_info])
    power = meter_powers(info)
    e, g = meter_weights(env.reward_function, info, response)
    reward_fn = env.reward_function
    knee = float(reward_fn._productivity_deviation_ref)
    max_productivity = reward_fn._max_productivity_personhour_usd
    min_productivity = reward_fn._min_productivity_personhour_usd
    occ_weight = occ / max(float(response.total_occupancy), 1e-15)
    weight = occ_weight * response.productivity_weight * max_productivity / (max_productivity - min_productivity)
    deviation = np.maximum(0.0, np.maximum(lo - air, air - hi))
    shortfall = np.where(deviation <= knee, deviation / knee, 1.0 + ((deviation - knee) / knee) ** 2)
    if not np.isclose(np.dot(weight, shortfall), cost[0], atol=1e-6):
        raise RuntimeError("Per-zone comfort reconstruction disagrees with official reward")
    return {
        "step": step,
        "continuous": action["continuous_action"].copy(),
        "discrete": action["discrete_action"].copy(),
        "zone_air_before": before["zone_air"],
        "zone_air_after": after["zone_air"],
        "comfort_air": air,
        "oat_before": before["oat_k"],
        "oat_after": after["oat_k"],
        "tank_before": before["tank_k"],
        "tank_after": after["tank_k"],
        "comfort_lo": lo,
        "comfort_hi": hi,
        "zone_occupancy": occ,
        "zone_comfort_weight": weight,
        "comfort_deviation_ref": knee,
        "internal_gain_w": np.asarray(internal_gain, dtype=np.float64).copy(),
        "electric_energy_weight": float(e[0]),
        "electric_carbon_weight": float(g[0]),
        "gas_energy_weight": float(e[1]),
        "gas_carbon_weight": float(g[1]),
        "measured_fan_w": float(power["fan"]),
        "measured_chiller_w": float(power["chiller"]),
        "measured_pump_w": float(power["pump"]),
        "measured_gas_w": float(power["boiler_gas"]),
        "measured_heat_pump_w": float(power["heat_pump"]),
        "C": float(cost[0]), "E": float(cost[1]), "G": float(cost[2]),
        "dt_s": (info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()) * 1e-9,
    }


def summarize_cost(costs):
    means = np.mean(costs, axis=0)
    return {"steps": len(costs), "score": float(np.sum(means)), **dict(zip("CEG", means.tolist()))}


def arm(case, config, *, baseline=None):
    started = time.perf_counter()
    with replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(BASELINE_ID, metadata, spec)
        zone_ids = tuple(z["room_id"] for z in policy.zones)
        obs, _ = env.reset()
        prefix = hashlib.sha256()
        for idx in range(case.prefix):
            if idx % 72 == 0:
                require_ram()
            action = checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = advance(env, action)
            prefix.update(array_hash(obs, action["continuous_action"], action["discrete_action"], [reward]).encode())
        stock = HeadroomObserver()
        stock.start(env)
        branch = snapshot(env, obs, zone_ids, case.prefix, stock)
        branch["prefix_sha256"] = prefix.hexdigest()
        hour, weekday = policy._decode_time(obs)
        if abs(hour - case.hour) > 0.01 or weekday != case.weekday:
            raise RuntimeError(f"{case.identifier}: unexpected branch time {hour:.4f} weekday {weekday}")
        diagnostics = None
        plan = None
        if baseline is not None:
            from ml_rl.eval.task10_oracle import solve_window

            if (branch["hash"], branch["prefix_sha256"]) != (
                baseline["branch"]["hash"], baseline["branch"]["prefix_sha256"],
            ):
                raise RuntimeError("Reset replay did not exactly reconstruct the baseline branch")
            plan, diagnostics = solve_window(policy, metadata, env, branch, baseline["trace"])
            if policy.step_count != case.prefix or snapshot(env, obs, zone_ids, case.prefix, stock)["hash"] != branch["hash"]:
                raise RuntimeError("Oracle must not advance or modify the live simulator")
            if len(plan) != ACTIVE_STEPS:
                raise ValueError(f"Oracle returned {len(plan)} actions, expected {ACTIVE_STEPS}")
        costs = []
        metered = []
        trace = []
        changed_actions = 0
        fallbacks_before_handback = 0
        handback = None
        for idx in range(ACTIVE_STEPS + TAIL_STEPS):
            active = idx < ACTIVE_STEPS
            if idx in (0, ACTIVE_STEPS, ACTIVE_STEPS + 36):
                require_ram()
            if idx == ACTIVE_STEPS:
                handback = snapshot(env, obs, zone_ids, case.prefix + idx, stock)
                fallbacks_before_handback = policy.action_fallbacks
                # Oracle actions do not pass through V13's action history. Reset only
                # the controller, identically in each arm, and retain the live plant.
                policy = benchmark.instantiate_policy(BASELINE_ID, metadata, spec)
            if active and plan is not None:
                scripted = plan[idx]
                action = checked_action(evaluate, scripted, spec)
                ref = baseline["trace"][idx]
                changed_actions += int(
                    not np.array_equal(action["continuous_action"], ref["continuous"])
                    or not np.array_equal(action["discrete_action"], ref["discrete"])
                )
            else:
                action = checked_action(evaluate, policy.get_action(obs), spec)
            before = observe_physics(env, zone_ids) if active and plan is None else None
            obs, reward = advance(env, action)
            info, response = env.get_reward_info_and_response()
            cost = c_e_g(response)
            if not np.all(np.isfinite(cost)) or not np.isclose(np.sum(cost), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(cost)
            seconds = (info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()) * 1e-9
            metered.append({name: power * seconds / 3.6e6 for name, power in meter_powers(info).items()})
            if before is not None:
                trace.append(trace_step(
                    env, case.prefix + idx, zone_ids, action, before, info, response, cost,
                    policy.hist_km1["q_int"],
                ))
        end = snapshot(env, obs, zone_ids, case.prefix + ACTIVE_STEPS + TAIL_STEPS, stock)
    return {
        "branch": branch, "handback": handback, "end": end, "trace": trace,
        "active": summarize_cost(costs[:ACTIVE_STEPS]),
        "continuation": summarize_cost(costs[ACTIVE_STEPS:]),
        "combined": summarize_cost(costs),
        "diagnostics": diagnostics, "changed_actions": changed_actions,
        "fallback_actions": fallbacks_before_handback + policy.action_fallbacks,
        "metered_kwh": {
            name: {device: float(sum(step[device] for step in samples)) for device in metered[0]}
            for name, samples in (("active", metered[:ACTIVE_STEPS]), ("continuation", metered[ACTIVE_STEPS:]))
        },
        "wall_seconds": time.perf_counter() - started,
    }


def terminal_delta(base, trial):
    zones = trial["zone_air"] - base["zone_air"]
    return {
        "tank_k": trial["tank_k"] - base["tank_k"],
        "building_stock_kwh": trial["building_stock_kwh"] - base["building_stock_kwh"],
        "max_abs_zone_air_k": float(np.max(np.abs(zones))),
        "max_abs_grid_k": float(np.max(np.abs(trial["thermal_grid"] - base["thermal_grid"]))),
    }


def run_case(case, config):
    baseline = arm(case, config)
    print(f"{case.identifier}: baseline completed, replaying branch", flush=True)
    candidate = arm(case, config, baseline=baseline)
    base_score, oracle_score = baseline["combined"]["score"], candidate["combined"]["score"]
    if candidate["changed_actions"] == 0:
        if baseline["combined"] != candidate["combined"] or baseline["end"]["hash"] != candidate["end"]["hash"]:
            raise RuntimeError("A plan identical to V13 must reproduce the control trajectory")
    return {
        "scenario": case.identifier,
        "prefix_steps": case.prefix,
        "branch": state_report(baseline["branch"]),
        "prefix_sha256": baseline["branch"]["prefix_sha256"],
        "baseline": {key: baseline[key] for key in ("active", "continuation", "combined", "wall_seconds", "fallback_actions", "metered_kwh")},
        "oracle": {key: candidate[key] for key in ("active", "continuation", "combined", "wall_seconds", "fallback_actions", "metered_kwh")},
        "improvement_percent": 100 * (base_score - oracle_score) / base_score if base_score > 0 else None,
        "changed_actions": candidate["changed_actions"],
        "invalid_actions": 0,
        "process_peak_rss_mib": get_memory_stats_mb()["peak_ram_mb"],
        "baseline_active_device_w": {
            name: float(np.mean([step[f"measured_{name}_w"] for step in baseline["trace"]]))
            for name in ("fan", "chiller", "pump", "gas")
        },
        "handback_delta_oracle_minus_baseline": terminal_delta(baseline["handback"], candidate["handback"]),
        "terminal_delta_oracle_minus_baseline": terminal_delta(baseline["end"], candidate["end"]),
        "diagnostics": candidate["diagnostics"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed paired cases with matching hashes")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("This protocol requires the released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    training = splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)
    allowed = {f"{item['building']}/{item['weather']}" for item in training}
    if not {case.identifier for case in CASES} <= allowed:
        raise ValueError("Every oracle case must be in training_set")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in CASES}
    v13 = benchmark.resolve_policy_metadata(BASELINE_ID)
    if v13["source_sha256"] != V13_SOURCE_SHA256:
        raise ValueError("V13 source does not match the frozen oracle baseline")
    eval_dir = Path(__file__).resolve().parent
    manifest = {
        "schema_version": 1, "split": "training_set", "workers": 1,
        "split_sha256": splits.splits_manifest_sha256(DEFAULT_SPLITS_PATH),
        "simulator_fingerprint": compute_simulator_fingerprint(),
        "policy_id": BASELINE_ID, "policy_source_sha256": v13["source_sha256"],
        "policy_config_sha256": v13["policy_config_sha256"],
        "random_seed": RANDOM_SEED, "occupancy_seed": OCCUPANCY_SEED,
        "active_steps": ACTIVE_STEPS, "tail_steps": TAIL_STEPS, "min_ram_mib": MIN_RAM_MIB,
        "runner_sha256": compute_sha256(Path(__file__), normalize_eol=True),
        "oracle_sha256": compute_sha256(eval_dir / "task10_oracle.py", normalize_eol=True),
        "equipment_sha256": compute_sha256(eval_dir / "task10_equipment.py", normalize_eol=True),
        "cases": [asdict(case) for case in CASES],
        "scenario_config_sha256": {
            identifier: {
                path.name: compute_sha256(path, normalize_eol=False)
                for path in sorted(config.iterdir()) if path.is_file()
            }
            for identifier, config in configs.items()
        },
        "controller_handback": "both arms reinitialize V13 controller; simulator remains live",
        "scope": "off-policy local diagnostic with recorded exogenous future; not a submission or a global bound",
    }
    state_path = OUTPUT / "checkpoint.json"
    if state_path.is_file():
        if not args.resume:
            parser.error(f"{state_path} already exists. Use --resume.")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            parser.error("Cannot resume across a source, scenario, or protocol change")
    else:
        state = {"manifest": manifest, "status": "running", "completed_pairs": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    write_checkpoint(state_path, state)
    try:
        for case in CASES:
            if case.identifier in state["completed_pairs"]:
                continue
            print(f"Starting {case.identifier} at step {case.prefix}", flush=True)
            result = run_case(case, configs[case.identifier])
            state["completed_pairs"][case.identifier] = result
            write_checkpoint(state_path, state)
            print(f"Completed {case.identifier}: {result['improvement_percent']!s}% "
                  f"with {result['changed_actions']} changed actions", flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        state["status"] = "paused"
        write_checkpoint(state_path, state)
        print(str(exc) or "Paused; completed pairs saved.", flush=True)
        return 2
    except Exception as exc:
        state["status"] = "failed"
        state["last_error"] = str(exc)
        write_checkpoint(state_path, state)
        raise
    state["status"] = "completed"
    write_checkpoint(state_path, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
