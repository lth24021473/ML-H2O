"""Compare reduced thermal forecasts on fixed, training-only V13 trajectories."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from ml_rl.eval import task10_runner as replay

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task12_geometry, task12_thermal
from ml_rl.experiments.logger import compute_simulator_fingerprint, get_memory_stats_mb
from smart_buildings.smart_control.simulator import constants
from submissions.registry import compute_sha256


OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task12_open_loop/checkpoint.json"
TASK10_EVIDENCE = REPO_ROOT / "ml_rl/eval/evidence/task100_oracle_screen.json"
CASES = (
    replay.CASES[0],  # First occupied morning, January 3 at 06:00.
    replay.CASES[3],  # First occupied afternoon, August 28 at 15:00.
    replay.Case("building_train_1", "denver_7", 360, 12, 0),  # September 25 at noon.
)
STEPS = 36
HORIZONS = (1, 6, 12, 36)
VARIANTS = ("baseline", "coupled", "wall")


class RealizedForcing:
    """Read actual thermal inputs just before the official finite difference step."""

    def __init__(self, sim, zones):
        self.sim = sim
        self.step = sim.finite_differences_timestep
        self.zone_cells = []
        vav_columns = {name: idx for idx, name in enumerate(sim._coupled_vavs)}
        self.columns = []
        for zone in zones:
            room, vav = zone["room_id"], zone["vav_id"]
            # Multiple zones served by one VAV introduce air-side coupling
            # across rooms. The realized forcing lane assumes a single room.
            if tuple(sim.hvac.get_zones_for_vav(vav)) != (room,):
                raise ValueError(f"{vav} does not serve exactly one room: {room}")
            self.zone_cells.append(tuple(np.asarray(sim.building.room_dict[room]).T))
            self.columns.append(vav_columns[vav])
        if len(set(self.columns)) != len(vav_columns) or len(set(self.columns)) != len(zones):
            raise ValueError("V13 zones do not cover the official simulator VAVs exactly")
        self.zero = np.zeros(len(zones), dtype=np.float64)
        self.rows = []

    def __call__(
        self, *, ambient_temperature, convection_coefficient,
        air_side_conductance=None, supply_temperature=None,
    ):
        if air_side_conductance is None or supply_temperature is None:
            raise ValueError("Missing realized air-side forcing")
        # Before the step, input_q includes reheat, equipment, lighting and
        # occupants. After the step, it also includes the implicit air term.
        q_total = np.array([self.sim.building.input_q[index].sum() for index in self.zone_cells])
        self.rows.append({
            "oat": float(ambient_temperature),
            "convection_coefficient": float(convection_coefficient),
            "q_int": q_total,
            "q_rh": self.zero,
            "g_air": np.asarray(air_side_conductance)[self.columns].copy(),
            "t_sup": np.asarray(supply_temperature)[self.columns].copy(),
            "q_bias": self.zero,
        })
        return self.step(
            ambient_temperature=ambient_temperature,
            convection_coefficient=convection_coefficient,
            air_side_conductance=air_side_conductance,
            supply_temperature=supply_temperature,
        )


def errors(prediction, truth):
    prediction = np.asarray(prediction)
    if prediction.shape != truth.shape or not np.all(np.isfinite(prediction)):
        raise ValueError("Forecast must return finite air temperatures of shape [36, zones]")
    delta = prediction - truth
    summary = {}
    for horizon in HORIZONS:
        end = delta[horizon - 1]
        through = delta[:horizon]
        summary[str(horizon)] = {
            "mae_k": float(np.mean(np.abs(end))),
            "rmse_k": float(np.sqrt(np.mean(np.square(end)))),
            "bias_k": float(np.mean(end)),
            "max_abs_k": float(np.max(np.abs(end))),
            "cumulative_mae_k": float(np.mean(np.abs(through))),
        }
    return summary


def force_difference(causal, realized):
    g_causal = np.stack([row["g_air"] for row in causal])
    g_real = np.stack([row["g_air"] for row in realized])
    t_causal = np.stack([row["t_sup"] for row in causal])
    t_real = np.stack([row["t_sup"] for row in realized])
    q_causal = np.stack([row["q_int"] + row["q_rh"] + row["q_bias"] for row in causal])
    q_real = np.stack([row["q_int"] for row in realized])
    flow_weight = np.sum(g_real)
    return {
        "oat_mae_k": float(np.mean([abs(c["oat"] - r["oat"]) for c, r in zip(causal, realized)])),
        "air_conductance_mae_w_per_k": float(np.mean(np.abs(g_causal - g_real))),
        "supply_temperature_flow_weighted_mae_k": (
            float(np.sum(g_real * np.abs(t_causal - t_real)) / flow_weight) if flow_weight > 0 else None
        ),
        "non_air_forcing_mae_w": float(np.mean(np.abs(q_causal - q_real))),
        "realized_active_air_steps": int(np.count_nonzero(np.any(g_real > 0, axis=1))),
    }


def capacity_audit(sim, zone_cells, zone_areas, v13):
    solver = sim._solver
    dt = sim.time_step_sec
    grid_shape = sim.building.temp.shape
    grid_air = np.zeros(grid_shape, dtype=np.float64)
    grid_mass = np.zeros(grid_shape, dtype=np.float64)
    grid_air.flat[solver._solved] = dt * solver._capacitance_rate
    # The eliminated diagonal is (Cm/dt) * G / (Cm/dt + G).
    # Dividing by the mass update gain recovers Cm/dt for active mass nodes.
    mass = np.divide(
        dt * solver._mass_coupling, solver._mass_gained,
        out=np.zeros_like(solver._mass_gained), where=solver._mass_gained > 0.0,
    )
    grid_mass.flat[solver._solved] = mass

    def summarize(field, estimate):
        nominal = np.asarray(estimate, dtype=float)
        measured = np.array([field[indices].sum() for indices in zone_cells])
        return {
            "fd_sum_j_per_k": float(np.sum(measured)),
            "v13_sum_j_per_k": float(np.sum(nominal)),
            "fd_median_j_per_k_m2": float(np.median(measured / zone_areas)),
            "v13_median_j_per_k_m2": float(np.median(nominal / zone_areas)),
        }

    return {
        "room_air": summarize(grid_air, v13["c_air"]),
        "room_interior_mass": summarize(grid_mass, v13["c_mass"]),
        "fd_exterior_wall_sum_j_per_k": float(np.sum(grid_air[
            sim.building._exterior_walls == constants.EXTERIOR_WALL_VALUE_IN_FUNCTION
        ])),
        "fd_interior_wall_sum_j_per_k": float(np.sum(grid_air[
            sim.building._interior_walls == constants.INTERIOR_WALL_VALUE_IN_FUNCTION
        ])),
        "v13_exterior_wall_sum_j_per_k": float(np.sum(v13["zone_ext_area"][v13["zone_ext_area"] > 0.1] * 1.65e5)),
        "geometry_exterior_wall_sum_j_per_k": float(np.sum(v13["wall_capacity"][v13["zone_ext_area"] > 0.1])),
        "geometry_capacity_changed_zones": int(np.count_nonzero(~np.isclose(
            v13["wall_capacity"], np.maximum(1.0, v13["zone_ext_area"] * 1.65e5), rtol=0.0, atol=1e-6,
        ))),
        "modeled_interior_wall_edges": int(np.count_nonzero(np.triu(v13["adj_g"], 1))),
        "median_artificial_interzone_capacity_fraction_of_air": float(np.median(
            dt * v13["adj_g"].sum(axis=1) / v13["c_air"],
        )),
        "simulator_solved_cv_count": len(solver._solved),
    }


def run_window(case, config, cached):
    started = time.perf_counter()
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        prefix = hashlib.sha256()
        for idx in range(case.prefix):
            if idx % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
            prefix.update(digest.encode())
        prefix_digest = prefix.hexdigest()

        sim = env.building.simulator
        room_ids = [zone["room_id"] for zone in policy.zones]
        state = replay.observe_physics(env, room_ids)
        state_digest = replay.array_hash(obs, sim.building.temp, [state["tank_k"], state["oat_k"]])
        hour, weekday = policy._decode_time(obs)
        if abs(hour - case.hour) > 0.01 or weekday != case.weekday:
            raise RuntimeError(f"{case.identifier}: unexpected anchor clock {hour:.4f}/{weekday}")
        if cached is not None and (
            prefix_digest != cached["prefix_sha256"] or state_digest != cached["branch"]["state_sha256"]
        ):
            raise RuntimeError(f"{case.identifier}: baseline replay differs from Task 10")

        realized = RealizedForcing(sim, policy.zones)
        actual, ledger, costs = [], [], []
        with patch.object(sim, "finite_differences_timestep", realized):
            for idx in range(STEPS):
                action = replay.checked_action(evaluate, policy.get_action(obs), spec)
                if idx == 0:
                    # get_action advances the causal observer to the anchor
                    # observation, but the simulator has yet to apply its action.
                    initial_model = task12_thermal.snapshot(policy)
                    frozen_bias = policy.q_bias.copy()
                hist = policy.hist_km1
                row = {key: np.array(hist[key], copy=True) for key in ("q_int", "g_air", "t_sup", "q_rh")}
                row["oat"] = float(hist["oat"])
                row["q_bias"] = frozen_bias
                ledger.append(row)
                obs, reward = replay.advance(env, action)
                _, response = env.get_reward_info_and_response()
                cost = replay.c_e_g(response)
                if not np.all(np.isfinite(cost)) or not np.isclose(np.sum(cost), -reward, atol=1e-6):
                    raise RuntimeError("Official reward decomposition mismatch")
                costs.append(cost)
                actual.append(replay.observe_physics(env, room_ids)["zone_air"])
        if len(realized.rows) != STEPS:
            raise RuntimeError("Expected exactly one thermal forcing record per step")
        if cached is not None:
            reference = cached["baseline"]["active"]
            fresh = replay.summarize_cost(costs[:reference["steps"]])
            if not all(np.isclose(fresh[key], reference[key], rtol=0.0, atol=1e-12) for key in "CEG"):
                raise RuntimeError(f"{case.identifier}: baseline 18-step costs differ from Task 10")
        zone_areas = np.array([len(indices[0]) for indices in realized.zone_cells], dtype=float)
        zone_areas *= (sim.building.cv_size_cm / 100.0) ** 2
        capacities = capacity_audit(sim, realized.zone_cells, zone_areas, initial_model)
        realized_rows = realized.rows
    del env, sim, realized
    simulator_wall_seconds = time.perf_counter() - started

    truth = np.stack(actual)
    scores = {}
    for lane, forcing in (("v13_ledger", ledger), ("realized", realized_rows)):
        scores[lane] = {}
        for variant in VARIANTS:
            prediction, balance = task12_thermal.forecast(
                initial_model, forcing, variant=variant, return_balance=True,
            )
            scores[lane][variant] = {
                **errors(prediction, truth),
                "energy_balance": {
                    "max_abs_w": float(np.max(np.abs(balance))),
                    "rms_w": float(np.sqrt(np.mean(np.square(balance)))),
                },
            }
    return {
        "scenario": case.identifier,
        "anchor_timestamp": state["timestamp"],
        "anchor_step": case.prefix,
        "prefix_sha256": prefix_digest,
        "branch_state_sha256": state_digest,
        "matches_task10_reference": True if cached is not None else None,
        "zones": len(room_ids), "ahus": policy.num_ahus,
        "zone_area_m2": {
            "min": float(min(zone_areas)), "median": float(np.median(zone_areas)), "max": float(max(zone_areas)),
        },
        "room_capacity_audit": capacities,
        "local_wall_observability": task12_thermal.local_wall_observability(initial_model),
        "forecast_steps": STEPS,
        "metrics": scores,
        "forcing_mismatch": force_difference(ledger, realized_rows),
        "baseline_score_context": replay.summarize_cost(costs),
        "invalid_actions": 0,
        "policy_fallback_actions": policy.action_fallbacks,
        "simulator_wall_seconds": simulator_wall_seconds,
        "wall_seconds": time.perf_counter() - started,
        "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
    }


def manifest_for(configs):
    v13 = benchmark.resolve_policy_metadata(replay.BASELINE_ID)
    if v13["source_sha256"] != replay.V13_SOURCE_SHA256:
        raise ValueError("V13 source does not match the frozen baseline")
    paths = tuple(Path(module.__file__) for module in (replay, task12_geometry, task12_thermal)) + (Path(__file__),)
    return {
        "schema_version": 1, "split": "training_set", "workers": 1,
        "split_sha256": splits.splits_manifest_sha256(DEFAULT_SPLITS_PATH),
        "simulator_fingerprint": compute_simulator_fingerprint(),
        "policy_id": replay.BASELINE_ID,
        "policy_sha256": v13["source_sha256"], "policy_config_sha256": v13["policy_config_sha256"],
        "random_seed": replay.RANDOM_SEED, "occupancy_seed": replay.OCCUPANCY_SEED,
        "min_ram_mib": replay.MIN_RAM_MIB, "cases": [asdict(case) for case in CASES],
        "steps": STEPS, "horizons": list(HORIZONS), "variants": list(VARIANTS),
        "sources": {path.name: compute_sha256(path) for path in paths},
        "task10_reference_sha256": compute_sha256(TASK10_EVIDENCE),
        "configs": {
            identifier: {
                path.name: compute_sha256(path, normalize_eol=False)
                for path in sorted(config.iterdir()) if path.is_file()
            }
            for identifier, config in configs.items()
        },
        "weather_csv": {
            station: compute_sha256(REPO_ROOT / f"smart_buildings/weather/csv/{station}.csv")
            for station in sorted({case.weather.rsplit("_", 1)[0] for case in CASES})
        },
        "initialization": "same frozen causal V13 air, mass, exterior, and parameters for all forecasts",
        "scope": "offline forecast replay with two recorded forcing sequences and no observation corrections",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed windows with matching protocol")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The audit requires the released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    allowed = {
        f"{row['building']}/{row['weather']}"
        for row in splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)
    }
    if not {case.identifier for case in CASES} <= allowed:
        raise ValueError("Every open-loop case must belong to training_set")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in CASES}
    manifest = manifest_for(configs)
    cached = json.loads(TASK10_EVIDENCE.read_text(encoding="utf-8"))["completed_pairs"]
    if OUTPUT.exists():
        if not args.resume:
            parser.error(f"{OUTPUT} already exists. Use --resume.")
        result = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if result["manifest"] != manifest:
            parser.error("Cannot resume across source, scenario, or protocol changes")
    else:
        result = {"manifest": manifest, "completed_windows": {}}
    result["status"] = "running"
    result.pop("last_error", None)
    replay.write_checkpoint(OUTPUT, result)

    try:
        for case in CASES:
            if case.identifier in result["completed_windows"]:
                continue
            print(f"Starting {case.identifier}, anchor {case.prefix}, {STEPS} forecast steps", flush=True)
            window = run_window(case, configs[case.identifier], cached.get(case.identifier))
            result["completed_windows"][case.identifier] = window
            replay.write_checkpoint(OUTPUT, result)
            med = window["metrics"]["realized"]
            print(f"Completed {case.identifier}: realized 36-step MAE "
                  + ", ".join(f"{variant}={med[variant]['36']['mae_k']:.4f} K" for variant in VARIANTS), flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        result["status"] = "paused"
        replay.write_checkpoint(OUTPUT, result)
        print(str(exc) or "Paused; completed forecast windows saved.", flush=True)
        return 2
    except Exception as exc:
        result["status"] = "failed"
        result["last_error"] = str(exc)
        replay.write_checkpoint(OUTPUT, result)
        raise
    result["status"] = "completed"
    replay.write_checkpoint(OUTPUT, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
