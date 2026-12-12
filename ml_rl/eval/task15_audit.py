"""Attribute device limits and selected V13 actions in fixed training windows."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
from ml_rl.eval import benchmark, physics_headroom, splits, task12_open_loop as prior
from ml_rl.eval import task10_equipment, task13_replay
from ml_rl.experiments.logger import get_memory_stats_mb
from submissions.registry import compute_sha256


OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task15_audit/checkpoint.json"
REFERENCE = REPO_ROOT / "ml_rl/eval/evidence/task120_open_loop.json"
CASES = (*prior.CASES, replay.Case("building_train_1", "singapore_8", 396, 15, 0))
STEPS = 36
DT_S = 300.0
J_PER_KWH = 3.6e6
AIR_CP = task10_equipment.AIR_CAPACITY
COOLING_COP_V13 = 3.5
FAN_EFFICIENCY_V13 = 0.90


class Statistics:
    """Summarize unit-explicit measurements without persisting raw trajectories."""

    def __init__(self):
        self.values = defaultdict(list)
        self.limits = defaultdict(lambda: [0, 0])

    def set(self, name, values):
        vector = np.asarray(values, dtype=float).ravel()
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"Nonfinite device telemetry in {name}")
        if len(vector):
            self.values[name].append(vector.copy())

    def mark(self, name, mask):
        flags = np.asarray(mask, dtype=bool)
        self.limits[name][0] += int(np.count_nonzero(flags))
        self.limits[name][1] += int(flags.size)

    def summarize(self):
        values = {}
        for name, series in self.values.items():
            x = np.concatenate(series)
            values[name] = {
                "samples": len(x), "mean": float(np.mean(x)), "abs_mean": float(np.mean(np.abs(x))),
                "p95_abs": float(np.percentile(np.abs(x), 95)), "max_abs": float(np.max(np.abs(x))),
            }
        limits = {
            name: {"at_limit": on, "eligible": total, "fraction": on / total if total else None}
            for name, (on, total) in self.limits.items()
        }
        return {"measurements": values, "limits": limits}


def selected_ahu(policy, original, results):
    """Observe the selected solution without changing V13's candidate search."""
    def call(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat):
        idx = ctrl["zone_indices"]
        pre_air = policy.t_air_est[idx]
        previous_flow = policy.prev_zone_f_act[idx]
        old_sum = float(np.sum(previous_flow))
        seed_return = (
            float(previous_flow @ pre_air / old_sum)
            if old_sum > 1e-4 else float(np.mean(pre_air)) if len(idx) else 294.0
        )
        subject = original(ctrl, oat_k, water_temp_now, ctx, w_elec, w_heat)
        flow = np.asarray(subject["f_act"])
        f_sum = float(flow.sum())
        selected_return = float(flow @ pre_air / f_sum) if f_sum > 1e-6 else seed_return
        recirc = subject["recirc"]
        seed_mix = recirc * seed_return + (1 - recirc) * oat_k
        selected_mix = recirc * selected_return + (1 - recirc) * oat_k
        command = subject["t_sup_cmd"]
        results[ctrl["ahu_id"]] = {
            "run": bool(subject["run"]), "context": ctx["mode"],
            "flow": f_sum, "seed_sat": min(command, seed_mix),
            "flow_corrected_sat": min(command, selected_mix),
            "controller_sat": subject["t_sup_actual"],
            "return_delta": selected_return - seed_return,
            "fan_w": f_sum * subject["p_static"] * (2 - recirc) / FAN_EFFICIENCY_V13,
            "initial_chiller_w": AIR_CP * f_sum * max(0.0, selected_mix - command) / COOLING_COP_V13,
        }
        return subject
    return call


def thermal_state(env, obs, room_ids, step, headroom):
    state = replay.snapshot(env, obs, room_ids, step, headroom)
    sim = env.building.simulator
    solver = sim._solver
    mass_j_per_k = np.divide(
        sim.time_step_sec * solver._mass_coupling, solver._mass_gained,
        out=np.zeros_like(solver._mass_gained), where=solver._mass_gained > 0,
    )
    result = replay.state_report(state)
    result["interior_mass_stock_kwh"] = float(mass_j_per_k @ (solver._mass_temp - 273.15) / J_PER_KWH)
    return result


def record_devices(stats, ahus, vavs, equipment, hws, action, selected, row, before, after):
    for ahu in ahus:
        planned = selected[ahu.device_id()]
        if not planned["run"]:
            stats.mark("ahu_has_positive_flow_while_off", ahu.air_flow_rate > 1e-4)
            continue
        pressure = ahu.supply_air_static_pressure_setpoint
        stats.mark("ahu_pressure_at_minimum", abs(pressure - ahu._min_supply_air_static_pressure) <= 1e-3)
        stats.mark("ahu_pressure_at_command_maximum", abs(pressure - equipment.pressure_range[1]) <= 1e-3)
        stats.mark("ahu_return_fraction_at_maximum", abs(ahu.recirculation - ahu._max_recirculation) <= 1e-5)
        stats.mark("ahu_flow_at_capacity", ahu.air_flow_rate >= ahu.max_air_flow_rate - 1e-5)
        stats.mark("ahu_sat_command_at_minimum", abs(ahu.supply_air_temperature_setpoint - equipment.sat_range[0]) <= 1e-4)
        stats.mark("ahu_sat_command_at_maximum", abs(ahu.supply_air_temperature_setpoint - equipment.sat_range[1]) <= 1e-4)
        delta_sat = planned["flow_corrected_sat"] - planned["seed_sat"]
        stats.mark("ahu_seed_sat_change_gt_0p05_k", abs(delta_sat) > 0.05)
        stats.mark("ahu_seed_sat_change_gt_0p20_k", abs(delta_sat) > 0.20)
        stats.set("seed_to_flow_corrected_sat_k", delta_sat)
        stats.set("seed_to_flow_corrected_return_k", planned["return_delta"])
        stats.set("controller_to_flow_corrected_sat_k", planned["flow_corrected_sat"] - planned["controller_sat"])
        stats.set("selected_ahu_minus_actual_flow_m3_s", planned["flow"] - ahu.air_flow_rate)

    active = np.array([selected[vav.air_handler.device_id()]["run"] for vav in vavs])
    flowing = row["g_air"] > 0.05
    use = active & flowing
    for idx, vav in enumerate(vavs):
        if not use[idx]:
            continue
        stats.mark("vav_damper_at_minimum", abs(vav.damper_setting - vav.min_damper_setting) <= 1e-5)
        stats.mark("vav_damper_at_maximum", abs(vav.damper_setting - 1.0) <= 1e-5)
        stats.mark("vav_reheat_valve_at_maximum", abs(vav.reheat_valve_setting - 1.0) <= 1e-5)
        stats.mark("vav_reheat_valve_closed", vav.reheat_valve_setting <= 1e-5)
        # Compare to the actual VAV discharge cap from its installed model.
        if "measured_reheat_w" in row and row["measured_reheat_w"][idx] > 1e-5:
            discharge = row["t_sup"][idx] + row["measured_reheat_w"][idx] / row["g_air"][idx]
            stats.mark("vav_heating_discharge_at_maximum", abs(discharge - equipment.discharge_max[idx]) <= 1e-4)
    if action["discrete_action"][equipment.plant_idx]:
        pressure = hws.differential_pressure_setpoint
        setpoint = hws.supply_water_temperature_setpoint
        stats.mark("water_pressure_at_command_maximum", abs(pressure - equipment.dp_range[1]) <= 1e-5)
        stats.mark("water_temperature_command_at_maximum", abs(setpoint - equipment.water_range[1]) <= 1e-4)
        stats.set("tank_command_minus_delivered_k", setpoint - after["tank_k"])
    if not equipment.is_heat_pump:
        max_rise = equipment.tank_heat_per_second * DT_S / equipment.tank_capacity
        stats.mark("boiler_temperature_rise_at_limit", after["tank_k"] - before["tank_k"] >= max_rise - 1e-4)
    return use


def record_prediction(stats, equipment, action, history, before, after, row, power, used, selected, requested):
    g = row["g_air"]
    stats.set("v13_predict_minus_actual_zone_flow_m3_s", (history["g_air"][used] - g[used]) / AIR_CP)
    stats.set("v13_predict_minus_actual_zone_sat_k", history["t_sup"][used] - row["t_sup"][used])
    heating = used & (requested > 1e-5)
    stats.set("requested_minus_v13_predicted_reheat_w", (requested - history["q_rh"])[heating])
    if "measured_reheat_w" in row:
        stats.set("v13_predict_minus_actual_zone_reheat_w", history["q_rh"][used] - row["measured_reheat_w"][used])
        stats.set("requested_minus_actual_reheat_w", (requested - row["measured_reheat_w"])[heating])
    stats.set("v13_predict_minus_meter_fan_w", sum(x["fan_w"] for x in selected.values()) - power["fan"])
    stats.set("v13_start_weather_chiller_minus_end_weather_meter_w",
              sum(x["initial_chiller_w"] for x in selected.values()) - power["chiller"])
    f, sat, q_rh, fan, pump, gas, tank, meters = equipment.predict(
        action["continuous_action"], action["discrete_action"], before["zone_air"], row["oat"], before["tank_k"],
    )
    stats.set("exact_map_minus_actual_zone_flow_m3_s", f[used] - g[used] / AIR_CP)
    stats.set("exact_map_minus_actual_zone_sat_k", sat[used] - row["t_sup"][used])
    if "measured_reheat_w" in row:
        stats.set("exact_map_minus_actual_zone_reheat_w", q_rh[used] - row["measured_reheat_w"][used])
    stats.set("exact_map_minus_actual_tank_next_k", tank - after["tank_k"])
    stats.set("exact_map_minus_meter_fan_w", fan - power["fan"])
    stats.set("exact_map_minus_meter_pump_w", pump - power["pump"])
    stats.set("exact_map_minus_meter_gas_w", gas - power["boiler_gas"])
    chiller = equipment.chiller(meters, after["zone_air"], after["oat_k"])
    stats.set("exact_map_end_weather_chiller_minus_meter_w", chiller - power["chiller"])


def audit_case(case, config, reference):
    started = time.perf_counter()
    costs = []
    stats = Statistics()
    contexts = Counter()
    prefix = hashlib.sha256()
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        for idx in range(case.prefix):
            if idx % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
            prefix.update(digest.encode())
        hour, weekday = policy._decode_time(obs)
        if abs(hour - case.hour) > 0.01 or weekday != case.weekday:
            raise RuntimeError(f"{case.identifier}: invalid anchor clock {hour:.4f}/{weekday}")
        sim = env.building.simulator
        room_ids = [zone["room_id"] for zone in policy.zones]
        hws = sim.hvac.hot_water_system
        ahus = tuple(getattr(sim.hvac.air_handler, "ahus", (sim.hvac.air_handler,)))
        vavs = [sim.hvac.vavs[zone["vav_id"]] for zone in policy.zones]
        measurement = task13_replay.MeasuredForcing(sim, policy.zones)
        headroom = physics_headroom.HeadroomObserver()
        headroom.start(env)
        branch = thermal_state(env, obs, room_ids, case.prefix, headroom)
        if reference is not None and (
            prefix.hexdigest() != reference["prefix_sha256"]
            or branch["state_sha256"] != reference["branch_state_sha256"]
        ):
            raise RuntimeError(f"{case.identifier}: baseline prefix/branch differs from Task 12")
        equipment = task10_equipment.OracleEquipment(policy, env)
        selected = {}
        original = policy._optimize_ahu
        original_plant = policy._solve_hot_water_system
        requested = np.zeros(len(room_ids))

        def capture_plant(zone_reheat_w, *args, **kwargs):
            np.copyto(requested, zone_reheat_w)
            return original_plant(zone_reheat_w, *args, **kwargs)

        with (
            patch.object(policy, "_optimize_ahu", selected_ahu(policy, original, selected)),
            patch.object(policy, "_solve_hot_water_system", capture_plant),
        ):
            for idx in range(STEPS):
                selected.clear()
                requested.fill(0.0)
                action = replay.checked_action(evaluate, policy.get_action(obs), spec)
                if len(selected) != policy.num_ahus:
                    raise RuntimeError("Expected one selected result per AHU")
                contexts[next(iter(selected.values()))["context"]] += 1
                before = replay.observe_physics(env, room_ids)
                with patch.object(sim, "finite_differences_timestep", measurement):
                    obs, reward = replay.advance(env, action)
                if len(measurement.rows) != 1:
                    raise RuntimeError("Expected exactly one measured forcing row per step")
                row = measurement.rows.pop()
                after = replay.observe_physics(env, room_ids)
                info, response = env.get_reward_info_and_response()
                cost = replay.c_e_g(response)
                if not np.all(np.isfinite(cost)) or not np.isclose(cost.sum(), -reward, atol=1e-6):
                    raise RuntimeError("Official reward decomposition mismatch")
                costs.append(cost)
                power = physics_headroom.meter_powers(info)
                headroom.record(env, info, response, final=idx == STEPS - 1)
                capped_ahu = any(ahu.air_flow_rate >= ahu.max_air_flow_rate - 1e-5 for ahu in ahus)
                stats.mark("step_any_ahu_at_capacity", capped_ahu)
                if capped_ahu:
                    stats.set("official_loss_on_capped_steps", cost.sum())
                    stats.set("fan_w_on_capped_steps", power["fan"])
                    stats.set("chiller_w_on_capped_steps", power["chiller"])
                    stats.set("boiler_w_on_capped_steps", power["boiler_gas"])
                used = record_devices(stats, ahus, vavs, equipment, hws, action, selected, row, before, after)
                record_prediction(stats, equipment, action, policy.hist_km1, before, after, row, power, used,
                                  selected, requested)
        end = thermal_state(env, obs, room_ids, case.prefix + STEPS, headroom)
        energy = headroom.summary()
    del env, sim, equipment, measurement, headroom
    if policy.action_fallbacks:
        raise RuntimeError(f"{case.identifier}: unexpected V13 fallback action")
    score = replay.summarize_cost(costs)
    if reference is not None and not all(
        np.isclose(score[key], reference["baseline_score_context"][key], rtol=0.0, atol=1e-12)
        for key in "CEG"
    ):
        raise RuntimeError(f"{case.identifier}: V13 score differs from Task 12")
    return {
        "scenario": case.identifier, "prefix_steps": case.prefix, "prefix_sha256": prefix.hexdigest(),
        "zones": len(room_ids), "ahus": policy.num_ahus, "matches_task12_reference": True if reference else None,
        "start_state": branch, "end_state": end, "official_score": score,
        "v13_context_steps": dict(contexts), "device_energy": energy, **stats.summarize(),
        "invalid_actions": 0, "policy_fallback_actions": policy.action_fallbacks,
        "wall_seconds": time.perf_counter() - started, "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases with matching provenance")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The audit requires released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    available = {f"{row['building']}/{row['weather']}" for row in
                 splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)}
    if not {case.identifier for case in CASES} <= available:
        raise ValueError("Every audit case must belong to training_set")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in CASES}
    baseline_manifest = prior.manifest_for(configs)
    evidence = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if evidence["status"] != "completed":
        raise ValueError("Task 12 evidence is incomplete")
    for key in ("policy_sha256", "policy_config_sha256", "simulator_fingerprint", "split_sha256",
                "random_seed", "occupancy_seed", "steps"):
        if evidence["manifest"][key] != baseline_manifest[key]:
            raise ValueError(f"Task 12 evidence differs in {key}")
    reference = evidence["completed_windows"]
    sources = (task10_equipment, task13_replay, physics_headroom, replay, prior)
    manifest = {
        **baseline_manifest, "cases": [asdict(case) for case in CASES], "steps": STEPS,
        "scope": "training-only baseline device audit with simulator state restricted to metrics",
        "task12_evidence_sha256": compute_sha256(REFERENCE),
        "task15_sources": {
            path.name: compute_sha256(path)
            for path in (Path(__file__), *(Path(module.__file__) for module in sources))
        },
        "weather_csv": {
            station: compute_sha256(REPO_ROOT / f"smart_buildings/weather/csv/{station}.csv")
            for station in sorted({case.weather.rsplit("_", 1)[0] for case in CASES})
        },
    }
    if OUTPUT.exists():
        if not args.resume:
            parser.error(f"{OUTPUT} already exists. Use --resume.")
        state = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            parser.error("Cannot resume after changing sources, scenarios, or protocol")
    else:
        state = {"manifest": manifest, "completed_cases": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(OUTPUT, state)
    try:
        for case in CASES:
            if case.identifier in state["completed_cases"]:
                continue
            print(f"Auditing {case.identifier} at step {case.prefix}", flush=True)
            report = audit_case(case, configs[case.identifier], reference.get(case.identifier))
            state["completed_cases"][case.identifier] = report
            replay.write_checkpoint(OUTPUT, state)
            print(f"Completed {case.identifier}: loss {report['official_score']['score']:.10f}", flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        state["status"] = "paused"
        replay.write_checkpoint(OUTPUT, state)
        print(str(exc) or "Paused; completed cases saved.", flush=True)
        return 2
    except Exception as exc:
        state["status"] = "failed"
        state["last_error"] = str(exc)
        replay.write_checkpoint(OUTPUT, state)
        raise
    state["status"] = "completed"
    replay.write_checkpoint(OUTPUT, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
