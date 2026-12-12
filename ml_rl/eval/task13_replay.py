"""Replay holdout windows for causal thermal parameter identification on training."""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from ml_rl.eval import task10_runner as replay

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task12_open_loop as windows, task12_thermal, task13_identify
from ml_rl.experiments.logger import get_memory_stats_mb
from submissions.registry import compute_sha256


OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task13_replay/checkpoint.json"
REFERENCE = REPO_ROOT / "ml_rl/eval/evidence/task120_open_loop.json"
FIT_STEPS = task13_identify.FIT_STEPS + task13_identify.CHECK_STEPS
WINDOW_OFFSETS = (0, 72)
STEPS = windows.STEPS
FORCING_KEYS = ("oat", "q_int", "g_air", "t_sup", "q_rh")
VARIANTS = ("A", "B")


class MeasuredForcing(windows.RealizedForcing):
    """Decompose pre-solve thermal watts without sampling simulator occupancy."""

    def __init__(self, sim, zones):
        super().__init__(sim, zones)
        self.rooms = tuple(zone["room_id"] for zone in zones)
        self.floor_areas = np.array(
            [len(index[0]) * (sim.building.cv_size_cm / 100.0) ** 2 for index in self.zone_cells],
        )

    def __call__(self, **kwargs):
        sim = self.sim
        timestamp = sim.current_timestamp
        comfort = sim.hvac.is_comfort_mode(timestamp)
        gain = sim._internal_gain_w_per_m2 * (1.0 if comfort else sim._internal_gain_standby_fraction)
        equipment = self.floor_areas * gain
        occupancy = sim._occupancy
        if occupancy is None or sim._occupant_sensible_heat_w <= 0:
            people = self.zero
        else:
            cache_key = (timestamp, timestamp + timedelta(seconds=sim.time_step_sec))
            last_key = getattr(occupancy, "_occupancy_cache_key", None)
            cache = getattr(occupancy, "_occupancy_cache", {})
            people = (
                np.array([cache[room] for room in self.rooms]) * sim._occupant_sensible_heat_w
                if last_key == cache_key and all(room in cache for room in self.rooms)
                else None
            )
        outcome = super().__call__(**kwargs)
        row = self.rows[-1]
        row["measured_equipment_w"] = equipment
        if people is not None:
            row["measured_people_w"] = people
            row["measured_reheat_w"] = row["q_int"] - equipment - people
        return outcome


def copy_forcing(history):
    return {
        "oat": float(history["oat"]),
        **{key: np.array(history[key], dtype=np.float64, copy=True) for key in FORCING_KEYS[1:]},
    }


def sensor_air(policy, obs):
    """Decode the same delayed temperature vector used by V13."""
    return np.array(
        [
            policy._to_kelvin(float(obs[idx]), policy.zone_temp_mean, policy.zone_temp_std)
            for idx in policy._z_temp_obs
        ],
        dtype=np.float64,
    )


def causal_sample(policy, obs, step, previous_bias):
    return {
        "step": step,
        "sensor_air": sensor_air(policy, obs),
        "lag_mass": policy.x_lag_mass.copy(),
        "lag_ext": policy.x_lag_ext.copy(),
        "previous_forcing": copy_forcing(policy.hist_km2),
        "previous_action_bias": previous_bias,
    }


def align_transition(start, end):
    """Match interval k to its temperatures in observations k+1 and k+2."""
    if end["step"] != start["step"] + 1:
        raise ValueError("Fit samples must be adjacent observations")
    return {
        "step": start["step"] - 1,
        "target_observation_step": end["step"],
        "t_air": start["sensor_air"],
        "t_mass": start["lag_mass"],
        "t_ext": start["lag_ext"],
        "t_air_next": end["sensor_air"],
        "q_bias": start["previous_action_bias"],
        **start["previous_forcing"],
    }


def calibrate(policy, ordered_rows, anchor):
    if (
        len(ordered_rows) != FIT_STEPS or ordered_rows[0]["step"] != anchor - FIT_STEPS - 1
        or ordered_rows[-1]["step"] != anchor - 2
        or not all(b["step"] == a["step"] + 1 for a, b in zip(ordered_rows, ordered_rows[1:]))
        or not all(row["target_observation_step"] == row["step"] + 2 <= anchor for row in ordered_rows)
    ):
        raise ValueError("Expected a complete causal fit window with every target observed by the anchor")
    baseline = task12_thermal.snapshot(policy)
    baseline["parameter_bounds"] = {
        name: (getattr(policy, f"{name}_min").copy(), getattr(policy, f"{name}_max").copy())
        for name in ("c_air", "c_mass", "g_am", "u_ext")
    }
    models = {"baseline": baseline}
    diagnostics = {}
    for variant in VARIANTS:
        started = time.perf_counter()
        trained, fitted = task13_identify.identify(deepcopy(baseline), deepcopy(ordered_rows), variant=variant)
        if not np.array_equal(baseline["initial"], trained["initial"]):
            raise ValueError("Identifier must preserve the common forecast initialization")
        models[variant] = trained
        if fitted["past_proposal_end"] >= fitted["past_check_start"] or fitted["past_check_end"] + 2 > anchor:
            raise ValueError("Identifier used an overlapping or future-labelled block")
        diagnostics[variant] = {**fitted, "wall_seconds": time.perf_counter() - started}
    for variant, model in models.items():
        if variant == "baseline":
            continue
        diagnostics[variant]["parameter_medians"] = {
            name: {"v13": float(np.median(baseline[name])), "candidate": float(np.median(model[name]))}
            for name in ("c_air", "c_mass", "g_am", "u_ext")
        }
        diagnostics[variant]["median_slab_tau_hours"] = {
            "v13": float(np.median(baseline["c_mass"] / baseline["g_am"]) / 3600.0),
            "candidate": float(np.median(model["c_mass"] / model["g_am"]) / 3600.0),
        }
    checksum = hashlib.sha256()
    for row in ordered_rows:
        checksum.update(replay.array_hash(*(row[key] for key in sorted(row))).encode())
    return models, diagnostics, checksum.hexdigest()


def equivalent_watts(model, forcing, air_error):
    """Convert one-step temperature error using this model's air denominator."""
    dt = task12_thermal.DT_S
    cm_rate = model["c_mass"] / dt
    g_am = model["g_am"]
    mass_to_air = cm_rate * g_am / (cm_rate + g_am)
    ext_rate = np.maximum(1.0, model["zone_ext_area"] * 1.65e5) / dt
    g_wall = 2.0 * model["u_ext"]
    ext_to_air = np.where(
        model["zone_ext_area"] > 0.1,
        g_wall * (ext_rate + g_wall) / (ext_rate + 2.0 * g_wall),
        model["u_ext"],
    )
    denominator = (
        model["c_air"] / dt + mass_to_air + ext_to_air
        + model["adj_g"].sum(axis=1) + forcing["g_air"]
    )
    error_w = air_error * denominator
    return {
        "mae_w": float(np.mean(np.abs(error_w))),
        "rmse_w": float(np.sqrt(np.mean(np.square(error_w)))),
        "bias_w": float(np.mean(error_w)),
    }


def score_window(window):
    truth = np.stack(window["truth"])
    scores = {}
    for lane, forcing in (("v13_ledger", window["ledger"]), ("realized", window["realized"])):
        scores[lane] = {}
        for label, model in window["models"].items():
            prediction = task12_thermal.forecast(model, forcing, variant="baseline")
            scores[lane][label] = {
                **windows.errors(prediction, truth),
                "one_step_model_equivalent_w": equivalent_watts(model, forcing[0], prediction[0] - truth[0]),
            }
    return scores


def finalize_window(window):
    lag = np.stack(window["lag_check"])
    wrong_timing = np.stack(window["same_timestamp_check"])
    components = {}
    ledger, realized = window["ledger"], window["realized"]
    for kind in ("equipment", "people", "reheat"):
        pairs = [
            (c[f"v13_{kind}_w"], r[f"measured_{kind}_w"])
            for c, r in zip(ledger, realized) if f"measured_{kind}_w" in r
        ]
        if pairs:
            error = np.stack([nominal - measured for nominal, measured in pairs])
            components[kind] = {
                "measured_steps": len(pairs), "mae_w": float(np.mean(np.abs(error))),
                "bias_w": float(np.mean(error)),
            }
    raw = np.stack([c["q_int"] + c["q_rh"] - r["q_int"] for c, r in zip(ledger, realized)])
    history_bias = np.stack([c["historical_action_bias"] for c in ledger])
    components["non_air_no_bias_mae_w"] = float(np.mean(np.abs(raw)))
    components["non_air_historical_bias_mae_w"] = float(np.mean(np.abs(raw + history_bias)))
    components["historical_q_bias_mean_abs_w"] = float(np.mean(np.abs(history_bias)))
    components["frozen_anchor_q_bias_mean_abs_w"] = float(np.mean(np.abs(ledger[0]["q_bias"])))
    return {
        **{key: window[key] for key in (
            "anchor_step", "anchor_timestamp", "fit_first_action_step", "fit_last_action_step",
            "fit_last_target_observation", "fit_sha256", "fit_diagnostics",
        )},
        "steps": len(window["truth"]),
        "metrics": score_window(window),
        "forcing_mismatch": windows.force_difference(window["ledger"], window["realized"]),
        "non_air_forcing_components": components,
        "reference_score_context": replay.summarize_cost(window["cost"]),
        "sensor_timing": {
            "aligned_comparisons": len(lag),
            "delayed_sensor_truth_mae_k": float(np.mean(np.abs(lag))),
            "same_timestamp_sensor_truth_mae_k": float(np.mean(np.abs(wrong_timing))),
        },
    }


def run_case(case, config, reference):
    started = time.perf_counter()
    anchors = tuple(case.prefix + offset for offset in WINDOW_OFFSETS)
    fit_history = deque(maxlen=FIT_STEPS)
    previous_sample = None
    tracked_from = anchors[0] - FIT_STEPS
    # An additional nominal step delivers the last active temperature sample.
    last_observation = anchors[-1] + STEPS + 1
    paired = []
    current = None
    prefix = hashlib.sha256()
    true_end = {}
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        sim = env.building.simulator
        room_ids = [zone["room_id"] for zone in policy.zones]
        forcing = MeasuredForcing(sim, policy.zones)
        previous_bias = None
        for step in range(last_observation + 1):
            if step % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            if step >= tracked_from:
                if previous_bias is None:
                    raise RuntimeError("Missing historical action bias before fit collection")
                entry = causal_sample(policy, obs, step, previous_bias)
                if previous_sample is not None:
                    fit_history.append(align_transition(previous_sample, entry))
                previous_sample = entry
            if step >= tracked_from - 1:
                previous_bias = policy.q_bias.copy()

            if current is not None and current["anchor_step"] + 2 <= step <= current["anchor_step"] + STEPS + 1:
                # These true temperatures are read only on the scoring path.
                current["lag_check"].append(entry["sensor_air"] - true_end[step - 2])
                if step - 1 in true_end:
                    current["same_timestamp_check"].append(entry["sensor_air"] - true_end[step - 1])
                if step == current["anchor_step"] + STEPS + 1:
                    paired.append(finalize_window(current))
                    current = None

            if step in anchors:
                reference_state = replay.observe_physics(env, room_ids)
                hour, weekday = policy._decode_time(obs)
                expected_hour = case.hour + (step - case.prefix) / 12.0
                if abs(hour - expected_hour) > 0.01 or weekday != case.weekday:
                    raise RuntimeError(f"{case.identifier}: unexpected anchor clock {hour:.4f}/{weekday}")
                if step == anchors[0]:
                    thermal_hash = replay.array_hash(
                        obs, sim.building.temp, [reference_state["tank_k"], reference_state["oat_k"]],
                    )
                    if (prefix.hexdigest(), thermal_hash, reference_state["timestamp"]) != (
                        reference["prefix_sha256"], reference["branch_state_sha256"], reference["anchor_timestamp"],
                    ):
                        raise RuntimeError(f"{case.identifier}: branch differs from the Task 12 reference")
                historical = list(fit_history)
                models, diagnostics, checksum = calibrate(policy, historical, step)
                current = {
                    "anchor_step": step, "anchor_timestamp": reference_state["timestamp"],
                    "fit_first_action_step": historical[0]["step"],
                    "fit_last_action_step": historical[-1]["step"],
                    "fit_last_target_observation": step,
                    "fit_sha256": checksum, "fit_diagnostics": diagnostics,
                    "models": models,
                    "ledger": [], "realized": [], "truth": [], "cost": [],
                    "lag_check": [], "same_timestamp_check": [],
                }
                true_end.clear()
            if step == last_observation:
                break

            active = current is not None and step < current["anchor_step"] + STEPS
            if active:
                row = copy_forcing(policy.hist_km1)
                row["q_bias"] = current["models"]["baseline"]["q_bias"]
                row["historical_action_bias"] = previous_bias
                equipment = policy.zone_area * (10.0 if policy.hist_km1["comfort_now"] else 2.0)
                row["v13_equipment_w"] = equipment
                row["v13_people_w"] = row["q_int"] - equipment
                row["v13_reheat_w"] = row["q_rh"]
                current["ledger"].append(row)
                with patch.object(sim, "finite_differences_timestep", forcing):
                    obs, reward = replay.advance(env, action)
                if len(forcing.rows) != 1:
                    raise RuntimeError("Expected one realized forcing record per simulator step")
                current["realized"].append(forcing.rows.pop())
                actual = replay.observe_physics(env, room_ids)["zone_air"]
                current["truth"].append(actual)
                true_end[step] = actual
                _, response = env.get_reward_info_and_response()
                cost = replay.c_e_g(response)
                if not np.all(np.isfinite(cost)) or not np.isclose(cost.sum(), -reward, atol=1e-6):
                    raise RuntimeError("Official reward decomposition mismatch")
                current["cost"].append(cost)
            else:
                obs, reward = replay.advance(env, action)
            if step < anchors[0]:
                digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
                prefix.update(digest.encode())
    del env, sim, forcing
    if len(paired) != len(anchors):
        raise RuntimeError("An expected forecast window did not complete")
    first = paired[0]["reference_score_context"]
    if not all(np.isclose(first[key], reference["baseline_score_context"][key], rtol=0.0, atol=1e-12) for key in "CEG"):
        raise RuntimeError(f"{case.identifier}: first 36-step V13 C/E/G differs from Task 12")
    return {
        "scenario": case.identifier, "zones": len(room_ids), "ahus": policy.num_ahus,
        "prefix_sha256": prefix.hexdigest(), "invalid_actions": 0,
        "policy_fallback_actions": policy.action_fallbacks,
        "windows": paired, "wall_seconds": time.perf_counter() - started,
        "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed scenarios with matching protocol")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The audit requires the released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    training = splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)
    allowed = {f"{row['building']}/{row['weather']}" for row in training}
    if not {case.identifier for case in windows.CASES} <= allowed:
        raise ValueError("Every case must belong to training_set")
    configs = {
        case.identifier: splits.materialize_scenario(case.building, case.weather)
        for case in windows.CASES
    }
    baseline_manifest = windows.manifest_for(configs)
    cached = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if cached["status"] != "completed":
        raise ValueError("Task 12 reference must be completed")
    for key in ("policy_sha256", "policy_config_sha256", "simulator_fingerprint", "split_sha256", "cases",
                "random_seed", "occupancy_seed", "steps", "configs", "weather_csv"):
        if baseline_manifest[key] != cached["manifest"][key]:
            raise ValueError(f"Task 12 reference has a different {key}")
    modules = (task13_identify, task12_thermal, windows, replay)
    manifest = {
        **baseline_manifest,
        "schema_version": 1,
        "task12_evidence_sha256": compute_sha256(REFERENCE),
        "fit_steps": FIT_STEPS,
        "window_offsets": list(WINDOW_OFFSETS),
        "identification_variants": list(VARIANTS),
        "task13_sources": {
            path.name: compute_sha256(path)
            for path in (Path(__file__), *(Path(module.__file__) for module in modules))
        },
        "scope": "separate causal-prefix fit and exploratory training forecast replay; not a control benchmark",
    }
    if OUTPUT.exists():
        if not args.resume:
            parser.error(f"{OUTPUT} already exists. Use --resume.")
        state = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            parser.error("Cannot resume across a source, scenario, or protocol change")
    else:
        state = {"manifest": manifest, "completed_cases": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(OUTPUT, state)
    try:
        for case in windows.CASES:
            if case.identifier in state["completed_cases"]:
                continue
            print(f"Replaying {case.identifier} with windows at {case.prefix} and {case.prefix + 72}", flush=True)
            result = run_case(case, configs[case.identifier], cached["completed_windows"][case.identifier])
            state["completed_cases"][case.identifier] = result
            replay.write_checkpoint(OUTPUT, state)
            print(f"Completed both forecast windows for {case.identifier}", flush=True)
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
