"""Replay observer variants with identical causal observations and V13 controls."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from ml_rl.eval import task10_runner as replay

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task12_open_loop as windows
from ml_rl.eval import task12_thermal, task13_replay as history, task14_observer
from ml_rl.experiments.logger import get_memory_stats_mb
from submissions.registry import compute_sha256


OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task14_replay/checkpoint.json"
TASK13_EVIDENCE = REPO_ROOT / "ml_rl/eval/evidence/task130_identification_replay.json"
WARMUP_STEPS = 144
TRANSITION_STEPS = 3
VARIANTS = ("baseline", "A", "B")
FORCING_LANES = ("v13_ledger", "realized")
PHYSICAL_FIELDS = ("c_air", "c_mass", "g_am", "u_ext", "zone_ext_area", "adj_g", "q_bias")


def lag_state(policy):
    return np.stack((policy.x_lag_air, policy.x_lag_mass, policy.x_lag_ext))


def current_state(policy):
    return np.stack((policy.t_air_est, policy.t_mass_est, policy.te_est))


def model_snapshot(policy, wall_capacity):
    return {
        **{key: np.array(getattr(policy, key), dtype=np.float64, copy=True) for key in PHYSICAL_FIELDS},
        "initial": current_state(policy),
        "wall_capacity": wall_capacity,
        "kf_q_air": float(policy.kf_q_air),
        "kf_q_mass": float(policy.kf_q_mass),
        "kf_r_meas": float(policy.kf_r_meas),
        "q_bias_limit": policy.q_bias_limit.copy(),
    }


def mode(row, air):
    """Tag the delivered commands as off, ventilation, heating, or cooling."""
    moving = row["g_air"] > 20.0
    net_w = row["g_air"] * (row["t_sup"] - air) + row["q_rh"]
    return np.where(moving, np.where(net_w > 200.0, 2, np.where(net_w < -200.0, 3, 1)), 0)


def error_summary(error):
    values = np.asarray(error)
    if values.size == 0:
        return {"samples": 0, "mae_k": None, "rmse_k": None, "bias_k": None}
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite observer or forecast error")
    return {
        "samples": values.size, "mae_k": float(np.mean(np.abs(values))),
        "rmse_k": float(np.sqrt(np.mean(np.square(values)))), "bias_k": float(np.mean(values)),
    }


def by_transition(error, ages):
    transient = np.asarray(ages) <= TRANSITION_STEPS
    if transient.shape != np.asarray(error).shape:
        raise ValueError("Error and regime masks must be aligned")
    return {"all": error_summary(error), "transition": error_summary(error[transient]),
            "stable": error_summary(error[~transient])}


def by_control_mode(error, contexts):
    labels = np.asarray(contexts)
    return {label: error_summary(error[labels == label]) for label in sorted(set(contexts))}


def stable_lag_one_correlation(error, ages):
    same_mode = np.asarray(ages)[1:] > 1
    counts = same_mode.sum(axis=0)
    if not np.any(counts >= 2):
        return None

    def centered(values):
        sums = np.sum(np.where(same_mode, values, 0.0), axis=0)
        means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
        return np.where(same_mode, values - means, 0.0).ravel()

    a, b = map(centered, (error[:-1], error[1:]))
    scale = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / scale) if scale > 0.0 else None


def summarize_window(block):
    truth = np.stack(block["future_air"])
    actual_current = np.stack(block["current_air"])
    measured_air = np.stack(block["measured_air"])
    regimes = np.stack(block["applied_modes"])
    ages = np.stack(block["applied_ages"])
    q_raw = np.stack([row["q_int"] + row["q_rh"] for row in block["ledger"]])
    non_air = np.stack([row["q_int"] + row["q_rh"] for row in block["realized"]])
    forcing_error = q_raw - non_air
    scores, biases = {}, {}
    for tag in VARIANTS:
        series = block["observers"][tag]
        states = np.stack([row["initial"][0] for row in series])
        before_innovation = np.stack([row["preinnovation_air"] for row in series])
        q_bias = np.stack([row["q_bias"] for row in series])
        lag_error = before_innovation - measured_air
        current_error = states - actual_current
        scores[tag] = {
            "preinnovation": by_transition(lag_error, block["lagged_ages"]),
            "current_state": by_transition(current_error, block["latest_ages"]),
            "preinnovation_lag1_same_mode_correlation": stable_lag_one_correlation(lag_error, block["lagged_ages"]),
            "current_state_by_steps_after_switch": {
                str(step): error_summary(current_error[np.asarray(block["latest_ages"]) == step])
                for step in range(1, TRANSITION_STEPS + 1)
            },
            "preinnovation_by_v13_context": by_control_mode(lag_error, block["lagged_contexts"]),
            "current_state_by_v13_context": by_control_mode(current_error, block["latest_contexts"]),
            "forecasts": {},
            "shadow_observer_step_mean_ms": (
                float(np.mean([row["wall_ms"] for row in series])) if tag != "baseline" else None
            ),
            "shadow_observer_step_p95_ms": (
                float(np.percentile([row["wall_ms"] for row in series], 95)) if tag != "baseline" else None
            ),
            "observer_diagnostics": summarize_observer_diagnostics(series),
        }
        model = {**block["model"], "initial": series[0]["initial"], "q_bias": series[0]["q_bias"]}
        for lane in FORCING_LANES:
            # Measured forcing has q_bias=0 and is only a diagnostic for the
            # state estimates. The V13 ledger lane anchors bias and its
            # persistence at the start. Later innovations are unavailable.
            forcing = block["ledger"] if lane == "v13_ledger" else block["realized"]
            if tag != "baseline":
                prediction = block["frozen_observers"][tag].rollout(
                    model, series[0]["initial"], forcing, include_bias=lane == "v13_ledger",
                )
            else:
                prediction = task12_thermal.forecast(model, forcing, variant="baseline")
            scored = windows.errors(prediction, truth)
            for horizon in windows.HORIZONS:
                scored[str(horizon)]["regime"] = by_transition(
                    prediction[horizon - 1] - truth[horizon - 1], ages[horizon - 1],
                )
            scores[tag]["forecasts"][lane] = scored

        bias_error = forcing_error + q_bias
        biases[tag] = {
            "abs_bias_mean_w": float(np.mean(np.abs(q_bias))),
            "mean_bias_w": float(np.mean(q_bias)),
            "non_air_mae_with_bias_w": float(np.mean(np.abs(bias_error))),
            "non_air_mae_without_bias_w": float(np.mean(np.abs(forcing_error))),
            "transition_non_air_mae_w": masked_mae(bias_error, ages <= TRANSITION_STEPS),
            "stable_non_air_mae_w": masked_mae(bias_error, ages > TRANSITION_STEPS),
        }
    return {
        "anchor_step": block["anchor_step"], "anchor_timestamp": block["anchor_timestamp"],
        "steps": len(truth), "metrics": scores, "bias_attribution": biases,
        "lagged_sensor_truth_mae_k": float(np.mean(np.abs(measured_air[1:] - actual_current[:-1]))),
        "regimes": {
            "switches": int(np.count_nonzero(ages == 1)),
            "transition_zone_steps": int(np.count_nonzero(ages <= TRANSITION_STEPS)),
            "stable_zone_steps": int(np.count_nonzero(ages > TRANSITION_STEPS)),
            "median_unchanged_mode_age_steps": float(np.median(ages)),
            "v13_context_steps": dict(Counter(block["contexts"])),
            "v13_ahu_context_steps": dict(Counter(item for step in block["ahu_contexts"] for item in step)),
            "mode_zone_steps": {
                name: int(np.count_nonzero(regimes == idx))
                for idx, name in enumerate(("off", "ventilation", "heating", "cooling"))
            },
        },
        "reference_score_context": replay.summarize_cost(block["costs"]),
    }


def masked_mae(values, mask):
    return float(np.mean(np.abs(values[mask]))) if np.any(mask) else None


def summarize_observer_diagnostics(series):
    rows = [row.get("diagnostics", {}) for row in series]
    result = {}
    for key in sorted(set().union(*(row.keys() for row in rows))):
        values = [row[key] for row in rows if key in row]
        if all(isinstance(value, (int, float, np.number)) and np.isfinite(value) for value in values):
            result[key] = {"min": float(min(values)), "median": float(np.median(values)), "max": float(max(values))}
    return result


def check_result(result, zone_count, inference_ms):
    checked = {}
    for name, shape in (("initial", (3, zone_count)), ("preinnovation_air", (zone_count,)), ("q_bias", (zone_count,))):
        array = np.asarray(result[name], dtype=np.float64)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid observer output: {name}")
        checked[name] = array.copy()
    return {**checked, "wall_ms": inference_ms, "diagnostics": result.get("diagnostics", {})}


def initialize_block(step, timestamp, model, observers):
    return {
        "anchor_step": step, "anchor_timestamp": timestamp,
        "model": model, "frozen_observers": deepcopy(observers),
        "observers": {tag: [] for tag in VARIANTS},
        **{name: [] for name in (
            "future_air", "current_air", "measured_air", "applied_modes", "applied_ages",
            "lagged_ages", "latest_ages", "ledger", "realized", "costs",
            "contexts", "ahu_contexts", "lagged_contexts", "latest_contexts",
        )},
    }


def verify_reference(block, ref):
    if (block["anchor_step"], block["anchor_timestamp"], block["steps"]) != (
        ref["anchor_step"], ref["anchor_timestamp"], ref["steps"],
    ):
        raise RuntimeError("Replay did not reproduce the Task 13 window")
    if not all(np.isclose(block["reference_score_context"][key], ref["reference_score_context"][key],
                          rtol=0.0, atol=1e-12) for key in "CEG"):
        raise RuntimeError("V13 36-step C/E/G differs from the Task 13 reference")
    for lane in FORCING_LANES:
        got = block["metrics"]["baseline"]["forecasts"][lane]
        prior = ref["metrics"][lane]["baseline"]
        if not all(np.isclose(got[str(h)]["mae_k"], prior[str(h)]["mae_k"], rtol=0.0, atol=1e-10)
                   for h in windows.HORIZONS):
            raise RuntimeError(f"Baseline conditional forecast differs in {lane}")


def run_case(case, config, reference12, reference13):
    started = time.perf_counter()
    anchors = tuple(case.prefix + offset for offset in history.WINDOW_OFFSETS)
    warmup = anchors[0] - WARMUP_STEPS
    prefix = hashlib.sha256()
    observed_modes = deque(maxlen=2)
    mode_age = None
    episode_context = Counter()
    observers = {}
    completed = []
    block = None
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        sim = env.building.simulator
        room_ids = [zone["room_id"] for zone in policy.zones]
        measured_forcing = windows.RealizedForcing(sim, policy.zones)
        wall_capacity = task12_thermal.snapshot(policy)["wall_capacity"]
        compute_context = policy._compute_step_context
        context = {}

        def capture_context(*args, **kwargs):
            value = compute_context(*args, **kwargs)
            context["building"] = value["mode"]
            context["ahu"] = tuple(value["ahu_modes"])
            return value

        policy._compute_step_context = capture_context
        for step in range(anchors[-1] + windows.STEPS):
            if step % 72 == 0:
                replay.require_ram()
            if step == anchors[0]:
                state = replay.observe_physics(env, room_ids)
                state_hash = replay.array_hash(obs, sim.building.temp, [state["tank_k"], state["oat_k"]])
                if (prefix.hexdigest(), state_hash) != (
                    reference12["prefix_sha256"], reference12["branch_state_sha256"],
                ) or prefix.hexdigest() != reference13["prefix_sha256"]:
                    raise RuntimeError(f"{case.identifier}: prefix or branch mismatch")
            if step == warmup:
                observers = {
                    tag: task14_observer.Observer(tag, lag_state(policy), policy.q_bias.copy())
                    for tag in VARIANTS if tag != "baseline"
                }
            if observers:
                t_meas = history.sensor_air(policy, obs)
                prior = history.copy_forcing(policy.hist_km2)
                prior["q_bias"] = policy.q_bias.copy()
                pre_state = model_snapshot(policy, wall_capacity)
                pre_lag = lag_state(policy)
                preinnovation, _, _ = policy._step_3state_implicit(*pre_lag, **{
                    key: prior[key] for key in history.FORCING_KEYS
                })
            context.clear()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            if len(context) != 2 or len(context["ahu"]) != policy.num_ahus:
                raise RuntimeError("Unexpected V13 context during replay")
            ctx_mode = context["building"]
            ctx_ahu = context["ahu"]
            ctx_zone = np.asarray(ctx_ahu)[policy._z_ahu_idx]
            episode_context[ctx_mode] += 1
            nominal = history.copy_forcing(policy.hist_km1)
            today = mode(nominal, policy.t_air_est)
            if observers:
                current_model = model_snapshot(policy, wall_capacity)
                previous = history.copy_forcing(policy.hist_km2)
                previous["q_bias"] = policy.q_bias.copy()
                nominal_air, _, _ = policy._step_3state_implicit(*lag_state(policy), **{
                    key: previous[key] for key in history.FORCING_KEYS
                })
                previous["air_kick"] = policy.t_air_est - nominal_air
                pre_state["projection_model"] = current_model
                old_mode, old_age, old_ctx, _ = observed_modes[0]
                recent_mode, recent_age, recent_ctx, _ = observed_modes[1]
                samples = {
                    "baseline": check_result({
                        "initial": current_model["initial"], "preinnovation_air": preinnovation,
                        "q_bias": current_model["q_bias"],
                    }, len(room_ids), None),
                }
                for tag, observer in observers.items():
                    observer_start = time.perf_counter()
                    result = observer.step(pre_state, t_meas, prior, previous, old_mode, recent_mode)
                    samples[tag] = check_result(result, len(room_ids), 1000 * (time.perf_counter() - observer_start))
            if mode_age is None:
                mode_age = np.ones(today.shape, dtype=np.int32)
            else:
                preceding_mode, _, preceding_ctx, preceding_zone_ctx = observed_modes[-1]
                stable = (today == preceding_mode) & (ctx_zone == preceding_zone_ctx) & (ctx_mode == preceding_ctx)
                mode_age = np.where(stable, mode_age + 1, 1)
            observed_modes.append((today, mode_age, ctx_mode, ctx_zone))

            if step in anchors:
                hour, weekday = policy._decode_time(obs)
                if abs(hour - (case.hour + (step - case.prefix) / 12.0)) > 0.01 or weekday != case.weekday:
                    raise RuntimeError(f"{case.identifier}: invalid anchor clock")
                block = initialize_block(step, str(sim.current_timestamp), current_model, observers)
            if block is None:
                obs, reward = replay.advance(env, action)
                if step < anchors[0]:
                    digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
                    prefix.update(digest.encode())
                continue

            block["current_air"].append(replay.observe_physics(env, room_ids)["zone_air"])
            block["measured_air"].append(t_meas)
            block["applied_modes"].append(today)
            block["applied_ages"].append(mode_age)
            block["lagged_ages"].append(old_age)
            block["latest_ages"].append(recent_age)
            block["contexts"].append(ctx_mode)
            block["ahu_contexts"].append(ctx_ahu)
            block["lagged_contexts"].append(old_ctx)
            block["latest_contexts"].append(recent_ctx)
            block["ledger"].append(nominal)
            for tag in VARIANTS:
                block["observers"][tag].append(samples[tag])
            with patch.object(sim, "finite_differences_timestep", measured_forcing):
                obs, reward = replay.advance(env, action)
            if len(measured_forcing.rows) != 1:
                raise RuntimeError("Expected exactly one measured forcing record per step")
            block["realized"].append(measured_forcing.rows.pop())
            block["future_air"].append(replay.observe_physics(env, room_ids)["zone_air"])
            _, response = env.get_reward_info_and_response()
            cost = replay.c_e_g(response)
            if not np.all(np.isfinite(cost)) or not np.isclose(cost.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            block["costs"].append(cost)
            if len(block["future_air"]) == windows.STEPS:
                row = summarize_window(block)
                verify_reference(row, reference13["windows"][len(completed)])
                completed.append(row)
                block = None
    del env, sim, measured_forcing
    if policy.action_fallbacks or len(completed) != len(anchors):
        raise RuntimeError("Incomplete V13 replay or unexpected fallback action")
    return {
        "scenario": case.identifier, "zones": len(room_ids), "ahus": policy.num_ahus,
        "prefix_sha256": prefix.hexdigest(), "invalid_actions": 0,
        "policy_fallback_actions": policy.action_fallbacks, "windows": completed,
        "v13_context_steps_including_prefix": dict(episode_context),
        "wall_seconds": time.perf_counter() - started,
        "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed scenarios with matching protocol")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The replay requires the released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    allowed = {f"{row['building']}/{row['weather']}" for row in
               splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)}
    case_ids = {case.identifier for case in windows.CASES}
    if not case_ids <= allowed:
        raise ValueError("Every replay case must belong to training_set")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in windows.CASES}
    reference12 = json.loads(history.REFERENCE.read_text(encoding="utf-8"))
    reference13 = json.loads(TASK13_EVIDENCE.read_text(encoding="utf-8"))
    baseline = windows.manifest_for(configs)
    for ref in (reference12, reference13):
        if ref["status"] != "completed":
            raise ValueError("The reference replay must be completed")
        for key in ("policy_sha256", "policy_config_sha256", "simulator_fingerprint", "split_sha256", "cases",
                    "random_seed", "occupancy_seed", "steps", "configs", "weather_csv"):
            if ref["manifest"][key] != baseline[key]:
                raise ValueError(f"Reference replay has a different {key}")
    if reference13["manifest"]["window_offsets"] != list(history.WINDOW_OFFSETS):
        raise ValueError("Task 13 did not use the same paired windows")

    modules = (task14_observer, history, task12_thermal, windows, replay)
    manifest = {
        **baseline, "schema_version": 1, "scope": "observer replay under a shared causal V13 action trace",
        "observer_variants": list(VARIANTS), "window_offsets": list(history.WINDOW_OFFSETS),
        "warmup_steps": WARMUP_STEPS, "transition_steps": TRANSITION_STEPS,
        "task12_evidence_sha256": compute_sha256(history.REFERENCE),
        "task13_evidence_sha256": compute_sha256(TASK13_EVIDENCE),
        "task14_sources": {path.name: compute_sha256(path)
                           for path in (Path(__file__), *(Path(module.__file__) for module in modules))},
    }
    if OUTPUT.exists():
        if not args.resume:
            parser.error(f"{OUTPUT} already exists. Use --resume.")
        state = json.loads(OUTPUT.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            parser.error("Cannot resume across source, scenario, or protocol changes")
    else:
        state = {"manifest": manifest, "completed_cases": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(OUTPUT, state)
    try:
        for case in windows.CASES:
            if case.identifier in state["completed_cases"]:
                continue
            print(f"Replaying observer A/B on {case.identifier}", flush=True)
            row = run_case(case, configs[case.identifier], reference12["completed_windows"][case.identifier],
                           reference13["completed_cases"][case.identifier])
            state["completed_cases"][case.identifier] = row
            replay.write_checkpoint(OUTPUT, state)
            print(f"Completed {len(row['windows'])} observer windows for {case.identifier}", flush=True)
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
