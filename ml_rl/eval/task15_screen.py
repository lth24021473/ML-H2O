"""Paired Task 15 training screen with causal V13 continuation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import MethodType
import time

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task10_runner as replay
from ml_rl.eval import task15_audit, task15_trial
from ml_rl.eval.physics_headroom import meter_powers, meter_weights
from ml_rl.experiments.logger import compute_simulator_fingerprint, get_memory_stats_mb
from submissions.registry import compute_sha256

import numpy as np


ACTIVE_STEPS = 36
CONTINUATION_STEPS = 72
MIN_IMPROVEMENT = 0.01
PER_CASE_TOLERANCE = 0.001
ABSOLUTE_TOLERANCE = 1e-8
OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task15_inverse_short/checkpoint.json"


def thermal_endpoint(env, obs, room_ids):
    state = replay.observe_physics(env, room_ids)
    sim = env.building.simulator
    grid = sim.building.temp
    solver = sim._solver
    # The FD capacities already include boundary volumes. Exterior and
    # prescribed-temperature cells are absent from the solver's state.
    solved_grid = grid.ravel()[solver._solved]
    scale = sim.time_step_sec / 3.6e6
    mass_rate = np.divide(solver._mass_coupling, solver._mass_gained,
                          out=np.zeros_like(solver._mass_gained), where=solver._mass_gained > 0)
    return {
        "timestamp": state["timestamp"],
        "state_sha256": replay.array_hash(obs, grid, [state["tank_k"], state["oat_k"]]),
        "tank_k": state["tank_k"],
        "fd_solved_stock_kwh": float(scale * (solver._capacitance_rate @ (solved_grid - 273.15))),
        "interior_mass_stock_kwh": float(scale * (mass_rate @ (solver._mass_temp - 273.15))),
        "zone_air": state["zone_air"].tolist(),
    }


def run_arm(case, config, trial_class, reference=None):
    started = time.perf_counter()
    with replay.replay_environment(config) as (env, evaluate):
        meta = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        v13 = benchmark.instantiate_policy(replay.BASELINE_ID, meta, spec)
        policy = trial_class(meta, spec) if reference is not None else v13
        default_search = v13.__class__._optimize_ahu
        if policy is not v13:
            # The only trial difference is the HVAC candidate search. Build the
            # entire common prefix in the trial instance with that search off.
            policy._optimize_ahu = MethodType(default_search, policy)

        obs, _ = env.reset()
        digest = hashlib.sha256()
        for step in range(case.prefix):
            if step % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest.update(replay.array_hash(obs, action["continuous_action"], action["discrete_action"],
                                            [reward]).encode())
        if policy.action_fallbacks:
            raise RuntimeError(f"{case.identifier}: fallback before branching")

        room_ids = [zone["room_id"] for zone in policy.zones]
        branch = thermal_endpoint(env, obs, room_ids)
        branch["prefix_sha256"] = digest.hexdigest()
        if reference is not None:
            if branch != reference["branch"]:
                raise RuntimeError(f"{case.identifier}: V13/trial branch state or prefix mismatch")
            del policy._optimize_ahu

        costs, meters, active_time_ms, action_hashes = [], [], [], []
        for step in range(ACTIVE_STEPS + CONTINUATION_STEPS):
            if step in (0, ACTIVE_STEPS, ACTIVE_STEPS + 36):
                replay.require_ram()
            if step == ACTIVE_STEPS:
                handback = thermal_endpoint(env, obs, room_ids)
                if policy is not v13:
                    policy._optimize_ahu = MethodType(default_search, policy)
            start_policy = time.perf_counter()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            if step < ACTIVE_STEPS:
                active_time_ms.append(1000.0 * (time.perf_counter() - start_policy))
            action_hashes.append(replay.array_hash(action["continuous_action"], action["discrete_action"]))
            obs, reward = replay.advance(env, action)
            info, response = env.get_reward_info_and_response()
            terms = replay.c_e_g(response)
            if not np.all(np.isfinite(terms)) or not np.isclose(terms.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(terms)
            dt_seconds = (info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()) * 1e-9
            meters.append({name: power * dt_seconds / 3.6e6 for name, power in meter_powers(info).items()})

        end = thermal_endpoint(env, obs, room_ids)
        e_weight, g_weight = meter_weights(env.reward_function, info, response)
        end_cost_per_w = e_weight + g_weight
        return {
            "branch": branch, "handback": handback, "end": end,
            "active": replay.summarize_cost(costs[:ACTIVE_STEPS]),
            "continuation": replay.summarize_cost(costs[ACTIVE_STEPS:]),
            "combined": replay.summarize_cost(costs),
            "metered_kwh": {
                name: {device: float(sum(sample[device] for sample in samples)) for device in meters[0]}
                for name, samples in (
                    ("active", meters[:ACTIVE_STEPS]), ("continuation", meters[ACTIVE_STEPS:]),
                )
            },
            "action_sha256": action_hashes, "invalid_actions": 0,
            "fallback_actions": policy.action_fallbacks,
            "inverse_rows_added": getattr(policy, "task15_rows_added", 0),
            "inverse_rows_selected": getattr(policy, "task15_rows_selected", 0),
            "policy_mean_ms": float(np.mean(active_time_ms)),
            "policy_p95_ms": float(np.percentile(active_time_ms, 95)),
            "wall_seconds": time.perf_counter() - started,
            "process_peak_rss_mib": get_memory_stats_mb()["peak_ram_mb"],
            "end_cost_per_w": end_cost_per_w.tolist(), "is_ashp": policy.is_ashp,
        }


def compare(case, baseline, trial):
    changed = [left != right for left, right in zip(baseline["action_sha256"], trial["action_sha256"], strict=True)]
    if not any(changed) and (baseline["combined"], baseline["end"]) != (trial["combined"], trial["end"]):
        raise RuntimeError(f"{case.identifier}: identical action traces must reproduce the result")

    def thermal_delta(phase):
        old, new = baseline[phase], trial[phase]
        return {
            "fd_solved_stock_kwh": new["fd_solved_stock_kwh"] - old["fd_solved_stock_kwh"],
            "interior_mass_stock_kwh": new["interior_mass_stock_kwh"] - old["interior_mass_stock_kwh"],
            "tank_k": new["tank_k"] - old["tank_k"],
            "max_abs_zone_air_k": float(np.max(np.abs(np.subtract(new["zone_air"], old["zone_air"])))),
        }

    endpoint = thermal_delta("end")
    base_energy = baseline["metered_kwh"]["active"]
    # Price net stock differences in the dominant metered thermal direction.
    # Include the separate boiler tank debt. Credit only actual metered savings.
    cold = base_energy["boiler_gas"] + base_energy["heat_pump"] * 3.0 > base_energy["chiller"] * 3.5
    electric, gas = baseline["end_cost_per_w"]
    heat_rate = electric / 3.0 if baseline["is_ashp"] else gas
    stock_change = endpoint["fd_solved_stock_kwh"] + endpoint["interior_mass_stock_kwh"]
    building_debt = max(0.0, -stock_change if cold else stock_change)
    tank_debt = 0.0 if baseline["is_ashp"] else max(0.0, -endpoint["tank_k"]) * 6.27e6 / 3.6e6
    rate = heat_rate if cold else electric / 3.5
    penalty = 3.6e6 * (rate * building_debt + gas * tank_debt) / (300.0 * (ACTIVE_STEPS + CONTINUATION_STEPS))
    v13_score = baseline["combined"]["score"]
    candidate_score = trial["combined"]["score"]
    return {
        "scenario": case.identifier,
        "active_actions_changed": sum(changed[:ACTIVE_STEPS]),
        "continuation_actions_changed": sum(changed[ACTIVE_STEPS:]),
        "change_by_stage": {
            stage: {key: trial[stage][key] - baseline[stage][key] for key in ("score", "C", "E", "G")}
            for stage in ("active", "continuation", "combined")
        },
        "handback_delta": thermal_delta("handback"), "final_delta": endpoint,
        "terminal_diagnostic": {
            "mode": "heating" if cold else "cooling",
            "building_debt_kwh": building_debt, "boiler_tank_debt_kwh": tank_debt,
            "score_penalty": penalty,
        },
        "adjusted_score": candidate_score + penalty,
        "improvement_percent": 100.0 * (v13_score - candidate_score) / v13_score,
        "adjusted_improvement_percent": 100.0 * (v13_score - candidate_score - penalty) / v13_score,
    }


def summarize(pairs):
    baseline_scores = [pair["baseline"]["combined"]["score"] for pair in pairs]
    adjusted_scores = [pair["comparison"]["adjusted_score"] for pair in pairs]
    actual_scores = [pair["trial"]["combined"]["score"] for pair in pairs]
    improvement = 1.0 - sum(adjusted_scores) / sum(baseline_scores)
    regressions = [
        pair["comparison"]["scenario"] for base, trial, pair in zip(baseline_scores, adjusted_scores, pairs, strict=True)
        if trial - base > max(ABSOLUTE_TOLERANCE, PER_CASE_TOLERANCE * base)
    ]
    positive = sum(trial < base for base, trial in zip(baseline_scores, adjusted_scores, strict=True))
    fallbacks = sum(pair[arm]["fallback_actions"] for pair in pairs for arm in ("baseline", "trial"))
    changed = sum(pair["comparison"]["active_actions_changed"] for pair in pairs)
    return {
        "paired_cases": len(pairs), "active_actions_changed": changed, "fallback_actions": fallbacks,
        "baseline_mean": float(np.mean(baseline_scores)), "trial_mean": float(np.mean(actual_scores)),
        "improvement_percent": 100.0 * (1.0 - sum(actual_scores) / sum(baseline_scores)),
        "adjusted_improvement_percent": 100.0 * improvement,
        "per_case_regressions": regressions, "cases_improved": positive,
        "pass": improvement >= MIN_IMPROVEMENT and positive >= 2 and not regressions and not fallbacks and changed > 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The screen requires the released V13 thresholds")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    allowed = {f"{row['building']}/{row['weather']}" for row in splits.get_split_scenarios(
        "training_set", splits_path=DEFAULT_SPLITS_PATH)}
    if not {case.identifier for case in task15_audit.CASES} <= allowed:
        raise ValueError("Every screen case must be in training_set")
    audit_file = task15_audit.OUTPUT
    audit = json.loads(audit_file.read_bytes())
    if audit["status"] != "completed":
        raise ValueError("Complete the V13 equipment audit before screening")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in task15_audit.CASES}
    audit_cases = audit["completed_cases"]
    audit_manifest = audit["manifest"]
    if set(audit_cases) != set(configs) or audit_manifest["steps"] != ACTIVE_STEPS:
        raise ValueError("Audit and screen windows must match")
    if (
        compute_simulator_fingerprint() != audit_manifest["simulator_fingerprint"]
        or splits.splits_manifest_sha256(DEFAULT_SPLITS_PATH) != audit_manifest["split_sha256"]
        or any(compute_sha256(Path(__file__).with_name(name)) != expected
               for name, expected in audit_manifest["task15_sources"].items())
        or any(compute_sha256(config / name, normalize_eol=False) != expected
               for label, config in configs.items() for name, expected in audit_manifest["configs"][label].items())
        or any(compute_sha256(REPO_ROOT / "smart_buildings/weather/csv" / f"{station}.csv") != expected
               for station, expected in audit_manifest["weather_csv"].items())
    ):
        raise ValueError("Current simulator, data or audit sources differ from the completed audit")
    source = task15_trial.build_trial_source()
    namespace = {"__name__": "_task15_inverse_trial"}
    exec(compile(source, "<task15_inverse_trial>", "exec"), namespace)
    manifest = {
        "split": "training_set", "workers": 1,
        "v13_audit_sha256": compute_sha256(audit_file), "v13_audit_manifest": audit_manifest,
        "runner_sha256": compute_sha256(Path(__file__)),
        "trial_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "active_steps": ACTIVE_STEPS, "continuation_steps": CONTINUATION_STEPS,
        "minimum_improvement": MIN_IMPROVEMENT, "per_case_relative_tolerance": PER_CASE_TOLERANCE,
        "per_case_absolute_tolerance": ABSOLUTE_TOLERANCE, "min_ram_mib": replay.MIN_RAM_MIB,
    }
    if OUTPUT.exists():
        state = json.loads(OUTPUT.read_bytes())
        if not args.resume or state["manifest"] != manifest:
            parser.error("Resume requires an existing matching manifest")
    else:
        state = {"manifest": manifest, "cases": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(OUTPUT, state)
    try:
        for case in task15_audit.CASES:
            row = state["cases"].setdefault(case.identifier, {})
            if "comparison" in row:
                continue
            print(f"Screening {case.identifier}", flush=True)
            if "baseline" not in row:
                baseline = run_arm(case, configs[case.identifier], namespace["TransferPolicy"])
                reference = audit_cases[case.identifier]
                if (
                    baseline["branch"]["prefix_sha256"] != reference["prefix_sha256"]
                    or baseline["branch"]["state_sha256"] != reference["start_state"]["state_sha256"]
                    or not all(np.isclose(baseline["active"][key], reference["official_score"][key],
                                         rtol=0.0, atol=1e-12) for key in "CEG")
                ):
                    raise RuntimeError(f"{case.identifier}: V13 screen differs from the completed audit window")
                row["baseline"] = baseline
                replay.write_checkpoint(OUTPUT, state)
            row["trial"] = run_arm(case, configs[case.identifier], namespace["TransferPolicy"], row["baseline"])
            row["comparison"] = compare(case, row["baseline"], row["trial"])
            replay.write_checkpoint(OUTPUT, state)
            print(row["comparison"], flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        state["status"] = "paused"
        state["last_error"] = str(exc)
        replay.write_checkpoint(OUTPUT, state)
        return 2
    except Exception as exc:
        state["status"] = "failed"
        state["last_error"] = str(exc)
        replay.write_checkpoint(OUTPUT, state)
        raise
    state["aggregate"] = summarize(list(state["cases"].values()))
    state["status"] = "completed"
    replay.write_checkpoint(OUTPUT, state)
    print(json.dumps(state["aggregate"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
