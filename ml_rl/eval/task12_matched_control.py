"""Test one local Task 12 policy on the fixed 36-step training windows."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import statistics
import sys
import time

from ml_rl.eval import task12_open_loop as windows

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task10_runner as replay
from ml_rl.experiments.logger import get_memory_stats_mb
from submissions.registry import compute_sha256


SCORE_TOLERANCE = 1e-8
MIN_IMPROVEMENT_PERCENT = 1.0


def load_candidate(path, variant):
    label = f"_task12_{variant}_candidate"
    spec = spec_from_file_location(label, path)
    module = module_from_spec(spec)
    sys.modules[label] = module
    source = path.read_bytes()
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module, hashlib.sha256(source.replace(b"\r\n", b"\n")).hexdigest()


def run_window(case, config, reference, candidate_class):
    started = time.perf_counter()
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        baseline = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        prefix = hashlib.sha256()
        for idx in range(case.prefix):
            if idx % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, baseline.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
            prefix.update(digest.encode())
        if baseline.action_fallbacks:
            raise RuntimeError(f"{case.identifier}: fallback encountered in V13 prefix")
        rooms = [zone["room_id"] for zone in baseline.zones]
        state = replay.observe_physics(env, rooms)
        sim = env.building.simulator
        branch = replay.array_hash(obs, sim.building.temp, [state["tank_k"], state["oat_k"]])
        if (prefix.hexdigest(), branch, state["timestamp"]) != (
            reference["prefix_sha256"], reference["branch_state_sha256"], reference["anchor_timestamp"],
        ):
            raise RuntimeError(f"{case.identifier}: branch replay differs from cached V13")

        candidate = candidate_class(metadata, spec)
        if [zone["room_id"] for zone in candidate.zones] != rooms:
            raise ValueError("Candidate zone order must match V13")
        # Carry forward only the state V13 built causally during the prefix.
        # Any candidate-only fields, such as its geometry capacity, remain.
        candidate_fields = sorted(candidate.__dict__.keys() - baseline.__dict__.keys())
        candidate.__dict__.update(deepcopy(baseline.__dict__))
        reference_action = replay.checked_action(evaluate, baseline.get_action(obs), spec)
        if baseline.action_fallbacks:
            raise RuntimeError(f"{case.identifier}: V13 fallback on the first branch action")
        costs, inference_ms = [], []
        first = None
        for idx in range(windows.STEPS):
            start = time.perf_counter()
            raw_action = candidate.get_action(obs)
            inference_ms.append(1000 * (time.perf_counter() - start))
            action = replay.checked_action(evaluate, raw_action, spec)
            if idx == 0:
                cont_delta = np.abs(action["continuous_action"] - reference_action["continuous_action"])
                disc_delta = action["discrete_action"] != reference_action["discrete_action"]
                first = {
                    "changed": bool(np.any(cont_delta > 0) or np.any(disc_delta)),
                    "continuous_commands_changed": int(np.count_nonzero(cont_delta)),
                    "continuous_max_abs_delta": float(np.max(cont_delta)),
                    "discrete_commands_changed": int(np.count_nonzero(disc_delta)),
                }
            obs, reward = replay.advance(env, action)
            _, response = env.get_reward_info_and_response()
            cost = replay.c_e_g(response)
            if not np.all(np.isfinite(cost)) or not np.isclose(cost.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(cost)
        score = replay.summarize_cost(costs)
        end_state = replay.observe_physics(env, rooms)
    base_score = reference["baseline_score_context"]
    delta = {key: score[key] - base_score[key] for key in ("score", "C", "E", "G")}
    return {
        "scenario": case.identifier, "prefix_steps": case.prefix,
        "prefix_sha256": prefix.hexdigest(), "branch_sha256": branch,
        "baseline": base_score, "candidate": score, "candidate_minus_baseline": delta,
        "first_action": first, "candidate_init_fields_preserved": candidate_fields,
        "candidate_end_tank_k": end_state["tank_k"],
        "wall_seconds": time.perf_counter() - started,
        "policy_mean_ms": statistics.mean(inference_ms),
        "policy_p95_ms": float(np.percentile(inference_ms, 95)),
        "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
        "invalid_actions": 0, "policy_fallbacks": candidate.action_fallbacks,
    }


def aggregate(results):
    reference = statistics.mean(row["baseline"]["score"] for row in results)
    candidate = statistics.mean(row["candidate"]["score"] for row in results)
    fallbacks = sum(row["policy_fallbacks"] for row in results)
    regressions = [
        row["scenario"] for row in results
        if row["candidate_minus_baseline"]["score"] > SCORE_TOLERANCE
    ]
    improvement = 100 * (reference - candidate) / reference if reference > 0 else None
    return {
        "cases": len(results), "baseline_mean": reference, "candidate_mean": candidate,
        "mean_delta": candidate - reference,
        "mean_improvement_percent": improvement,
        "regressions_above_tolerance": regressions, "policy_fallbacks": fallbacks,
        "first_actions_changed": sum(row["first_action"]["changed"] for row in results),
        "passed_short_gate": (
            len(results) == len(windows.CASES) and improvement is not None
            and improvement >= MIN_IMPROVEMENT_PERCENT and fallbacks == 0
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("coupled", "wall"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("This gate requires released V13 thresholds")
    source = args.source.resolve(strict=True)
    try:
        candidate_path = source.relative_to(REPO_ROOT / "results")
    except ValueError:
        parser.error("Candidate source must be a local Task 12 file in results/")
    if source.suffix != ".py":
        parser.error("Candidate source must be a Python file")

    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    training = splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)
    allowed = {f"{row['building']}/{row['weather']}" for row in training}
    expected_cases = {case.identifier for case in windows.CASES}
    if not expected_cases <= allowed:
        raise ValueError("All gate windows must belong to training_set")
    configs = {
        case.identifier: splits.materialize_scenario(case.building, case.weather)
        for case in windows.CASES
    }
    reference_bytes = windows.OUTPUT.read_bytes()
    reference = json.loads(reference_bytes)
    if reference["status"] != "completed" or reference["manifest"] != windows.manifest_for(configs):
        raise ValueError("Reference audit must be completed with matching source, cases, and seeds")
    baseline = reference["completed_windows"]
    if set(baseline) != expected_cases:
        raise ValueError("Reference audit does not contain the expected training windows")
    for case in windows.CASES:
        row = baseline[case.identifier]
        if (
            row["scenario"] != case.identifier or row["anchor_step"] != case.prefix
            or row["forecast_steps"] != windows.STEPS or row["baseline_score_context"]["steps"] != windows.STEPS
            or row["invalid_actions"] != 0 or row["policy_fallback_actions"] != 0
            or not all(np.isfinite(row["baseline_score_context"][key]) for key in ("score", "C", "E", "G"))
        ):
            raise ValueError(f"{case.identifier}: invalid cached baseline window")

    trial, candidate_hash = load_candidate(source, args.variant)
    expected_policy = benchmark.resolve_policy_metadata(replay.BASELINE_ID)
    if dict(trial._TUNE) != expected_policy["policy_config"]:
        raise ValueError("The ablation requires the same V13 thresholds as the reference")
    path = REPO_ROOT / f"results/ml_rl_experiments/task122_{args.variant}_matched36/checkpoint.json"
    manifest = {
        "variant": args.variant, "split": "training_set", "workers": 1, "steps": windows.STEPS,
        "score_tolerance": SCORE_TOLERANCE,
        "minimum_improvement_percent": MIN_IMPROVEMENT_PERCENT,
        "candidate_path": f"results/{candidate_path.as_posix()}", "candidate_sha256": candidate_hash,
        "candidate_config_sha256": expected_policy["policy_config_sha256"],
        "runner_sha256": compute_sha256(Path(__file__)),
        "reference_checkpoint_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "reference_manifest": reference["manifest"],
    }
    if path.exists():
        if not args.resume:
            parser.error(f"{path} already exists. Use --resume.")
        state = json.loads(path.read_bytes())
        if state["manifest"] != manifest:
            parser.error("Cannot resume across candidate, reference, or protocol changes")
    else:
        state = {"manifest": manifest, "completed_pairs": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(path, state)
    try:
        for case in windows.CASES:
            if case.identifier in state["completed_pairs"]:
                continue
            print(f"Testing {args.variant} in {case.identifier}, {windows.STEPS} steps", flush=True)
            row = run_window(case, configs[case.identifier], baseline[case.identifier], trial.TransferPolicy)
            state["completed_pairs"][case.identifier] = row
            replay.write_checkpoint(path, state)
            print(f"{case.identifier}: score delta {row['candidate_minus_baseline']['score']:+.9g}", flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        state["status"] = "paused"
        replay.write_checkpoint(path, state)
        print(str(exc) or "Paused; completed pairs saved.", flush=True)
        return 2
    except Exception as exc:
        state["status"] = "failed"
        state["last_error"] = str(exc)
        replay.write_checkpoint(path, state)
        raise
    state["status"] = "completed"
    state["aggregate"] = aggregate(list(state["completed_pairs"].values()))
    replay.write_checkpoint(path, state)
    print(json.dumps(state["aggregate"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
