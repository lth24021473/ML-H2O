"""RAM-aware, single-worker-by-default, resumable benchmark runner for ml_rl."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback
from typing import Any

import numpy as np
import yaml

from ml_rl import (
    DEFAULT_EXPERIMENT_CONFIG_PATH,
    DEFAULT_SPLITS_PATH,
    REPO_ROOT,
)
from ml_rl.eval.splits import (
    get_split_scenarios,
    materialize_scenario,
    splits_manifest_sha256,
    verify_no_data_leakage,
)
from ml_rl.experiments.logger import (
    ExperimentError,
    ExperimentLogger,
    canonical_config_sha256,
    compute_simulator_fingerprint,
    get_memory_stats_mb,
)
from submissions.registry import (
    compute_sha256,
    load_policy_class,
    load_policy_module,
    resolve_policy_path,
)

OFFICIAL_BASELINE_SOURCES = {
    "pid_water": ("smart_buildings/baselines/pid_plus.py", "PIDWaterResetPolicy"),
    "pid": ("smart_buildings/baselines/pid.py", "PIDPolicy"),
    "fixed_setpoint": ("smart_buildings/baselines/fixed_setpoint.py", "FixedSetpointPolicy"),
    "bang_bang": ("smart_buildings/baselines/bang_bang.py", "BangBangPolicy"),
    "all_off": ("smart_buildings/baselines/all_off.py", "AllOffPolicy"),
}


def resolve_policy_metadata(policy_id: str, *, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Return canonical source path, LF SHA-256, and effective policy config."""
    if policy_id in OFFICIAL_BASELINE_SOURCES:
        rel_path, cls_name = OFFICIAL_BASELINE_SOURCES[policy_id]
        abs_path = (repo_root / rel_path).resolve()
        policy_cfg: dict[str, Any] = {}
        return {
            "policy_id": policy_id,
            "source_type": "official_baseline",
            "path": rel_path,
            "class_name": cls_name,
            "source_sha256": compute_sha256(abs_path, normalize_eol=True),
            "policy_config": policy_cfg,
            "policy_config_sha256": canonical_config_sha256(policy_cfg),
        }
    path = resolve_policy_path(policy_id, repo_root=repo_root)
    mod = load_policy_module(policy_id, repo_root=repo_root)
    raw_tune = getattr(mod, "_TUNE", None)
    policy_cfg = dict(raw_tune) if isinstance(raw_tune, dict) else {}
    return {
        "policy_id": policy_id,
        "source_type": "registered_submission",
        "path": path.relative_to(repo_root.resolve()).as_posix(),
        "class_name": "TransferPolicy",
        "source_sha256": compute_sha256(path, normalize_eol=True),
        "policy_config": policy_cfg,
        "policy_config_sha256": canonical_config_sha256(policy_cfg),
    }


def instantiate_policy(policy_id: str, metadata: dict[str, Any], action_spec: Any):
    """Instantiate an official baseline or registered submission policy."""
    if policy_id in OFFICIAL_BASELINE_SOURCES:
        from smart_buildings import evaluate

        cls = evaluate.POLICY_MAP[policy_id]
        return evaluate.initialize_policy(cls, metadata, action_spec)
    cls = load_policy_class(policy_id, repo_root=REPO_ROOT, verify_interface=True)
    return cls(metadata, action_spec)


def evaluate_single_scenario(
    *,
    policy_id: str,
    building: str,
    weather: str,
    steps: int,
    occupancy_seed: int,
    random_seed: int,
    scenarios_dir: Path | None = None,
    generated_scenarios_dir: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    episode_observer=None,
) -> dict[str, Any]:
    """Run one deterministic episode on the unmodified official simulator."""
    for env_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[env_var] = "1"
    os.environ["MPLBACKEND"] = "Agg"

    from absl import logging
    import gin
    from smart_buildings import evaluate

    logging.set_verbosity(logging.ERROR)

    config_dir = materialize_scenario(
        building,
        weather,
        scenarios_dir=scenarios_dir,
        generated_scenarios_dir=generated_scenarios_dir,
        splits_path=splits_path,
        repo_root=REPO_ROOT,
    )
    gin_path = config_dir / "config.gin"

    random.seed(random_seed)
    np.random.seed(random_seed)
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(gin_path))
        gin.bind_parameter(
            "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed",
            int(occupancy_seed),
        )

    env = evaluate.hybrid_action_environment.HybridActionEnvironment()
    try:
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        return _evaluate_episode(env, evaluate, policy_id, config_dir, steps, episode_observer)
    finally:
        env.close()
        del env
        gc.collect()


def _evaluate_episode(env, evaluate, policy_id, config_dir, steps, episode_observer=None):
    metadata = evaluate.create_building_meta_data(env, config_dir)
    action_spec = env.action_spec()
    policy = instantiate_policy(policy_id, metadata, action_spec)

    obs, _ = env.reset()
    if episode_observer is not None:
        episode_observer.start(env)
    total_reward = 0.0
    comfort_loss = 0.0
    energy_cost = 0.0
    carbon_cost = 0.0
    dtypes_match_spec = True
    policy_times: list[float] = []
    sim_seconds = 0.0
    completed = 0
    wall_t0 = time.perf_counter()

    for step_idx in range(steps):
        t0 = time.perf_counter()
        raw_action = evaluate.get_policy_action(policy, obs)
        policy_times.append(time.perf_counter() - t0)
        dtypes_match_spec &= all(
            np.asarray(raw_action[key]).dtype == action_spec[key].dtype
            for key in ("continuous_action", "discrete_action")
        )
        action = evaluate.validate_action(raw_action, action_spec)

        cont = action["continuous_action"]
        disc = action["discrete_action"]
        if not np.all(np.isfinite(cont)) or np.any(np.abs(cont) > 1.00001):
            raise ValueError(f"Invalid continuous action in {policy_id} at step {step_idx}")
        if not np.all((disc == 0) | (disc == 1)):
            raise ValueError(f"Invalid discrete action in {policy_id} at step {step_idx}")

        t1 = time.perf_counter()
        obs, reward, terminated, truncated, _ = env.step(action)
        sim_seconds += time.perf_counter() - t1

        if not np.isfinite(reward):
            raise ValueError(f"Non-finite reward at step {step_idx}")
        total_reward += float(reward)

        reward_info, rr = env.get_reward_info_and_response()
        comfort_loss -= float(rr.productivity_weight) * float(rr.normalized_productivity_regret)
        energy_cost += float(rr.energy_cost_weight) * float(rr.normalized_energy_cost)
        carbon_cost += float(rr.carbon_emission_weight) * float(rr.normalized_carbon_emission)
        completed = step_idx + 1
        if episode_observer is not None:
            episode_observer.record(env, reward_info, rr, final=completed == steps)
        if terminated or truncated:
            break

    wall_seconds = time.perf_counter() - wall_t0
    if completed != steps:
        raise RuntimeError(f"Episode ended early at {completed}/{steps} steps")

    mean_reward = total_reward / completed
    score = abs(total_reward) / completed
    c_mean = comfort_loss / completed
    e_mean = energy_cost / completed
    g_mean = carbon_cost / completed
    if not np.isclose(c_mean + e_mean + g_mean, score, atol=1e-6):
        raise ValueError(
            f"Reward decomposition mismatch: {c_mean + e_mean + g_mean} vs {score}"
        )

    mem = get_memory_stats_mb()
    num_zones = len(metadata["zone_temp_indices"])
    num_ahus = len(metadata["ahu_zone_assignments"])

    return {
        "episode_steps": completed,
        "total_reward": total_reward,
        "comfort_loss": c_mean,
        "energy_cost": e_mean,
        "carbon_cost": g_mean,
        "mean_per_step_reward": mean_reward,
        "benchmark_score": score,
        "wall_clock_runtime_s": wall_seconds,
        "policy_inference_ms": 1000.0 * statistics.mean(policy_times),
        "policy_inference_p95_ms": 1000.0 * float(np.percentile(policy_times, 95)),
        "simulation_ms": 1000.0 * sim_seconds / completed,
        "peak_ram_mb": mem["peak_ram_mb"],
        "system_avail_ram_mb": mem["system_avail_ram_mb"],
        "num_zones": num_zones,
        "num_ahus": num_ahus,
        "invalid_actions": 0,
        "action_dtypes_match_spec": dtypes_match_spec,
        "policy_fallback_actions": getattr(policy, "action_fallbacks", None),
    }


def run_benchmark(
    *,
    experiment_id: str,
    split_name: str,
    policy_ids: list[str],
    output_dir: Path,
    steps: int,
    random_seed: int = 42,
    occupancy_seed: int = 17321,
    workers: int = 1,
    resume: bool = False,
    min_available_ram_mb: float = 250.0,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    scenarios_dir: Path | None = None,
    evaluator_fn=evaluate_single_scenario,
    allow_strict_final_ood: bool = False,
    conclusion: str | None = None,
    training_scenarios: list[str] | None = None,
    validation_scenarios: list[str] | None = None,
) -> dict[str, Any]:
    """Execute a reproducible, RAM-safe, resumable benchmark over a named split."""
    if workers != 1:
        raise ExperimentError(
            f"Multi-worker execution (workers={workers}) is disabled by default on this host "
            "due to RAM constraints. Keep workers=1."
        )
    if split_name == "strict_final_ood" and not allow_strict_final_ood:
        raise ExperimentError(
            "strict_final_ood is LOCKED against accidental evaluation during development. "
            "Pass allow_strict_final_ood=True only at final milestone evaluation."
        )

    if validation_scenarios is not None and split_name != "validation_set":
        raise ExperimentError("Validation scenario selection requires split validation_set.")

    verify_no_data_leakage(splits_path=splits_path)
    manifest_hash = splits_manifest_sha256(splits_path)
    scenarios = get_split_scenarios(split_name, splits_path=splits_path)
    scenario_pairs = [(s["building"], s["weather"]) for s in scenarios]
    if training_scenarios is not None:
        allowed = {f"{building}/{weather}" for building, weather in scenario_pairs}
        selected = set(training_scenarios)
        if split_name != "training_set" or not selected or selected - allowed:
            raise ExperimentError("Scenario selection requires a nonempty subset of training_set.")
        scenario_pairs = [
            (building, weather) for building, weather in scenario_pairs
            if f"{building}/{weather}" in selected
        ]
    if validation_scenarios is not None:
        fast_dev_pairs = {
            (s["building"], s["weather"])
            for s in get_split_scenarios("fast_dev", splits_path=splits_path)
        }
        selected = set(validation_scenarios)
        scenario_pairs = [
            (building, weather) for building, weather in scenario_pairs
            if (building, weather) not in fast_dev_pairs and f"{building}/{weather}" in selected
        ]
        if not selected or len(scenario_pairs) != len(selected):
            raise ExperimentError(
                "Validation scenario selection requires a nonempty subset of validation_set outside fast_dev."
            )
    policy_meta = {pid: resolve_policy_metadata(pid) for pid in policy_ids}

    logger = ExperimentLogger(
        experiment_id=experiment_id,
        output_dir=output_dir,
        split_name=split_name,
        dataset_manifest_sha256=manifest_hash,
        expected_scenarios=scenario_pairs,
        policies=policy_meta,
        episode_steps=steps,
        random_seed=random_seed,
        occupancy_seed=occupancy_seed,
        configuration={
            "workers": workers,
            "min_available_ram_mb": min_available_ram_mb,
            "splits_path": str(splits_path),
        },
        resume=resume,
    )

    interrupted = False
    had_failure = False
    for pid in policy_ids:
        p_sha = policy_meta[pid]["source_sha256"]
        p_cfg_sha = policy_meta[pid]["policy_config_sha256"]
        for building, weather in scenario_pairs:
            cached = logger.load_completed_record(pid, building, weather)
            if cached is not None:
                print(
                    f"[SKIP/RESUME] {pid:10s} {building}/{weather} "
                    f"score={cached['benchmark_score']:.6f}",
                    flush=True,
                )
                continue

            mem_before = get_memory_stats_mb()
            avail_mb = mem_before.get("system_avail_ram_mb")
            if avail_mb is not None and avail_mb < min_available_ram_mb:
                print(
                    f"[SAFE STOP] Available RAM {avail_mb:.1f} MB < threshold "
                    f"{min_available_ram_mb:.1f} MB before {pid} {building}/{weather}. "
                    "Saving completed progress and stopping safely.",
                    flush=True,
                )
                interrupted = True
                break

            try:
                metrics = evaluator_fn(
                    policy_id=pid,
                    building=building,
                    weather=weather,
                    steps=steps,
                    occupancy_seed=occupancy_seed,
                    random_seed=random_seed,
                    scenarios_dir=scenarios_dir,
                )
                record = {
                    "experiment_id": experiment_id,
                    "git_commit": logger.git_commit,
                    "simulator_fingerprint": logger.simulator_fingerprint,
                    "policy_id": pid,
                    "policy_source_sha256": p_sha,
                    "policy_config_sha256": p_cfg_sha,
                    "dataset_manifest_sha256": manifest_hash,
                    "configuration": logger.configuration,
                    "random_seed": random_seed,
                    "occupancy_seed": occupancy_seed,
                    "building": building,
                    "weather": weather,
                    **metrics,
                    "status": "completed",
                    "conclusion": None,
                }
                logger.log_scenario_result(record)
                print(
                    f"[DONE] {pid:10s} {building}/{weather:13s} "
                    f"score={metrics['benchmark_score']:.6f} "
                    f"(C={metrics['comfort_loss']:.5f} E={metrics['energy_cost']:.5f} "
                    f"G={metrics['carbon_cost']:.5f}) | "
                    f"pol={metrics['policy_inference_ms']:.2f}ms "
                    f"sim={metrics['simulation_ms']:.2f}ms "
                    f"wall={metrics['wall_clock_runtime_s']:.1f}s "
                    f"peak={metrics['peak_ram_mb']}MB",
                    flush=True,
                )
            except Exception as exc:
                had_failure = True
                mem_err = get_memory_stats_mb()
                logger.log_scenario_result(
                    {
                        "experiment_id": experiment_id,
                        "git_commit": logger.git_commit,
                        "policy_id": pid,
                        "policy_source_sha256": p_sha,
                        "dataset_manifest_sha256": manifest_hash,
                        "configuration": logger.configuration,
                        "random_seed": random_seed,
                        "occupancy_seed": occupancy_seed,
                        "building": building,
                        "weather": weather,
                        "episode_steps": 0,
                        "total_reward": 0.0,
                        "comfort_loss": 0.0,
                        "energy_cost": 0.0,
                        "carbon_cost": 0.0,
                        "mean_per_step_reward": 0.0,
                        "benchmark_score": float("nan"),
                        "wall_clock_runtime_s": 0.0,
                        "policy_inference_ms": 0.0,
                        "peak_ram_mb": mem_err["peak_ram_mb"],
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "conclusion": None,
                    }
                )
                print(f"[FAILED] {pid} {building}/{weather}: {exc}", flush=True)
        if interrupted:
            break

    final_status = "interrupted" if interrupted else ("failed" if had_failure else "completed")
    return logger.build_summary(status=final_status, conclusion=conclusion)


def main(argv: list[str] | None = None) -> int:
    defaults = yaml.safe_load(DEFAULT_EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--split", default="fast_dev")
    parser.add_argument("--policies", nargs="+", default=["pid_water", "v_7", "v_9", "v_10"])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--training-scenarios", nargs="+", metavar="BUILDING/WEATHER")
    selection.add_argument("--validation-scenarios", nargs="+", metavar="BUILDING/WEATHER")
    parser.add_argument("--steps", type=int, default=int(defaults["episodes"]["fast_dev_steps"]))
    parser.add_argument("--random-seed", type=int, default=int(defaults["seeds"]["random_seed"]))
    parser.add_argument("--occupancy-seed", type=int, default=int(defaults["seeds"]["occupancy_seed"]))
    parser.add_argument("--workers", type=int, default=int(defaults["execution"]["workers"]))
    parser.add_argument(
        "--min-avail-ram-mb",
        type=float,
        default=float(defaults["execution"]["min_available_ram_mb"]),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--conclusion", default=None)
    args = parser.parse_args(argv)

    out_dir = args.output_dir or (
        REPO_ROOT / defaults["execution"]["results_root"] / args.experiment_id
    )
    summary = run_benchmark(
        experiment_id=args.experiment_id,
        split_name=args.split,
        policy_ids=args.policies,
        output_dir=out_dir,
        steps=args.steps,
        random_seed=args.random_seed,
        occupancy_seed=args.occupancy_seed,
        workers=args.workers,
        resume=args.resume,
        min_available_ram_mb=args.min_avail_ram_mb,
        conclusion=args.conclusion,
        training_scenarios=args.training_scenarios,
        validation_scenarios=args.validation_scenarios,
    )
    print(f"\nSummary saved -> {out_dir / 'summary.json'} | status={summary['status']}", flush=True)
    return 0 if summary["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
