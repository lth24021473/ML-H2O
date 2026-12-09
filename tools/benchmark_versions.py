"""Reproducible, resumable comparison of submission policies on public scenarios.

Examples (run from the repository root):
  python tools/benchmark_versions.py --steps 288 --workers 2 --output results/smoke
  python tools/benchmark_versions.py --workers 4 --output results/versions
  python tools/benchmark_versions.py --report-only --output results/versions

Only complete 8640-step runs over all 30 public scenarios are labelled as a
full training score. Short runs are smoke tests, never Kaggle score estimates.
The simulator and reward are unchanged; charts and large grid logs are omitted.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FULL_STEPS = 8640
V10_VARIANTS = {
    "v10_phys": (0, 0, 0, 0),
    "v10_oat": (1, 0, 0, 0),
    "v10_oat_bank": (1, 0, 0, 1),
    "v10_res": (0, 1, 0, 0),
    "v10_val": (0, 0, 1, 0),
    "v10_all": (1, 1, 1, 0),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_source(policy: str) -> Path:
    if policy == "v8_ml":
        return ROOT / "submissions/Offline ML + Physics EMPC/v_8.py"
    if policy in V10_VARIANTS:
        policy = "v_10"
    for directory in (
        ROOT / "submissions",
        ROOT / "submissions/experiments",
        ROOT / "submissions/Physics-based Adaptive EMPC",
    ):
        path = directory / f"{policy}.py"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No source file for policy {policy}")


def tuning_variable(policy: str) -> str:
    if policy == "v8_ml":
        return "V8_TUNE"
    if policy in V10_VARIANTS:
        return "V10_TUNE"
    return f"{policy.replace('_', '').upper()}_TUNE"


def load_policy(job: dict):
    path = policy_source(job["policy"])
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != job["source_sha256"]:
        raise RuntimeError(f"Policy source changed after the benchmark started: {path}")
    # Re-import per job so variants that share the same source do not reuse
    # a module whose tuning was initialized by a different job.
    name = f"_benchmark_{job['policy']}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    variable = tuning_variable(job["policy"])
    previous = os.environ.get(variable)
    try:
        os.environ[variable] = job["tuning"]
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous
    return module.TransferPolicy


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def source_metrics(policy: str) -> dict:
    path = policy_source(policy)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return {
        "policy": policy,
        "source_sha256": digest(path),
        "lines": len(source.splitlines()),
        "bytes": path.stat().st_size,
        "functions": len(functions),
        "branches": sum(isinstance(n, (ast.If, ast.For, ast.While, ast.IfExp)) for n in ast.walk(tree)),
    }


def matches_job(result: dict, job: dict) -> bool:
    return (
        all(result.get(key) == value for key, value in job.items())
        and result.get("total_steps") == job["steps"]
        and isinstance(result.get("mean_loss"), (int, float))
        and 0 <= result["mean_loss"] < float("inf")
    )


def run_one(job: dict) -> dict:
    # One thread per worker avoids BLAS oversubscription. Gin and numba random
    # generators are process-local; never share environments across threads.
    os.chdir(ROOT)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(ROOT / "results" / ".matplotlib")
    os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "results" / ".numba")
    os.environ["PYTHONUTF8"] = "1"
    random.seed(job["seed"])

    import gin
    import numpy as np
    from smart_buildings import evaluate

    np.random.seed(job["seed"])
    config_dir = ROOT / "smart_buildings" / "training_scenarios" / job["scenario"]
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(config_dir / "config.gin"))
        gin.bind_parameter("randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed", job["seed"])
    env = evaluate.hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    metadata = evaluate.create_building_meta_data(env, config_dir)
    action_spec = env.action_spec()
    policy = load_policy(job)(metadata, action_spec)
    obs, _ = env.reset()
    total_reward = 0.0
    components = dict(comfort_loss=0.0, energy_loss=0.0, carbon_loss=0.0)
    action_times = []
    simulation_seconds = 0.0
    started = time.perf_counter()
    completed = 0
    hourly = {}
    diagnostic = {"occupied_steps": 0, "empty_steps": 0, "empty_loss_sum": 0.0,
                  "occupied_loss_sum": 0.0, "morning_loss_sum": 0.0}
    trace_path = Path(job["summary_path"]).with_name("progress.json")
    for index in range(job["steps"]):
        t0 = time.perf_counter()
        action = evaluate.validate_action(policy.get_action(obs), action_spec)
        action_times.append(time.perf_counter() - t0)
        continuous, discrete = action["continuous_action"], action["discrete_action"]
        if not np.all(np.isfinite(continuous)) or np.any(np.abs(continuous) > 1.00001):
            raise ValueError(f"Invalid continuous action at step {index}")
        if not np.all((discrete == 0) | (discrete == 1)):
            raise ValueError(f"Invalid discrete action at step {index}")
        t0 = time.perf_counter()
        obs, reward, terminated, truncated, _ = env.step(action)
        simulation_seconds += time.perf_counter() - t0
        if not np.isfinite(reward):
            raise ValueError(f"Nonfinite reward at step {index}")
        total_reward += float(reward)
        _, response = env.get_reward_info_and_response()
        components["comfort_loss"] -= response.productivity_weight * response.normalized_productivity_regret
        components["energy_loss"] += response.energy_cost_weight * response.normalized_energy_cost
        components["carbon_loss"] += response.carbon_emission_weight * response.normalized_carbon_emission
        timestamp = env.building.current_timestamp
        hour = str(timestamp.hour)
        bucket = hourly.setdefault(hour, {"steps": 0, "loss_sum": 0.0, "comfort_sum": 0.0,
                                         "energy_sum": 0.0, "carbon_sum": 0.0})
        bucket["steps"] += 1
        bucket["loss_sum"] -= float(reward)
        bucket["comfort_sum"] -= response.productivity_weight * response.normalized_productivity_regret
        bucket["energy_sum"] += response.energy_cost_weight * response.normalized_energy_cost
        bucket["carbon_sum"] += response.carbon_emission_weight * response.normalized_carbon_emission
        occupied = response.total_occupancy > 0
        diagnostic["occupied_steps" if occupied else "empty_steps"] += 1
        diagnostic["occupied_loss_sum" if occupied else "empty_loss_sum"] -= float(reward)
        if occupied and 6 <= timestamp.hour < 8:
            diagnostic["morning_loss_sum"] -= float(reward)
        completed = index + 1
        if completed % 288 == 0:
            write_json(trace_path, {
                "policy": job["policy"], "scenario": job["scenario"], "steps": completed,
                "mean_loss": -total_reward / completed,
                "elapsed_seconds": time.perf_counter() - started,
            })
        if terminated or truncated:
            break
    if completed != job["steps"]:
        raise RuntimeError(f"Episode ended at {completed}, expected {job['steps']}")
    result = {
        **job,
        "total_steps": completed,
        "total_reward": total_reward,
        "mean_loss": abs(total_reward) / completed,
        **{key: value / completed for key, value in components.items()},
        "policy_ms": 1000 * statistics.mean(action_times),
        "policy_p95_ms": 1000 * float(np.percentile(action_times, 95)),
        "simulation_ms": 1000 * simulation_seconds / completed,
        "wall_seconds": time.perf_counter() - started,
        "num_zones": len(metadata["zone_temp_indices"]),
        "num_ahus": len(metadata["ahu_zone_assignments"]),
        "hourly": hourly,
        "diagnostic": diagnostic,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    # The three losses must reconstruct the actual simulator reward.
    if not np.isclose(sum(result[k] for k in components), result["mean_loss"], atol=1e-6):
        raise ValueError("Reward component reconstruction mismatch")
    write_json(Path(job["summary_path"]), result)
    return result


def build_report(output: Path, manifest: dict) -> dict:
    by_policy = {policy: {} for policy in manifest["policies"]}
    for job in manifest["jobs"]:
        path = Path(job["summary_path"])
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if matches_job(result, job):
            by_policy[job["policy"]][job["scenario"]] = result
    common = set.intersection(*(set(rows) for rows in by_policy.values()))
    rows = []
    for policy, results in by_policy.items():
        row = {**source_metrics(policy), "completed_scenarios": len(results), "paired_scenarios": len(common)}
        if common:
            for key in ("mean_loss", "comfort_loss", "energy_loss", "carbon_loss", "policy_ms", "policy_p95_ms"):
                row[key] = statistics.mean(results[scenario][key] for scenario in common)
            row["worst_scenario_loss"] = max(results[scenario]["mean_loss"] for scenario in common)
        rows.append(row)
    if common:
        v1 = next((r["mean_loss"] for r in rows if r["policy"] == "v_1"), None)
        previous = None
        for row in rows:
            score = row["mean_loss"]
            row["improvement_vs_v1_percent"] = 100 * (v1 - score) / v1 if v1 else None
            row["improvement_vs_previous_percent"] = 100 * (previous - score) / previous if previous else None
            previous = score
    report = {
        "measurement": "full_public_training" if manifest["steps"] == FULL_STEPS and len(common) == 30 else (
            "full_episode_subset" if manifest["steps"] == FULL_STEPS else (
                "seven_day_screening" if manifest["steps"] == 2016 else "short_smoke_test")),
        "steps_per_scenario": manifest["steps"],
        "paired_scenarios": sorted(common),
        "kaggle_best_user_reported": 0.00952,
        "kaggle_best_version": "unknown",
        "note": "Public training losses and user-reported Kaggle score use different scenarios; do not equate them.",
        "rows": rows,
    }
    write_json(output / "comparison.json", report)
    print(f"\n{report['measurement']}: {len(common)} paired scenarios, {manifest['steps']} steps each", flush=True)
    print("policy  lines  mean_loss  vs_V1_%  policy_ms  completed", flush=True)
    for row in rows:
        score = row.get("mean_loss")
        improvement = row.get("improvement_vs_v1_percent")
        print(f"{row['policy']:<7} {row['lines']:5}  "
              f"{score if score is not None else float('nan'):.6f}  "
              f"{improvement if improvement is not None else float('nan'):7.2f}  "
              f"{row.get('policy_ms', float('nan')):9.3f}  {row['completed_scenarios']}", flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policies", nargs="+", default=[f"v_{i}" for i in range(1, 8)])
    parser.add_argument("--scenarios", nargs="+", help="Exact building/weather pairs; default is all 30 public scenarios")
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17321)
    parser.add_argument("--tune", action="append", default=[], metavar="POLICY=JSON",
                        help="Override tuning for one benchmark policy")
    parser.add_argument("--output", type=Path, default=Path("results/versions"))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.report_only:
        build_report(output, json.loads((output / "manifest.json").read_text(encoding="utf-8")))
        return 0
    if args.steps <= 0 or args.workers <= 0:
        parser.error("steps and workers must be positive")
    import yaml
    training = yaml.safe_load((ROOT / "smart_buildings/training_set.yaml").read_text(encoding="utf-8"))
    available = [f"{item['building']}/{item['weather']}" for item in training["scenarios"]]
    scenarios = args.scenarios or available
    if not set(scenarios) <= set(available):
        parser.error("Only public training scenarios are supported")
    overrides = {}
    for entry in args.tune:
        policy, _, raw = entry.partition("=")
        try:
            override = json.loads(raw)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid --tune {entry!r}: {exc.msg}")
        if policy not in args.policies or not isinstance(override, dict):
            parser.error("--tune must be POLICY=JSON for a selected policy and a JSON object")
        overrides.setdefault(policy, {}).update(override)
    tunings = {}
    for policy in args.policies:
        base = os.environ.get(tuning_variable(policy), "{}")
        if policy in V10_VARIANTS or policy in overrides:
            tune = json.loads(base)
            if policy in V10_VARIANTS:
                tune.update(zip(
                    ("use_ml_oat", "use_ml_res", "use_ml_val", "oat_bank_only"),
                    V10_VARIANTS[policy],
                ))
            tune.update(overrides.get(policy, {}))
            base = json.dumps(tune, sort_keys=True)
        tunings[policy] = base
    jobs = []
    for scenario in scenarios:
        config_dir = ROOT / "smart_buildings/training_scenarios" / scenario
        config_hashes = {p.name: digest(p) for p in config_dir.iterdir() if p.is_file()}
        for policy in args.policies:
            job = {
                "policy": policy, "scenario": scenario, "steps": args.steps, "seed": args.seed,
                "source_sha256": digest(policy_source(policy)),
                "config_hashes": config_hashes,
                "tuning": tunings[policy],
                "summary_path": str(output / scenario / policy / "summary.json"),
            }
            jobs.append(job)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "steps": args.steps,
        "policies": args.policies, "seed": args.seed, "jobs": jobs,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "numba", "pandas", "scipy", "gin-config")},
        "python": sys.version,
    }
    write_json(output / "manifest.json", manifest)
    pending = []
    for job in jobs:
        path = Path(job["summary_path"])
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if matches_job(previous, job):
                continue
        pending.append(job)
    print(f"Running {len(pending)}/{len(jobs)} jobs with {args.workers} workers", flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in pending}
        for future in as_completed(futures):
            job = futures[future]
            try:
                result = future.result()
                print(f"DONE {job['policy']} {job['scenario']} loss={result['mean_loss']:.7f} "
                      f"policy={result['policy_ms']:.2f}ms sim={result['simulation_ms']:.2f}ms "
                      f"wall={result['wall_seconds']:.1f}s", flush=True)
            except Exception:
                failure = {"policy": job["policy"], "scenario": job["scenario"], "traceback": traceback.format_exc()}
                failures.append(failure)
                print(f"FAILED {job['policy']} {job['scenario']}: {failure['traceback']}", flush=True)
            build_report(output, manifest)
    write_json(output / "failures.json", failures)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
