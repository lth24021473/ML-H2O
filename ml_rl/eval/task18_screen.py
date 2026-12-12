"""Paired, resumable Task 18 screening & ablation harness for V22 SHE-MPC.

Supports:
  - short_h1: 4 target training windows (36 active + 72 continuation WITHOUT resetting observer)
  - short_h2: 4 target training preheat windows (23:00->06:00 active + 3h post-06:00 continuation WITHOUT resetting observer)
  - stage1a:  6 training_set scenarios x 720 steps (paired vs frozen v_13_physics)
  - stage1b:  3 multi-building training_set scenarios x 1152 steps (paired vs frozen v_13_physics)
  - fast_dev: 4 fast_dev scenarios x 2016 steps (locked single config only)
  - val:      disjoint validation_set scenarios outside fast_dev (locked single config only)

Strictly enforces:
  - workers = 1, env.close() + gc.collect() per arm, RAM guard >= 250 MiB
  - Atomic per-case JSON checkpointing + --resume with provenance hash verification
  - Reports BOTH official score AND terminal-adjusted score (never replaces official score)
  - Reports BOTH mean loss reduction % AND per-scenario reduction %
  - Reports actual measured inference mean/p95/max ms/step and peak RSS MiB
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task10_runner as replay
from ml_rl.eval.physics_headroom import meter_powers, meter_weights
from ml_rl.eval.task15_screen import thermal_endpoint
from ml_rl.eval.task18_v22_she_mpc import V22SHEMPCPolicy, resolve_v22_config
from ml_rl.experiments.logger import compute_simulator_fingerprint, get_memory_stats_mb
from submissions.registry import compute_sha256

V13_PATH = REPO_ROOT / "submissions/physics/adaptive_empc/v_13_physics.py"
V22_DEV_PATH = REPO_ROOT / "ml_rl/eval/task18_v22_she_mpc.py"


@dataclass(frozen=True)
class WindowCase:
    name: str
    building: str
    weather: str
    prefix: int
    active: int
    continuation: int

    @property
    def identifier(self) -> str:
        return f"{self.building}/{self.weather}"


SHORT_H1_CASES = (
    WindowCase("b2_fb2_occ", "building_train_2", "fairbanks_2", 300, 36, 72),
    WindowCase("b1_den7_occ", "building_train_1", "denver_7", 324, 36, 72),
    WindowCase("b1_fb1_tue", "building_train_1", "fairbanks_1", 588, 36, 72),
    WindowCase("b1_phx5_occ", "building_train_1", "phoenix_5", 396, 36, 72),
)

SHORT_H2_CASES = (
    # Prefix 204 = Sun 23:00 (starts 06:00 Sun -> +17h = 204 steps), active 84 = 23:00->06:00 Mon, cont 36 = 06:00->09:00 Mon
    WindowCase("b2_fb2_mon_pre", "building_train_2", "fairbanks_2", 204, 84, 36),
    # b1/fairbanks_1 Monday 2023-01-02 is holiday -> test Tuesday preheat: prefix 492 = Mon 23:00, active 84 -> Tue 06:00, cont 36 -> Tue 09:00
    WindowCase("b1_fb1_tue_pre", "building_train_1", "fairbanks_1", 492, 84, 36),
    WindowCase("b1_den7_mon_pre", "building_train_1", "denver_7", 204, 84, 36),
    WindowCase("b1_phx5_mon_pre", "building_train_1", "phoenix_5", 204, 84, 36),
)

STAGE1A_SCENARIOS = (
    ("building_train_2", "fairbanks_2"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "denver_7"),
    ("building_train_1", "atlanta_2"),
    ("building_train_1", "phoenix_5"),
    ("building_train_1", "singapore_8"),
)

STAGE1B_SCENARIOS = (
    ("building_train_2", "fairbanks_2"),
    ("building_train_1", "denver_7"),
    ("building_train_5", "denver_3"),
)


def _compute_terminal_adjustment(
    baseline_end: dict[str, Any],
    trial_end: dict[str, Any],
    base_meters: dict[str, float],
    end_cost_per_w: list[float],
    is_ashp: bool,
    total_scored_steps: int,
) -> dict[str, Any]:
    fd_delta = trial_end["fd_solved_stock_kwh"] - baseline_end["fd_solved_stock_kwh"]
    mass_delta = trial_end["interior_mass_stock_kwh"] - baseline_end["interior_mass_stock_kwh"]
    tank_delta_k = trial_end["tank_k"] - baseline_end["tank_k"]
    max_abs_zone_k = float(np.max(np.abs(np.subtract(trial_end["zone_air"], baseline_end["zone_air"]))))

    cold = base_meters["boiler_gas"] + base_meters["heat_pump"] * 3.0 > base_meters["chiller"] * 3.5
    electric, gas = float(end_cost_per_w[0]), float(end_cost_per_w[1])
    heat_rate = electric / 3.0 if is_ashp else gas
    stock_change = fd_delta + mass_delta
    building_debt = max(0.0, -stock_change if cold else stock_change)
    tank_debt = 0.0 if is_ashp else max(0.0, -tank_delta_k) * 6.27e6 / 3.6e6
    rate = heat_rate if cold else electric / 3.5
    penalty = 3.6e6 * (rate * building_debt + gas * tank_debt) / (300.0 * max(1, total_scored_steps))
    return {
        "mode": "heating" if cold else "cooling",
        "fd_solved_stock_delta_kwh": round(fd_delta, 4),
        "interior_mass_stock_delta_kwh": round(mass_delta, 4),
        "tank_delta_k": round(tank_delta_k, 4),
        "max_abs_zone_air_delta_k": round(max_abs_zone_k, 4),
        "building_debt_kwh": round(building_debt, 4),
        "boiler_tank_debt_kwh": round(tank_debt, 4),
        "score_penalty": float(penalty),
    }


def _run_window_arm(
    case: WindowCase,
    config_dir: Path,
    v22_cfg: dict[str, int] | None,
    reference_branch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one arm of a paired window (prefix -> active -> continuation WITHOUT observer reset)."""
    started = time.perf_counter()
    is_trial = v22_cfg is not None
    with replay.replay_environment(config_dir) as (env, evaluate):
        meta = evaluate.create_building_meta_data(env, config_dir)
        spec = env.action_spec()
        if is_trial:
            # Start with all flags OFF during prefix so prefix is bit-for-bit identical to V13!
            policy = V22SHEMPCPolicy(meta, spec, v22_config={"she_h1": 0, "she_h2": 0, "she_antiphase": 0, "she_pooled_id": 0})
        else:
            policy = benchmark.instantiate_policy(replay.BASELINE_ID, meta, spec)

        obs, _ = env.reset()
        digest = hashlib.sha256()
        for step in range(case.prefix):
            if step % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest.update(
                replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward]).encode()
            )
        if policy.action_fallbacks:
            raise RuntimeError(f"{case.name}: fallback during prefix")

        room_ids = [z["room_id"] for z in policy.zones]
        branch = thermal_endpoint(env, obs, room_ids)
        branch["prefix_sha256"] = digest.hexdigest()
        if reference_branch is not None and branch != reference_branch:
            raise RuntimeError(f"{case.name}: V13/trial prefix or branch state mismatch!")

        # Enable requested V22 flags ONLY for the active window (observer state preserved seamlessly!)
        if is_trial:
            assert v22_cfg is not None
            policy.she_h1 = bool(v22_cfg["she_h1"])
            policy.she_h2 = bool(v22_cfg["she_h2"])
            policy.she_antiphase = bool(v22_cfg["she_antiphase"])
            policy.she_pooled_id = bool(v22_cfg["she_pooled_id"])

        costs, meters, active_ms, action_hashes = [], [], [], []
        ahu_on_steps = 0
        ahu_switches = 0
        prev_disc = None
        handback = None

        total_w = case.active + case.continuation
        for step in range(total_w):
            if step in (0, case.active, case.active + 36):
                replay.require_ram()
            if step == case.active:
                handback = thermal_endpoint(env, obs, room_ids)
                if is_trial:
                    # Hand back to V13 rules WITHOUT resetting observer/RLS state!
                    policy.she_h1 = False
                    policy.she_h2 = False
                    policy.she_antiphase = False
                    policy.she_pooled_id = False
                    policy.coast_rem[:] = 0
            t0 = time.perf_counter()
            raw_act = policy.get_action(obs)
            dt_ms = 1000.0 * (time.perf_counter() - t0)
            if step < case.active:
                active_ms.append(dt_ms)
            action = replay.checked_action(evaluate, raw_act, spec)
            disc_ahu = action["discrete_action"][:-1]
            ahu_on_steps += int(np.sum(disc_ahu))
            if prev_disc is not None:
                ahu_switches += int(np.sum(disc_ahu != prev_disc))
            prev_disc = disc_ahu.copy()

            action_hashes.append(replay.array_hash(action["continuous_action"], action["discrete_action"]))
            obs, reward = replay.advance(env, action)
            info, response = env.get_reward_info_and_response()
            terms = replay.c_e_g(response)
            if not np.all(np.isfinite(terms)) or not np.isclose(terms.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(terms)
            dt_s = (info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()) * 1e-9
            meters.append({k: p * dt_s / 3.6e6 for k, p in meter_powers(info).items()})

        end = thermal_endpoint(env, obs, room_ids)
        e_w, g_w = meter_weights(env.reward_function, info, response)
        end_cost_per_w = (e_w + g_w).tolist()

        diag = {}
        if is_trial:
            diag = {
                "h1_cycles_selected": int(policy.h1_cycles_selected),
                "h1_coast_steps_executed": int(policy.h1_coast_steps_executed),
                "h1_coast_aborts": int(policy.h1_coast_aborts),
                "h1_infeasible_rejects": int(policy.h1_infeasible_rejects),
                "h2_pre_active_steps": int(policy.h2_pre_active_steps),
                "h2_pre_wait_steps": int(policy.h2_pre_wait_steps),
                "h2_infeasible_start_steps": int(policy.h2_infeasible_start_steps),
            }

        return {
            "branch": branch,
            "handback": handback,
            "end": end,
            "active": replay.summarize_cost(costs[: case.active]),
            "continuation": replay.summarize_cost(costs[case.active :]),
            "combined": replay.summarize_cost(costs),
            "metered_kwh": {
                "active": {k: float(sum(m[k] for m in meters[: case.active])) for k in meters[0]},
                "continuation": {k: float(sum(m[k] for m in meters[case.active :])) for k in meters[0]},
                "combined": {k: float(sum(m[k] for m in meters)) for k in meters[0]},
            },
            "action_sha256": action_hashes,
            "ahu_on_pct": round(100.0 * ahu_on_steps / max(1, total_w * policy.num_ahus), 2),
            "ahu_switches": ahu_switches,
            "invalid_actions": 0,
            "fallback_actions": int(policy.action_fallbacks),
            "policy_mean_ms": float(np.mean(active_ms)),
            "policy_p95_ms": float(np.percentile(active_ms, 95)),
            "policy_max_ms": float(np.max(active_ms)),
            "wall_seconds": round(time.perf_counter() - started, 2),
            "peak_rss_mib": float(get_memory_stats_mb()["peak_ram_mb"]),
            "end_cost_per_w": end_cost_per_w,
            "is_ashp": bool(policy.is_ashp),
            "diagnostics": diag,
        }


def _run_full_episode_arm(
    building: str,
    weather: str,
    steps: int,
    v22_cfg: dict[str, int] | None,
) -> dict[str, Any]:
    """Run one full episode (720 / 1152 / 2016 steps) paired cleanly on 1 worker."""
    started = time.perf_counter()
    is_trial = v22_cfg is not None
    config_dir = splits.materialize_scenario(building, weather)
    with replay.replay_environment(config_dir) as (env, evaluate):
        meta = evaluate.create_building_meta_data(env, config_dir)
        spec = env.action_spec()
        if is_trial:
            policy = V22SHEMPCPolicy(meta, spec, v22_config=v22_cfg)
        else:
            policy = benchmark.instantiate_policy(replay.BASELINE_ID, meta, spec)

        obs, _ = env.reset()
        room_ids = [z["room_id"] for z in policy.zones]
        costs, meters, step_ms, action_hashes = [], [], [], []
        ahu_on_steps = 0
        ahu_switches = 0
        prev_disc = None

        for step in range(steps):
            if step % 144 == 0:
                replay.require_ram()
            t0 = time.perf_counter()
            raw_act = policy.get_action(obs)
            step_ms.append(1000.0 * (time.perf_counter() - t0))
            action = replay.checked_action(evaluate, raw_act, spec)
            disc_ahu = action["discrete_action"][:-1]
            ahu_on_steps += int(np.sum(disc_ahu))
            if prev_disc is not None:
                ahu_switches += int(np.sum(disc_ahu != prev_disc))
            prev_disc = disc_ahu.copy()
            action_hashes.append(replay.array_hash(action["continuous_action"], action["discrete_action"]))
            obs, reward = replay.advance(env, action)
            info, response = env.get_reward_info_and_response()
            terms = replay.c_e_g(response)
            if not np.all(np.isfinite(terms)) or not np.isclose(terms.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(terms)
            dt_s = (info.end_timestamp.ToNanoseconds() - info.start_timestamp.ToNanoseconds()) * 1e-9
            meters.append({k: p * dt_s / 3.6e6 for k, p in meter_powers(info).items()})

        end = thermal_endpoint(env, obs, room_ids)
        e_w, g_w = meter_weights(env.reward_function, info, response)
        diag = {}
        if is_trial:
            diag = {
                "h1_cycles_selected": int(policy.h1_cycles_selected),
                "h1_coast_steps_executed": int(policy.h1_coast_steps_executed),
                "h1_coast_aborts": int(policy.h1_coast_aborts),
                "h1_infeasible_rejects": int(policy.h1_infeasible_rejects),
                "h2_pre_active_steps": int(policy.h2_pre_active_steps),
                "h2_pre_wait_steps": int(policy.h2_pre_wait_steps),
                "h2_infeasible_start_steps": int(policy.h2_infeasible_start_steps),
            }
        return {
            "end": end,
            "combined": replay.summarize_cost(costs),
            "metered_kwh": {k: float(sum(m[k] for m in meters)) for k in meters[0]},
            "action_sha256": action_hashes,
            "ahu_on_pct": round(100.0 * ahu_on_steps / max(1, steps * policy.num_ahus), 2),
            "ahu_switches": ahu_switches,
            "invalid_actions": 0,
            "fallback_actions": int(policy.action_fallbacks),
            "policy_mean_ms": float(np.mean(step_ms)),
            "policy_p95_ms": float(np.percentile(step_ms, 95)),
            "policy_max_ms": float(np.max(step_ms)),
            "wall_seconds": round(time.perf_counter() - started, 2),
            "peak_rss_mib": float(get_memory_stats_mb()["peak_ram_mb"]),
            "end_cost_per_w": (e_w + g_w).tolist(),
            "is_ashp": bool(policy.is_ashp),
            "diagnostics": diag,
        }


def _compare_pair(name: str, baseline: dict[str, Any], trial: dict[str, Any], active_steps: int, total_steps: int) -> dict[str, Any]:
    changed = [a != b for a, b in zip(baseline["action_sha256"], trial["action_sha256"], strict=True)]
    base_m = baseline["metered_kwh"]["combined"] if "combined" in baseline["metered_kwh"] else baseline["metered_kwh"]
    term = _compute_terminal_adjustment(
        baseline["end"], trial["end"], base_m, baseline["end_cost_per_w"], baseline["is_ashp"], total_steps
    )
    b_sc = float(baseline["combined"]["score"])
    t_sc = float(trial["combined"]["score"])
    adj_sc = t_sc + term["score_penalty"]
    out = {
        "case": name,
        "actions_changed_active": int(sum(changed[:active_steps])),
        "actions_changed_total": int(sum(changed)),
        "baseline_official_score": b_sc,
        "trial_official_score": t_sc,
        "trial_terminal_adjusted_score": adj_sc,
        "official_improvement_pct": round(100.0 * (b_sc - t_sc) / max(b_sc, 1e-12), 4),
        "adjusted_improvement_pct": round(100.0 * (b_sc - adj_sc) / max(b_sc, 1e-12), 4),
        "delta_C": float(trial["combined"]["C"] - baseline["combined"]["C"]),
        "delta_E": float(trial["combined"]["E"] - baseline["combined"]["E"]),
        "delta_G": float(trial["combined"]["G"] - baseline["combined"]["G"]),
        "terminal_diagnostic": term,
        "baseline_ahu_on_pct": baseline["ahu_on_pct"],
        "trial_ahu_on_pct": trial["ahu_on_pct"],
        "baseline_ahu_switches": baseline["ahu_switches"],
        "trial_ahu_switches": trial["ahu_switches"],
        "trial_policy_ms": {
            "mean": round(trial["policy_mean_ms"], 3),
            "p95": round(trial["policy_p95_ms"], 3),
            "max": round(trial["policy_max_ms"], 3),
        },
        "trial_peak_rss_mib": round(trial["peak_rss_mib"], 2),
        "fallbacks": int(baseline["fallback_actions"] + trial["fallback_actions"]),
        "diagnostics": trial["diagnostics"],
    }
    if "active" in baseline and "continuation" in baseline:
        out["active_official_improvement_pct"] = round(
            100.0 * (baseline["active"]["score"] - trial["active"]["score"]) / max(baseline["active"]["score"], 1e-12), 4
        )
        out["continuation_official_improvement_pct"] = round(
            100.0 * (baseline["continuation"]["score"] - trial["continuation"]["score"]) / max(baseline["continuation"]["score"], 1e-12), 4
        )
        out["continuation_delta_C"] = float(trial["continuation"]["C"] - baseline["continuation"]["C"])
    return out


def _summarize_pairs(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    b_scores = [c["baseline_official_score"] for c in comparisons]
    t_scores = [c["trial_official_score"] for c in comparisons]
    a_scores = [c["trial_terminal_adjusted_score"] for c in comparisons]
    mean_b = float(np.mean(b_scores))
    mean_t = float(np.mean(t_scores))
    mean_a = float(np.mean(a_scores))
    off_imp = 100.0 * (mean_b - mean_t) / max(mean_b, 1e-12)
    adj_imp = 100.0 * (mean_b - mean_a) / max(mean_b, 1e-12)
    per_case_pct = {c["case"]: {"official_pct": c["official_improvement_pct"], "adjusted_pct": c["adjusted_improvement_pct"]} for c in comparisons}
    regressions = [
        c["case"] for c in comparisons
        if (c["trial_official_score"] - c["baseline_official_score"]) > max(1e-8, 0.002 * c["baseline_official_score"])
        or (c["trial_terminal_adjusted_score"] - c["baseline_official_score"]) > max(1e-8, 0.002 * c["baseline_official_score"])
    ]
    return {
        "n_cases": len(comparisons),
        "baseline_mean_official_score": round(mean_b, 8),
        "trial_mean_official_score": round(mean_t, 8),
        "trial_mean_terminal_adjusted_score": round(mean_a, 8),
        "mean_official_improvement_pct": round(off_imp, 4),
        "mean_adjusted_improvement_pct": round(adj_imp, 4),
        "per_case_improvement_pct": per_case_pct,
        "cases_improved_official": sum(c["trial_official_score"] < c["baseline_official_score"] for c in comparisons),
        "cases_improved_adjusted": sum(c["trial_terminal_adjusted_score"] < c["baseline_official_score"] for c in comparisons),
        "regressions_gt_0p2pct": regressions,
        "max_policy_mean_ms": round(max(c["trial_policy_ms"]["mean"] for c in comparisons), 3),
        "max_policy_p95_ms": round(max(c["trial_policy_ms"]["p95"] for c in comparisons), 3),
        "max_policy_max_ms": round(max(c["trial_policy_ms"]["max"] for c in comparisons), 3),
        "max_peak_rss_mib": round(max(c["trial_peak_rss_mib"] for c in comparisons), 2),
        "total_fallbacks": sum(c["fallbacks"] for c in comparisons),
        "total_actions_changed": sum(c["actions_changed_total"] for c in comparisons),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Task 18 V22 SHE-MPC Paired Screening & Ablation Runner")
    parser.add_argument("--mode", required=True, choices=("short_h1", "short_h2", "stage1a", "stage1b", "fast_dev", "val"))
    parser.add_argument("--h1", type=int, default=0, choices=(0, 1))
    parser.add_argument("--h2", type=int, default=0, choices=(0, 1))
    parser.add_argument("--antiphase", type=int, default=0, choices=(0, 1))
    parser.add_argument("--pooled-id", type=int, default=0, choices=(0, 1))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-new", type=int, default=0, help="Run at most N new cases per process (0=all).")
    parser.add_argument("--evidence-out", type=Path, default=None)
    args = parser.parse_args(argv)

    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    v22_cfg = resolve_v22_config(
        {"she_h1": args.h1, "she_h2": args.h2, "she_antiphase": args.antiphase, "she_pooled_id": args.pooled_id}
    )

    ckpt_path = REPO_ROOT / "results" / "ml_rl_experiments" / args.run_id / "checkpoint.json"
    manifest = {
        "mode": args.mode,
        "v22_config": v22_cfg,
        "v13_sha256": compute_sha256(V13_PATH),
        "v22_dev_sha256": compute_sha256(V22_DEV_PATH),
        "runner_sha256": compute_sha256(Path(__file__)),
        "simulator_fingerprint": compute_simulator_fingerprint(),
        "split_manifest_sha256": splits.splits_manifest_sha256(DEFAULT_SPLITS_PATH),
        "workers": 1,
        "random_seed": replay.RANDOM_SEED,
        "occupancy_seed": replay.OCCUPANCY_SEED,
    }

    if ckpt_path.exists():
        state = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if not args.resume:
            raise SystemExit(f"Checkpoint exists at {ckpt_path}; pass --resume to continue.")
        if state.get("manifest") != manifest:
            raise ValueError("Checkpoint manifest mismatch! Refusing to mix incompatible runs.")
    else:
        state = {"manifest": manifest, "status": "running", "completed": {}}

    is_window_mode = args.mode in ("short_h1", "short_h2")
    if args.mode == "short_h1":
        items = list(SHORT_H1_CASES)
    elif args.mode == "short_h2":
        items = list(SHORT_H2_CASES)
    elif args.mode == "stage1a":
        items = [(f"{b}/{w}", b, w, 720) for b, w in STAGE1A_SCENARIOS]
    elif args.mode == "stage1b":
        items = [(f"{b}/{w}", b, w, 1152) for b, w in STAGE1B_SCENARIOS]
    elif args.mode == "fast_dev":
        rows = splits.get_split_scenarios("fast_dev", splits_path=DEFAULT_SPLITS_PATH)
        items = [(f"{r['building']}/{r['weather']}", r["building"], r["weather"], 2016) for r in rows]
    else:
        fd_set = {f"{r['building']}/{r['weather']}" for r in splits.get_split_scenarios("fast_dev", splits_path=DEFAULT_SPLITS_PATH)}
        val_rows = splits.get_split_scenarios("validation_set", splits_path=DEFAULT_SPLITS_PATH)
        items = [
            (f"{r['building']}/{r['weather']}", r["building"], r["weather"], 2016)
            for r in val_rows
            if f"{r['building']}/{r['weather']}" not in fd_set
        ]

    # Strict training_set guard for short/stage1 modes
    if args.mode in ("short_h1", "short_h2", "stage1a", "stage1b"):
        allowed = {f"{r['building']}/{r['weather']}" for r in splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)}
        for it in items:
            ident = it.identifier if is_window_mode else f"{it[1]}/{it[2]}"
            if ident not in allowed:
                raise ValueError(f"Scenario {ident} is NOT in training_set!")

    ran = 0
    for it in items:
        key = it.name if is_window_mode else it[0]
        if key in state["completed"]:
            print(f"[skip] {key}", flush=True)
            continue
        if args.max_new > 0 and ran >= args.max_new:
            break
        print(f"[run] {args.mode} | {key} | cfg={v22_cfg} ...", flush=True)
        if is_window_mode:
            cfg_dir = splits.materialize_scenario(it.building, it.weather)
            base_res = _run_window_arm(it, cfg_dir, v22_cfg=None)
            gc.collect()
            trial_res = _run_window_arm(it, cfg_dir, v22_cfg=v22_cfg, reference_branch=base_res["branch"])
            gc.collect()
            comp = _compare_pair(key, base_res, trial_res, it.active, it.active + it.continuation)
        else:
            _, b, w, n_steps = it
            base_res = _run_full_episode_arm(b, w, n_steps, v22_cfg=None)
            gc.collect()
            trial_res = _run_full_episode_arm(b, w, n_steps, v22_cfg=v22_cfg)
            gc.collect()
            comp = _compare_pair(key, base_res, trial_res, n_steps, n_steps)

        # Strip raw per-step action hashes before saving compact checkpoint
        base_compact = {k: v for k, v in base_res.items() if k != "action_sha256"}
        trial_compact = {k: v for k, v in trial_res.items() if k != "action_sha256"}
        state["completed"][key] = {"comparison": comp, "baseline": base_compact, "trial": trial_compact}
        replay.write_checkpoint(ckpt_path, state)
        ran += 1
        print(
            f"[done] {key}: off={comp['official_improvement_pct']:+.3f}% "
            f"adj={comp['adjusted_improvement_pct']:+.3f}% "
            f"changed={comp['actions_changed_active']}/{comp['actions_changed_total']} "
            f"ms={comp['trial_policy_ms']['mean']:.2f} rss={comp['trial_peak_rss_mib']:.1f}MiB "
            f"diag={comp['diagnostics']}",
            flush=True,
        )

    if len(state["completed"]) == len(items):
        ordered_comps = [state["completed"][it.name if is_window_mode else it[0]]["comparison"] for it in items]
        state["summary"] = _summarize_pairs(ordered_comps)
        state["status"] = "completed"
        replay.write_checkpoint(ckpt_path, state)
        print("\n=== SUMMARY ===", flush=True)
        print(json.dumps(state["summary"], indent=2), flush=True)
        if args.evidence_out is not None:
            ev_payload = {
                "manifest": state["manifest"],
                "status": state["status"],
                "summary": state["summary"],
                "cases": ordered_comps,
            }
            replay.write_checkpoint(args.evidence_out, ev_payload)
            print(f"Saved evidence JSON to {args.evidence_out}", flush=True)


if __name__ == "__main__":
    main()
