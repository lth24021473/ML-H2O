"""Audit terminal candidate pricing on a shared, causal V13 trajectory."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType

from ml_rl.eval import task10_runner as replay

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.eval import benchmark, splits, task12_open_loop, task15_audit, task16_trial
from ml_rl.experiments.logger import get_memory_stats_mb
from submissions.registry import compute_sha256


CASES = (
    replay.Case("building_train_1", "atlanta_2", 348, 11, 0),
    replay.Case("building_train_2", "atlanta_3", 396, 15, 0),
    replay.Case("building_train_5", "denver_3", 372, 13, 0),
    replay.Case("building_train_2", "denver_8", 360, 12, 0),
)
STRESS_CASE = replay.Case("building_train_2", "fairbanks_2", 900, 9, 2)
TASK15_CASE = replay.Case("building_train_1", "denver_7", 360, 12, 0)
TASK15_EVIDENCE = REPO_ROOT / "ml_rl/eval/evidence/task151_hvac_inverse_short.json"
STEPS = 36
COST_ATOL = 1e-12
OUTPUT = REPO_ROOT / "results/ml_rl_experiments/task16_audit/checkpoint.json"


def trial_module(hvac_inverse):
    source = task16_trial.build_trial_source(instrument=True, hvac_inverse=hvac_inverse)
    name = f"task16_audit_instrumented_{int(hvac_inverse)}"
    module = ModuleType(name)
    module.__file__ = f"<{name}>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, hashlib.sha256(source.encode("utf-8")).hexdigest()


def _trial_action(module, shadow, frozen_state, extra_fields, obs, evaluate, spec, variant):
    shadow.__dict__.clear()
    shadow.__dict__.update(deepcopy({**extra_fields, **frozen_state}))
    old_fallbacks = shadow.action_fallbacks
    module._TASK16_VARIANT = variant
    module._TASK16_TRACE.clear()
    started = time.perf_counter()
    raw = shadow.get_action(obs.copy())
    elapsed_ms = 1000 * (time.perf_counter() - started)
    action = replay.checked_action(evaluate, raw, spec)
    if shadow.action_fallbacks != old_fallbacks:
        raise RuntimeError(f"The {variant} shadow used an unexpected fallback")
    return action, list(module._TASK16_TRACE), elapsed_ms


def action_delta(left, right):
    continuous = np.abs(left["continuous_action"] - right["continuous_action"])
    discrete = left["discrete_action"] != right["discrete_action"]
    return continuous, discrete


def count_actions(stats, name, left, right):
    cont, disc = action_delta(left, right)
    changed = bool(np.any(cont) or np.any(disc))
    stats.mark(f"{name}_changed", changed)
    stats.mark(f"{name}_continuous_commands_changed", cont > 0.0)
    stats.mark(f"{name}_discrete_commands_changed", disc)
    stats.set(f"{name}_max_normalized_continuous_delta", np.max(cont))
    return changed


def compare_traces(base_trace, row_trace, stats, counts, contexts):
    base_by_ahu = {row["ahu_idx"]: row for row in base_trace}
    row_by_ahu = {row["ahu_idx"]: row for row in row_trace}
    if len(base_by_ahu) != len(base_trace) or len(row_by_ahu) != len(row_trace):
        raise RuntimeError("Unexpected repeated terminal search within one AHU decision")
    if set(base_by_ahu) != set(row_by_ahu):
        raise RuntimeError("Terminal pricing changed entry to an AHU search")
    counts["selection_calls"] += len(base_trace)
    for ahu_id, shared in base_by_ahu.items():
        local = row_by_ahu[ahu_id]
        old_idx = np.asarray(shared["candidate_idx"])
        new_idx = np.asarray(local["candidate_idx"])
        if (shared["mode"], shared["preprune_rows"], shared["terminal_active"]) != (
            local["mode"], local["preprune_rows"], local["terminal_active"],
        ) or not np.array_equal(old_idx, new_idx):
            raise RuntimeError("Terminal pricing changed the candidate pool or schedule")
        contexts[shared["mode"]] += 1
        counts["preprune_on_rows"] += int(shared["preprune_rows"])
        counts["ranked_on_rows"] += len(old_idx)
        old_scores = np.asarray(shared["scores_on"], dtype=float)
        new_scores = np.asarray(local["scores_on"], dtype=float)
        if old_scores.shape != old_idx.shape or new_scores.shape != old_idx.shape:
            raise ValueError("Unexpected terminal ranking trace shape")
        score_delta = new_scores - old_scores
        off_delta = float(local["score_off"] - shared["score_off"])
        stats.set("on_score_rowwise_minus_shared", score_delta)
        stats.set("off_score_rowwise_minus_shared", off_delta)
        stats.mark("any_on_score_changed", np.any(np.abs(score_delta) > COST_ATOL))
        stats.mark("off_score_changed", abs(off_delta) > COST_ATOL)
        stats.mark("on_ranking_changed", not np.array_equal(
            np.argsort(old_scores, kind="stable"), np.argsort(new_scores, kind="stable"),
        ))
        stats.mark("winner_index_changed", shared["winner_index"] != local["winner_index"])
        stats.mark("on_off_selection_changed", shared["selected_on"] != local["selected_on"])
        stats.set("best_on_minus_off_shared", np.min(old_scores) - shared["score_off"])
        stats.set("best_on_minus_off_rowwise", np.min(new_scores) - local["score_off"])
        stats.set("future_cost_rowwise_minus_shared",
                  np.asarray(local["future_cost"]) - np.asarray(shared["future_cost"]))
        if not shared["terminal_active"]:
            if np.any(np.abs(score_delta) > COST_ATOL) or abs(off_delta) > COST_ATOL:
                raise RuntimeError("Price variant altered scores outside terminal banking")
            continue
        counts["terminal_calls"] += 1
        expected_rows = len(old_idx) + 1
        flags = np.asarray(local["row_flags"], dtype=bool)
        if flags.shape != (expected_rows,) or local["shared_flag"] is None:
            raise ValueError("Expected an OFF row then all ranked ON rows")
        flips = flags != bool(shared["shared_flag"])
        old_credit = np.asarray(shared["cooling_credit"], dtype=float)
        new_credit = np.asarray(local["cooling_credit"], dtype=float)
        if old_credit.shape != flags.shape or new_credit.shape != flags.shape:
            raise ValueError("Unexpected per-row terminal credit shape")
        credit_delta = new_credit - old_credit
        stats.mark("terminal_shared_free_cooling", bool(shared["shared_flag"]))
        stats.mark("terminal_rowwise_free_cooling", flags)
        stats.mark("terminal_flag_differs_by_row", flips)
        stats.mark("terminal_on_flag_differs_by_row", flips[1:])
        stats.mark("terminal_off_flag_differs", flips[0])
        stats.mark("terminal_call_heterogeneous_flags", np.any(flags) and not np.all(flags))
        stats.mark("terminal_flip_has_material_cooling_credit", np.abs(credit_delta[flips]) > COST_ATOL)
        stats.set("terminal_cooling_credit_rowwise_minus_shared", credit_delta)
        stats.set("terminal_total_credit_rowwise_minus_shared",
                  np.asarray(local["terminal_credit"], dtype=float) - np.asarray(shared["terminal_credit"], dtype=float))
        returns = np.asarray(local["row_mean_return_k"], dtype=float)
        stats.set("within_call_terminal_return_span_k", np.ptp(returns))
        stats.set("terminal_oat_k", local["oat_end_k"])


def run_case(case, config, module, use_inverse, reference=None):
    started = time.perf_counter()
    costs = []
    stats = task15_audit.Statistics()
    counts = Counter({
        "selection_calls": 0, "terminal_calls": 0, "preprune_on_rows": 0, "ranked_on_rows": 0,
        "scored_steps_with_action_change": 0, "scored_steps_with_terminal_call": 0,
    })
    contexts = Counter()
    prefix = hashlib.sha256()
    with replay.replay_environment(config) as (env, evaluate):
        metadata = evaluate.create_building_meta_data(env, config)
        spec = env.action_spec()
        policy = benchmark.instantiate_policy(replay.BASELINE_ID, metadata, spec)
        obs, _ = env.reset()
        for step in range(case.prefix):
            if step % 72 == 0:
                replay.require_ram()
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            obs, reward = replay.advance(env, action)
            digest = replay.array_hash(obs, action["continuous_action"], action["discrete_action"], [reward])
            prefix.update(digest.encode())
        hour, weekday = policy._decode_time(obs)
        if abs(hour - case.hour) > 0.01 or weekday != case.weekday:
            raise RuntimeError(f"{case.identifier}: unexpected window clock {hour:.4f}/{weekday}")
        rooms = [zone["room_id"] for zone in policy.zones]
        beginning = replay.observe_physics(env, rooms)
        grid = env.building.simulator.building.temp
        branch = replay.array_hash(obs, grid, [beginning["tank_k"], beginning["oat_k"]])
        if reference is not None and (
            branch != reference["branch"]["state_sha256"]
            or prefix.hexdigest() != reference["branch"]["prefix_sha256"]
        ):
            raise RuntimeError("Task 15 comparison did not reproduce the original Denver branch")
        shadow = module.TransferPolicy(metadata, spec)
        extra = {key: deepcopy(value) for key, value in shadow.__dict__.items() if key not in policy.__dict__}
        for step in range(STEPS):
            if step % 12 == 0:
                replay.require_ram()
            # Both shadows start from the legal V13 state before this decision.
            # Their trial state, including action history, is discarded.
            base, trace_base, time_base = _trial_action(
                module, shadow, policy.__dict__, extra, obs, evaluate, spec, "baseline",
            )
            if use_inverse:
                counts["inverse_rows_added_shared"] += getattr(shadow, "task15_rows_added", 0)
                counts["inverse_rows_selected_shared"] += getattr(shadow, "task15_rows_selected", 0)
            rowwise, trace_rows, time_rows = _trial_action(
                module, shadow, policy.__dict__, extra, obs, evaluate, spec, "rowwise",
            )
            if use_inverse:
                counts["inverse_rows_added_rowwise"] += getattr(shadow, "task15_rows_added", 0)
                counts["inverse_rows_selected_rowwise"] += getattr(shadow, "task15_rows_selected", 0)
            action = replay.checked_action(evaluate, policy.get_action(obs), spec)
            moved = count_actions(stats, "instrumented_baseline_vs_clean_v13", action, base)
            if moved and not use_inverse:
                raise RuntimeError(f"{case.identifier}: instrumentation altered the clean V13 action at step {step}")
            changed = count_actions(stats, "rowwise_vs_shared", base, rowwise)
            counts["scored_steps_with_action_change"] += int(changed)
            counts["scored_steps_with_terminal_call"] += int(any(r["terminal_active"] for r in trace_base))
            stats.set("instrumented_baseline_ms", time_base)
            stats.set("instrumented_rowwise_ms", time_rows)
            compare_traces(trace_base, trace_rows, stats, counts, contexts)
            obs, reward = replay.advance(env, action)
            _, response = env.get_reward_info_and_response()
            cost = replay.c_e_g(response)
            if not np.all(np.isfinite(cost)) or not np.isclose(cost.sum(), -reward, atol=1e-6):
                raise RuntimeError("Official reward decomposition mismatch")
            costs.append(cost)
        ending = replay.observe_physics(env, rooms)
        ending_grid = env.building.simulator.building.temp
        end_hash = replay.array_hash(obs, ending_grid, [ending["tank_k"], ending["oat_k"]])
    del env
    if policy.action_fallbacks:
        raise RuntimeError(f"{case.identifier}: unexpected clean V13 fallback")
    score = replay.summarize_cost(costs)
    if reference is not None and (
        end_hash != reference["handback"]["state_sha256"]
        or not all(np.isclose(score[name], reference["active"][name], rtol=0.0, atol=1e-12) for name in "CEG")
    ):
        raise RuntimeError("Task 15 comparison did not reproduce the original 36-step V13 handback")
    return {
        "scenario": case.identifier, "anchor_step": case.prefix, "anchor_timestamp": beginning["timestamp"],
        "prefix_sha256": prefix.hexdigest(), "branch_state_sha256": branch,
        "zones": len(rooms), "ahus": policy.num_ahus, "counts": dict(counts), "search_modes": dict(contexts),
        "end_state_sha256": end_hash, "baseline_score_context": score, **stats.summarize(),
        "hvac_inverse_shadows": use_inverse, "included_in_primary_audit": case in CASES,
        "weather_targeted_stress": case == STRESS_CASE,
        "matches_task15_branch_and_handback": True if reference is not None else None,
        "invalid_actions": 0, "policy_fallback_actions": policy.action_fallbacks,
        "wall_seconds": time.perf_counter() - started, "peak_ram_mib": get_memory_stats_mb()["peak_ram_mb"],
    }


def summarize(cases):
    primary = [row for row in cases if row["included_in_primary_audit"]]
    totals = Counter()
    for row in primary:
        totals.update(row["counts"])
    flips = [row["limits"].get("terminal_flag_differs_by_row", {}) for row in primary]
    return {
        "primary_cases": len(primary), "primary_steps": sum(row["baseline_score_context"]["steps"] for row in primary),
        **dict(totals),
        "primary_terminal_flag_flipped_rows": sum(row.get("at_limit", 0) for row in flips),
        "primary_terminal_rows": sum(row.get("eligible", 0) for row in flips),
        "task15_inverse_diagnostic_present": any(row["hvac_inverse_shadows"] for row in cases),
        "weather_targeted_stress_present": any(row["weather_targeted_stress"] for row in cases),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Reuse completed cases with matching provenance")
    parser.add_argument("--with-task15", action="store_true", help="Also audit the earlier Denver HVAC inverse trial")
    args = parser.parse_args(argv)
    if os.environ.get("V13_TUNE", "").strip() not in ("", "{}"):
        parser.error("The audit requires released V13 defaults")
    splits.verify_no_data_leakage(splits_path=DEFAULT_SPLITS_PATH)
    available = {f"{row['building']}/{row['weather']}" for row in
                 splits.get_split_scenarios("training_set", splits_path=DEFAULT_SPLITS_PATH)}
    cases = (*CASES, STRESS_CASE, *((TASK15_CASE,) if args.with_task15 else ()))
    if not {case.identifier for case in cases} <= available:
        raise ValueError("Every audit case must belong to training_set")
    configs = {case.identifier: splits.materialize_scenario(case.building, case.weather) for case in cases}
    baseline = task12_open_loop.manifest_for(configs)
    trial, trial_sha = trial_module(False)
    inverse, inverse_sha = trial_module(True) if args.with_task15 else (None, None)
    task15_reference = None
    if args.with_task15:
        task15_evidence = json.loads(TASK15_EVIDENCE.read_text(encoding="utf-8"))
        if task15_evidence["status"] != "completed" or task15_evidence["manifest"]["active_steps"] != STEPS:
            raise ValueError("Task 15 evidence does not contain the expected complete window")
        task15_reference = task15_evidence["cases"][TASK15_CASE.identifier]["baseline"]
    reference_config = benchmark.resolve_policy_metadata(replay.BASELINE_ID)["policy_config"]
    for candidate in (trial, inverse):
        if candidate is not None and dict(candidate._TUNE) != reference_config:
            raise ValueError("Task 16 must preserve the released V13 settings")
    sources = (task16_trial, task15_audit, replay, task12_open_loop)
    manifest = {
        **baseline, "cases": [asdict(case) for case in cases], "steps": STEPS,
        "scope": "training-only causal shadow audit. Actions sent to the simulator come from clean V13.",
        "candidate_source_sha256": trial_sha, "hvac_inverse_source_sha256": inverse_sha,
        "primary_cases": [case.identifier for case in CASES],
        "targeted_stress": {
            **asdict(STRESS_CASE), "selection": "training weather near economizer threshold, separate denominator",
        },
        "task15_evidence_sha256": compute_sha256(TASK15_EVIDENCE) if args.with_task15 else None,
        "cost_diff_tolerance": COST_ATOL,
        "task16_sources": {path.name: compute_sha256(path)
                           for path in (Path(__file__), *(Path(module.__file__) for module in sources))},
        "weather_csv": {
            station: compute_sha256(REPO_ROOT / f"smart_buildings/weather/csv/{station}.csv")
            for station in sorted({case.weather.rsplit("_", 1)[0] for case in cases})
        },
    }
    output = OUTPUT.with_name("checkpoint_with_task15.json") if args.with_task15 else OUTPUT
    if output.exists():
        if not args.resume:
            parser.error(f"{output} already exists. Use --resume.")
        state = json.loads(output.read_text(encoding="utf-8"))
        if state["manifest"] != manifest:
            parser.error("Cannot resume after changing sources, scenarios, or protocol")
    else:
        state = {"manifest": manifest, "completed_cases": {}}
    state["status"] = "running"
    state.pop("last_error", None)
    replay.write_checkpoint(output, state)
    try:
        for case in cases:
            if case.identifier in state["completed_cases"]:
                continue
            use_inverse = args.with_task15 and case == TASK15_CASE
            print(f"Auditing {case.identifier} at step {case.prefix}", flush=True)
            row = run_case(case, configs[case.identifier], inverse if use_inverse else trial, use_inverse,
                           task15_reference if use_inverse else None)
            state["completed_cases"][case.identifier] = row
            replay.write_checkpoint(output, state)
            print(f"Completed {case.identifier}: {row['counts']['terminal_calls']} terminal calls, "
                  f"{row['counts']['scored_steps_with_action_change']} changed shadow actions", flush=True)
    except (KeyboardInterrupt, MemoryError) as exc:
        state["status"] = "paused"
        replay.write_checkpoint(output, state)
        print(str(exc) or "Paused; completed cases saved.", flush=True)
        return 2
    except Exception as exc:
        state["status"] = "failed"
        state["last_error"] = str(exc)
        replay.write_checkpoint(output, state)
        raise
    state["status"] = "completed"
    state["aggregate"] = summarize(state["completed_cases"].values())
    replay.write_checkpoint(output, state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
