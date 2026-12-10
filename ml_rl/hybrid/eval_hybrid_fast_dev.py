"""Resumable out-of-sample Fast Dev 4x2016 evaluator for standalone Hybrid submissions.

Evaluates the exact exported single-file Kaggle submission (`TransferPolicy`) under the
official Fast Dev protocol (workers=1, seed=42, occupancy_seed=17321, 2016 steps/scenario),
validates action bounds/dtype/shape/finiteness at every step, supports per-scenario atomic
checkpoints with `--resume`, and reports head-to-head deltas against frozen `v_9_plus`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

os.environ["MPLBACKEND"] = "Agg"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.eval.splits import assert_not_strict_final_ood, load_splits_manifest

FAST_DEV_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_7", "singapore_6"),
    ("building_train_7", "atlanta_8"),
)


def _avail_ram_mb() -> float:
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)
    except Exception:
        return 99999.0


def _rss_mb() -> float:
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _load_policy_class(submission_path: Path):
    spec = importlib.util.spec_from_file_location("standalone_hybrid_sub", str(submission_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {submission_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TransferPolicy, getattr(mod, "HYBRID_PROVENANCE", {})


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_fast_dev_eval(
    *,
    submission_path: Path,
    checkpoint_dir: Path,
    evidence_out: Path | None = None,
    steps: int = 2016,
    random_seed: int = 42,
    occupancy_seed: int = 17321,
    min_avail_ram_mb: float = 300.0,
    resume: bool = True,
) -> dict[str, Any]:
    sub_src_lf = submission_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    sub_sha = hashlib.sha256(sub_src_lf.encode("utf-8")).hexdigest()
    splits_sha = hashlib.sha256(
        (ROOT / "ml_rl" / "configs" / "splits.yaml").read_bytes()
    ).hexdigest()

    PolicyCls, provenance = _load_policy_class(submission_path)
    baseline_path = ROOT / "ml_rl" / "eval" / "evidence" / "task40_v9_plus_fast_dev_baseline.json"
    v9p_base = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else None

    ckpt_path = checkpoint_dir / "fast_dev_checkpoint.json"
    state: dict[str, Any] = {
        "policy_id": provenance.get("policy_id", submission_path.stem),
        "submission_path": str(submission_path.relative_to(ROOT)).replace("\\", "/")
        if submission_path.is_relative_to(ROOT)
        else str(submission_path),
        "submission_sha256_lf": sub_sha,
        "provenance": provenance,
        "protocol": {
            "split": "fast_dev",
            "steps": steps,
            "random_seed": random_seed,
            "occupancy_seed": occupancy_seed,
            "workers": 1,
            "splits_manifest_sha256": splits_sha,
        },
        "per_scenario": {},
    }

    if resume and ckpt_path.exists():
        prev = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            prev.get("submission_sha256_lf") == sub_sha
            and prev.get("protocol") == state["protocol"]
        ):
            state["per_scenario"] = dict(prev.get("per_scenario", {}))
            print(f"[resume] Loaded {len(state['per_scenario'])} completed scenarios from {ckpt_path}", flush=True)
        else:
            print("[resume] Checkpoint metadata mismatch; starting fresh.", flush=True)

    # Verify splits integrity
    _ = load_splits_manifest()

    for b, w in FAST_DEV_SCENARIOS:
        key = f"{b}/{w}"
        assert_not_strict_final_ood(building=b, weather=w)
        if key in state["per_scenario"]:
            print(f"[skip] {key} already completed: score={state['per_scenario'][key]['benchmark_score']:.6f}", flush=True)
            continue

        avail = _avail_ram_mb()
        if avail < min_avail_ram_mb:
            raise MemoryError(f"Available RAM {avail:.1f} MB < safety floor {min_avail_ram_mb:.1f} MB before {key}")

        t0 = time.perf_counter()
        with SmartBuildingMLRLEnv(
            building=b,
            weather=w,
            max_steps=steps,
            occupancy_seed=occupancy_seed,
            random_seed=random_seed,
        ) as env:
            _, info = env.reset(occupancy_seed=occupancy_seed, random_seed=random_seed)
            pol = PolicyCls(env.building_meta_data, env.action_spec)
            raw_obs = info["raw_obs"]
            cont_shape = tuple(env.action_spec["continuous_action"].shape)
            disc_shape = tuple(env.action_spec["discrete_action"].shape)

            tot_r = tot_c = tot_e = tot_g = 0.0
            invalid_actions = 0
            inf_times_ms: list[float] = []
            peak_rss = _rss_mb()

            for step_i in range(steps):
                ts = time.perf_counter()
                act = pol.get_action(raw_obs)
                inf_times_ms.append((time.perf_counter() - ts) * 1000.0)

                ca = act["continuous_action"]
                da = act["discrete_action"]
                valid = (
                    ca.shape == cont_shape
                    and da.shape == disc_shape
                    and ca.dtype == np.float32
                    and da.dtype == np.int32
                    and bool(np.all(np.isfinite(ca)))
                    and bool(np.all((ca >= -1.0) & (ca <= 1.0)))
                    and bool(np.all((da == 0) | (da == 1)))
                )
                if not valid:
                    invalid_actions += 1

                _, r, _, _, s_info = env.step(act)
                rd = s_info["reward_decomposition"]
                tot_r += float(r)
                tot_c += float(rd["comfort_loss"])
                tot_e += float(rd["energy_cost"])
                tot_g += float(rd["carbon_cost"])
                raw_obs = s_info["raw_obs"]
                if (step_i + 1) % 256 == 0:
                    peak_rss = max(peak_rss, _rss_mb())

        wall_s = time.perf_counter() - t0
        peak_rss = max(peak_rss, _rss_mb())
        gc.collect()

        score = -tot_r / float(steps)
        c_loss = tot_c / float(steps)
        e_cost = tot_e / float(steps)
        g_cost = tot_g / float(steps)
        inf_arr = np.asarray(inf_times_ms, dtype=np.float64)

        rec: dict[str, Any] = {
            "benchmark_score": round(score, 8),
            "comfort_loss": round(c_loss, 8),
            "energy_cost": round(e_cost, 8),
            "carbon_cost": round(g_cost, 8),
            "invalid_actions": int(invalid_actions),
            "mean_inf_ms": round(float(np.mean(inf_arr)), 3),
            "p95_inf_ms": round(float(np.percentile(inf_arr, 95)), 3),
            "max_inf_ms": round(float(np.max(inf_arr)), 3),
            "wall_s": round(wall_s, 2),
            "peak_rss_mb": round(peak_rss, 1),
        }
        if v9p_base is not None and key in v9p_base.get("per_scenario", {}):
            b_score = float(v9p_base["per_scenario"][key]["benchmark_score"])
            rec["v9_plus_baseline_score"] = b_score
            rec["delta_vs_v9_plus"] = round(score - b_score, 8)
            rec["rel_pct_vs_v9_plus"] = round(100.0 * (score - b_score) / b_score, 4)

        state["per_scenario"][key] = rec
        _atomic_write_json(ckpt_path, state)
        rel_str = (
            f" ({rec['rel_pct_vs_v9_plus']:+.4f}% vs v_9_plus)"
            if "rel_pct_vs_v9_plus" in rec
            else ""
        )
        print(
            f"[done] {key}: score={score:.6f}{rel_str} | C={c_loss:.6f} E={e_cost:.6f} G={g_cost:.6f} "
            f"| inf={rec['mean_inf_ms']:.2f}ms (p95={rec['p95_inf_ms']:.2f}ms) | invalid={invalid_actions} | {wall_s:.1f}s",
            flush=True,
        )

    vals = list(state["per_scenario"].values())
    mean_score = float(np.mean([v["benchmark_score"] for v in vals]))
    mean_c = float(np.mean([v["comfort_loss"] for v in vals]))
    mean_e = float(np.mean([v["energy_cost"] for v in vals]))
    mean_g = float(np.mean([v["carbon_cost"] for v in vals]))
    mean_inf = float(np.mean([v["mean_inf_ms"] for v in vals]))
    tot_wall = float(np.sum([v["wall_s"] for v in vals]))
    tot_invalid = int(np.sum([v["invalid_actions"] for v in vals]))
    peak_rss_all = float(np.max([v["peak_rss_mb"] for v in vals]))

    agg: dict[str, Any] = {
        "scenarios_completed": len(vals),
        "mean_benchmark_score": round(mean_score, 8),
        "mean_comfort_loss": round(mean_c, 8),
        "mean_energy_cost": round(mean_e, 8),
        "mean_carbon_cost": round(mean_g, 8),
        "total_invalid_actions": tot_invalid,
        "mean_inf_ms": round(mean_inf, 3),
        "total_wall_s": round(tot_wall, 2),
        "peak_rss_mb": round(peak_rss_all, 1),
    }
    if v9p_base is not None:
        b_mean = float(v9p_base["fast_dev_4x2016"]["mean_benchmark_score"])
        agg["v9_plus_mean_score"] = b_mean
        agg["delta_vs_v9_plus"] = round(mean_score - b_mean, 8)
        agg["rel_pct_vs_v9_plus"] = round(100.0 * (mean_score - b_mean) / b_mean, 4)

    state["fast_dev_4x2016"] = agg
    state["completed_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(ckpt_path, state)
    if evidence_out is not None:
        _atomic_write_json(evidence_out, state)
    print(f"\n[SUMMARY] {json.dumps(agg, indent=2)}", flush=True)
    return state


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Out-of-sample Fast Dev 4x2016 benchmark for Hybrid submissions.")
    p.add_argument("--submission", type=Path, required=True)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--evidence-out", type=Path, default=None)
    p.add_argument("--steps", type=int, default=2016)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args(argv)
    run_fast_dev_eval(
        submission_path=args.submission.resolve(),
        checkpoint_dir=args.checkpoint_dir.resolve(),
        evidence_out=args.evidence_out.resolve() if args.evidence_out else None,
        steps=args.steps,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
