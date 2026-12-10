"""Direct Closed-Loop Residual RL Optimizer for HybridV9PlusResidualPolicy strictly on training_set.

Uses SPSA (Simultaneous Perturbation Stochastic Approximation) with antithetic variance reduction,
L2 regularization toward zero-residual (frozen v_9_plus), worst-climate degradation guard, atomic
checkpointing, and --resume support. Strictly forbids validation_set / fast_dev / OOD during training.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
from ml_rl.hybrid.v9_plus_hybrid import (
    STRUCTURED_PARAM_SPEC,
    HybridV9PlusResidualPolicy,
    default_zero_hybrid_weights,
    hybrid_weights_sha256,
    theta_to_hybrid_weights,
    train_clean_oat_forecaster,
)

# Fast balanced 3-climate training batch strictly from training_set (b1 = 39 zones, ~2.5 min/eval;
# b4 reserved for unseen-building internal_val; b7/b8/OOD strictly untouched!)
DEFAULT_TRAIN_BATCH: tuple[tuple[str, str, int], ...] = (
    ("building_train_1", "fairbanks_1", 720),  # Cold extreme (gas/carbon)
    ("building_train_1", "phoenix_5", 432),    # Hot dry (peak TOU electricity)
    ("building_train_1", "singapore_8", 432),  # Hot humid (electricity)
)


def evaluate_batch(
    batch: tuple[tuple[str, str, int], ...],
    weights: dict[str, Any],
    *,
    occupancy_seed: int = 17321,
    random_seed: int = 42,
) -> dict[str, dict[str, float]]:
    splits_man = load_splits_manifest()
    allowed_train = {
        (s["building"], s["weather"])
        for s in splits_man["splits"]["training_set"]["scenarios"]
        if s["building"] != "building_train_4"
    }
    out: dict[str, dict[str, float]] = {}
    for b, w, steps in batch:
        assert_not_strict_final_ood(building=b, weather=w)
        if (b, w) not in allowed_train:
            raise ValueError(f"Leakage guard: {(b, w)} is not in training_set!")
        with SmartBuildingMLRLEnv(
            building=b,
            weather=w,
            max_steps=steps,
            occupancy_seed=occupancy_seed,
            random_seed=random_seed,
        ) as env:
            _, info = env.reset(occupancy_seed=occupancy_seed, random_seed=random_seed)
            pol = HybridV9PlusResidualPolicy(
                env.building_meta_data, env.action_spec, hybrid_weights=weights
            )
            raw_obs = info["raw_obs"]
            tot_r = tot_c = tot_e = tot_g = 0.0
            for _ in range(steps):
                act = pol.get_action(raw_obs)
                _, r, _, _, s_info = env.step(act)
                rd = s_info["reward_decomposition"]
                tot_r += float(r)
                tot_c += float(rd["comfort_loss"])
                tot_e += float(rd["energy_cost"])
                tot_g += float(rd["carbon_cost"])
                raw_obs = s_info["raw_obs"]
        out[f"{b}/{w}"] = {
            "score": -tot_r / steps,
            "C": tot_c / steps,
            "E": tot_e / steps,
            "G": tot_g / steps,
        }
        gc.collect()
    return out


def relative_loss(
    res: dict[str, dict[str, float]],
    base_res: dict[str, dict[str, float]],
    theta: np.ndarray,
    l2_reg: float,
) -> tuple[float, float, float]:
    rels = [
        (res[k]["score"] - base_res[k]["score"]) / max(base_res[k]["score"], 1e-9)
        for k in base_res
    ]
    mean_rel = float(np.mean(rels))
    worst_rel = float(np.max(rels))
    # Soft worst-climate guard penalty if any climate worsens > +0.25%
    guard_pen = 2.0 * max(0.0, worst_rel - 0.0025)
    reg_pen = float(l2_reg * np.sum(theta * theta))
    return mean_rel + guard_pen + reg_pen, mean_rel, worst_rel


def atomic_save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid v_9_plus + Bounded Residual RL via SPSA.")
    parser.add_argument("--run-dir", type=Path, default=Path("results/ml_rl_runs/hybrid_v9p_res_rl_s42"))
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oat-alpha", type=float, default=0.75)
    parser.add_argument("--c0", type=float, default=0.22)
    parser.add_argument("--a0", type=float, default=0.35)
    parser.add_argument("--l2", type=float, default=2e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "rl_state.json"

    # 1. Fit Clean Causal OAT Forecaster strictly on training_set ({b1,b2,b5}, excluding b4)
    oat_info = train_clean_oat_forecaster(exclude_buildings=("building_train_4",))
    oat_W = oat_info["oat_W"]

    n_params = len(STRUCTURED_PARAM_SPEC)
    rng = np.random.default_rng(args.seed)

    if args.resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        base_res = state["base_res"]
        theta = np.asarray(state["theta"], dtype=np.float64)
        best_theta = np.asarray(state["best_theta"], dtype=np.float64)
        best_obj = float(state["best_obj"])
        best_mean_rel = float(state["best_mean_rel"])
        best_oat_alpha = float(state["best_oat_alpha"])
        start_iter = int(state["completed_iters"])
        history = list(state["history"])
        # Advance RNG deterministically
        for _ in range(start_iter):
            rng.choice([-1.0, 1.0], size=n_params)
        print(f"[RESUME] Loaded state at iter {start_iter}, best_mean_rel={100*best_mean_rel:+.3f}%", flush=True)
    else:
        print("[INIT] Evaluating frozen v_9_plus baseline (theta=0, oat_alpha=0)...", flush=True)
        t0 = time.perf_counter()
        base_res = evaluate_batch(DEFAULT_TRAIN_BATCH, default_zero_hybrid_weights())
        print(
            f"[BASE] wall={time.perf_counter()-t0:.1f}s | "
            + " | ".join(f"{k.split('/')[1]}={v['score']:.6f}" for k, v in base_res.items()),
            flush=True,
        )

        # Evaluate Clean OAT alone first (zero-residual theta=0, oat_alpha=args.oat_alpha)
        theta = np.zeros(n_params, dtype=np.float64)
        best_theta = theta.copy()
        best_obj = 0.0
        best_mean_rel = 0.0
        best_oat_alpha = 0.0
        history = []

        if args.oat_alpha > 0.0:
            t1 = time.perf_counter()
            w_oat = theta_to_hybrid_weights(theta, oat_W=oat_W, oat_alpha=args.oat_alpha)
            res_oat = evaluate_batch(DEFAULT_TRAIN_BATCH, w_oat)
            obj_oat, mrel_oat, wrel_oat = relative_loss(res_oat, base_res, theta, args.l2)
            print(
                f"[CLEAN_OAT a={args.oat_alpha}] wall={time.perf_counter()-t1:.1f}s | "
                f"mean_rel={100*mrel_oat:+.3f}% worst_rel={100*wrel_oat:+.3f}% | "
                + " | ".join(
                    f"{k.split('/')[1]}={100*(res_oat[k]['score']-base_res[k]['score'])/base_res[k]['score']:+.2f}%"
                    for k in base_res
                ),
                flush=True,
            )
            history.append({"iter": 0, "tag": "clean_oat_only", "mean_rel": mrel_oat, "worst_rel": wrel_oat, "res": res_oat})
            if obj_oat < best_obj:
                best_obj = obj_oat
                best_mean_rel = mrel_oat
                best_oat_alpha = float(args.oat_alpha)

        start_iter = 0
        atomic_save_json(
            state_path,
            {
                "completed_iters": 0,
                "base_res": base_res,
                "theta": theta.tolist(),
                "best_theta": best_theta.tolist(),
                "best_obj": best_obj,
                "best_mean_rel": best_mean_rel,
                "best_oat_alpha": best_oat_alpha,
                "oat_info": {k: v for k, v in oat_info.items() if k != "oat_W"},
                "history": history,
            },
        )

    # 2. Direct Closed-Loop SPSA Residual RL (antithetic + accept-if-better line verification)
    for it in range(start_iter, args.iterations):
        t_it = time.perf_counter()
        ck = args.c0 / ((it + 1) ** 0.101)
        ak = args.a0 / ((it + 1 + 1.0) ** 0.602)
        delta = rng.choice([-1.0, 1.0], size=n_params)

        th_plus = np.clip(theta + ck * delta, -1.5, 1.5)
        th_minus = np.clip(theta - ck * delta, -1.5, 1.5)

        w_plus = theta_to_hybrid_weights(th_plus, oat_W=oat_W, oat_alpha=best_oat_alpha)
        w_minus = theta_to_hybrid_weights(th_minus, oat_W=oat_W, oat_alpha=best_oat_alpha)

        res_p = evaluate_batch(DEFAULT_TRAIN_BATCH, w_plus)
        res_m = evaluate_batch(DEFAULT_TRAIN_BATCH, w_minus)

        obj_p, mrel_p, wrel_p = relative_loss(res_p, base_res, th_plus, args.l2)
        obj_m, mrel_m, wrel_m = relative_loss(res_m, base_res, th_minus, args.l2)

        # Normalized SPSA gradient step (scale-invariant to tiny score differences)
        diff = obj_p - obj_m
        if abs(diff) > 1e-9:
            g_hat = np.sign(diff) * delta  # robust sign-SPSA avoids step blow-up on noisy simulator
            cand_theta = np.clip(theta - ak * g_hat, -1.5, 1.5)
        else:
            cand_theta = theta.copy()

        # Check best among (+, -, cand)
        w_cand = theta_to_hybrid_weights(cand_theta, oat_W=oat_W, oat_alpha=best_oat_alpha)
        res_c = evaluate_batch(DEFAULT_TRAIN_BATCH, w_cand)
        obj_c, mrel_c, wrel_c = relative_loss(res_c, base_res, cand_theta, args.l2)

        triplets = [
            (obj_p, mrel_p, wrel_p, th_plus, res_p, "plus"),
            (obj_m, mrel_m, wrel_m, th_minus, res_m, "minus"),
            (obj_c, mrel_c, wrel_c, cand_theta, res_c, "step"),
        ]
        triplets.sort(key=lambda x: x[0])
        top_obj, top_mrel, top_wrel, top_th, top_res, top_tag = triplets[0]

        improved = top_obj < best_obj
        if improved:
            best_obj = top_obj
            best_mean_rel = top_mrel
            best_theta = top_th.copy()
            theta = top_th.copy()
        elif obj_c < min(obj_p, obj_m):
            theta = cand_theta.copy()

        dt_it = time.perf_counter() - t_it
        print(
            f"[ITER {it+1}/{args.iterations}] ({dt_it:.0f}s) "
            f"+:{100*mrel_p:+.3f}% -:{100*mrel_m:+.3f}% step:{100*mrel_c:+.3f}% "
            f"| best={100*best_mean_rel:+.3f}% (worst={100*top_wrel:+.3f}%, {top_tag}, impr={improved})",
            flush=True,
        )
        history.append(
            {
                "iter": it + 1,
                "mrel_plus": mrel_p,
                "mrel_minus": mrel_m,
                "mrel_step": mrel_c,
                "best_mean_rel": best_mean_rel,
                "best_tag": top_tag,
                "improved": improved,
                "best_per_scenario": {
                    k: round(100.0 * (top_res[k]["score"] - base_res[k]["score"]) / base_res[k]["score"], 3)
                    for k in base_res
                },
            }
        )

        best_weights = theta_to_hybrid_weights(best_theta, oat_W=oat_W, oat_alpha=best_oat_alpha)
        best_weights["weights_sha256"] = hybrid_weights_sha256(best_weights)
        atomic_save_json(run_dir / "best_hybrid_weights.json", best_weights)
        atomic_save_json(
            state_path,
            {
                "completed_iters": it + 1,
                "base_res": base_res,
                "theta": theta.tolist(),
                "best_theta": best_theta.tolist(),
                "best_obj": best_obj,
                "best_mean_rel": best_mean_rel,
                "best_oat_alpha": best_oat_alpha,
                "oat_info": {k: v for k, v in oat_info.items() if k != "oat_W"},
                "history": history,
            },
        )

    print(
        f"\n[FINISHED] best_mean_rel={100*best_mean_rel:+.3f}% | best_oat_alpha={best_oat_alpha} | "
        f"saved={run_dir / 'best_hybrid_weights.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
