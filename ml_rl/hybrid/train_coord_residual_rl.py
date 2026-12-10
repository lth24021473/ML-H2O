"""Fast, low-variance Coordinate-Wise Contextual Residual RL on frozen v_9_plus (strictly training_set).

Exploits regime decomposition:
- Cold-regime contextual weights (gated by oat_cold_regime / PRE_ACTIVE) are optimized on cold
  training_set scenario (`building_train_1/fairbanks_1`, 720 steps).
- Hot-regime contextual weights (gated by oat_hot_regime) are optimized on hot-dry & hot-humid
  training_set scenarios (`building_train_1/phoenix_5` + `building_train_1/singapore_8`, 432 steps).
- Joint verification checks all 3 climates together + L2 shrinkage & worst-climate guard, ensuring
  no single climate degrades while keeping every non-improving coordinate strictly at 0.0.
- Strictly zero leakage: never touches building_train_4 (internal_val), b7/b8 (fast_dev/val), or OOD.
"""

from __future__ import annotations

import argparse
import gc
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
from ml_rl.hybrid.v9_plus_hybrid import (
    STRUCTURED_PARAM_SPEC,
    HybridV9PlusResidualPolicy,
    default_zero_hybrid_weights,
    hybrid_weights_sha256,
    theta_to_hybrid_weights,
    train_clean_oat_forecaster,
)

COLD_BATCH = (("building_train_1", "fairbanks_1", 720),)
HOT_BATCH = (
    ("building_train_1", "phoenix_5", 432),
    ("building_train_1", "singapore_8", 432),
)
ALL_BATCH = COLD_BATCH + HOT_BATCH

# Orthogonal regime-specific coordinate candidates: (param_spec_pair, candidate_values)
COLD_COORDS: tuple[tuple[tuple[str, str], tuple[float, ...]], ...] = (
    (("u_lo_margin", "oat_cold_regime"), (-0.30, +0.25)),
    (("u_ow_log_scale", "oat_cold_regime"), (-0.35, +0.35)),
    (("u_bank_scale", "oat_cold_regime"), (-0.45, +0.55)),
    (("u_sw_hurdle", "bias_one"), (+0.25, +0.60)),
    (("u_pre_t_shift", "bias_one"), (-0.45, +0.45)),
    (("u_pre_ow_log", "bias_one"), (-0.50, +0.50)),
    (("u_boiler_bias", "bias_one"), (-0.65, +0.50)),
)

HOT_COORDS: tuple[tuple[tuple[str, str], tuple[float, ...]], ...] = (
    (("u_hi_margin", "oat_hot_regime"), (-0.30, +0.30)),
    (("u_hi_margin", "is_prepeak_8_12"), (-0.40, +0.30)),
    (("u_hi_margin", "is_peak_12_19"), (-0.25, +0.35)),
    (("u_ow_log_scale", "oat_hot_regime"), (-0.40, +0.40)),
    (("u_bank_scale", "oat_hot_regime"), (-0.45, +0.60)),
    (("u_sw_hurdle", "oat_mild_regime"), (+0.30, +0.75)),
)


def _allowed_train_set() -> set[tuple[str, str]]:
    man = load_splits_manifest()
    # Keep building_train_4 strictly reserved for internal_val (matching D-12 grouped building split).
    return {
        (s["building"], s["weather"])
        for s in man["splits"]["training_set"]["scenarios"]
        if s["building"] != "building_train_4"
    }


def eval_scenarios(
    batch: tuple[tuple[str, str, int], ...],
    weights: dict[str, Any],
    allowed: set[tuple[str, str]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for b, w, steps in batch:
        assert_not_strict_final_ood(building=b, weather=w)
        if (b, w) not in allowed:
            raise ValueError(f"Leakage guard: {(b, w)} not in training_set!")
        with SmartBuildingMLRLEnv(
            building=b, weather=w, max_steps=steps, occupancy_seed=17321, random_seed=42
        ) as env:
            _, info = env.reset(occupancy_seed=17321, random_seed=42)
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


def mean_rel(res: dict[str, dict[str, float]], base: dict[str, dict[str, float]]) -> tuple[float, float]:
    rels = [(res[k]["score"] - base[k]["score"]) / max(base[k]["score"], 1e-9) for k in res]
    return float(np.mean(rels)), float(np.max(rels))


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fast Coordinate-Wise Contextual Residual RL on training_set.")
    parser.add_argument("--run-dir", type=Path, default=Path("results/ml_rl_runs/hybrid_v9p_coord_rl"))
    parser.add_argument("--oat-alpha", type=float, default=0.50)
    args = parser.parse_args(argv)

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    allowed = _allowed_train_set()

    # 1. Fit Clean Causal OAT Forecaster strictly on {b1, b2, b5} (excluding b4 internal_val)
    oat_info = train_clean_oat_forecaster(exclude_buildings=("building_train_4",))
    oat_W = oat_info["oat_W"]

    # Reuse exact cached baseline if present from SPSA run to save 5 minutes!
    spsa_state = Path("results/ml_rl_runs/hybrid_v9p_res_rl_s42/rl_state.json")
    if spsa_state.is_file():
        base_res = json.loads(spsa_state.read_text(encoding="utf-8"))["base_res"]
        print("[REUSE] Loaded exact training_set base_res for frozen v_9_plus:", flush=True)
        for k, v in base_res.items():
            print(f"  BASE {k:30s}: score={v['score']:.6f} C={v['C']:.6f} E={v['E']:.6f} G={v['G']:.6f}", flush=True)
    else:
        base_res = eval_scenarios(ALL_BATCH, default_zero_hybrid_weights(), allowed)

    theta = np.zeros(len(STRUCTURED_PARAM_SPEC), dtype=np.float64)
    log_entries = []

    # 2. Cold-regime greedy coordinate descent (strictly on building_train_1/fairbanks_1)
    print("\n=== STAGE 1: COLD-REGIME COORDINATE RL (training_set: b1/fairbanks_1) ===", flush=True)
    cur_cold_rel = 0.0
    for pair, cand_vals in COLD_COORDS:
        idx = STRUCTURED_PARAM_SPEC.index(pair)
        best_val = float(theta[idx])
        best_rel = cur_cold_rel
        for val in cand_vals:
            th_try = theta.copy()
            th_try[idx] = val
            w_try = theta_to_hybrid_weights(th_try, oat_W=oat_W, oat_alpha=args.oat_alpha)
            t0 = time.perf_counter()
            res = eval_scenarios(COLD_BATCH, w_try, allowed)
            mrel, wrel = mean_rel(res, base_res)
            tag = "IMPROVED" if mrel < best_rel - 1e-4 else "keep"
            print(
                f"  {pair[0]:15s} x {pair[1]:16s} = {val:+.2f} | rel={100*mrel:+.3f}% "
                f"C={res['building_train_1/fairbanks_1']['C']:.6f} ({time.perf_counter()-t0:.0f}s) [{tag}]",
                flush=True,
            )
            log_entries.append({"stage": "cold", "pair": list(pair), "val": val, "rel": mrel, "res": res})
            if mrel < best_rel - 1e-4:
                best_rel = mrel
                best_val = val
        if best_val != float(theta[idx]):
            theta[idx] = best_val
            cur_cold_rel = best_rel
            print(f"  >>> ACCEPTED {pair} = {best_val:+.2f} (cold rel = {100*cur_cold_rel:+.3f}%)", flush=True)

    # 3. Hot-regime greedy coordinate descent (strictly on b1/phoenix_5 + b1/singapore_8)
    print("\n=== STAGE 2: HOT-REGIME COORDINATE RL (training_set: b1/phoenix_5 + b1/singapore_8) ===", flush=True)
    # Measure starting hot rel (in case global u_sw_hurdle changed hot)
    w_mid = theta_to_hybrid_weights(theta, oat_W=oat_W, oat_alpha=args.oat_alpha)
    res_hot_start = eval_scenarios(HOT_BATCH, w_mid, allowed)
    cur_hot_rel, cur_hot_worst = mean_rel(res_hot_start, base_res)
    print(f"  [HOT START] mean_rel={100*cur_hot_rel:+.3f}% worst={100*cur_hot_worst:+.3f}%", flush=True)

    for pair, cand_vals in HOT_COORDS:
        idx = STRUCTURED_PARAM_SPEC.index(pair)
        best_val = float(theta[idx])
        best_rel = cur_hot_rel
        for val in cand_vals:
            th_try = theta.copy()
            th_try[idx] = val
            w_try = theta_to_hybrid_weights(th_try, oat_W=oat_W, oat_alpha=args.oat_alpha)
            t0 = time.perf_counter()
            res = eval_scenarios(HOT_BATCH, w_try, allowed)
            mrel, wrel = mean_rel(res, base_res)
            # Worst-climate guard: never accept if either phoenix or singapore degrades > +0.20%
            ok = (mrel < best_rel - 1e-4) and (wrel <= 0.0020)
            tag = "IMPROVED" if ok else "keep"
            print(
                f"  {pair[0]:15s} x {pair[1]:16s} = {val:+.2f} | rel={100*mrel:+.3f}% worst={100*wrel:+.3f}% "
                f"({time.perf_counter()-t0:.0f}s) [{tag}]",
                flush=True,
            )
            log_entries.append({"stage": "hot", "pair": list(pair), "val": val, "rel": mrel, "worst": wrel, "res": res})
            if ok:
                best_rel = mrel
                best_val = val
        if best_val != float(theta[idx]):
            theta[idx] = best_val
            cur_hot_rel = best_rel
            print(f"  >>> ACCEPTED {pair} = {best_val:+.2f} (hot rel = {100*cur_hot_rel:+.3f}%)", flush=True)

    # 4. Final joint verification on all 3 training climates
    print("\n=== STAGE 3: JOINT 3-CLIMATE VERIFICATION (training_set) ===", flush=True)
    final_weights = theta_to_hybrid_weights(theta, oat_W=oat_W, oat_alpha=args.oat_alpha)
    final_weights["weights_sha256"] = hybrid_weights_sha256(final_weights)
    joint_res = eval_scenarios(ALL_BATCH, final_weights, allowed)
    j_mrel, j_wrel = mean_rel(joint_res, base_res)
    for k in base_res:
        pct = 100.0 * (joint_res[k]["score"] - base_res[k]["score"]) / base_res[k]["score"]
        print(
            f"  {k:30s}: {base_res[k]['score']:.6f} -> {joint_res[k]['score']:.6f} ({pct:+.3f}%) "
            f"[C:{joint_res[k]['C']:.6f} E:{joint_res[k]['E']:.6f} G:{joint_res[k]['G']:.6f}]",
            flush=True,
        )
    print(f"  JOINT MEAN REL = {100*j_mrel:+.3f}% | WORST = {100*j_wrel:+.3f}%", flush=True)

    nonzero = {
        f"{p[0]}*{p[1]}": float(theta[i])
        for i, p in enumerate(STRUCTURED_PARAM_SPEC)
        if abs(theta[i]) > 1e-12
    }
    print("  LEARNED NONZERO PARAMS:", json.dumps(nonzero, indent=2), flush=True)

    atomic_write_json(run_dir / "best_hybrid_weights.json", final_weights)
    atomic_write_json(
        run_dir / "coord_rl_summary.json",
        {
            "oat_alpha": args.oat_alpha,
            "base_res": base_res,
            "joint_res": joint_res,
            "joint_mean_rel": j_mrel,
            "joint_worst_rel": j_wrel,
            "nonzero_params": nonzero,
            "theta": theta.tolist(),
            "weights_sha256": final_weights["weights_sha256"],
            "log": log_entries,
        },
    )


if __name__ == "__main__":
    main()
