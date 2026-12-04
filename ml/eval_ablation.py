"""Out-of-sample holdout ablation & OOD integrity runner for v_8 vs v_7."""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml import ARTIFACTS_DIR, DEFAULT_POLICY_PATH, ML_SUBMISSIONS_DIR

HOLDOUT_SCENARIOS = [
    "building_train_7/fairbanks_7",
    "building_train_7/phoenix_3",
    "building_train_8/denver_6",
    "building_train_8/atlanta_1",
]


def _load_policy(path_str: str, tag: str):
    spec = importlib.util.spec_from_file_location(f"pol_{tag}_{os.getpid()}", path_str)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TransferPolicy


def _eval_one(task: tuple[str, str, dict, str, int]) -> dict:
    pol_path, cfg_name, tune, sc, n_steps = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if Path(pol_path).name == "v_7.py":
        os.environ["V7_TUNE"] = json.dumps(tune)
        os.environ.pop("V8_TUNE", None)
    else:
        os.environ["V8_TUNE"] = json.dumps(tune)
        os.environ.pop("V7_TUNE", None)

    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    cls = _load_policy(pol_path, cfg_name)
    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    pol = cls(meta, spec)
    obs, _ = env.reset()

    tot = c_tot = e_tot = g_tot = 0.0
    t_pol = 0.0
    steps = 0
    for _ in range(n_steps):
        t0 = time.perf_counter()
        raw = pol.get_action(obs)
        t_pol += time.perf_counter() - t0
        c_act = raw["continuous_action"]
        d_act = raw["discrete_action"]
        assert np.all(np.isfinite(c_act)) and np.all(np.isfinite(d_act)), (
            f"Non-finite action in {cfg_name} on {sc}"
        )
        act = validate_action(raw, spec)
        obs, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        tot += abs(float(rr.agent_reward_value))
        c_tot += float(rr.productivity_weight) * abs(float(rr.normalized_productivity_regret))
        e_tot += float(rr.energy_cost_weight) * abs(float(rr.normalized_energy_cost))
        g_tot += float(rr.carbon_emission_weight) * abs(float(rr.normalized_carbon_emission))
        steps += 1
        if term or trunc:
            break

    return {
        "cfg": cfg_name,
        "sc": sc,
        "steps": steps,
        "score": tot / steps,
        "C": c_tot / steps,
        "E": e_tot / steps,
        "G": g_tot / steps,
        "ms_step": 1000.0 * t_pol / max(1, steps),
    }


def _run_ood_one(pol_path: Path, label: str, tune: dict, n_steps: int) -> dict:
    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    ood_gin = PROJECT_ROOT / "scratch" / "ood_minneapolis_ashp" / "config.gin"
    meta_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    if not ood_gin.exists():
        raise FileNotFoundError(f"OOD config not found: {ood_gin}")

    if pol_path.name == "v_7.py":
        os.environ["V7_TUNE"] = json.dumps(tune)
        os.environ.pop("V8_TUNE", None)
    else:
        os.environ["V8_TUNE"] = json.dumps(tune)
        os.environ.pop("V7_TUNE", None)

    cls = _load_policy(str(pol_path), f"ood_{label}")
    env = load_hybrid_environment(ood_gin)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, meta_dir)
    spec = env.action_spec()
    pol = cls(meta, spec)
    obs, _ = env.reset()

    tot = c_tot = e_tot = g_tot = 0.0
    t_pol = 0.0
    ashp_step = None
    steps = 0
    for k in range(n_steps):
        t0 = time.perf_counter()
        raw = pol.get_action(obs)
        t_pol += time.perf_counter() - t0
        if pol.is_ashp and ashp_step is None:
            ashp_step = k
        assert np.all(np.isfinite(raw["continuous_action"])) and np.all(
            np.isfinite(raw["discrete_action"])
        ), f"Non-finite OOD action in {label}"
        act = validate_action(raw, spec)
        obs, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        tot += abs(float(rr.agent_reward_value))
        c_tot += float(rr.productivity_weight) * abs(float(rr.normalized_productivity_regret))
        e_tot += float(rr.energy_cost_weight) * abs(float(rr.normalized_energy_cost))
        g_tot += float(rr.carbon_emission_weight) * abs(float(rr.normalized_carbon_emission))
        steps += 1
        if term or trunc:
            break

    return {
        "cfg": label,
        "sc": "ood_minneapolis_ashp",
        "steps": steps,
        "score": tot / steps,
        "C": c_tot / steps,
        "E": e_tot / steps,
        "G": g_tot / steps,
        "ms_step": 1000.0 * t_pol / max(1, steps),
        "is_ashp": bool(pol.is_ashp),
        "ashp_step": ashp_step,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unseen-holdout ML ablation for v_8 vs v_7.")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--ood-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ood-check", action="store_true")
    parser.add_argument("--v7", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--v8", type=Path, default=ML_SUBMISSIONS_DIR / "v_8.py")
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "v8_ablation.json")
    args = parser.parse_args()

    configs = [
        (str(args.v7), "v7_base", {}),
        (str(args.v8), "v8_ml_oat", {"use_ml_oat": 1, "use_ml_res": 0, "use_ml_val": 0}),
        (str(args.v8), "v8_ml_res", {"use_ml_oat": 0, "use_ml_res": 1, "use_ml_val": 0}),
        (str(args.v8), "v8_ml_val", {"use_ml_oat": 0, "use_ml_res": 0, "use_ml_val": 1}),
        (str(args.v8), "v8_oat_res", {"use_ml_oat": 1, "use_ml_res": 1, "use_ml_val": 0}),
        (str(args.v8), "v8_all_ml", {"use_ml_oat": 1, "use_ml_res": 1, "use_ml_val": 1}),
    ]

    tasks = [(p, cname, tune, sc, args.steps) for p, cname, tune in configs for sc in HOLDOUT_SCENARIOS]
    per_cfg: dict[str, dict[str, dict]] = {}
    t_start = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_eval_one, tasks):
            per_cfg.setdefault(res["cfg"], {})[res["sc"]] = res
            print(
                f"[{res['cfg']:10s}] {res['sc']:28s} | score={res['score']:.6f} "
                f"C={res['C']:.5f} E={res['E']:.5f} G={res['G']:.5f} | {res['ms_step']:.2f}ms",
                flush=True,
            )

    summary = []
    base_mean = None
    print(f"\n=== HOLDOUT ABLATION SUMMARY ({len(HOLDOUT_SCENARIOS)} scenarios, {args.steps} steps, {time.perf_counter()-t_start:.1f}s) ===", flush=True)
    for _, cname, tune in configs:
        rows = list(per_cfg[cname].values())
        m_score = float(np.mean([r["score"] for r in rows]))
        m_c = float(np.mean([r["C"] for r in rows]))
        m_e = float(np.mean([r["E"] for r in rows]))
        m_g = float(np.mean([r["G"] for r in rows]))
        m_ms = float(np.mean([r["ms_step"] for r in rows]))
        if base_mean is None:
            base_mean = m_score
        pct = 100.0 * (m_score - base_mean) / base_mean
        summary.append({
            "cfg": cname,
            "tune": tune,
            "mean_score": m_score,
            "pct_vs_v7": pct,
            "mean_C": m_c,
            "mean_E": m_e,
            "mean_G": m_g,
            "mean_ms_step": m_ms,
        })
        print(
            f"{cname:10s}: mean={m_score:.6f} ({pct:+6.2f}%) | "
            f"C={m_c:.5f} E={m_e:.5f} G={m_g:.5f} | {m_ms:.2f}ms/st",
            flush=True,
        )

    ood_results = {}
    if args.ood_check:
        best_v8 = min(summary[1:], key=lambda r: r["mean_score"])
        ood_v7 = _run_ood_one(args.v7, "v7_base", {}, args.ood_steps)
        ood_v8 = _run_ood_one(args.v8, best_v8["cfg"], best_v8["tune"], args.ood_steps)
        ood_results = {"v7_base": ood_v7, best_v8["cfg"]: ood_v8}
        pct_ood = 100.0 * (ood_v8["score"] - ood_v7["score"]) / ood_v7["score"]
        print(
            f"\n[OOD {args.ood_steps}st] v7_base={ood_v7['score']:.6f} -> "
            f"{best_v8['cfg']}={ood_v8['score']:.6f} ({pct_ood:+.2f}%) | "
            f"ashp={ood_v8['is_ashp']}@{ood_v8['ashp_step']}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"summary": summary, "per_scenario": per_cfg, "ood": ood_results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved ablation -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
