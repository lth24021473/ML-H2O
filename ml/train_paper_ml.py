"""Collect clean 3R3C step-12 trajectories on training buildings and train Day-1 Thermal Prior.

Strictly uses ONLY scenarios from `{building_train_1, building_train_2, building_train_4, building_train_5}`
and NEVER touches `building_train_7`, `building_train_8`, `ml/gen_scenarios`, or `minneapolis`.
"""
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
from sklearn.linear_model import Ridge

from ml import ARTIFACTS_DIR
from ml.features import PRIOR_FEATURE_NAMES, predict_linear_or_mlp

ALLOWED_TRAIN_BUILDINGS = (
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
)
FORBIDDEN_MARKERS = ("building_train_7", "building_train_8", "gen_scenarios", "minneapolis")
PRIOR_CLIP = 0.35


def discover_training_scenarios(n_per_building: int = 3) -> list[str]:
    """Dynamically enumerate climate-balanced scenarios strictly inside ALLOWED_TRAIN_BUILDINGS."""
    train_root = PROJECT_ROOT / "smart_buildings" / "training_scenarios"
    selected: list[str] = []
    mild_prefs = ("denver", "atlanta", "singapore")
    for idx_b, b_name in enumerate(ALLOWED_TRAIN_BUILDINGS):
        b_dir = train_root / b_name
        if not b_dir.is_dir():
            raise FileNotFoundError(f"Missing training building directory: {b_dir}")
        avail = sorted(w.name for w in b_dir.iterdir() if (w / "config.gin").exists())
        picks: list[str] = []
        for pref in ("fairbanks", "phoenix"):
            m = next((w for w in avail if w.startswith(pref)), None)
            if m:
                picks.append(m)
        if n_per_building >= 3:
            # Rotate mild station preference across buildings to cover denver, atlanta, singapore
            ordered_mild = mild_prefs[idx_b % 3 :] + mild_prefs[: idx_b % 3]
            for st in ordered_mild:
                m = next((w for w in avail if w.startswith(st) and w not in picks), None)
                if m:
                    picks.append(m)
                    if len(picks) >= n_per_building:
                        break
        for w in avail:
            if len(picks) >= n_per_building:
                break
            if w not in picks:
                picks.append(w)
        for w in picks[:n_per_building]:
            sc = f"{b_name}/{w}"
            assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage guard failed: {sc}"
            selected.append(sc)
    return selected


def _run_one_prior_traj(task: tuple[str, int, str, dict]) -> dict[str, object]:
    sc, n_steps, policy_path_str, base_flags = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tune = dict(base_flags)
    tune.update({
        "uext_id_v9": 0,
        "use_ml_prior_paper": 0,
        "use_ml_oat": 0,
        "use_rl_critic_paper": 0,
    })
    os.environ["VER1_TUNE"] = json.dumps(tune)

    from absl import logging
    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    spec_pol = importlib.util.spec_from_file_location(f"pol_pml_{os.getpid()}", policy_path_str)
    assert spec_pol is not None and spec_pol.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_pol)
    spec_pol.loader.exec_module(pol_mod)

    sc_dir = (PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc).resolve()
    b_name = sc.split("/")[0]
    b_id = int(b_name.split("_")[-1])
    cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        env = load_hybrid_environment(sc_dir / "config.gin")
    finally:
        os.chdir(cwd)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    pol = pol_mod.TransferPolicy(meta, spec)
    obs, _ = env.reset()

    u_ext_init = pol.u_ext.copy()
    c_mass_init = pol.c_mass.copy()
    prior_x: np.ndarray | None = None

    for k in range(n_steps):
        act = validate_action(pol.get_action(obs), spec)
        if k == 12 and len(pol._prior_ta_hist) >= 2 and pol.num_zones > 0:
            ta_h = np.asarray(pol._prior_ta_hist, dtype=np.float64)
            oat_h = np.asarray(pol._prior_oat_hist, dtype=np.float64)
            d_ta = np.diff(ta_h, axis=0)
            mean_dt = np.clip(np.mean(d_ta, axis=0), -2.0, 2.0)
            std_dt = np.clip(np.std(d_ta, axis=0), 0.0, 2.0)
            gap_oat = np.maximum(np.abs(np.mean(ta_h, axis=0) - float(np.mean(oat_h))), 1.0)
            dt_per_doat = np.clip((ta_h[-1] - ta_h[0]) / gap_oat, -2.0, 2.0)
            prior_x = np.column_stack([
                np.log1p(np.maximum(pol.zone_area, 1.0) / 50.0),
                pol._ext_ratio,
                pol._int_ratio,
                np.full(pol.num_zones, float(pol._num_floors) / 4.0, dtype=np.float64),
                np.full(pol.num_zones, float(pol.num_zones) / 50.0, dtype=np.float64),
                mean_dt,
                dt_per_doat,
                std_dt,
            ]).astype(np.float64)
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            break

    if prior_x is None:
        return {"X": np.zeros((0, 8), dtype=np.float64), "Y": np.zeros((0, 2), dtype=np.float64), "b": np.zeros(0, dtype=np.int32), "sc": sc}

    prior_y = np.column_stack([
        np.clip(np.log(np.maximum(pol.u_ext, 1e-6) / np.maximum(u_ext_init, 1e-6)), -PRIOR_CLIP, PRIOR_CLIP),
        np.clip(np.log(np.maximum(pol.c_mass, 1e-6) / np.maximum(c_mass_init, 1e-6)), -PRIOR_CLIP, PRIOR_CLIP),
    ]).astype(np.float64)
    return {
        "X": prior_x,
        "Y": prior_y,
        "b": np.full(len(prior_y), b_id, dtype=np.int32),
        "sc": sc,
    }


def fit_ridge_std(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mean) / std
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, Y)
    coef = np.asarray(reg.coef_, dtype=np.float64)
    inter = np.asarray(reg.intercept_, dtype=np.float64)
    W = coef / std[None, :]
    b = inter - (W @ mean)
    return W, b


def main() -> None:
    p = argparse.ArgumentParser(description="Train clean 3R3C Day-1 Thermal Prior and bundle paper_v1_ml.json")
    p.add_argument("--policy", type=Path, default=PROJECT_ROOT / "submissions" / "Paper Unified BMS" / "ver_1_paper.py")
    p.add_argument("--oat-model", type=Path, default=ARTIFACTS_DIR / "oat_model.json")
    p.add_argument("--steps", type=int, default=1728)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-per-bldg", type=int, default=3)
    p.add_argument("--base-flags-json", type=str, default="{}")
    p.add_argument("--base-flags-file", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "paper_v1_ml.json")
    p.add_argument("--metrics-out", type=Path, default=ARTIFACTS_DIR / "paper_v1_ml_metrics.json")
    args = p.parse_args()

    if not args.oat_model.exists():
        raise FileNotFoundError(f"Missing OAT model {args.oat_model}; run ml.collect_data --oat-only and ml.train_oat first.")
    oat_model = json.loads(args.oat_model.read_text(encoding="utf-8"))

    scenarios = discover_training_scenarios(args.n_per_bldg)
    raw_bf = args.base_flags_file.read_text(encoding="utf-8") if args.base_flags_file else args.base_flags_json
    base_flags = json.loads(raw_bf) if raw_bf.strip() else {}
    print(f"[PRIOR_3R3C] Collecting {len(scenarios)} clean scenarios ({args.steps} steps): {scenarios}", flush=True)

    t0 = time.perf_counter()
    tasks = [(sc, args.steps, str(args.policy), base_flags) for sc in scenarios]
    Xs, Ys, Bs = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_run_one_prior_traj, tasks):
            Xs.append(res["X"])
            Ys.append(res["Y"])
            Bs.append(res["b"])
            print(f"  collected {res['sc']:30s} -> {len(res['Y'])} zones", flush=True)

    X = np.vstack(Xs)
    Y = np.vstack(Ys)
    b = np.concatenate(Bs)
    buildings = np.unique(b)
    assert set(buildings.tolist()) == {1, 2, 4, 5}, f"Unexpected building IDs: {buildings.tolist()}"
    assert X.shape[1] == len(PRIOR_FEATURE_NAMES)

    zero_folds = [float(np.mean(np.abs(Y[b == bv]))) for bv in buildings]
    zero_cv_mae = float(np.mean(zero_folds))
    zero_cv_mse = float(np.mean([float(np.mean(Y[b == bv] ** 2)) for bv in buildings]))

    best_alpha = 200.0
    best_cv_mae = float("inf")
    best_cv_mse = float("inf")
    best_folds: list[float] = []
    for alpha in (10.0, 50.0, 200.0, 500.0, 2000.0, 5000.0):
        fold_maes = []
        fold_mses = []
        for bv in buildings:
            m_tr = b != bv
            m_va = b == bv
            W, b0 = fit_ridge_std(X[m_tr], Y[m_tr], alpha)
            pred = np.clip(X[m_va] @ W.T + b0[None, :], -PRIOR_CLIP, PRIOR_CLIP)
            fold_maes.append(float(np.mean(np.abs(Y[m_va] - pred))))
            fold_mses.append(float(np.mean((Y[m_va] - pred) ** 2)))
        cv_mae = float(np.mean(fold_maes))
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_cv_mse = float(np.mean(fold_mses))
            best_alpha = alpha
            best_folds = fold_maes

    W_full, b_full = fit_ridge_std(X, Y, best_alpha)
    x_mean = X.mean(axis=0)
    x_std = np.maximum(X.std(axis=0), 1e-6)
    prior_dict = {
        "kind": "ridge",
        "step": 12,
        "clip": PRIOR_CLIP,
        "W": W_full.tolist(),
        "b": b_full.tolist(),
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
    }
    pred_sk = np.clip(X[:128] @ W_full.T + b_full[None, :], -PRIOR_CLIP, PRIOR_CLIP)
    pred_np = predict_linear_or_mlp(X[:128], prior_dict, clip_min=-PRIOR_CLIP, clip_max=PRIOR_CLIP)
    parity_diff = float(np.max(np.abs(pred_sk - pred_np)))
    assert parity_diff < 1e-10, f"Pure-NumPy parity failed: {parity_diff}"

    manifest = {
        "train_scenarios": scenarios,
        "train_buildings": [int(x) for x in buildings.tolist()],
        "steps_per_scenario": int(args.steps),
        "n_zone_samples": int(len(X)),
        "oat_source": str(args.oat_model.name),
        "holdout_excluded": list(FORBIDDEN_MARKERS),
    }
    bundle = {
        "manifest": manifest,
        "oat": oat_model,
        "prior_3r3c": prior_dict,
    }
    metrics = {
        "manifest": manifest,
        "zero_lobo_cv_mae": zero_cv_mae,
        "zero_lobo_cv_mse": zero_cv_mse,
        "ridge_lobo_cv_mae": best_cv_mae,
        "ridge_lobo_cv_mse": best_cv_mse,
        "best_ridge_alpha": float(best_alpha),
        "per_building_mae": {str(int(bv)): float(fm) for bv, fm in zip(buildings, best_folds)},
        "numpy_parity_max_diff": parity_diff,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[PRIOR_3R3C] Zero MAE={zero_cv_mae:.5f} -> Ridge(alpha={best_alpha}) MAE={best_cv_mae:.5f} | parity={parity_diff:.2e}")
    print(f"Saved {args.out} and {args.metrics_out}")


if __name__ == "__main__":
    main()
