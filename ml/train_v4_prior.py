"""Collect clean 3R3C step-12 trajectories on {b1, b2, b4, b5} and train v_4 Day-1 Thermal Prior.

Strictly uses ONLY scenarios from {building_train_1, building_train_2, building_train_4, building_train_5}
and NEVER touches building_train_7, building_train_8, ml/gen_scenarios, or minneapolis.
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

from ml import ARTIFACTS_DIR, ML_SUBMISSIONS_DIR
from ml.features import PRIOR_FEATURE_NAMES, predict_linear_or_mlp
from ml.train_paper_ml import ALLOWED_TRAIN_BUILDINGS, FORBIDDEN_MARKERS, discover_training_scenarios

PRIOR_CLIP = 0.35


def _run_one_prior_traj(task: tuple[str, int, str]) -> dict[str, object]:
    sc, n_steps, policy_path_str = task
    assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage guard failed: {sc}"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tune = {
        "uext_id_v9": 0,
        "use_ml_oat": 0,
        "use_ml_prior_v4": 0,
        "use_aci_margin": 0,
        "use_ml_val_v4": 0,
        "use_ml_res_dfl": 0,
    }
    os.environ["V4_TUNE"] = json.dumps(tune)

    from absl import logging
    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    spec_pol = importlib.util.spec_from_file_location(f"pol_v4p_{os.getpid()}", policy_path_str)
    assert spec_pol is not None and spec_pol.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_pol)
    spec_pol.loader.exec_module(pol_mod)

    sc_dir = (PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc).resolve()
    b_name = sc.split("/")[0]
    assert b_name in ALLOWED_TRAIN_BUILDINGS, f"Forbidden building {b_name}"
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
    ta_hist: list[np.ndarray] = []
    oat_hist: list[float] = []

    for k in range(n_steps):
        if k <= 12:
            # Extract physical temps causally matching policy step k
            t_meas = np.array(
                [pol._to_kelvin(float(obs[idx]), pol.zone_temp_mean, pol.zone_temp_std) for idx in pol._z_temp_obs],
                dtype=np.float64,
            )
            oat_k = (
                pol._to_kelvin(float(obs[pol.global_oat_idx]), pol.oat_mean, pol.oat_std)
                if pol.global_oat_idx is not None
                else pol.prev_oat
            )
            ta_hist.append(t_meas)
            oat_hist.append(float(oat_k))
            if k == 12 and len(ta_hist) >= 2 and pol.num_zones > 0:
                ta_h = np.asarray(ta_hist, dtype=np.float64)
                oat_h = np.asarray(oat_hist, dtype=np.float64)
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

        act = validate_action(pol.get_action(obs), spec)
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
    p = argparse.ArgumentParser(description="Train clean 3R3C Day-1 Prior + Mahalanobis stats for v_4.")
    p.add_argument("--policy", type=Path, default=ML_SUBMISSIONS_DIR / "v_4.py")
    p.add_argument("--steps", type=int, default=1728)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-per-bldg", type=int, default=4)
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v4_prior_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v4_prior_metrics.json")
    args = p.parse_args()

    scenarios = discover_training_scenarios(args.n_per_bldg)
    for sc in scenarios:
        assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage: {sc}"
    print(f"[V4 PRIOR] Collecting {len(scenarios)} clean 3R3C trajectories ({args.steps} steps)...", flush=True)

    t0 = time.perf_counter()
    tasks = [(sc, args.steps, str(args.policy)) for sc in scenarios]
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

    zero_cv_mae = float(np.mean([float(np.mean(np.abs(Y[b == bv]))) for bv in buildings]))
    zero_cv_mse = float(np.mean([float(np.mean(Y[b == bv] ** 2)) for bv in buildings]))

    best_alpha = 200.0
    best_cv_mae = float("inf")
    best_cv_mse = float("inf")
    best_folds_mae: list[float] = []
    for alpha in (10.0, 50.0, 200.0, 500.0, 2000.0, 5000.0):
        f_mae, f_mse = [], []
        for bv in buildings:
            m_tr = b != bv
            m_va = b == bv
            W, b0 = fit_ridge_std(X[m_tr], Y[m_tr], alpha)
            pred = np.clip(X[m_va] @ W.T + b0[None, :], -PRIOR_CLIP, PRIOR_CLIP)
            f_mae.append(float(np.mean(np.abs(Y[m_va] - pred))))
            f_mse.append(float(np.mean((Y[m_va] - pred) ** 2)))
        cv_mae = float(np.mean(f_mae))
        if cv_mae < best_cv_mae:
            best_cv_mae = cv_mae
            best_cv_mse = float(np.mean(f_mse))
            best_alpha = alpha
            best_folds_mae = f_mae

    W_full, b_full = fit_ridge_std(X, Y, best_alpha)
    x_mean = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False) + 1e-2 * np.eye(X.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    model_dict = {
        "kind": "ridge",
        "step": 12,
        "clip": PRIOR_CLIP,
        "W": W_full.tolist(),
        "b": b_full.tolist(),
        "x_mean": x_mean.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
    }
    pred_sk = np.clip(X[:128] @ W_full.T + b_full[None, :], -PRIOR_CLIP, PRIOR_CLIP)
    pred_np = predict_linear_or_mlp(X[:128], model_dict, clip_min=-PRIOR_CLIP, clip_max=PRIOR_CLIP)
    parity = float(np.max(np.abs(pred_sk - pred_np)))
    assert parity < 1e-10, f"Parity check failed: {parity}"

    diff = X - x_mean[None, :]
    d2 = np.sum((diff @ x_inv_cov) * diff, axis=1)

    metrics = {
        "scenarios": scenarios,
        "n_samples": int(len(X)),
        "buildings": buildings.tolist(),
        "best_ridge_alpha": best_alpha,
        "zero_lobo_mae": zero_cv_mae,
        "zero_lobo_mse": zero_cv_mse,
        "ridge_lobo_mae": best_cv_mae,
        "ridge_lobo_mse": best_cv_mse,
        "per_building_mae": {str(int(bv)): best_folds_mae[i] for i, bv in enumerate(buildings)},
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "numpy_parity_max_diff": parity,
        "elapsed_sec": time.perf_counter() - t0,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[V4 PRIOR] Done in {metrics['elapsed_sec']:.1f}s | alpha={best_alpha} "
        f"MAE: {zero_cv_mae:.5f}->{best_cv_mae:.5f} | MSE: {zero_cv_mse:.5f}->{best_cv_mse:.5f} | "
        f"Maha p50/p95={metrics['maha_d2_p50_p95']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
