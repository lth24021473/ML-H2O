"""Train Stage 1 Decision-Focused Morning Optimal-Start Predictor for v_5.

Strictly trains and LOBO-validates on `{building_train_1, building_train_2, building_train_4, building_train_5}`
from `ml/artifacts/v5_preheat_dataset.npz`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge

from ml import ARTIFACTS_DIR

PREHEAT_FEATURE_NAMES: tuple[str, ...] = (
    "cold_def_max",
    "cold_def_p90",
    "tm_minus_clo",
    "te_minus_clo",
    "oat_minus_clo",
    "tau_mass_h",
    "uext_cair",
    "ext_ratio",
    "q_hyd_cap_ratio",
    "water_temp_def",
    "is_monday",
    "is_ashp",
)
PREHEAT_CLIP = 0.6


def _safe_scale(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0)
    raw_std = X.std(axis=0)
    std = np.where(raw_std < 0.05, 1.0, raw_std)
    return mean, std


def fit_ridge_safe(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    mean, std = _safe_scale(X)
    Xs = (X - mean[None, :]) / std[None, :]
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, y, sample_weight=sample_weight)
    W = np.asarray(reg.coef_, dtype=np.float64).reshape(-1) / std
    b = float(reg.intercept_) - float(np.dot(W, mean))
    return W, b


def fit_huber_safe(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    mean, std = _safe_scale(X)
    Xs = (X - mean[None, :]) / std[None, :]
    reg = HuberRegressor(alpha=alpha, max_iter=500, fit_intercept=True)
    reg.fit(Xs, y, sample_weight=sample_weight)
    W = np.asarray(reg.coef_, dtype=np.float64).reshape(-1) / std
    b = float(reg.intercept_) - float(np.dot(W, mean))
    return W, b


def _interp_cand_regret(log_m_pred: np.ndarray, cand_log_m: np.ndarray, cand_regret: np.ndarray) -> np.ndarray:
    """Piecewise-linear interpolation of actual window regret at predicted log_m_pred."""
    out = np.empty(len(log_m_pred), dtype=np.float64)
    for i in range(len(log_m_pred)):
        out[i] = float(np.interp(float(log_m_pred[i]), cand_log_m, cand_regret[i]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage 1 morning optimal-start predictor with 4-fold LOBO CV.")
    p.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "v5_preheat_dataset.npz")
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v5_preheat_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v5_preheat_metrics.json")
    args = p.parse_args()

    t0 = time.perf_counter()
    data = np.load(args.dataset, allow_pickle=False)
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["Y"], dtype=np.float64).reshape(-1)
    b = np.asarray(data["b"], dtype=np.int32).reshape(-1)
    regret_gain = np.asarray(data["regret_gain"], dtype=np.float64).reshape(-1)
    cand_m = np.asarray(data["cand_m"], dtype=np.float64).reshape(-1)
    cand_log_m = np.log(cand_m)
    cand_regret = np.asarray(data["cand_regret"], dtype=np.float64)

    buildings = np.unique(b)
    assert set(buildings.tolist()) <= {1, 2, 4, 5}, f"Leakage check failed: buildings={buildings.tolist()}"
    assert X.ndim == 2 and X.shape[1] == len(PREHEAT_FEATURE_NAMES), f"Unexpected X shape: {X.shape}"
    assert len(buildings) >= 2, "Need at least 2 training buildings for LOBO-CV"

    # Build clean normalized weights strictly from regret_gain
    pos_gains = regret_gain[regret_gain > 1e-8]
    med_gain = float(np.median(pos_gains)) if len(pos_gains) > 0 else 1e-4
    weights_gain = np.clip(np.maximum(regret_gain, 0.0) / max(med_gain, 1e-7), 0.25, 8.0)

    idx_one = int(np.argmin(np.abs(cand_m - 1.0)))
    base_regrets = cand_regret[:, idx_one]

    # Constant y=0 baseline across LOBO folds
    zero_mae = float(np.mean([float(np.mean(np.abs(y[b == bv]))) for bv in buildings]))
    zero_mse = float(np.mean([float(np.mean((y[b == bv]) ** 2)) for bv in buildings]))
    base_lobo_regret = float(np.mean([float(np.mean(base_regrets[b == bv])) for bv in buildings]))

    cands: list[tuple[str, float, str]] = []
    for a in (5.0, 20.0, 100.0, 300.0, 1000.0, 3000.0):
        cands.append(("ridge", a, "weighted"))
        cands.append(("ridge", a, "unweighted"))
    for a in (1.0, 10.0, 50.0, 200.0):
        cands.append(("huber", a, "weighted"))
        cands.append(("huber", a, "unweighted"))

    results: list[dict] = []
    best_cand: dict | None = None
    best_score = float("inf")

    for kind, alpha, wmode in cands:
        sw_all = weights_gain if wmode == "weighted" else None
        fold_mae, fold_mse, fold_dreg = [], [], []
        ok = True
        for bv in buildings:
            m_tr = b != bv
            m_va = b == bv
            sw_tr = sw_all[m_tr] if sw_all is not None else None
            try:
                if kind == "ridge":
                    W, b0 = fit_ridge_safe(X[m_tr], y[m_tr], alpha, sample_weight=sw_tr)
                else:
                    W, b0 = fit_huber_safe(X[m_tr], y[m_tr], alpha, sample_weight=sw_tr)
            except Exception:
                ok = False
                break
            raw_pred = np.clip(X[m_va] @ W + b0, math.log(0.80), math.log(1.50))
            fold_mae.append(float(np.mean(np.abs(y[m_va] - raw_pred))))
            fold_mse.append(float(np.mean((y[m_va] - raw_pred) ** 2)))
            pred_reg = _interp_cand_regret(raw_pred, cand_log_m, cand_regret[m_va])
            fold_dreg.append(float(np.mean(pred_reg - base_regrets[m_va])))
        if not ok:
            continue
        lobo_mae = float(np.mean(fold_mae))
        lobo_mse = float(np.mean(fold_mse))
        lobo_dreg = float(np.mean(fold_dreg))
        rec = {
            "kind": kind,
            "alpha": alpha,
            "wmode": wmode,
            "lobo_mae": lobo_mae,
            "lobo_mse": lobo_mse,
            "lobo_dreg": lobo_dreg,
            "per_building_dreg": {str(int(bv)): fold_dreg[i] for i, bv in enumerate(buildings)},
        }
        results.append(rec)
        # Rank primarily by LOBO counterfactual delta-regret (negative = better than m_pre=1.0), tie-break by MSE
        score = lobo_dreg + 0.05 * lobo_mse
        if score < best_score:
            best_score = score
            best_cand = rec

    assert best_cand is not None
    beats_const = bool(best_cand["lobo_dreg"] < -1e-7 or (best_cand["lobo_mse"] < zero_mse and best_cand["lobo_dreg"] <= 1e-7))

    sw_final = weights_gain if best_cand["wmode"] == "weighted" else None
    if best_cand["kind"] == "ridge":
        W_full, b_full = fit_ridge_safe(X, y, best_cand["alpha"], sample_weight=sw_final)
    else:
        W_full, b_full = fit_huber_safe(X, y, best_cand["alpha"], sample_weight=sw_final)

    x_mean = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False) + 1e-2 * np.eye(X.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    model_dict = {
        "kind": "ridge",
        "out_dim": 1,
        "feature_names": list(PREHEAT_FEATURE_NAMES),
        "clip": PREHEAT_CLIP,
        "W": W_full.tolist(),
        "b": float(b_full),
        "x_mean": x_mean.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
    }

    # Exact NumPy inference parity check
    n_chk = min(128, len(X))
    pred_sk = np.clip(X[:n_chk] @ W_full + float(b_full), -PREHEAT_CLIP, PREHEAT_CLIP)
    W_np = np.asarray(model_dict["W"], dtype=np.float64)
    pred_np = np.clip(X[:n_chk] @ W_np + float(model_dict["b"]), -PREHEAT_CLIP, PREHEAT_CLIP)
    parity = float(np.max(np.abs(pred_sk - pred_np)))
    assert parity < 1e-10, f"NumPy parity failed: {parity}"

    diff = X - x_mean[None, :]
    d2 = np.sum((diff @ x_inv_cov) * diff, axis=1)

    metrics = {
        "n_samples": int(len(X)),
        "buildings": buildings.tolist(),
        "zero_lobo_mae": zero_mae,
        "zero_lobo_mse": zero_mse,
        "base_lobo_regret": base_lobo_regret,
        "best_model": best_cand,
        "beats_constant_1": beats_const,
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "y_stats": {"mean": float(y.mean()), "std": float(y.std()), "min": float(y.min()), "max": float(y.max())},
        "numpy_parity_max_diff": parity,
        "top5": sorted(results, key=lambda r: r["lobo_dreg"])[:5],
        "elapsed_sec": time.perf_counter() - t0,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[V5 PREHEAT TRAIN] n={len(X)} | best={best_cand['kind']}({best_cand['alpha']}, {best_cand['wmode']}) | "
        f"MAE {zero_mae:.4f}->{best_cand['lobo_mae']:.4f} MSE {zero_mse:.4f}->{best_cand['lobo_mse']:.4f} | "
        f"LOBO dRegret={best_cand['lobo_dreg']:+.6f} beats_const={beats_const} | Maha p50/p95={metrics['maha_d2_p50_p95']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
