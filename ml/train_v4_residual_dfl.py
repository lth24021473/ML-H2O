"""Train Decision-Focused Boundary-Weighted 3R3C 1-Step Residual Ridge for v_4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.linear_model import Ridge

from ml import ARTIFACTS_DIR
from ml.features import RESIDUAL_FEATURE_NAMES, predict_linear_or_mlp

RESIDUAL_CLIP = 0.30


def _dfl_sample_weights(X: np.ndarray, d_band: np.ndarray) -> np.ndarray:
    """Combine 3-regime balance with decision-focused comfort-boundary weighting."""
    d_oat_k = X[:, 2] * 20.0
    reg = np.where(d_oat_k > 10.0, 0, np.where(d_oat_k < -3.0, 1, 2))
    counts = np.bincount(reg, minlength=3).astype(np.float64)
    inv_freq = np.where(counts > 0.0, len(X) / (3.0 * np.maximum(counts, 1.0)), 1.0)
    w_reg = inv_freq[reg]
    w_bnd = 1.0 + 4.0 * np.exp(-np.maximum(0.0, d_band) / 0.5)
    return w_reg * w_bnd


def fit_ridge_std(
    X: np.ndarray, y: np.ndarray, alpha: float, sample_weight: np.ndarray
) -> tuple[np.ndarray, float]:
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mean) / std
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, y, sample_weight=sample_weight)
    W = np.asarray(reg.coef_, dtype=np.float64) / std
    b = float(np.asarray(reg.intercept_, dtype=np.float64) - np.dot(mean, W))
    return W, b


def main() -> None:
    p = argparse.ArgumentParser(description="Train DFL boundary-weighted 3R3C residual Ridge.")
    p.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "v4_residual_dataset.npz")
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v4_residual_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v4_residual_metrics.json")
    args = p.parse_args()

    d = np.load(args.dataset)
    X = np.asarray(d["X"], dtype=np.float64)
    y = np.asarray(d["y"], dtype=np.float64)
    d_band = np.asarray(d["d_band"], dtype=np.float64)
    b = np.asarray(d["building_id"], dtype=np.int32)

    assert X.shape[1] == len(RESIDUAL_FEATURE_NAMES)
    buildings = np.unique(b)
    assert set(buildings.tolist()) == {1, 2, 4, 5}, f"Unexpected building IDs: {buildings.tolist()}"

    sw = _dfl_sample_weights(X, d_band)
    zero_cv = float(np.mean([float(np.mean(np.abs(y[b == bv]))) for bv in buildings]))

    best_alpha = 5000.0
    best_cv = float("inf")
    for alpha in (200.0, 1000.0, 5000.0, 15000.0, 40000.0):
        f_mae = []
        for bv in buildings:
            m_tr = b != bv
            m_va = b == bv
            W, b0 = fit_ridge_std(X[m_tr], y[m_tr], alpha, sw[m_tr])
            pred = np.clip(X[m_va] @ W + b0, -RESIDUAL_CLIP, RESIDUAL_CLIP)
            f_mae.append(float(np.mean(np.abs(y[m_va] - pred))))
        cv = float(np.mean(f_mae))
        if cv < best_cv:
            best_cv = cv
            best_alpha = alpha

    W_full, b_full = fit_ridge_std(X, y, best_alpha, sw)
    x_mean = np.mean(X, axis=0)
    cov = np.cov(X, rowvar=False) + 1e-2 * np.eye(X.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    model_dict = {
        "kind": "ridge",
        "clip": RESIDUAL_CLIP,
        "W": W_full.tolist(),
        "b": float(b_full),
        "x_mean": x_mean.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
    }
    pred_sk = np.clip(X[:128] @ W_full + b_full, -RESIDUAL_CLIP, RESIDUAL_CLIP)
    pred_np = predict_linear_or_mlp(X[:128], model_dict, clip_min=-RESIDUAL_CLIP, clip_max=RESIDUAL_CLIP)
    parity = float(np.max(np.abs(pred_sk - pred_np)))
    assert parity < 1e-10, f"Parity check failed: {parity}"

    diff = X - x_mean[None, :]
    d2 = np.sum((diff @ x_inv_cov) * diff, axis=1)

    metrics = {
        "n_samples": int(len(X)),
        "best_alpha": best_alpha,
        "zero_lobo_mae": zero_cv,
        "ridge_lobo_mae": best_cv,
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "numpy_parity_max_diff": parity,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[V4 RES DFL] alpha={best_alpha} | LOBO MAE: {zero_cv:.5f} -> {best_cv:.5f} | "
        f"Maha p50/p95={metrics['maha_d2_p50_p95']} | parity={parity:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
