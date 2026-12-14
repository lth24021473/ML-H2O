"""Train/bundle clean 12h Ridge OAT forecaster + 18-dim Mahalanobis stats for v_4.

Uses strictly `X_train`, `Y_train`, `station_train` from `ml/artifacts/oat_dataset.npz`
(which excludes building_train_7/8 strips and Minneapolis).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml import ARTIFACTS_DIR
from ml.features import OAT_FEATURE_NAMES, predict_linear_or_mlp
from ml.train_oat import fit_ridge_std, physics_oat_baseline


def train_v4_oat(dataset_path: Path, out_model: Path, out_metrics: Path) -> dict:
    d = np.load(dataset_path)
    X_tr = np.asarray(d["X_train"], dtype=np.float64)
    Y_tr = np.asarray(d["Y_train"], dtype=np.float64)
    S_tr = np.asarray(d["station_train"], dtype=np.int32)
    X_ho = np.asarray(d["X_hold"], dtype=np.float64)
    Y_ho = np.asarray(d["Y_hold"], dtype=np.float64)
    X_ood = np.asarray(d["X_ood"], dtype=np.float64)
    Y_ood = np.asarray(d["Y_ood"], dtype=np.float64)
    horizons = d["horizons"].tolist()
    stations = d["stations"].tolist()

    assert "minneapolis" not in [s.lower() for s in stations], f"Leakage: {stations}"
    assert X_tr.shape[1] == len(OAT_FEATURE_NAMES)

    unique_st = np.unique(S_tr)
    best_alpha = 200.0
    best_cv = float("inf")
    for alpha in (1.0, 10.0, 50.0, 200.0, 1000.0, 3000.0):
        errs = []
        for s_val in unique_st:
            m_tr = S_tr != s_val
            m_va = S_tr == s_val
            W, b = fit_ridge_std(X_tr[m_tr], Y_tr[m_tr], alpha)
            pred = X_tr[m_va] @ W.T + b[None, :]
            errs.append(float(np.mean(np.abs(pred - Y_tr[m_va]))))
        cv = float(np.mean(errs))
        if cv < best_cv:
            best_cv = cv
            best_alpha = alpha

    W, b = fit_ridge_std(X_tr, Y_tr, best_alpha)

    # Regularized 18-dim Mahalanobis statistics computed strictly on X_train
    x_mean = np.mean(X_tr, axis=0)
    cov = np.cov(X_tr, rowvar=False) + 1e-2 * np.eye(X_tr.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    model_dict = {
        "kind": "ridge",
        "horizons": horizons,
        "W": W.tolist(),
        "b": b.tolist(),
        "x_mean": x_mean.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
    }

    pred_ho_sk = X_ho @ W.T + b[None, :]
    pred_np = predict_linear_or_mlp(X_ho, model_dict)
    parity = float(np.max(np.abs(pred_ho_sk - pred_np)))
    assert parity < 1e-10, f"Parity check failed: {parity}"

    base_ho = np.mean(np.abs(physics_oat_baseline(X_ho, horizons) - Y_ho), axis=0)
    ml_ho = np.mean(np.abs(pred_np - Y_ho), axis=0)
    base_ood = np.mean(np.abs(physics_oat_baseline(X_ood, horizons) - Y_ood), axis=0)
    ml_ood = np.mean(np.abs(predict_linear_or_mlp(X_ood, model_dict) - Y_ood), axis=0)

    # Check Mahalanobis squared distance percentiles on train vs OOD
    diff_tr = X_tr - x_mean[None, :]
    d2_tr = np.sum((diff_tr @ x_inv_cov) * diff_tr, axis=1)
    diff_ood = X_ood - x_mean[None, :]
    d2_ood = np.sum((diff_ood @ x_inv_cov) * diff_ood, axis=1)

    metrics = {
        "best_alpha": best_alpha,
        "loo_station_cv_mae": best_cv,
        "hold_b7b8_avg_mae": float(ml_ho.mean()),
        "hold_b7b8_base_mae": float(base_ho.mean()),
        "ood_minneapolis_avg_mae": float(ml_ood.mean()),
        "ood_minneapolis_base_mae": float(base_ood.mean()),
        "maha_d2_train_p50_p95": [float(np.percentile(d2_tr, 50)), float(np.percentile(d2_tr, 95))],
        "maha_d2_ood_p50_p95": [float(np.percentile(d2_ood, 50)), float(np.percentile(d2_ood, 95))],
        "numpy_parity_max_diff": parity,
    }
    out_model.parent.mkdir(parents=True, exist_ok=True)
    out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[V4 OAT] Saved {out_model} | alpha={best_alpha} LOO-CV={best_cv:.4f}K | parity={parity:.2e}")
    print(f"  Holdout MAE: {ml_ho.mean():.4f}K vs base {base_ho.mean():.4f}K | OOD MAE: {ml_ood.mean():.4f}K vs base {base_ood.mean():.4f}K")
    print(f"  Maha D^2 train p50/p95={metrics['maha_d2_train_p50_p95']} | OOD p50/p95={metrics['maha_d2_ood_p50_p95']}")
    return model_dict


def main() -> None:
    p = argparse.ArgumentParser(description="Train v_4 12h OAT Ridge + Mahalanobis stats.")
    p.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "oat_dataset.npz")
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v4_oat_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v4_oat_metrics.json")
    args = p.parse_args()
    train_v4_oat(args.dataset, args.out_model, args.out_metrics)


if __name__ == "__main__":
    main()
