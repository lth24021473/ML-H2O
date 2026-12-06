"""Train regime-balanced per-zone thermal residual model with Leave-One-Building-Out CV."""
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
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from ml import ARTIFACTS_DIR
from ml.features import RESIDUAL_FEATURE_NAMES, predict_linear_or_mlp

RESIDUAL_CLIP = 0.35


def _regime_sample_weights(X: np.ndarray) -> np.ndarray:
    """Balance heating (ta - oat > 10K), cooling (ta - oat < -3K), and mild regimes equally."""
    d_oat_k = X[:, 2] * 20.0
    reg = np.where(d_oat_k > 10.0, 0, np.where(d_oat_k < -3.0, 1, 2))
    counts = np.bincount(reg, minlength=3).astype(np.float64)
    inv_freq = np.where(counts > 0.0, len(X) / (3.0 * np.maximum(counts, 1.0)), 1.0)
    return inv_freq[reg]


def fit_ridge_std(
    X: np.ndarray, y: np.ndarray, alpha: float, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Fit standardized Ridge (with optional sample weights) and fold scaler into (W, b)."""
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mean) / std
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, y, sample_weight=sample_weight)
    W = np.asarray(reg.coef_, dtype=np.float64) / std
    b = float(np.asarray(reg.intercept_, dtype=np.float64) - np.dot(mean, W))
    return W, b


def train_residual_model(dataset_path: Path) -> tuple[dict, dict]:
    """Evaluate zero-residual, Ridge, and compact MLP across Leave-One-Building-Out folds."""
    d = np.load(dataset_path)
    X, y, b = d["X"], d["y"], d["building_id"]

    if X.shape[1] != len(RESIDUAL_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(RESIDUAL_FEATURE_NAMES)} residual features, got {X.shape[1]}"
        )

    buildings = np.unique(b)
    if len(buildings) < 2:
        raise ValueError(
            f"Need at least 2 distinct buildings for Leave-One-Building-Out CV, found {buildings.tolist()}"
        )

    sw_all = _regime_sample_weights(X)
    non_cold_all = (X[:, 2] * 20.0) <= 10.0

    def _non_cold_mae(pred_vec: np.ndarray, mask: np.ndarray) -> float:
        m = mask & non_cold_all
        if not np.any(m):
            return float(np.mean(np.abs(y[mask] - pred_vec)))
        return float(np.mean(np.abs(y[m] - pred_vec[m[mask]])))

    zero_folds = [float(np.mean(np.abs(y[b == b_val]))) for b_val in buildings]
    zero_cv = float(np.mean(zero_folds))
    zero_noncold_folds = [
        float(np.mean(np.abs(y[(b == b_val) & non_cold_all])))
        for b_val in buildings
        if np.any((b == b_val) & non_cold_all)
    ]
    zero_noncold_cv = float(np.mean(zero_noncold_folds)) if zero_noncold_folds else zero_cv

    ridge_alphas = (50.0, 200.0, 1000.0, 5000.0, 10000.0, 25000.0)
    best_alpha = 5000.0
    best_ridge_cv = float("inf")
    best_ridge_nc = float("inf")
    best_ridge_folds: list[float] = []
    for alpha in ridge_alphas:
        fold_maes, fold_nc = [], []
        for b_val in buildings:
            m_tr = b != b_val
            m_va = b == b_val
            W, b0 = fit_ridge_std(X[m_tr], y[m_tr], alpha, sample_weight=sw_all[m_tr])
            pred = np.clip(X[m_va] @ W + b0, -RESIDUAL_CLIP, RESIDUAL_CLIP)
            fold_maes.append(float(np.mean(np.abs(y[m_va] - pred))))
            if np.any(m_va & non_cold_all):
                fold_nc.append(_non_cold_mae(pred, m_va))
        cv_mae = float(np.mean(fold_maes))
        nc_mae = float(np.mean(fold_nc)) if fold_nc else cv_mae
        if cv_mae < best_ridge_cv:
            best_ridge_cv = cv_mae
            best_ridge_nc = nc_mae
            best_alpha = alpha
            best_ridge_folds = fold_maes

    mlp_alphas = (1.0, 5.0, 15.0)
    best_mlp_alpha = 5.0
    best_mlp_cv = float("inf")
    best_mlp_nc = float("inf")
    best_mlp_folds: list[float] = []
    for a_m in mlp_alphas:
        fold_maes, fold_nc = [], []
        for b_val in buildings:
            m_tr = b != b_val
            m_va = b == b_val
            # Resample balanced indices for MLP (MLPRegressor has no sample_weight)
            rng = np.random.default_rng(42 + int(b_val))
            idx_tr = np.where(m_tr)[0]
            probs = sw_all[idx_tr] / sw_all[idx_tr].sum()
            idx_bal = rng.choice(idx_tr, size=len(idx_tr), replace=True, p=probs)
            sc = StandardScaler().fit(X[idx_bal])
            mlp = MLPRegressor(
                hidden_layer_sizes=(12,),
                activation="tanh",
                alpha=a_m,
                max_iter=100,
                early_stopping=True,
                random_state=42,
                tol=1e-4,
            )
            mlp.fit(sc.transform(X[idx_bal]), y[idx_bal])
            pred = np.clip(
                mlp.predict(sc.transform(X[m_va])), -RESIDUAL_CLIP, RESIDUAL_CLIP
            )
            fold_maes.append(float(np.mean(np.abs(y[m_va] - pred))))
            if np.any(m_va & non_cold_all):
                fold_nc.append(_non_cold_mae(pred, m_va))
        cv_mae = float(np.mean(fold_maes))
        nc_mae = float(np.mean(fold_nc)) if fold_nc else cv_mae
        if cv_mae < best_mlp_cv:
            best_mlp_cv = cv_mae
            best_mlp_nc = nc_mae
            best_mlp_alpha = a_m
            best_mlp_folds = fold_maes

    print("=== MODEL 2: BALANCED PER-ZONE THERMAL RESIDUAL (LOBO CV) ===")
    print(f"  Buildings ({len(buildings)}): {buildings.tolist()}")
    print(f"  Zero-Residual Baseline : LOBO_MAE={zero_cv:.5f}K | non_cold={zero_noncold_cv:.5f}K")
    print(f"  Ridge (alpha={best_alpha})  : LOBO_MAE={best_ridge_cv:.5f}K | non_cold={best_ridge_nc:.5f}K")
    print(f"  MLP(12, alpha={best_mlp_alpha})   : LOBO_MAE={best_mlp_cv:.5f}K | non_cold={best_mlp_nc:.5f}K")

    parity_diff = 0.0
    mlp_ok = (best_mlp_cv < min(zero_cv, best_ridge_cv) - 5e-4) and (best_mlp_nc < zero_noncold_cv)
    ridge_ok = (best_ridge_cv < zero_cv - 2e-4) and (best_ridge_nc < zero_noncold_cv)

    if mlp_ok:
        rng = np.random.default_rng(42)
        probs = sw_all / sw_all.sum()
        idx_bal = rng.choice(len(X), size=len(X), replace=True, p=probs)
        sc_f = StandardScaler().fit(X[idx_bal])
        mlp_f = MLPRegressor(
            hidden_layer_sizes=(12,),
            activation="tanh",
            alpha=best_mlp_alpha,
            max_iter=120,
            early_stopping=True,
            random_state=42,
            tol=1e-4,
        )
        mlp_f.fit(sc_f.transform(X[idx_bal]), y[idx_bal])
        model_dict: dict = {
            "kind": "mlp",
            "clip": RESIDUAL_CLIP,
            "x_mean": sc_f.mean_.tolist(),
            "x_scale": sc_f.scale_.tolist(),
            "W1": mlp_f.coefs_[0].tolist(),
            "b1": mlp_f.intercepts_[0].tolist(),
            "W2": mlp_f.coefs_[1].ravel().tolist(),
            "b2": float(mlp_f.intercepts_[1][0]),
        }
        pred_sk = np.clip(mlp_f.predict(sc_f.transform(X[:256])), -RESIDUAL_CLIP, RESIDUAL_CLIP)
        pred_np = predict_linear_or_mlp(
            X[:256], model_dict, clip_min=-RESIDUAL_CLIP, clip_max=RESIDUAL_CLIP
        )
        parity_diff = float(np.max(np.abs(pred_sk - pred_np)))
        assert parity_diff < 1e-10, f"Pure-NumPy parity check failed: diff={parity_diff}"
    elif ridge_ok:
        W, b0 = fit_ridge_std(X, y, best_alpha, sample_weight=sw_all)
        model_dict = {
            "kind": "ridge",
            "clip": RESIDUAL_CLIP,
            "W": W.tolist(),
            "b": float(b0),
        }
        pred_sk = np.clip(X[:256] @ W + b0, -RESIDUAL_CLIP, RESIDUAL_CLIP)
        pred_np = predict_linear_or_mlp(
            X[:256], model_dict, clip_min=-RESIDUAL_CLIP, clip_max=RESIDUAL_CLIP
        )
        parity_diff = float(np.max(np.abs(pred_sk - pred_np)))
        assert parity_diff < 1e-10, f"Pure-NumPy parity check failed: diff={parity_diff}"
    else:
        model_dict = {"kind": "none", "out_dim": 1, "clip": RESIDUAL_CLIP}

    metrics = {
        "selected_kind": model_dict["kind"],
        "buildings": buildings.tolist(),
        "lobo_cv_mae": {
            "zero": zero_cv,
            "ridge": best_ridge_cv,
            "mlp": best_mlp_cv,
        },
        "non_cold_cv_mae": {
            "zero": zero_noncold_cv,
            "ridge": best_ridge_nc,
            "mlp": best_mlp_nc,
        },
        "best_ridge_alpha": best_alpha,
        "best_mlp_alpha": best_mlp_alpha,
        "per_building_mae": {
            str(int(b_val)): {
                "zero": zero_folds[i],
                "ridge": best_ridge_folds[i],
                "mlp": best_mlp_folds[i],
            }
            for i, b_val in enumerate(buildings)
        },
        "numpy_parity_max_diff": parity_diff,
    }
    return model_dict, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train balanced per-zone thermal residual model.")
    parser.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "residual_dataset.npz")
    parser.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "residual_model.json")
    parser.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "residual_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dict, metrics = train_residual_model(args.dataset)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model   -> {args.out_model} (kind={model_dict['kind']})")
    print(f"Saved metrics -> {args.out_metrics}")


if __name__ == "__main__":
    main()
