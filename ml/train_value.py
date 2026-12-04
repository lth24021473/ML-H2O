"""Train per-AHU terminal value function V_theta(s) with Leave-One-Building-Out CV."""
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
from ml.features import VALUE_FEATURE_NAMES, predict_linear_or_mlp


def fit_ridge_std(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Fit standardized Ridge and fold scaler back into raw linear weights (W, b)."""
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mean) / std
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, y)
    W = np.asarray(reg.coef_, dtype=np.float64) / std
    b = float(np.asarray(reg.intercept_, dtype=np.float64) - np.dot(mean, W))
    return W, b


def train_value_model(dataset_path: Path) -> tuple[dict, dict]:
    """Evaluate constant-mean, Ridge, and compact MLP across Leave-One-Building-Out folds."""
    d = np.load(dataset_path)
    X, y, b = d["X"], d["y"], d["building_id"]

    if X.shape[1] != len(VALUE_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(VALUE_FEATURE_NAMES)} value features, got {X.shape[1]}"
        )

    buildings = np.unique(b)
    if len(buildings) < 2:
        raise ValueError(
            f"Need at least 2 distinct buildings for Leave-One-Building-Out CV, found {buildings.tolist()}"
        )

    const_folds = [
        float(np.mean(np.abs(y[b == b_val] - float(np.mean(y[b != b_val])))))
        for b_val in buildings
    ]
    const_cv = float(np.mean(const_folds))

    ridge_alphas = (50.0, 200.0, 500.0, 2000.0)
    best_alpha = 500.0
    best_ridge_cv = float("inf")
    best_ridge_folds: list[float] = []
    for alpha in ridge_alphas:
        fold_maes = []
        for b_val in buildings:
            m_tr = b != b_val
            m_va = b == b_val
            W, b0 = fit_ridge_std(X[m_tr], y[m_tr], alpha)
            pred = np.maximum(0.0, X[m_va] @ W + b0)
            fold_maes.append(float(np.mean(np.abs(y[m_va] - pred))))
        cv_mae = float(np.mean(fold_maes))
        if cv_mae < best_ridge_cv:
            best_ridge_cv = cv_mae
            best_alpha = alpha
            best_ridge_folds = fold_maes

    mlp_alphas = (0.5, 2.0, 5.0)
    best_mlp_alpha = 1.0
    best_mlp_cv = float("inf")
    best_mlp_folds: list[float] = []
    for a_m in mlp_alphas:
        fold_maes = []
        for b_val in buildings:
            m_tr = b != b_val
            m_va = b == b_val
            sc = StandardScaler().fit(X[m_tr])
            mlp = MLPRegressor(
                hidden_layer_sizes=(16,),
                activation="tanh",
                alpha=a_m,
                max_iter=150,
                early_stopping=True,
                random_state=42,
                tol=1e-4,
            )
            mlp.fit(sc.transform(X[m_tr]), y[m_tr])
            pred = np.maximum(0.0, mlp.predict(sc.transform(X[m_va])))
            fold_maes.append(float(np.mean(np.abs(y[m_va] - pred))))
        cv_mae = float(np.mean(fold_maes))
        if cv_mae < best_mlp_cv:
            best_mlp_cv = cv_mae
            best_mlp_alpha = a_m
            best_mlp_folds = fold_maes

    W_f, b_f = fit_ridge_std(X, y, best_alpha)
    print("=== MODEL 3: PER-AHU TERMINAL VALUE FUNCTION V_theta (LOBO CV) ===")
    print(f"  Buildings: {buildings.tolist()}")
    print(
        f"  Const Mean MAE={const_cv:.4f} | Ridge(alpha={best_alpha}) MAE={best_ridge_cv:.4f} | "
        f"MLP(16,alpha={best_mlp_alpha}) MAE={best_mlp_cv:.4f}"
    )
    print(
        f"  Ridge sensitivities: dV/dTa_norm={W_f[0]:+.4f}, "
        f"dV/dTm_norm={W_f[3]:+.4f}, dV/dTe_norm={W_f[4]:+.4f}"
    )

    if best_mlp_cv < best_ridge_cv - 0.02:
        sc_f = StandardScaler().fit(X)
        mlp_f = MLPRegressor(
            hidden_layer_sizes=(16,),
            activation="tanh",
            alpha=best_mlp_alpha,
            max_iter=150,
            early_stopping=True,
            random_state=42,
            tol=1e-4,
        )
        mlp_f.fit(sc_f.transform(X), y)
        model_dict: dict = {
            "kind": "mlp",
            "clip_min": 0.0,
            "x_mean": sc_f.mean_.tolist(),
            "x_scale": sc_f.scale_.tolist(),
            "W1": mlp_f.coefs_[0].tolist(),
            "b1": mlp_f.intercepts_[0].tolist(),
            "W2": mlp_f.coefs_[1].ravel().tolist(),
            "b2": float(mlp_f.intercepts_[1][0]),
        }
        pred_sk = np.maximum(0.0, mlp_f.predict(sc_f.transform(X[:256])))
    else:
        model_dict = {
            "kind": "ridge",
            "clip_min": 0.0,
            "W": W_f.tolist(),
            "b": float(b_f),
        }
        pred_sk = np.maximum(0.0, X[:256] @ W_f + b_f)

    pred_np = predict_linear_or_mlp(X[:256], model_dict, clip_min=0.0)
    parity_diff = float(np.max(np.abs(pred_sk - pred_np)))
    assert parity_diff < 1e-10, f"Pure-NumPy parity check failed: diff={parity_diff}"

    metrics = {
        "selected_kind": model_dict["kind"],
        "buildings": buildings.tolist(),
        "lobo_cv_mae": {
            "const_mean": const_cv,
            "ridge": best_ridge_cv,
            "mlp": best_mlp_cv,
        },
        "best_ridge_alpha": best_alpha,
        "best_mlp_alpha": best_mlp_alpha,
        "ridge_sensitivities": {
            "dV_dTa_norm": float(W_f[0]),
            "dV_dTm_norm": float(W_f[3]),
            "dV_dTe_norm": float(W_f[4]),
        },
        "per_building_mae": {
            str(int(b_val)): {
                "const_mean": const_folds[i],
                "ridge": best_ridge_folds[i],
                "mlp": best_mlp_folds[i],
            }
            for i, b_val in enumerate(buildings)
        },
        "numpy_parity_max_diff": parity_diff,
    }
    return model_dict, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train per-AHU terminal value model.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ARTIFACTS_DIR / "value_dataset.npz",
        help="Input value dataset (.npz)",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=ARTIFACTS_DIR / "value_model.json",
        help="Output model JSON path",
    )
    parser.add_argument(
        "--out-metrics",
        type=Path,
        default=ARTIFACTS_DIR / "value_metrics.json",
        help="Output metrics JSON path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dict, metrics = train_value_model(args.dataset)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model   -> {args.out_model} (kind={model_dict['kind']})")
    print(f"Saved metrics -> {args.out_metrics}")


if __name__ == "__main__":
    main()
