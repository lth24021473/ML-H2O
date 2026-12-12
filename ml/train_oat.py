"""Train causal multi-horizon OAT forecaster with Leave-One-Station-Out CV & OOD check."""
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
from ml.features import OAT_FEATURE_NAMES, predict_linear_or_mlp


def fit_ridge_std(
    X: np.ndarray, y: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fit standardized Ridge and fold scaler back into raw linear weights (W, b)."""
    mean = X.mean(axis=0)
    std = np.maximum(X.std(axis=0), 1e-6)
    Xs = (X - mean) / std
    reg = Ridge(alpha=alpha, fit_intercept=True)
    reg.fit(Xs, y)
    coef = np.asarray(reg.coef_, dtype=np.float64)
    inter = np.asarray(reg.intercept_, dtype=np.float64)
    if coef.ndim == 1:
        W = coef / std
        b = np.array(float(inter - np.dot(mean, W)), dtype=np.float64)
    else:
        W = coef / std[None, :]
        b = inter - (W @ mean)
    return W, b


def physics_oat_baseline(X: np.ndarray, horizons: list[int]) -> np.ndarray:
    """Exact physics/diurnal heuristic baseline from TransferPolicy._forecast_oat_seq."""
    d15 = X[:, 0:1]
    slope = np.clip(d15 / 3.0, -3.0, 3.0)
    hs = np.asarray(horizons, dtype=np.float64)[None, :]
    trend = slope * (1.0 - 0.85 ** hs) / (1.0 - 0.85) * 0.55
    y_deltas = X[:, 6 : 6 + len(horizons)]
    return 0.35 * trend + 0.65 * y_deltas


def train_oat_model(dataset_path: Path) -> tuple[dict, dict]:
    """Train Ridge vs compact MLP using Leave-One-Station-Out CV."""
    d = np.load(dataset_path)
    X_tr, Y_tr, S_tr = d["X_train"], d["Y_train"], d["station_train"]
    X_ho, Y_ho = d["X_hold"], d["Y_hold"]
    X_ood, Y_ood = d["X_ood"], d["Y_ood"]
    horizons = d["horizons"].tolist()

    if X_tr.shape[1] != len(OAT_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(OAT_FEATURE_NAMES)} OAT features, got {X_tr.shape[1]}"
        )

    base_ho_mae = np.mean(np.abs(physics_oat_baseline(X_ho, horizons) - Y_ho), axis=0)
    base_ood_mae = np.mean(np.abs(physics_oat_baseline(X_ood, horizons) - Y_ood), axis=0)

    best_alpha = 100.0
    best_ridge_cv = float("inf")
    unique_stations = np.unique(S_tr)
    if len(unique_stations) < 2:
        raise ValueError("Need >= 2 stations in training set for Leave-One-Station-Out CV.")

    for alpha in (1.0, 10.0, 50.0, 200.0, 1000.0, 3000.0):
        errs = []
        for s_val in unique_stations:
            m_tr = S_tr != s_val
            m_va = S_tr == s_val
            W, b = fit_ridge_std(X_tr[m_tr], Y_tr[m_tr], alpha)
            pred = X_tr[m_va] @ W.T + b[None, :]
            errs.append(float(np.mean(np.abs(pred - Y_tr[m_va]))))
        cv_mae = float(np.mean(errs))
        if cv_mae < best_ridge_cv:
            best_ridge_cv = cv_mae
            best_alpha = alpha

    errs_mlp = []
    for s_val in unique_stations:
        m_tr = S_tr != s_val
        m_va = S_tr == s_val
        sc = StandardScaler().fit(X_tr[m_tr])
        mlp = MLPRegressor(
            hidden_layer_sizes=(16,),
            activation="tanh",
            alpha=0.5,
            max_iter=80,
            early_stopping=True,
            random_state=42,
            tol=1e-4,
        )
        mlp.fit(sc.transform(X_tr[m_tr]), Y_tr[m_tr])
        pred = mlp.predict(sc.transform(X_tr[m_va]))
        errs_mlp.append(float(np.mean(np.abs(pred - Y_tr[m_va]))))
    mlp_cv = float(np.mean(errs_mlp))

    print("=== MODEL 1: CAUSAL MULTI-HORIZON OAT FORECASTER ===")
    print(
        f"LOO-Station CV MAE: Ridge(alpha={best_alpha})={best_ridge_cv:.4f}K | "
        f"MLP(16,tanh)={mlp_cv:.4f}K"
    )

    if mlp_cv < best_ridge_cv - 0.01:
        sc_full = StandardScaler().fit(X_tr)
        mlp_full = MLPRegressor(
            hidden_layer_sizes=(16,),
            activation="tanh",
            alpha=0.5,
            max_iter=120,
            early_stopping=True,
            random_state=42,
            tol=1e-4,
        )
        mlp_full.fit(sc_full.transform(X_tr), Y_tr)
        pred_ho_sk = mlp_full.predict(sc_full.transform(X_ho))
        pred_ood_sk = mlp_full.predict(sc_full.transform(X_ood))
        model_dict = {
            "kind": "mlp",
            "horizons": horizons,
            "x_mean": sc_full.mean_.tolist(),
            "x_scale": sc_full.scale_.tolist(),
            "W1": mlp_full.coefs_[0].tolist(),
            "b1": mlp_full.intercepts_[0].tolist(),
            "W2": mlp_full.coefs_[1].tolist(),
            "b2": mlp_full.intercepts_[1].tolist(),
        }
    else:
        W, b = fit_ridge_std(X_tr, Y_tr, best_alpha)
        pred_ho_sk = X_ho @ W.T + b[None, :]
        pred_ood_sk = X_ood @ W.T + b[None, :]
        model_dict = {
            "kind": "ridge",
            "horizons": horizons,
            "W": W.tolist(),
            "b": b.tolist(),
        }

    pred_ho_np = predict_linear_or_mlp(X_ho, model_dict)
    pred_ood_np = predict_linear_or_mlp(X_ood, model_dict)
    parity_diff = max(
        float(np.max(np.abs(pred_ho_sk - pred_ho_np))),
        float(np.max(np.abs(pred_ood_sk - pred_ood_np))),
    )
    assert parity_diff < 1e-10, f"Pure-NumPy parity check failed: diff={parity_diff}"

    ho_mae = np.mean(np.abs(pred_ho_np - Y_ho), axis=0)
    ood_mae = np.mean(np.abs(pred_ood_np - Y_ood), axis=0)
    print("Horizons (steps @5m):", horizons)
    print("  b7/b8 Hold  Heuristic MAE:", np.round(base_ho_mae, 3))
    print(
        "  b7/b8 Hold  ML Model  MAE:",
        np.round(ho_mae, 3),
        f"(avg {ho_mae.mean():.3f} vs base {base_ho_mae.mean():.3f})",
    )
    print("  Minneap OOD Heuristic MAE:", np.round(base_ood_mae, 3))
    print(
        "  Minneap OOD ML Model  MAE:",
        np.round(ood_mae, 3),
        f"(avg {ood_mae.mean():.3f} vs base {base_ood_mae.mean():.3f})",
    )

    metrics = {
        "selected_kind": model_dict["kind"],
        "best_ridge_alpha": best_alpha,
        "loo_station_cv_mae": {"ridge": best_ridge_cv, "mlp": mlp_cv},
        "horizons": horizons,
        "holdout_b7_b8": {
            "baseline_mae_per_h": base_ho_mae.tolist(),
            "model_mae_per_h": ho_mae.tolist(),
            "baseline_avg_mae": float(base_ho_mae.mean()),
            "model_avg_mae": float(ho_mae.mean()),
        },
        "ood_minneapolis": {
            "baseline_mae_per_h": base_ood_mae.tolist(),
            "model_mae_per_h": ood_mae.tolist(),
            "baseline_avg_mae": float(base_ood_mae.mean()),
            "model_avg_mae": float(ood_mae.mean()),
        },
        "numpy_parity_max_diff": parity_diff,
    }
    return model_dict, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-horizon OAT forecaster.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ARTIFACTS_DIR / "oat_dataset.npz",
        help="Input OAT dataset (.npz)",
    )
    parser.add_argument(
        "--out-model",
        type=Path,
        default=ARTIFACTS_DIR / "oat_model.json",
        help="Output model JSON path",
    )
    parser.add_argument(
        "--out-metrics",
        type=Path,
        default=ARTIFACTS_DIR / "oat_metrics.json",
        help="Output metrics JSON path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dict, metrics = train_oat_model(args.dataset)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model   -> {args.out_model}")
    print(f"Saved metrics -> {args.out_metrics}")


if __name__ == "__main__":
    main()
