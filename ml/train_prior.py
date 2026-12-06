"""Train Day-1 thermal prior correction model (u_ext, c_mass log-multipliers) with LOBO CV."""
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
from ml.features import PRIOR_FEATURE_NAMES, predict_linear_or_mlp

PRIOR_CLIP = 0.35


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


def train_prior_model(dataset_path: Path) -> tuple[dict, dict]:
    """Train Day-1 log-multiplier model [d_log_u_ext, d_log_c_mass] via LOBO CV."""
    d = np.load(dataset_path)
    X, Y, b = d["X"], d["Y"], d["building_id"]

    if X.shape[1] != len(PRIOR_FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(PRIOR_FEATURE_NAMES)} prior features, got {X.shape[1]}"
        )

    buildings = np.unique(b)
    if len(buildings) < 2:
        raise ValueError(
            f"Need >= 2 distinct buildings for Leave-One-Building-Out CV, found {buildings.tolist()}"
        )

    zero_folds = [float(np.mean(np.abs(Y[b == b_val]))) for b_val in buildings]
    zero_cv = float(np.mean(zero_folds))

    best_alpha = 50.0
    best_ridge_cv = float("inf")
    best_folds: list[float] = []
    for alpha in (5.0, 20.0, 100.0, 500.0, 2000.0):
        fold_maes = []
        for b_val in buildings:
            m_tr = b != b_val
            m_va = b == b_val
            W, b0 = fit_ridge_std(X[m_tr], Y[m_tr], alpha)
            pred = np.clip(X[m_va] @ W.T + b0[None, :], -PRIOR_CLIP, PRIOR_CLIP)
            fold_maes.append(float(np.mean(np.abs(Y[m_va] - pred))))
        cv_mae = float(np.mean(fold_maes))
        if cv_mae < best_ridge_cv:
            best_ridge_cv = cv_mae
            best_alpha = alpha
            best_folds = fold_maes

    print("=== MODEL 4: DAY-1 THERMAL PRIOR MULTIPLIER (LOBO CV) ===")
    print(f"  Buildings ({len(buildings)}): {buildings.tolist()}")
    print(f"  Zero Baseline          : LOBO_MAE={zero_cv:.5f}")
    print(f"  Ridge (alpha={best_alpha})  : LOBO_MAE={best_ridge_cv:.5f}")

    parity_diff = 0.0
    if best_ridge_cv < zero_cv - 5e-3:
        W, b0 = fit_ridge_std(X, Y, best_alpha)
        model_dict: dict = {
            "kind": "ridge",
            "clip": PRIOR_CLIP,
            "W": W.tolist(),
            "b": b0.tolist(),
        }
        pred_sk = np.clip(X[:128] @ W.T + b0[None, :], -PRIOR_CLIP, PRIOR_CLIP)
        pred_np = predict_linear_or_mlp(
            X[:128], model_dict, clip_min=-PRIOR_CLIP, clip_max=PRIOR_CLIP
        )
        parity_diff = float(np.max(np.abs(pred_sk - pred_np)))
        assert parity_diff < 1e-10, f"Pure-NumPy parity check failed: diff={parity_diff}"
    else:
        model_dict = {"kind": "none", "out_dim": 2, "clip": PRIOR_CLIP}

    metrics = {
        "selected_kind": model_dict["kind"],
        "buildings": buildings.tolist(),
        "lobo_cv_mae": {"zero": zero_cv, "ridge": best_ridge_cv},
        "best_ridge_alpha": best_alpha,
        "per_building_mae": {
            str(int(b_val)): {"zero": zero_folds[i], "ridge": best_folds[i]}
            for i, b_val in enumerate(buildings)
        },
        "numpy_parity_max_diff": parity_diff,
    }
    return model_dict, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Day-1 thermal prior multiplier model.")
    parser.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "prior_dataset.npz")
    parser.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "prior_model.json")
    parser.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "prior_metrics.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dict, metrics = train_prior_model(args.dataset)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model   -> {args.out_model} (kind={model_dict['kind']})")
    print(f"Saved metrics -> {args.out_metrics}")


if __name__ == "__main__":
    main()
