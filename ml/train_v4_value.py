"""Train 5-seed Ensemble Deconfounded 3R3C Terminal Value V_theta(s) for v_4.

Uses pure-NumPy AdamW MLP [18, 24, 12, 1], OOD-safe feature scaling (std < 0.05 -> 1.0),
Mahalanobis OOD stats (x_mean, x_inv_cov), 4-fold LOBO-CV on {b1, b2, b4, b5},
epistemic uncertainty correlation, and physical dV/dTm sanity check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml import ARTIFACTS_DIR
from ml.features import VALUE_FEATURE_NAMES
from ml.train_paper_rl import NumpyCriticMLP


def fit_member(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    x_mean: np.ndarray,
    x_scale: np.ndarray,
    seed: int,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 5e-4,
) -> NumpyCriticMLP:
    rng = np.random.default_rng(seed)
    Xn = (X_tr - x_mean[None, :]) / x_scale[None, :]
    net = NumpyCriticMLP(seed=seed, layer_dims=[X_tr.shape[1], 24, 12, 1])
    n = len(Xn)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            # Symmetric MSE (tau=0.5) on deconfounded value residuals
            _, gw, gb = net.backward_expectile(Xn[idx], y_tr[idx], tau=0.5)
            net.step_adamw(gw, gb, lr=lr, weight_decay=weight_decay)
    return net


def main() -> None:
    p = argparse.ArgumentParser(description="Train 5-seed Ensemble Deconfounded Terminal Value for v_4.")
    p.add_argument("--dataset", type=Path, default=ARTIFACTS_DIR / "v4_value_dataset.npz")
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v4_value_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v4_value_metrics.json")
    p.add_argument("--epochs", type=int, default=45)
    args = p.parse_args()

    d = np.load(args.dataset)
    X = np.asarray(d["X"], dtype=np.float64)
    y_raw = np.asarray(d["y"], dtype=np.float64)
    b = np.asarray(d["building_id"], dtype=np.int32)
    sc_idx = np.asarray(d["sc_idx"], dtype=np.int32)
    is_base = np.asarray(d["is_base"], dtype=np.int32)

    assert X.shape[1] == len(VALUE_FEATURE_NAMES)
    buildings = np.unique(b)
    assert set(buildings.tolist()) == {1, 2, 4, 5}, f"Unexpected building IDs: {buildings.tolist()}"

    # Deconfound: subtract scenario baseline mean cost-to-go so V learns relative within-scenario advantage
    y_deconf = y_raw.copy()
    sc_means: dict[int, float] = {}
    for s_i in np.unique(sc_idx):
        m_b = (sc_idx == s_i) & (is_base == 1)
        m_all = sc_idx == s_i
        mu_s = float(np.mean(y_raw[m_b])) if np.any(m_b) else float(np.mean(y_raw[m_all]))
        sc_means[int(s_i)] = mu_s
        y_deconf[m_all] -= mu_s

    seeds = [101, 202, 303, 404, 505]
    fold_metrics = []
    epistemic_corrs = []
    t0 = time.perf_counter()

    for bv in buildings:
        m_tr = b != bv
        m_va = b == bv
        xm = np.mean(X[m_tr], axis=0)
        raw_std = np.std(X[m_tr], axis=0)
        xs = np.where(raw_std < 0.05, 1.0, raw_std)  # OOD-safe scaling

        preds_va = []
        for sd in seeds:
            net = fit_member(X[m_tr], y_deconf[m_tr], xm, xs, seed=sd + int(bv), epochs=args.epochs)
            Xn_va = (X[m_va] - xm[None, :]) / xs[None, :]
            preds_va.append(net.forward(Xn_va))
        stack_va = np.stack(preds_va, axis=0)
        mean_va = np.mean(stack_va, axis=0)
        std_va = np.std(stack_va, axis=0)
        abs_err = np.abs(y_deconf[m_va] - mean_va)
        zero_mae = float(np.mean(np.abs(y_deconf[m_va])))
        ens_mae = float(np.mean(abs_err))
        corr = float(np.corrcoef(std_va, abs_err)[0, 1]) if np.std(std_va) > 1e-12 else 0.0
        epistemic_corrs.append(corr)
        fold_metrics.append({
            "building": int(bv),
            "zero_mae": zero_mae,
            "ens_mae": ens_mae,
            "epistemic_corr": corr,
        })
        print(f"  [LOBO b={bv}] zero_MAE={zero_mae:.4f} -> ens_MAE={ens_mae:.4f} | ep_corr={corr:+.3f}", flush=True)

    # Full fit on {b1, b2, b4, b5}
    x_mean = np.mean(X, axis=0)
    raw_std_full = np.std(X, axis=0)
    x_scale = np.where(raw_std_full < 0.05, 1.0, raw_std_full)
    cov = np.cov(X, rowvar=False) + 1e-2 * np.eye(X.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    members = []
    for sd in seeds:
        net = fit_member(X, y_deconf, x_mean, x_scale, seed=sd, epochs=args.epochs)
        members.append({
            "weights": [w.tolist() for w in net.weights],
            "biases": [b_v.tolist() for b_v in net.biases],
        })

    # Finite-diff physical sign check: dV/dTm (feature index 3: mean_tm_minus_clo_div5)
    # In cold heating regime (oat < clo, feature 5 < -0.5), warmer mass -> LOWER future cost => dV/dTm < 0.
    Xn_all = (X - x_mean[None, :]) / x_scale[None, :]
    cold_mask = X[:, 5] < -0.5
    hot_mask = X[:, 5] > 0.2
    eps_tm = 0.05
    X_tm_p = Xn_all.copy()
    X_tm_p[:, 3] += eps_tm / x_scale[3]

    def _ens_fwd(Xn_arr: np.ndarray) -> np.ndarray:
        ps = []
        for mem in members:
            h = Xn_arr
            ws = [np.asarray(w) for w in mem["weights"]]
            bs = [np.asarray(bv) for bv in mem["biases"]]
            for i in range(len(ws) - 1):
                h = np.tanh(h @ ws[i] + bs[i][None, :])
            ps.append((h @ ws[-1] + bs[-1][None, :])[:, 0])
        return np.mean(np.stack(ps, axis=0), axis=0)

    dv_dtm = (_ens_fwd(X_tm_p) - _ens_fwd(Xn_all)) / eps_tm
    dv_dtm_cold = float(np.mean(dv_dtm[cold_mask])) if np.any(cold_mask) else 0.0
    dv_dtm_hot = float(np.mean(dv_dtm[hot_mask])) if np.any(hot_mask) else 0.0

    diff = X - x_mean[None, :]
    d2 = np.sum((diff @ x_inv_cov) * diff, axis=1)

    model_dict = {
        "kind": "ensemble_mlp",
        "out_dim": 1,
        "x_mean": x_mean.tolist(),
        "x_scale": x_scale.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
        "members": members,
    }
    metrics = {
        "n_samples": int(len(X)),
        "lobo_zero_mae": float(np.mean([f["zero_mae"] for f in fold_metrics])),
        "lobo_ens_mae": float(np.mean([f["ens_mae"] for f in fold_metrics])),
        "mean_epistemic_corr": float(np.mean(epistemic_corrs)),
        "dv_dtm_cold": dv_dtm_cold,
        "dv_dtm_hot": dv_dtm_hot,
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "folds": fold_metrics,
        "elapsed_sec": time.perf_counter() - t0,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[V4 VALUE] Done in {metrics['elapsed_sec']:.1f}s | LOBO MAE: {metrics['lobo_zero_mae']:.4f} -> "
        f"{metrics['lobo_ens_mae']:.4f} | ep_corr={metrics['mean_epistemic_corr']:+.3f} | "
        f"dV/dTm(cold/hot)={dv_dtm_cold:+.4f}/{dv_dtm_hot:+.4f} | Maha p50/p95={metrics['maha_d2_p50_p95']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
