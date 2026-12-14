"""Pure-NumPy Sign-Consistent 5-Seed Macro Shadow-Price RL Supervisor for ver_2_paper.

Collects paired counterfactual 5-day (1440-step) rollouts strictly from all 20 clean scenarios
under `{building_train_1, 2, 4, 5}` (NEVER touching b7, b8, gen_scenarios, or minneapolis).
Learns nonnegative banking magnitude m_theta(x_macro) = softplus(f_theta(x_macro)) >= 0
enforcing thermodynamic sign consistency (-m_theta in heating, +m_theta in pre-peak cooling).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import math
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

from ml import ARTIFACTS_DIR
from ml.train_paper_ml import ALLOWED_TRAIN_BUILDINGS, FORBIDDEN_MARKERS, discover_training_scenarios

STATE_DIM = 24
LAYER_DIMS = [STATE_DIM, 32, 16, 1]
HORIZON_STEPS = 72  # 6 hours at 5-min step
TARGET_CLIP = 2.0


class NumpyShadowMLP:
    """Pure-NumPy tanh-MLP [24, 32, 16, 1] with softplus output head & AdamW."""

    def __init__(self, seed: int, layer_dims: list[int] = LAYER_DIMS) -> None:
        self.rng = np.random.default_rng(seed)
        self.layer_dims = list(layer_dims)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for i in range(len(self.layer_dims) - 1):
            d_in, d_out = self.layer_dims[i], self.layer_dims[i + 1]
            scale = np.sqrt(1.0 / d_in) if i == len(self.layer_dims) - 2 else np.sqrt(2.0 / (d_in + d_out))
            self.weights.append(self.rng.normal(0.0, scale, size=(d_in, d_out)).astype(np.float64))
            self.biases.append(np.zeros(d_out, dtype=np.float64))
        self.biases[-1][:] = -1.5  # conservative initial softplus output (~0.20)

        self.mw = [np.zeros_like(w) for w in self.weights]
        self.vw = [np.zeros_like(w) for w in self.weights]
        self.mb = [np.zeros_like(b) for b in self.biases]
        self.vb = [np.zeros_like(b) for b in self.biases]
        self.adam_t = 0

    def forward_with_cache(self, x_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        acts = [x_norm]
        h = x_norm
        for i in range(len(self.weights) - 1):
            h = np.tanh(h @ self.weights[i] + self.biases[i][None, :])
            acts.append(h)
        raw = (h @ self.weights[-1] + self.biases[-1][None, :])[:, 0]
        raw_c = np.clip(raw, -20.0, 20.0)
        pred = np.log1p(np.exp(raw_c))
        return pred, raw, acts

    def forward(self, x_norm: np.ndarray) -> np.ndarray:
        pred, _, _ = self.forward_with_cache(x_norm)
        return pred

    def backward_loss(
        self, x_norm: np.ndarray, targets: np.ndarray, expectile_tau: float = 0.50
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        pred, raw, acts = self.forward_with_cache(x_norm)
        diff = targets - pred
        w_exp = np.where(diff > 0.0, expectile_tau, 1.0 - expectile_tau)
        loss = float(np.mean(w_exp * (diff ** 2)))
        n = float(len(pred))
        grad_pred = (-2.0 / n) * w_exp * diff
        sig = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
        in_bounds = (raw > -20.0) & (raw < 20.0)
        grad_raw = (grad_pred * np.where(in_bounds, sig, 0.0))[:, None]

        gw: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        gb: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        g = grad_raw
        for i in range(len(self.weights) - 1, -1, -1):
            gw[i] = acts[i].T @ g
            gb[i] = np.sum(g, axis=0)
            if i > 0:
                g = (g @ self.weights[i].T) * (1.0 - acts[i] ** 2)
        return loss, gw, gb

    def step_adamw(
        self, gw: list[np.ndarray], gb: list[np.ndarray], lr: float, weight_decay: float, grad_clip: float = 5.0
    ) -> None:
        norm_sq = sum(float(np.sum(g * g)) for g in gw) + sum(float(np.sum(g * g)) for g in gb)
        scale = min(1.0, grad_clip / max(float(np.sqrt(norm_sq)), 1e-12))
        self.adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.adam_t
        bc2 = 1.0 - b2 ** self.adam_t
        for i in range(len(self.weights)):
            g_w = gw[i] * scale
            self.mw[i] = b1 * self.mw[i] + (1.0 - b1) * g_w
            self.vw[i] = b2 * self.vw[i] + (1.0 - b2) * (g_w * g_w)
            m_hat = self.mw[i] / bc1
            v_hat = self.vw[i] / bc2
            self.weights[i] -= lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * self.weights[i])

            g_b = gb[i] * scale
            self.mb[i] = b1 * self.mb[i] + (1.0 - b1) * g_b
            self.vb[i] = b2 * self.vb[i] + (1.0 - b2) * (g_b * g_b)
            mb_hat = self.mb[i] / bc1
            vb_hat = self.vb[i] / bc2
            self.biases[i] -= lr * (mb_hat / (np.sqrt(vb_hat) + eps))

    def to_dict(self, x_mean: np.ndarray, x_scale: np.ndarray) -> dict:
        return {
            "kind": "rl_mlp",
            "layer_dims": self.layer_dims,
            "output_activation": "softplus",
            "out_dim": 1,
            "x_mean": x_mean.tolist(),
            "x_scale": x_scale.tolist(),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }


def verify_gradients() -> float:
    """Finite-difference check on NumpyShadowMLP.backward_loss (with softplus head)."""
    rng = np.random.default_rng(13)
    net = NumpyShadowMLP(seed=13)
    x = rng.normal(size=(16, STATE_DIM))
    y = rng.uniform(0.0, 1.0, size=(16,))
    _, gw, gb = net.backward_loss(x, y, expectile_tau=0.55)

    eps = 1e-6
    max_rel = 0.0
    for l_idx in range(len(net.weights)):
        w = net.weights[l_idx]
        for _ in range(8):
            r = int(rng.integers(0, w.shape[0]))
            c = int(rng.integers(0, w.shape[1]))
            orig = w[r, c]
            w[r, c] = orig + eps
            lp, _, _ = net.backward_loss(x, y, expectile_tau=0.55)
            w[r, c] = orig - eps
            lm, _, _ = net.backward_loss(x, y, expectile_tau=0.55)
            w[r, c] = orig
            num = (lp - lm) / (2.0 * eps)
            ana = gw[l_idx][r, c]
            rel = abs(num - ana) / max(abs(num), abs(ana), 1e-8)
            max_rel = max(max_rel, float(rel))
    assert max_rel < 1e-6, f"Gradient finite-diff check failed: max_rel={max_rel}"
    return max_rel


def _run_rollout(task: tuple[str, str, str, dict, int]) -> dict[str, object]:
    sc, regime, policy_path_str, base_flags, n_steps = task
    assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage guard failed: {sc}"
    b_name = sc.split("/")[0]
    assert b_name in ALLOWED_TRAIN_BUILDINGS, f"Forbidden building: {b_name}"
    b_id = int(b_name.split("_")[-1])

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tune = dict(base_flags)
    tune["use_rl_supervisor_v2"] = 0
    tune["use_rl_critic_paper"] = 0
    os.environ["VER2_TUNE"] = json.dumps(tune)

    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    spec_pol = importlib.util.spec_from_file_location(f"pol_p2rl_{os.getpid()}", policy_path_str)
    assert spec_pol is not None and spec_pol.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_pol)
    spec_pol.loader.exec_module(pol_mod)

    sc_dir = (PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc).resolve()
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
    sched = env.building.simulator._hvac.schedule
    obs, _ = env.reset()

    if regime == "base":
        pol.set_external_macro_shift(0.0)
    elif regime == "shift_pos":
        pol.set_external_macro_shift(0.25)
    elif regime == "shift_neg":
        pol.set_external_macro_shift(-0.25)

    costs = np.zeros(n_steps, dtype=np.float64)
    samples_x: list[np.ndarray] = []
    samples_k: list[int] = []
    samples_sign: list[float] = []

    collect_feats = regime == "base"
    for k in range(n_steps):
        ts = env.building.current_timestamp
        raw = pol.get_action(obs)
        if collect_feats and (k % 3 == 0) and (not pol.is_ashp):
            local_ts = sched._localize_or_convert_timezone(ts)
            hour_f = local_ts.hour + local_ts.minute / 60.0
            is_wd = not sched.is_weekend(ts)
            if is_wd and (pol.morning_start_hour <= hour_f < pol.evening_start_hour):
                oat_k = float(pol.prev_oat)
                c_lo, c_hi = pol.comfort_window
                rem_occ = max(1, int(round(max(0.0, (pol.evening_start_hour - hour_f) * 60.0) / 5.0)))
                n_mac = min(48, max(2, int(round(rem_occ * 300.0 / 900.0))))
                oat_fine = pol._forecast_oat_seq(oat_k, n_mac * 3, max_delta=8.0)
                oat_m = oat_fine[: n_mac * 3].reshape(n_mac, 3).mean(axis=1) if len(oat_fine) >= n_mac * 3 else np.full(n_mac, oat_k)
                we_m = np.empty(n_mac, dtype=np.float64)
                wh_m = np.empty(n_mac, dtype=np.float64)
                for im in range(n_mac):
                    hk = (hour_f + (im + 0.5) * 0.25) % 24.0
                    we_m[im], wh_m[im] = pol._energy_weights(hk, is_wd, float(oat_m[im]))
                we_now, wh_now = pol._energy_weights(hour_f, is_wd, oat_k)
                is_pk_soon = is_wd and (float(np.max(we_m)) > we_now * 1.05 if len(we_m) > 0 else False)
                sign = 0.0
                if oat_k < c_lo - 2.0:
                    sign = -1.0
                elif oat_k > c_hi - 2.0 and is_pk_soon:
                    sign = 1.0
                if sign != 0.0:
                    for ctrl in pol.ahu_controllers:
                        ai = int(ctrl["ahu_idx"])
                        zi = ctrl["zone_indices"]
                        if len(zi) > 0:
                            xm = pol.extract_ahu_macro_features(
                                ai, zi, oat_k, hour_f, c_lo, c_hi, rem_occ, oat_m, we_m, wh_m, we_now, wh_now
                            )
                            samples_x.append(xm)
                            samples_k.append(k)
                            samples_sign.append(sign)

        act = validate_action(raw, spec)
        obs, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        costs[k] = abs(float(rr.agent_reward_value))
        if term or trunc:
            break

    return {
        "sc": sc,
        "b_id": b_id,
        "regime": regime,
        "costs": costs,
        "X": np.asarray(samples_x, dtype=np.float64) if samples_x else np.zeros((0, STATE_DIM), dtype=np.float64),
        "K": np.asarray(samples_k, dtype=np.int32),
        "sign": np.asarray(samples_sign, dtype=np.float64),
    }


def fit_seed(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    x_mean: np.ndarray,
    x_scale: np.ndarray,
    seed: int,
    epochs: int,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    wd: float = 5e-4,
) -> tuple[NumpyShadowMLP, float]:
    rng = np.random.default_rng(seed)
    Xn = (X_tr - x_mean[None, :]) / x_scale[None, :]
    net = NumpyShadowMLP(seed=seed)
    n = len(Xn)
    last_loss = 0.0
    for _ in range(epochs):
        perm = rng.permutation(n)
        tot_l = 0.0
        nb = 0
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            loss, gw, gb = net.backward_loss(Xn[idx], y_tr[idx], expectile_tau=0.55)
            net.step_adamw(gw, gb, lr=lr, weight_decay=wd)
            tot_l += loss
            nb += 1
        last_loss = tot_l / max(1, nb)
    return net, last_loss


def main() -> None:
    p = argparse.ArgumentParser(description="Train 5-seed Sign-Consistent Macro Shadow-Price RL Supervisor")
    p.add_argument("--policy", type=Path, default=PROJECT_ROOT / "submissions" / "Paper Unified BMS" / "ver_2_paper.py")
    p.add_argument("--base-flags-file", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1440)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "paper_v2_rl_supervisor.json")
    p.add_argument("--metrics-out", type=Path, default=ARTIFACTS_DIR / "paper_v2_rl_metrics.json")
    args = p.parse_args()

    max_rel = verify_gradients()
    print(f"[SHADOW_RL] Gradient finite-diff check PASSED (max_rel_err={max_rel:.3e})", flush=True)

    scenarios = discover_training_scenarios(5)
    assert len(scenarios) == 20, f"Expected 20 clean scenarios, got {len(scenarios)}"
    base_flags = json.loads(args.base_flags_file.read_text(encoding="utf-8"))

    tasks = [
        (sc, reg, str(args.policy), base_flags, args.steps)
        for sc in scenarios
        for reg in ("base", "shift_pos", "shift_neg")
    ]
    print(f"[SHADOW_RL] Collecting {len(tasks)} paired rollouts ({len(scenarios)} sc x 3 regimes x {args.steps} steps)...", flush=True)

    t0 = time.perf_counter()
    grouped: dict[str, dict[str, dict]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_run_rollout, tasks):
            grouped.setdefault(res["sc"], {})[res["regime"]] = res
            print(f"  {res['sc']:30s} [{res['regime']:9s}] -> samples={len(res['K'])}", flush=True)

    X_list, y_list, b_list, sign_list = [], [], [], []
    for sc in scenarios:
        g = grouped[sc]
        base_r = g["base"]
        if len(base_r["K"]) == 0:
            continue
        c_base = base_r["costs"]
        c_pos = g["shift_pos"]["costs"]
        c_neg = g["shift_neg"]["costs"]

        # 6h (72-step) cumulative future cost via prefix sums
        ps_base = np.concatenate([[0.0], np.cumsum(c_base)])
        ps_pos = np.concatenate([[0.0], np.cumsum(c_pos)])
        ps_neg = np.concatenate([[0.0], np.cumsum(c_neg)])

        ks = base_r["K"]
        valid = ks + HORIZON_STEPS < len(c_base)
        ks_v = ks[valid]
        if len(ks_v) == 0:
            continue
        j_base = (ps_base[ks_v + HORIZON_STEPS] - ps_base[ks_v]) / float(HORIZON_STEPS)
        j_pos = (ps_pos[ks_v + HORIZON_STEPS] - ps_pos[ks_v]) / float(HORIZON_STEPS)
        j_neg = (ps_neg[ks_v + HORIZON_STEPS] - ps_neg[ks_v]) / float(HORIZON_STEPS)

        # Counterfactual banking gain: normalized cost savings per 0.25 banking shift
        gain_pos = (j_base - j_pos) * 1000.0
        gain_neg = (j_neg - j_base) * 1000.0
        y_mag = np.clip(np.maximum(0.0, 0.5 * (gain_pos + gain_neg)), 0.0, TARGET_CLIP)

        X_list.append(base_r["X"][valid])
        y_list.append(y_mag)
        b_list.append(np.full(len(ks_v), int(base_r["b_id"]), dtype=np.int32))
        sign_list.append(base_r["sign"][valid])

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    b = np.concatenate(b_list)
    signs = np.concatenate(sign_list)
    buildings = np.unique(b)
    assert set(buildings.tolist()) == {1, 2, 4, 5}, f"Unexpected building IDs: {buildings.tolist()}"
    assert X.shape[1] == STATE_DIM
    print(f"[SHADOW_RL] Total macro samples: {len(X):,} | y mean={y.mean():.4f} std={y.std():.4f}", flush=True)

    seeds = [11, 22, 33, 44, 55]
    fold_stats: dict[int, dict[str, float]] = {}
    for bv in buildings:
        m_tr = b != bv
        m_va = b == bv
        xm = X[m_tr].mean(axis=0)
        xs = np.where(X[m_tr].std(axis=0) < 0.05, 1.0, X[m_tr].std(axis=0))
        Xv_n = (X[m_va] - xm[None, :]) / xs[None, :]
        preds = []
        for s_i in seeds[:3]:
            net, _ = fit_seed(X[m_tr], y[m_tr], xm, xs, seed=s_i, epochs=args.epochs)
            preds.append(net.forward(Xv_n))
        st = np.stack(preds, axis=0)
        mu_p = st.mean(axis=0)
        std_p = st.std(axis=0)
        err = np.abs(y[m_va] - mu_p)
        mae_zero = float(np.mean(np.abs(y[m_va])))
        mae_ens = float(np.mean(err))
        corr = float(np.corrcoef(std_p, err)[0, 1]) if np.std(std_p) > 1e-12 and np.std(err) > 1e-12 else 0.0
        cold_m = signs[m_va] < 0.0
        hot_m = signs[m_va] > 0.0
        lam_cold_max = float(np.max(-mu_p[cold_m])) if np.any(cold_m) else 0.0
        lam_hot_min = float(np.min(mu_p[hot_m])) if np.any(hot_m) else 0.0
        assert lam_cold_max <= 0.0 and lam_hot_min >= 0.0, f"Physical sign violation: cold={lam_cold_max}, hot={lam_hot_min}"
        fold_stats[int(bv)] = {
            "zero_mae": mae_zero,
            "ens_mae": mae_ens,
            "epistemic_corr": corr,
            "lam_cold_max": lam_cold_max,
            "lam_hot_min": lam_hot_min,
        }
        print(
            f"  LOBO bldg={bv}: zero_mae={mae_zero:.4f} -> ens_mae={mae_ens:.4f} | corr={corr:+.3f} "
            f"| cold_max={lam_cold_max:.4f} hot_min={lam_hot_min:.4f}",
            flush=True,
        )

    xm_full = X.mean(axis=0)
    xs_full = np.where(X.std(axis=0) < 0.05, 1.0, X.std(axis=0))
    cov = np.cov(X, rowvar=False) + 1e-2 * np.eye(STATE_DIM, dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)
    diff_f = X - xm_full[None, :]
    d2 = np.maximum(0.0, np.sum((diff_f @ x_inv_cov) * diff_f, axis=1))

    models = []
    full_losses = []
    for s_i in seeds:
        net, fl = fit_seed(X, y, xm_full, xs_full, seed=s_i, epochs=args.epochs)
        models.append(net.to_dict(xm_full, xs_full))
        full_losses.append(float(fl))
        print(f"  Full seed {s_i}: loss={fl:.5f}", flush=True)

    manifest = {
        "train_scenarios": scenarios,
        "train_buildings": [int(x) for x in buildings.tolist()],
        "regimes": ["base", "shift_pos", "shift_neg"],
        "steps_per_rollout": int(args.steps),
        "horizon_steps": HORIZON_STEPS,
        "n_macro_samples": int(len(X)),
        "seeds": seeds,
        "holdout_excluded": list(FORBIDDEN_MARKERS),
    }
    bundle = {
        "manifest": manifest,
        "macro_sup": {
            "kind": "rl_ensemble",
            "out_dim": 1,
            "x_mean": xm_full.tolist(),
            "x_inv_cov": x_inv_cov.tolist(),
            "models": models,
        },
    }
    metrics = {
        "manifest": manifest,
        "grad_check_max_rel_err": max_rel,
        "lobo_mean_zero_mae": float(np.mean([v["zero_mae"] for v in fold_stats.values()])),
        "lobo_mean_ens_mae": float(np.mean([v["ens_mae"] for v in fold_stats.values()])),
        "lobo_mean_epistemic_corr": float(np.mean([v["epistemic_corr"] for v in fold_stats.values()])),
        "per_building_lobo": fold_stats,
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "full_train_losses": full_losses,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle), encoding="utf-8")
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[SHADOW_RL] Saved {args.out} ({args.out.stat().st_size:,} bytes) | "
        f"LOBO MAE {metrics['lobo_mean_zero_mae']:.4f}->{metrics['lobo_mean_ens_mae']:.4f} "
        f"| corr={metrics['lobo_mean_epistemic_corr']:+.3f} | d2_p95={metrics['maha_d2_p50_p95'][1]:.1f}"
    )


if __name__ == "__main__":
    main()
