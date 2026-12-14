"""Pure-NumPy Supervisory 5-Seed Ensemble Deconfounded IQL Critic for ver_1_paper.

Collects 15-min (3-step) macro-transitions strictly from `{building_train_1, 2, 4, 5}`,
verifies analytical backprop with finite-difference gradient check, trains 5 seeds
of Expectile-TD IQL V(s) with OOD-safe feature scaling (std < 0.05 -> scale=1.0),
runs 4-fold LOBO CV, and saves `ml/artifacts/paper_v1_rl_critic.json`.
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

from ml import ARTIFACTS_DIR
from ml.train_paper_ml import FORBIDDEN_MARKERS, discover_training_scenarios

STATE_DIM = 30
LAYER_DIMS = [STATE_DIM, 32, 16, 1]
REWARD_SCALE = 100.0


class NumpyCriticMLP:
    """Pure-NumPy tanh-MLP [30, 32, 16, 1] with exact backprop & AdamW."""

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

        self.mw = [np.zeros_like(w) for w in self.weights]
        self.vw = [np.zeros_like(w) for w in self.weights]
        self.mb = [np.zeros_like(b) for b in self.biases]
        self.vb = [np.zeros_like(b) for b in self.biases]
        self.adam_t = 0

    def clone(self) -> "NumpyCriticMLP":
        c = NumpyCriticMLP(seed=0, layer_dims=self.layer_dims)
        c.weights = [w.copy() for w in self.weights]
        c.biases = [b.copy() for b in self.biases]
        return c

    def forward_with_cache(self, x_norm: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        acts = [x_norm]
        h = x_norm
        for i in range(len(self.weights) - 1):
            h = np.tanh(h @ self.weights[i] + self.biases[i][None, :])
            acts.append(h)
        out = (h @ self.weights[-1] + self.biases[-1][None, :])[:, 0]
        return out, acts

    def forward(self, x_norm: np.ndarray) -> np.ndarray:
        h = x_norm
        for i in range(len(self.weights) - 1):
            h = np.tanh(h @ self.weights[i] + self.biases[i][None, :])
        return (h @ self.weights[-1] + self.biases[-1][None, :])[:, 0]

    def backward_expectile(
        self, x_norm: np.ndarray, targets: np.ndarray, tau: float
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        pred, acts = self.forward_with_cache(x_norm)
        diff = targets - pred
        w_exp = np.where(diff > 0.0, tau, 1.0 - tau)
        loss = float(np.mean(w_exp * (diff ** 2)))
        # d/d_pred of mean(w_exp * (target - pred)^2) = -2 * w_exp * diff / N
        n = float(len(pred))
        grad_out = ((-2.0 / n) * w_exp * diff)[:, None]

        gw: list[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        gb: list[np.ndarray] = [np.zeros_like(b) for b in self.biases]

        g = grad_out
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
        norm = float(np.sqrt(norm_sq))
        scale = min(1.0, grad_clip / max(norm, 1e-12))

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

    def polyak_update_from(self, src: "NumpyCriticMLP", rho: float) -> None:
        for i in range(len(self.weights)):
            self.weights[i] = (1.0 - rho) * self.weights[i] + rho * src.weights[i]
            self.biases[i] = (1.0 - rho) * self.biases[i] + rho * src.biases[i]

    def to_dict(self, x_mean: np.ndarray, x_scale: np.ndarray) -> dict:
        return {
            "kind": "rl_mlp",
            "layer_dims": self.layer_dims,
            "output_activation": "linear",
            "out_dim": 1,
            "x_mean": x_mean.tolist(),
            "x_scale": x_scale.tolist(),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
        }


def verify_gradients() -> float:
    """Finite-difference check on NumpyCriticMLP.backward_expectile."""
    rng = np.random.default_rng(7)
    net = NumpyCriticMLP(seed=7)
    x = rng.normal(size=(16, STATE_DIM))
    y = rng.normal(size=(16,))
    tau = 0.70
    _, gw, gb = net.backward_expectile(x, y, tau)

    eps = 1e-6
    max_rel = 0.0
    for l_idx in range(len(net.weights)):
        w = net.weights[l_idx]
        for _ in range(8):
            r = int(rng.integers(0, w.shape[0]))
            c = int(rng.integers(0, w.shape[1]))
            orig = w[r, c]
            w[r, c] = orig + eps
            lp = float(np.mean(np.where(y - net.forward(x) > 0, tau, 1.0 - tau) * (y - net.forward(x)) ** 2))
            w[r, c] = orig - eps
            lm = float(np.mean(np.where(y - net.forward(x) > 0, tau, 1.0 - tau) * (y - net.forward(x)) ** 2))
            w[r, c] = orig
            num = (lp - lm) / (2.0 * eps)
            ana = float(gw[l_idx][r, c])
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            max_rel = max(max_rel, rel)
    for l_idx in range(len(net.biases)):
        b = net.biases[l_idx]
        r = int(rng.integers(0, len(b)))
        orig = b[r]
        b[r] = orig + eps
        lp = float(np.mean(np.where(y - net.forward(x) > 0, tau, 1.0 - tau) * (y - net.forward(x)) ** 2))
        b[r] = orig - eps
        lm = float(np.mean(np.where(y - net.forward(x) > 0, tau, 1.0 - tau) * (y - net.forward(x)) ** 2))
        b[r] = orig
        num = (lp - lm) / (2.0 * eps)
        ana = float(gb[l_idx][r])
        rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
        max_rel = max(max_rel, rel)
    assert max_rel < 1e-6, f"Gradient check failed: max_rel_err={max_rel:.3e}"
    return max_rel


def _collect_one_rollout(task: tuple[str, str, int, int, str, dict, int]) -> dict[str, object]:
    sc, regime, n_steps, macro_steps, policy_path_str, base_flags, seed = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tune = dict(base_flags)
    tune["use_rl_critic_paper"] = 0
    os.environ["VER1_TUNE"] = json.dumps(tune)

    from absl import logging
    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    spec_pol = importlib.util.spec_from_file_location(f"pol_prl_{os.getpid()}", policy_path_str)
    assert spec_pol is not None and spec_pol.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_pol)
    spec_pol.loader.exec_module(pol_mod)

    sc_dir = (PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc).resolve()
    b_id = int(sc.split("/")[0].split("_")[-1])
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

    rng = np.random.default_rng(seed)
    n_ahus = max(1, pol.num_ahus)
    ou_state = np.zeros(n_ahus, dtype=np.float64)
    sigma = 0.0 if regime == "base" else (0.20 if regime == "ou_low" else 0.45)

    step_states: list[np.ndarray] = []
    step_rewards: list[float] = []

    for k in range(n_steps):
        if sigma > 0.0 and (k % macro_steps == 0):
            ou_state = 0.85 * ou_state + rng.normal(0.0, sigma, size=n_ahus)
            ou_state = np.clip(ou_state, -0.8, 0.8)
            pol.set_external_rl_bias(ou_state)

        act = validate_action(pol.get_action(obs), spec)
        s_vec = pol._compute_rl_states_paper(
            oat_k=pol.prev_oat,
            water_temp_now=pol.prev_water_temp,
            hour_f=pol._hour_f,
            day_i=int(pol._decode_time(np.asarray(obs, dtype=np.float64))[1]),
            is_weekday=(int(pol._decode_time(np.asarray(obs, dtype=np.float64))[1]) < 5),
            comfort_now=bool(obs[pol.comfort_now_idx] > 0.5) if pol.comfort_now_idx is not None else False,
            has_people=bool(pol.workday_seen_occ),
            w_elec=pol._energy_weights(pol._hour_f, int(pol._decode_time(np.asarray(obs, dtype=np.float64))[1]) < 5, pol.prev_oat)[0],
        )
        obs_next, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        r_step = -abs(float(rr.agent_reward_value))
        step_states.append(s_vec)
        step_rewards.append(r_step)
        obs = obs_next
        if term or trunc:
            break

    # Aggregate 3-step macro-transitions per AHU (start at step 24 to skip initial hour transient)
    s_list, sn_list, r_list = [], [], []
    for k in range(24, len(step_rewards) - macro_steps, macro_steps):
        r_mac = float(sum(step_rewards[k : k + macro_steps]))
        for a in range(pol.num_ahus):
            s_list.append(step_states[k][a])
            sn_list.append(step_states[k + macro_steps][a])
            r_list.append(r_mac)

    return {
        "sc": sc,
        "regime": regime,
        "b_id": b_id,
        "S": np.asarray(s_list, dtype=np.float64) if s_list else np.zeros((0, STATE_DIM), dtype=np.float64),
        "Sn": np.asarray(sn_list, dtype=np.float64) if sn_list else np.zeros((0, STATE_DIM), dtype=np.float64),
        "R": np.asarray(r_list, dtype=np.float64) if r_list else np.zeros(0, dtype=np.float64),
        "mean_macro_r": float(np.mean(r_list)) if r_list else 0.0,
    }


def train_iql_critic(
    S: np.ndarray,
    Sn: np.ndarray,
    R: np.ndarray,
    seed: int,
    x_mean: np.ndarray,
    x_scale: np.ndarray,
    tau: float = 0.70,
    gamma: float = 0.992,
    polyak: float = 0.005,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    epochs: int = 40,
) -> tuple[NumpyCriticMLP, float]:
    rng = np.random.default_rng(seed)
    Xn = (S - x_mean[None, :]) / x_scale[None, :]
    Xnn = (Sn - x_mean[None, :]) / x_scale[None, :]

    net = NumpyCriticMLP(seed=seed)
    targ = net.clone()
    n = len(Xn)
    last_loss = 0.0

    for _ep in range(epochs):
        perm = rng.permutation(n)
        ep_losses = []
        for i0 in range(0, n, batch_size):
            idx = perm[i0 : i0 + batch_size]
            v_next = targ.forward(Xnn[idx])
            td_tgt = R[idx] + gamma * v_next
            loss, gw, gb = net.backward_expectile(Xn[idx], td_tgt, tau=tau)
            net.step_adamw(gw, gb, lr=lr, weight_decay=weight_decay)
            targ.polyak_update_from(net, rho=polyak)
            ep_losses.append(loss)
        last_loss = float(np.mean(ep_losses))
        assert np.isfinite(last_loss), f"IQL diverged on seed={seed}"
    return net, last_loss


def main() -> None:
    p = argparse.ArgumentParser(description="Train pure-NumPy 5-seed Ensemble IQL Critic for ver_1_paper")
    p.add_argument("--policy", type=Path, default=PROJECT_ROOT / "submissions" / "Paper Unified BMS" / "ver_1_paper.py")
    p.add_argument("--steps", type=int, default=1440)
    p.add_argument("--macro-steps", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--n-per-bldg", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--base-flags-json", type=str, default="{}")
    p.add_argument("--base-flags-file", type=Path, default=None)
    p.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "paper_v1_rl_critic.json")
    p.add_argument("--metrics-out", type=Path, default=ARTIFACTS_DIR / "paper_v1_rl_metrics.json")
    args = p.parse_args()

    max_rel = verify_gradients()
    print(f"[IQL_RL] Gradient finite-diff check PASSED (max_rel_err={max_rel:.3e})", flush=True)

    scenarios = discover_training_scenarios(args.n_per_bldg)
    raw_bf = args.base_flags_file.read_text(encoding="utf-8") if args.base_flags_file else args.base_flags_json
    base_flags = json.loads(raw_bf) if raw_bf.strip() else {}
    regimes = ("base", "ou_low", "ou_med")
    tasks = []
    seed_i = 100
    for sc in scenarios:
        for reg in regimes:
            seed_i += 1
            tasks.append((sc, reg, args.steps, args.macro_steps, str(args.policy), base_flags, seed_i))

    print(f"[IQL_RL] Collecting {len(tasks)} rollouts ({len(scenarios)} sc x 3 regimes x {args.steps} steps)...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_collect_one_rollout, tasks):
            results.append(res)
            print(f"  {res['sc']:30s} [{res['regime']:6s}] -> {len(res['R'])} transitions", flush=True)

    base_mean_by_sc = {r["sc"]: r["mean_macro_r"] for r in results if r["regime"] == "base"}
    S_all, Sn_all, R_all, B_all = [], [], [], []
    for r in results:
        if len(r["R"]) == 0:
            continue
        r_deconf = (r["R"] - base_mean_by_sc[r["sc"]]) * REWARD_SCALE
        S_all.append(r["S"])
        Sn_all.append(r["Sn"])
        R_all.append(r_deconf)
        B_all.append(np.full(len(r_deconf), r["b_id"], dtype=np.int32))

    S = np.vstack(S_all)
    Sn = np.vstack(Sn_all)
    R = np.concatenate(R_all)
    B = np.concatenate(B_all)
    buildings = np.unique(B)
    assert set(buildings.tolist()) == {1, 2, 4, 5}, f"Unexpected building IDs: {buildings.tolist()}"
    print(f"[IQL_RL] Total macro-transitions: {len(R):,} | R mean={R.mean():.4f} std={R.std():.4f}", flush=True)

    # OOD-safe standardization: std < 0.05 -> x_scale = 1.0
    x_mean = S.mean(axis=0)
    raw_std = S.std(axis=0)
    x_scale = np.where(raw_std < 0.05, 1.0, raw_std)

    # 4-fold LOBO CV + epistemic uncertainty correlation
    seeds = [11, 22, 33, 44, 55]
    lobo_losses = []
    lobo_corrs = []
    for bv in buildings:
        m_tr = B != bv
        m_va = B == bv
        xm_f = S[m_tr].mean(axis=0)
        rs_f = S[m_tr].std(axis=0)
        xs_f = np.where(rs_f < 0.05, 1.0, rs_f)

        fold_nets = []
        for sd in seeds[:3]:
            net_f, _ = train_iql_critic(S[m_tr], Sn[m_tr], R[m_tr], sd, xm_f, xs_f, epochs=args.epochs)
            fold_nets.append(net_f)
        X_va = (S[m_va] - xm_f[None, :]) / xs_f[None, :]
        Xn_va = (Sn[m_va] - xm_f[None, :]) / xs_f[None, :]
        preds = np.stack([fn.forward(X_va) for fn in fold_nets], axis=0)
        v_mean = np.mean(preds, axis=0)
        v_std = np.std(preds, axis=0)
        v_next_mean = np.mean(np.stack([fn.forward(Xn_va) for fn in fold_nets], axis=0), axis=0)
        td_tgt_va = R[m_va] + 0.992 * v_next_mean
        diff_va = td_tgt_va - v_mean
        w_va = np.where(diff_va > 0.0, 0.70, 0.30)
        va_loss = float(np.mean(w_va * (diff_va ** 2)))
        err_va = np.abs(diff_va)
        corr = float(np.corrcoef(v_std, err_va)[0, 1]) if (np.std(v_std) > 1e-9 and np.std(err_va) > 1e-9) else 0.0
        lobo_losses.append(va_loss)
        lobo_corrs.append(corr)
        print(f"  LOBO fold bldg={int(bv)}: val_exp_loss={va_loss:.4f}, epistemic_corr={corr:+.3f}", flush=True)

    # Full 5-seed ensemble training on all 4 training buildings
    final_models = []
    train_losses = []
    for sd in seeds:
        net, tr_l = train_iql_critic(S, Sn, R, sd, x_mean, x_scale, epochs=args.epochs)
        final_models.append(net.to_dict(x_mean, x_scale))
        train_losses.append(tr_l)
        print(f"  Full seed {sd}: final_loss={tr_l:.4f}", flush=True)

    manifest = {
        "train_scenarios": scenarios,
        "train_buildings": [int(x) for x in buildings.tolist()],
        "regimes": list(regimes),
        "steps_per_rollout": int(args.steps),
        "macro_steps": int(args.macro_steps),
        "n_transitions": int(len(R)),
        "seeds": seeds,
        "ood_safe_min_std": 0.05,
        "holdout_excluded": list(FORBIDDEN_MARKERS),
    }
    bundle = {
        "manifest": manifest,
        "critic_ens": {
            "kind": "rl_ensemble",
            "out_dim": 1,
            "reward_scale": REWARD_SCALE,
            "models": final_models,
        },
    }
    metrics = {
        "manifest": manifest,
        "grad_check_max_rel_err": max_rel,
        "lobo_mean_val_loss": float(np.mean(lobo_losses)),
        "lobo_mean_epistemic_corr": float(np.mean(lobo_corrs)),
        "per_building_lobo": {
            str(int(bv)): {"val_loss": float(vl), "epistemic_corr": float(cr)}
            for bv, vl, cr in zip(buildings, lobo_losses, lobo_corrs)
        },
        "full_train_losses": train_losses,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(bundle), encoding="utf-8")
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[IQL_RL] Saved {args.out} ({args.out.stat().st_size:,} bytes) | LOBO loss={np.mean(lobo_losses):.4f}, corr={np.mean(lobo_corrs):+.3f}")


if __name__ == "__main__":
    main()
