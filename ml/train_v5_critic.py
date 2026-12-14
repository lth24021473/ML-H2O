"""Train Stage 3 30-D 5-Seed Ensemble Deconfounded Expectile Critic + 30x30 Mahalanobis stats for v_5.

Reuses NumpyCriticMLP, verify_gradients, train_iql_critic, and REWARD_SCALE from ml.train_paper_rl.
Collects trajectories strictly on `{building_train_1, building_train_2, building_train_4, building_train_5}`
using `v_5.py` with Stage 2 winner flags and `V5_TUNE`.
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

from ml import ARTIFACTS_DIR, ML_SUBMISSIONS_DIR
from ml.train_paper_ml import ALLOWED_TRAIN_BUILDINGS, FORBIDDEN_MARKERS, discover_training_scenarios
from ml.train_paper_rl import REWARD_SCALE, train_iql_critic, verify_gradients


def _collect_one_v5_rollout(task: tuple[str, str, int, int, str, dict, int]) -> dict[str, object]:
    sc, regime, n_steps, macro_steps, policy_path_str, base_flags, seed = task
    assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage guard: {sc}"
    b_name = sc.split("/")[0]
    assert b_name in ALLOWED_TRAIN_BUILDINGS, f"Forbidden building: {b_name}"
    b_id = int(b_name.split("_")[-1])

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    tune = dict(base_flags)
    tune["use_ml_critic_v5"] = 1
    tune["critic_alpha_v5"] = 0.0
    tune["critic_fast_v5"] = 0
    os.environ["V5_TUNE"] = json.dumps(tune)

    from absl import logging
    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    spec_pol = importlib.util.spec_from_file_location(f"pol_v5rl_{os.getpid()}", policy_path_str)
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
    obs, _ = env.reset()

    rng = np.random.default_rng(seed)
    n_ahu = max(1, pol.num_ahus)
    ou_x = np.zeros(n_ahu, dtype=np.float64)
    sigma_ou = 0.0 if regime == "base" else (0.18 if regime == "ou_low" else 0.35)
    rho_ou = 0.85

    states_hist: list[np.ndarray] = []
    rew_hist: list[float] = []

    for k in range(n_steps):
        if regime == "base":
            pol.set_external_rl_bias(None)
        else:
            ou_x = rho_ou * ou_x + sigma_ou * rng.standard_normal(n_ahu)
            pol.set_external_rl_bias(np.clip(ou_x, -0.8, 0.8))

        act = validate_action(pol.get_action(obs), spec)
        s_vec = getattr(pol, "_last_rl_states", None)
        assert s_vec is not None and s_vec.shape[1] == 30, "Expected 30-D _last_rl_states from v_5"
        obs, reward, term, trunc, _ = env.step(act)
        states_hist.append(s_vec.copy())
        rew_hist.append(float(reward))
        if term or trunc:
            break

    T = len(rew_hist)
    S_list, Sn_list, R_list = [], [], []
    for t in range(0, T - macro_steps, macro_steps):
        r_m = float(sum(rew_hist[t : t + macro_steps]))
        for ai in range(pol.num_ahus):
            S_list.append(states_hist[t][ai])
            Sn_list.append(states_hist[t + macro_steps][ai])
            R_list.append(r_m)

    S_arr = np.asarray(S_list, dtype=np.float64) if S_list else np.zeros((0, 30), dtype=np.float64)
    Sn_arr = np.asarray(Sn_list, dtype=np.float64) if Sn_list else np.zeros((0, 30), dtype=np.float64)
    R_arr = np.asarray(R_list, dtype=np.float64) if R_list else np.zeros(0, dtype=np.float64)
    mean_macro_r = float(np.mean(R_arr)) if len(R_arr) > 0 else 0.0
    return {
        "sc": sc,
        "regime": regime,
        "b_id": b_id,
        "S": S_arr,
        "Sn": Sn_arr,
        "R": R_arr,
        "mean_macro_r": mean_macro_r,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage 3 30-D 5-seed Expectile Critic for v_5.")
    p.add_argument("--policy", type=Path, default=ML_SUBMISSIONS_DIR / "v_5.py")
    p.add_argument("--n-per-bldg", type=int, default=3)
    p.add_argument("--steps", type=int, default=1152)
    p.add_argument("--macro-steps", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--base-flags", type=str, default="{}")
    p.add_argument("--base-flags-file", type=Path, default=None)
    p.add_argument("--out-model", type=Path, default=ARTIFACTS_DIR / "v5_critic_model.json")
    p.add_argument("--out-metrics", type=Path, default=ARTIFACTS_DIR / "v5_critic_metrics.json")
    args = p.parse_args()

    max_rel = verify_gradients()
    print(f"[V5 CRITIC] Gradient finite-diff check max_rel_err={max_rel:.3e}", flush=True)
    assert max_rel < 1e-6, f"Gradient check failed: {max_rel}"

    scenarios = discover_training_scenarios(args.n_per_bldg)
    for sc in scenarios:
        assert not any(bad in sc for bad in FORBIDDEN_MARKERS), f"Leakage: {sc}"
    raw_bf = args.base_flags_file.read_text(encoding="utf-8") if args.base_flags_file else args.base_flags
    base_flags = json.loads(raw_bf) if raw_bf.strip() else {}

    regimes = ("base", "ou_low", "ou_med")
    tasks = []
    for idx_s, sc in enumerate(scenarios):
        for idx_r, reg in enumerate(regimes):
            tasks.append((sc, reg, args.steps, args.macro_steps, str(args.policy), base_flags, 5000 + 100 * idx_s + idx_r))

    print(f"[V5 CRITIC] Collecting {len(tasks)} rollouts ({len(scenarios)} sc x 3 regimes x {args.steps} steps)...", flush=True)
    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for res in ex.map(_collect_one_v5_rollout, tasks):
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
    print(f"[V5 CRITIC] Transitions: {len(R):,} | R mean={R.mean():.4f} std={R.std():.4f}", flush=True)

    x_mean = S.mean(axis=0)
    raw_std = S.std(axis=0)
    x_scale = np.where(raw_std < 0.05, 1.0, raw_std)
    cov = np.cov(S, rowvar=False) + 1e-2 * np.eye(S.shape[1], dtype=np.float64)
    x_inv_cov = np.linalg.inv(cov)

    diff = S - x_mean[None, :]
    d2 = np.sum((diff @ x_inv_cov) * diff, axis=1)

    seeds = [11, 22, 33, 44, 55]
    lobo_losses, lobo_corrs = [], []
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

    final_models = []
    train_losses = []
    for sd in seeds:
        net, tr_l = train_iql_critic(S, Sn, R, sd, x_mean, x_scale, epochs=args.epochs)
        final_models.append(net.to_dict(x_mean, x_scale))
        train_losses.append(tr_l)
        print(f"  Full seed {sd}: final_loss={tr_l:.4f}", flush=True)

    critic_dict = {
        "kind": "rl_ensemble",
        "out_dim": 1,
        "reward_scale": REWARD_SCALE,
        "x_mean": x_mean.tolist(),
        "x_inv_cov": x_inv_cov.tolist(),
        "models": final_models,
    }
    metrics = {
        "train_scenarios": scenarios,
        "train_buildings": [int(x) for x in buildings.tolist()],
        "base_flags": base_flags,
        "n_transitions": int(len(R)),
        "grad_check_max_rel_err": max_rel,
        "lobo_mean_val_loss": float(np.mean(lobo_losses)),
        "lobo_mean_epistemic_corr": float(np.mean(lobo_corrs)),
        "all_positive_epistemic_corr": all(c > 0.0 for c in lobo_corrs),
        "per_building_lobo": {
            str(int(bv)): {"val_loss": float(vl), "epistemic_corr": float(cr)}
            for bv, vl, cr in zip(buildings, lobo_losses, lobo_corrs)
        },
        "maha_d2_p50_p95": [float(np.percentile(d2, 50)), float(np.percentile(d2, 95))],
        "full_train_losses": train_losses,
        "elapsed_sec": time.perf_counter() - t0,
    }
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    args.out_model.write_text(json.dumps(critic_dict, indent=2), encoding="utf-8")
    args.out_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"[V5 CRITIC] Done in {metrics['elapsed_sec']:.1f}s | mean_ep_corr={metrics['lobo_mean_epistemic_corr']:+.3f} "
        f"| Maha p50/p95={metrics['maha_d2_p50_p95']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
