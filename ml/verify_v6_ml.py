"""Integrity, AST, SciPy-less fallback, env-parity, and adversarial fuzz checks for v_6.py."""
from __future__ import annotations

import argparse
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

from ml import ML_SUBMISSIONS_DIR
from ml.build_submission import check_ast_imports


def _load_mod(policy_path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"v6_chk_{tag}_{os.getpid()}", str(policy_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_short_episode(mod, sc: str, n_steps: int, disable_scipy: bool = False) -> float:
    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    if disable_scipy:
        mod._scipy_ndimage = None
        mod._scipy_linprog = None

    if sc == "ood_minneapolis_ashp":
        gin_path = PROJECT_ROOT / "scratch" / "ood_minneapolis_ashp" / "config.gin"
        meta_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    else:
        sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc
        gin_path = sc_dir / "config.gin"
        meta_dir = sc_dir

    cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        env = load_hybrid_environment(gin_path)
    finally:
        os.chdir(cwd)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, meta_dir)
    spec = env.action_spec()
    pol = mod.TransferPolicy(meta, spec)
    obs, _ = env.reset()
    total = 0.0
    steps = 0
    for _ in range(n_steps):
        continuous = np.full(pol.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(pol.n_discrete, dtype=np.int32)
        obs_arr = np.asarray(obs, dtype=np.float64)
        raw = pol._get_action_core(obs_arr, continuous, discrete)
        act = validate_action(raw, spec)
        obs, rew, term, trunc, _ = env.step(act)
        total += float(rew)
        steps += 1
        if term or trunc:
            break
    return -total / max(1, steps)


def verify_policy(policy_path: Path, n_steps: int = 288) -> dict:
    imports = check_ast_imports(policy_path)
    print(f"[AST] PASS: {imports}", flush=True)

    os.environ.pop("V6_TUNE", None)
    mod_def = _load_mod(policy_path, "def")
    assert mod_def.TransferPolicy.name == "v_6", f"Expected name='v_6', got {mod_def.TransferPolicy.name!r}"
    defaults = dict(mod_def._TUNE_DEFAULTS)

    results: dict[str, dict[str, float]] = {}
    for sc in ("building_train_1/fairbanks_1", "ood_minneapolis_ashp"):
        s_def = _run_short_episode(mod_def, sc, n_steps, disable_scipy=False)
        os.environ["V6_TUNE"] = json.dumps(defaults)
        mod_env = _load_mod(policy_path, "env")
        s_env = _run_short_episode(mod_env, sc, n_steps, disable_scipy=False)
        os.environ.pop("V6_TUNE", None)

        mod_np = _load_mod(policy_path, "np")
        s_np = _run_short_episode(mod_np, sc, n_steps, disable_scipy=True)

        env_diff = abs(s_def - s_env)
        np_diff = abs(s_def - s_np)
        assert env_diff == 0.0, f"env parity mismatch on {sc}: {env_diff}"
        if not int(defaults.get("bilevel_lp_v5", 0)):
            assert np_diff == 0.0, f"NumPy SciPy-less fallback mismatch on {sc}: {np_diff}"
        else:
            assert np.isfinite(s_np), f"Non-finite SciPy-less DP fallback on {sc}"
        results[sc] = {"score": s_def, "env_diff": env_diff, "np_fallback_diff": np_diff}
        print(f"[PARITY] {sc}: score={s_def:.6f} | env_diff={env_diff:.2e} | np_diff={np_diff:.2e}", flush=True)

    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment, validate_action

    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "fairbanks_1"
    cwd = os.getcwd()
    os.chdir(PROJECT_ROOT)
    try:
        env = load_hybrid_environment(sc_dir / "config.gin")
    finally:
        os.chdir(cwd)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta_orig = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    obs_base, _ = env.reset()

    meta_nomap = dict(meta_orig)
    meta_nomap["zone_map"] = None
    meta_nomap["floor_plan"] = None
    pol_nomap = mod_def.TransferPolicy(meta_nomap, spec)
    act = validate_action(pol_nomap.get_action(obs_base), spec)
    assert np.all(np.isfinite(act["continuous_action"]))

    pol_fuzz = mod_def.TransferPolicy(meta_orig, spec)
    for k in range(20):
        obs_f = np.array(obs_base, dtype=np.float64, copy=True)
        if k == 2:
            obs_f[0] = np.nan
        elif k == 4:
            obs_f[0] = np.inf
        elif k == 6:
            obs_f[1] = -np.inf
        elif k == 8 and pol_fuzz.global_oat_idx is not None:
            obs_f[pol_fuzz.global_oat_idx] = (223.0 - pol_fuzz.oat_mean) / max(pol_fuzz.oat_std, 1.0)
        elif k == 10 and pol_fuzz.global_oat_idx is not None:
            obs_f[pol_fuzz.global_oat_idx] = (330.0 - pol_fuzz.oat_mean) / max(pol_fuzz.oat_std, 1.0)
        pol_fuzz.comfort_window = (290.0, 299.0)
        act_f = validate_action(pol_fuzz.get_action(obs_f), spec)
        assert np.all(np.isfinite(act_f["continuous_action"]))
        assert np.all(np.isin(act_f["discrete_action"], [0, 1]))

    pol_fuzz.set_external_shadow_bias(0.25, signed_mag=True)
    c_arr = np.full(pol_fuzz.n_continuous, -1.0, dtype=np.float32)
    d_arr = np.zeros(pol_fuzz.n_discrete, dtype=np.int32)
    raw_ext = pol_fuzz._get_action_core(np.asarray(obs_base, dtype=np.float64), c_arr, d_arr)
    assert np.all(np.isfinite(raw_ext["continuous_action"]))
    pol_fuzz.set_external_shadow_bias(None)

    print("[FUZZ] PASS: zone_map=None, NaN/+Inf/-Inf, OAT 223K/330K, shifted band [290, 299]K", flush=True)

    shadow_m = getattr(mod_def, "_V6_SHADOW_MODEL", {"kind": "none"})
    oat_m = getattr(mod_def, "_V6_OAT_MODEL", {"kind": "none"})
    assert hasattr(mod_def, "_V5_ML_MODELS"), "Missing _V5_ML_MODELS"
    assert hasattr(mod_def, "_sup_softplus_forward"), "Missing _sup_softplus_forward"
    x_dummy = np.zeros((2, 24), dtype=np.float64)
    m_out, s_out = mod_def._sup_softplus_forward(x_dummy, shadow_m)
    assert np.all(np.isfinite(m_out)) and np.all(m_out >= 0.0) and np.all(np.isfinite(s_out))
    print(
        f"[ML_MODELS] PASS: shadow kind={shadow_m.get('kind')} batched={shadow_m.get('_batched', False)} "
        f"| oat kind={oat_m.get('kind')}",
        flush=True,
    )
    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify v_6.py integrity & parity.")
    p.add_argument("--policy", type=Path, default=ML_SUBMISSIONS_DIR / "v_6.py")
    p.add_argument("--steps", type=int, default=288)
    return p.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    verify_policy(args.policy, n_steps=args.steps)
    print(f"[VERIFY] Completed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
