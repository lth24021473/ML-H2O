"""Collect strictly split offline ML datasets for Smart Buildings.

1. OAT Multi-Horizon Forecaster dataset (`oat_dataset.npz`, up to 12h):
   - Trains on 5 weather CSVs strictly excluding building_train_7 & building_train_8 strips (+/-24h buffer).
   - Evaluates on b7/b8 holdout strips and unseen Minneapolis OOD weather.
2. Per-Zone Thermal Residual, Per-AHU Terminal Value, and Day-1 Prior datasets:
   - Collects closed-loop trajectories strictly from training buildings (+ generated ml/gen_scenarios),
     never touching holdout buildings b7/b8 or Minneapolis weather.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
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
import pandas as pd

from ml import ARTIFACTS_DIR, DEFAULT_POLICY_PATH, ML_SUBMISSIONS_DIR
from ml.features import (
    DT_SEC,
    OAT_HORIZONS,
    extract_oat_features_batch,
    extract_prior_features,
    extract_residual_features,
    extract_value_features,
)

# Climate-balanced 8-scenario core across b1, b2, b4, b5 (cold, hot, mild)
DEFAULT_TRAJ_TASKS: tuple[tuple[str, dict[str, float]], ...] = (
    ("building_train_1/fairbanks_1", {}),
    ("building_train_1/phoenix_5", {}),
    ("building_train_1/singapore_8", {}),
    ("building_train_2/fairbanks_2", {}),
    ("building_train_2/atlanta_3", {}),
    ("building_train_4/denver_2", {}),
    ("building_train_4/phoenix_8", {}),
    ("building_train_5/fairbanks_5", {}),
)

HOLDOUT_BUILDINGS = {"building_train_7", "building_train_8"}


def _load_weather_series_k(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate hourly CSV to exact 5-min grid matching ReplayWeatherController."""
    df = pd.read_csv(csv_path)
    times = pd.to_datetime(df["Time"], utc=True)
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    sec_src = (times - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    temp_k_src = (df["TempF"].to_numpy(dtype=np.float64) - 32.0) * (5.0 / 9.0) + 273.15

    t0 = sec_src[0]
    t1 = sec_src[-1]
    n_5m = int(round((t1 - t0) / DT_SEC)) + 1
    sec_5m = t0 + np.arange(n_5m, dtype=np.float64) * DT_SEC
    temp_k_5m = np.interp(sec_5m, sec_src, temp_k_src)
    return sec_5m, temp_k_5m


def _holdout_ranges_by_station() -> dict[str, list[tuple[float, float]]]:
    """Read start_timestamp of building_train_7 & building_train_8 strips to exclude from training."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ranges: dict[str, list[tuple[float, float]]] = {}
    for b in sorted(HOLDOUT_BUILDINGS):
        pattern = str(PROJECT_ROOT / "smart_buildings" / "training_scenarios" / b / "*" / "config.gin")
        for cfg in sorted(glob.glob(pattern)):
            txt = Path(cfg).read_text(encoding="utf-8")
            st_line = [ln for ln in txt.splitlines() if ln.strip().startswith("start_timestamp")]
            wc_line = [ln for ln in txt.splitlines() if ln.strip().startswith("weather_csv_path")]
            if not st_line or not wc_line:
                continue
            st_str = st_line[0].split("=", 1)[1].strip().strip("'\"")
            wc_str = wc_line[0].split("=", 1)[1].strip().strip("'\"")
            station = Path(wc_str).stem
            t_start = (pd.Timestamp(st_str, tz="UTC") - epoch).total_seconds()
            ranges.setdefault(station, []).append(
                (t_start - 86400.0, t_start + 8640 * DT_SEC + 86400.0)
            )
    return ranges


def build_oat_dataset(out_dir: Path) -> Path:
    """Build causal OAT dataset (15m..12h) with strict b7/b8 holdout and Minneapolis OOD split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout = _holdout_ranges_by_station()
    stations = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]

    X_tr, Y_tr, S_tr = [], [], []
    X_ho, Y_ho, S_ho = [], [], []
    for s_idx, st in enumerate(stations):
        csv_path = PROJECT_ROOT / "smart_buildings" / "weather" / "csv" / f"{st}.csv"
        sec, oat = _load_weather_series_k(csv_path)
        idx = np.arange(288, len(oat) - max(OAT_HORIZONS) - 1, 3)
        is_ho = np.zeros(len(idx), dtype=bool)
        t_cur = sec[idx]
        for t0, t1 in holdout.get(st, []):
            is_ho |= (t_cur >= t0) & (t_cur <= t1)
        X, Y = extract_oat_features_batch(oat, idx, sec)
        tr_m = ~is_ho
        X_tr.append(X[tr_m])
        Y_tr.append(Y[tr_m])
        S_tr.append(np.full(int(tr_m.sum()), s_idx, dtype=np.int32))
        X_ho.append(X[is_ho])
        Y_ho.append(Y[is_ho])
        S_ho.append(np.full(int(is_ho.sum()), s_idx, dtype=np.int32))

    sec_m, oat_m = _load_weather_series_k(
        PROJECT_ROOT / "smart_buildings" / "weather" / "csv" / "minneapolis.csv"
    )
    idx_m = np.arange(288, len(oat_m) - max(OAT_HORIZONS) - 1, 3)
    X_ood, Y_ood = extract_oat_features_batch(oat_m, idx_m, sec_m)

    out_path = out_dir / "oat_dataset.npz"
    np.savez_compressed(
        out_path,
        X_train=np.vstack(X_tr),
        Y_train=np.vstack(Y_tr),
        station_train=np.concatenate(S_tr),
        X_hold=np.vstack(X_ho),
        Y_hold=np.vstack(Y_ho),
        station_hold=np.concatenate(S_ho),
        X_ood=X_ood,
        Y_ood=Y_ood,
        horizons=np.asarray(OAT_HORIZONS, dtype=np.int32),
        stations=np.asarray(stations),
    )
    print(
        f"[OAT] Saved {out_path} (H={list(OAT_HORIZONS)}) | train={sum(len(x) for x in X_tr)}, "
        f"b7/b8_hold={sum(len(x) for x in X_ho)}, minneapolis_ood={len(X_ood)}",
        flush=True,
    )
    return out_path


def _resolve_scenario_dir(sc: str) -> tuple[Path, int]:
    """Resolve scenario directory and integer building ID, blocking holdout buildings."""
    sc_path = Path(sc)
    if sc_path.is_dir() and (sc_path / "config.gin").exists():
        sc_dir = sc_path.resolve()
        b_name = sc_dir.parent.name
    else:
        sc_dir = (PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc).resolve()
        b_name = sc.split("/")[0]
    if b_name in HOLDOUT_BUILDINGS:
        raise ValueError(f"Refusing to collect training trajectories from holdout building {b_name!r}")
    if not (sc_dir / "config.gin").exists():
        raise FileNotFoundError(f"Scenario config.gin not found: {sc_dir}")
    tail = b_name.split("_")[-1]
    b_id = int(tail) if tail.isdigit() else abs(hash(b_name)) % 100000
    return sc_dir, b_id


def _run_trajectory(task: tuple[str, int, dict[str, float], str]) -> dict[str, object]:
    """Run one scenario and collect residual, value, and Day-1 prior datasets."""
    sc, n_steps, tune, policy_path_str = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if tune:
        tune_json = json.dumps(tune)
        os.environ["V11_TUNE"] = tune_json
        os.environ["V8_TUNE"] = tune_json
        os.environ["V7_TUNE"] = tune_json

    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    spec_pol = importlib.util.spec_from_file_location(
        f"pol_collect_{os.getpid()}", policy_path_str
    )
    assert spec_pol is not None and spec_pol.loader is not None
    pol_mod = importlib.util.module_from_spec(spec_pol)
    spec_pol.loader.exec_module(pol_mod)

    sc_dir, b_id = _resolve_scenario_dir(sc)
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    pol = pol_mod.TransferPolicy(meta, spec)
    sched = env.building.simulator._hvac.schedule
    obs, _ = env.reset()

    n_z = pol.num_zones
    n_a = pol.num_ahus
    num_floors = int(meta.get("num_floors", 1))
    ext_ratio = pol.zone_ext_area / np.maximum(pol.zone_area, 1.0)
    int_ratio = pol.zone_int_wall_area / np.maximum(pol.zone_area, 1.0)

    u_ext_init = pol.u_ext.copy()
    c_mass_init = pol.c_mass.copy()
    ta_hist_1h: list[np.ndarray] = []
    oat_hist_1h: list[float] = []
    prior_X_snap: np.ndarray | None = None

    te_est = np.full(n_z, 294.0, dtype=np.float64)
    c_ext = np.maximum(1.0, pol.zone_ext_area * 1.65e5)
    g_ae = pol.u_ext * 2.2
    g_eo = pol.u_ext * (2.2 / 1.2)
    off_steps = np.zeros(n_a, dtype=np.float64)
    prev_ta = np.full(n_z, 294.0, dtype=np.float64)

    res_X, res_y = [], []
    err_2st = []
    val_snaps: list[dict[str, object]] = []

    for k in range(n_steps):
        ts = env.building.current_timestamp
        local_ts = sched._localize_or_convert_timezone(ts)
        hour_f = local_ts.hour + local_ts.minute / 60.0
        is_wknd = sched.is_weekend(ts)
        is_hol = local_ts.dayofyear in sched.holidays
        is_comf = sched.is_comfort_mode(ts)

        act = validate_action(pol.get_action(obs), spec)
        oat_k = pol.prev_oat
        if k <= 12:
            t_meas_k = np.array(
                [
                    pol._to_kelvin(float(obs[idx]), pol.zone_temp_mean, pol.zone_temp_std)
                    for idx in pol._z_temp_obs
                ],
                dtype=np.float64,
            )
            ta_hist_1h.append(t_meas_k)
            oat_hist_1h.append(float(oat_k))
            if k == 12:
                prior_X_snap = extract_prior_features(
                    zone_area=pol.zone_area,
                    ext_ratio=ext_ratio,
                    int_ratio=int_ratio,
                    num_floors=num_floors,
                    num_zones=n_z,
                    ta_hist_1h=np.asarray(ta_hist_1h, dtype=np.float64),
                    oat_hist_1h=np.asarray(oat_hist_1h, dtype=np.float64),
                )

        ta_k = pol.t_air_est.copy()
        tm_k = pol.t_mass_est.copy()
        h1 = pol.hist_km1

        obs_next, _, term, trunc, _ = env.step(act)
        ri, rr = env.get_reward_info_and_response()
        z_t_true = np.array(
            [float(ri.zone_reward_infos[z["room_id"]].zone_air_temperature) for z in pol.zones],
            dtype=np.float64,
        )

        if k >= 30 and h1 is not None and (k % 3 == 0):
            ta_p2, _ = pol._step_2state_implicit(
                ta=ta_k,
                tm=tm_k,
                oat=oat_k,
                q_int=h1["q_int"],
                g_air=h1["g_air"],
                t_sup=h1["t_sup"],
                q_rh=h1["q_rh"],
            )
            err_2st.append(float(np.mean(np.abs(z_t_true - ta_p2))))

            _, _, k_base = pol._implicit_coeffs()
            adj_sum = np.maximum(np.sum(pol.adj_g, axis=1), 1e-6)
            t_nbr = np.where(
                np.sum(pol.adj_g, axis=1) > 1e-6,
                (pol.adj_g @ ta_k) / adj_sum,
                ta_k,
            )
            off_z = off_steps[pol._z_ahu_idx] / 72.0
            feats_z = extract_residual_features(
                ta_k=ta_k,
                tm_k=tm_k,
                te_est=te_est,
                oat_k=oat_k,
                t_nbr=t_nbr,
                ext_ratio=ext_ratio,
                int_ratio=int_ratio,
                g_air=h1["g_air"],
                q_rh=h1["q_rh"],
                k_base=k_base,
                is_comf=is_comf,
                off_z=off_z,
                err_ema=pol.err_ema,
                hour_f=hour_f,
                d_ta_prev=ta_k - prev_ta,
            )
            target_z = np.clip(z_t_true - ta_p2, -1.5, 1.5)
            pick_z = np.linspace(0, n_z - 1, min(12, n_z), dtype=int)
            res_X.append(feats_z[pick_z])
            res_y.append(target_z[pick_z])

        if k == 0:
            te_est = z_t_true.copy()
        else:
            ce_dt = c_ext / DT_SEC
            te_est = np.where(
                pol.zone_ext_area > 0.1,
                (ce_dt * te_est + g_ae * z_t_true + g_eo * oat_k)
                / np.maximum(ce_dt + g_ae + g_eo, 1e-6),
                z_t_true,
            )
        prev_ta = ta_k
        ahu_on = act["discrete_action"][:n_a]
        off_steps = np.where(ahu_on == 0, off_steps + 1.0, 0.0)

        c_pen = float(rr.productivity_weight) * abs(float(rr.normalized_productivity_regret))
        e_pen = float(rr.energy_cost_weight) * abs(float(rr.normalized_energy_cost))
        g_pen = float(rr.carbon_emission_weight) * abs(float(rr.normalized_carbon_emission))
        step_cost = c_pen + e_pen + g_pen

        c_lo, c_hi = pol.comfort_window
        oat_day_max = (
            float(max(pol.oat_hist_24h)) if len(pol.oat_hist_24h) >= 48 else oat_k + 4.0
        )
        oat_fc = pol._forecast_oat_seq(oat_k, 72, max_delta=12.0)
        w_elec, w_heat = pol._energy_weights(hour_f, not is_wknd, oat_k)

        if (not is_wknd) and (not is_hol) and (4.0 <= hour_f < 19.0) and k >= 60:
            is_pre = 1.0 if hour_f < 6.0 else 0.0
            rem_occ = max(0.0, (19.0 - max(6.0, hour_f)) * 12.0)
            mins_morn = max(0.0, (6.0 - hour_f) * 60.0) if hour_f < 6.0 else 0.0
            for ctrl in pol.ahu_controllers:
                zi = ctrl["zone_indices"]
                if len(zi) == 0:
                    continue
                feat_a = extract_value_features(
                    ta_z=ta_k[zi],
                    tm_z=tm_k[zi],
                    te_z=te_est[zi],
                    c_lo=c_lo,
                    c_hi=c_hi,
                    oat_k=oat_k,
                    oat_fc_24=float(oat_fc[23]),
                    oat_fc_72=float(oat_fc[71]),
                    oat_day_max=oat_day_max,
                    rem_occ=rem_occ,
                    mins_morn=mins_morn,
                    is_pre=is_pre,
                    w_elec=w_elec,
                    w_heat=w_heat,
                    u_ext_z=pol.u_ext[zi],
                    c_air_z=pol.c_air[zi],
                    num_ahus=n_a,
                )
                val_snaps.append({
                    "day_key": int(local_ts.dayofyear),
                    "step": k,
                    "feat": feat_a,
                    "step_cost": step_cost / max(1, n_a),
                })

        obs = obs_next
        if term or trunc:
            break

    day_step_cost: dict[tuple[int, int], float] = {}
    for s in val_snaps:
        day_step_cost[(int(s["day_key"]), int(s["step"]))] = float(s["step_cost"])

    by_day: dict[int, list[int]] = {}
    for dk, st in sorted(day_step_cost.keys()):
        by_day.setdefault(dk, []).append(st)

    rem_cost_lookup: dict[tuple[int, int], float] = {}
    for dk, steps_list in by_day.items():
        cum = 0.0
        for st in reversed(steps_list):
            rem_cost_lookup[(dk, st)] = cum
            cum += day_step_cost[(dk, st)]

    val_X, val_y = [], []
    for i_s, s in enumerate(val_snaps):
        if i_s % 3 != 0:
            continue
        val_X.append(s["feat"])
        val_y.append(rem_cost_lookup.get((int(s["day_key"]), int(s["step"])), 0.0))

    rX = np.vstack(res_X) if res_X else np.zeros((0, 14), dtype=np.float64)
    ry = np.concatenate(res_y) if res_y else np.zeros(0, dtype=np.float64)
    vX = np.vstack(val_X) if val_X else np.zeros((0, 18), dtype=np.float64)
    vy = np.asarray(val_y, dtype=np.float64) if val_y else np.zeros(0, dtype=np.float64)

    if prior_X_snap is not None:
        pX = prior_X_snap
        py = np.column_stack([
            np.clip(np.log(np.maximum(pol.u_ext, 1e-6) / np.maximum(u_ext_init, 1e-6)), -0.35, 0.35),
            np.clip(np.log(np.maximum(pol.c_mass, 1e-6) / np.maximum(c_mass_init, 1e-6)), -0.35, 0.35),
        ]).astype(np.float64)
    else:
        pX = np.zeros((0, 8), dtype=np.float64)
        py = np.zeros((0, 2), dtype=np.float64)

    return {
        "rX": rX,
        "ry": ry,
        "rb": np.full(len(ry), b_id, dtype=np.int32),
        "vX": vX,
        "vy": vy,
        "vb": np.full(len(vy), b_id, dtype=np.int32),
        "pX": pX,
        "py": py,
        "pb": np.full(len(py), b_id, dtype=np.int32),
        "mae2": float(np.mean(err_2st)) if err_2st else 0.0,
        "sc": sc,
    }


def build_trajectory_datasets(
    out_dir: Path,
    policy_path: Path,
    n_steps: int,
    workers: int,
    extra_scenarios: list[str],
) -> tuple[Path, Path, Path]:
    """Collect residual, terminal value, and prior datasets across training scenarios."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not policy_path.exists():
        raise FileNotFoundError(f"Trajectory collector policy not found: {policy_path}")

    tasks: list[tuple[str, int, dict[str, float], str]] = [
        (sc, n_steps, tune, str(policy_path)) for sc, tune in DEFAULT_TRAJ_TASKS
    ]
    for sc in extra_scenarios:
        tasks.append((sc, n_steps, {}, str(policy_path)))

    rXs, rys, rbs = [], [], []
    vXs, vys, vbs = [], [], []
    pXs, pys, pbs = [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_run_trajectory, tasks):
            rXs.append(res["rX"])
            rys.append(res["ry"])
            rbs.append(res["rb"])
            vXs.append(res["vX"])
            vys.append(res["vy"])
            vbs.append(res["vb"])
            pXs.append(res["pX"])
            pys.append(res["py"])
            pbs.append(res["pb"])
            print(
                f"[TRAJ] {res['sc']:38s} -> res={len(res['ry']):5d}, "
                f"val={len(res['vy']):5d}, pri={len(res['py']):3d} | mae2={res['mae2']:.4f}K",
                flush=True,
            )

    res_path = out_dir / "residual_dataset.npz"
    val_path = out_dir / "value_dataset.npz"
    pri_path = out_dir / "prior_dataset.npz"
    np.savez_compressed(
        res_path,
        X=np.vstack(rXs),
        y=np.concatenate(rys),
        building_id=np.concatenate(rbs),
    )
    np.savez_compressed(
        val_path,
        X=np.vstack(vXs),
        y=np.concatenate(vys),
        building_id=np.concatenate(vbs),
    )
    np.savez_compressed(
        pri_path,
        X=np.vstack(pXs),
        Y=np.vstack(pys),
        building_id=np.concatenate(pbs),
    )
    print(
        f"[TRAJ] Saved {res_path} ({sum(len(x) for x in rys)} rows), "
        f"{val_path} ({sum(len(x) for x in vys)} rows), "
        f"{pri_path} ({sum(len(x) for x in pys)} rows)",
        flush=True,
    )
    return res_path, val_path, pri_path


def parse_args() -> argparse.Namespace:
    v11_default = ML_SUBMISSIONS_DIR / "v_11.py"
    default_pol = v11_default if v11_default.exists() else DEFAULT_POLICY_PATH
    parser = argparse.ArgumentParser(
        description="Collect offline ML datasets from weather CSVs and training scenarios."
    )
    parser.add_argument("--oat-only", action="store_true", help="Collect only oat_dataset.npz")
    parser.add_argument(
        "--traj-only",
        action="store_true",
        help="Collect only residual, value, and prior datasets",
    )
    parser.add_argument(
        "--steps", type=int, default=1728, help="Simulation steps per scenario (default: 1728 = 6 days)"
    )
    parser.add_argument(
        "--workers", type=int, default=2, help="Parallel worker processes (default: 2)"
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=default_pol,
        help=f"Policy file used to roll out trajectories (default: {default_pol})",
    )
    parser.add_argument(
        "--extra-scenarios",
        nargs="*",
        default=[],
        help="Optional extra scenarios (e.g. ml/gen_scenarios/building_0500/fairbanks_2)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help=f"Output artifacts directory (default: {ARTIFACTS_DIR})",
    )
    parser.add_argument(
        "--force", action="store_true", help="Rebuild datasets even if files already exist"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.oat_only and args.traj_only:
        raise ValueError("Cannot pass both --oat-only and --traj-only")

    t0 = time.perf_counter()
    if not args.traj_only:
        oat_path = args.out_dir / "oat_dataset.npz"
        if args.force or not oat_path.exists():
            build_oat_dataset(args.out_dir)
        else:
            print(f"[OAT] Skipping existing {oat_path} (pass --force to rebuild)", flush=True)

    if not args.oat_only:
        res_path = args.out_dir / "residual_dataset.npz"
        val_path = args.out_dir / "value_dataset.npz"
        pri_path = args.out_dir / "prior_dataset.npz"
        if args.force or not res_path.exists() or not val_path.exists() or not pri_path.exists():
            build_trajectory_datasets(
                out_dir=args.out_dir,
                policy_path=args.policy,
                n_steps=args.steps,
                workers=args.workers,
                extra_scenarios=args.extra_scenarios,
            )
        else:
            print(
                f"[TRAJ] Skipping existing {res_path}, {val_path}, {pri_path} (pass --force to rebuild)",
                flush=True,
            )

    print(f"[DONE] Finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
