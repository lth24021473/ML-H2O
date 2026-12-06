"""Out-of-sample holdout ablation & OOD integrity runner for v_8, v_9, v_10."""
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

from ml import ARTIFACTS_DIR, DEFAULT_POLICY_PATH, ML_SUBMISSIONS_DIR
from ml.benchmarks import (
    BENCHMARKS_MD,
    SCENARIO_SHORT_MAP,
    compare_against_md,
    load_benchmark_table,
    upsert_benchmark_row,
)

HOLDOUT_SCENARIOS = [
    "building_train_7/fairbanks_7",
    "building_train_7/phoenix_3",
    "building_train_8/denver_6",
    "building_train_8/atlanta_1",
]

V9_ABLATION_SCENARIOS = HOLDOUT_SCENARIOS + ["building_train_1/fairbanks_1"]

FULL_8640_SCENARIOS = [
    "building_train_7/fairbanks_7",
    "building_train_7/phoenix_3",
    "building_train_8/fairbanks_8",
    "building_train_8/denver_6",
]


def _load_policy(path_str: str, tag: str):
    spec = importlib.util.spec_from_file_location(f"pol_{tag}_{os.getpid()}", path_str)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TransferPolicy


def _set_tune_env(pol_path: str, tune: dict) -> None:
    for var in ("V7_TUNE", "V8_TUNE", "V9_TUNE", "V10_TUNE", "V11_TUNE"):
        os.environ.pop(var, None)
    name = Path(pol_path).name
    if name == "v_7.py":
        os.environ["V7_TUNE"] = json.dumps(tune)
    elif name == "v_8.py":
        os.environ["V8_TUNE"] = json.dumps(tune)
    elif name == "v_9.py":
        os.environ["V9_TUNE"] = json.dumps(tune)
    elif name == "v_10.py":
        os.environ["V10_TUNE"] = json.dumps(tune)
    elif name == "v_11.py":
        os.environ["V11_TUNE"] = json.dumps(tune)


def _eval_one(task: tuple[str, str, dict, str, int]) -> dict:
    pol_path, cfg_name, tune, sc, n_steps = task
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _set_tune_env(pol_path, tune)

    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    cls = _load_policy(pol_path, cfg_name)
    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / sc
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    pol = cls(meta, spec)
    obs, _ = env.reset()

    tot = c_tot = e_tot = g_tot = 0.0
    t_pol = 0.0
    steps = 0
    for _ in range(n_steps):
        t0 = time.perf_counter()
        raw = pol.get_action(obs)
        t_pol += time.perf_counter() - t0
        c_act = raw["continuous_action"]
        d_act = raw["discrete_action"]
        assert np.all(np.isfinite(c_act)) and np.all(np.isfinite(d_act)), (
            f"Non-finite action in {cfg_name} on {sc}"
        )
        act = validate_action(raw, spec)
        obs, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        tot += abs(float(rr.agent_reward_value))
        c_tot += float(rr.productivity_weight) * abs(float(rr.normalized_productivity_regret))
        e_tot += float(rr.energy_cost_weight) * abs(float(rr.normalized_energy_cost))
        g_tot += float(rr.carbon_emission_weight) * abs(float(rr.normalized_carbon_emission))
        steps += 1
        if term or trunc:
            break

    return {
        "cfg": cfg_name,
        "sc": sc,
        "steps": steps,
        "score": tot / steps,
        "C": c_tot / steps,
        "E": e_tot / steps,
        "G": g_tot / steps,
        "ms_step": 1000.0 * t_pol / max(1, steps),
    }


def _run_ood_one(pol_path: Path, label: str, tune: dict, n_steps: int) -> dict:
    from absl import logging

    logging.set_verbosity(logging.ERROR)
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    ood_gin = PROJECT_ROOT / "scratch" / "ood_minneapolis_ashp" / "config.gin"
    meta_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_1" / "atlanta_2"
    if not ood_gin.exists():
        raise FileNotFoundError(f"OOD config not found: {ood_gin}")

    _set_tune_env(str(pol_path), tune)
    cls = _load_policy(str(pol_path), f"ood_{label}")
    env = load_hybrid_environment(ood_gin)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, meta_dir)
    spec = env.action_spec()
    pol = cls(meta, spec)
    obs, _ = env.reset()

    tot = c_tot = e_tot = g_tot = 0.0
    t_pol = 0.0
    ashp_step = None
    steps = 0
    for k in range(n_steps):
        t0 = time.perf_counter()
        raw = pol.get_action(obs)
        t_pol += time.perf_counter() - t0
        if pol.is_ashp and ashp_step is None:
            ashp_step = k
        assert np.all(np.isfinite(raw["continuous_action"])) and np.all(
            np.isfinite(raw["discrete_action"])
        ), f"Non-finite OOD action in {label}"
        act = validate_action(raw, spec)
        obs, _, term, trunc, _ = env.step(act)
        _, rr = env.get_reward_info_and_response()
        tot += abs(float(rr.agent_reward_value))
        c_tot += float(rr.productivity_weight) * abs(float(rr.normalized_productivity_regret))
        e_tot += float(rr.energy_cost_weight) * abs(float(rr.normalized_energy_cost))
        g_tot += float(rr.carbon_emission_weight) * abs(float(rr.normalized_carbon_emission))
        steps += 1
        if term or trunc:
            break

    return {
        "cfg": label,
        "sc": "ood_minneapolis_ashp",
        "steps": steps,
        "score": tot / steps,
        "C": c_tot / steps,
        "E": e_tot / steps,
        "G": g_tot / steps,
        "ms_step": 1000.0 * t_pol / max(1, steps),
        "is_ashp": bool(pol.is_ashp),
        "ashp_step": ashp_step,
    }


_CACHE_NAME_MAP = {
    "v8_base": "v_8",
    "v9_final": "v_9",
    "v10_final": "v_10",
}


def _cached_cfg_rows(
    cname: str, scenarios: list[str], suite: str | None, md_path: Path
) -> dict[str, dict] | None:
    if not suite:
        return None
    md_key = _CACHE_NAME_MAP.get(cname, cname)
    rows = load_benchmark_table(suite, md_path=md_path)
    entry = rows.get(md_key)
    if not entry or not entry.get("scenarios"):
        return None
    sc_scores = entry["scenarios"]
    if not all(SCENARIO_SHORT_MAP.get(sc, sc.split("/")[-1]) in sc_scores for sc in scenarios):
        return None
    out: dict[str, dict] = {}
    for sc in scenarios:
        short = SCENARIO_SHORT_MAP.get(sc, sc.split("/")[-1])
        out[sc] = {
            "cfg": cname,
            "sc": sc,
            "steps": 8640 if suite == "30d" else 2016,
            "score": float(sc_scores[short]),
            "C": float(entry["C"]) if entry.get("C") is not None else 0.0,
            "E": float(entry["E"]) if entry.get("E") is not None else 0.0,
            "G": float(entry["G"]) if entry.get("G") is not None else 0.0,
            "ms_step": float(entry["ms_step"]) if entry.get("ms_step") is not None else 0.0,
            "cached_from_md": True,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unseen-holdout ML ablation & benchmark comparisons.")
    parser.add_argument("--mode", choices=("v8", "v9", "v10", "full8640", "single"), default="v8")
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--ood-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--ood-check", action="store_true")
    parser.add_argument("--v7", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--v8", type=Path, default=ML_SUBMISSIONS_DIR / "v_8.py")
    parser.add_argument("--v9", type=Path, default=ML_SUBMISSIONS_DIR / "v_9.py")
    parser.add_argument("--v10", type=Path, default=ML_SUBMISSIONS_DIR / "v_10.py")
    parser.add_argument("--policy", type=Path, default=None, help="Target policy path for --mode single.")
    parser.add_argument("--name", type=str, default=None, help="Version name for --mode single (default: stem).")
    parser.add_argument("--suite", choices=("7d", "30d"), default="30d", help="Scenario suite for --mode single.")
    parser.add_argument("--tune", type=str, default="{}", help="JSON tune dict for --mode single.")
    parser.add_argument("--record", action="store_true", help="Record result into docs/BENCHMARKS.md.")
    parser.add_argument("--note", type=str, default="", help="Optional note when --record is used.")
    parser.add_argument("--benchmarks-md", type=Path, default=BENCHMARKS_MD)
    parser.add_argument("--no-cache-baselines", action="store_true", help="Force re-running old baselines.")
    parser.add_argument("--scenarios", type=str, default="", help="Comma-separated scenario IDs for --mode single.")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "v8":
        scenarios = HOLDOUT_SCENARIOS
        configs = [
            (str(args.v7), "v7_base", {}),
            (str(args.v8), "v8_ml_oat", {"use_ml_oat": 1, "use_ml_res": 0, "use_ml_val": 0}),
            (str(args.v8), "v8_ml_res", {"use_ml_oat": 0, "use_ml_res": 1, "use_ml_val": 0}),
            (str(args.v8), "v8_ml_val", {"use_ml_oat": 0, "use_ml_res": 0, "use_ml_val": 1}),
            (str(args.v8), "v8_oat_res", {"use_ml_oat": 1, "use_ml_res": 1, "use_ml_val": 0}),
            (str(args.v8), "v8_all_ml", {"use_ml_oat": 1, "use_ml_res": 1, "use_ml_val": 1}),
        ]
        suite_name: str | None = None
        default_out = ARTIFACTS_DIR / "v8_ablation.json"
    elif args.mode == "v9":
        scenarios = V9_ABLATION_SCENARIOS
        configs = [
            (str(args.v8), "v8_base", {}),
            (str(args.v9), "v9_core", {}),
            (str(args.v9), "v9_mfloor_on", {"no_mfloor": 0}),
            (str(args.v9), "v9_no_drain", {"use_tank_drain": 0}),
            (str(args.v9), "v9_no_ood", {"ood_v9": 0}),
            (str(args.v9), "v9_fine_sh", {"use_fine_p": 1, "use_shoulder_opt": 1}),
        ]
        suite_name = "7d" if args.steps == 2016 else None
        default_out = ARTIFACTS_DIR / "v9_ablation.json"
    elif args.mode == "v10":
        scenarios = V9_ABLATION_SCENARIOS
        configs = [
            (str(args.v8), "v8_base", {}),
            (str(args.v9), "v9_final", {}),
            (str(args.v10), "v10_all", {}),
            (str(args.v10), "v10_res05", {"res_alpha": 0.5}),
            (str(args.v10), "v10_no_val", {"use_ml_val": 0}),
            (str(args.v10), "v10_no_prior", {"use_ml_prior": 0}),
        ]
        suite_name = "7d" if args.steps == 2016 else None
        default_out = ARTIFACTS_DIR / "v10_ablation.json"
    elif args.mode == "single":
        if args.policy is None:
            parser.error("--policy is required when --mode single")
        ver_name = args.name or args.policy.stem
        tune_dict = json.loads(args.tune)
        scenarios = V9_ABLATION_SCENARIOS if args.suite == "7d" else FULL_8640_SCENARIOS
        if args.scenarios.strip():
            scenarios = [s.strip().replace("\\", "/") for s in args.scenarios.split(",") if s.strip()]
        if args.suite == "30d" and args.steps == 2016:
            args.steps = 8640
        configs = [(str(args.policy), ver_name, tune_dict)]
        suite_name = args.suite if args.steps in (2016, 8640) else None
        default_out = ARTIFACTS_DIR / f"{ver_name}_{args.suite}.json"
        if args.scenarios.strip():
            # Custom selections are not comparable to the stored four/five-scenario suite means.
            suite_name = None
            default_out = ARTIFACTS_DIR / f"{ver_name}_{args.suite}_custom.json"
    else:  # full8640
        scenarios = FULL_8640_SCENARIOS
        configs = [
            (str(args.v8), "v8_base", {}),
            (str(args.v9), "v9_final", {}),
            (str(args.v10), "v10_final", {}),
        ]
        if args.steps == 2016:
            args.steps = 8640
        suite_name = "30d" if args.steps == 8640 else None
        default_out = ARTIFACTS_DIR / "full8640_comparison.json"

    out_path = args.out or default_out
    per_cfg: dict[str, dict[str, dict]] = {}
    tasks: list[tuple[str, str, dict, str, int]] = []
    for p, cname, tune in configs:
        cached = (
            None
            if (args.no_cache_baselines or args.mode == "single")
            else _cached_cfg_rows(cname, scenarios, suite_name, args.benchmarks_md)
        )
        if cached is not None:
            per_cfg[cname] = cached
            md_mean = float(np.mean([r["score"] for r in cached.values()]))
            print(
                f"[CACHE {cname:10s}] Loaded {len(cached)} scenarios from {args.benchmarks_md.name} "
                f"(mean={md_mean:.6f}; pass --no-cache-baselines to re-run)",
                flush=True,
            )
        else:
            tasks.extend((p, cname, tune, sc, args.steps) for sc in scenarios)

    t_start = time.perf_counter()
    if tasks:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            for res in ex.map(_eval_one, tasks):
                per_cfg.setdefault(res["cfg"], {})[res["sc"]] = res
                print(
                    f"[{res['cfg']:13s}] {res['sc']:28s} | score={res['score']:.6f} "
                    f"C={res['C']:.5f} E={res['E']:.5f} G={res['G']:.5f} | {res['ms_step']:.2f}ms",
                    flush=True,
                )

    summary = []
    base_mean = None
    if args.mode == "single" and suite_name:
        cached_rows = load_benchmark_table(suite_name, md_path=args.benchmarks_md)
        base_mean = (cached_rows.get("v_8") or {}).get("mean")

    print(
        f"\n=== {args.mode.upper()} SUMMARY ({len(scenarios)} scenarios, {args.steps} steps, "
        f"{time.perf_counter()-t_start:.1f}s) ===",
        flush=True,
    )
    for _, cname, tune in configs:
        rows = list(per_cfg[cname].values())
        m_score = float(np.mean([r["score"] for r in rows]))
        m_c = float(np.mean([r["C"] for r in rows]))
        m_e = float(np.mean([r["E"] for r in rows]))
        m_g = float(np.mean([r["G"] for r in rows]))
        m_ms = float(np.mean([r["ms_step"] for r in rows]))
        if base_mean is None:
            base_mean = m_score
        pct = 100.0 * (m_score - base_mean) / base_mean
        summary.append({
            "cfg": cname,
            "tune": tune,
            "mean_score": m_score,
            "pct_vs_base": pct,
            "mean_C": m_c,
            "mean_E": m_e,
            "mean_G": m_g,
            "mean_ms_step": m_ms,
        })
        print(
            f"{cname:13s}: mean={m_score:.6f} ({pct:+6.2f}%) | "
            f"C={m_c:.5f} E={m_e:.5f} G={m_g:.5f} | {m_ms:.2f}ms/st",
            flush=True,
        )

    if args.mode == "single" and suite_name:
        target_row = summary[0]
        sc_map = {sc: r["score"] for sc, r in per_cfg[target_row["cfg"]].items()}
        print(
            "\n"
            + compare_against_md(
                suite_name,
                target_row["cfg"],
                target_row["mean_score"],
                sc_scores=sc_map,
                md_path=args.benchmarks_md,
            ),
            flush=True,
        )

    ood_results = {}
    if args.ood_check:
        if args.mode == "single":
            best_row = summary[0]
            best_p = Path(configs[0][0])
            ood_best = _run_ood_one(best_p, best_row["cfg"], best_row["tune"], args.ood_steps)
            ood_results = {best_row["cfg"]: ood_best}
            ood_cached = (
                {}
                if (args.no_cache_baselines or args.ood_steps != 1000)
                else load_benchmark_table("ood1000", md_path=args.benchmarks_md)
            )
            base_ood_entry = ood_cached.get("v_8")
            if base_ood_entry and base_ood_entry.get("score"):
                ood_results["v_8 (cached)"] = base_ood_entry
                pct_ood = 100.0 * (ood_best["score"] - float(base_ood_entry["score"])) / float(base_ood_entry["score"])
                print(
                    f"\n[OOD {args.ood_steps}st] v_8(md)={float(base_ood_entry['score']):.6f} -> "
                    f"{best_row['cfg']}={ood_best['score']:.6f} ({pct_ood:+.2f}%) | "
                    f"ashp={ood_best['is_ashp']}@{ood_best['ashp_step']}",
                    flush=True,
                )
                print(
                    compare_against_md("ood1000", best_row["cfg"], ood_best["score"], md_path=args.benchmarks_md),
                    flush=True,
                )
            else:
                print(
                    f"\n[OOD {args.ood_steps}st] {best_row['cfg']}={ood_best['score']:.6f} | "
                    f"ashp={ood_best['is_ashp']}@{ood_best['ashp_step']}",
                    flush=True,
                )
        else:
            base_cfg = configs[0]
            best_row = min(summary[1:], key=lambda r: r["mean_score"])
            best_p = Path(next(p for p, c, _ in configs if c == best_row["cfg"]))
            ood_cached = (
                {}
                if (args.no_cache_baselines or args.ood_steps != 1000)
                else load_benchmark_table("ood1000", md_path=args.benchmarks_md)
            )
            base_md_key = _CACHE_NAME_MAP.get(base_cfg[1], base_cfg[1])
            if base_md_key in ood_cached and ood_cached[base_md_key].get("score"):
                ood_base = ood_cached[base_md_key]
            else:
                ood_base = _run_ood_one(Path(base_cfg[0]), base_cfg[1], {}, args.ood_steps)
            ood_best = _run_ood_one(best_p, best_row["cfg"], best_row["tune"], args.ood_steps)
            ood_results = {base_cfg[1]: ood_base, best_row["cfg"]: ood_best}
            pct_ood = 100.0 * (ood_best["score"] - float(ood_base["score"])) / float(ood_base["score"])
            print(
                f"\n[OOD {args.ood_steps}st] {base_cfg[1]}={float(ood_base['score']):.6f} -> "
                f"{best_row['cfg']}={ood_best['score']:.6f} ({pct_ood:+.2f}%) | "
                f"ashp={ood_best['is_ashp']}@{ood_best['ashp_step']}",
                flush=True,
            )

    if args.record and suite_name:
        if args.mode == "single":
            rec_row = summary[0]
            ver = rec_row["cfg"]
            upsert_benchmark_row(
                suite_name,
                ver,
                {
                    "mean": rec_row["mean_score"],
                    "C": rec_row["mean_C"],
                    "E": rec_row["mean_E"],
                    "G": rec_row["mean_G"],
                    "ms_step": rec_row["mean_ms_step"],
                    "scenarios": {sc: r["score"] for sc, r in per_cfg[ver].items()},
                    "note": args.note or f"Recorded from {args.policy.name}",
                },
                md_path=args.benchmarks_md,
            )
            if args.ood_check and args.ood_steps == 1000 and ver in ood_results:
                ob = ood_results[ver]
                upsert_benchmark_row(
                    "ood1000",
                    ver,
                    {
                        "score": ob["score"],
                        "C": ob["C"],
                        "E": ob["E"],
                        "G": ob["G"],
                        "ashp": f"{ob['is_ashp']}@{ob['ashp_step']}",
                        "ms_step": ob["ms_step"],
                        "note": args.note or f"Recorded from {args.policy.name}",
                    },
                    md_path=args.benchmarks_md,
                )
            print(f"Updated benchmark table -> {args.benchmarks_md}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"summary": summary, "per_scenario": per_cfg, "ood": ood_results}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved ablation -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
