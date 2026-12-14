"""Paired 8-scenario Dev Panel runner strictly inside {b1, b2, b4, b5} (ZERO holdout/gen7d/minneapolis)."""
from __future__ import annotations

import argparse
import concurrent.futures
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
from ml.eval_ablation import _eval_one

DEV_SCENARIOS: tuple[str, ...] = (
    "building_train_1/fairbanks_1",
    "building_train_2/fairbanks_2",
    "building_train_1/phoenix_5",
    "building_train_2/phoenix_6",
    "building_train_4/denver_2",
    "building_train_5/singapore_4",
    "building_train_4/fairbanks_4",
    "building_train_5/atlanta_6",
)
FORBIDDEN = ("building_train_7", "building_train_8", "gen_scenarios", "minneapolis")
for _sc in DEV_SCENARIOS:
    assert not any(bad in _sc for bad in FORBIDDEN), f"Holdout leakage in DEV_SCENARIOS: {_sc}"


def run_dev_config(
    policy_path: Path,
    cfg_name: str,
    tune: dict,
    steps: int = 2016,
    workers: int = 6,
) -> dict[str, dict]:
    tasks = [(str(policy_path), cfg_name, tune, sc, steps) for sc in DEV_SCENARIOS]
    rows: dict[str, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        for res in ex.map(_eval_one, tasks):
            rows[res["sc"]] = res
    return rows


def summarize_paired(cfg_name: str, rows: dict[str, dict], base_rows: dict[str, dict]) -> dict:
    scs = list(DEV_SCENARIOS)
    scores = [rows[s]["score"] for s in scs]
    base_scores = [base_rows[s]["score"] for s in scs]
    pcts = [100.0 * (rows[s]["score"] - base_rows[s]["score"]) / max(base_rows[s]["score"], 1e-15) for s in scs]
    mean_s = float(np.mean(scores))
    mean_b = float(np.mean(base_scores))
    mean_pct = 100.0 * (mean_s - mean_b) / max(mean_b, 1e-15)
    wins = sum(1 for s in scs if rows[s]["score"] < base_rows[s]["score"] - 1e-12)
    worst_pct = float(max(pcts))
    dC = float(np.mean([rows[s]["C"] - base_rows[s]["C"] for s in scs]))
    dE = float(np.mean([rows[s]["E"] - base_rows[s]["E"] for s in scs]))
    dG = float(np.mean([rows[s]["G"] - base_rows[s]["G"] for s in scs]))
    ms_step = float(np.mean([rows[s]["ms_step"] for s in scs]))
    return {
        "cfg": cfg_name,
        "mean": mean_s,
        "pct": mean_pct,
        "wins": wins,
        "n": len(scs),
        "worst_pct": worst_pct,
        "C": float(np.mean([rows[s]["C"] for s in scs])),
        "E": float(np.mean([rows[s]["E"] for s in scs])),
        "G": float(np.mean([rows[s]["G"] for s in scs])),
        "dC": dC,
        "dE": dE,
        "dG": dG,
        "ms_step": ms_step,
        "per_sc": {
            s: {
                "score": rows[s]["score"],
                "pct": pcts[i],
                "C": rows[s]["C"],
                "E": rows[s]["E"],
                "G": rows[s]["G"],
                "ms_step": rows[s]["ms_step"],
            }
            for i, s in enumerate(scs)
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run paired 8-scenario Dev Panel for v_5/v_6.")
    p.add_argument("--policy", type=Path, default=ML_SUBMISSIONS_DIR / "v_5.py")
    p.add_argument("--base-cache", type=Path, default=ARTIFACTS_DIR / "v5_dev_base.json")
    p.add_argument("--refresh-base", action="store_true")
    p.add_argument("--configs", type=str, default="{}", help="JSON mapping cfg_name -> tune_dict")
    p.add_argument("--configs-file", type=Path, default=None)
    p.add_argument("--steps", type=int, default=2016)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.refresh_base or not args.base_cache.exists():
        print(f"[DEV V5] Running and caching baseline from {args.policy.name} on 8 Dev scenarios...", flush=True)
        base_rows = run_dev_config(args.policy, "v5_base", {}, steps=args.steps, workers=args.workers)
        args.base_cache.parent.mkdir(parents=True, exist_ok=True)
        args.base_cache.write_text(json.dumps(base_rows, indent=2), encoding="utf-8")
    else:
        base_rows = json.loads(args.base_cache.read_text(encoding="utf-8"))

    raw_cfgs = args.configs_file.read_text(encoding="utf-8") if args.configs_file else args.configs
    cfgs: dict[str, dict] = json.loads(raw_cfgs) if raw_cfgs.strip() else {}

    all_rows: dict[str, dict[str, dict]] = {"v5_base": base_rows}
    summaries: list[dict] = [summarize_paired("v5_base", base_rows, base_rows)]

    for cfg_name, tune in cfgs.items():
        tc0 = time.perf_counter()
        rows = run_dev_config(args.policy, cfg_name, tune, steps=args.steps, workers=args.workers)
        all_rows[cfg_name] = rows
        sm = summarize_paired(cfg_name, rows, base_rows)
        summaries.append(sm)
        print(
            f"  [DONE {cfg_name:18s}] mean={sm['mean']:.6f} ({sm['pct']:+.3f}%) | "
            f"wins={sm['wins']}/{sm['n']} | {time.perf_counter() - tc0:.1f}s",
            flush=True,
        )

    dt_all = time.perf_counter() - t0
    print(f"\n=== V5 DEV PANEL (8 training scenarios, {args.steps} steps, {dt_all:.1f}s) ===", flush=True)
    for sm in summaries:
        print(
            f"{sm['cfg']:20s} | mean={sm['mean']:.6f} ({sm['pct']:+.3f}%) | "
            f"wins={sm['wins']}/{sm['n']} worst={sm['worst_pct']:+.3f}% | "
            f"dC={sm['dC']:+.6f} dE={sm['dE']:+.6f} dG={sm['dG']:+.6f} | {sm['ms_step']:.2f}ms/st",
            flush=True,
        )
        if sm["cfg"] != "v5_base":
            sc_parts = [f"{s.split('/')[-1]}:{sm['per_sc'][s]['pct']:+.3f}%" for s in DEV_SCENARIOS]
            print("  " + " | ".join(sc_parts), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summaries": summaries, "rows": all_rows}, indent=2), encoding="utf-8")
        print(f"Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
