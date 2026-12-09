"""Cross-check the compact runner against the repository's original evaluator."""

import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / "results/.matplotlib")
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "results/.numba")

import numpy as np
from smart_buildings import evaluate
from benchmark_versions import run_one, write_json


def main():
    scenario = "building_train_8/atlanta_1"
    output = ROOT / "results/verification"
    random.seed(17321)
    np.random.seed(17321)
    # Plotting is the only disabled step in the original evaluator.
    evaluate.save_charts = lambda *args, **kwargs: None
    official = evaluate.evaluate_policy_for_config(
        scenario_results_dir=output / "official" / scenario,
        input_dir=ROOT / "smart_buildings/training_scenarios" / scenario,
        policy_key="v_7", policy_class=evaluate.POLICY_MAP["v_7"], num_steps=576,
    )
    compact = run_one({"policy": "v_7", "scenario": scenario, "steps": 576,
                       "seed": 17321, "summary_path": str(output / "compact/summary.json")})
    assert math.isclose(official["total_reward"], compact["total_reward"], abs_tol=1e-10)
    assert abs(official["total_reward"]) > 0
    assert compact["diagnostic"]["occupied_steps"] > 0
    write_json(output / "equivalence.json", {
        "scenario": scenario, "steps": 576,
        "original_evaluator_reward": official["total_reward"],
        "compact_runner_reward": compact["total_reward"],
        "absolute_difference": abs(official["total_reward"] - compact["total_reward"]),
        "passed": True,
    })
    print("Original evaluator and compact runner rewards match.", flush=True)


if __name__ == "__main__":
    main()
