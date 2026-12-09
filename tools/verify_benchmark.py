"""Cross-check the compact runner against the repository's original evaluator."""

import argparse
import math
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["MPLCONFIGDIR"] = str(ROOT / "results/.matplotlib")
os.environ["NUMBA_CACHE_DIR"] = str(ROOT / "results/.numba")

import numpy as np
from smart_buildings import evaluate
from benchmark_versions import digest, policy_source, run_one, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="building_train_8/atlanta_1")
    parser.add_argument("--policy", default="v_7")
    parser.add_argument("--steps", type=int, default=576)
    parser.add_argument("--seed", type=int, default=17321)
    parser.add_argument("--output", type=Path, default=ROOT / "results/verification")
    args = parser.parse_args(argv)

    scenario = args.scenario
    output = args.output.resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    # Plotting is the only disabled step in the original evaluator.
    evaluate.save_charts = lambda *args, **kwargs: None
    official = evaluate.evaluate_policy_for_config(
        scenario_results_dir=output / "official" / scenario,
        input_dir=ROOT / "smart_buildings/training_scenarios" / scenario,
        policy_key=args.policy,
        policy_class=evaluate.POLICY_MAP[args.policy],
        num_steps=args.steps,
    )
    compact = run_one({
        "policy": args.policy,
        "scenario": scenario,
        "steps": args.steps,
        "seed": args.seed,
        "source_sha256": digest(policy_source(args.policy)),
        "tuning": "{}",
        "summary_path": str(output / "compact/summary.json"),
    })
    assert math.isclose(official["total_reward"], compact["total_reward"], abs_tol=1e-10)
    assert abs(official["total_reward"]) > 0
    assert compact["diagnostic"]["occupied_steps"] > 0
    write_json(output / "equivalence.json", {
        "scenario": scenario, "policy": args.policy, "steps": args.steps, "seed": args.seed,
        "original_evaluator_reward": official["total_reward"],
        "compact_runner_reward": compact["total_reward"],
        "absolute_difference": abs(official["total_reward"] - compact["total_reward"]),
        "passed": True,
    })
    print("Original evaluator and compact runner rewards match.", flush=True)


if __name__ == "__main__":
    main()
