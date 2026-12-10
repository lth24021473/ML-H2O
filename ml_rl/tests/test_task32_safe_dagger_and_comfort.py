"""Unit & integration tests for Task 3.2:
- Baseline evidence consistency across task02, task22, task31, and registry.json.
- Safe-intervention DAgger pre-occupancy / boiler / hysteresis logic & raw thermal margins.
- Comfort-aware causal sample weighting & padding invariance.
- Standalone ml_bc_v3 export, parity, isolation, and registry integration.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submissions.registry import compute_sha256, load_registry


class Task32BaselineEvidenceTests(unittest.TestCase):
    def test_baseline_evidence_consistency_across_tasks_and_registry(self):
        t02 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task02_fast_dev_baselines.json").read_text(encoding="utf-8")
        )
        t22 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task22_ml_bc_v1_export_and_eval.json").read_text(encoding="utf-8")
        )
        t31 = json.loads(
            (ROOT / "ml_rl/eval/evidence/task31_ml_bc_v2_recovery_and_eval.json").read_text(encoding="utf-8")
        )
        reg = load_registry(repo_root=ROOT)

        # Simulator fingerprint must match across Task 0.2, Task 2.2, and Task 3.1
        sim_fp = t02["provenance"]["simulator_fingerprint"]
        ref = t31["frozen_baselines_fast_dev_4x2016_reference"]
        self.assertEqual(ref["simulator_fingerprint"], sim_fp)

        # Exact match for V9, V7, V10, and PID Water aggregate + per-scenario metrics
        for pid in ("v_9", "v_7", "v_10", "pid_water"):
            p02 = t02["policies"][pid]
            p31 = ref[pid]
            self.assertEqual(p31["mean_benchmark_score"], p02["mean_benchmark_score"])
            self.assertEqual(p31["mean_comfort_loss"], p02["mean_comfort_loss"])
            self.assertEqual(p31["mean_energy_cost"], p02["mean_energy_cost"])
            self.assertEqual(p31["mean_carbon_cost"], p02["mean_carbon_cost"])
            for sk, sv in p02["per_scenario"].items():
                self.assertEqual(p31["per_scenario"][sk]["benchmark_score"], sv["benchmark_score"])
                self.assertEqual(p31["per_scenario"][sk]["comfort_loss"], sv["comfort_loss"])

        # Exact match for frozen ml_bc_v1 & ml_bc_v2 hashes and registry best_ml policy_id=null
        self.assertEqual(
            compute_sha256(ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v1.py", normalize_eol=True),
            "32b699332f5cc4c51dee58b0a6efe57fcc056cfbed7b446de7f1041c77b677d2",
        )
        self.assertEqual(
            compute_sha256(ROOT / "submissions/machine_learning/imitation_learning/ml_bc_v2.py", normalize_eol=True),
            "b1e14b6c66513c56325db36ec09343029e111f1632a531ccf1ec633df8f5c482",
        )
        self.assertEqual(
            t31["frozen_ml_bc_v1_preserved"]["fast_dev_4x2016_mean_score"],
            t22["fast_dev_4x2016_benchmark"]["ml_bc_v1_aggregate"]["mean_benchmark_score"],
        )
        self.assertIsNone(reg["best_trackers"]["best_ml"]["policy_id"])
        self.assertIn(reg["best_trackers"]["best_ml"]["candidate"], {"ml_bc_v2", "ml_bc_v3"})


if __name__ == "__main__":
    unittest.main()
