"""Checks that partially completed sweeps cannot produce misleading comparisons."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from benchmark_versions import build_report, matches_job


class PairedComparisonTests(unittest.TestCase):
    def test_rejects_partial_or_stale_run(self):
        job = {"steps": 2016, "source_sha256": "current", "seed": 17321}
        result = {**job, "total_steps": 2016, "mean_loss": 0.01}
        self.assertTrue(matches_job(result, job))
        self.assertFalse(matches_job({**result, "total_steps": 288}, job))
        self.assertFalse(matches_job({**result, "source_sha256": "stale"}, job))
        self.assertFalse(matches_job({**result, "mean_loss": float("nan")}, job))

    def test_only_common_complete_scenarios_enter_score(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            jobs = []
            for policy, scenario, loss in (("v_1", "common", 0.04),
                                           ("v_2", "common", 0.02),
                                           ("v_1", "unpaired", 4.0)):
                path = output / policy / scenario / "summary.json"
                job = {"policy": policy, "scenario": scenario, "steps": 2016,
                       "summary_path": str(path)}
                jobs.append(job)
                path.parent.mkdir(parents=True)
                result = {**job, "total_steps": 2016, "mean_loss": loss,
                          **{key: 1.0 for key in ("comfort_loss", "energy_loss", "carbon_loss",
                                                "policy_ms", "policy_p95_ms")}}
                path.write_text(json.dumps(result), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                report = build_report(output, {"policies": ["v_1", "v_2"], "steps": 2016, "jobs": jobs})
            self.assertEqual(report["paired_scenarios"], ["common"])
            self.assertEqual(report["measurement"], "seven_day_screening")
            self.assertEqual(report["rows"][0]["mean_loss"], 0.04)
            self.assertEqual(report["rows"][1]["improvement_vs_v1_percent"], 50.0)
            self.assertEqual(report["rows"][0]["completed_scenarios"], 2)


if __name__ == "__main__":
    unittest.main()
