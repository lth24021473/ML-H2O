"""Unit tests verifying frozen baseline manifest integrity and hashes."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl import DEFAULT_FROZEN_BASELINES_PATH
from submissions.registry import compute_sha256, load_policy_module, load_registry


class FrozenBaselinesTests(unittest.TestCase):
    def test_frozen_baseline_hashes_and_default_configs_match_live_sources(self):
        manifest = json.loads(DEFAULT_FROZEN_BASELINES_PATH.read_text(encoding="utf-8"))
        reg = load_registry(verify_paths=True, verify_hashes=True)
        reg_by_id = {e["id"]: e for e in reg["policies"]}

        expected_ids = {"pid_water", "v_7", "v_9", "v_10"}
        self.assertEqual(set(manifest["baselines"].keys()), expected_ids)

        for pid, entry in manifest["baselines"].items():
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), f"Missing baseline source: {path}")
            actual_sha = compute_sha256(path, normalize_eol=True)
            self.assertEqual(
                actual_sha,
                entry["source_sha256"],
                f"Frozen baseline {pid} SHA-256 mismatch!",
            )
            if entry["source_type"] == "registered_submission":
                self.assertIn(pid, reg_by_id)
                self.assertEqual(actual_sha, reg_by_id[pid]["source_sha256"])
                mod = load_policy_module(pid)
                self.assertEqual(mod._TUNE_DEFAULTS, entry["default_config"])


if __name__ == "__main__":
    unittest.main()
