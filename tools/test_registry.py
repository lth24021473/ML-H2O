"""Tests for the unified submission registry, discovery, and validation rules."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submissions.registry import (
    DEFAULT_REGISTRY_PATH,
    RegistryError,
    discover_policy_map,
    list_policy_ids,
    load_policy_class,
    load_registry,
    resolve_policy_path,
    resolve_tuning_var,
    verify_registry_hashes,
)


class RegistryValidationTests(unittest.TestCase):
    def test_live_registry_hashes_and_historical_ids(self):
        hashes = verify_registry_hashes()
        expected_canonical = {f"v_{i}" for i in range(1, 11)} | {
            "v_8_mixing",
            "v_9_bank",
            "v_9_model",
            "v_9_night",
            "v_9_pulse",
            "v_9_schedule",
            "v_9_temper",
            "v_9_water",
        }
        self.assertEqual(set(hashes.keys()), expected_canonical)
        self.assertEqual(set(list_policy_ids()), expected_canonical)

        # Verify V8-ML and V8-mixing are distinct policies with distinct files & hashes
        self.assertNotEqual(resolve_policy_path("v_8"), resolve_policy_path("v_8_mixing"))
        self.assertNotEqual(hashes["v_8"], hashes["v_8_mixing"])

        # Verify historical aliases resolve properly without silent fallback
        self.assertEqual(resolve_policy_path("v8_ml"), resolve_policy_path("v_8"))
        for alias in ("v10_phys", "v10_oat", "v10_oat_bank", "v10_res", "v10_val", "v10_all"):
            self.assertEqual(resolve_policy_path(alias), resolve_policy_path("v_10"))
            self.assertEqual(resolve_tuning_var(alias), "V10_TUNE")

    def test_best_trackers_do_not_claim_unverified_best(self):
        reg = load_registry()
        for key in ("best_physics", "best_ml", "best_rl", "best_hybrid", "best_overall"):
            self.assertIn(key, reg["best_trackers"])
            self.assertIsNone(reg["best_trackers"][key]["policy_id"])

    def test_unknown_policy_raises_without_fallback(self):
        with self.assertRaises(RegistryError):
            resolve_policy_path("nonexistent_policy_xyz")
        with self.assertRaises(RegistryError):
            load_policy_class("nonexistent_policy_xyz")

    def test_invalid_json_raises_registry_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "registry.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(RegistryError):
                load_registry(bad, repo_root=Path(tmp))

    def test_duplicate_policy_id_raises_registry_error(self):
        data = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
        data["policies"].append(dict(data["policies"][0]))
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "registry.json"
            reg.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(RegistryError) as ctx:
                load_registry(reg, repo_root=ROOT)
            self.assertIn("Duplicate policy id", str(ctx.exception))

    def test_missing_path_raises_registry_error(self):
        data = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
        data["policies"][0]["path"] = "submissions/does_not_exist.py"
        with tempfile.TemporaryDirectory() as tmp:
            reg = Path(tmp) / "registry.json"
            reg.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(RegistryError) as ctx:
                load_registry(reg, repo_root=ROOT)
            self.assertIn("does not exist", str(ctx.exception))

    def test_invalid_transfer_policy_interface_raises_registry_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            bad_pol = tmp_root / "bad_policy.py"
            bad_pol.write_text("class NotTransferPolicy:\n    pass\n", encoding="utf-8")
            reg_data = {
                "schema_version": 1,
                "best_trackers": {
                    k: {"policy_id": None}
                    for k in ("best_physics", "best_ml", "best_rl", "best_hybrid", "best_overall")
                },
                "aliases": {},
                "policies": [
                    {
                        "id": "bad_p",
                        "path": "bad_policy.py",
                        "category": "experimental",
                        "method": "test",
                        "parent": None,
                        "key_changes": "test",
                        "source_sha256": "0" * 64,
                        "source_commit": "test",
                        "status": "Experimental",
                        "benchmark_evidence": {},
                    }
                ],
            }
            reg_file = tmp_root / "registry.json"
            reg_file.write_text(json.dumps(reg_data), encoding="utf-8")
            with self.assertRaises(RegistryError) as ctx:
                load_policy_class("bad_p", registry_path=reg_file, repo_root=tmp_root)
            self.assertIn("TransferPolicy", str(ctx.exception))

            # Missing get_action method
            bad_pol.write_text(
                "class TransferPolicy:\n    def __init__(self, m, s): pass\n",
                encoding="utf-8",
            )
            with self.assertRaises(RegistryError) as ctx2:
                load_policy_class("bad_p", registry_path=reg_file, repo_root=tmp_root)
            self.assertIn("get_action", str(ctx2.exception))

    def test_discover_policy_map_loads_all_policies(self):
        pmap = discover_policy_map()
        for i in range(1, 11):
            self.assertIn(f"v_{i}", pmap)
        self.assertIn("v_8_mixing", pmap)
        self.assertIn("v_9_bank", pmap)

    def test_evaluate_policy_map_and_tool_resolvers(self):
        from smart_buildings import evaluate
        import ml
        tools_dir = str(ROOT / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import benchmark_versions
        import build_v10

        for i in range(1, 11):
            self.assertIn(f"v_{i}", evaluate.POLICY_MAP)
        self.assertIn("v_8_mixing", evaluate.POLICY_MAP)
        self.assertIn("v8_ml", evaluate.POLICY_MAP)
        self.assertIs(evaluate.POLICY_MAP["v8_ml"], evaluate.POLICY_MAP["v_8"])
        for exp_id in (
            "v_9_bank", "v_9_model", "v_9_night", "v_9_pulse",
            "v_9_schedule", "v_9_temper", "v_9_water",
        ):
            self.assertIn(exp_id, evaluate.POLICY_MAP)

        # Benchmark resolver
        for pid in ("v_1", "v_7", "v_8", "v_8_mixing", "v_9", "v_10", "v8_ml", "v10_oat_bank"):
            self.assertTrue(benchmark_versions.policy_source(pid).is_file())
        self.assertEqual(benchmark_versions.policy_source("v8_ml"), resolve_policy_path("v_8"))
        self.assertEqual(benchmark_versions.tuning_variable("v10_oat_bank"), "V10_TUNE")

        # ML & V10 build paths
        self.assertEqual(ml.DEFAULT_POLICY_PATH, resolve_policy_path("v_7"))
        self.assertEqual(ml.ML_SUBMISSIONS_DIR, ROOT / "submissions" / "hybrid" / "physics_ml")
        self.assertEqual(build_v10.V9, resolve_policy_path("v_9"))
        self.assertEqual(build_v10.V8_ML, resolve_policy_path("v_8"))
        self.assertEqual(build_v10.OUTPUT, resolve_policy_path("v_10"))


if __name__ == "__main__":
    unittest.main()
