"""Check V10 feature compatibility and the physical fallback across warmup."""

import pathlib
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOOLS_DIR = pathlib.Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from test_v9_actions import make_fixture, make_observation
from ml.features import extract_oat_features_online, predict_linear_or_mlp
from submissions.registry import load_policy_module

v_9 = load_policy_module("v_9")
v_10 = load_policy_module("v_10")


class V10Tests(unittest.TestCase):
    def test_enabled_models_produce_valid_actions_after_warmup(self):
        metadata, spec = make_fixture(2, 5)
        with patch.dict(v_10._TUNE, use_ml_oat=1, use_ml_res=1, use_ml_val=1, oat_bank_only=0):
            policy = v_10.TransferPolicy(metadata, spec)
            for step in range(312):
                obs = make_observation(
                    metadata, hour=10.0 + step % 60 / 12,
                    zone_temperature=299.0 + np.sin(step / 24),
                    outside_temperature=302.0 + 6 * np.sin(step / 46),
                )
                action = policy.get_action(obs)
                for key, values in action.items():
                    self.assertEqual(values.shape, spec[key].shape)
                    self.assertEqual(values.dtype, spec[key].dtype)
                    self.assertTrue(np.all(np.isfinite(values)))
                    self.assertTrue(np.all(values >= spec[key].minimum))
                    self.assertTrue(np.all(values <= spec[key].maximum))
            self.assertIsNotNone(policy._oat_ml_delta)

    def test_disabled_models_match_v9_after_history_warmup(self):
        metadata, spec = make_fixture(2, 5)
        baseline = v_9.TransferPolicy(metadata, spec)
        with patch.dict(v_10._TUNE, use_ml_oat=0, use_ml_res=0, use_ml_val=0):
            candidate = v_10.TransferPolicy(metadata, spec)
            for step in range(312):
                hour = (step / 12 + 7) % 24
                obs = make_observation(
                    metadata, hour=hour, occupied=7 <= hour < 19,
                    zone_temperature=295 + 4 * np.sin(step / 29),
                    outside_temperature=295 + 12 * np.sin(step / 49),
                )
                expected = baseline.get_action(obs)
                actual = candidate.get_action(obs)
                for key in expected:
                    np.testing.assert_array_equal(actual[key], expected[key])

    def test_oat_matches_training_features_and_stays_causal(self):
        metadata, spec = make_fixture(1, 2)
        history = 295 + 6 * np.sin(np.arange(289) / 36) + np.arange(289) / 140
        hour = 10.5
        model = v_10._ML_MODELS["oat"]
        expected = predict_linear_or_mlp(
            extract_oat_features_online(history, history[-1], hour), model,
        )
        with patch.dict(v_10._TUNE, use_ml_oat=1, oat_bank_only=1, oat_alpha=1.0):
            policy = v_10.TransferPolicy(metadata, spec)
            policy.oat_hist_24h.extend(history[:-1])
            policy._update_ml_oat(hour - 1 / 12)
            self.assertIsNone(policy._oat_ml_delta)
            policy.oat_hist_24h.append(history[-1])
            policy._update_ml_oat(hour)
            np.testing.assert_allclose(policy._oat_ml_delta, expected)
            baseline = policy._forecast_oat_seq(history[-1], 320, 20.0)
            storage = policy._forecast_oat_seq(history[-1], 320, 20.0, for_storage=True)
            horizon_idx = model["horizons"].astype(int) - 1
            np.testing.assert_allclose(storage[horizon_idx] - history[-1], expected)
            np.testing.assert_array_equal(storage[287:], baseline[287:])


if __name__ == "__main__":
    unittest.main()
