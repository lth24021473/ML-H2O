"""Regression tests for independence of the V13 rollout objective."""

import unittest

import numpy as np

from ml_rl.eval.task16_trial import build_trial_source
from ml_rl.tests.test_representation_and_codec import _build_synthetic_building
from ml_rl.tests.test_v13_physics import _load_policy


class Task16TerminalTests(unittest.TestCase):
    def setUp(self):
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(1,))
        self.original = _load_policy(13).TransferPolicy(metadata, None)
        self.scope = {"__name__": "_task16_tests"}
        exec(build_trial_source(), self.scope)
        self.trial = self.scope["TransferPolicy"](metadata, None)

    def rollout(self, policy, starts, *, oat=263.0, cold=True, horizon=1):
        n_rows = len(starts)
        return policy._rollout_future_closed_loop(
            ta_start=np.asarray(starts, dtype=np.float64).reshape(n_rows, 1),
            tm_start=np.full((n_rows, 1), 292.0),
            n_roll=horizon, oat_seq=np.array([oat]), we_seq=np.array([1e-5]), wh_seq=np.array([2e-5]),
            water_temp_now=340.0, t_ret_est=296.0, ca_dt=np.array([1000.0]), cm_dt_z=np.array([1000.0]),
            tm_ref_z=np.array([292.0]), g_am_z=np.array([100.0]), g_m_eff_z=np.array([0.0]),
            gamma_m_z=np.array([0.0]), k_base_z=np.array([1000.0]), u_ext_z=np.array([0.0]),
            adj_sub=np.zeros((1, 1)), q_inter_ext_z=np.array([0.0]), q_int_z=np.array([20.0]),
            q_bias_z=np.array([0.0]), lo=np.array([289.0]), hi=np.array([301.0]),
            t_lo=np.array([290.0]), t_hi=np.array([300.0]), ow=np.array([1.0]),
            rem_occ_steps=8, is_comfort=True, is_cold_all_day=cold,
        )

    def test_frozen_v13_other_row_duplicate_changes_objective(self):
        pair, water = self.rollout(self.original, [294.0, 298.0])
        repeated, repeated_water = self.rollout(self.original, [294.0, 298.0, 298.0])
        self.assertGreater(pair[0], repeated[0])
        np.testing.assert_array_equal(water, repeated_water[:2])
        for rows, wants_free in (([294.0, 298.0], True), ([294.0, 298.0, 298.0], False)):
            observed, _ = self.rollout(self.trial, rows)
            np.testing.assert_array_equal(observed, self.rollout(self.original, rows)[0])
            self.assertEqual(self.scope["_TASK16_TRACE"][-1]["shared_flag"], wants_free)

    def test_rowwise_same_objective_alone_added_repeated_and_permuted(self):
        self.scope["_TASK16_VARIANT"] = "rowwise"
        for cold in (True, False):
            for symmetric in (0, 1):
                with self.subTest(cold=cold, symmetric=symmetric):
                    self.scope["_TUNE"]["sym_bank_v9"] = symmetric
                    pair, pair_water = self.rollout(self.trial, [294.0, 298.0], cold=cold)
                    for values, index in (
                        ([294.0], [0]),
                        ([298.0], [1]),
                        ([294.0, 298.0, 298.0], [0, 1, 1]),
                        ([298.0, 294.0], [1, 0]),
                    ):
                        future, water = self.rollout(self.trial, values, cold=cold)
                        self.assertTrue(np.all(np.isfinite(future)))
                        np.testing.assert_array_equal(future, pair[index])
                        np.testing.assert_array_equal(water, pair_water[index])

                    # Adding a row with large band deviation also exercises
                    # the batch-wide comfort fast path in the frozen rollout.
                    extended, _ = self.rollout(self.trial, [294.0, 298.0, 315.0], cold=cold)
                    np.testing.assert_array_equal(extended[:2], pair)

    def test_standalone_patch_has_exact_noop_when_all_flags_agree(self):
        scope = {"__name__": "_task16_uninstrumented"}
        exec(build_trial_source(instrument=False), scope)
        metadata, _ = _build_synthetic_building(num_ahus=1, zones_per_ahu=(1,))
        pure_trial = scope["TransferPolicy"](metadata, None)
        for oat, horizon in ((280.0, 1), (263.0, 0)):
            reference = self.rollout(self.original, [294.0, 298.0], oat=oat, horizon=horizon)
            trial = self.rollout(pure_trial, [294.0, 298.0], oat=oat, horizon=horizon)
            for actual, expected in zip(trial, reference, strict=True):
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
