"""Unit tests for CausalObservationExtractor and HybridActionCodec contracts."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml_rl.envs.action_codec import (
    ActionCodecError,
    HybridActionCodec,
    StructuredAction,
)
from ml_rl.envs.representation import (
    AHU_FEATURE_NAMES,
    D_AHU,
    D_GLOBAL,
    D_PLANT,
    D_ZONE,
    GLOBAL_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
    CausalObservationExtractor,
    RepresentationError,
)


def _build_synthetic_building(
    num_ahus: int = 3,
    zones_per_ahu: tuple[int, ...] = (2, 3, 2),
    *,
    include_zone_map: bool = True,
) -> tuple[dict, np.ndarray]:
    """Create a realistic building_meta_data dict and valid raw_obs vector."""
    assert len(zones_per_ahu) == num_ahus
    ahu_zone_assignments: dict[str, list[str]] = {}
    room_counter = 1
    all_rooms: list[str] = []
    for k in range(1, num_ahus + 1):
        rooms = [f"room_{room_counter + i}" for i in range(zones_per_ahu[k - 1])]
        room_counter += zones_per_ahu[k - 1]
        ahu_zone_assignments[f"ahu_{k}"] = rooms
        all_rooms.extend(rooms)
    num_zones = len(all_rooms)

    # Interleaved action indices matching official simulator layout
    temp_indices: list[int] = []
    pressure_indices: list[int] = []
    recirculation_indices: list[int] = []
    c_idx = 0
    for _ in range(num_ahus):
        temp_indices.append(c_idx)
        pressure_indices.append(c_idx + 1)
        recirculation_indices.append(c_idx + 2)
        c_idx += 3
    water_indices = [c_idx]
    pressure_indices.append(c_idx + 1)
    c_idx += 2

    zone_action_indices: dict[str, dict[str, int]] = {}
    for room in all_rooms:
        vav = room.replace("room_", "VAV_")
        zone_action_indices[vav] = {
            "supply_air_damper_percentage_command": c_idx,
            "reheat_valve_percentage_command": c_idx + 1,
        }
        c_idx += 2

    # Observation field names and values matching live simulator normalization
    obs_norm = {
        "zone_air_temperature_sensor": {"sample_mean": 295.0, "sample_variance": 25.0, "sample_std": 5.0},
        "reheat_valve_percentage_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "supply_air_damper_percentage_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "differential_pressure_setpoint": {"sample_mean": 10.0, "sample_variance": 36.0, "sample_std": 6.0},
        "run_status": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
        "supervisor_run_command": {"sample_mean": 0.5, "sample_variance": 0.25, "sample_std": 0.5},
    }

    fields: list[str] = []
    vals: list[float] = []

    for i, room in enumerate(all_rooms):
        vav = room.replace("room_", "VAV_")
        t_k = 293.0 + 0.4 * i
        damper = 0.2 + 0.05 * (i % 5)
        reheat = 0.1 * (i % 4)
        fields.extend(
            [
                f"{vav}_reheat_valve_percentage_command",
                f"{vav}_supply_air_damper_percentage_command",
                f"{vav}_supply_air_flowrate_setpoint",
                f"{vav}_zone_air_cooling_temperature_setpoint_sensor",
                f"{vav}_zone_air_heating_temperature_setpoint_sensor",
                f"{vav}_zone_air_temperature_sensor",
            ]
        )
        vals.extend(
            [
                (reheat - 0.5) / 0.5,
                (damper - 0.5) / 0.5,
                2.0,
                297.0,
                294.0,
                (t_k - 295.0) / 5.0,
            ]
        )

    for k in range(1, num_ahus + 1):
        ahu = f"ahu_{k}"
        fields.extend(
            [
                f"ahs_{ahu}_cooling_request_count",
                f"ahs_{ahu}_outside_air_flowrate_sensor",
                f"ahs_{ahu}_outside_air_temperature_sensor",
                f"ahs_{ahu}_recirculation_percentage_command",
                f"ahs_{ahu}_supervisor_run_command",
                f"ahs_{ahu}_supply_air_flowrate_sensor",
                f"ahs_{ahu}_supply_air_static_pressure_sensor",
                f"ahs_{ahu}_supply_air_static_pressure_setpoint",
                f"ahs_{ahu}_supply_air_temperature_sensor",
                f"ahs_{ahu}_supply_air_temperature_setpoint",
                f"ahs_{ahu}_supply_fan_speed_percentage_command",
            ]
        )
        vals.extend(
            [
                float(k % 2),
                0.6 + 0.1 * k,
                280.0 + 0.1 * k,
                0.5,
                1.0,
                2.0 + 0.2 * k,
                900.0 + 100.0 * k,
                1000.0 + 50.0 * k,
                290.0 + 0.5 * k,
                291.0 + 0.5 * k,
                0.4 + 0.1 * k,
            ]
        )

    # Plant (HWS)
    fields.extend(
        [
            "hws_differential_pressure_sensor",
            "hws_differential_pressure_setpoint",
            "hws_heating_request_count",
            "hws_run_status",
            "hws_supervisor_run_command",
            "hws_supply_water_temperature_sensor",
            "hws_supply_water_temperature_setpoint",
        ]
    )
    vals.extend(
        [
            12.0,
            (14.0 - 10.0) / 6.0,
            2.0,
            (1.0 - 0.5) / 0.5,
            (1.0 - 0.5) / 0.5,
            335.0,
            340.0,
        ]
    )

    # Local time = 09:00 on Wednesday (weekday 2)
    hod_rad = 2.0 * math.pi * (9.0 / 24.0)
    dow_rad = 2.0 * math.pi * (2.0 / 7.0)
    fields.extend(
        [
            "hod_cos_000",
            "hod_sin_000",
            "dow_cos_000",
            "dow_sin_000",
            "comfort_mode_now",
            "comfort_mode_soon",
            "num_occupants",
        ]
    )
    vals.extend(
        [
            math.cos(hod_rad),
            math.sin(hod_rad),
            math.cos(dow_rad),
            math.sin(dow_rad),
            1.0,
            1.0,
            float(num_zones),
        ]
    )

    zone_map = None
    if include_zone_map:
        # Build a clean 2D grid with `num_zones` adjacent rectangular rooms separated by 1-cell walls
        room_w = 8
        room_h = 8
        grid_h = room_h + 6
        grid_w = num_zones * (room_w + 1) + 7
        zone_map = np.full((grid_h, grid_w), 2.0, dtype=np.float64)
        zone_map[2 : 2 + room_h + 2, 2 : 2 + num_zones * (room_w + 1) + 1] = 1.0
        for idx in range(num_zones):
            c0 = 3 + idx * (room_w + 1)
            zone_map[3 : 3 + room_h, c0 : c0 + room_w] = 0.0

    meta = {
        "n_continuous_action": c_idx,
        "n_discrete_action": num_ahus + 1,
        "temp_indices": temp_indices,
        "pressure_indices": pressure_indices,
        "recirculation_indices": recirculation_indices,
        "water_indices": water_indices,
        "zone_action_indices": zone_action_indices,
        "ahu_zone_assignments": ahu_zone_assignments,
        "observation_field_names": fields,
        "observation_normalization_metadata": obs_norm,
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "comfort_temp_window": (294.0, 297.0),
        "eco_temp_window": (289.0, 298.0),
        "zone_map": zone_map,
        "floor_plan": zone_map,
    }
    return meta, np.asarray(vals, dtype=np.float32)


class ActionCodecAndRepresentationTests(unittest.TestCase):
    def test_occupancy_decodes_default_and_explicit_normalization(self):
        meta, obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(2, 3))
        occ_index = meta["observation_field_names"].index("num_occupants")
        for scale in (0.0, 125.0):
            metadata = dict(meta, occupancy_normalization_constant=scale) if scale else meta
            extractor = CausalObservationExtractor(metadata)
            for occupants in (0, 1, 5, 10):
                with self.subTest(scale=scale, occupants=occupants):
                    obs[occ_index] = (occupants - scale) / (scale + 1.0)
                    structured = extractor.extract(obs)
                    self.assertAlmostEqual(float(structured.global_features[20]), occupants / 5.0)

    def test_action_codec_round_trip_bounds_on_off_and_validation(self):
        meta, _ = _build_synthetic_building(num_ahus=3, zones_per_ahu=(2, 3, 2))
        codec = HybridActionCodec(meta)

        rng = np.random.default_rng(123)
        for ahu_disc_vals, plant_disc_val in (
            ([1, 1, 1], 1),
            ([0, 0, 0], 0),
            ([1, 0, 1], 0),
            ([0, 1, 0], 1),
        ):
            s_act = StructuredAction(
                ahu_discrete=np.array(ahu_disc_vals, dtype=np.int32),
                plant_discrete=plant_disc_val,
                ahu_continuous=rng.uniform(-1.0, 1.0, size=(3, 3)).astype(np.float32),
                plant_continuous=np.array([-1.0, 1.0], dtype=np.float32),
                zone_continuous=np.vstack(
                    [
                        np.array([-1.0, 1.0], dtype=np.float32),
                        np.array([0.0, 0.0], dtype=np.float32),
                        rng.uniform(-1.0, 1.0, size=(5, 2)).astype(np.float32),
                    ]
                ),
            )
            raw = codec.decode(s_act)
            self.assertEqual(raw["continuous_action"].dtype, np.float32)
            self.assertEqual(raw["discrete_action"].dtype, np.int32)
            self.assertEqual(raw["continuous_action"].shape, (3 * 3 + 2 + 2 * 7,))
            self.assertEqual(raw["discrete_action"].shape, (4,))
            self.assertTrue(np.all(np.isfinite(raw["continuous_action"])))
            self.assertTrue(np.all(np.abs(raw["continuous_action"]) <= 1.0))

            recovered = codec.encode(raw)
            np.testing.assert_array_equal(recovered.ahu_discrete, s_act.ahu_discrete)
            self.assertEqual(recovered.plant_discrete, s_act.plant_discrete)
            np.testing.assert_allclose(recovered.ahu_continuous, s_act.ahu_continuous, atol=0.0)
            np.testing.assert_allclose(recovered.plant_continuous, s_act.plant_continuous, atol=0.0)
            np.testing.assert_allclose(recovered.zone_continuous, s_act.zone_continuous, atol=0.0)

        # Reject out-of-bounds, NaN/Inf, and invalid discrete values
        bad_oob = codec.zero_action()
        bad_oob.plant_continuous[0] = 1.25
        with self.assertRaises(ActionCodecError):
            codec.decode(bad_oob, clip_continuous=False)
        clipped = codec.decode(bad_oob, clip_continuous=True)
        self.assertEqual(float(clipped["continuous_action"][meta["water_indices"][0]]), 1.0)

        bad_nan = codec.zero_action()
        bad_nan.ahu_continuous[0, 0] = np.nan
        with self.assertRaises(ActionCodecError):
            codec.decode(bad_nan, clip_continuous=True)

        bad_inf = codec.zero_action()
        bad_inf.zone_continuous[0, 1] = np.inf
        with self.assertRaises(ActionCodecError):
            codec.decode(bad_inf, clip_continuous=True)

        bad_disc = StructuredAction(
            ahu_discrete=np.array([0, 2, 1], dtype=np.int32),
            plant_discrete=1,
            ahu_continuous=np.zeros((3, 3), dtype=np.float32),
            plant_continuous=np.zeros(2, dtype=np.float32),
            zone_continuous=np.zeros((7, 2), dtype=np.float32),
        )
        with self.assertRaises(ActionCodecError):
            codec.decode(bad_disc)

    def test_permutation_equivariance_for_obs_fields_zones_and_ahus(self):
        meta, raw_obs = _build_synthetic_building(num_ahus=3, zones_per_ahu=(2, 3, 2))
        codec = HybridActionCodec(meta)
        extractor = CausalObservationExtractor(meta, action_codec=codec)

        rng = np.random.default_rng(7)
        raw_action = {
            "continuous_action": rng.uniform(-1.0, 1.0, size=(meta["n_continuous_action"],)).astype(
                np.float32
            ),
            "discrete_action": np.array([1, 0, 1, 1], dtype=np.int32),
        }
        base_obs = extractor.extract(raw_obs, prev_action=raw_action)
        base_act = codec.encode(raw_action)

        # 1. Arbitrary shuffle of observation_field_names & raw_obs -> 100% invariant outputs
        obs_perm = rng.permutation(len(raw_obs))
        meta_shuf_obs = copy.deepcopy(meta)
        meta_shuf_obs["observation_field_names"] = [
            meta["observation_field_names"][i] for i in obs_perm
        ]
        ext_shuf = CausalObservationExtractor(meta_shuf_obs, action_codec=codec)
        obs_shuf = ext_shuf.extract(raw_obs[obs_perm], prev_action=raw_action)
        np.testing.assert_allclose(obs_shuf.global_features, base_obs.global_features, atol=1e-6)
        np.testing.assert_allclose(obs_shuf.plant_features, base_obs.plant_features, atol=1e-6)
        np.testing.assert_allclose(obs_shuf.ahu_features, base_obs.ahu_features, atol=1e-6)
        np.testing.assert_allclose(obs_shuf.zone_features, base_obs.zone_features, atol=1e-6)

        # 2. Zone permutation equivariance
        z_perm = np.array([6, 2, 0, 4, 1, 5, 3], dtype=np.int32)
        inv_z_perm = np.argsort(z_perm)
        meta_z = copy.deepcopy(meta)
        meta_z["zone_order"] = [extractor.zone_ids[i] for i in z_perm]
        codec_z = HybridActionCodec(meta_z)
        ext_z = CausalObservationExtractor(meta_z, action_codec=codec_z)
        obs_z = ext_z.extract(raw_obs, prev_action=raw_action)
        act_z = codec_z.encode(raw_action)

        np.testing.assert_allclose(obs_z.global_features, base_obs.global_features, atol=1e-6)
        np.testing.assert_allclose(obs_z.plant_features, base_obs.plant_features, atol=1e-6)
        np.testing.assert_allclose(obs_z.ahu_features, base_obs.ahu_features, atol=1e-6)
        np.testing.assert_allclose(obs_z.zone_features, base_obs.zone_features[z_perm], atol=1e-6)
        np.testing.assert_array_equal(obs_z.zone_to_ahu, base_obs.zone_to_ahu[z_perm])
        np.testing.assert_allclose(act_z.zone_continuous, base_act.zone_continuous[z_perm], atol=0.0)
        # Edge graph must encode the exact same physical room pairs after relabeling
        base_edges = {
            (int(inv_z_perm[u]), int(inv_z_perm[v]))
            for u, v in zip(base_obs.zone_edge_index[0], base_obs.zone_edge_index[1])
        }
        perm_edges = {
            (int(u), int(v)) for u, v in zip(obs_z.zone_edge_index[0], obs_z.zone_edge_index[1])
        }
        self.assertEqual(perm_edges, base_edges)
        # Decoding permuted StructuredAction reproduces the exact identical flat simulator action
        decoded_z = codec_z.decode(act_z)
        np.testing.assert_allclose(decoded_z["continuous_action"], raw_action["continuous_action"], atol=0.0)
        np.testing.assert_array_equal(decoded_z["discrete_action"], raw_action["discrete_action"])

        # 3. AHU permutation equivariance
        a_perm = np.array([2, 0, 1], dtype=np.int32)
        inv_a_perm = np.argsort(a_perm)
        ahu_keys = list(meta["ahu_zone_assignments"].keys())
        meta_a = copy.deepcopy(meta)
        meta_a["ahu_zone_assignments"] = {
            ahu_keys[i]: list(meta["ahu_zone_assignments"][ahu_keys[i]]) for i in a_perm
        }
        # Keep the same zone order so we isolate AHU permutation cleanly
        meta_a["zone_order"] = list(extractor.zone_ids)
        meta_a["temp_indices"] = [meta["temp_indices"][i] for i in a_perm]
        meta_a["pressure_indices"] = [meta["pressure_indices"][i] for i in a_perm] + [
            meta["pressure_indices"][-1]
        ]
        meta_a["recirculation_indices"] = [meta["recirculation_indices"][i] for i in a_perm]
        meta_a["ahu_discrete_indices"] = [int(i) for i in a_perm]
        meta_a["plant_discrete_index"] = len(ahu_keys)

        codec_a = HybridActionCodec(meta_a)
        ext_a = CausalObservationExtractor(meta_a, action_codec=codec_a)
        obs_a = ext_a.extract(raw_obs, prev_action=raw_action)
        act_a = codec_a.encode(raw_action)

        np.testing.assert_allclose(obs_a.global_features, base_obs.global_features, atol=1e-6)
        np.testing.assert_allclose(obs_a.plant_features, base_obs.plant_features, atol=1e-6)
        np.testing.assert_allclose(obs_a.ahu_features, base_obs.ahu_features[a_perm], atol=1e-6)
        np.testing.assert_allclose(obs_a.zone_features, base_obs.zone_features, atol=1e-6)
        np.testing.assert_array_equal(obs_a.zone_to_ahu, inv_a_perm[base_obs.zone_to_ahu])
        np.testing.assert_array_equal(act_a.ahu_discrete, base_act.ahu_discrete[a_perm])
        np.testing.assert_allclose(act_a.ahu_continuous, base_act.ahu_continuous[a_perm], atol=0.0)
        decoded_a = codec_a.decode(act_a)
        np.testing.assert_allclose(decoded_a["continuous_action"], raw_action["continuous_action"], atol=0.0)
        np.testing.assert_array_equal(decoded_a["discrete_action"], raw_action["discrete_action"])

    def test_normalization_denormalization_and_local_time_contract(self):
        meta, raw_obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(2, 2))
        ext = CausalObservationExtractor(meta)
        out = ext.extract(raw_obs)

        self.assertEqual(out.global_features.shape, (D_GLOBAL,))
        self.assertEqual(out.plant_features.shape, (D_PLANT,))
        self.assertEqual(out.ahu_features.shape, (2, D_AHU))
        self.assertEqual(out.zone_features.shape, (4, D_ZONE))

        g = dict(zip(GLOBAL_FEATURE_NAMES, out.global_features.tolist()))
        p = dict(zip(PLANT_FEATURE_NAMES, out.plant_features.tolist()))
        z0 = dict(zip(ZONE_FEATURE_NAMES, out.zone_features[0].tolist()))

        # Local time = 09:00, morning=6, evening=19 -> -3h to morning (-0.25), +10h to evening (+10/12)
        self.assertAlmostEqual(g["hours_to_morning_norm"], -3.0 / 12.0, places=5)
        self.assertAlmostEqual(g["hours_to_evening_norm"], 10.0 / 12.0, places=5)
        self.assertEqual(g["has_prev_action"], 0.0)
        # HWS dp_setpoint was 14.0 native -> (14 - 10) / 10 = +0.4
        self.assertAlmostEqual(p["hws_dp_setpoint_norm"], 0.4, places=5)
        # HWS run_status was 1.0 native (obs=+1.0, norm mean=0.5 std=0.5) -> 1.0
        self.assertAlmostEqual(p["hws_run_status"], 1.0, places=5)
        # Zone 0 temp was 293.0 K -> (293 - 295) / 5 = -0.4; heat_sp=294 -> margin_to_heat = -0.2
        self.assertAlmostEqual(z0["zone_temp_norm"], -0.4, places=5)
        self.assertAlmostEqual(z0["zone_margin_to_heat"], -0.2, places=5)
        self.assertAlmostEqual(z0["zone_damper_pos"], 0.2, places=5)
        self.assertAlmostEqual(z0["zone_reheat_pos"], 0.0, places=5)
        self.assertEqual(z0["zone_has_geometry"], 1.0)
        # Custom normalization override produces identical physical features for same native values
        meta_custom = copy.deepcopy(meta)
        meta_custom["observation_normalization_metadata"]["zone_air_temperature_sensor"] = {
            "sample_mean": 300.0,
            "sample_std": 10.0,
            "sample_variance": 100.0,
        }
        raw_custom = raw_obs.copy()
        for idx, name in enumerate(meta["observation_field_names"]):
            if name.endswith("_zone_air_temperature_sensor"):
                native_k = raw_obs[idx] * 5.0 + 295.0
                raw_custom[idx] = (native_k - 300.0) / 10.0
        ext_custom = CausalObservationExtractor(meta_custom)
        out_custom = ext_custom.extract(raw_custom)
        np.testing.assert_allclose(out_custom.zone_features, out.zone_features, atol=1e-5)

    def test_strict_causal_prefix_consistency_and_reset_isolation(self):
        meta, base_obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(2, 2))
        rng = np.random.default_rng(99)
        f2i = {n: i for i, n in enumerate(meta["observation_field_names"])}

        # Build two 30-step trajectories that share exact prefix [0..14] and diverge wildly on [15..29]
        seq_a = []
        seq_b = []
        for t in range(30):
            o_a = base_obs.copy()
            for k in (1, 2):
                o_a[f2i[f"ahs_ahu_{k}_outside_air_temperature_sensor"]] += 0.2 * t
            for z in range(1, 5):
                o_a[f2i[f"VAV_{z}_zone_air_temperature_sensor"]] += 0.01 * t
            o_b = o_a.copy()
            if t >= 15:
                o_b[f2i["ahs_ahu_1_outside_air_temperature_sensor"]] += 25.0
                o_b[f2i["ahs_ahu_2_outside_air_temperature_sensor"]] += 25.0
                o_b[f2i["VAV_1_zone_air_temperature_sensor"]] -= 3.0
            seq_a.append(o_a)
            seq_b.append(o_b)

        ext_a = CausalObservationExtractor(meta)
        ext_b = CausalObservationExtractor(meta)
        outs_a = [ext_a.extract(o) for o in seq_a]
        outs_b = [ext_b.extract(o) for o in seq_b]

        # Prefix 0..14 MUST be bit-for-bit identical regardless of future divergence
        for t in range(15):
            np.testing.assert_array_equal(outs_a[t].global_features, outs_b[t].global_features)
            np.testing.assert_array_equal(outs_a[t].plant_features, outs_b[t].plant_features)
            np.testing.assert_array_equal(outs_a[t].ahu_features, outs_b[t].ahu_features)
            np.testing.assert_array_equal(outs_a[t].zone_features, outs_b[t].zone_features)

        # Reset must erase all temporal history completely
        ext_a.reset()
        replayed = [ext_a.extract(o) for o in seq_a[:10]]
        for t in range(10):
            np.testing.assert_array_equal(replayed[t].global_features, outs_a[t].global_features)
            np.testing.assert_array_equal(replayed[t].plant_features, outs_a[t].plant_features)
            np.testing.assert_array_equal(replayed[t].ahu_features, outs_a[t].ahu_features)
            np.testing.assert_array_equal(replayed[t].zone_features, outs_a[t].zone_features)

    def test_missing_sensor_and_nan_inf_raise_explicit_errors(self):
        meta, raw_obs = _build_synthetic_building(num_ahus=2, zones_per_ahu=(2, 2))
        ext = CausalObservationExtractor(meta)

        bad_nan = raw_obs.copy()
        bad_nan[0] = np.nan
        with self.assertRaises(RepresentationError):
            ext.extract(bad_nan)

        bad_inf = raw_obs.copy()
        bad_inf[-1] = np.inf
        with self.assertRaises(RepresentationError):
            ext.extract(bad_inf)

        meta_missing = copy.deepcopy(meta)
        meta_missing["observation_field_names"] = [
            f for f in meta["observation_field_names"] if f != "hws_supply_water_temperature_sensor"
        ]
        with self.assertRaises(RepresentationError):
            CausalObservationExtractor(meta_missing)

        # Missing optional zone_map sets zone_has_geometry = 0.0 and empty edges explicitly
        meta_no_map, raw_no_map = _build_synthetic_building(
            num_ahus=2, zones_per_ahu=(2, 2), include_zone_map=False
        )
        ext_no_map = CausalObservationExtractor(meta_no_map)
        out_no_map = ext_no_map.extract(raw_no_map)
        idx_has_geom = ZONE_FEATURE_NAMES.index("zone_has_geometry")
        self.assertTrue(np.all(out_no_map.zone_features[:, idx_has_geom] == 0.0))
        self.assertEqual(out_no_map.zone_edge_index.shape, (2, 0))

    def test_non_ascending_ahu_order_without_explicit_discrete_indices_raises(self):
        meta, _ = _build_synthetic_building(num_ahus=3, zones_per_ahu=(2, 2, 2))
        bad_meta = copy.deepcopy(meta)
        bad_meta["ahu_zone_assignments"] = {
            "ahu_1": meta["ahu_zone_assignments"]["ahu_1"],
            "ahu_3": meta["ahu_zone_assignments"]["ahu_3"],
            "ahu_2": meta["ahu_zone_assignments"]["ahu_2"],
        }
        with self.assertRaises(ActionCodecError):
            HybridActionCodec(bad_meta)


if __name__ == "__main__":
    unittest.main()
