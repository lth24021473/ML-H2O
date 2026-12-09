"""Scale-free, causal observation representation for Smart Buildings HVAC control.

Transforms a variable-length flat simulator observation vector into fixed-width
device-level tensors suitable for DeepSets, GNN, Attention, BC, IQL, and PPO:

- ``global_features``:  float32, shape (25,)    — weather, OAT causal history, local time, schedule, occupancy, aggregate thermal summary
- ``plant_features``:   float32, shape (12,)    — Hot Water System (HWS) state, causal trends, previous plant action
- ``ahu_features``:     float32, shape (K, 22)  — per-AHU state, trends, served-zone summaries, previous AHU action
- ``zone_features``:    float32, shape (V, 20)  — per-zone thermal state, comfort margins, trends, geometry priors, actuator feedback, previous zone action
- ``zone_to_ahu``:      int32,   shape (V,)     — zone-to-AHU membership index in [0, K-1]
- ``zone_edge_index``:  int32,   shape (2, E)   — directed physical inter-zone wall adjacency edges (src, dst)
- ``zone_edge_weight``: float32, shape (E,)     — normalized shared wall area per edge

Design invariants:
- Strictly metadata-driven sensor lookup (zero hardcoded observation offsets).
- Strictly physical unit denormalization via ``observation_normalization_metadata``,
  followed by fixed physics scaling (zero statistics fitted on Validation/OOD).
- Strictly causal (only observations 0..t and previous action a_{t-1}).
- Zero building ID, weather ID, future lookahead, or private simulator state.
- Strict missing-sensor and NaN/Inf contract (raises ``RepresentationError``; no silent fallback).
- Permutation equivariant over AHUs and Zones; permutation invariant for Global and Plant.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any

import numpy as np

try:
    from scipy import ndimage as _scipy_ndimage
except Exception:  # pragma: no cover
    _scipy_ndimage = None

from ml_rl.envs.action_codec import (
    AHU_CONTINUOUS_FIELDS,
    PLANT_CONTINUOUS_FIELDS,
    ZONE_CONTINUOUS_FIELDS,
    HybridActionCodec,
    StructuredAction,
)

FEATURE_CONTRACT_VERSION = 3
DEFAULT_OCCUPANCY_NORMALIZATION_CONSTANT = 0.0

# Fixed feature schemas (invariant across all buildings)
GLOBAL_FEATURE_NAMES: tuple[str, ...] = (
    "oat_norm",
    "oat_delta_15m",
    "oat_delta_1h",
    "oat_delta_3h",
    "oat_delta_6h",
    "oat_ema_fast_diff",
    "oat_ema_slow_diff",
    "oat_rel_mean_24h",
    "oat_std_24h",
    "oat_hist_fill_frac",
    "hod_sin_1",
    "hod_cos_1",
    "hod_sin_2",
    "hod_cos_2",
    "dow_sin_1",
    "dow_cos_1",
    "comfort_mode_now",
    "comfort_mode_soon",
    "hours_to_morning_norm",
    "hours_to_evening_norm",
    "occupants_per_zone",
    "mean_zone_temp_err_norm",
    "max_zone_cold_violation_norm",
    "max_zone_hot_violation_norm",
    "has_prev_action",
)

PLANT_FEATURE_NAMES: tuple[str, ...] = (
    "hws_supply_temp_norm",
    "hws_supply_temp_sp_norm",
    "hws_supply_temp_err_norm",
    "hws_supply_temp_delta_1step",
    "hws_supply_temp_ema_diff",
    "hws_dp_sensor_norm",
    "hws_dp_setpoint_norm",
    "hws_heating_request_frac",
    "hws_run_status",
    "hws_prev_discrete_cmd",
    "hws_prev_water_temp_cmd",
    "hws_prev_dp_cmd",
)

AHU_FEATURE_NAMES: tuple[str, ...] = (
    "ahu_sup_temp_norm",
    "ahu_sup_temp_sp_norm",
    "ahu_sup_temp_err_norm",
    "ahu_sup_temp_delta_1step",
    "ahu_sup_temp_vs_oat_norm",
    "ahu_static_p_norm",
    "ahu_static_p_sp_norm",
    "ahu_recirc_frac",
    "ahu_airflow_per_zone",
    "ahu_oa_flow_frac",
    "ahu_supply_fan_speed",
    "ahu_run_status",
    "ahu_cooling_request_frac",
    "ahu_zone_share_frac",
    "ahu_served_mean_temp_err",
    "ahu_served_min_cold_margin",
    "ahu_served_min_hot_margin",
    "ahu_served_mean_reheat",
    "ahu_prev_discrete_cmd",
    "ahu_prev_temp_cmd",
    "ahu_prev_pressure_cmd",
    "ahu_prev_recirc_cmd",
)

ZONE_FEATURE_NAMES: tuple[str, ...] = (
    "zone_temp_norm",
    "zone_heat_sp_norm",
    "zone_cool_sp_norm",
    "zone_temp_err_mid",
    "zone_margin_to_heat",
    "zone_margin_to_cool",
    "zone_temp_vs_oat",
    "zone_temp_vs_ahu_sup",
    "zone_temp_delta_1step",
    "zone_temp_delta_15m",
    "zone_temp_delta_1h",
    "zone_temp_ema_diff",
    "zone_damper_pos",
    "zone_reheat_pos",
    "zone_rel_area",
    "zone_ext_exposure",
    "zone_int_wall_ratio",
    "zone_has_geometry",
    "zone_prev_damper_cmd",
    "zone_prev_reheat_cmd",
)

D_GLOBAL = len(GLOBAL_FEATURE_NAMES)  # 25
D_PLANT = len(PLANT_FEATURE_NAMES)    # 12
D_AHU = len(AHU_FEATURE_NAMES)        # 22
D_ZONE = len(ZONE_FEATURE_NAMES)      # 20

# Fixed causal EMA smoothing factors (5-minute steps)
EMA_ALPHA_1H = 2.0 / (12.0 + 1.0)
EMA_ALPHA_6H = 2.0 / (72.0 + 1.0)
VAV_MAX_AIRFLOW_M3S = 2.0
CV_SIZE_M = 0.2
WALL_HEIGHT_M = 3.0


def feature_contract_sha256() -> str:
    """Return canonical SHA-256 digest of the Feature & Action Contract definition."""
    spec = {
        "version": FEATURE_CONTRACT_VERSION,
        "global_features": list(GLOBAL_FEATURE_NAMES),
        "plant_features": list(PLANT_FEATURE_NAMES),
        "ahu_features": list(AHU_FEATURE_NAMES),
        "zone_features": list(ZONE_FEATURE_NAMES),
        "ahu_continuous_fields": list(AHU_CONTINUOUS_FIELDS),
        "plant_continuous_fields": list(PLANT_CONTINUOUS_FIELDS),
        "zone_continuous_fields": list(ZONE_CONTINUOUS_FIELDS),
        "ema_alpha_1h": EMA_ALPHA_1H,
        "ema_alpha_6h": EMA_ALPHA_6H,
        "vav_max_airflow_m3s": VAV_MAX_AIRFLOW_M3S,
        "cv_size_m": CV_SIZE_M,
        "wall_height_m": WALL_HEIGHT_M,
        "default_occupancy_normalization_constant": DEFAULT_OCCUPANCY_NORMALIZATION_CONSTANT,
    }
    blob = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class RepresentationError(ValueError):
    """Raised on missing required sensors, malformed metadata, or non-finite values."""


@dataclass(frozen=True)
class StructuredObservation:
    """Scale-free structured observation at one timestep."""

    global_features: np.ndarray   # float32, (25,)
    plant_features: np.ndarray    # float32, (12,)
    ahu_features: np.ndarray      # float32, (K, 22)
    zone_features: np.ndarray     # float32, (V, 20)
    zone_to_ahu: np.ndarray       # int32,   (V,)
    zone_edge_index: np.ndarray   # int32,   (2, E)
    zone_edge_weight: np.ndarray  # float32, (E,)
    ahu_ids: tuple[str, ...]
    zone_ids: tuple[str, ...]


def _room_to_vav(room_id: str) -> str:
    if room_id.startswith("VAV_"):
        return room_id
    if room_id.startswith("room_"):
        return "VAV_" + room_id[len("room_") :]
    return room_id


def _numeric_suffix(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    if m is None:
        m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def _denorm_constants(
    obs_norm: Mapping[str, Mapping[str, Any]],
    measurement_name: str,
) -> tuple[float, float]:
    """Return (mean, std) matching StandardScoreObservationNormalizer's exact-key lookup."""
    entry = obs_norm.get(measurement_name)
    if entry is None:
        return 0.0, 1.0
    mean = float(entry.get("sample_mean", 0.0))
    if "sample_std" in entry:
        std = float(entry["sample_std"])
    else:
        std = math.sqrt(max(float(entry.get("sample_variance", 1.0)), 0.0))
    if not (math.isfinite(mean) and math.isfinite(std) and std > 0.0):
        raise RepresentationError(
            f"Invalid normalization constants for {measurement_name!r}: mean={mean}, std={std}"
        )
    return mean, std


def _signed_cyclic_hours(target_hour: float, current_hour: float) -> float:
    """Return signed shortest distance in hours from current_hour to target_hour in [-12, 12]."""
    return ((target_hour - current_hour + 12.0) % 24.0) - 12.0


class CausalObservationExtractor:
    """Stateful, strictly causal feature extractor mapping raw obs -> StructuredObservation."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_codec: HybridActionCodec | None = None,
    ) -> None:
        if "observation_field_names" not in building_meta_data:
            raise RepresentationError("building_meta_data missing 'observation_field_names'")
        if "ahu_zone_assignments" not in building_meta_data:
            raise RepresentationError("building_meta_data missing 'ahu_zone_assignments'")

        self.field_names: tuple[str, ...] = tuple(building_meta_data["observation_field_names"])
        self.expected_obs_dim: int = len(self.field_names)
        self._field_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.field_names)}
        if len(self._field_to_idx) != self.expected_obs_dim:
            raise RepresentationError("Duplicate entries detected in observation_field_names")

        self.obs_norm: Mapping[str, Mapping[str, Any]] = building_meta_data.get(
            "observation_normalization_metadata", {}
        )
        self.occupancy_normalization_constant = float(building_meta_data.get(
            "occupancy_normalization_constant", DEFAULT_OCCUPANCY_NORMALIZATION_CONSTANT
        ))
        if not math.isfinite(self.occupancy_normalization_constant) or self.occupancy_normalization_constant < 0:
            raise RepresentationError("Invalid occupancy_normalization_constant")
        self.morning_start_hour = float(building_meta_data.get("morning_start_hour", 6.0))
        self.evening_start_hour = float(building_meta_data.get("evening_start_hour", 19.0))
        self._action_codec = action_codec

        # Topology ordering: strictly matches metadata (and action_codec if supplied)
        ahu_map: Mapping[str, list[str]] = building_meta_data["ahu_zone_assignments"]
        self.ahu_ids: tuple[str, ...] = tuple(ahu_map.keys())
        self.num_ahus: int = len(self.ahu_ids)
        if self.num_ahus == 0:
            raise RepresentationError("Building must have at least one AHU.")

        room_to_ahu_idx: dict[str, int] = {}
        declared_zones: list[str] = []
        for a_idx, ahu_id in enumerate(self.ahu_ids):
            for room_id in ahu_map[ahu_id]:
                if room_id in room_to_ahu_idx:
                    raise RepresentationError(f"Zone {room_id!r} assigned to multiple AHUs")
                room_to_ahu_idx[room_id] = a_idx
                declared_zones.append(room_id)

        if "zone_order" in building_meta_data and building_meta_data["zone_order"] is not None:
            requested = list(building_meta_data["zone_order"])
            if set(requested) != set(declared_zones) or len(requested) != len(declared_zones):
                raise RepresentationError(
                    "building_meta_data['zone_order'] must be a permutation of assigned zones."
                )
            self.zone_ids: tuple[str, ...] = tuple(requested)
        else:
            self.zone_ids = tuple(declared_zones)

        self.vav_ids: tuple[str, ...] = tuple(_room_to_vav(z) for z in self.zone_ids)
        self.num_zones: int = len(self.zone_ids)
        if self.num_zones == 0:
            raise RepresentationError("Building must have at least one zone.")

        if self._action_codec is not None:
            if (
                self._action_codec.ahu_ids != self.ahu_ids
                or self._action_codec.zone_ids != self.zone_ids
            ):
                raise RepresentationError(
                    "action_codec AHU/zone ordering does not match CausalObservationExtractor."
                )

        self.zone_to_ahu = np.asarray(
            [room_to_ahu_idx[z] for z in self.zone_ids], dtype=np.int32
        )
        self._ahu_zone_lists: tuple[np.ndarray, ...] = tuple(
            np.flatnonzero(self.zone_to_ahu == k).astype(np.int32) for k in range(self.num_ahus)
        )
        self._ahu_zone_counts = np.asarray(
            [len(z_arr) for z_arr in self._ahu_zone_lists], dtype=np.float64
        )
        self._ahu_zone_share = (self._ahu_zone_counts / float(self.num_zones)).astype(np.float32)

        # Build metadata-driven index tables and denormalization constants
        self._referenced_indices: set[int] = set()
        self._build_global_and_plant_indices()
        self._build_ahu_indices()
        self._build_zone_indices()
        self._referenced_idx_arr = np.asarray(sorted(self._referenced_indices), dtype=np.int32)

        # Static geometry & zone adjacency graph from zone_map (no simulator internals)
        (
            self._zone_rel_area,
            self._zone_ext_exposure,
            self._zone_int_wall_ratio,
            self._zone_has_geometry,
            self.zone_edge_index,
            self.zone_edge_weight,
        ) = self._extract_static_geometry_and_graph(building_meta_data)

        # Causal temporal buffers (initialized via reset())
        self.step_count: int = 0
        self._oat_history: deque[float] = deque(maxlen=288)
        self._oat_ema_fast: float | None = None
        self._oat_ema_slow: float | None = None
        self._prev_hws_temp: float | None = None
        self._hws_temp_ema: float | None = None
        self._prev_ahu_sup_temp: np.ndarray | None = None
        self._zone_temp_history: deque[np.ndarray] = deque(maxlen=13)
        self._zone_temp_ema: np.ndarray | None = None
        self.reset()

    def _require_field(self, field_name: str) -> int:
        idx = self._field_to_idx.get(field_name)
        if idx is None:
            raise RepresentationError(
                f"Required observation sensor {field_name!r} missing from observation_field_names"
            )
        self._referenced_indices.add(idx)
        return idx

    def _build_global_and_plant_indices(self) -> None:
        self._idx_hod_sin = self._require_field("hod_sin_000")
        self._idx_hod_cos = self._require_field("hod_cos_000")
        self._idx_dow_sin = self._require_field("dow_sin_000")
        self._idx_dow_cos = self._require_field("dow_cos_000")
        self._idx_comfort_now = self._require_field("comfort_mode_now")
        self._idx_comfort_soon = self._require_field("comfort_mode_soon")
        self._idx_num_occ = self._require_field("num_occupants")

        self._idx_hws_temp = self._require_field("hws_supply_water_temperature_sensor")
        self._idx_hws_temp_sp = self._require_field("hws_supply_water_temperature_setpoint")
        self._idx_hws_dp_s = self._require_field("hws_differential_pressure_sensor")
        self._idx_hws_dp_sp = self._require_field("hws_differential_pressure_setpoint")
        self._idx_hws_heat_req = self._require_field("hws_heating_request_count")
        self._idx_hws_run = self._require_field("hws_run_status")

        self._dn_hws_temp = _denorm_constants(self.obs_norm, "supply_water_temperature_sensor")
        self._dn_hws_temp_sp = _denorm_constants(self.obs_norm, "supply_water_temperature_setpoint")
        self._dn_hws_dp_s = _denorm_constants(self.obs_norm, "differential_pressure_sensor")
        self._dn_hws_dp_sp = _denorm_constants(self.obs_norm, "differential_pressure_setpoint")
        self._dn_hws_heat_req = _denorm_constants(self.obs_norm, "heating_request_count")
        self._dn_hws_run = _denorm_constants(self.obs_norm, "run_status")

    def _build_ahu_indices(self) -> None:
        def _collect(suffix: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            idxs, means, stds = [], [], []
            for ahu_id in self.ahu_ids:
                meas = f"{ahu_id}_{suffix}"
                full = f"ahs_{meas}"
                idxs.append(self._require_field(full))
                m, s = _denorm_constants(self.obs_norm, meas)
                means.append(m)
                stds.append(s)
            return (
                np.asarray(idxs, dtype=np.int32),
                np.asarray(means, dtype=np.float64),
                np.asarray(stds, dtype=np.float64),
            )

        self._ahu_oat_idx, self._ahu_oat_m, self._ahu_oat_s = _collect("outside_air_temperature_sensor")
        self._ahu_tsup_idx, self._ahu_tsup_m, self._ahu_tsup_s = _collect("supply_air_temperature_sensor")
        self._ahu_tsup_sp_idx, self._ahu_tsup_sp_m, self._ahu_tsup_sp_s = _collect(
            "supply_air_temperature_setpoint"
        )
        self._ahu_pstat_idx, self._ahu_pstat_m, self._ahu_pstat_s = _collect(
            "supply_air_static_pressure_sensor"
        )
        self._ahu_pstat_sp_idx, self._ahu_pstat_sp_m, self._ahu_pstat_sp_s = _collect(
            "supply_air_static_pressure_setpoint"
        )
        self._ahu_recirc_idx, self._ahu_recirc_m, self._ahu_recirc_s = _collect(
            "recirculation_percentage_command"
        )
        self._ahu_flow_idx, self._ahu_flow_m, self._ahu_flow_s = _collect("supply_air_flowrate_sensor")
        self._ahu_oaflow_idx, self._ahu_oaflow_m, self._ahu_oaflow_s = _collect(
            "outside_air_flowrate_sensor"
        )
        self._ahu_fan_idx, self._ahu_fan_m, self._ahu_fan_s = _collect(
            "supply_fan_speed_percentage_command"
        )
        self._ahu_run_idx, self._ahu_run_m, self._ahu_run_s = _collect("supervisor_run_command")
        self._ahu_creq_idx, self._ahu_creq_m, self._ahu_creq_s = _collect("cooling_request_count")

    def _build_zone_indices(self) -> None:
        def _collect(meas: str) -> tuple[np.ndarray, float, float]:
            idxs = [self._require_field(f"{vav_id}_{meas}") for vav_id in self.vav_ids]
            m, s = _denorm_constants(self.obs_norm, meas)
            return np.asarray(idxs, dtype=np.int32), m, s

        self._z_temp_idx, self._z_temp_m, self._z_temp_s = _collect("zone_air_temperature_sensor")
        self._z_hsp_idx, self._z_hsp_m, self._z_hsp_s = _collect(
            "zone_air_heating_temperature_setpoint_sensor"
        )
        self._z_csp_idx, self._z_csp_m, self._z_csp_s = _collect(
            "zone_air_cooling_temperature_setpoint_sensor"
        )
        self._z_damp_idx, self._z_damp_m, self._z_damp_s = _collect(
            "supply_air_damper_percentage_command"
        )
        self._z_rh_idx, self._z_rh_m, self._z_rh_s = _collect("reheat_valve_percentage_command")

    def _extract_static_geometry_and_graph(
        self,
        building_meta_data: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract scale-free zone geometry priors and inter-zone wall adjacency from zone_map."""
        rel_area = np.ones(self.num_zones, dtype=np.float32)
        ext_exp = np.zeros(self.num_zones, dtype=np.float32)
        int_ratio = np.zeros(self.num_zones, dtype=np.float32)
        has_geom = np.zeros(self.num_zones, dtype=np.float32)
        empty_edges = np.zeros((2, 0), dtype=np.int32)
        empty_weights = np.zeros((0,), dtype=np.float32)

        grid = building_meta_data.get("zone_map")
        if grid is None:
            grid = building_meta_data.get("floor_plan")
        if grid is None or _scipy_ndimage is None:
            return rel_area, ext_exp, int_ratio, has_geom, empty_edges, empty_weights

        arr = np.asarray(grid)
        if arr.ndim != 2:
            return rel_area, ext_exp, int_ratio, has_geom, empty_edges, empty_weights

        interior = arr == 0
        exterior = arr == 2
        labeled, n_comp = _scipy_ndimage.label(interior)
        if n_comp <= 0:
            return rel_area, ext_exp, int_ratio, has_geom, empty_edges, empty_weights

        cv_area_m2 = CV_SIZE_M * CV_SIZE_M
        edge_wall_m2 = CV_SIZE_M * WALL_HEIGHT_M
        ext_border = _scipy_ndimage.binary_dilation(exterior, iterations=2) & interior
        ext_outer = _scipy_ndimage.binary_dilation(exterior, iterations=3) & interior

        comp_sizes = np.bincount(labeled.ravel())
        comp_ext_b = np.bincount(labeled[ext_border].ravel(), minlength=n_comp + 1)
        comp_ext_o = np.bincount(labeled[ext_outer].ravel(), minlength=n_comp + 1)

        areas = np.zeros(self.num_zones, dtype=np.float64)
        ext_wall_areas = np.zeros(self.num_zones, dtype=np.float64)
        comp_to_z = np.full(n_comp + 1, -1, dtype=np.int32)

        for i, room_id in enumerate(self.zone_ids):
            rnum = _numeric_suffix(room_id)
            if 1 <= rnum <= n_comp and comp_sizes[rnum] > 0:
                comp_to_z[rnum] = i
                areas[i] = float(comp_sizes[rnum]) * cv_area_m2
                ext_px = 0.65 * float(comp_ext_b[rnum]) + 0.35 * float(comp_ext_o[rnum])
                ext_wall_areas[i] = max(0.0, ext_px * CV_SIZE_M * 0.45 * WALL_HEIGHT_M)
                has_geom[i] = 1.0

        adj_wall_area = np.zeros((self.num_zones, self.num_zones), dtype=np.float64)
        wall = arr == 1
        for ca, cb, mid in (
            (labeled[:, :-2], labeled[:, 2:], wall[:, 1:-1]),
            (labeled[:-2, :], labeled[2:, :], wall[1:-1, :]),
            (labeled[:, :-3], labeled[:, 3:], wall[:, 1:-2] & wall[:, 2:-1]),
            (labeled[:-3, :], labeled[3:, :], wall[1:-2, :] & wall[2:-1, :]),
        ):
            valid = mid & (ca > 0) & (cb > 0) & (ca != cb)
            if np.any(valid):
                za = comp_to_z[ca[valid]]
                zb = comp_to_z[cb[valid]]
                ok = (za >= 0) & (zb >= 0) & (za != zb)
                if np.any(ok):
                    np.add.at(adj_wall_area, (za[ok], zb[ok]), edge_wall_m2)
                    np.add.at(adj_wall_area, (zb[ok], za[ok]), edge_wall_m2)

        np.fill_diagonal(adj_wall_area, 0.0)
        int_wall_areas = np.sum(adj_wall_area, axis=1)

        matched = has_geom > 0.5
        if np.any(matched):
            mean_area = float(np.mean(areas[matched]))
            safe_area = np.where(matched, np.maximum(areas, 1.0), mean_area)
            rel_area = np.clip(safe_area / max(mean_area, 1.0), 0.1, 5.0).astype(np.float32)
            ext_exp = np.where(
                matched, np.clip(ext_wall_areas / safe_area, 0.0, 5.0), 0.0
            ).astype(np.float32)
            int_ratio = np.where(
                matched, np.clip(int_wall_areas / safe_area, 0.0, 5.0), 0.0
            ).astype(np.float32)

        src_idx, dst_idx = np.nonzero(adj_wall_area > 0.0)
        if src_idx.size > 0:
            edge_index = np.vstack([src_idx, dst_idx]).astype(np.int32)
            edge_weight = np.clip(adj_wall_area[src_idx, dst_idx] / 50.0, 0.0, 5.0).astype(
                np.float32
            )
        else:
            edge_index = empty_edges
            edge_weight = empty_weights

        return rel_area, ext_exp, int_ratio, has_geom, edge_index, edge_weight

    def reset(self) -> None:
        """Clear all causal temporal history buffers at episode start."""
        self.step_count = 0
        self._oat_history.clear()
        self._oat_ema_fast = None
        self._oat_ema_slow = None
        self._prev_hws_temp = None
        self._hws_temp_ema = None
        self._prev_ahu_sup_temp = None
        self._zone_temp_history.clear()
        self._zone_temp_ema = None

    def _resolve_prev_action(
        self,
        prev_action: StructuredAction | Mapping[str, Any] | None,
    ) -> StructuredAction | None:
        if prev_action is None:
            return None
        if isinstance(prev_action, StructuredAction):
            if (
                prev_action.ahu_discrete.shape != (self.num_ahus,)
                or prev_action.ahu_continuous.shape != (self.num_ahus, 3)
                or prev_action.plant_continuous.shape != (2,)
                or prev_action.zone_continuous.shape != (self.num_zones, 2)
            ):
                raise RepresentationError("prev_action StructuredAction shapes do not match building.")
            return prev_action
        if isinstance(prev_action, Mapping):
            if self._action_codec is None:
                raise RepresentationError(
                    "Raw dict prev_action requires action_codec to be passed to CausalObservationExtractor."
                )
            return self._action_codec.encode(prev_action)
        raise RepresentationError(f"Unsupported prev_action type: {type(prev_action).__name__}")

    def extract(
        self,
        raw_obs: np.ndarray,
        prev_action: StructuredAction | Mapping[str, Any] | None = None,
    ) -> StructuredObservation:
        """Update causal temporal state with ``raw_obs`` and return ``StructuredObservation``."""
        obs = np.asarray(raw_obs, dtype=np.float64)
        if obs.shape != (self.expected_obs_dim,):
            raise RepresentationError(
                f"raw_obs has shape {obs.shape}, expected ({self.expected_obs_dim},)"
            )

        ref_vals = obs[self._referenced_idx_arr]
        if not np.all(np.isfinite(ref_vals)):
            bad_pos = self._referenced_idx_arr[~np.isfinite(ref_vals)]
            bad_names = [self.field_names[int(i)] for i in bad_pos[:5]]
            raise RepresentationError(
                f"Non-finite (NaN/Inf) sensor values in raw_obs at fields: {bad_names}"
            )

        prev_act = self._resolve_prev_action(prev_action)
        has_prev = 1.0 if prev_act is not None else 0.0

        # --- 1. Physical denormalization of all sensor streams ---
        ahu_oat_k = obs[self._ahu_oat_idx] * self._ahu_oat_s + self._ahu_oat_m
        oat_k = float(np.mean(ahu_oat_k))

        ahu_tsup_k = obs[self._ahu_tsup_idx] * self._ahu_tsup_s + self._ahu_tsup_m
        ahu_tsup_sp_k = obs[self._ahu_tsup_sp_idx] * self._ahu_tsup_sp_s + self._ahu_tsup_sp_m
        ahu_pstat_pa = obs[self._ahu_pstat_idx] * self._ahu_pstat_s + self._ahu_pstat_m
        ahu_pstat_sp_pa = obs[self._ahu_pstat_sp_idx] * self._ahu_pstat_sp_s + self._ahu_pstat_sp_m
        ahu_recirc = obs[self._ahu_recirc_idx] * self._ahu_recirc_s + self._ahu_recirc_m
        ahu_flow = obs[self._ahu_flow_idx] * self._ahu_flow_s + self._ahu_flow_m
        ahu_oaflow = obs[self._ahu_oaflow_idx] * self._ahu_oaflow_s + self._ahu_oaflow_m
        ahu_fan = obs[self._ahu_fan_idx] * self._ahu_fan_s + self._ahu_fan_m
        ahu_run = obs[self._ahu_run_idx] * self._ahu_run_s + self._ahu_run_m
        ahu_creq = obs[self._ahu_creq_idx] * self._ahu_creq_s + self._ahu_creq_m

        hws_temp_k = float(obs[self._idx_hws_temp]) * self._dn_hws_temp[1] + self._dn_hws_temp[0]
        hws_temp_sp_k = (
            float(obs[self._idx_hws_temp_sp]) * self._dn_hws_temp_sp[1] + self._dn_hws_temp_sp[0]
        )
        hws_dp_s = float(obs[self._idx_hws_dp_s]) * self._dn_hws_dp_s[1] + self._dn_hws_dp_s[0]
        hws_dp_sp = float(obs[self._idx_hws_dp_sp]) * self._dn_hws_dp_sp[1] + self._dn_hws_dp_sp[0]
        hws_heat_req = (
            float(obs[self._idx_hws_heat_req]) * self._dn_hws_heat_req[1] + self._dn_hws_heat_req[0]
        )
        hws_run = float(obs[self._idx_hws_run]) * self._dn_hws_run[1] + self._dn_hws_run[0]

        z_temp_k = obs[self._z_temp_idx] * self._z_temp_s + self._z_temp_m
        z_hsp_k = obs[self._z_hsp_idx] * self._z_hsp_s + self._z_hsp_m
        z_csp_k = obs[self._z_csp_idx] * self._z_csp_s + self._z_csp_m
        z_damp = obs[self._z_damp_idx] * self._z_damp_s + self._z_damp_m
        z_rh = obs[self._z_rh_idx] * self._z_rh_s + self._z_rh_m

        # --- 2. Update strictly causal temporal buffers ---
        self._oat_history.append(oat_k)
        n_oat = len(self._oat_history)
        oat_d15m = (oat_k - self._oat_history[-4]) / 5.0 if n_oat >= 4 else 0.0
        oat_d1h = (oat_k - self._oat_history[-13]) / 10.0 if n_oat >= 13 else 0.0
        oat_d3h = (oat_k - self._oat_history[-37]) / 15.0 if n_oat >= 37 else 0.0
        oat_d6h = (oat_k - self._oat_history[-73]) / 20.0 if n_oat >= 73 else 0.0

        if self._oat_ema_fast is None:
            self._oat_ema_fast = oat_k
            self._oat_ema_slow = oat_k
        else:
            self._oat_ema_fast = (1.0 - EMA_ALPHA_1H) * self._oat_ema_fast + EMA_ALPHA_1H * oat_k
            self._oat_ema_slow = (1.0 - EMA_ALPHA_6H) * self._oat_ema_slow + EMA_ALPHA_6H * oat_k

        oat_hist_arr = np.fromiter(self._oat_history, dtype=np.float64, count=n_oat)
        oat_mean_24h = float(np.mean(oat_hist_arr))
        oat_std_24h = float(np.std(oat_hist_arr))

        hws_delta_1 = (
            (hws_temp_k - self._prev_hws_temp) / 5.0 if self._prev_hws_temp is not None else 0.0
        )
        self._prev_hws_temp = hws_temp_k
        if self._hws_temp_ema is None:
            self._hws_temp_ema = hws_temp_k
        else:
            self._hws_temp_ema = (1.0 - EMA_ALPHA_1H) * self._hws_temp_ema + EMA_ALPHA_1H * hws_temp_k

        if self._prev_ahu_sup_temp is None:
            ahu_tsup_delta_1 = np.zeros(self.num_ahus, dtype=np.float64)
        else:
            ahu_tsup_delta_1 = (ahu_tsup_k - self._prev_ahu_sup_temp) / 5.0
        self._prev_ahu_sup_temp = ahu_tsup_k.copy()

        self._zone_temp_history.append(z_temp_k.copy())
        n_zt = len(self._zone_temp_history)
        z_d1 = (z_temp_k - self._zone_temp_history[-2]) / 2.0 if n_zt >= 2 else np.zeros(self.num_zones)
        z_d15m = (z_temp_k - self._zone_temp_history[-4]) / 3.0 if n_zt >= 4 else np.zeros(self.num_zones)
        z_d1h = (z_temp_k - self._zone_temp_history[-13]) / 5.0 if n_zt >= 13 else np.zeros(self.num_zones)
        if self._zone_temp_ema is None:
            self._zone_temp_ema = z_temp_k.copy()
        else:
            self._zone_temp_ema = (
                (1.0 - EMA_ALPHA_1H) * self._zone_temp_ema + EMA_ALPHA_1H * z_temp_k
            )

        # --- 3. Local time features directly from simulator's consistent clock ---
        hod_sin_1 = float(obs[self._idx_hod_sin])
        hod_cos_1 = float(obs[self._idx_hod_cos])
        hod_sin_2 = 2.0 * hod_sin_1 * hod_cos_1
        hod_cos_2 = 2.0 * hod_cos_1 * hod_cos_1 - 1.0
        dow_sin_1 = float(obs[self._idx_dow_sin])
        dow_cos_1 = float(obs[self._idx_dow_cos])

        hod_rad = math.atan2(hod_sin_1, hod_cos_1) % (2.0 * math.pi)
        local_hour = hod_rad * (24.0 / (2.0 * math.pi))
        hrs_to_morning = _signed_cyclic_hours(self.morning_start_hour, local_hour) / 12.0
        hrs_to_evening = _signed_cyclic_hours(self.evening_start_hour, local_hour) / 12.0

        comfort_now = float(obs[self._idx_comfort_now])
        comfort_soon = float(obs[self._idx_comfort_soon])
        # The environment encodes the integer count as (count - c) / (c + 1).
        # Round after inversion to remove float32 error, especially at zero.
        scale = self.occupancy_normalization_constant
        occupants = round(float(obs[self._idx_num_occ]) * (scale + 1.0) + scale)
        occ_per_zone = float(np.clip(occupants / self.num_zones, 0.0, 5.0))

        # --- 4. Zone thermal errors and comfort margins ---
        z_mid_k = 0.5 * (z_hsp_k + z_csp_k)
        z_err_mid = (z_temp_k - z_mid_k) / 5.0
        z_margin_heat = (z_temp_k - z_hsp_k) / 5.0
        z_margin_cool = (z_csp_k - z_temp_k) / 5.0

        cold_viol = np.maximum(0.0, z_hsp_k - z_temp_k) / 5.0
        hot_viol = np.maximum(0.0, z_temp_k - z_csp_k) / 5.0

        # --- 5. Assemble Global features (D_GLOBAL = 25) ---
        global_features = np.array(
            [
                (oat_k - 293.15) / 20.0,
                oat_d15m,
                oat_d1h,
                oat_d3h,
                oat_d6h,
                (oat_k - self._oat_ema_fast) / 5.0,
                (oat_k - self._oat_ema_slow) / 10.0,
                (oat_k - oat_mean_24h) / 15.0,
                oat_std_24h / 10.0,
                min(n_oat, 288) / 288.0,
                hod_sin_1,
                hod_cos_1,
                hod_sin_2,
                hod_cos_2,
                dow_sin_1,
                dow_cos_1,
                comfort_now,
                comfort_soon,
                hrs_to_morning,
                hrs_to_evening,
                occ_per_zone,
                float(np.mean(z_err_mid)),
                float(np.max(cold_viol)),
                float(np.max(hot_viol)),
                has_prev,
            ],
            dtype=np.float32,
        )

        # --- 6. Assemble Plant features (D_PLANT = 12) ---
        prev_plant_disc = float(prev_act.plant_discrete) if prev_act is not None else 0.0
        prev_plant_w = float(prev_act.plant_continuous[0]) if prev_act is not None else 0.0
        prev_plant_dp = float(prev_act.plant_continuous[1]) if prev_act is not None else 0.0
        plant_features = np.array(
            [
                (hws_temp_k - 330.0) / 20.0,
                (hws_temp_sp_k - 330.0) / 20.0,
                (hws_temp_k - hws_temp_sp_k) / 10.0,
                hws_delta_1,
                (hws_temp_k - self._hws_temp_ema) / 10.0,
                (hws_dp_s - 10.0) / 10.0,
                (hws_dp_sp - 10.0) / 10.0,
                hws_heat_req / float(self.num_zones),
                hws_run,
                prev_plant_disc,
                prev_plant_w,
                prev_plant_dp,
            ],
            dtype=np.float32,
        )

        # --- 7. Assemble AHU features (K, D_AHU = 22) ---
        ahu_features = np.empty((self.num_ahus, D_AHU), dtype=np.float32)
        ahu_features[:, 0] = (ahu_tsup_k - 295.0) / 10.0
        ahu_features[:, 1] = (ahu_tsup_sp_k - 295.0) / 10.0
        ahu_features[:, 2] = (ahu_tsup_k - ahu_tsup_sp_k) / 5.0
        ahu_features[:, 3] = ahu_tsup_delta_1
        ahu_features[:, 4] = (ahu_tsup_k - ahu_oat_k) / 20.0
        ahu_features[:, 5] = (ahu_pstat_pa - 1000.0) / 1000.0
        ahu_features[:, 6] = (ahu_pstat_sp_pa - 1000.0) / 1000.0
        ahu_features[:, 7] = ahu_recirc
        ahu_features[:, 8] = ahu_flow / np.maximum(self._ahu_zone_counts * VAV_MAX_AIRFLOW_M3S, 1e-6)
        ahu_features[:, 9] = np.where(
            ahu_flow > 1e-3, np.clip(ahu_oaflow / np.maximum(ahu_flow, 1e-3), 0.0, 1.0), 0.0
        )
        ahu_features[:, 10] = ahu_fan
        ahu_features[:, 11] = ahu_run
        ahu_features[:, 12] = ahu_creq / np.maximum(self._ahu_zone_counts, 1.0)
        ahu_features[:, 13] = self._ahu_zone_share

        for k, z_idxs in enumerate(self._ahu_zone_lists):
            if z_idxs.size > 0:
                ahu_features[k, 14] = float(np.mean(z_err_mid[z_idxs]))
                ahu_features[k, 15] = float(np.min(z_margin_heat[z_idxs]))
                ahu_features[k, 16] = float(np.min(z_margin_cool[z_idxs]))
                ahu_features[k, 17] = float(np.mean(z_rh[z_idxs]))
            else:
                ahu_features[k, 14:18] = 0.0

        if prev_act is not None:
            ahu_features[:, 18] = prev_act.ahu_discrete.astype(np.float32)
            ahu_features[:, 19:22] = prev_act.ahu_continuous
        else:
            ahu_features[:, 18:22] = 0.0

        # --- 8. Assemble Zone features (V, D_ZONE = 20) ---
        zone_features = np.empty((self.num_zones, D_ZONE), dtype=np.float32)
        zone_features[:, 0] = (z_temp_k - 295.0) / 5.0
        zone_features[:, 1] = (z_hsp_k - 295.0) / 5.0
        zone_features[:, 2] = (z_csp_k - 295.0) / 5.0
        zone_features[:, 3] = z_err_mid
        zone_features[:, 4] = z_margin_heat
        zone_features[:, 5] = z_margin_cool
        zone_features[:, 6] = (z_temp_k - oat_k) / 20.0
        zone_features[:, 7] = (z_temp_k - ahu_tsup_k[self.zone_to_ahu]) / 10.0
        zone_features[:, 8] = z_d1
        zone_features[:, 9] = z_d15m
        zone_features[:, 10] = z_d1h
        zone_features[:, 11] = (z_temp_k - self._zone_temp_ema) / 3.0
        zone_features[:, 12] = z_damp
        zone_features[:, 13] = z_rh
        zone_features[:, 14] = self._zone_rel_area
        zone_features[:, 15] = self._zone_ext_exposure
        zone_features[:, 16] = self._zone_int_wall_ratio
        zone_features[:, 17] = self._zone_has_geometry
        if prev_act is not None:
            zone_features[:, 18:20] = prev_act.zone_continuous
        else:
            zone_features[:, 18:20] = 0.0

        # Final finiteness guard
        for name, arr in (
            ("global_features", global_features),
            ("plant_features", plant_features),
            ("ahu_features", ahu_features),
            ("zone_features", zone_features),
        ):
            if not np.all(np.isfinite(arr)):
                raise RepresentationError(f"Extracted {name} contains NaN or Inf values")

        self.step_count += 1
        return StructuredObservation(
            global_features=global_features,
            plant_features=plant_features,
            ahu_features=ahu_features,
            zone_features=zone_features,
            zone_to_ahu=self.zone_to_ahu.copy(),
            zone_edge_index=self.zone_edge_index.copy(),
            zone_edge_weight=self.zone_edge_weight.copy(),
            ahu_ids=self.ahu_ids,
            zone_ids=self.zone_ids,
        )
