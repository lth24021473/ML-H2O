"""Scale-free, metadata-driven hybrid action codec for Smart Buildings HVAC control.

Maps between:
1. Device-structured tensors (invariant feature width, variable K AHUs and V zones):
   - ``ahu_discrete``:      int32,   shape (K,),    values in {0, 1}
   - ``plant_discrete``:    int,     scalar,        value in {0, 1}
   - ``ahu_continuous``:    float32, shape (K, 3),  [supply_air_temp, static_pressure, recirculation] in [-1, 1]
   - ``plant_continuous``:  float32, shape (2,),    [supply_water_temp, differential_pressure] in [-1, 1]
   - ``zone_continuous``:   float32, shape (V, 2),  [supply_air_damper, reheat_valve] in [-1, 1]
2. Official simulator hybrid action dict:
   - ``continuous_action``: float32, shape (3K + 2 + 2V,), bounds [-1, 1]
   - ``discrete_action``:   int32,   shape (K + 1,),       values {0, 1}

Strictly uses index tables from ``building_meta_data``; never hardcodes actuator offsets
and never injects physics heuristics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import re
from typing import Any

import numpy as np

# Matches smart_buildings/smart_control/utils/bounded_action_normalizer.py
ACTION_TOLERANCE = 1e-5

AHU_CONTINUOUS_FIELDS: tuple[str, ...] = (
    "supply_air_temperature_setpoint",
    "supply_air_static_pressure_setpoint",
    "recirculation_percentage_command",
)
PLANT_CONTINUOUS_FIELDS: tuple[str, ...] = (
    "supply_water_temperature_setpoint",
    "differential_pressure_setpoint",
)
ZONE_CONTINUOUS_FIELDS: tuple[str, ...] = (
    "supply_air_damper_percentage_command",
    "reheat_valve_percentage_command",
)


class ActionCodecError(ValueError):
    """Raised on invalid metadata action indices or malformed hybrid/structured actions."""


@dataclass(frozen=True)
class StructuredAction:
    """Per-device hybrid action representation with variable K (AHUs) and V (zones)."""

    ahu_discrete: np.ndarray      # int32,   (K,)
    plant_discrete: int           # int,     {0, 1}
    ahu_continuous: np.ndarray    # float32, (K, 3)
    plant_continuous: np.ndarray  # float32, (2,)
    zone_continuous: np.ndarray   # float32, (V, 2)


def _room_to_vav(room_id: str) -> str:
    if room_id.startswith("VAV_"):
        return room_id
    if room_id.startswith("room_"):
        return "VAV_" + room_id[len("room_") :]
    return room_id


def _validate_binary_array(arr: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.shape != expected_shape:
        raise ActionCodecError(f"{name} has shape {raw.shape}, expected {expected_shape}")
    if raw.dtype.kind == "b":
        return raw.astype(np.int32)
    if raw.dtype.kind in ("i", "u"):
        if not np.all((raw == 0) | (raw == 1)):
            raise ActionCodecError(f"{name} must contain only {{0, 1}}, got {raw.tolist()}")
        return raw.astype(np.int32)
    if raw.dtype.kind == "f":
        if not np.all(np.isfinite(raw)):
            raise ActionCodecError(f"{name} contains NaN/Inf")
        if not np.all((raw == 0.0) | (raw == 1.0)):
            raise ActionCodecError(f"{name} must contain exact {{0, 1}} values, got {raw.tolist()}")
        return raw.astype(np.int32)
    raise ActionCodecError(f"{name} has unsupported dtype {raw.dtype}")


def _validate_continuous_array(
    arr: Any,
    expected_shape: tuple[int, ...],
    name: str,
    *,
    clip_continuous: bool = False,
) -> np.ndarray:
    raw = np.asarray(arr, dtype=np.float32)
    if raw.shape != expected_shape:
        raise ActionCodecError(f"{name} has shape {raw.shape}, expected {expected_shape}")
    if not np.all(np.isfinite(raw)):
        raise ActionCodecError(f"{name} contains NaN or Inf values")
    if clip_continuous:
        return np.clip(raw, -1.0, 1.0).astype(np.float32, copy=False)
    if np.any(raw < -1.0 - ACTION_TOLERANCE) or np.any(raw > 1.0 + ACTION_TOLERANCE):
        raise ActionCodecError(
            f"{name} out of bounds [-1, 1] (min={float(np.min(raw)):.6f}, max={float(np.max(raw)):.6f})"
        )
    return np.clip(raw, -1.0, 1.0).astype(np.float32, copy=False)


class HybridActionCodec:
    """Metadata-driven bidirectional codec between structured device actions and simulator dicts."""

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Mapping[str, Any] | None = None,
    ) -> None:
        if "ahu_zone_assignments" not in building_meta_data:
            raise ActionCodecError("building_meta_data missing 'ahu_zone_assignments'")

        ahu_map: Mapping[str, list[str]] = building_meta_data["ahu_zone_assignments"]
        self.ahu_ids: tuple[str, ...] = tuple(ahu_map.keys())
        self.num_ahus: int = len(self.ahu_ids)

        # Preserve explicit zone_order if supplied, otherwise follow AHU assignments in order.
        declared_zones: list[str] = []
        seen_zones: set[str] = set()
        for ahu_id in self.ahu_ids:
            for room_id in ahu_map[ahu_id]:
                if room_id in seen_zones:
                    raise ActionCodecError(f"Duplicate zone {room_id!r} in ahu_zone_assignments")
                seen_zones.add(room_id)
                declared_zones.append(room_id)

        if "zone_order" in building_meta_data and building_meta_data["zone_order"] is not None:
            requested_order = list(building_meta_data["zone_order"])
            if set(requested_order) != seen_zones or len(requested_order) != len(declared_zones):
                raise ActionCodecError(
                    "building_meta_data['zone_order'] must be a permutation of assigned zones."
                )
            self.zone_ids: tuple[str, ...] = tuple(requested_order)
        else:
            self.zone_ids = tuple(declared_zones)

        self.vav_ids: tuple[str, ...] = tuple(_room_to_vav(z) for z in self.zone_ids)
        self.num_zones: int = len(self.zone_ids)

        self.n_continuous: int = int(building_meta_data["n_continuous_action"])
        self.n_discrete: int = int(building_meta_data["n_discrete_action"])

        expected_cont = 3 * self.num_ahus + 2 + 2 * self.num_zones
        expected_disc = self.num_ahus + 1
        if self.n_continuous != expected_cont:
            raise ActionCodecError(
                f"n_continuous_action={self.n_continuous} does not match 3K+2+2V={expected_cont} "
                f"(K={self.num_ahus}, V={self.num_zones})"
            )
        if self.n_discrete != expected_disc:
            raise ActionCodecError(
                f"n_discrete_action={self.n_discrete} does not match K+1={expected_disc} "
                f"(K={self.num_ahus})"
            )

        if action_spec is not None:
            spec_cont = tuple(action_spec["continuous_action"].shape)
            spec_disc = tuple(action_spec["discrete_action"].shape)
            if spec_cont != (self.n_continuous,):
                raise ActionCodecError(
                    f"action_spec continuous shape {spec_cont} != ({self.n_continuous},)"
                )
            if spec_disc != (self.n_discrete,):
                raise ActionCodecError(
                    f"action_spec discrete shape {spec_disc} != ({self.n_discrete},)"
                )

        # Read continuous index tables strictly from metadata (never hardcoded offsets).
        temp_indices = [int(i) for i in building_meta_data["temp_indices"]]
        pressure_indices = [int(i) for i in building_meta_data["pressure_indices"]]
        recirc_indices = [int(i) for i in building_meta_data["recirculation_indices"]]
        water_indices = [int(i) for i in building_meta_data["water_indices"]]
        zone_act_map: Mapping[str, Mapping[str, int]] = building_meta_data["zone_action_indices"]

        if len(temp_indices) != self.num_ahus:
            raise ActionCodecError(
                f"temp_indices length {len(temp_indices)} != num_ahus {self.num_ahus}"
            )
        if len(recirc_indices) != self.num_ahus:
            raise ActionCodecError(
                f"recirculation_indices length {len(recirc_indices)} != num_ahus {self.num_ahus}"
            )
        if len(pressure_indices) != self.num_ahus + 1:
            raise ActionCodecError(
                f"pressure_indices length {len(pressure_indices)} != num_ahus+1 {self.num_ahus + 1}"
            )
        if len(water_indices) != 1:
            raise ActionCodecError(f"water_indices length {len(water_indices)} != 1")

        self.ahu_temp_indices = np.asarray(temp_indices, dtype=np.int32)
        self.ahu_pressure_indices = np.asarray(pressure_indices[: self.num_ahus], dtype=np.int32)
        self.ahu_recirc_indices = np.asarray(recirc_indices, dtype=np.int32)
        self.plant_water_temp_index = int(water_indices[0])
        self.plant_dp_index = int(pressure_indices[self.num_ahus])

        damper_idx: list[int] = []
        reheat_idx: list[int] = []
        for vav_id in self.vav_ids:
            if vav_id not in zone_act_map:
                raise ActionCodecError(f"Missing zone_action_indices entry for {vav_id!r}")
            entry = zone_act_map[vav_id]
            for field in ZONE_CONTINUOUS_FIELDS:
                if field not in entry:
                    raise ActionCodecError(f"Missing action field {field!r} for {vav_id!r}")
            damper_idx.append(int(entry["supply_air_damper_percentage_command"]))
            reheat_idx.append(int(entry["reheat_valve_percentage_command"]))

        self.zone_damper_indices = np.asarray(damper_idx, dtype=np.int32)
        self.zone_reheat_indices = np.asarray(reheat_idx, dtype=np.int32)

        # Discrete index mapping (official metadata exposes n_discrete_action = K + 1 with
        # [0..K-1] for ahu_1..ahu_K and K for HWS plant). When falling back to positional indices,
        # guard against accidental lexicographic reordering (e.g. ahu_10 before ahu_2).
        if "ahu_discrete_indices" in building_meta_data:
            ahu_disc = [int(i) for i in building_meta_data["ahu_discrete_indices"]]
        else:
            nums = [
                int(m.group(1))
                for aid in self.ahu_ids
                for m in [re.search(r"(\d+)$", aid)]
                if m is not None
            ]
            if len(nums) == self.num_ahus and nums != sorted(nums):
                raise ActionCodecError(
                    f"ahu_zone_assignments keys {list(self.ahu_ids)} are not in ascending numeric "
                    "order while ahu_discrete_indices is omitted; supply explicit "
                    "ahu_discrete_indices to avoid actuator misalignment."
                )
            ahu_disc = list(range(self.num_ahus))
        plant_disc = int(building_meta_data.get("plant_discrete_index", self.num_ahus))

        if len(ahu_disc) != self.num_ahus:
            raise ActionCodecError(
                f"ahu_discrete_indices length {len(ahu_disc)} != num_ahus {self.num_ahus}"
            )
        self.ahu_discrete_indices = np.asarray(ahu_disc, dtype=np.int32)
        self.plant_discrete_index = plant_disc

        # Verify exact bijection of both continuous and discrete actuator index tables.
        all_cont = (
            list(self.ahu_temp_indices.tolist())
            + list(self.ahu_pressure_indices.tolist())
            + list(self.ahu_recirc_indices.tolist())
            + [self.plant_water_temp_index, self.plant_dp_index]
            + list(self.zone_damper_indices.tolist())
            + list(self.zone_reheat_indices.tolist())
        )
        if len(all_cont) != self.n_continuous or set(all_cont) != set(range(self.n_continuous)):
            raise ActionCodecError(
                "Continuous action indices do not form an exact bijection over "
                f"[0, {self.n_continuous}): covered={len(set(all_cont))}, total={len(all_cont)}"
            )

        all_disc = list(self.ahu_discrete_indices.tolist()) + [self.plant_discrete_index]
        if len(all_disc) != self.n_discrete or set(all_disc) != set(range(self.n_discrete)):
            raise ActionCodecError(
                "Discrete action indices do not form an exact bijection over "
                f"[0, {self.n_discrete}): covered={len(set(all_disc))}, total={len(all_disc)}"
            )

    def encode(
        self,
        raw_action: Mapping[str, Any],
        *,
        clip_continuous: bool = False,
    ) -> StructuredAction:
        """Convert official flat simulator action dict -> per-device StructuredAction."""
        if not isinstance(raw_action, Mapping):
            raise ActionCodecError(f"raw_action must be a mapping, got {type(raw_action).__name__}")
        if "continuous_action" not in raw_action or "discrete_action" not in raw_action:
            raise ActionCodecError(
                "raw_action must contain both 'continuous_action' and 'discrete_action'"
            )

        cont = _validate_continuous_array(
            raw_action["continuous_action"],
            (self.n_continuous,),
            "continuous_action",
            clip_continuous=clip_continuous,
        )
        disc = _validate_binary_array(
            raw_action["discrete_action"],
            (self.n_discrete,),
            "discrete_action",
        )

        ahu_discrete = disc[self.ahu_discrete_indices].astype(np.int32, copy=True)
        plant_discrete = int(disc[self.plant_discrete_index])

        ahu_continuous = np.empty((self.num_ahus, 3), dtype=np.float32)
        if self.num_ahus > 0:
            ahu_continuous[:, 0] = cont[self.ahu_temp_indices]
            ahu_continuous[:, 1] = cont[self.ahu_pressure_indices]
            ahu_continuous[:, 2] = cont[self.ahu_recirc_indices]

        plant_continuous = np.array(
            [cont[self.plant_water_temp_index], cont[self.plant_dp_index]],
            dtype=np.float32,
        )

        zone_continuous = np.empty((self.num_zones, 2), dtype=np.float32)
        if self.num_zones > 0:
            zone_continuous[:, 0] = cont[self.zone_damper_indices]
            zone_continuous[:, 1] = cont[self.zone_reheat_indices]

        return StructuredAction(
            ahu_discrete=ahu_discrete,
            plant_discrete=plant_discrete,
            ahu_continuous=ahu_continuous,
            plant_continuous=plant_continuous,
            zone_continuous=zone_continuous,
        )

    def decode(
        self,
        structured: StructuredAction,
        *,
        clip_continuous: bool = False,
    ) -> dict[str, np.ndarray]:
        """Convert per-device StructuredAction -> official flat simulator action dict."""
        if not isinstance(structured, StructuredAction):
            raise ActionCodecError(
                f"Expected StructuredAction, got {type(structured).__name__}"
            )

        ahu_disc = _validate_binary_array(
            structured.ahu_discrete, (self.num_ahus,), "ahu_discrete"
        )
        plant_disc_arr = _validate_binary_array(
            np.asarray(structured.plant_discrete), (), "plant_discrete"
        )
        plant_disc = int(plant_disc_arr.item())

        ahu_cont = _validate_continuous_array(
            structured.ahu_continuous,
            (self.num_ahus, 3),
            "ahu_continuous",
            clip_continuous=clip_continuous,
        )
        plant_cont = _validate_continuous_array(
            structured.plant_continuous,
            (2,),
            "plant_continuous",
            clip_continuous=clip_continuous,
        )
        zone_cont = _validate_continuous_array(
            structured.zone_continuous,
            (self.num_zones, 2),
            "zone_continuous",
            clip_continuous=clip_continuous,
        )

        continuous = np.empty(self.n_continuous, dtype=np.float32)
        if self.num_ahus > 0:
            continuous[self.ahu_temp_indices] = ahu_cont[:, 0]
            continuous[self.ahu_pressure_indices] = ahu_cont[:, 1]
            continuous[self.ahu_recirc_indices] = ahu_cont[:, 2]
        continuous[self.plant_water_temp_index] = plant_cont[0]
        continuous[self.plant_dp_index] = plant_cont[1]
        if self.num_zones > 0:
            continuous[self.zone_damper_indices] = zone_cont[:, 0]
            continuous[self.zone_reheat_indices] = zone_cont[:, 1]

        discrete = np.empty(self.n_discrete, dtype=np.int32)
        if self.num_ahus > 0:
            discrete[self.ahu_discrete_indices] = ahu_disc
        discrete[self.plant_discrete_index] = plant_disc

        return {
            "continuous_action": continuous,
            "discrete_action": discrete,
        }

    def zero_action(self, *, ahu_on: int = 0, plant_on: int = 0) -> StructuredAction:
        """Return a valid structured action with continuous values at 0.0 and given discrete state."""
        return StructuredAction(
            ahu_discrete=np.full(self.num_ahus, int(ahu_on), dtype=np.int32),
            plant_discrete=int(plant_on),
            ahu_continuous=np.zeros((self.num_ahus, 3), dtype=np.float32),
            plant_continuous=np.zeros(2, dtype=np.float32),
            zone_continuous=np.zeros((self.num_zones, 2), dtype=np.float32),
        )
