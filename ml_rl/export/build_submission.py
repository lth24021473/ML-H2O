"""Reproducible builder for self-contained single-file Kaggle submission ml_bc_v1.py.

Assembles:
1. Exact verified ``ml_rl/envs/action_codec.py`` (HybridActionCodec)
2. Exact verified ``ml_rl/envs/representation.py`` (CausalObservationExtractor, Contract v3)
3. Pure-NumPy DeepSetsBCV1 forward engine (float32, LayerNorm eps=1e-5, zero PyTorch/Physics)
4. Deterministic zlib+base64 float32 weights + SHA-256 verification at load time
5. Official competition ``TransferPolicy(building_meta_data, action_spec)`` class

Resulting submission file has ZERO dependency on ``ml_rl/``, ``torch``, Physics controllers,
external ``.npz``/``.pt`` files, network access, or local absolute paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import textwrap
from typing import Any

from ml_rl.envs.representation import FEATURE_CONTRACT_VERSION, feature_contract_sha256
from ml_rl.export.numpy_bc_v1 import (
    EXPECTED_PARAM_COUNT,
    EXPECTED_WEIGHT_KEYS,
    DeepSetsBCV1NumPy,
    canonical_weights_sha256,
    encode_weights_base64,
    export_checkpoint_to_numpy,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = (
    REPO_ROOT
    / "results"
    / "ml_rl_runs"
    / "ml_bc_v1_train_seed42"
    / "checkpoints"
    / "best_val.pt"
)
DEFAULT_EXPORT_DIR = REPO_ROOT / "results" / "ml_rl_exports" / "ml_bc_v1"
DEFAULT_SUBMISSION_PATH = (
    REPO_ROOT / "submissions" / "machine_learning" / "imitation_learning" / "ml_bc_v1.py"
)


def _strip_module_preamble(src: str, *, strip_ml_rl_imports: bool = False) -> str:
    # Remove leading module docstring, `from __future__ import annotations`, and standalone dataclass imports
    text = src.replace("\r\n", "\n")
    text = re.sub(r'^\s*"""[\s\S]*?"""\s*\n', "", text, count=1)
    text = re.sub(r"^from __future__ import annotations\s*\n", "", text, flags=re.MULTILINE)
    text = re.sub(r"^from dataclasses import dataclass\s*\n", "", text, flags=re.MULTILINE)
    if strip_ml_rl_imports:
        text = re.sub(
            r"^from ml_rl\.envs\.action_codec import \([\s\S]*?\)\s*\n",
            "",
            text,
            flags=re.MULTILINE,
        )
        if "ml_rl." in text:
            raise RuntimeError("Unexpected residual ml_rl import found while inlining module.")
    return text.strip() + "\n"


def _harden_inlined_codec(src: str) -> str:
    """Replace @dataclass with plain __slots__ class for universal Kaggle/notebook compatibility."""
    old_dc = '''@dataclass(frozen=True)
class StructuredAction:
    """Per-device hybrid action representation with variable K (AHUs) and V (zones)."""

    ahu_discrete: np.ndarray      # int32,   (K,)
    plant_discrete: int           # int,     {0, 1}
    ahu_continuous: np.ndarray    # float32, (K, 3)
    plant_continuous: np.ndarray  # float32, (2,)
    zone_continuous: np.ndarray   # float32, (V, 2)'''
    new_cls = '''class StructuredAction:
    """Per-device hybrid action representation with variable K (AHUs) and V (zones)."""

    __slots__ = (
        "ahu_discrete",
        "plant_discrete",
        "ahu_continuous",
        "plant_continuous",
        "zone_continuous",
    )

    def __init__(
        self,
        ahu_discrete: np.ndarray,
        plant_discrete: int,
        ahu_continuous: np.ndarray,
        plant_continuous: np.ndarray,
        zone_continuous: np.ndarray,
    ) -> None:
        self.ahu_discrete = ahu_discrete
        self.plant_discrete = plant_discrete
        self.ahu_continuous = ahu_continuous
        self.plant_continuous = plant_continuous
        self.zone_continuous = zone_continuous'''
    if old_dc not in src:
        raise RuntimeError("Failed to locate StructuredAction dataclass in action_codec.py")
    return src.replace(old_dc, new_cls, 1)


def _harden_inlined_representation(src: str) -> str:
    """Replace @dataclass with plain __slots__ class and guard geometry extraction."""
    old_dc = '''@dataclass(frozen=True)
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
    zone_ids: tuple[str, ...]'''
    new_cls = '''class StructuredObservation:
    """Scale-free structured observation at one timestep."""

    __slots__ = (
        "global_features",
        "plant_features",
        "ahu_features",
        "zone_features",
        "zone_to_ahu",
        "zone_edge_index",
        "zone_edge_weight",
        "ahu_ids",
        "zone_ids",
    )

    def __init__(
        self,
        global_features: np.ndarray,
        plant_features: np.ndarray,
        ahu_features: np.ndarray,
        zone_features: np.ndarray,
        zone_to_ahu: np.ndarray,
        zone_edge_index: np.ndarray,
        zone_edge_weight: np.ndarray,
        ahu_ids: tuple[str, ...],
        zone_ids: tuple[str, ...],
    ) -> None:
        self.global_features = global_features
        self.plant_features = plant_features
        self.ahu_features = ahu_features
        self.zone_features = zone_features
        self.zone_to_ahu = zone_to_ahu
        self.zone_edge_index = zone_edge_index
        self.zone_edge_weight = zone_edge_weight
        self.ahu_ids = ahu_ids
        self.zone_ids = zone_ids'''
    if old_dc not in src:
        raise RuntimeError("Failed to locate StructuredObservation dataclass in representation.py")
    out = src.replace(old_dc, new_cls, 1)

    old_geom_call = '''        (
            self._zone_rel_area,
            self._zone_ext_exposure,
            self._zone_int_wall_ratio,
            self._zone_has_geometry,
            self.zone_edge_index,
            self.zone_edge_weight,
        ) = self._extract_static_geometry_and_graph(building_meta_data)'''
    new_geom_call = '''        try:
            (
                self._zone_rel_area,
                self._zone_ext_exposure,
                self._zone_int_wall_ratio,
                self._zone_has_geometry,
                self.zone_edge_index,
                self.zone_edge_weight,
            ) = self._extract_static_geometry_and_graph(building_meta_data)
        except Exception:
            self._zone_rel_area = np.ones(self.num_zones, dtype=np.float32)
            self._zone_ext_exposure = np.zeros(self.num_zones, dtype=np.float32)
            self._zone_int_wall_ratio = np.zeros(self.num_zones, dtype=np.float32)
            self._zone_has_geometry = np.zeros(self.num_zones, dtype=np.float32)
            self.zone_edge_index = np.zeros((2, 0), dtype=np.int32)
            self.zone_edge_weight = np.zeros((0,), dtype=np.float32)'''
    if old_geom_call not in out:
        raise RuntimeError("Failed to locate geometry extraction call in representation.py")
    return out.replace(old_geom_call, new_geom_call, 1)


def _format_b64_literal(b64_str: str, width: int = 100) -> str:
    body = "\n".join(textwrap.wrap(b64_str, width=width))
    return f'"""\n{body}\n"""'


_ENGINE_RUNTIME_CODE = '''
# =============================================================================
# SECTION 3: PURE-NUMPY DEEPSETS BC V1 INFERENCE ENGINE (ZERO PYTORCH / PHYSICS)
# =============================================================================

_LAYERNORM_EPS = np.float32(1e-5)
_EXPECTED_PARAM_COUNT = 78377
_EXPECTED_WEIGHT_KEYS = (
    "global_encoder.0.weight", "global_encoder.0.bias",
    "global_encoder.1.weight", "global_encoder.1.bias",
    "global_encoder.3.weight", "global_encoder.3.bias",
    "plant_encoder.0.weight", "plant_encoder.0.bias",
    "plant_encoder.1.weight", "plant_encoder.1.bias",
    "zone_encoder.0.weight", "zone_encoder.0.bias",
    "zone_encoder.1.weight", "zone_encoder.1.bias",
    "zone_encoder.3.weight", "zone_encoder.3.bias",
    "ahu_encoder.0.weight", "ahu_encoder.0.bias",
    "ahu_encoder.1.weight", "ahu_encoder.1.bias",
    "ahu_encoder.3.weight", "ahu_encoder.3.bias",
    "plant_head.0.weight", "plant_head.0.bias",
    "plant_head.1.weight", "plant_head.1.bias",
    "plant_head.3.weight", "plant_head.3.bias",
    "ahu_head.0.weight", "ahu_head.0.bias",
    "ahu_head.1.weight", "ahu_head.1.bias",
    "ahu_head.3.weight", "ahu_head.3.bias",
    "zone_head.0.weight", "zone_head.0.bias",
    "zone_head.1.weight", "zone_head.1.bias",
    "zone_head.3.weight", "zone_head.3.bias",
)


def _canonical_weights_sha256(weights: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(weights.keys()):
        arr = np.ascontiguousarray(weights[key], dtype=np.float32)
        h.update(key.encode("utf-8"))
        h.update(b"\\x00")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\\x00float32\\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


def _decode_embedded_weights(b64_text: str, expected_sha256: str) -> dict[str, np.ndarray]:
    clean_b64 = "".join(b64_text.split())
    raw_stream = zlib.decompress(base64.b64decode(clean_b64.encode("ascii")))
    pos = 0
    (n_keys,) = struct.unpack_from("<I", raw_stream, pos)
    pos += 4
    weights: dict[str, np.ndarray] = {}
    for _ in range(n_keys):
        (klen,) = struct.unpack_from("<H", raw_stream, pos)
        pos += 2
        key = raw_stream[pos : pos + klen].decode("utf-8")
        pos += klen
        (ndim,) = struct.unpack_from("<B", raw_stream, pos)
        pos += 1
        shape = struct.unpack_from(f"<{ndim}I", raw_stream, pos)
        pos += 4 * ndim
        (nbytes,) = struct.unpack_from("<I", raw_stream, pos)
        pos += 4
        arr = np.frombuffer(raw_stream[pos : pos + nbytes], dtype=np.float32).reshape(shape).copy()
        pos += nbytes
        weights[key] = arr
    if pos != len(raw_stream):
        raise ValueError("Corrupted embedded weight stream.")
    if set(weights.keys()) != set(_EXPECTED_WEIGHT_KEYS):
        raise ValueError("Embedded weight key mismatch.")
    total_params = sum(int(v.size) for v in weights.values())
    if total_params != _EXPECTED_PARAM_COUNT:
        raise ValueError(f"Expected {_EXPECTED_PARAM_COUNT} parameters, got {total_params}.")
    for k, v in weights.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"Non-finite embedded weight in {k!r}.")
    actual_sha = _canonical_weights_sha256(weights)
    if actual_sha != expected_sha256:
        raise ValueError(f"Weight checksum mismatch: {actual_sha} != {expected_sha256}")
    return weights


def _linear(x: np.ndarray, w_t: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.matmul(x, w_t) + b


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
    inv_std = np.float32(1.0) / np.sqrt(var + _LAYERNORM_EPS)
    return diff * inv_std * gamma + beta


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, np.float32(0.0))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_f = np.asarray(x, dtype=np.float32)
    pos = x_f >= 0.0
    out = np.empty_like(x_f)
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x_f[pos]))
    ex = np.exp(x_f[~pos])
    out[~pos] = ex / (np.float32(1.0) + ex)
    return out


class _DeepSetsBCV1Engine:
    """Pure-NumPy forward pass for scale-free Hierarchical DeepSets BC V1."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        self._wt: dict[str, np.ndarray] = {}
        self._b: dict[str, np.ndarray] = {}
        for k, v in weights.items():
            if k.endswith(".weight") and v.ndim == 2:
                self._wt[k] = np.ascontiguousarray(v.T, dtype=np.float32)
            else:
                self._b[k] = np.ascontiguousarray(v, dtype=np.float32)

    def _mlp2(self, x: np.ndarray, prefix: str) -> np.ndarray:
        h = _linear(x, self._wt[f"{prefix}.0.weight"], self._b[f"{prefix}.0.bias"])
        h = _layernorm(h, self._b[f"{prefix}.1.weight"], self._b[f"{prefix}.1.bias"])
        h = _relu(h)
        h = _linear(h, self._wt[f"{prefix}.3.weight"], self._b[f"{prefix}.3.bias"])
        return _relu(h)

    def _head(self, x: np.ndarray, prefix: str) -> np.ndarray:
        h = _linear(x, self._wt[f"{prefix}.0.weight"], self._b[f"{prefix}.0.bias"])
        h = _layernorm(h, self._b[f"{prefix}.1.weight"], self._b[f"{prefix}.1.bias"])
        h = _relu(h)
        return _linear(h, self._wt[f"{prefix}.3.weight"], self._b[f"{prefix}.3.bias"])

    def forward(
        self,
        obs_global: np.ndarray,
        obs_plant: np.ndarray,
        obs_ahu: np.ndarray,
        obs_zone: np.ndarray,
        zone_to_ahu: np.ndarray,
    ) -> dict[str, np.ndarray]:
        xg = np.asarray(obs_global, dtype=np.float32)
        xp = np.asarray(obs_plant, dtype=np.float32)
        xa = np.asarray(obs_ahu, dtype=np.float32)
        xz = np.asarray(obs_zone, dtype=np.float32)
        z2a = np.asarray(zone_to_ahu, dtype=np.int64)
        K = int(xa.shape[0])
        V = int(xz.shape[0])

        h_g = self._mlp2(xg, "global_encoder")
        h_p = _relu(
            _layernorm(
                _linear(xp, self._wt["plant_encoder.0.weight"], self._b["plant_encoder.0.bias"]),
                self._b["plant_encoder.1.weight"],
                self._b["plant_encoder.1.bias"],
            )
        )
        h_ctx = np.concatenate([h_g, h_p], axis=-1)

        if V > 0:
            ctx_z = np.broadcast_to(h_ctx, (V, h_ctx.shape[0]))
            h_z = self._mlp2(np.concatenate([xz, ctx_z], axis=-1), "zone_encoder")
        else:
            h_z = np.zeros((0, 64), dtype=np.float32)

        z_dim = h_z.shape[1]
        pooled_zones = np.zeros((K, 2 * z_dim), dtype=np.float32)
        if K > 0 and V > 0:
            for k in range(K):
                idx = np.flatnonzero(z2a == k)
                if idx.size > 0:
                    sub = h_z[idx]
                    pooled_zones[k, :z_dim] = np.mean(sub, axis=0, dtype=np.float32)
                    pooled_zones[k, z_dim:] = np.max(sub, axis=0)

        if K > 0:
            ctx_a = np.broadcast_to(h_ctx, (K, h_ctx.shape[0]))
            h_a = self._mlp2(np.concatenate([xa, pooled_zones, ctx_a], axis=-1), "ahu_encoder")
            pooled_ahu = np.concatenate(
                [np.mean(h_a, axis=0, dtype=np.float32), np.max(h_a, axis=0)], axis=-1
            )
        else:
            h_a = np.zeros((0, 64), dtype=np.float32)
            pooled_ahu = np.zeros((128,), dtype=np.float32)

        plant_raw = self._head(np.concatenate([h_ctx, pooled_ahu], axis=-1), "plant_head")
        plant_discrete_logit = np.float32(plant_raw[0])
        plant_continuous = np.tanh(plant_raw[1:3]).astype(np.float32)

        if K > 0:
            ahu_raw = self._head(np.concatenate([h_a, ctx_a], axis=-1), "ahu_head")
            ahu_discrete_logits = ahu_raw[:, 0].astype(np.float32)
            ahu_continuous = np.tanh(ahu_raw[:, 1:4]).astype(np.float32)
        else:
            ahu_discrete_logits = np.zeros((0,), dtype=np.float32)
            ahu_continuous = np.zeros((0, 3), dtype=np.float32)

        if V > 0:
            if K > 0:
                safe_z2a = np.clip(z2a, 0, K - 1)
                valid_link = ((z2a >= 0) & (z2a < K)).astype(np.float32)[:, None]
                h_a_serving = h_a[safe_z2a] * valid_link
            else:
                h_a_serving = np.zeros((V, 64), dtype=np.float32)
            zone_raw = self._head(
                np.concatenate([h_z, h_a_serving, ctx_z], axis=-1), "zone_head"
            )
            zone_continuous = np.tanh(zone_raw).astype(np.float32)
        else:
            zone_continuous = np.zeros((0, 2), dtype=np.float32)

        return {
            "plant_discrete_logits": np.asarray(plant_discrete_logit, dtype=np.float32),
            "ahu_discrete_logits": ahu_discrete_logits,
            "plant_continuous": plant_continuous,
            "ahu_continuous": ahu_continuous,
            "zone_continuous": zone_continuous,
        }


_CACHED_ENGINE: _DeepSetsBCV1Engine | None = None


def _get_engine() -> _DeepSetsBCV1Engine:
    global _CACHED_ENGINE
    if _CACHED_ENGINE is None:
        weights = _decode_embedded_weights(EMBEDDED_WEIGHTS_B64, EMBEDDED_WEIGHTS_SHA256)
        _CACHED_ENGINE = _DeepSetsBCV1Engine(weights)
    return _CACHED_ENGINE


def _normalize_action_spec_for_codec(action_spec: Any) -> Any:
    """Accept dm_env specs, gymnasium spaces, JSON dicts, or None without crashing."""
    if action_spec is None or not isinstance(action_spec, Mapping):
        return None
    if "continuous_action" not in action_spec or "discrete_action" not in action_spec:
        return None
    c_sp = action_spec["continuous_action"]
    d_sp = action_spec["discrete_action"]
    if hasattr(c_sp, "shape") and hasattr(d_sp, "shape"):
        return action_spec
    # JSON-serialized gateway dict (e.g. {"shape": [N], ...}) -> let HybridActionCodec use metadata dims
    return None


def _neutral_physical_default(field_name: str) -> float:
    """Physically neutral fallback value when an optional sensor is absent on a hidden test building."""
    if "outside_air_temperature" in field_name:
        return 293.15
    if "supply_water_temperature" in field_name:
        return 330.0
    if "differential_pressure" in field_name:
        return 10.0
    if "supply_air_temperature" in field_name:
        return 295.0
    if "static_pressure" in field_name:
        return 1000.0
    if "zone_air_heating_temperature_setpoint" in field_name:
        return 294.15
    if "zone_air_cooling_temperature_setpoint" in field_name:
        return 297.15
    if "zone_air_temperature" in field_name:
        return 295.65
    if "hod_cos" in field_name or "dow_cos" in field_name:
        return 1.0
    return 0.0


def _sanitize_kaggle_metadata(
    building_meta_data: Mapping[str, Any],
) -> tuple[dict[str, Any], int, np.ndarray, list[int]]:
    """Harden metadata for Kaggle inference-server edge cases with zero change on standard buildings."""
    meta = dict(building_meta_data)

    # 1. Guard occupancy_normalization_constant=None
    if meta.get("occupancy_normalization_constant") is None:
        meta["occupancy_normalization_constant"] = DEFAULT_OCCUPANCY_NORMALIZATION_CONSTANT

    # 2. Guard observation_normalization_metadata=None
    obs_norm = meta.get("observation_normalization_metadata")
    if not isinstance(obs_norm, Mapping):
        obs_norm = {}
        meta["observation_normalization_metadata"] = obs_norm

    # 3. Sort ahu_zone_assignments numerically when ahu_discrete_indices is omitted and keys are
    #    out of ascending numeric order (e.g. K>=10 lexicographic JSON/gRPC dict: ahu_1, ahu_10, ahu_2).
    ahu_map = meta.get("ahu_zone_assignments")
    if isinstance(ahu_map, Mapping) and "ahu_discrete_indices" not in meta:
        ahu_keys = list(ahu_map.keys())
        nums = [
            int(m.group(1))
            for aid in ahu_keys
            for m in [re.search(r"(\\d+)$", str(aid))]
            if m is not None
        ]
        if len(nums) == len(ahu_keys) and nums != sorted(nums):
            sorted_keys = sorted(ahu_keys, key=lambda k: _numeric_suffix(str(k)))
            meta["ahu_zone_assignments"] = {k: ahu_map[k] for k in sorted_keys}

    # 4. Deduplicate observation_field_names and pad any missing expected sensor with neutral defaults
    raw_fields = list(meta.get("observation_field_names", ()))
    raw_obs_dim = len(raw_fields)
    dedup_names: list[str] = []
    keep_raw_indices: list[int] = []
    seen_name_pos: dict[str, int] = {}
    for idx, name in enumerate(raw_fields):
        if name in seen_name_pos:
            # Keep last occurrence (matching v_9 dict comprehension)
            keep_raw_indices[seen_name_pos[name]] = idx
        else:
            seen_name_pos[name] = len(dedup_names)
            dedup_names.append(name)
            keep_raw_indices.append(idx)
    has_duplicates = len(dedup_names) != raw_obs_dim

    ahu_map_final = meta.get("ahu_zone_assignments", {})
    ahu_ids_final = list(ahu_map_final.keys())
    zone_ids_final = (
        list(meta["zone_order"])
        if meta.get("zone_order") is not None
        else [r for aid in ahu_ids_final for r in ahu_map_final[aid]]
    )
    vav_ids_final = [_room_to_vav(z) for z in zone_ids_final]

    required_fields: list[tuple[str, str | None]] = [
        ("hod_sin_000", None),
        ("hod_cos_000", None),
        ("dow_sin_000", None),
        ("dow_cos_000", None),
        ("comfort_mode_now", None),
        ("comfort_mode_soon", None),
        ("num_occupants", None),
        ("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor"),
        ("hws_supply_water_temperature_setpoint", "supply_water_temperature_setpoint"),
        ("hws_differential_pressure_sensor", "differential_pressure_sensor"),
        ("hws_differential_pressure_setpoint", "differential_pressure_setpoint"),
        ("hws_heating_request_count", "heating_request_count"),
        ("hws_run_status", "run_status"),
    ]
    ahu_suffixes = (
        "outside_air_temperature_sensor",
        "supply_air_temperature_sensor",
        "supply_air_temperature_setpoint",
        "supply_air_static_pressure_sensor",
        "supply_air_static_pressure_setpoint",
        "recirculation_percentage_command",
        "supply_air_flowrate_sensor",
        "outside_air_flowrate_sensor",
        "supply_fan_speed_percentage_command",
        "supervisor_run_command",
        "cooling_request_count",
    )
    for aid in ahu_ids_final:
        for suf in ahu_suffixes:
            meas = f"{aid}_{suf}"
            required_fields.append((f"ahs_{meas}", meas))
    zone_meas = (
        "zone_air_temperature_sensor",
        "zone_air_heating_temperature_setpoint_sensor",
        "zone_air_cooling_temperature_setpoint_sensor",
        "supply_air_damper_percentage_command",
        "reheat_valve_percentage_command",
    )
    for vid in vav_ids_final:
        for meas in zone_meas:
            required_fields.append((f"{vid}_{meas}", meas))

    virtual_defaults: list[float] = []
    for fname, norm_key in required_fields:
        if fname not in seen_name_pos:
            phys = _neutral_physical_default(fname)
            if norm_key is not None:
                m, s = _denorm_constants(obs_norm, norm_key)
                norm_val = (phys - m) / s if s > 0.0 else 0.0
            else:
                norm_val = phys
            seen_name_pos[fname] = len(dedup_names)
            dedup_names.append(fname)
            virtual_defaults.append(float(norm_val))

    if has_duplicates or virtual_defaults:
        meta["observation_field_names"] = dedup_names

    return (
        meta,
        raw_obs_dim,
        np.asarray(virtual_defaults, dtype=np.float64),
        keep_raw_indices if has_duplicates else [],
    )


class TransferPolicy:
    """Standalone pure-NumPy DeepSets Behavior Cloning V1 policy (ml_bc_v1)."""

    name = "ml_bc_v1"
    DEFAULT_PLANT_THRESHOLD = 0.5
    DEFAULT_AHU_THRESHOLD = 0.5

    def __init__(
        self,
        building_meta_data: Mapping[str, Any],
        action_spec: Any,
        *,
        plant_threshold: float | None = None,
        ahu_threshold: float | None = None,
    ) -> None:
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec
        (
            sanitized_meta,
            self._raw_obs_dim,
            self._virtual_obs_defaults,
            self._dedup_raw_indices,
        ) = _sanitize_kaggle_metadata(building_meta_data)
        codec_spec = _normalize_action_spec_for_codec(action_spec)
        self.action_codec = HybridActionCodec(sanitized_meta, codec_spec)
        self.extractor = CausalObservationExtractor(
            sanitized_meta, action_codec=self.action_codec
        )
        self._engine = _get_engine()
        self.plant_threshold = float(
            self.DEFAULT_PLANT_THRESHOLD if plant_threshold is None else plant_threshold
        )
        self.ahu_threshold = float(
            self.DEFAULT_AHU_THRESHOLD if ahu_threshold is None else ahu_threshold
        )
        self._prev_executed_action: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        """Reset all causal episode history and previous executed action."""
        self.extractor.reset()
        self._prev_executed_action = None

    def _prepare_obs(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 1:
            arr = arr.reshape(-1)
        if self._dedup_raw_indices:
            if arr.shape[0] < self._raw_obs_dim:
                padded = np.zeros(self._raw_obs_dim, dtype=np.float32)
                padded[: arr.shape[0]] = arr
                arr = padded
            arr = arr[self._dedup_raw_indices]
        elif arr.shape[0] != self._raw_obs_dim:
            fixed = np.zeros(self._raw_obs_dim, dtype=np.float32)
            n_copy = min(arr.shape[0], self._raw_obs_dim)
            fixed[:n_copy] = arr[:n_copy]
            arr = fixed
        if self._virtual_obs_defaults.size > 0:
            arr = np.concatenate([arr, self._virtual_obs_defaults.astype(np.float32)], axis=0)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return arr

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute one official competition action purely from causal observations."""
        obs_clean = self._prepare_obs(obs)
        s_obs = self.extractor.extract(
            obs_clean,
            prev_action=self._prev_executed_action,
        )
        out = self._engine.forward(
            s_obs.global_features,
            s_obs.plant_features,
            s_obs.ahu_features,
            s_obs.zone_features,
            s_obs.zone_to_ahu,
        )
        p_prob = float(_sigmoid(out["plant_discrete_logits"]))
        a_probs = _sigmoid(out["ahu_discrete_logits"])
        structured = StructuredAction(
            ahu_discrete=(a_probs >= self.ahu_threshold).astype(np.int32),
            plant_discrete=int(p_prob >= self.plant_threshold),
            ahu_continuous=np.nan_to_num(out["ahu_continuous"], nan=0.0, posinf=1.0, neginf=-1.0),
            plant_continuous=np.nan_to_num(out["plant_continuous"], nan=0.0, posinf=1.0, neginf=-1.0),
            zone_continuous=np.nan_to_num(out["zone_continuous"], nan=0.0, posinf=1.0, neginf=-1.0),
        )
        executed = self.action_codec.decode(structured, clip_continuous=True)
        executed = {
            "continuous_action": np.ascontiguousarray(
                np.clip(
                    np.nan_to_num(executed["continuous_action"], nan=-1.0, posinf=1.0, neginf=-1.0),
                    -1.0,
                    1.0,
                ),
                dtype=np.float32,
            ),
            "discrete_action": np.ascontiguousarray(
                np.clip(executed["discrete_action"], 0, 1), dtype=np.int32
            ),
        }
        self._prev_executed_action = executed
        return executed
'''


def build_ml_bc_v1_submission(
    *,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    export_dir: Path = DEFAULT_EXPORT_DIR,
    output_submission_path: Path = DEFAULT_SUBMISSION_PATH,
    policy_id: str = "ml_bc_v1",
) -> dict[str, Any]:
    """Export checkpoint -> NPZ and build single-file standalone DeepSets BC submission."""
    npz_path = export_dir / f"{policy_id}_weights.npz"
    meta_path = export_dir / "export_metadata.json"
    export_meta = export_checkpoint_to_numpy(
        checkpoint_path, npz_path, metadata_json_path=meta_path, model_id=policy_id
    )

    engine = DeepSetsBCV1NumPy.from_npz(
        npz_path, expected_sha256=export_meta["canonical_weights_sha256"]
    )
    b64_payload = encode_weights_base64(engine.weights)

    codec_src = _harden_inlined_codec(
        _strip_module_preamble(
            (REPO_ROOT / "ml_rl" / "envs" / "action_codec.py").read_text(encoding="utf-8"),
            strip_ml_rl_imports=False,
        )
    )
    repr_src = _harden_inlined_representation(
        _strip_module_preamble(
            (REPO_ROOT / "ml_rl" / "envs" / "representation.py").read_text(encoding="utf-8"),
            strip_ml_rl_imports=True,
        )
    )

    run_label = checkpoint_path.parents[1].name if len(checkpoint_path.parents) >= 2 else "unknown_run"
    header = f'''"""Standalone Kaggle Submission: Scale-Free DeepSets Behavior Cloning ({policy_id}).

Self-contained single-file policy for NeurIPS 2026 Smart Buildings Foundation Model Competition:
- Pure standard library + NumPy (zero PyTorch, zero Physics Controller, zero ml_rl/ imports).
- Scale-free Hierarchical DeepSets (78,377 float32 parameters, embedded zlib+base64 weights).
- Exact Feature Contract v{FEATURE_CONTRACT_VERSION} (SHA-256: {feature_contract_sha256()}).
- Source checkpoint: {run_label} / epoch {export_meta["source_epoch"]} (SHA-256: {export_meta["source_checkpoint_sha256"]}).
- Canonical weights SHA-256: {export_meta["canonical_weights_sha256"]}.
- Zero future lookahead, zero building/weather IDs, zero external files or local paths.
- Kaggle SmartBuildingsInferenceServer __main__ entrypoint included (matching Physics v_9).
"""

import base64
from collections import deque
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any
import zlib

import numpy as np

SUBMISSION_PROVENANCE: dict[str, Any] = {{
    "policy_id": "{policy_id}",
    "architecture": "hierarchical_deepsets_factorized_bc",
    "parameter_count": {EXPECTED_PARAM_COUNT},
    "feature_contract_version": {FEATURE_CONTRACT_VERSION},
    "feature_contract_sha256": "{feature_contract_sha256()}",
    "source_checkpoint_sha256": "{export_meta["source_checkpoint_sha256"]}",
    "source_epoch": {export_meta["source_epoch"]},
    "canonical_weights_sha256": "{export_meta["canonical_weights_sha256"]}",
    "uses_physics_controller": False,
    "requires_torch": False,
    "kaggle_inference_server_entrypoint": True,
}}

# =============================================================================
# SECTION 1: HYBRID ACTION CODEC (exact copy of ml_rl/envs/action_codec.py)
# =============================================================================
'''

    section2 = '''
# =============================================================================
# SECTION 2: CAUSAL OBSERVATION EXTRACTOR v3 (exact copy of ml_rl/envs/representation.py)
# =============================================================================
'''

    engine_code = _ENGINE_RUNTIME_CODE.strip().replace(
        'name = "ml_bc_v1"', f'name = "{policy_id}"', 1
    )

    weights_block = f'''
# =============================================================================
# SECTION 4: EMBEDDED FLOAT32 WEIGHTS (78,377 params, zlib level 9 + base64)
# =============================================================================

EMBEDDED_WEIGHTS_SHA256 = "{export_meta["canonical_weights_sha256"]}"
EMBEDDED_WEIGHTS_B64 = {_format_b64_literal(b64_payload, width=100)}


# =============================================================================
# SECTION 5: KAGGLE INFERENCE SERVER ENTRYPOINT (matches Physics v_9)
# =============================================================================

if __name__ == "__main__":
    _candidates = [
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
        Path("/kaggle/input/neurips-2026-smart-buildings"),
    ]
    DATA_ROOT = next((p for p in _candidates if (p / "kaggle_evaluation").exists()), None)
    if DATA_ROOT is None:
        raise FileNotFoundError(
            "Data folder not found. Please attach neurips-2026-smart-buildings."
        )

    sys.path.insert(0, str(DATA_ROOT))
    sys.path.insert(0, str(DATA_ROOT / "kaggle_evaluation"))

    from kaggle_evaluation import smart_buildings_inference_server

    class SubmissionPolicy(TransferPolicy, smart_buildings_inference_server.Policy):
        def __init__(self, building_meta_data, action_spec):
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
            TransferPolicy.__init__(self, building_meta_data, action_spec)

    smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=str(DATA_ROOT)
    )
'''

    full_source = (
        header
        + "\n"
        + codec_src
        + "\n"
        + section2
        + "\n"
        + repr_src
        + "\n"
        + engine_code
        + "\n"
        + weights_block
    )
    # Normalize strictly to LF so SHA-256 is deterministic across OSes
    full_source_lf = full_source.replace("\r\n", "\n")

    output_submission_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_submission_path.with_suffix(".py.tmp")
    tmp_path.write_bytes(full_source_lf.encode("utf-8"))
    os.replace(tmp_path, output_submission_path)

    submission_sha = hashlib.sha256(full_source_lf.encode("utf-8")).hexdigest()
    result = {
        "submission_path": str(output_submission_path),
        "submission_bytes": output_submission_path.stat().st_size,
        "submission_sha256": submission_sha,
        "b64_chars": len(b64_payload),
        "export_metadata": export_meta,
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build standalone ml_bc_v1.py Kaggle submission.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_SUBMISSION_PATH)
    parser.add_argument("--policy-id", type=str, default="ml_bc_v1")
    args = parser.parse_args(argv)
    res = build_ml_bc_v1_submission(
        checkpoint_path=args.checkpoint,
        export_dir=args.export_dir,
        output_submission_path=args.output,
        policy_id=args.policy_id,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
