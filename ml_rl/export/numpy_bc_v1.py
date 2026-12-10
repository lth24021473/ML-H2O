"""Pure-NumPy exporter and standalone inference engine for DeepSetsBCV1 (ml_bc_v1).

Zero PyTorch dependency at inference time; zero Physics Controller dependency.
Matches PyTorch ``DeepSetsBCV1`` numerically (float32 weights, LayerNorm eps=1e-5,
ReLU, tanh, AHU-scoped and building-level masked mean+max pooling, safe empty groups).
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np

from ml_rl.envs.action_codec import HybridActionCodec, StructuredAction
from ml_rl.envs.representation import CausalObservationExtractor, feature_contract_sha256

EXPECTED_PARAM_COUNT = 78377
LAYERNORM_EPS = np.float32(1e-5)

EXPECTED_WEIGHT_KEYS: tuple[str, ...] = (
    "global_encoder.0.weight",
    "global_encoder.0.bias",
    "global_encoder.1.weight",
    "global_encoder.1.bias",
    "global_encoder.3.weight",
    "global_encoder.3.bias",
    "plant_encoder.0.weight",
    "plant_encoder.0.bias",
    "plant_encoder.1.weight",
    "plant_encoder.1.bias",
    "zone_encoder.0.weight",
    "zone_encoder.0.bias",
    "zone_encoder.1.weight",
    "zone_encoder.1.bias",
    "zone_encoder.3.weight",
    "zone_encoder.3.bias",
    "ahu_encoder.0.weight",
    "ahu_encoder.0.bias",
    "ahu_encoder.1.weight",
    "ahu_encoder.1.bias",
    "ahu_encoder.3.weight",
    "ahu_encoder.3.bias",
    "plant_head.0.weight",
    "plant_head.0.bias",
    "plant_head.1.weight",
    "plant_head.1.bias",
    "plant_head.3.weight",
    "plant_head.3.bias",
    "ahu_head.0.weight",
    "ahu_head.0.bias",
    "ahu_head.1.weight",
    "ahu_head.1.bias",
    "ahu_head.3.weight",
    "ahu_head.3.bias",
    "zone_head.0.weight",
    "zone_head.0.bias",
    "zone_head.1.weight",
    "zone_head.1.bias",
    "zone_head.3.weight",
    "zone_head.3.bias",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_weights_sha256(weights: dict[str, np.ndarray]) -> str:
    """Deterministic SHA-256 over sorted parameter names, shapes, dtypes, and float32 bytes."""
    h = hashlib.sha256()
    for key in sorted(weights.keys()):
        arr = np.ascontiguousarray(weights[key], dtype=np.float32)
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"\x00float32\x00")
        h.update(arr.tobytes())
    return h.hexdigest()


def validate_weights_dict(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Validate weight keys, finiteness, dtype=float32, and total parameter count."""
    missing = set(EXPECTED_WEIGHT_KEYS) - set(weights.keys())
    extra = set(weights.keys()) - set(EXPECTED_WEIGHT_KEYS)
    if missing or extra:
        raise ValueError(f"Weight key mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    cleaned: dict[str, np.ndarray] = {}
    total_params = 0
    for key in EXPECTED_WEIGHT_KEYS:
        arr = np.ascontiguousarray(weights[key], dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite weight detected in {key!r}")
        cleaned[key] = arr
        total_params += int(arr.size)
    if total_params != EXPECTED_PARAM_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PARAM_COUNT} float32 parameters, got {total_params}"
        )
    return cleaned


def encode_weights_base64(weights: dict[str, np.ndarray]) -> str:
    """Serialize float32 weights deterministically (binary header + zlib level 9 + base64)."""
    cleaned = validate_weights_dict(weights)
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(EXPECTED_WEIGHT_KEYS)))
    for key in EXPECTED_WEIGHT_KEYS:
        arr = cleaned[key]
        kb = key.encode("utf-8")
        buf.write(struct.pack("<H", len(kb)))
        buf.write(kb)
        buf.write(struct.pack("<B", arr.ndim))
        for dim in arr.shape:
            buf.write(struct.pack("<I", int(dim)))
        raw = arr.tobytes()
        buf.write(struct.pack("<I", len(raw)))
        buf.write(raw)
    compressed = zlib.compress(buf.getvalue(), level=9)
    return base64.b64encode(compressed).decode("ascii")


def decode_weights_base64(b64_text: str, *, expected_sha256: str | None = None) -> dict[str, np.ndarray]:
    """Decode deterministic base64+zlib float32 weights and optionally verify canonical SHA-256."""
    raw_stream = zlib.decompress(base64.b64decode(b64_text.encode("ascii")))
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
        raise ValueError("Corrupted weight stream: trailing bytes detected.")
    cleaned = validate_weights_dict(weights)
    if expected_sha256 is not None:
        actual = canonical_weights_sha256(cleaned)
        if actual != expected_sha256:
            raise ValueError(
                f"Embedded weight integrity mismatch: actual={actual} != expected={expected_sha256}"
            )
    return cleaned


def _linear(x: np.ndarray, w_t: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.matmul(x, w_t) + b


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    diff = x - mean
    var = np.mean(diff * diff, axis=-1, keepdims=True, dtype=np.float32)
    inv_std = np.float32(1.0) / np.sqrt(var + LAYERNORM_EPS)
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


class DeepSetsBCV1NumPy:
    """Pure-NumPy inference engine for ml_bc_v1 (supports single-step and padded batch forward)."""

    def __init__(
        self,
        weights: dict[str, np.ndarray],
        *,
        plant_threshold: float = 0.5,
        ahu_threshold: float = 0.5,
    ) -> None:
        self.weights = validate_weights_dict(weights)
        self.weights_sha256 = canonical_weights_sha256(self.weights)
        self.plant_threshold = float(plant_threshold)
        self.ahu_threshold = float(ahu_threshold)

        # Pre-transpose linear weight matrices once for fast contiguous matmul in float32
        self._wt: dict[str, np.ndarray] = {}
        self._b: dict[str, np.ndarray] = {}
        for k, v in self.weights.items():
            if k.endswith(".weight") and v.ndim == 2:
                self._wt[k] = np.ascontiguousarray(v.T, dtype=np.float32)
            else:
                self._b[k] = np.ascontiguousarray(v, dtype=np.float32)

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        *,
        expected_sha256: str | None = None,
        plant_threshold: float = 0.5,
        ahu_threshold: float = 0.5,
    ) -> "DeepSetsBCV1NumPy":
        with np.load(Path(npz_path), allow_pickle=False) as z:
            weights = {k: np.asarray(z[k], dtype=np.float32) for k in z.files}
        if expected_sha256 is not None:
            actual = canonical_weights_sha256(weights)
            if actual != expected_sha256:
                raise ValueError(f"NPZ weight hash mismatch: {actual} != {expected_sha256}")
        return cls(weights, plant_threshold=plant_threshold, ahu_threshold=ahu_threshold)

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

    def forward_single(
        self,
        obs_global: np.ndarray,
        obs_plant: np.ndarray,
        obs_ahu: np.ndarray,
        obs_zone: np.ndarray,
        zone_to_ahu: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Fast single-building inference pass (no batch/padding overhead)."""
        xg = np.asarray(obs_global, dtype=np.float32)  # (25,)
        xp = np.asarray(obs_plant, dtype=np.float32)  # (12,)
        xa = np.asarray(obs_ahu, dtype=np.float32)  # (K, 22)
        xz = np.asarray(obs_zone, dtype=np.float32)  # (V, 20)
        z2a = np.asarray(zone_to_ahu, dtype=np.int64)  # (V,)
        K = int(xa.shape[0])
        V = int(xz.shape[0])

        # 1. Global & Plant encoders
        h_g = self._mlp2(xg, "global_encoder")  # (64,)
        h_p = _relu(
            _layernorm(
                _linear(xp, self._wt["plant_encoder.0.weight"], self._b["plant_encoder.0.bias"]),
                self._b["plant_encoder.1.weight"],
                self._b["plant_encoder.1.bias"],
            )
        )  # (32,)
        h_ctx = np.concatenate([h_g, h_p], axis=-1)  # (96,)

        # 2. Shared Zone encoder
        if V > 0:
            ctx_z = np.broadcast_to(h_ctx, (V, h_ctx.shape[0]))
            h_z = self._mlp2(np.concatenate([xz, ctx_z], axis=-1), "zone_encoder")  # (V, 64)
        else:
            h_z = np.zeros((0, 64), dtype=np.float32)

        # 3. AHU-scoped masked mean + max pooling (empty group safely -> 0.0)
        z_dim = h_z.shape[1]
        pooled_zones = np.zeros((K, 2 * z_dim), dtype=np.float32)
        if K > 0 and V > 0:
            for k in range(K):
                idx = np.flatnonzero(z2a == k)
                if idx.size > 0:
                    sub = h_z[idx]
                    pooled_zones[k, :z_dim] = np.mean(sub, axis=0, dtype=np.float32)
                    pooled_zones[k, z_dim:] = np.max(sub, axis=0)

        # 4. Shared AHU encoder
        if K > 0:
            ctx_a = np.broadcast_to(h_ctx, (K, h_ctx.shape[0]))
            h_a = self._mlp2(
                np.concatenate([xa, pooled_zones, ctx_a], axis=-1), "ahu_encoder"
            )  # (K, 64)
            a_mean = np.mean(h_a, axis=0, dtype=np.float32)
            a_max = np.max(h_a, axis=0)
            pooled_ahu = np.concatenate([a_mean, a_max], axis=-1)  # (128,)
        else:
            h_a = np.zeros((0, 64), dtype=np.float32)
            pooled_ahu = np.zeros((128,), dtype=np.float32)

        # 5. Action heads
        plant_raw = self._head(np.concatenate([h_ctx, pooled_ahu], axis=-1), "plant_head")  # (3,)
        plant_discrete_logit = np.float32(plant_raw[0])
        plant_continuous = np.tanh(plant_raw[1:3]).astype(np.float32)

        if K > 0:
            ahu_raw = self._head(np.concatenate([h_a, ctx_a], axis=-1), "ahu_head")  # (K, 4)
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
            )  # (V, 2)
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

    def forward_batch(
        self,
        obs_global: np.ndarray,
        obs_plant: np.ndarray,
        obs_ahu: np.ndarray,
        obs_zone: np.ndarray,
        zone_to_ahu: np.ndarray,
        ahu_mask: np.ndarray,
        zone_mask: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Padded batch forward pass matching DeepSetsBCV1.forward() on variable-size batches."""
        xg = np.asarray(obs_global, dtype=np.float32)
        xp = np.asarray(obs_plant, dtype=np.float32)
        xa = np.asarray(obs_ahu, dtype=np.float32)
        xz = np.asarray(obs_zone, dtype=np.float32)
        z2a = np.asarray(zone_to_ahu, dtype=np.int64)
        a_mask = np.asarray(ahu_mask, dtype=np.bool_)
        z_mask = np.asarray(zone_mask, dtype=np.bool_)

        B, K_max, _ = xa.shape
        V_max = xz.shape[1]

        plant_logits = np.zeros((B,), dtype=np.float32)
        ahu_logits = np.zeros((B, K_max), dtype=np.float32)
        plant_cont = np.zeros((B, 2), dtype=np.float32)
        ahu_cont = np.zeros((B, K_max, 3), dtype=np.float32)
        zone_cont = np.zeros((B, V_max, 2), dtype=np.float32)

        for b in range(B):
            a_idx = np.flatnonzero(a_mask[b])
            z_idx = np.flatnonzero(z_mask[b])
            # Remap zone_to_ahu cleanly in case a_mask is non-contiguous
            if a_idx.size == K_max and np.array_equal(a_idx, np.arange(K_max)):
                z2a_b = z2a[b, z_idx]
            else:
                inv_a = np.full((K_max,), -1, dtype=np.int64)
                inv_a[a_idx] = np.arange(a_idx.size, dtype=np.int64)
                raw_z2a = z2a[b, z_idx]
                valid = (raw_z2a >= 0) & (raw_z2a < K_max)
                z2a_b = np.full((z_idx.size,), -1, dtype=np.int64)
                z2a_b[valid] = inv_a[raw_z2a[valid]]

            out = self.forward_single(
                xg[b], xp[b], xa[b, a_idx], xz[b, z_idx], z2a_b
            )
            plant_logits[b] = out["plant_discrete_logits"]
            plant_cont[b] = out["plant_continuous"]
            if a_idx.size > 0:
                ahu_logits[b, a_idx] = out["ahu_discrete_logits"]
                ahu_cont[b, a_idx] = out["ahu_continuous"]
            if z_idx.size > 0:
                zone_cont[b, z_idx] = out["zone_continuous"]

        return {
            "plant_discrete_logits": plant_logits,
            "ahu_discrete_logits": ahu_logits,
            "plant_continuous": plant_cont,
            "ahu_continuous": ahu_cont,
            "zone_continuous": zone_cont,
        }


class NumPyBCTransferPolicy:
    """Repository-integrated pure-NumPy TransferPolicy using DeepSetsBCV1NumPy."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: dict[str, Any],
        *,
        engine: DeepSetsBCV1NumPy,
    ) -> None:
        self.building_meta_data = building_meta_data
        self.action_spec = action_spec
        self.engine = engine
        self.action_codec = HybridActionCodec(building_meta_data, action_spec)
        self.extractor = CausalObservationExtractor(
            building_meta_data, action_codec=self.action_codec
        )
        self._prev_executed_action: dict[str, np.ndarray] | None = None

    def reset(self) -> None:
        self.extractor.reset()
        self._prev_executed_action = None

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        s_obs = self.extractor.extract(
            np.asarray(obs, dtype=np.float32),
            prev_action=self._prev_executed_action,
        )
        out = self.engine.forward_single(
            s_obs.global_features,
            s_obs.plant_features,
            s_obs.ahu_features,
            s_obs.zone_features,
            s_obs.zone_to_ahu,
        )
        p_prob = float(_sigmoid(out["plant_discrete_logits"]))
        a_probs = _sigmoid(out["ahu_discrete_logits"])
        structured = StructuredAction(
            ahu_discrete=(a_probs >= self.engine.ahu_threshold).astype(np.int32),
            plant_discrete=int(p_prob >= self.engine.plant_threshold),
            ahu_continuous=out["ahu_continuous"],
            plant_continuous=out["plant_continuous"],
            zone_continuous=out["zone_continuous"],
        )
        executed = self.action_codec.decode(structured, clip_continuous=False)
        self._prev_executed_action = executed
        return executed


def export_checkpoint_to_numpy(
    checkpoint_path: str | Path,
    output_npz_path: str | Path,
    *,
    metadata_json_path: str | Path | None = None,
    model_id: str = "ml_bc_v1",
) -> dict[str, Any]:
    """Export a PyTorch DeepSetsBCV1 checkpoint to zero-pickle float32 NPZ + metadata."""
    import torch

    ckpt_path = Path(checkpoint_path)
    out_npz = Path(output_npz_path)
    ckpt_sha = _sha256_file(ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    weights = {
        k: np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32)
        for k, v in state_dict.items()
    }
    cleaned = validate_weights_dict(weights)
    canonical_sha = canonical_weights_sha256(cleaned)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(out_npz.name + ".tmp.npz")
    np.savez_compressed(tmp_npz, **cleaned)
    os.replace(tmp_npz, out_npz)
    npz_sha = _sha256_file(out_npz)

    meta = {
        "schema_version": 1,
        "model_id": str(model_id),
        "source_checkpoint_path": str(ckpt_path),
        "source_checkpoint_sha256": ckpt_sha,
        "source_epoch": int(ckpt.get("epoch", -1)),
        "source_best_val_loss": float(ckpt.get("best_val_loss", float("nan"))),
        "source_provenance": ckpt.get("provenance", {}),
        "model_config": ckpt.get("model_config", {}),
        "feature_contract_sha256": feature_contract_sha256(),
        "parameter_count": EXPECTED_PARAM_COUNT,
        "dtype": "float32",
        "layernorm_eps": float(LAYERNORM_EPS),
        "exported_npz_path": str(out_npz),
        "exported_npz_bytes": out_npz.stat().st_size,
        "exported_npz_sha256": npz_sha,
        "canonical_weights_sha256": canonical_sha,
        "exported_utc": datetime.now(timezone.utc).isoformat(),
    }
    if metadata_json_path is not None:
        meta_path = Path(metadata_json_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
        tmp_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_meta, meta_path)
    return meta
