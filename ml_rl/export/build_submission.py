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
    # Remove leading module docstring and `from __future__ import annotations`
    text = src.replace("\r\n", "\n")
    text = re.sub(r'^\s*"""[\s\S]*?"""\s*\n', "", text, count=1)
    text = re.sub(r"^from __future__ import annotations\s*\n", "", text, flags=re.MULTILINE)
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


def _format_b64_literal(b64_str: str, width: int = 100) -> str:
    lines = textwrap.wrap(b64_str, width=width)
    body = "\n".join(f'    "{line}"' for line in lines)
    return f"(\n{body}\n)"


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
        self.action_codec = HybridActionCodec(building_meta_data, action_spec)
        self.extractor = CausalObservationExtractor(
            building_meta_data, action_codec=self.action_codec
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

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute one official competition action purely from causal observations."""
        s_obs = self.extractor.extract(
            np.asarray(obs, dtype=np.float32),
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
            ahu_continuous=out["ahu_continuous"],
            plant_continuous=out["plant_continuous"],
            zone_continuous=out["zone_continuous"],
        )
        executed = self.action_codec.decode(structured, clip_continuous=False)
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

    codec_src = _strip_module_preamble(
        (REPO_ROOT / "ml_rl" / "envs" / "action_codec.py").read_text(encoding="utf-8"),
        strip_ml_rl_imports=False,
    )
    repr_src = _strip_module_preamble(
        (REPO_ROOT / "ml_rl" / "envs" / "representation.py").read_text(encoding="utf-8"),
        strip_ml_rl_imports=True,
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
"""

from __future__ import annotations

import base64
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import math
import re
import struct
import sys
import types
from typing import Any
import zlib

import numpy as np

# Guard Python 3.12 @dataclass + postponed annotations when dynamically loaded
# via importlib.util.spec_from_file_location without pre-registering sys.modules.
if __name__ not in sys.modules:
    sys.modules[__name__] = types.ModuleType(__name__)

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
