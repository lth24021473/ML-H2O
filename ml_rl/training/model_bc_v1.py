"""Scale-free Hierarchical DeepSets Behavior Cloning V1 (ml_bc_v1).

Architecture contract (see ml_rl/docs/BC_V1_ARCHITECTURE_AND_TRAINING_SPEC.md):
- Global encoder: 25 -> 64 -> 64 (Linear -> LayerNorm -> ReLU -> Linear -> ReLU)
- Plant encoder: 12 -> 32 (Linear -> LayerNorm -> ReLU)
- Shared Zone encoder: [20 + 64 + 32 = 116] -> 64 -> 64
- AHU-scoped masked mean + max pooling over serving zones -> (K, 128)
- Shared AHU encoder: [22 + 128 + 64 + 32 = 246] -> 64 -> 64
- Building-level masked mean + max pooling over valid AHUs -> (128,)
- Plant head: [64 + 32 + 128 = 224] -> 64 -> 3 (1 discrete logit + 2 tanh continuous)
- Shared AHU head: [64 + 64 + 32 = 160] -> 64 -> 4 (1 discrete logit + 3 tanh continuous)
- Shared Zone head: [64 + 64 + 64 + 32 = 224] -> 64 -> 2 (2 tanh continuous)

Exact default parameter count: 78,377 (~306.2 KB fp32).
Zero Physics Controller dependency; directly exportable to pure NumPy in Task 2.2.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

import torch
import torch.nn as nn

from ml_rl.envs.representation import D_AHU, D_GLOBAL, D_PLANT, D_ZONE


@dataclass(frozen=True)
class DeepSetsBCConfig:
    """Architecture configuration for DeepSetsBCV1."""

    d_global: int = D_GLOBAL
    d_plant: int = D_PLANT
    d_ahu: int = D_AHU
    d_zone: int = D_ZONE
    global_embed: int = 64
    plant_embed: int = 32
    zone_embed: int = 64
    ahu_embed: int = 64
    head_hidden: int = 64
    discrete_threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any]) -> "DeepSetsBCConfig":
        model_cfg = cfg.get("model", cfg)
        in_dims = model_cfg.get("input_dims", {})
        hid = model_cfg.get("hidden_dims", {})
        return cls(
            d_global=int(in_dims.get("global", D_GLOBAL)),
            d_plant=int(in_dims.get("plant", D_PLANT)),
            d_ahu=int(in_dims.get("ahu", D_AHU)),
            d_zone=int(in_dims.get("zone", D_ZONE)),
            global_embed=int(hid.get("global_embed", 64)),
            plant_embed=int(hid.get("plant_embed", 32)),
            zone_embed=int(hid.get("zone_embed", 64)),
            ahu_embed=int(hid.get("ahu_embed", 64)),
            head_hidden=int(hid.get("head_hidden", 64)),
            discrete_threshold=float(model_cfg.get("discrete_threshold_inference", 0.5)),
        )


def _mlp_two_layer(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
        nn.ReLU(),
    )


def _action_head(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, out_dim),
    )


class DeepSetsBCV1(nn.Module):
    """Scale-free permutation-equivariant Hierarchical DeepSets BC policy."""

    def __init__(self, config: DeepSetsBCConfig | None = None) -> None:
        super().__init__()
        self.config = config or DeepSetsBCConfig()
        c = self.config

        self.global_encoder = _mlp_two_layer(c.d_global, c.global_embed, c.global_embed)
        self.plant_encoder = nn.Sequential(
            nn.Linear(c.d_plant, c.plant_embed),
            nn.LayerNorm(c.plant_embed),
            nn.ReLU(),
        )

        ctx_dim = c.global_embed + c.plant_embed  # 64 + 32 = 96
        self.zone_encoder = _mlp_two_layer(c.d_zone + ctx_dim, c.zone_embed, c.zone_embed)

        ahu_in_dim = c.d_ahu + (2 * c.zone_embed) + ctx_dim  # 22 + 128 + 96 = 246
        self.ahu_encoder = _mlp_two_layer(ahu_in_dim, c.ahu_embed, c.ahu_embed)

        plant_head_in = ctx_dim + (2 * c.ahu_embed)  # 96 + 128 = 224
        self.plant_head = _action_head(plant_head_in, c.head_hidden, 3)

        ahu_head_in = c.ahu_embed + ctx_dim  # 64 + 96 = 160
        self.ahu_head = _action_head(ahu_head_in, c.head_hidden, 4)

        zone_head_in = c.zone_embed + c.ahu_embed + ctx_dim  # 64 + 64 + 96 = 224
        self.zone_head = _action_head(zone_head_in, c.head_hidden, 2)

    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def parameter_breakdown(self) -> dict[str, int]:
        modules = {
            "global_encoder": self.global_encoder,
            "plant_encoder": self.plant_encoder,
            "zone_encoder": self.zone_encoder,
            "ahu_encoder": self.ahu_encoder,
            "plant_head": self.plant_head,
            "ahu_head": self.ahu_head,
            "zone_head": self.zone_head,
        }
        out = {name: int(sum(p.numel() for p in mod.parameters())) for name, mod in modules.items()}
        out["total"] = int(sum(out.values()))
        return out

    def forward(
        self,
        obs_global: torch.Tensor,
        obs_plant: torch.Tensor,
        obs_ahu: torch.Tensor,
        obs_zone: torch.Tensor,
        zone_to_ahu: torch.Tensor,
        ahu_mask: torch.Tensor,
        zone_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Forward pass on a padded batch of variable-size buildings.

        Shapes:
            obs_global: (B, 25)
            obs_plant: (B, 12)
            obs_ahu: (B, K_max, 22)
            obs_zone: (B, V_max, 20)
            zone_to_ahu: (B, V_max) int64 in [0, K_max - 1] or -1 for padding/unmapped
            ahu_mask: (B, K_max) bool
            zone_mask: (B, V_max) bool
        """
        B, K_max, _ = obs_ahu.shape
        V_max = obs_zone.shape[1]
        dtype = obs_global.dtype
        device = obs_global.device

        ahu_mask_b = ahu_mask.to(dtype=torch.bool)
        zone_mask_b = zone_mask.to(dtype=torch.bool)
        z2a = zone_to_ahu.to(dtype=torch.long)

        # Zero out padded inputs defensively so garbage in padded slots can never leak into LayerNorm/Linear
        obs_ahu_clean = obs_ahu * ahu_mask_b.to(dtype).unsqueeze(-1)
        obs_zone_clean = obs_zone * zone_mask_b.to(dtype).unsqueeze(-1)

        # 1. Global & Plant encoders
        h_g = self.global_encoder(obs_global)  # (B, 64)
        h_p = self.plant_encoder(obs_plant)  # (B, 32)
        h_ctx = torch.cat([h_g, h_p], dim=-1)  # (B, 96)

        # 2. Shared Zone encoder
        h_ctx_z = h_ctx.unsqueeze(1).expand(B, V_max, h_ctx.shape[-1])
        h_z = self.zone_encoder(torch.cat([obs_zone_clean, h_ctx_z], dim=-1))  # (B, V_max, 64)
        h_z = h_z * zone_mask_b.to(dtype).unsqueeze(-1)

        # 3. AHU-scoped masked mean + max pooling over serving zones
        # membership[b, k, v] = zone_mask[b, v] & ahu_mask[b, k] & (z2a[b, v] == k)
        k_ids = torch.arange(K_max, device=device, dtype=torch.long).view(1, K_max, 1)
        membership = (
            (z2a.unsqueeze(1) == k_ids)
            & zone_mask_b.unsqueeze(1)
            & ahu_mask_b.unsqueeze(2)
        )  # (B, K_max, V_max)
        mem_f = membership.to(dtype)
        z_counts = mem_f.sum(dim=-1, keepdim=True)  # (B, K_max, 1)
        has_zones = z_counts > 0.0

        z_mean = torch.bmm(mem_f, h_z) / z_counts.clamp(min=1.0)  # (B, K_max, 64)

        if V_max > 0:
            # Finite fill (-1e9) avoids -inf/NaN in backward for empty AHU groups
            h_z_exp = h_z.unsqueeze(1).expand(B, K_max, V_max, h_z.shape[-1])
            z_max_raw = h_z_exp.masked_fill(~membership.unsqueeze(-1), -1e9).max(dim=2).values
            z_max = torch.where(has_zones, z_max_raw, torch.zeros_like(z_max_raw))
        else:
            z_max = torch.zeros(B, K_max, h_z.shape[-1], device=device, dtype=dtype)

        pooled_zones = torch.cat([z_mean, z_max], dim=-1)  # (B, K_max, 128)
        pooled_zones = pooled_zones * ahu_mask_b.to(dtype).unsqueeze(-1)

        # 4. Shared AHU encoder
        h_ctx_a = h_ctx.unsqueeze(1).expand(B, K_max, h_ctx.shape[-1])
        h_a = self.ahu_encoder(
            torch.cat([obs_ahu_clean, pooled_zones, h_ctx_a], dim=-1)
        )  # (B, K_max, 64)
        h_a = h_a * ahu_mask_b.to(dtype).unsqueeze(-1)

        # 5. Building-level masked mean + max pooling over valid AHUs
        a_mask_f = ahu_mask_b.to(dtype).unsqueeze(-1)  # (B, K_max, 1)
        a_counts = a_mask_f.sum(dim=1)  # (B, 1)
        has_ahus = a_counts > 0.0
        a_mean = (h_a * a_mask_f).sum(dim=1) / a_counts.clamp(min=1.0)  # (B, 64)
        if K_max > 0:
            a_max_raw = h_a.masked_fill(~ahu_mask_b.unsqueeze(-1), -1e9).max(dim=1).values
            a_max = torch.where(has_ahus, a_max_raw, torch.zeros_like(a_max_raw))
        else:
            a_max = torch.zeros(B, h_a.shape[-1], device=device, dtype=dtype)
        pooled_ahu = torch.cat([a_mean, a_max], dim=-1)  # (B, 128)

        # 6. Factorized action heads
        plant_raw = self.plant_head(torch.cat([h_ctx, pooled_ahu], dim=-1))  # (B, 3)
        plant_discrete_logits = plant_raw[:, 0]  # (B,)
        plant_continuous = torch.tanh(plant_raw[:, 1:3])  # (B, 2)

        ahu_raw = self.ahu_head(torch.cat([h_a, h_ctx_a], dim=-1))  # (B, K_max, 4)
        ahu_discrete_logits = ahu_raw[:, :, 0] * ahu_mask_b.to(dtype)  # (B, K_max)
        ahu_continuous = torch.tanh(ahu_raw[:, :, 1:4]) * ahu_mask_b.to(dtype).unsqueeze(-1)

        if K_max > 0 and V_max > 0:
            safe_z2a = z2a.clamp(min=0, max=K_max - 1)
            valid_link = zone_mask_b & (z2a >= 0) & (z2a < K_max)
            h_a_serving = torch.gather(
                h_a, dim=1, index=safe_z2a.unsqueeze(-1).expand(B, V_max, h_a.shape[-1])
            )
            h_a_serving = h_a_serving * valid_link.to(dtype).unsqueeze(-1)
        else:
            h_a_serving = torch.zeros(B, V_max, h_a.shape[-1], device=device, dtype=dtype)

        zone_raw = self.zone_head(
            torch.cat([h_z, h_a_serving, h_ctx_z], dim=-1)
        )  # (B, V_max, 2)
        zone_continuous = torch.tanh(zone_raw) * zone_mask_b.to(dtype).unsqueeze(-1)

        return {
            "plant_discrete_logits": plant_discrete_logits,
            "ahu_discrete_logits": ahu_discrete_logits,
            "plant_continuous": plant_continuous,
            "ahu_continuous": ahu_continuous,
            "zone_continuous": zone_continuous,
        }
