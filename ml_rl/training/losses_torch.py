"""Differentiable PyTorch Behavior Cloning loss matching ml_rl.training.losses bit-for-bit.

Key guarantees:
- Uses ``F.binary_cross_entropy_with_logits(..., pos_weight=...)`` for discrete ON/OFF heads.
- Uses ``F.huber_loss(..., delta=huber_delta, reduction="none")`` (NOT ``smooth_l1_loss``, which
  differs by a factor of ``1 / delta`` when ``delta != 1.0``).
- Normalizes weighted element loss by the count of valid (non-padded) elements per sample,
  preserving the exact active/inactive weight ratio (e.g., 1.0 vs 0.10) even when all elements
  of a sample are inactive, while keeping zero padding contribution and building-size invariance.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ml_rl.training.losses import BCLossConfig


def _elementwise_continuous_loss_torch(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_type: str,
    huber_delta: float,
) -> torch.Tensor:
    if loss_type == "mse":
        err = preds - targets
        return 0.5 * err * err
    # Exact match to NumPy reference: 0.5 * e^2 for |e| <= delta, delta * (|e| - 0.5*delta) otherwise
    return F.huber_loss(preds, targets, reduction="none", delta=huber_delta)


def _per_sample_masked_mean_torch(
    elem_loss: torch.Tensor,
    weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Weighted element loss normalized by valid (non-padded) element count per sample."""
    mask_b = valid_mask.to(dtype=torch.bool)
    mask_f = mask_b.to(dtype=elem_loss.dtype)
    eff_w = torch.where(mask_b, weights, torch.zeros_like(weights))
    reduce_dims = tuple(range(1, elem_loss.ndim))

    # Mask elem_loss before multiply so garbage/NaN in padded positions cannot contaminate gradients
    safe_elem = torch.where(mask_b, elem_loss, torch.zeros_like(elem_loss))
    num = (safe_elem * eff_w).sum(dim=reduce_dims)
    valid_count = mask_f.sum(dim=reduce_dims)
    valid_samples = valid_count > 0.0
    if not bool(valid_samples.any()):
        return elem_loss.new_zeros(())
    return (num[valid_samples] / valid_count[valid_samples]).mean()


def compute_bc_loss_torch(
    predictions: dict[str, torch.Tensor],
    inputs: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    config: BCLossConfig,
) -> dict[str, torch.Tensor]:
    """Compute differentiable composite BC loss and per-head breakdown on padded PyTorch tensors."""
    dtype = predictions["plant_discrete_logits"].dtype
    device = predictions["plant_discrete_logits"].device

    ahu_mask = inputs["ahu_mask"].to(dtype=torch.bool)
    zone_mask = inputs["zone_mask"].to(dtype=torch.bool)

    # 1. Plant discrete (B,)
    plant_pw = torch.tensor(config.plant_pos_weight, dtype=dtype, device=device)
    plant_bce = F.binary_cross_entropy_with_logits(
        predictions["plant_discrete_logits"],
        targets["plant_discrete"].to(dtype=dtype),
        pos_weight=plant_pw,
        reduction="none",
    )
    loss_plant_disc = plant_bce.mean()

    # 2. AHU discrete (B, K_max)
    ahu_pw = torch.tensor(config.ahu_pos_weight, dtype=dtype, device=device)
    ahu_bce = F.binary_cross_entropy_with_logits(
        predictions["ahu_discrete_logits"],
        targets["ahu_discrete"].to(dtype=dtype),
        pos_weight=ahu_pw,
        reduction="none",
    )
    loss_ahu_disc = _per_sample_masked_mean_torch(
        ahu_bce, torch.ones_like(ahu_bce), ahu_mask
    )

    # 3. Plant continuous (B, 2)
    plant_cont_elem = _elementwise_continuous_loss_torch(
        predictions["plant_continuous"],
        targets["plant_continuous"].to(dtype=dtype),
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    plant_active = targets["plant_active_mask"].to(dtype=torch.bool).unsqueeze(-1)
    plant_w = torch.where(
        plant_active,
        torch.full_like(plant_cont_elem, config.active_weight),
        torch.full_like(plant_cont_elem, config.inactive_weight),
    )
    loss_plant_cont = _per_sample_masked_mean_torch(
        plant_cont_elem,
        plant_w,
        torch.ones(plant_cont_elem.shape, dtype=torch.bool, device=device),
    )

    # 4. AHU continuous (B, K_max, 3)
    ahu_cont_elem = _elementwise_continuous_loss_torch(
        predictions["ahu_continuous"],
        targets["ahu_continuous"].to(dtype=dtype),
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    ahu_active = targets["ahu_active_mask"].to(dtype=torch.bool).unsqueeze(-1)
    ahu_w = torch.where(
        ahu_active,
        torch.full_like(ahu_cont_elem, config.active_weight),
        torch.full_like(ahu_cont_elem, config.inactive_weight),
    )
    ahu_valid_3 = ahu_mask.unsqueeze(-1).expand_as(ahu_cont_elem)
    loss_ahu_cont = _per_sample_masked_mean_torch(ahu_cont_elem, ahu_w, ahu_valid_3)

    # 5. Zone continuous (B, V_max, 2)
    zone_cont_elem = _elementwise_continuous_loss_torch(
        predictions["zone_continuous"],
        targets["zone_continuous"].to(dtype=dtype),
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    z_damper_act = targets["zone_damper_active_mask"].to(dtype=torch.bool)
    z_reheat_act = targets["zone_reheat_active_mask"].to(dtype=torch.bool)
    z_w_damper = torch.where(
        z_damper_act,
        torch.full(z_damper_act.shape, config.active_weight, dtype=dtype, device=device),
        torch.full(z_damper_act.shape, config.inactive_weight, dtype=dtype, device=device),
    )
    z_w_reheat = torch.where(
        z_reheat_act,
        torch.full(z_reheat_act.shape, config.active_weight, dtype=dtype, device=device),
        torch.full(z_reheat_act.shape, config.inactive_weight, dtype=dtype, device=device),
    )
    zone_w = torch.stack([z_w_damper, z_w_reheat], dim=-1)
    zone_valid_2 = zone_mask.unsqueeze(-1).expand_as(zone_cont_elem)
    loss_zone_cont = _per_sample_masked_mean_torch(zone_cont_elem, zone_w, zone_valid_2)

    total = (
        config.w_plant_discrete * loss_plant_disc
        + config.w_ahu_discrete * loss_ahu_disc
        + config.w_plant_continuous * loss_plant_cont
        + config.w_ahu_continuous * loss_ahu_cont
        + config.w_zone_continuous * loss_zone_cont
    )
    return {
        "total_loss": total,
        "plant_discrete_loss": loss_plant_disc,
        "ahu_discrete_loss": loss_ahu_disc,
        "plant_continuous_loss": loss_plant_cont,
        "ahu_continuous_loss": loss_ahu_cont,
        "zone_continuous_loss": loss_zone_cont,
    }
