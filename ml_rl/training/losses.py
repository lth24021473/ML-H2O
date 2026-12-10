"""Pure-NumPy Behavior Cloning loss formulation (reference contract for Task 2.1 PyTorch).

Key design properties:
- Class-weighted Binary Cross-Entropy with logits for Plant & AHU discrete ON/OFF heads.
- Active-weighted Huber (or MSE) loss for continuous heads, preserving non-zero supervision
  when equipment is OFF (``inactive_weight > 0``) while focusing gradient capacity on active control.
- Strictly zero loss on padding tokens (``ahu_mask == False`` / ``zone_mask == False``).
- Per-sample (building-size-invariant) normalization before batch averaging so an 85-zone
  building never dominates a 39-zone building.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ml_rl.training.dataloader import BCBatch


@dataclass(frozen=True)
class BCLossConfig:
    """Hyperparameters for composite Behavior Cloning loss."""

    plant_pos_weight: float = 1.0
    ahu_pos_weight: float = 1.0
    continuous_loss_type: str = "huber"  # "huber" or "mse"
    huber_delta: float = 0.25
    active_weight: float = 1.0
    inactive_weight: float = 0.10
    w_plant_discrete: float = 1.0
    w_ahu_discrete: float = 1.0
    w_plant_continuous: float = 1.0
    w_ahu_continuous: float = 1.0
    w_zone_continuous: float = 1.5

    def __post_init__(self) -> None:
        if self.plant_pos_weight <= 0.0 or self.ahu_pos_weight <= 0.0:
            raise ValueError("Discrete pos_weights must be positive.")
        if self.continuous_loss_type not in {"huber", "mse"}:
            raise ValueError(f"Unsupported continuous_loss_type={self.continuous_loss_type!r}")
        if self.huber_delta <= 0.0:
            raise ValueError("huber_delta must be positive.")
        if self.active_weight <= 0.0:
            raise ValueError("active_weight must be positive.")
        if self.inactive_weight <= 0.0:
            raise ValueError(
                "inactive_weight must be > 0 so continuous actions retain safe idle supervision when OFF."
            )

    @classmethod
    def from_split_manifest(
        cls,
        split_manifest: dict[str, Any],
        **overrides: Any,
    ) -> "BCLossConfig":
        """Build BCLossConfig using discrete class weights computed strictly on the training subset."""
        disc = split_manifest["training_subset_statistics"]["discrete_class_balance"]
        kwargs = {
            "plant_pos_weight": float(disc["plant"]["pos_weight_capped"]),
            "ahu_pos_weight": float(disc["ahu"]["pos_weight_capped"]),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def _bce_with_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    pos_weight: float,
) -> np.ndarray:
    """Numerically stable weighted BCE-with-logits matching PyTorch BCEWithLogitsLoss."""
    x = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    max_val = np.maximum(-x, 0.0)
    log_weight = (pos_weight - 1.0) * y + 1.0
    # Matches PyTorch: (1 - y) * x + log_weight * (log(exp(-max) + exp(-x - max)) + max)
    return (1.0 - y) * x + log_weight * (
        np.log(np.exp(-max_val) + np.exp(-x - max_val)) + max_val
    )


def _elementwise_continuous_loss(
    preds: np.ndarray,
    targets: np.ndarray,
    *,
    loss_type: str,
    huber_delta: float,
) -> np.ndarray:
    err = np.asarray(preds, dtype=np.float64) - np.asarray(targets, dtype=np.float64)
    if loss_type == "mse":
        return 0.5 * err * err
    abs_err = np.abs(err)
    return np.where(
        abs_err <= huber_delta,
        0.5 * err * err,
        huber_delta * (abs_err - 0.5 * huber_delta),
    )


def _per_sample_masked_mean(
    elem_loss: np.ndarray,
    weights: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Compute weighted element loss normalized by valid (non-padded) element count per sample.

    Normalizing by ``valid_count`` rather than ``sum(weights)`` preserves the true active/inactive
    weight ratio (so ``inactive_weight = 0.10`` genuinely reduces idle loss/gradient by 10x even
    when an entire sample is OFF, e.g. ``plant_continuous``), while guaranteeing:
    - Padded positions (``valid_mask == False``) contribute strictly ``0.0``.
    - Building-size invariance: an 85-zone building has the same sample weight as a 39-zone one.
    - Division-by-zero safety when a sample has zero valid elements.
    """
    mask_f = np.asarray(valid_mask, dtype=np.bool_)
    eff_w = np.where(mask_f, weights, 0.0)
    # Sum over all axes except batch axis 0
    reduce_axes = tuple(range(1, elem_loss.ndim))
    num = np.sum(np.where(mask_f, elem_loss, 0.0) * eff_w, axis=reduce_axes, dtype=np.float64)
    valid_count = np.sum(mask_f, axis=reduce_axes, dtype=np.float64)
    valid_samples = valid_count > 0.0
    if not np.any(valid_samples):
        return 0.0
    return float(np.mean(num[valid_samples] / valid_count[valid_samples]))


def compute_bc_loss_numpy(
    predictions: dict[str, np.ndarray],
    batch: BCBatch,
    config: BCLossConfig,
) -> dict[str, float]:
    """Compute exact composite BC loss and per-head breakdown on a padded BCBatch."""
    t = batch.targets
    inp = batch.inputs
    ahu_mask = inp["ahu_mask"]  # (B, K_max)
    zone_mask = inp["zone_mask"]  # (B, V_max)

    # 1. Plant discrete (B,)
    plant_bce = _bce_with_logits(
        predictions["plant_discrete_logits"],
        t["plant_discrete"],
        pos_weight=config.plant_pos_weight,
    )
    loss_plant_disc = float(np.mean(plant_bce))

    # 2. AHU discrete (B, K_max) — building-size invariant
    ahu_bce = _bce_with_logits(
        predictions["ahu_discrete_logits"],
        t["ahu_discrete"],
        pos_weight=config.ahu_pos_weight,
    )
    loss_ahu_disc = _per_sample_masked_mean(
        ahu_bce, np.ones_like(ahu_bce), ahu_mask
    )

    # 3. Plant continuous (B, 2) — active-weighted by plant_active_mask
    plant_cont_elem = _elementwise_continuous_loss(
        predictions["plant_continuous"],
        t["plant_continuous"],
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    plant_w = np.where(
        t["plant_active_mask"][:, None], config.active_weight, config.inactive_weight
    )
    plant_w = np.broadcast_to(plant_w, plant_cont_elem.shape)
    loss_plant_cont = _per_sample_masked_mean(
        plant_cont_elem, plant_w, np.ones(plant_cont_elem.shape, dtype=np.bool_)
    )

    # 4. AHU continuous (B, K_max, 3) — active-weighted by ahu_active_mask, masked by ahu_mask
    ahu_cont_elem = _elementwise_continuous_loss(
        predictions["ahu_continuous"],
        t["ahu_continuous"],
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    ahu_w = np.where(
        t["ahu_active_mask"][:, :, None], config.active_weight, config.inactive_weight
    )
    ahu_w = np.broadcast_to(ahu_w, ahu_cont_elem.shape)
    ahu_valid_3 = np.broadcast_to(ahu_mask[:, :, None], ahu_cont_elem.shape)
    loss_ahu_cont = _per_sample_masked_mean(ahu_cont_elem, ahu_w, ahu_valid_3)

    # 5. Zone continuous (B, V_max, 2): damper gated by serving AHU; reheat gated by AHU & Plant
    zone_cont_elem = _elementwise_continuous_loss(
        predictions["zone_continuous"],
        t["zone_continuous"],
        loss_type=config.continuous_loss_type,
        huber_delta=config.huber_delta,
    )
    z_w_damper = np.where(
        t["zone_damper_active_mask"], config.active_weight, config.inactive_weight
    )
    z_w_reheat = np.where(
        t["zone_reheat_active_mask"], config.active_weight, config.inactive_weight
    )
    zone_w = np.stack([z_w_damper, z_w_reheat], axis=-1)
    zone_valid_2 = np.broadcast_to(zone_mask[:, :, None], zone_cont_elem.shape)
    loss_zone_cont = _per_sample_masked_mean(zone_cont_elem, zone_w, zone_valid_2)

    total = (
        config.w_plant_discrete * loss_plant_disc
        + config.w_ahu_discrete * loss_ahu_disc
        + config.w_plant_continuous * loss_plant_cont
        + config.w_ahu_continuous * loss_ahu_cont
        + config.w_zone_continuous * loss_zone_cont
    )
    return {
        "total_loss": float(total),
        "plant_discrete_loss": float(loss_plant_disc),
        "ahu_discrete_loss": float(loss_ahu_disc),
        "plant_continuous_loss": float(loss_plant_cont),
        "ahu_continuous_loss": float(loss_ahu_cont),
        "zone_continuous_loss": float(loss_zone_cont),
    }
