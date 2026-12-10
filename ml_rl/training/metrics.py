"""Streaming offline imitation metrics evaluator for Behavior Cloning diagnostics.

Computes:
- Discrete heads: balanced accuracy, precision, recall, F1, plus transition-step metrics.
- Continuous heads (all 7 individual heads): overall MAE/RMSE, active-only MAE/RMSE, inactive MAE.
- Stratified slices: by building, by climate, by occupancy, and by comfort mode.
- Invalid action rate (out-of-bounds continuous, NaN/Inf, or non-binary discrete).

Note: Offline imitation metrics are diagnostic only; closed-loop evaluation on fast_dev
and validation_set is mandatory before judging controller quality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ml_rl.envs.action_codec import ACTION_TOLERANCE
from ml_rl.training.dataloader import BCBatch


@dataclass
class _BinaryConfusion:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, pred_bin: np.ndarray, target_bin: np.ndarray, mask: np.ndarray | None = None) -> None:
        p = np.asarray(pred_bin, dtype=np.int32)
        y = np.asarray(target_bin, dtype=np.int32)
        if mask is not None:
            m = np.asarray(mask, dtype=np.bool_)
            p = p[m]
            y = y[m]
        else:
            p = p.ravel()
            y = y.ravel()
        if p.size == 0:
            return
        self.tp += int(np.sum((p == 1) & (y == 1)))
        self.tn += int(np.sum((p == 0) & (y == 0)))
        self.fp += int(np.sum((p == 1) & (y == 0)))
        self.fn += int(np.sum((p == 0) & (y == 1)))

    def summarize(self) -> dict[str, float | int]:
        total = self.tp + self.tn + self.fp + self.fn
        if total == 0:
            return {
                "count": 0,
                "balanced_accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "accuracy": 0.0,
                "pred_on_rate": 0.0,
                "true_on_rate": 0.0,
            }
        tpr = self.tp / max(self.tp + self.fn, 1)
        tnr = self.tn / max(self.tn + self.fp, 1)
        prec = self.tp / max(self.tp + self.fp, 1)
        rec = tpr
        f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
        if self.tp + self.fn == 0:
            bal_acc = tnr
        elif self.tn + self.fp == 0:
            bal_acc = tpr
        else:
            bal_acc = 0.5 * (tpr + tnr)
        return {
            "count": int(total),
            "balanced_accuracy": round(float(bal_acc), 6),
            "precision": round(float(prec), 6),
            "recall": round(float(rec), 6),
            "f1": round(float(f1), 6),
            "accuracy": round(float((self.tp + self.tn) / total), 6),
            "pred_on_rate": round(float((self.tp + self.fp) / total), 6),
            "true_on_rate": round(float((self.tp + self.fn) / total), 6),
        }


@dataclass
class _RegAccumulator:
    count: int = 0
    abs_sum: float = 0.0
    sq_sum: float = 0.0
    active_count: int = 0
    active_abs_sum: float = 0.0
    active_sq_sum: float = 0.0
    inactive_count: int = 0
    inactive_abs_sum: float = 0.0

    def add(
        self,
        pred: np.ndarray,
        target: np.ndarray,
        active_mask: np.ndarray,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        p = np.asarray(pred, dtype=np.float64)
        y = np.asarray(target, dtype=np.float64)
        act = np.asarray(active_mask, dtype=np.bool_)
        if valid_mask is not None:
            m = np.asarray(valid_mask, dtype=np.bool_)
            p = p[m]
            y = y[m]
            act = act[m]
        else:
            p = p.ravel()
            y = y.ravel()
            act = act.ravel()
        if p.size == 0:
            return
        finite = np.isfinite(p) & np.isfinite(y)
        p, y, act = p[finite], y[finite], act[finite]
        if p.size == 0:
            return
        err = p - y
        abs_err = np.abs(err)
        sq_err = err * err

        self.count += int(p.size)
        self.abs_sum += float(np.sum(abs_err))
        self.sq_sum += float(np.sum(sq_err))

        if np.any(act):
            self.active_count += int(np.sum(act))
            self.active_abs_sum += float(np.sum(abs_err[act]))
            self.active_sq_sum += float(np.sum(sq_err[act]))
        inact = ~act
        if np.any(inact):
            self.inactive_count += int(np.sum(inact))
            self.inactive_abs_sum += float(np.sum(abs_err[inact]))

    def summarize(self) -> dict[str, float | int]:
        return {
            "count": int(self.count),
            "mae": round(self.abs_sum / max(self.count, 1), 6),
            "rmse": round(float(np.sqrt(self.sq_sum / max(self.count, 1))), 6),
            "active_count": int(self.active_count),
            "active_mae": round(self.active_abs_sum / max(self.active_count, 1), 6),
            "active_rmse": round(float(np.sqrt(self.active_sq_sum / max(self.active_count, 1))), 6),
            "inactive_mae": round(self.inactive_abs_sum / max(self.inactive_count, 1), 6),
        }


@dataclass
class _SliceBucket:
    plant_disc: _BinaryConfusion = field(default_factory=_BinaryConfusion)
    ahu_disc: _BinaryConfusion = field(default_factory=_BinaryConfusion)
    zone_damper: _RegAccumulator = field(default_factory=_RegAccumulator)
    zone_reheat: _RegAccumulator = field(default_factory=_RegAccumulator)
    ahu_temp: _RegAccumulator = field(default_factory=_RegAccumulator)
    plant_water: _RegAccumulator = field(default_factory=_RegAccumulator)

    def summarize(self) -> dict[str, Any]:
        return {
            "plant_discrete_bal_acc": self.plant_disc.summarize()["balanced_accuracy"],
            "ahu_discrete_bal_acc": self.ahu_disc.summarize()["balanced_accuracy"],
            "ahu_temp_active_mae": self.ahu_temp.summarize()["active_mae"],
            "plant_water_active_mae": self.plant_water.summarize()["active_mae"],
            "zone_damper_active_mae": self.zone_damper.summarize()["active_mae"],
            "zone_reheat_active_mae": self.zone_reheat.summarize()["active_mae"],
            "transitions": self.plant_disc.summarize()["count"],
        }


class BCMetricsAccumulator:
    """Streaming accumulator for all required Task 1.2 offline imitation metrics."""

    def __init__(self) -> None:
        self.plant_disc = _BinaryConfusion()
        self.ahu_disc = _BinaryConfusion()
        self.plant_transition = _BinaryConfusion()
        self.ahu_transition = _BinaryConfusion()

        self.heads: dict[str, _RegAccumulator] = {
            "plant_supply_water_temp": _RegAccumulator(),
            "plant_differential_pressure": _RegAccumulator(),
            "ahu_supply_air_temp": _RegAccumulator(),
            "ahu_static_pressure": _RegAccumulator(),
            "ahu_recirculation": _RegAccumulator(),
            "zone_damper": _RegAccumulator(),
            "zone_reheat": _RegAccumulator(),
        }
        self.by_building: dict[str, _SliceBucket] = {}
        self.by_climate: dict[str, _SliceBucket] = {}
        self.by_occupancy: dict[str, _SliceBucket] = {
            "occupied": _SliceBucket(),
            "unoccupied": _SliceBucket(),
        }
        self.by_comfort: dict[str, _SliceBucket] = {
            "comfort": _SliceBucket(),
            "eco": _SliceBucket(),
        }
        self.total_action_elements = 0
        self.invalid_action_elements = 0

    def _count_invalid(self, arr: np.ndarray, *, valid_mask: np.ndarray | None = None, is_discrete: bool = False) -> None:
        vals = np.asarray(arr)
        if valid_mask is not None:
            vals = vals[np.asarray(valid_mask, dtype=np.bool_)]
        else:
            vals = vals.ravel()
        if vals.size == 0:
            return
        self.total_action_elements += int(vals.size)
        if is_discrete:
            bad = (~np.isfinite(vals)) | ((vals != 0) & (vals != 1))
        else:
            bound = 1.0 + ACTION_TOLERANCE
            bad = (~np.isfinite(vals)) | (vals < -bound) | (vals > bound)
        self.invalid_action_elements += int(np.sum(bad))

    def update(self, predictions: dict[str, np.ndarray], batch: BCBatch) -> None:
        t = batch.targets
        inp = batch.inputs
        ahu_mask = inp["ahu_mask"]
        zone_mask = inp["zone_mask"]

        if "plant_discrete" in predictions:
            pred_p_disc = np.asarray(predictions["plant_discrete"])
        else:
            pred_p_disc = (np.asarray(predictions["plant_discrete_logits"]) >= 0.0).astype(np.int32)

        if "ahu_discrete" in predictions:
            pred_a_disc = np.asarray(predictions["ahu_discrete"])
        else:
            pred_a_disc = (np.asarray(predictions["ahu_discrete_logits"]) >= 0.0).astype(np.int32)

        pred_p_cont = np.asarray(predictions["plant_continuous"])
        pred_a_cont = np.asarray(predictions["ahu_continuous"])
        pred_z_cont = np.asarray(predictions["zone_continuous"])

        # Invalid action tracking
        self._count_invalid(pred_p_disc, is_discrete=True)
        self._count_invalid(pred_a_disc, valid_mask=ahu_mask, is_discrete=True)
        self._count_invalid(pred_p_cont)
        self._count_invalid(pred_a_cont, valid_mask=np.broadcast_to(ahu_mask[:, :, None], pred_a_cont.shape))
        self._count_invalid(pred_z_cont, valid_mask=np.broadcast_to(zone_mask[:, :, None], pred_z_cont.shape))

        # Discrete & transition metrics
        self.plant_disc.add(pred_p_disc, t["plant_discrete"])
        self.ahu_disc.add(pred_a_disc, t["ahu_discrete"], mask=ahu_mask)
        self.plant_transition.add(pred_p_disc, t["plant_discrete"], mask=t["plant_transition_mask"])
        self.ahu_transition.add(pred_a_disc, t["ahu_discrete"], mask=t["ahu_transition_mask"])

        # Per-head continuous metrics
        self.heads["plant_supply_water_temp"].add(
            pred_p_cont[:, 0], t["plant_continuous"][:, 0], t["plant_active_mask"]
        )
        self.heads["plant_differential_pressure"].add(
            pred_p_cont[:, 1], t["plant_continuous"][:, 1], t["plant_active_mask"]
        )
        self.heads["ahu_supply_air_temp"].add(
            pred_a_cont[:, :, 0], t["ahu_continuous"][:, :, 0], t["ahu_active_mask"], valid_mask=ahu_mask
        )
        self.heads["ahu_static_pressure"].add(
            pred_a_cont[:, :, 1], t["ahu_continuous"][:, :, 1], t["ahu_active_mask"], valid_mask=ahu_mask
        )
        self.heads["ahu_recirculation"].add(
            pred_a_cont[:, :, 2], t["ahu_continuous"][:, :, 2], t["ahu_active_mask"], valid_mask=ahu_mask
        )
        self.heads["zone_damper"].add(
            pred_z_cont[:, :, 0], t["zone_continuous"][:, :, 0], t["zone_damper_active_mask"], valid_mask=zone_mask
        )
        self.heads["zone_reheat"].add(
            pred_z_cont[:, :, 1], t["zone_continuous"][:, :, 1], t["zone_reheat_active_mask"], valid_mask=zone_mask
        )

        # Stratified slices
        B = batch.batch_size
        buildings = batch.meta["building"]
        climates = batch.meta["climate"]
        occ_flags = batch.meta["occupied"]
        cm_flags = batch.meta["comfort_mode_now"]

        def _update_slice(bucket: _SliceBucket, idx_mask: np.ndarray) -> None:
            if not np.any(idx_mask):
                return
            bucket.plant_disc.add(pred_p_disc[idx_mask], t["plant_discrete"][idx_mask])
            bucket.ahu_disc.add(pred_a_disc[idx_mask], t["ahu_discrete"][idx_mask], mask=ahu_mask[idx_mask])
            bucket.ahu_temp.add(
                pred_a_cont[idx_mask, :, 0],
                t["ahu_continuous"][idx_mask, :, 0],
                t["ahu_active_mask"][idx_mask],
                valid_mask=ahu_mask[idx_mask],
            )
            bucket.plant_water.add(
                pred_p_cont[idx_mask, 0],
                t["plant_continuous"][idx_mask, 0],
                t["plant_active_mask"][idx_mask],
            )
            bucket.zone_damper.add(
                pred_z_cont[idx_mask, :, 0],
                t["zone_continuous"][idx_mask, :, 0],
                t["zone_damper_active_mask"][idx_mask],
                valid_mask=zone_mask[idx_mask],
            )
            bucket.zone_reheat.add(
                pred_z_cont[idx_mask, :, 1],
                t["zone_continuous"][idx_mask, :, 1],
                t["zone_reheat_active_mask"][idx_mask],
                valid_mask=zone_mask[idx_mask],
            )

        b_arr = np.asarray(buildings)
        for b_name in sorted(set(buildings)):
            bucket = self.by_building.setdefault(b_name, _SliceBucket())
            _update_slice(bucket, b_arr == b_name)

        c_arr = np.asarray(climates)
        for c_name in sorted(set(climates)):
            bucket = self.by_climate.setdefault(c_name, _SliceBucket())
            _update_slice(bucket, c_arr == c_name)

        _update_slice(self.by_occupancy["occupied"], occ_flags)
        _update_slice(self.by_occupancy["unoccupied"], ~occ_flags)
        _update_slice(self.by_comfort["comfort"], cm_flags)
        _update_slice(self.by_comfort["eco"], ~cm_flags)

    def summarize(self) -> dict[str, Any]:
        return {
            "evaluation_note": (
                "Offline imitation metrics only; never use offline loss/MAE alone to claim "
                "closed-loop HVAC control quality. Always validate closed-loop on fast_dev/validation_set."
            ),
            "discrete": {
                "plant": self.plant_disc.summarize(),
                "ahu": self.ahu_disc.summarize(),
            },
            "transition_steps": {
                "plant": self.plant_transition.summarize(),
                "ahu": self.ahu_transition.summarize(),
            },
            "continuous_heads": {k: v.summarize() for k, v in self.heads.items()},
            "by_building": {k: v.summarize() for k, v in sorted(self.by_building.items())},
            "by_climate": {k: v.summarize() for k, v in sorted(self.by_climate.items())},
            "by_occupancy": {k: v.summarize() for k, v in self.by_occupancy.items()},
            "by_comfort_mode": {k: v.summarize() for k, v in self.by_comfort.items()},
            "invalid_action_rate": round(
                self.invalid_action_elements / max(self.total_action_elements, 1), 8
            ),
        }
