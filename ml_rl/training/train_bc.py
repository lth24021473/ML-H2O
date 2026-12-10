"""Reproducible PyTorch CPU Behavior Cloning trainer for ml_bc_v1 (Task 2.1).

Features:
- Driven by ml_rl/configs/bc_v1_training.yaml (grouped building split, zero leakage).
- Streaming lazy BCDataLoader (never loads full dataset into RAM).
- Deterministic seeding + exact RNG restoration on --resume.
- Atomic checkpoint writing (last.pt, best_val.pt, train_state.json, metrics_history.jsonl).
- Strict provenance verification on resume; refuses to overwrite completed runs.
- Per-epoch train/val loss breakdown, discrete & continuous imitation metrics, LR, runtime, RAM.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import torch
import yaml

from ml_rl.envs.representation import feature_contract_sha256
from ml_rl.experiments.logger import get_memory_stats_mb
from ml_rl.training.dataloader import BCBatch, BCDataLoader, MixedBCDataLoader
from ml_rl.training.losses import BCLossConfig
from ml_rl.training.losses_torch import compute_bc_loss_torch
from ml_rl.training.metrics import BCMetricsAccumulator
from ml_rl.training.model_bc_v1 import DeepSetsBCConfig, DeepSetsBCV1
from ml_rl.training.splits import (
    build_grouped_bc_split_manifest,
    verify_split_manifest_isolation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml_rl" / "configs" / "bc_v1_training.yaml"


class TrainingResumeError(RuntimeError):
    """Raised when resuming a run with incompatible provenance or overwriting a completed run."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python_random": random.getstate(),
        "numpy_random": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python_random"])
    np.random.set_state(state["numpy_random"])
    torch.set_rng_state(state["torch_cpu"])


def _batch_to_torch(batch: BCBatch) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    inputs_t = {
        "obs_global": torch.from_numpy(batch.inputs["obs_global"]),
        "obs_plant": torch.from_numpy(batch.inputs["obs_plant"]),
        "obs_ahu": torch.from_numpy(batch.inputs["obs_ahu"]),
        "obs_zone": torch.from_numpy(batch.inputs["obs_zone"]),
        "zone_to_ahu": torch.from_numpy(batch.inputs["zone_to_ahu"].astype(np.int64)),
        "ahu_mask": torch.from_numpy(batch.inputs["ahu_mask"]),
        "zone_mask": torch.from_numpy(batch.inputs["zone_mask"]),
    }
    targets_t = {
        "plant_discrete": torch.from_numpy(batch.targets["plant_discrete"]),
        "ahu_discrete": torch.from_numpy(batch.targets["ahu_discrete"]),
        "plant_continuous": torch.from_numpy(batch.targets["plant_continuous"]),
        "ahu_continuous": torch.from_numpy(batch.targets["ahu_continuous"]),
        "zone_continuous": torch.from_numpy(batch.targets["zone_continuous"]),
        "plant_active_mask": torch.from_numpy(batch.targets["plant_active_mask"]),
        "ahu_active_mask": torch.from_numpy(batch.targets["ahu_active_mask"]),
        "zone_damper_active_mask": torch.from_numpy(batch.targets["zone_damper_active_mask"]),
        "zone_reheat_active_mask": torch.from_numpy(batch.targets["zone_reheat_active_mask"]),
    }
    return inputs_t, targets_t


def _assert_finite_dict(tensors: dict[str, torch.Tensor], label: str) -> None:
    for k, v in tensors.items():
        if not bool(torch.isfinite(v).all()):
            raise FloatingPointError(f"Non-finite value detected in {label}[{k!r}].")


def _build_loss_config(cfg: dict[str, Any], split_manifest: dict[str, Any]) -> BCLossConfig:
    lcfg = cfg.get("loss", {})
    hw = lcfg.get("head_weights", {})
    cw = lcfg.get("comfort_weighting", {})
    return BCLossConfig.from_split_manifest(
        split_manifest,
        continuous_loss_type=str(lcfg.get("continuous_loss_type", "huber")),
        huber_delta=float(lcfg.get("huber_delta", 0.25)),
        active_weight=float(lcfg.get("active_weight", 1.0)),
        inactive_weight=float(lcfg.get("inactive_weight", 0.10)),
        w_plant_discrete=float(hw.get("plant_discrete", 1.0)),
        w_ahu_discrete=float(hw.get("ahu_discrete", 1.0)),
        w_plant_continuous=float(hw.get("plant_continuous", 1.0)),
        w_ahu_continuous=float(hw.get("ahu_continuous", 1.0)),
        w_zone_continuous=float(hw.get("zone_continuous", 1.5)),
        comfort_weight_enabled=bool(cw.get("enabled", False)),
        comfort_weight_occ_base=float(cw.get("occ_base", 1.25)),
        comfort_weight_preheat_base=float(cw.get("preheat_base", 1.25)),
        comfort_weight_margin_slope=float(cw.get("margin_slope", 0.60)),
        comfort_weight_max=float(cw.get("max_weight", 3.0)),
        comfort_weight_zone_boost=float(cw.get("zone_boost", 0.50)),
        comfort_weight_normalize_batch=bool(cw.get("normalize_batch", True)),
    )


def compute_composite_bc_v2_metric(val_metrics: dict[str, Any]) -> float:
    """Balanced internal_val selection score (lower is better) combining discrete & active continuous errors.

    Prevents discrete-dominated total loss from halting training while continuous heads
    (especially zone_damper and zone_reheat) are still under-converged.
    """
    disc = val_metrics["discrete"]
    p_ba = float(disc["plant"]["balanced_accuracy"])
    p_f1 = float(disc["plant"]["f1"])
    a_ba = float(disc["ahu"]["balanced_accuracy"])
    a_f1 = float(disc["ahu"]["f1"])
    disc_err = 0.5 * (1.0 - p_ba) + 0.5 * (1.0 - a_ba) + 0.25 * (1.0 - p_f1) + 0.25 * (1.0 - a_f1)

    ch = val_metrics["continuous_heads"]
    active_maes = [float(ch[k]["active_mae"]) for k in ch if int(ch[k]["active_count"]) > 0]
    mean_act_mae = float(np.mean(active_maes)) if active_maes else 0.0
    z_damp_mae = float(ch["zone_damper"]["active_mae"])
    z_reh_mae = float(ch["zone_reheat"]["active_mae"])
    cont_err = mean_act_mae + 0.5 * z_damp_mae + 0.5 * z_reh_mae
    return round(float(disc_err + cont_err), 6)


def measure_head_gradient_norms(
    model: DeepSetsBCV1,
    batch: BCBatch,
    loss_cfg: BCLossConfig,
) -> dict[str, float]:
    """Measure weighted gradient L2 norm contributed by each loss head on one batch (diagnostic only)."""
    was_training = model.training
    model.train()
    inputs_t, targets_t = _batch_to_torch(batch)
    preds_t = model(
        obs_global=inputs_t["obs_global"],
        obs_plant=inputs_t["obs_plant"],
        obs_ahu=inputs_t["obs_ahu"],
        obs_zone=inputs_t["obs_zone"],
        zone_to_ahu=inputs_t["zone_to_ahu"],
        ahu_mask=inputs_t["ahu_mask"],
        zone_mask=inputs_t["zone_mask"],
    )
    losses_t = compute_bc_loss_torch(preds_t, inputs_t, targets_t, loss_cfg)
    weighted_terms = {
        "plant_discrete": loss_cfg.w_plant_discrete * losses_t["plant_discrete_loss"],
        "ahu_discrete": loss_cfg.w_ahu_discrete * losses_t["ahu_discrete_loss"],
        "plant_continuous": loss_cfg.w_plant_continuous * losses_t["plant_continuous_loss"],
        "ahu_continuous": loss_cfg.w_ahu_continuous * losses_t["ahu_continuous_loss"],
        "zone_continuous": loss_cfg.w_zone_continuous * losses_t["zone_continuous_loss"],
    }
    params = [p for p in model.parameters() if p.requires_grad]
    norms: dict[str, float] = {}
    keys = list(weighted_terms.keys())
    for i, k in enumerate(keys):
        grads = torch.autograd.grad(
            weighted_terms[k], params, retain_graph=(i < len(keys) - 1), allow_unused=True
        )
        sq = sum(float(g.detach().pow(2).sum().item()) for g in grads if g is not None)
        norms[k] = round(float(sq ** 0.5), 6)
    disc_tot = norms["plant_discrete"] + norms["ahu_discrete"]
    cont_tot = norms["plant_continuous"] + norms["ahu_continuous"] + norms["zone_continuous"]
    norms["continuous_to_discrete_ratio"] = round(cont_tot / max(disc_tot, 1e-12), 4)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()
    return norms


def evaluate_epoch(
    model: DeepSetsBCV1,
    val_loader: BCDataLoader,
    loss_cfg: BCLossConfig,
    *,
    epoch: int = 0,
    discrete_threshold: float = 0.5,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run deterministic no-grad validation pass and return mean losses + full imitation metrics."""
    model.eval()
    loss_sums: dict[str, float] = {
        "total_loss": 0.0,
        "plant_discrete_loss": 0.0,
        "ahu_discrete_loss": 0.0,
        "plant_continuous_loss": 0.0,
        "ahu_continuous_loss": 0.0,
        "zone_continuous_loss": 0.0,
    }
    total_samples = 0
    acc = BCMetricsAccumulator()

    with torch.no_grad():
        for batch in val_loader.iter_batches(epoch=epoch):
            inputs_t, targets_t = _batch_to_torch(batch)
            preds_t = model(
                obs_global=inputs_t["obs_global"],
                obs_plant=inputs_t["obs_plant"],
                obs_ahu=inputs_t["obs_ahu"],
                obs_zone=inputs_t["obs_zone"],
                zone_to_ahu=inputs_t["zone_to_ahu"],
                ahu_mask=inputs_t["ahu_mask"],
                zone_mask=inputs_t["zone_mask"],
            )
            _assert_finite_dict(preds_t, "val_preds")
            losses_t = compute_bc_loss_torch(preds_t, inputs_t, targets_t, loss_cfg)
            _assert_finite_dict(losses_t, "val_losses")

            bs = batch.batch_size
            total_samples += bs
            for k in loss_sums:
                loss_sums[k] += float(losses_t[k].item()) * bs

            preds_np = {k: v.cpu().numpy() for k, v in preds_t.items()}
            acc.update(preds_np, batch)

    if total_samples == 0:
        raise RuntimeError("Validation loader yielded zero transitions.")
    mean_losses = {k: round(v / total_samples, 6) for k, v in loss_sums.items()}
    return mean_losses, acc.summarize()


def train_bc_model(
    config: dict[str, Any],
    *,
    run_id: str,
    output_root: Path | None = None,
    dataset_dir_override: Path | None = None,
    max_epochs_override: int | None = None,
    batch_size_override: int | None = None,
    resume: bool = False,
    verify_sha256: bool = True,
    quiet: bool = False,
) -> dict[str, Any]:
    """Train DeepSetsBCV1 with per-epoch atomic checkpoints, early stopping, and exact resume."""
    t_cfg = dict(config["training"])
    d_cfg = dict(config["dataset"])
    if max_epochs_override is not None:
        t_cfg["max_epochs"] = int(max_epochs_override)
    if batch_size_override is not None:
        t_cfg["batch_size"] = int(batch_size_override)

    seed = int(t_cfg.get("seed", 42))
    batch_size = int(t_cfg.get("batch_size", 64))
    max_epochs = int(t_cfg.get("max_epochs", 30))
    lr = float(t_cfg.get("learning_rate", 1e-3))
    weight_decay = float(t_cfg.get("weight_decay", 1e-4))
    min_lr = float(t_cfg.get("min_lr", 1e-5))
    grad_clip_norm = float(t_cfg.get("grad_clip_norm", 1.0))
    patience = int(t_cfg.get("early_stopping_patience", 8))
    num_threads = int(t_cfg.get("torch_num_threads", 4))
    window_size = int(d_cfg.get("episode_window_size", 2))

    torch.set_num_threads(num_threads)
    _set_deterministic_seed(seed)

    dataset_dir = (
        Path(dataset_dir_override)
        if dataset_dir_override is not None
        else (REPO_ROOT / d_cfg["dataset_dir"])
    )
    runs_root = (
        Path(output_root)
        if output_root is not None
        else (REPO_ROOT / config.get("checkpointing", {}).get("runs_root", "results/ml_rl_runs"))
    )
    run_dir = runs_root / run_id
    ckpt_dir = run_dir / "checkpoints"
    last_ckpt_path = ckpt_dir / "last.pt"
    best_ckpt_path = ckpt_dir / "best_val.pt"
    state_json_path = ckpt_dir / "train_state.json"
    history_jsonl_path = run_dir / "metrics_history.jsonl"
    summary_json_path = run_dir / "training_summary.json"

    # Guard against overwriting an existing completed run
    if state_json_path.is_file():
        existing_state = json.loads(state_json_path.read_text(encoding="utf-8"))
        if not resume:
            raise TrainingResumeError(
                f"Run directory {run_dir} already exists (status={existing_state.get('status')}). "
                "Pass --resume to continue an incomplete run or choose a new --run-id."
            )
        if existing_state.get("status") == "completed":
            raise TrainingResumeError(
                f"Run {run_id!r} is already marked completed at epoch "
                f"{existing_state.get('last_completed_epoch')}; refusing to overwrite."
            )
    elif resume:
        raise TrainingResumeError(
            f"Cannot --resume run {run_id!r}: checkpoint state {state_json_path} not found."
        )

    # Build/verify grouped split manifest (class weights computed STRICTLY on train subset)
    split_manifest_path = run_dir / "split_manifest.json"
    if resume and split_manifest_path.is_file():
        split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        verify_split_manifest_isolation(split_manifest)
    else:
        split_manifest = build_grouped_bc_split_manifest(
            dataset_dir,
            val_building=str(d_cfg.get("internal_val_building", "building_train_4")),
            split_seed=int(d_cfg.get("split_seed", 42)),
            pos_weight_cap=float(config.get("loss", {}).get("pos_weight_cap", 20.0)),
            verify_sha256=verify_sha256,
            output_path=split_manifest_path,
        )
        verify_split_manifest_isolation(split_manifest)

    primary = split_manifest["primary_split"]
    model_cfg = DeepSetsBCConfig.from_yaml_dict(config)
    loss_cfg = _build_loss_config(config, split_manifest)

    selection_metric_name = str(t_cfg.get("selection_metric_internal", "internal_val_total_loss"))
    if selection_metric_name not in {"internal_val_total_loss", "composite_bc_v2"}:
        raise ValueError(f"Unsupported selection_metric_internal={selection_metric_name!r}")

    recovery_dir_raw = d_cfg.get("recovery_dataset_dir")
    recovery_ratio = float(d_cfg.get("recovery_sampling_ratio", 0.5)) if recovery_dir_raw else 0.0
    warm_start_raw = t_cfg.get("warm_start_checkpoint")
    warm_start_path = (
        (Path(warm_start_raw) if Path(warm_start_raw).is_absolute() else (REPO_ROOT / warm_start_raw))
        if warm_start_raw
        else None
    )
    warm_start_sha = _sha256_file(warm_start_path) if warm_start_path is not None else None

    recovery_manifest_sha: str | None = None
    recovery_loader: BCDataLoader | None = None
    if recovery_dir_raw:
        rec_dir = Path(recovery_dir_raw) if Path(recovery_dir_raw).is_absolute() else (REPO_ROOT / recovery_dir_raw)
        rec_manifest_path = rec_dir / "manifest.json"
        if not rec_manifest_path.is_file():
            raise FileNotFoundError(f"Recovery dataset manifest not found: {rec_manifest_path}")
        recovery_manifest_sha = _sha256_file(rec_manifest_path)
        recovery_loader = BCDataLoader(
            rec_dir,
            batch_size=batch_size,
            collate="padded",
            shuffle=True,
            episode_window_size=window_size,
            seed=seed + 97,
            use_teacher_action=True,
            verify_sha256=verify_sha256,
        )
        # Strict leakage guard: recovery episodes MUST come ONLY from primary train_buildings
        allowed_train_b = set(primary["train_buildings"])
        for ep_rec in recovery_loader.dataset.episode_records:
            b = str(ep_rec["building"])
            if b not in allowed_train_b:
                raise RuntimeError(
                    f"Data leakage blocked: recovery episode {ep_rec['episode_id']!r} uses "
                    f"building {b!r}, outside primary train_buildings={sorted(allowed_train_b)}."
                )

    training_hparams_snapshot = {
        "seed": seed,
        "batch_size": batch_size,
        "max_epochs": max_epochs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "min_lr": min_lr,
        "grad_clip_norm": grad_clip_norm,
        "early_stopping_patience": patience,
        "episode_window_size": window_size,
        "selection_metric_internal": selection_metric_name,
        "warm_start_checkpoint_sha256": warm_start_sha,
        "recovery_dataset_manifest_sha256": recovery_manifest_sha,
        "recovery_sampling_ratio": recovery_ratio if recovery_loader is not None else None,
        "loss_config": {
            "plant_pos_weight": round(loss_cfg.plant_pos_weight, 6),
            "ahu_pos_weight": round(loss_cfg.ahu_pos_weight, 6),
            "continuous_loss_type": loss_cfg.continuous_loss_type,
            "huber_delta": loss_cfg.huber_delta,
            "active_weight": loss_cfg.active_weight,
            "inactive_weight": loss_cfg.inactive_weight,
            "w_plant_discrete": loss_cfg.w_plant_discrete,
            "w_ahu_discrete": loss_cfg.w_ahu_discrete,
            "w_plant_continuous": loss_cfg.w_plant_continuous,
            "w_ahu_continuous": loss_cfg.w_ahu_continuous,
            "w_zone_continuous": loss_cfg.w_zone_continuous,
            "comfort_weight_enabled": loss_cfg.comfort_weight_enabled,
            "comfort_weight_occ_base": loss_cfg.comfort_weight_occ_base,
            "comfort_weight_preheat_base": loss_cfg.comfort_weight_preheat_base,
            "comfort_weight_margin_slope": loss_cfg.comfort_weight_margin_slope,
            "comfort_weight_max": loss_cfg.comfort_weight_max,
            "comfort_weight_zone_boost": loss_cfg.comfort_weight_zone_boost,
            "comfort_weight_normalize_batch": loss_cfg.comfort_weight_normalize_batch,
        },
    }
    provenance = {
        "dataset_id": split_manifest["dataset_id"],
        "dataset_manifest_sha256": split_manifest["dataset_manifest_sha256"],
        "split_manifest_sha256": split_manifest["split_manifest_sha256"],
        "recovery_dataset_manifest_sha256": recovery_manifest_sha,
        "warm_start_checkpoint_sha256": warm_start_sha,
        "feature_contract_sha256": feature_contract_sha256(),
        "model_config_sha256": model_cfg.config_sha256(),
        "training_config_sha256": _canonical_sha256(training_hparams_snapshot),
        "seed": seed,
        "git_commit": _git_commit_short(),
        "torch_version": torch.__version__,
    }

    if provenance["feature_contract_sha256"] != split_manifest["feature_contract_sha256"]:
        raise RuntimeError(
            f"Feature contract mismatch: code={provenance['feature_contract_sha256']} vs "
            f"dataset={split_manifest['feature_contract_sha256']}"
        )

    model = DeepSetsBCV1(model_cfg)
    if (not resume) and warm_start_path is not None:
        ws_ckpt = torch.load(warm_start_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ws_ckpt["model_state_dict"])
        if not quiet:
            print(f"[WARM START] Loaded model weights from {warm_start_path} (sha={warm_start_sha[:12]})")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=min_lr
    )

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history_records: list[dict[str, Any]] = []

    if resume:
        if not last_ckpt_path.is_file():
            raise TrainingResumeError(f"Missing checkpoint file for resume: {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        saved_prov = ckpt.get("provenance", {})
        for key in (
            "dataset_manifest_sha256",
            "split_manifest_sha256",
            "feature_contract_sha256",
            "model_config_sha256",
            "training_config_sha256",
            "seed",
        ):
            if saved_prov.get(key) != provenance.get(key):
                raise TrainingResumeError(
                    f"Resume provenance mismatch on {key!r}: "
                    f"saved={saved_prov.get(key)!r} != current={provenance.get(key)!r}"
                )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        _restore_rng_state(ckpt["rng_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt["best_val_loss"])
        best_epoch = int(ckpt["best_epoch"])
        epochs_without_improvement = int(ckpt["epochs_without_improvement"])
        if history_jsonl_path.is_file():
            for line in history_jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    history_records.append(json.loads(line))
        if not quiet:
            print(
                f"[RESUME] run_id={run_id} from epoch={start_epoch - 1} "
                f"(global_step={global_step}, best_val={best_val_loss:.6f} @ ep {best_epoch})"
            )

    expert_train_loader = BCDataLoader(
        dataset_dir,
        episode_ids=primary["train_episode_ids"],
        batch_size=batch_size,
        collate="padded",
        shuffle=True,
        episode_window_size=window_size,
        seed=seed,
        verify_sha256=False,  # verified once when building split_manifest
    )
    train_loader: BCDataLoader | MixedBCDataLoader
    if recovery_loader is not None:
        train_loader = MixedBCDataLoader(
            expert_train_loader,
            recovery_loader,
            recovery_sampling_ratio=recovery_ratio,
            seed=seed,
        )
    else:
        train_loader = expert_train_loader
    val_loader = BCDataLoader(
        dataset_dir,
        episode_ids=primary["val_episode_ids"],
        batch_size=batch_size,
        collate="padded",
        shuffle=False,
        episode_window_size=window_size,
        seed=seed,
        verify_sha256=False,
    )

    run_start_wall = time.perf_counter()
    peak_ram_mb = 0.0
    stopped_early = False
    best_val_metrics: dict[str, Any] | None = None
    best_val_losses: dict[str, float] | None = None

    # If resuming and best_epoch already exists in history, seed best_val_metrics
    for rec in history_records:
        if rec.get("epoch") == best_epoch:
            best_val_metrics = rec.get("val_metrics")
            best_val_losses = rec.get("val_losses")

    for epoch in range(start_epoch, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        lr_epoch = float(optimizer.param_groups[0]["lr"])

        train_loss_sums: dict[str, float] = {
            "total_loss": 0.0,
            "plant_discrete_loss": 0.0,
            "ahu_discrete_loss": 0.0,
            "plant_continuous_loss": 0.0,
            "ahu_continuous_loss": 0.0,
            "zone_continuous_loss": 0.0,
        }
        train_samples = 0
        max_grad_norm_seen = 0.0
        grad_norm_sum = 0.0
        num_batches = 0
        head_grad_norms: dict[str, float] | None = None

        for batch in train_loader.iter_batches(epoch=epoch - 1):
            if head_grad_norms is None:
                head_grad_norms = measure_head_gradient_norms(model, batch, loss_cfg)
            inputs_t, targets_t = _batch_to_torch(batch)
            optimizer.zero_grad(set_to_none=True)

            preds_t = model(
                obs_global=inputs_t["obs_global"],
                obs_plant=inputs_t["obs_plant"],
                obs_ahu=inputs_t["obs_ahu"],
                obs_zone=inputs_t["obs_zone"],
                zone_to_ahu=inputs_t["zone_to_ahu"],
                ahu_mask=inputs_t["ahu_mask"],
                zone_mask=inputs_t["zone_mask"],
            )
            _assert_finite_dict(preds_t, "train_preds")
            losses_t = compute_bc_loss_torch(preds_t, inputs_t, targets_t, loss_cfg)
            _assert_finite_dict(losses_t, "train_losses")

            losses_t["total_loss"].backward()
            for p_name, param in model.named_parameters():
                if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
                    raise FloatingPointError(f"Non-finite gradient in parameter {p_name!r}.")

            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm))
            if not np.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite grad_norm={grad_norm}.")
            optimizer.step()

            bs = batch.batch_size
            train_samples += bs
            global_step += 1
            num_batches += 1
            grad_norm_sum += grad_norm
            max_grad_norm_seen = max(max_grad_norm_seen, grad_norm)
            for k in train_loss_sums:
                train_loss_sums[k] += float(losses_t[k].item()) * bs

        scheduler.step()
        train_losses = {k: round(v / max(train_samples, 1), 6) for k, v in train_loss_sums.items()}

        val_losses, val_metrics = evaluate_epoch(
            model,
            val_loader,
            loss_cfg,
            epoch=0,
            discrete_threshold=model_cfg.discrete_threshold,
        )

        ep_sec = time.perf_counter() - ep_t0
        mem = get_memory_stats_mb()
        ep_peak = float(mem.get("peak_ram_mb") or mem.get("rss_mb") or 0.0)
        peak_ram_mb = max(peak_ram_mb, ep_peak)

        composite_val_score = compute_composite_bc_v2_metric(val_metrics)
        current_sel_metric = (
            composite_val_score
            if selection_metric_name == "composite_bc_v2"
            else float(val_losses["total_loss"])
        )
        is_best = current_sel_metric < best_val_loss
        if is_best:
            best_val_loss = float(current_sel_metric)
            best_epoch = epoch
            epochs_without_improvement = 0
            best_val_losses = val_losses
            best_val_metrics = val_metrics
        else:
            epochs_without_improvement += 1

        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": lr_epoch,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "composite_val_score": composite_val_score,
            "selection_metric_name": selection_metric_name,
            "selection_metric_value": round(current_sel_metric, 6),
            "head_grad_norms": head_grad_norms,
            "val_metrics": val_metrics,
            "grad_norm_mean": round(grad_norm_sum / max(num_batches, 1), 6),
            "grad_norm_max": round(max_grad_norm_seen, 6),
            "is_best": is_best,
            "best_val_loss": round(best_val_loss, 6),
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "epoch_seconds": round(ep_sec, 3),
            "rss_mb": mem.get("rss_mb"),
            "peak_ram_mb": mem.get("peak_ram_mb"),
            "system_avail_ram_mb": mem.get("system_avail_ram_mb"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        history_records.append(epoch_record)

        # Save atomic checkpoints BEFORE early-stopping break so resume is always exact
        ckpt_payload: dict[str, Any] = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": _capture_rng_state(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
            "model_config": model_cfg.to_dict(),
            "loss_config": training_hparams_snapshot["loss_config"],
            "training_config": training_hparams_snapshot,
            "provenance": provenance,
        }
        _atomic_torch_save(last_ckpt_path, ckpt_payload)
        if is_best:
            _atomic_torch_save(best_ckpt_path, ckpt_payload)

        # Append metrics line
        run_dir.mkdir(parents=True, exist_ok=True)
        with history_jsonl_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(epoch_record) + "\n")

        will_stop = (epochs_without_improvement >= patience) or (epoch == max_epochs)
        if epochs_without_improvement >= patience and epoch < max_epochs:
            stopped_early = True

        train_state = {
            "run_id": run_id,
            "status": "completed" if will_stop else "in_progress",
            "last_completed_epoch": epoch,
            "max_epochs": max_epochs,
            "global_step": global_step,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6),
            "epochs_without_improvement": epochs_without_improvement,
            "stopped_early": stopped_early,
            "provenance": provenance,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(state_json_path, train_state)

        if not quiet:
            p_m = val_metrics["discrete"]["plant"]
            a_m = val_metrics["discrete"]["ahu"]
            z_d = val_metrics["continuous_heads"]["zone_damper"]["active_mae"]
            z_r = val_metrics["continuous_heads"]["zone_reheat"]["active_mae"]
            g_rat = (head_grad_norms or {}).get("continuous_to_discrete_ratio", 0.0)
            star = " *" if is_best else ""
            print(
                f"[EP {epoch:02d}/{max_epochs:02d}] lr={lr_epoch:.2e} | "
                f"train={train_losses['total_loss']:.4f} val={val_losses['total_loss']:.4f} "
                f"comp={composite_val_score:.4f}{star} | "
                f"plant_ba={p_m['balanced_accuracy']:.3f} f1={p_m['f1']:.3f} | "
                f"ahu_ba={a_m['balanced_accuracy']:.3f} f1={a_m['f1']:.3f} | "
                f"z_damp={z_d:.3f} z_reh={z_r:.3f} g_c/d={g_rat:.2f} | "
                f"wall={ep_sec:.1f}s ram={ep_peak:.0f}MB",
                flush=True,
            )

        gc.collect()
        if stopped_early:
            if not quiet:
                print(
                    f"[EARLY STOP] No validation improvement for {patience} epochs "
                    f"(best={best_val_loss:.6f} @ epoch {best_epoch})."
                )
            break

    total_wall = time.perf_counter() - run_start_wall
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "model_id": str(config.get("model_id", "ml_bc_v1")),
        "parameter_count": model.parameter_count(),
        "parameter_breakdown": model.parameter_breakdown(),
        "provenance": provenance,
        "training_config": training_hparams_snapshot,
        "primary_split": {
            "train_buildings": primary["train_buildings"],
            "val_buildings": primary["val_buildings"],
            "train_episodes": primary["train_episodes"],
            "val_episodes": primary["val_episodes"],
            "train_transitions": primary["train_transitions"],
            "val_transitions": primary["val_transitions"],
        },
        "dataset_mixing": {
            "expert_sample_count": expert_train_loader.total_transitions,
            "recovery_sample_count": recovery_loader.total_transitions if recovery_loader is not None else 0,
            "recovery_sampling_ratio": recovery_ratio if recovery_loader is not None else 0.0,
        },
        "selection_metric_internal": selection_metric_name,
        "epochs_completed": len(history_records),
        "max_epochs": max_epochs,
        "stopped_early": stopped_early,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "best_val_losses": best_val_losses,
        "best_val_metrics": best_val_metrics,
        "total_wall_seconds": round(total_wall, 3),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "checkpoints": {
            "last_pt": str(last_ckpt_path.relative_to(REPO_ROOT))
            if last_ckpt_path.is_relative_to(REPO_ROOT)
            else str(last_ckpt_path),
            "last_pt_sha256": _sha256_file(last_ckpt_path),
            "last_pt_bytes": last_ckpt_path.stat().st_size,
            "best_val_pt": str(best_ckpt_path.relative_to(REPO_ROOT))
            if best_ckpt_path.is_relative_to(REPO_ROOT)
            else str(best_ckpt_path),
            "best_val_pt_sha256": _sha256_file(best_ckpt_path),
            "best_val_pt_bytes": best_ckpt_path.stat().st_size,
        },
        "epoch_curves": [
            {
                "epoch": r["epoch"],
                "lr": r["learning_rate"],
                "train_total_loss": r["train_losses"]["total_loss"],
                "val_total_loss": r["val_losses"]["total_loss"],
                "composite_val_score": r.get("composite_val_score"),
                "head_grad_norms": r.get("head_grad_norms"),
                "val_losses": r["val_losses"],
                "plant_bal_acc": r["val_metrics"]["discrete"]["plant"]["balanced_accuracy"],
                "plant_f1": r["val_metrics"]["discrete"]["plant"]["f1"],
                "ahu_bal_acc": r["val_metrics"]["discrete"]["ahu"]["balanced_accuracy"],
                "ahu_f1": r["val_metrics"]["discrete"]["ahu"]["f1"],
                "zone_damper_active_mae": r["val_metrics"]["continuous_heads"]["zone_damper"]["active_mae"],
                "zone_reheat_active_mae": r["val_metrics"]["continuous_heads"]["zone_reheat"]["active_mae"],
                "invalid_action_rate": r["val_metrics"]["invalid_action_rate"],
                "epoch_seconds": r["epoch_seconds"],
                "peak_ram_mb": r["peak_ram_mb"],
            }
            for r in history_records
        ],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(summary_json_path, summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train DeepSets Behavior Cloning V1 (PyTorch CPU).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-verify-sha256", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    summary = train_bc_model(
        cfg,
        run_id=args.run_id,
        output_root=args.output_root,
        dataset_dir_override=args.dataset_dir,
        max_epochs_override=args.max_epochs,
        batch_size_override=args.batch_size,
        resume=args.resume,
        verify_sha256=not args.no_verify_sha256,
        quiet=args.quiet,
    )
    if not args.quiet:
        print(
            f"[DONE] run_id={summary['run_id']} | epochs={summary['epochs_completed']} | "
            f"best_epoch={summary['best_epoch']} best_val={summary['best_val_loss']:.6f} | "
            f"wall={summary['total_wall_seconds']:.1f}s peak_ram={summary['peak_ram_mb']:.1f}MB"
        )


if __name__ == "__main__":
    main()
