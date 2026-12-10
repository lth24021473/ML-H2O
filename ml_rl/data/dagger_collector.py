"""Controlled DAgger Recovery Data Collector (Task 3.1B).

Strict scientific & competition governance:
- ONLY allows training-subset buildings: ``building_train_1``, ``building_train_2``, ``building_train_5``.
- Explicitly REJECTS ``building_train_4`` (held-out internal_val), ``building_train_7/8``
  (fast_dev / validation_set), ``dev_ood``, and ``strict_final_ood``.
- Uses unmodified frozen ``v_9`` wrapped in ``V9ExpertTeacherAdapter`` so V9's stateful
  action-history (``prev_ahu_on``, ``last_water_sp_cmd``, ``prev_zone_f_act``, ``hist_km1``)
  stays physically synchronized with ``executed_action_t``.
- Records ``executed_action_t`` in main trajectory action fields (matching ``obs_{t+1}``'s
  ``prev_action``) and ``expert_action_t`` in ``teacher_*`` fields (used as BC targets by
  ``BCDataLoader(use_teacher_action=True)``).
- Zero-pickle compressed NPZ, atomic write, SHA-256, dynamic RAM guard, ``workers=1``, ``--resume``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from ml_rl import DEFAULT_FROZEN_BASELINES_PATH, DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.data.collector import (
    assert_allowed_training_scenario,
    estimate_required_ram_mb,
    resolve_verified_teacher,
)
from ml_rl.data.schema import (
    DATASET_KIND_EXPLORATORY,
    TRAJECTORY_SCHEMA_VERSION,
    EpisodeTrajectory,
    validate_episode_trajectory,
)
from ml_rl.data.storage import DatasetManifestStore, save_episode_npz
from ml_rl.data.v9_teacher import V9ExpertTeacherAdapter
from ml_rl.envs.representation import (
    GLOBAL_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
    feature_contract_sha256,
)
from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.eval.splits import LeakageError, get_split_scenarios, splits_manifest_sha256
from ml_rl.experiments.logger import compute_simulator_fingerprint, get_git_commit, get_memory_stats_mb
from submissions.registry import compute_sha256

DEFAULT_OCCUPANCY_SEED = 17321
DEFAULT_RANDOM_SEED = 42

ALLOWED_DAGGER_TRAIN_BUILDINGS = frozenset(
    {"building_train_1", "building_train_2", "building_train_5"}
)
FORBIDDEN_DAGGER_BUILDINGS = frozenset(
    {"building_train_4", "building_train_7", "building_train_8"}
)


@dataclass(frozen=True)
class DAggerRolloutConfig:
    """Controlled learner/expert mixture & safe causal intervention parameters (data collection only)."""

    beta_expert: float = 0.0  # probability of executing expert action instead of learner
    mixture_seed: int = 2026
    intervention_temp_margin_k: float | None = None  # occupied/comfort-mode trigger margin in raw Kelvin
    preheat_intervention_margin_k: float | None = None  # preheating (comfort_mode_soon) trigger below 21C comfort target
    boiler_min_preheat_temp_k: float | None = None  # min boiler water temp (K) during cold preheat/occ when expert wants boiler ON
    boiler_cold_oat_k: float = 285.15  # 12 C cold/cool threshold for boiler preheat guard
    intervention_release_margin_k: float | None = None  # hysteresis release threshold (< trigger)
    intervention_min_steps: int = 1  # minimum consecutive expert recovery steps once triggered
    intervention_max_steps: int = 24  # cap burst duration so expert cannot hijack an episode
    preheat_comfort_target_k: float = 294.15  # 21 C reference target for preheating readiness check

    def __post_init__(self) -> None:
        if not (0.0 <= self.beta_expert <= 1.0):
            raise ValueError(f"beta_expert must be in [0, 1], got {self.beta_expert}")
        if self.intervention_temp_margin_k is not None and self.intervention_temp_margin_k <= 0.0:
            raise ValueError("intervention_temp_margin_k must be positive when set.")
        if self.preheat_intervention_margin_k is not None and self.preheat_intervention_margin_k <= 0.0:
            raise ValueError("preheat_intervention_margin_k must be positive when set.")
        if self.boiler_min_preheat_temp_k is not None and self.boiler_min_preheat_temp_k < 273.15:
            raise ValueError("boiler_min_preheat_temp_k must be in Kelvin (>= 273.15 K).")
        if self.intervention_release_margin_k is not None:
            if self.intervention_release_margin_k < 0.0:
                raise ValueError("intervention_release_margin_k must be non-negative.")
            if (
                self.intervention_temp_margin_k is not None
                and self.intervention_release_margin_k >= self.intervention_temp_margin_k
            ):
                raise ValueError(
                    "intervention_release_margin_k must be strictly less than intervention_temp_margin_k."
                )
        if self.intervention_min_steps < 1:
            raise ValueError("intervention_min_steps must be >= 1.")
        if self.intervention_max_steps < self.intervention_min_steps:
            raise ValueError("intervention_max_steps must be >= intervention_min_steps.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_raw_thermal_state(raw_obs: np.ndarray, extractor: Any) -> dict[str, Any]:
    """Compute exact unclipped Kelvin thermal margins & boiler water temp from raw_obs + metadata.

    Strictly causal: reads only current observation indices mapped by ``building_meta_data`` and
    denormalizes using ``observation_normalization_metadata`` without feature clipping.
    """
    obs = np.asarray(raw_obs, dtype=np.float64)
    z_temp_k = obs[extractor._z_temp_idx] * extractor._z_temp_s + extractor._z_temp_m
    z_hsp_k = obs[extractor._z_hsp_idx] * extractor._z_hsp_s + extractor._z_hsp_m
    z_csp_k = obs[extractor._z_csp_idx] * extractor._z_csp_s + extractor._z_csp_m
    cold_dev_k = np.maximum(0.0, z_hsp_k - z_temp_k)
    hot_dev_k = np.maximum(0.0, z_temp_k - z_csp_k)
    hws_temp_k = float(obs[extractor._idx_hws_temp]) * extractor._dn_hws_temp[1] + extractor._dn_hws_temp[0]
    oat_k = float(np.mean(obs[extractor._ahu_oat_idx] * extractor._ahu_oat_s + extractor._ahu_oat_m))
    return {
        "zone_temps_k": z_temp_k,
        "zone_heat_sp_k": z_hsp_k,
        "zone_cool_sp_k": z_csp_k,
        "cold_dev_k": cold_dev_k,
        "hot_dev_k": hot_dev_k,
        "max_cold_k": float(np.max(cold_dev_k)) if cold_dev_k.size else 0.0,
        "mean_cold_k": float(np.mean(cold_dev_k)) if cold_dev_k.size else 0.0,
        "max_hot_k": float(np.max(hot_dev_k)) if hot_dev_k.size else 0.0,
        "mean_hot_k": float(np.mean(hot_dev_k)) if hot_dev_k.size else 0.0,
        "min_zone_temp_k": float(np.min(z_temp_k)) if z_temp_k.size else 294.15,
        "hws_temp_k": hws_temp_k,
        "oat_k": oat_k,
    }


class SafeInterventionController:
    """Causal multi-step hysteresis safety intervention for DAgger data collection ONLY.

    Never used inside any ML submission policy. Prevents runaway pre-occupancy / boiler tank
    collapse during learner rollouts while keeping expert intervention bounded so the learner
    still visits genuine recovery states.
    """

    def __init__(self, cfg: DAggerRolloutConfig) -> None:
        self.cfg = cfg
        self._active: bool = False
        self._burst_steps: int = 0
        self._cooldown_steps: int = 0
        self.burst_durations: list[int] = []
        self.trigger_counts: dict[str, int] = {"occupied": 0, "preheat": 0, "boiler": 0}

    def reset(self) -> None:
        if self._active and self._burst_steps > 0:
            self.burst_durations.append(self._burst_steps)
        self._active = False
        self._burst_steps = 0
        self._cooldown_steps = 0

    def decide(
        self,
        *,
        occ_now: bool,
        cm_now: bool,
        cm_soon: bool,
        raw_max_cold_k: float,
        raw_max_hot_k: float,
        min_zone_temp_k: float,
        hws_temp_k: float,
        oat_k: float,
        expert_plant_on: int,
    ) -> tuple[bool, str | None]:
        """Return (should_intervene, trigger_reason_or_hold)."""
        cfg = self.cfg
        preheat_active = bool(cm_soon and not cm_now and not occ_now)
        active_window = bool(occ_now or cm_now)
        raw_max_dev = max(float(raw_max_cold_k), float(raw_max_hot_k))
        preheat_cold_gap = max(0.0, float(cfg.preheat_comfort_target_k) - float(min_zone_temp_k))

        occ_trigger = (
            cfg.intervention_temp_margin_k is not None
            and active_window
            and raw_max_dev >= cfg.intervention_temp_margin_k
        )
        preheat_trigger = (
            cfg.preheat_intervention_margin_k is not None
            and preheat_active
            and preheat_cold_gap >= cfg.preheat_intervention_margin_k
        )
        boiler_trigger = (
            cfg.boiler_min_preheat_temp_k is not None
            and (active_window or preheat_active)
            and float(oat_k) < float(cfg.boiler_cold_oat_k)
            and int(expert_plant_on) == 1
            and float(hws_temp_k) < float(cfg.boiler_min_preheat_temp_k)
        )

        # Hysteresis release check if currently inside an intervention burst
        if self._active:
            if self._burst_steps >= cfg.intervention_max_steps:
                self.burst_durations.append(self._burst_steps)
                self._active = False
                self._burst_steps = 0
                self._cooldown_steps = 4  # return control briefly to learner before any re-trigger
                return False, None

            release_k = (
                cfg.intervention_release_margin_k
                if cfg.intervention_release_margin_k is not None
                else (
                    0.5 * cfg.intervention_temp_margin_k
                    if cfg.intervention_temp_margin_k is not None
                    else 1.5
                )
            )
            recovered_thermal = (
                (not active_window or raw_max_dev <= release_k)
                and (not preheat_active or preheat_cold_gap <= release_k)
            )
            recovered_boiler = (
                cfg.boiler_min_preheat_temp_k is None
                or not (active_window or preheat_active)
                or int(expert_plant_on) == 0
                or float(hws_temp_k) >= float(cfg.boiler_min_preheat_temp_k) + 3.0
            )
            if self._burst_steps >= cfg.intervention_min_steps and recovered_thermal and recovered_boiler:
                self.burst_durations.append(self._burst_steps)
                self._active = False
                self._burst_steps = 0
                return False, None
            self._burst_steps += 1
            return True, "hold"

        if self._cooldown_steps > 0:
            self._cooldown_steps -= 1
            return False, None

        reason: str | None = None
        if occ_trigger:
            reason = "occupied"
        elif boiler_trigger:
            reason = "boiler"
        elif preheat_trigger:
            reason = "preheat"

        if reason is not None:
            self.trigger_counts[reason] += 1
            if cfg.intervention_min_steps > 1 or cfg.intervention_release_margin_k is not None:
                self._active = True
                self._burst_steps = 1
            else:
                self.burst_durations.append(1)
            return True, reason

        return False, None


def assert_allowed_dagger_building(building: str) -> None:
    """Reject internal_val (b4), fast_dev/validation (b7/b8), and any non-train building."""
    if building in FORBIDDEN_DAGGER_BUILDINGS or building not in ALLOWED_DAGGER_TRAIN_BUILDINGS:
        raise LeakageError(
            f"Building {building!r} is forbidden for DAgger training collection. "
            f"Allowed strictly: {sorted(ALLOWED_DAGGER_TRAIN_BUILDINGS)} "
            f"(building_train_4 is locked as internal_val; b7/b8/OOD are evaluation sets)."
        )


def load_standalone_policy_class(submission_path: Path) -> tuple[Any, str]:
    """Load a standalone TransferPolicy class and return (cls, canonical_lf_sha256)."""
    path = Path(submission_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Learner submission not found: {path}")
    sha = compute_sha256(path, normalize_eol=True)
    mod_name = f"dagger_learner_{sha[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load learner module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "TransferPolicy"):
        raise RuntimeError(f"Learner module {path} missing TransferPolicy class.")
    return mod.TransferPolicy, sha


def run_dagger_episode(
    *,
    building: str,
    weather: str,
    climate: str,
    learner_cls: Any,
    steps: int,
    occupancy_seed: int = DEFAULT_OCCUPANCY_SEED,
    random_seed: int = DEFAULT_RANDOM_SEED,
    dagger_cfg: DAggerRolloutConfig = DAggerRolloutConfig(),
    repo_root: Path = REPO_ROOT,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    frozen_baselines_path: Path = DEFAULT_FROZEN_BASELINES_PATH,
) -> tuple[EpisodeTrajectory, dict[str, Any]]:
    """Run one DAgger episode: learner visits states, synchronized frozen V9 labels every state."""
    assert_allowed_dagger_building(building)
    assert_allowed_training_scenario(
        building=building, weather=weather, splits_path=splits_path, repo_root=repo_root
    )

    t0 = time.perf_counter()
    rng = np.random.default_rng(
        int(dagger_cfg.mixture_seed)
        + int(hashlib.sha256(f"{building}/{weather}".encode("utf-8")).hexdigest()[:8], 16) % 100_000
    )

    idx_occ = GLOBAL_FEATURE_NAMES.index("occupants_per_zone")
    idx_cm = GLOBAL_FEATURE_NAMES.index("comfort_mode_now")
    idx_cms = GLOBAL_FEATURE_NAMES.index("comfort_mode_soon")

    with SmartBuildingMLRLEnv(
        building=building,
        weather=weather,
        max_steps=steps,
        occupancy_seed=occupancy_seed,
        random_seed=random_seed,
        splits_path=splits_path,
        allow_strict_final_ood=False,
    ) as env:
        codec = env.action_codec
        extractor = env.obs_extractor
        K = codec.num_ahus
        V = codec.num_zones

        learner = learner_cls(env.building_meta_data, env.action_spec)
        teacher = V9ExpertTeacherAdapter(
            env.building_meta_data,
            env.action_spec,
            repo_root=repo_root,
            frozen_baselines_path=frozen_baselines_path,
        )
        intervention_ctrl = SafeInterventionController(dagger_cfg)

        s_obs, info0 = env.reset(occupancy_seed=occupancy_seed, random_seed=random_seed)
        if hasattr(learner, "reset"):
            learner.reset()
        raw_obs = info0["raw_obs"]

        g_list = [s_obs.global_features.copy()]
        p_list = [s_obs.plant_features.copy()]
        a_list = [s_obs.ahu_features.copy()]
        z_list = [s_obs.zone_features.copy()]

        exec_a_disc = np.empty((steps, K), dtype=np.int32)
        exec_p_disc = np.empty((steps,), dtype=np.int32)
        exec_a_cont = np.empty((steps, K, 3), dtype=np.float32)
        exec_p_cont = np.empty((steps, 2), dtype=np.float32)
        exec_z_cont = np.empty((steps, V, 2), dtype=np.float32)

        exp_a_disc = np.empty((steps, K), dtype=np.int32)
        exp_p_disc = np.empty((steps,), dtype=np.int32)
        exp_a_cont = np.empty((steps, K, 3), dtype=np.float32)
        exp_p_cont = np.empty((steps, 2), dtype=np.float32)
        exp_z_cont = np.empty((steps, V, 2), dtype=np.float32)

        rewards = np.empty((steps,), dtype=np.float32)
        c_losses = np.empty((steps,), dtype=np.float32)
        e_costs = np.empty((steps,), dtype=np.float32)
        g_costs = np.empty((steps,), dtype=np.float32)
        terminated = np.empty((steps,), dtype=np.bool_)
        truncated = np.empty((steps,), dtype=np.bool_)
        timesteps = np.arange(steps, dtype=np.int32)

        # Telemetry counters (using unclipped raw Kelvin thermal margins)
        learner_exec_steps = 0
        expert_mix_steps = 0
        intervention_steps = 0
        occ_steps = 0
        cm_steps = 0
        preheat_steps = 0
        occ_comfort_viol_steps = 0
        recovery_cold_gt_1k_steps = 0
        recovery_cold_gt_2k_steps = 0
        recovery_cold_gt_3k_steps = 0
        recovery_cold_gt_5k_steps = 0
        recovery_hot_gt_1k_steps = 0
        recovery_hot_gt_3k_steps = 0
        preheat_recovery_cold_gt_1k_steps = 0
        max_cold_undershoot_k = 0.0
        max_hot_overshoot_k = 0.0
        raw_max_occ_cold_k = 0.0
        raw_max_occ_hot_k = 0.0
        raw_max_preheat_cold_gap_k = 0.0
        boiler_occ_c: list[float] = []
        boiler_preheat_c: list[float] = []
        disagree_p_disc = 0
        disagree_a_disc = 0
        disagree_z_damper_sum = 0.0
        disagree_z_reheat_sum = 0.0
        disagree_ahu_sat_sum = 0.0
        disagree_plant_w_sum = 0.0

        for t in range(steps):
            occ_now = float(s_obs.global_features[idx_occ]) > 1e-6
            cm_now = float(s_obs.global_features[idx_cm]) > 0.5
            cm_soon = float(s_obs.global_features[idx_cms]) > 0.5
            preheat_now = bool(cm_soon and not cm_now and not occ_now)

            raw_th = compute_raw_thermal_state(raw_obs, extractor)
            cold_u = raw_th["max_cold_k"]
            hot_o = raw_th["max_hot_k"]
            hws_c = raw_th["hws_temp_k"] - 273.15
            max_cold_undershoot_k = max(max_cold_undershoot_k, cold_u)
            max_hot_overshoot_k = max(max_hot_overshoot_k, hot_o)

            if occ_now:
                occ_steps += 1
                boiler_occ_c.append(hws_c)
                raw_max_occ_cold_k = max(raw_max_occ_cold_k, cold_u)
                raw_max_occ_hot_k = max(raw_max_occ_hot_k, hot_o)
                if cold_u > 1.0:
                    recovery_cold_gt_1k_steps += 1
                if cold_u > 2.0:
                    recovery_cold_gt_2k_steps += 1
                if cold_u > 3.0:
                    recovery_cold_gt_3k_steps += 1
                if cold_u > 5.0:
                    recovery_cold_gt_5k_steps += 1
                if hot_o > 1.0:
                    recovery_hot_gt_1k_steps += 1
                if hot_o > 3.0:
                    recovery_hot_gt_3k_steps += 1
            if cm_now:
                cm_steps += 1
            if preheat_now:
                preheat_steps += 1
                boiler_preheat_c.append(hws_c)
                preheat_gap = max(0.0, dagger_cfg.preheat_comfort_target_k - raw_th["min_zone_temp_k"])
                raw_max_preheat_cold_gap_k = max(raw_max_preheat_cold_gap_k, preheat_gap)
                if preheat_gap > 1.0:
                    preheat_recovery_cold_gt_1k_steps += 1

            # 1. Query learner & synchronized frozen V9 on EXACTLY the same learner-visited state obs_t
            learner_raw = learner.get_action(raw_obs)
            expert_raw = teacher.label_state(raw_obs)

            ls = codec.encode(learner_raw)
            es = codec.encode(expert_raw)

            # Record learner vs expert disagreement telemetry
            disagree_p_disc += int(ls.plant_discrete != es.plant_discrete)
            disagree_a_disc += int(np.sum(ls.ahu_discrete != es.ahu_discrete))
            disagree_z_damper_sum += float(np.mean(np.abs(ls.zone_continuous[:, 0] - es.zone_continuous[:, 0])))
            disagree_z_reheat_sum += float(np.mean(np.abs(ls.zone_continuous[:, 1] - es.zone_continuous[:, 1])))
            disagree_ahu_sat_sum += float(np.mean(np.abs(ls.ahu_continuous[:, 0] - es.ahu_continuous[:, 0])))
            disagree_plant_w_sum += abs(float(ls.plant_continuous[0] - es.plant_continuous[0]))

            # 2. Decide executed action (safe preheat/boiler/margin intervention, beta-mixture, or learner)
            intervene, _ = intervention_ctrl.decide(
                occ_now=occ_now,
                cm_now=cm_now,
                cm_soon=cm_soon,
                raw_max_cold_k=cold_u,
                raw_max_hot_k=hot_o,
                min_zone_temp_k=raw_th["min_zone_temp_k"],
                hws_temp_k=raw_th["hws_temp_k"],
                oat_k=raw_th["oat_k"],
                expert_plant_on=int(es.plant_discrete),
            )
            if intervene:
                executed_raw = expert_raw
                executed_s = es
                intervention_steps += 1
            elif dagger_cfg.beta_expert > 0.0 and float(rng.random()) < dagger_cfg.beta_expert:
                executed_raw = expert_raw
                executed_s = es
                expert_mix_steps += 1
            else:
                executed_raw = learner_raw
                executed_s = ls
                learner_exec_steps += 1

            # 3. Synchronize BOTH learner and V9 expert history to ACTUAL executed action
            if hasattr(learner, "_prev_executed_action"):
                learner._prev_executed_action = executed_raw
            teacher.sync_executed_action(raw_obs, executed_raw)

            # 4. Step simulator with executed_action_t
            s_next, rew, term, trunc, info = env.step(executed_raw)
            raw_obs = info["raw_obs"]
            s_obs = s_next

            # 5. Store transition (executed in main fields, expert V9 in teacher_* fields)
            exec_a_disc[t] = executed_s.ahu_discrete
            exec_p_disc[t] = executed_s.plant_discrete
            exec_a_cont[t] = executed_s.ahu_continuous
            exec_p_cont[t] = executed_s.plant_continuous
            exec_z_cont[t] = executed_s.zone_continuous

            exp_a_disc[t] = es.ahu_discrete
            exp_p_disc[t] = es.plant_discrete
            exp_a_cont[t] = es.ahu_continuous
            exp_p_cont[t] = es.plant_continuous
            exp_z_cont[t] = es.zone_continuous

            rewards[t] = np.float32(rew)
            decomp = info.get("reward_decomposition") or {}
            c_l = float(decomp.get("comfort_loss", 0.0))
            c_losses[t] = np.float32(c_l)
            e_costs[t] = np.float32(decomp.get("energy_cost", 0.0))
            g_costs[t] = np.float32(decomp.get("carbon_cost", 0.0))
            if occ_now and c_l > 1e-9:
                occ_comfort_viol_steps += 1
            terminated[t] = bool(term)
            truncated[t] = bool(trunc)

            g_list.append(s_next.global_features.copy())
            p_list.append(s_next.plant_features.copy())
            a_list.append(s_next.ahu_features.copy())
            z_list.append(s_next.zone_features.copy())

        intervention_ctrl.reset()
        mem = get_memory_stats_mb()
        traj = EpisodeTrajectory(
            global_features=np.stack(g_list, axis=0).astype(np.float32),
            plant_features=np.stack(p_list, axis=0).astype(np.float32),
            ahu_features=np.stack(a_list, axis=0).astype(np.float32),
            zone_features=np.stack(z_list, axis=0).astype(np.float32),
            zone_to_ahu=s_obs.zone_to_ahu.copy(),
            zone_edge_index=s_obs.zone_edge_index.copy(),
            zone_edge_weight=s_obs.zone_edge_weight.copy(),
            ahu_ids=tuple(codec.ahu_ids),
            zone_ids=tuple(codec.zone_ids),
            ahu_discrete=exec_a_disc,
            plant_discrete=exec_p_disc,
            ahu_continuous=exec_a_cont,
            plant_continuous=exec_p_cont,
            zone_continuous=exec_z_cont,
            reward=rewards,
            comfort_loss=c_losses,
            energy_cost=e_costs,
            carbon_cost=g_costs,
            terminated=terminated,
            truncated=truncated,
            timestep=timesteps,
            is_exploratory=True,
            teacher_ahu_discrete=exp_a_disc,
            teacher_plant_discrete=exp_p_disc,
            teacher_ahu_continuous=exp_a_cont,
            teacher_plant_continuous=exp_p_cont,
            teacher_zone_continuous=exp_z_cont,
        )
        validate_episode_trajectory(traj)
        building_seed = int(env.episode_metadata.get("building_seed") or 0)

    gc.collect()
    wall_s = time.perf_counter() - t0
    bursts = intervention_ctrl.burst_durations
    meta = {
        "split": "training_set",
        "climate": climate,
        "building_seed": building_seed,
        "num_ahus": K,
        "num_zones": V,
        "runtime_seconds": round(wall_s, 3),
        "peak_ram_mb": mem.get("peak_ram_mb"),
        "mean_benchmark_score": round(float(-np.mean(rewards)), 8),
        "mean_comfort_loss": round(float(np.mean(c_losses)), 8),
        "mean_energy_cost": round(float(np.mean(e_costs)), 8),
        "mean_carbon_cost": round(float(np.mean(g_costs)), 8),
        "dagger_telemetry": {
            "learner_executed_steps": learner_exec_steps,
            "learner_execution_rate": round(learner_exec_steps / max(steps, 1), 4),
            "expert_mixture_steps": expert_mix_steps,
            "expert_mixture_rate": round(expert_mix_steps / max(steps, 1), 4),
            "intervention_steps": intervention_steps,
            "intervention_rate": round(intervention_steps / max(steps, 1), 4),
            "intervention_burst_count": len(bursts),
            "intervention_mean_duration_steps": round(float(np.mean(bursts)), 2) if bursts else 0.0,
            "intervention_max_duration_steps": int(max(bursts)) if bursts else 0,
            "intervention_triggers": dict(intervention_ctrl.trigger_counts),
            "occupied_steps": occ_steps,
            "comfort_mode_steps": cm_steps,
            "preheat_steps": preheat_steps,
            "occ_comfort_violation_steps": occ_comfort_viol_steps,
            "occ_comfort_violation_rate": round(occ_comfort_viol_steps / max(occ_steps, 1), 4),
            "recovery_occ_cold_gt_1k_steps": recovery_cold_gt_1k_steps,
            "recovery_occ_cold_gt_2k_steps": recovery_cold_gt_2k_steps,
            "recovery_occ_cold_gt_3k_steps": recovery_cold_gt_3k_steps,
            "recovery_occ_cold_gt_5k_steps": recovery_cold_gt_5k_steps,
            "recovery_occ_hot_gt_1k_steps": recovery_hot_gt_1k_steps,
            "recovery_occ_hot_gt_3k_steps": recovery_hot_gt_3k_steps,
            "preheat_recovery_cold_gt_1k_steps": preheat_recovery_cold_gt_1k_steps,
            "max_cold_undershoot_k": round(max_cold_undershoot_k, 3),
            "max_hot_overshoot_k": round(max_hot_overshoot_k, 3),
            "raw_max_occ_cold_k": round(raw_max_occ_cold_k, 3),
            "raw_max_occ_hot_k": round(raw_max_occ_hot_k, 3),
            "raw_max_preheat_cold_gap_k": round(raw_max_preheat_cold_gap_k, 3),
            "boiler_temp_occ_min_c": round(float(np.min(boiler_occ_c)), 2) if boiler_occ_c else None,
            "boiler_temp_occ_p10_c": round(float(np.percentile(boiler_occ_c, 10)), 2) if boiler_occ_c else None,
            "boiler_temp_occ_median_c": round(float(np.median(boiler_occ_c)), 2) if boiler_occ_c else None,
            "boiler_temp_preheat_p10_c": round(float(np.percentile(boiler_preheat_c, 10)), 2) if boiler_preheat_c else None,
            "expert_plant_on_rate": round(float(np.mean(exp_p_disc)), 4),
            "expert_ahu_on_rate": round(float(np.mean(exp_a_disc)), 4),
            "executed_plant_on_rate": round(float(np.mean(exec_p_disc)), 4),
            "executed_ahu_on_rate": round(float(np.mean(exec_a_disc)), 4),
            "plant_disc_disagreement_rate": round(disagree_p_disc / steps, 4),
            "ahu_disc_disagreement_rate": round(disagree_a_disc / max(steps * K, 1), 4),
            "zone_damper_disagreement_mae": round(disagree_z_damper_sum / steps, 4),
            "zone_reheat_disagreement_mae": round(disagree_z_reheat_sum / steps, 4),
            "ahu_sat_disagreement_mae": round(disagree_ahu_sat_sum / steps, 4),
            "plant_w_disagreement_mae": round(disagree_plant_w_sum / steps, 4),
            "teacher_sync_exact_steps": teacher.exact_match_steps,
            "teacher_sync_divergent_steps": teacher.synced_divergent_steps,
        },
    }
    return traj, meta


def collect_dagger_dataset(
    *,
    dataset_id: str,
    scenarios: list[dict[str, Any]],
    learner_id: str,
    learner_submission_path: Path,
    output_dir: Path,
    episode_steps: int,
    dagger_cfg: DAggerRolloutConfig = DAggerRolloutConfig(),
    occupancy_seed: int = DEFAULT_OCCUPANCY_SEED,
    random_seed: int = DEFAULT_RANDOM_SEED,
    resume: bool = True,
    min_available_ram_mb: float | None = None,
    repo_root: Path = REPO_ROOT,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    frozen_baselines_path: Path = DEFAULT_FROZEN_BASELINES_PATH,
) -> dict[str, Any]:
    """Collect a reproducible, resumable DAgger recovery dataset strictly on train buildings."""
    for s in scenarios:
        assert_allowed_dagger_building(str(s["building"]))
        assert_allowed_training_scenario(
            building=str(s["building"]),
            weather=str(s["weather"]),
            splits_path=splits_path,
            repo_root=repo_root,
        )

    learner_cls, learner_sha = load_standalone_policy_class(learner_submission_path)
    teacher_prov = resolve_verified_teacher(
        "v_9", repo_root=repo_root, frozen_baselines_path=frozen_baselines_path
    )
    sim_fp = compute_simulator_fingerprint(repo_root=repo_root)
    splits_sha = splits_manifest_sha256(splits_path=splits_path)
    contract_sha = feature_contract_sha256()
    git_commit = get_git_commit(repo_root=repo_root)

    expected_episodes = [
        {
            "episode_id": f"{s['building']}__{s['weather']}__dagger_{learner_id}__v_9__occ{occupancy_seed}__r{random_seed}",
            "building": str(s["building"]),
            "weather": str(s["weather"]),
            "climate": str(s.get("climate", "unspecified")),
            "teacher_policy_id": "v_9",
        }
        for s in scenarios
    ]

    collection_cfg = {
        "collection_mode": "dagger_recovery",
        "episode_steps": int(episode_steps),
        "occupancy_seed": int(occupancy_seed),
        "random_seed": int(random_seed),
        "workers": 1,
        "learner_policy_id": learner_id,
        "learner_source_sha256": learner_sha,
        "teacher_policy_id": "v_9",
        "teacher_source_sha256": teacher_prov["source_sha256"],
        "dagger_rollout_config": dagger_cfg.to_dict(),
        "allowed_buildings": sorted(ALLOWED_DAGGER_TRAIN_BUILDINGS),
    }

    store = DatasetManifestStore(
        output_dir=Path(output_dir),
        dataset_id=dataset_id,
        dataset_kind=DATASET_KIND_EXPLORATORY,
        split_name="training_set",
        splits_manifest_sha256=splits_sha,
        episode_steps=int(episode_steps),
        random_seed=int(random_seed),
        occupancy_seed=int(occupancy_seed),
        expected_episodes=expected_episodes,
        teachers={"v_9": teacher_prov},
        collection_configuration=collection_cfg,
        exploration_configuration=dagger_cfg.to_dict(),
        resume=resume,
        git_commit=git_commit,
        simulator_fingerprint=sim_fp,
        contract_sha256=contract_sha,
    )

    stopped_for_ram = False
    for exp in expected_episodes:
        eid = exp["episode_id"]
        prev = store.load_verified_completed_record(eid)
        if prev is not None:
            print(f"[SKIP/RESUME] {eid} (sha={prev['trajectory_sha256'][:12]})", flush=True)
            continue

        mem = get_memory_stats_mb()
        req_ram = (
            float(min_available_ram_mb)
            if min_available_ram_mb is not None
            else estimate_required_ram_mb(exp["building"])
        )
        if mem["system_avail_ram_mb"] is not None and mem["system_avail_ram_mb"] < req_ram:
            print(
                f"[SAFE STOP] Available RAM {mem['system_avail_ram_mb']:.1f} MB < {req_ram:.1f} MB "
                f"before {eid}. Saving completed episodes and stopping cleanly.",
                flush=True,
            )
            stopped_for_ram = True
            break

        traj, meta = run_dagger_episode(
            building=exp["building"],
            weather=exp["weather"],
            climate=exp["climate"],
            learner_cls=learner_cls,
            steps=episode_steps,
            occupancy_seed=occupancy_seed,
            random_seed=random_seed,
            dagger_cfg=dagger_cfg,
            repo_root=repo_root,
            splits_path=splits_path,
            frozen_baselines_path=frozen_baselines_path,
        )
        art_rel = f"episodes/{eid}.npz"
        art_sha, art_bytes = save_episode_npz(
            Path(output_dir) / art_rel,
            traj,
            contract_sha256=contract_sha,
        )
        record = {
            "schema_version": TRAJECTORY_SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "dataset_kind": DATASET_KIND_EXPLORATORY,
            "episode_id": eid,
            "split": "training_set",
            "building": exp["building"],
            "weather": exp["weather"],
            "climate": exp["climate"],
            "building_seed": meta["building_seed"],
            "occupancy_seed": occupancy_seed,
            "random_seed": random_seed,
            "episode_steps": int(episode_steps),
            "num_ahus": meta["num_ahus"],
            "num_zones": meta["num_zones"],
            "teacher_policy_id": "v_9",
            "teacher_source_sha256": teacher_prov["source_sha256"],
            "teacher_configuration": teacher_prov["policy_config"],
            "teacher_configuration_sha256": teacher_prov["policy_config_sha256"],
            "learner_policy_id": learner_id,
            "learner_source_sha256": learner_sha,
            "git_commit": git_commit,
            "simulator_fingerprint": sim_fp,
            "splits_manifest_sha256": splits_sha,
            "feature_contract_sha256": contract_sha,
            "collection_configuration": collection_cfg,
            "exploration_configuration": dagger_cfg.to_dict(),
            "artifact_relpath": art_rel,
            "trajectory_sha256": art_sha,
            "artifact_size_bytes": art_bytes,
            "runtime_seconds": meta["runtime_seconds"],
            "peak_ram_mb": meta["peak_ram_mb"],
            "mean_benchmark_score": meta["mean_benchmark_score"],
            "mean_comfort_loss": meta["mean_comfort_loss"],
            "mean_energy_cost": meta["mean_energy_cost"],
            "mean_carbon_cost": meta["mean_carbon_cost"],
            "dagger_telemetry": meta["dagger_telemetry"],
            "status": "completed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        store.record_episode(record)
        dt = meta["dagger_telemetry"]
        print(
            f"[DAGGER] {eid} | T={episode_steps} K={meta['num_ahus']} V={meta['num_zones']} | "
            f"lrn={dt['learner_execution_rate']:.2f} mix={dt['expert_mixture_rate']:.2f} int={dt['intervention_rate']:.2f} | "
            f"occ_c={dt['raw_max_occ_cold_k']:.2f}K occ_h={dt['raw_max_occ_hot_k']:.2f}K bw_p10={dt['boiler_temp_occ_p10_c']}C | "
            f"zd_dis={dt['zone_damper_disagreement_mae']:.3f} wall={meta['runtime_seconds']:.1f}s ram={meta['peak_ram_mb']}MB",
            flush=True,
        )
        del traj
        gc.collect()

    return store.finalize(status="interrupted" if stopped_for_ram else "completed")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect controlled DAgger recovery data on training subset.")
    parser.add_argument("--dataset-id", type=str, required=True)
    parser.add_argument("--learner-id", type=str, required=True)
    parser.add_argument("--learner-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preset", choices=["pilot_4", "train_15", "cold_trans_10"], required=True)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--beta-expert", type=float, default=0.0)
    parser.add_argument("--mixture-seed", type=int, default=2026)
    parser.add_argument("--intervention-margin-k", type=float, default=None)
    parser.add_argument("--preheat-margin-k", type=float, default=None)
    parser.add_argument("--boiler-min-temp-c", type=float, default=None)
    parser.add_argument("--release-margin-k", type=float, default=None)
    parser.add_argument("--min-intervention-steps", type=int, default=1)
    parser.add_argument("--max-intervention-steps", type=int, default=24)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    all_train = [
        s for s in get_split_scenarios("training_set")
        if s["building"] in ALLOWED_DAGGER_TRAIN_BUILDINGS
    ]
    if args.preset == "pilot_4":
        # 4 representative train scenarios covering all 4 climates across b1, b2, b5
        wanted = {
            ("building_train_1", "fairbanks_1"),   # cold
            ("building_train_1", "phoenix_5"),     # hot_dry
            ("building_train_2", "singapore_1"),   # hot_humid
            ("building_train_5", "denver_3"),      # transitional
        }
        scenarios = [s for s in all_train if (s["building"], s["weather"]) in wanted]
    elif args.preset == "cold_trans_10":
        scenarios = [s for s in all_train if s["climate"] in {"cold", "transitional"}]
    else:
        scenarios = all_train

    cfg = DAggerRolloutConfig(
        beta_expert=args.beta_expert,
        mixture_seed=args.mixture_seed,
        intervention_temp_margin_k=args.intervention_margin_k,
        preheat_intervention_margin_k=args.preheat_margin_k,
        boiler_min_preheat_temp_k=(
            float(args.boiler_min_temp_c) + 273.15 if args.boiler_min_temp_c is not None else None
        ),
        intervention_release_margin_k=args.release_margin_k,
        intervention_min_steps=args.min_intervention_steps,
        intervention_max_steps=args.max_intervention_steps,
    )
    manifest = collect_dagger_dataset(
        dataset_id=args.dataset_id,
        scenarios=scenarios,
        learner_id=args.learner_id,
        learner_submission_path=args.learner_path,
        output_dir=args.output_dir,
        episode_steps=args.steps,
        dagger_cfg=cfg,
        resume=args.resume,
    )
    print(f"[DONE] dataset={manifest['dataset_id']} status={manifest['status']} episodes={len(manifest['episodes'])}/{len(scenarios)}")


if __name__ == "__main__":
    main()
