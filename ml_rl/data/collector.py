"""Reproducible, leak-proof, RAM-safe offline dataset collector for ML/RL."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import timedelta
import gc
import json
from pathlib import Path
import time
import traceback
from typing import Any

import numpy as np
import yaml

from ml_rl import (
    DEFAULT_FROZEN_BASELINES_PATH,
    DEFAULT_SPLITS_PATH,
    REPO_ROOT,
)
from ml_rl.data.schema import (
    ALLOWED_TEACHERS,
    DATASET_KIND_EXPERT,
    DATASET_KIND_EXPLORATORY,
    DISALLOWED_LEGACY_TEACHERS,
    TRAJECTORY_SCHEMA_VERSION,
    EpisodeTrajectory,
    validate_episode_trajectory,
)
from ml_rl.data.storage import (
    DatasetManifestStore,
    DatasetStorageError,
    save_episode_npz,
)
from ml_rl.envs.action_codec import StructuredAction
from ml_rl.envs.representation import (
    D_AHU,
    D_GLOBAL,
    D_PLANT,
    D_ZONE,
    feature_contract_sha256,
)
from ml_rl.envs.wrapper import SmartBuildingMLRLEnv
from ml_rl.eval.benchmark import instantiate_policy, resolve_policy_metadata
from ml_rl.eval.splits import (
    LeakageError,
    _load_building_descriptor,
    _load_weather_window,
    get_split_scenarios,
    inspect_config_dir_provenance,
    load_splits_manifest,
    materialize_scenario,
    splits_manifest_sha256,
    verify_no_data_leakage,
)
from ml_rl.experiments.logger import (
    canonical_config_sha256,
    compute_simulator_fingerprint,
    get_memory_stats_mb,
)

DEFAULT_COLLECTION_CONFIG_PATH = REPO_ROOT / "ml_rl" / "configs" / "collection_defaults.yaml"


class CollectionError(RuntimeError):
    """Raised on teacher violation, data leakage, multi-worker attempt, or RAM guard failure."""


@dataclass(frozen=True)
class ExplorationConfig:
    """Controlled, bounded, temporally correlated exploration config for Offline RL data.

    Disabled by default (``enabled=False``) for expert Behavior Cloning datasets.
    """

    enabled: bool = False
    ou_theta: float = 0.25
    max_action_delta: float = 0.35
    discrete_flip_prob: float = 0.0
    ahu_temp_std: float = 0.0
    ahu_pressure_std: float = 0.0
    ahu_recirc_std: float = 0.0
    plant_water_std: float = 0.0
    plant_dp_std: float = 0.0
    zone_damper_std: float = 0.0
    zone_reheat_std: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 < self.ou_theta <= 1.0):
            raise CollectionError(f"ou_theta must be in (0, 1], got {self.ou_theta}")
        if self.max_action_delta <= 0.0:
            raise CollectionError(f"max_action_delta must be > 0, got {self.max_action_delta}")
        if not (0.0 <= self.discrete_flip_prob <= 0.1):
            raise CollectionError(
                f"discrete_flip_prob must be in [0.0, 0.1] to avoid uncontrolled HVAC cycling, "
                f"got {self.discrete_flip_prob}"
            )
        for name in (
            "ahu_temp_std",
            "ahu_pressure_std",
            "ahu_recirc_std",
            "plant_water_std",
            "plant_dp_std",
            "zone_damper_std",
            "zone_reheat_std",
        ):
            val = getattr(self, name)
            if val < 0.0 or val > 0.5:
                raise CollectionError(
                    f"{name} must be in [0.0, 0.5] for controlled HVAC exploration, got {val}"
                )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def dataset_kind(self) -> str:
        return DATASET_KIND_EXPLORATORY if self.enabled else DATASET_KIND_EXPERT


class ActionExplorer:
    """Applies temporally correlated, slew-rate limited perturbations to teacher actions.

    Never mutates the input ``teacher_action`` so expert and executed actions stay cleanly separated.
    """

    def __init__(self, config: ExplorationConfig, *, seed: int) -> None:
        self.config = config
        self._rng = np.random.default_rng(int(seed))
        self._ahu_noise: np.ndarray | None = None
        self._plant_noise: np.ndarray | None = None
        self._zone_noise: np.ndarray | None = None
        self._prev_executed: StructuredAction | None = None

    def reset(self) -> None:
        self._ahu_noise = None
        self._plant_noise = None
        self._zone_noise = None
        self._prev_executed = None

    def _step_ou(self, state: np.ndarray | None, std: np.ndarray) -> np.ndarray:
        theta = self.config.ou_theta
        if state is None:
            state = np.zeros_like(std, dtype=np.float32)
        eps = self._rng.normal(0.0, 1.0, size=std.shape).astype(np.float32)
        next_state = (1.0 - theta) * state + np.sqrt(max(2.0 * theta - theta * theta, 1e-6)) * std * eps
        return next_state.astype(np.float32)

    def _slew_limit(self, target: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
        if prev is None:
            return np.clip(target, -1.0, 1.0).astype(np.float32)
        delta = np.clip(
            target - prev,
            -self.config.max_action_delta,
            self.config.max_action_delta,
        )
        return np.clip(prev + delta, -1.0, 1.0).astype(np.float32)

    def perturb(self, teacher_action: StructuredAction) -> StructuredAction:
        if not self.config.enabled:
            return teacher_action

        K = teacher_action.ahu_continuous.shape[0]
        V = teacher_action.zone_continuous.shape[0]

        ahu_std = np.broadcast_to(
            np.array(
                [self.config.ahu_temp_std, self.config.ahu_pressure_std, self.config.ahu_recirc_std],
                dtype=np.float32,
            ),
            (K, 3),
        )
        plant_std = np.array(
            [self.config.plant_water_std, self.config.plant_dp_std], dtype=np.float32
        )
        zone_std = np.broadcast_to(
            np.array([self.config.zone_damper_std, self.config.zone_reheat_std], dtype=np.float32),
            (V, 2),
        )

        self._ahu_noise = self._step_ou(self._ahu_noise, ahu_std)
        self._plant_noise = self._step_ou(self._plant_noise, plant_std)
        self._zone_noise = self._step_ou(self._zone_noise, zone_std)

        prev = self._prev_executed
        ahu_cont = self._slew_limit(
            teacher_action.ahu_continuous + self._ahu_noise,
            prev.ahu_continuous if prev is not None else None,
        )
        plant_cont = self._slew_limit(
            teacher_action.plant_continuous + self._plant_noise,
            prev.plant_continuous if prev is not None else None,
        )
        zone_cont = self._slew_limit(
            teacher_action.zone_continuous + self._zone_noise,
            prev.zone_continuous if prev is not None else None,
        )

        ahu_disc = teacher_action.ahu_discrete.copy()
        plant_disc = int(teacher_action.plant_discrete)
        if self.config.discrete_flip_prob > 0.0:
            flip_ahu = self._rng.random(K) < self.config.discrete_flip_prob
            ahu_disc = np.where(flip_ahu, 1 - ahu_disc, ahu_disc).astype(np.int32)
            if self._rng.random() < self.config.discrete_flip_prob:
                plant_disc = 1 - plant_disc

        executed = StructuredAction(
            ahu_discrete=ahu_disc,
            plant_discrete=plant_disc,
            ahu_continuous=ahu_cont,
            plant_continuous=plant_cont,
            zone_continuous=zone_cont,
        )
        self._prev_executed = executed
        return executed


def resolve_verified_teacher(
    policy_id: str,
    *,
    frozen_baselines_path: Path = DEFAULT_FROZEN_BASELINES_PATH,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify teacher policy is an allowed pure-physics frozen baseline with intact SHA-256."""
    if policy_id in DISALLOWED_LEGACY_TEACHERS:
        raise CollectionError(
            f"Teacher {policy_id!r} is explicitly disallowed for leak-free ML/RL dataset collection "
            "because legacy v_8/v_10 OAT weights were fitted on weather strips overlapping OOD splits. "
            f"Use one of {sorted(ALLOWED_TEACHERS)}."
        )
    if policy_id not in ALLOWED_TEACHERS:
        raise CollectionError(
            f"Teacher {policy_id!r} is not in ALLOWED_TEACHERS={sorted(ALLOWED_TEACHERS)}."
        )

    frozen = json.loads(Path(frozen_baselines_path).read_text(encoding="utf-8"))
    frozen_entry = frozen.get("baselines", {}).get(policy_id)
    if frozen_entry is None:
        raise CollectionError(f"Teacher {policy_id!r} not found in {frozen_baselines_path}.")

    live_meta = resolve_policy_metadata(policy_id, repo_root=repo_root)
    if live_meta["source_sha256"] != frozen_entry["source_sha256"]:
        raise CollectionError(
            f"Frozen teacher {policy_id!r} source SHA-256 mismatch: "
            f"live={live_meta['source_sha256']} != frozen={frozen_entry['source_sha256']}"
        )
    expected_cfg_sha = canonical_config_sha256(frozen_entry.get("default_config", {}))
    if live_meta["policy_config_sha256"] != expected_cfg_sha:
        raise CollectionError(
            f"Frozen teacher {policy_id!r} default config mismatch: "
            f"live={live_meta['policy_config']} != frozen={frozen_entry.get('default_config')}"
        )
    return live_meta


def assert_allowed_training_scenario(
    building: str,
    weather: str,
    *,
    config_dir: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Enforce strict training-only provenance on building identity, seed, geometry, and weather window.

    Rejects any scenario from fast_dev, validation_set, dev_ood, or strict_final_ood,
    any unregistered building/seed, and any weather window overlapping holdout splits.
    """
    verify_no_data_leakage(splits_path=splits_path, repo_root=repo_root)
    data = load_splits_manifest(splits_path, repo_root=repo_root)
    splits = data["splits"]
    duration_days = int(data.get("episode_duration_days", 30))
    buffer_days = int(data.get("weather_buffer_days", 1))
    proc_train_lo, proc_train_hi = data["reserved_seed_blocks"]["procedural_training_range"]

    # 1. Explicit forbidden splits check
    for bad_split in ("fast_dev", "validation_set", "dev_ood", "strict_final_ood"):
        for sc in splits[bad_split]["scenarios"]:
            if sc["building"] == building and sc["weather"] == weather:
                raise LeakageError(
                    f"Refusing to collect training data from forbidden split {bad_split!r}: "
                    f"{building}/{weather}"
                )

    forbidden_buildings = set()
    for bad_split in ("fast_dev", "validation_set", "dev_ood", "strict_final_ood"):
        forbidden_buildings.update(sc["building"] for sc in splits[bad_split]["scenarios"])
    if building in forbidden_buildings:
        raise LeakageError(
            f"Building {building!r} belongs to a validation/OOD split and is forbidden for training collection."
        )

    # 2. Must be either an explicit training_set scenario or a registered procedural training building
    train_pairs = {(sc["building"], sc["weather"]) for sc in splits["training_set"]["scenarios"]}
    proc_specs = data.get("procedural_buildings", {})
    proc_train_specs = data.get("procedural_training_buildings", {})

    if (building, weather) in train_pairs:
        desc = _load_building_descriptor(building, proc_specs, repo_root=repo_root)
        building_seed = int(desc["seed"])
        split_label = "training_set"
    elif building in proc_train_specs:
        spec = proc_train_specs[building]
        building_seed = int(spec["seed"])
        if not (proc_train_lo <= building_seed <= proc_train_hi):
            raise LeakageError(
                f"Procedural training building {building!r} seed {building_seed} outside "
                f"reserved range [{proc_train_lo}, {proc_train_hi}]."
            )
        split_label = "procedural_training"
    else:
        raise LeakageError(
            f"Scenario {building}/{weather} is neither in training_set nor registered in "
            "procedural_training_buildings; refusing ad-hoc training collection."
        )

    # 3. Verify weather window does NOT overlap any holdout split (±buffer_days)
    csv_rel, q0, q1 = _load_weather_window(
        weather, duration_days=duration_days, buffer_days=0, repo_root=repo_root
    )
    q_station = Path(csv_rel).stem.lower()
    for holdout_split in ("validation_set", "dev_ood", "strict_final_ood"):
        for sc in splits[holdout_split]["scenarios"]:
            h_csv, h0, h1 = _load_weather_window(
                sc["weather"],
                duration_days=duration_days,
                buffer_days=buffer_days,
                repo_root=repo_root,
            )
            if Path(h_csv).stem.lower() == q_station and (q0 <= h1 and h0 <= q1):
                raise LeakageError(
                    f"Weather {weather!r} overlaps holdout split {holdout_split}:{sc['weather']}."
                )

    # 4. Content-level verification on materialized config_dir (catches aliases / renamed folders)
    if config_dir is not None:
        prov = inspect_config_dir_provenance(config_dir)
        if prov["building_seed"] is not None and prov["building_seed"] != building_seed:
            raise LeakageError(
                f"config_dir {config_dir} seed {prov['building_seed']} disagrees with "
                f"expected training building seed {building_seed}."
            )
        if prov["weather_station"] is not None and prov["weather_station"] != q_station:
            raise LeakageError(
                f"config_dir {config_dir} weather station {prov['weather_station']!r} "
                f"disagrees with declared weather {weather!r} ({q_station!r})."
            )
        if prov["start_dt"] is not None and prov["start_dt"] != q0:
            raise LeakageError(
                f"config_dir {config_dir} start_timestamp {prov['start_dt']} disagrees with "
                f"declared weather {weather!r} ({q0})."
            )
        if prov["weather_station"] is not None and prov["start_dt"] is not None:
            c0 = prov["start_dt"]
            c1 = c0 + timedelta(days=int(prov["num_days"] or duration_days))
            for holdout_split in ("validation_set", "dev_ood", "strict_final_ood"):
                for sc in splits[holdout_split]["scenarios"]:
                    h_csv, h0, h1 = _load_weather_window(
                        sc["weather"],
                        duration_days=duration_days,
                        buffer_days=buffer_days,
                        repo_root=repo_root,
                    )
                    if Path(h_csv).stem.lower() == prov["weather_station"] and (
                        c0 <= h1 and h0 <= c1
                    ):
                        raise LeakageError(
                            f"config_dir {config_dir} weather window overlaps holdout {holdout_split}:{sc['weather']}."
                        )

    return {
        "split": split_label,
        "building": building,
        "weather": weather,
        "building_seed": building_seed,
        "weather_station": q_station,
    }


def estimate_required_ram_mb(
    building: str,
    *,
    ram_safety_cfg: dict[str, Any] | None = None,
    override_min_ram_mb: float | None = None,
) -> float:
    """Return building-size-aware minimum available RAM threshold (MiB)."""
    if override_min_ram_mb is not None:
        return float(override_min_ram_mb)
    cfg = ram_safety_cfg or {}
    default_mb = float(cfg.get("default_min_avail_ram_mb", 700.0))
    large_mb = float(cfg.get("large_min_avail_ram_mb", 1100.0))
    xlarge_mb = float(cfg.get("xlarge_min_avail_ram_mb", 2100.0))

    # Known shipped building sizes (verified in Task 0.3)
    if building in {"building_train_2", "building_train_5"}:
        return large_mb
    if building.startswith("building_ood_"):
        return xlarge_mb
    return default_mb


def collect_single_episode(
    *,
    building: str,
    weather: str,
    teacher_policy_id: str,
    steps: int,
    occupancy_seed: int = 17321,
    random_seed: int = 42,
    exploration: ExplorationConfig | None = None,
    scenarios_dir: Path | None = None,
    generated_scenarios_dir: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> tuple[EpisodeTrajectory, dict[str, Any]]:
    """Roll out one deterministic (or controlled-exploration) episode via SmartBuildingMLRLEnv."""
    exp_cfg = exploration or ExplorationConfig(enabled=False)
    resolve_verified_teacher(teacher_policy_id, repo_root=repo_root)
    config_dir = materialize_scenario(
        building,
        weather,
        scenarios_dir=scenarios_dir,
        generated_scenarios_dir=generated_scenarios_dir,
        splits_path=splits_path,
        repo_root=repo_root,
    )
    scen_info = assert_allowed_training_scenario(
        building, weather, config_dir=config_dir, splits_path=splits_path, repo_root=repo_root
    )

    wall_t0 = time.perf_counter()
    explorer = ActionExplorer(exp_cfg, seed=random_seed + occupancy_seed)
    explorer.reset()

    with SmartBuildingMLRLEnv(
        building=building,
        weather=weather,
        config_dir=config_dir,
        max_steps=steps,
        occupancy_seed=occupancy_seed,
        random_seed=random_seed,
        splits_path=splits_path,
    ) as env:
        assert env.building_meta_data is not None and env.action_spec is not None
        assert env.action_codec is not None

        teacher = instantiate_policy(teacher_policy_id, env.building_meta_data, env.action_spec)
        obs0, info0 = env.reset(occupancy_seed=occupancy_seed, random_seed=random_seed)

        K = env.action_codec.num_ahus
        V = env.action_codec.num_zones
        T = int(steps)

        g_buf = np.empty((T + 1, D_GLOBAL), dtype=np.float32)
        p_buf = np.empty((T + 1, D_PLANT), dtype=np.float32)
        a_buf = np.empty((T + 1, K, D_AHU), dtype=np.float32)
        z_buf = np.empty((T + 1, V, D_ZONE), dtype=np.float32)

        ahu_disc_buf = np.empty((T, K), dtype=np.int32)
        plant_disc_buf = np.empty((T,), dtype=np.int32)
        ahu_cont_buf = np.empty((T, K, 3), dtype=np.float32)
        plant_cont_buf = np.empty((T, 2), dtype=np.float32)
        zone_cont_buf = np.empty((T, V, 2), dtype=np.float32)

        t_ahu_disc = np.empty((T, K), dtype=np.int32) if exp_cfg.enabled else None
        t_plant_disc = np.empty((T,), dtype=np.int32) if exp_cfg.enabled else None
        t_ahu_cont = np.empty((T, K, 3), dtype=np.float32) if exp_cfg.enabled else None
        t_plant_cont = np.empty((T, 2), dtype=np.float32) if exp_cfg.enabled else None
        t_zone_cont = np.empty((T, V, 2), dtype=np.float32) if exp_cfg.enabled else None

        rew_buf = np.empty((T,), dtype=np.float32)
        c_buf = np.empty((T,), dtype=np.float32)
        e_buf = np.empty((T,), dtype=np.float32)
        g_cost_buf = np.empty((T,), dtype=np.float32)
        term_buf = np.empty((T,), dtype=np.bool_)
        trunc_buf = np.empty((T,), dtype=np.bool_)
        ts_buf = np.arange(T, dtype=np.int32)

        g_buf[0] = obs0.global_features
        p_buf[0] = obs0.plant_features
        a_buf[0] = obs0.ahu_features
        z_buf[0] = obs0.zone_features

        zone_to_ahu = obs0.zone_to_ahu.copy()
        zone_edge_index = obs0.zone_edge_index.copy()
        zone_edge_weight = obs0.zone_edge_weight.copy()
        ahu_ids = obs0.ahu_ids
        zone_ids = obs0.zone_ids

        raw_obs = info0["raw_obs"]
        heating_steps = cooling_steps = 0
        for t in range(T):
            raw_teacher_act = teacher.get_action(raw_obs)
            teacher_struct = env.action_codec.encode(raw_teacher_act)
            if exp_cfg.enabled:
                exec_struct = explorer.perturb(teacher_struct)
                assert (
                    t_ahu_disc is not None
                    and t_plant_disc is not None
                    and t_ahu_cont is not None
                    and t_plant_cont is not None
                    and t_zone_cont is not None
                )
                t_ahu_disc[t] = teacher_struct.ahu_discrete
                t_plant_disc[t] = teacher_struct.plant_discrete
                t_ahu_cont[t] = teacher_struct.ahu_continuous
                t_plant_cont[t] = teacher_struct.plant_continuous
                t_zone_cont[t] = teacher_struct.zone_continuous
            else:
                exec_struct = teacher_struct

            next_obs, reward, terminated, truncated, step_info = env.step(exec_struct)
            applied: StructuredAction = step_info["structured_action"]

            ahu_disc_buf[t] = applied.ahu_discrete
            plant_disc_buf[t] = applied.plant_discrete
            ahu_cont_buf[t] = applied.ahu_continuous
            plant_cont_buf[t] = applied.plant_continuous
            zone_cont_buf[t] = applied.zone_continuous

            rd = step_info["reward_decomposition"]
            equipment = step_info["equipment_energy_audit"]
            heating_steps += equipment["heating_w"] > 0.0
            cooling_steps += equipment["cooling_w"] > 0.0
            rew_buf[t] = np.float32(reward)
            c_buf[t] = np.float32(rd["comfort_loss"])
            e_buf[t] = np.float32(rd["energy_cost"])
            g_cost_buf[t] = np.float32(rd["carbon_cost"])
            term_buf[t] = bool(terminated)
            trunc_buf[t] = bool(truncated)

            g_buf[t + 1] = next_obs.global_features
            p_buf[t + 1] = next_obs.plant_features
            a_buf[t + 1] = next_obs.ahu_features
            z_buf[t + 1] = next_obs.zone_features
            raw_obs = step_info["raw_obs"]

            if (terminated or truncated) and (t + 1) < T:
                raise CollectionError(
                    f"Episode {building}/{weather} ended unexpectedly early at {t + 1}/{T} steps."
                )

        mem = get_memory_stats_mb()
        del teacher

    runtime_s = time.perf_counter() - wall_t0
    gc.collect()

    traj = EpisodeTrajectory(
        global_features=g_buf,
        plant_features=p_buf,
        ahu_features=a_buf,
        zone_features=z_buf,
        zone_to_ahu=zone_to_ahu,
        zone_edge_index=zone_edge_index,
        zone_edge_weight=zone_edge_weight,
        ahu_ids=ahu_ids,
        zone_ids=zone_ids,
        ahu_discrete=ahu_disc_buf,
        plant_discrete=plant_disc_buf,
        ahu_continuous=ahu_cont_buf,
        plant_continuous=plant_cont_buf,
        zone_continuous=zone_cont_buf,
        reward=rew_buf,
        comfort_loss=c_buf,
        energy_cost=e_buf,
        carbon_cost=g_cost_buf,
        terminated=term_buf,
        truncated=trunc_buf,
        timestep=ts_buf,
        is_exploratory=exp_cfg.enabled,
        teacher_ahu_discrete=t_ahu_disc,
        teacher_plant_discrete=t_plant_disc,
        teacher_ahu_continuous=t_ahu_cont,
        teacher_plant_continuous=t_plant_cont,
        teacher_zone_continuous=t_zone_cont,
    )
    validate_episode_trajectory(traj)

    ep_meta = {
        "split": scen_info["split"],
        "building_seed": scen_info["building_seed"],
        "num_ahus": K,
        "num_zones": V,
        "runtime_seconds": round(runtime_s, 3),
        "peak_ram_mb": mem["peak_ram_mb"],
        "mean_reward": float(np.mean(rew_buf)),
        "mean_benchmark_score": float(-np.mean(rew_buf)),
        "equipment_energy_audit": {
            "heating_steps": heating_steps,
            "mechanical_cooling_steps": cooling_steps,
            "mechanical_cooling_audited_steps": T,
        },
    }
    return traj, ep_meta


def make_episode_id(
    *,
    building: str,
    weather: str,
    teacher_policy_id: str,
    occupancy_seed: int,
    random_seed: int,
    dataset_kind: str,
) -> str:
    return f"{building}__{weather}__{teacher_policy_id}__{dataset_kind}__occ{occupancy_seed}__r{random_seed}"


def collect_dataset(
    *,
    dataset_id: str,
    episodes_plan: list[dict[str, Any]],
    output_dir: Path,
    episode_steps: int,
    occupancy_seed: int = 17321,
    random_seed: int = 42,
    workers: int = 1,
    exploration: ExplorationConfig | None = None,
    resume: bool = False,
    min_available_ram_mb: float | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    scenarios_dir: Path | None = None,
    generated_scenarios_dir: Path | None = None,
    episode_runner_fn=collect_single_episode,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Collect a reproducible, leak-checked, RAM-safe, resumable offline dataset."""
    if workers != 1:
        raise CollectionError(
            f"Multi-worker collection (workers={workers}) is disabled on this host due to RAM limits. "
            "Use workers=1."
        )
    if not episodes_plan:
        raise CollectionError("episodes_plan must be non-empty.")

    exp_cfg = exploration or ExplorationConfig(enabled=False)
    defaults = yaml.safe_load(DEFAULT_COLLECTION_CONFIG_PATH.read_text(encoding="utf-8"))
    ram_safety_cfg = defaults.get("execution", {}).get("ram_safety", {})

    # Pre-validate ALL teachers and ALL scenarios for data leakage BEFORE creating anything on disk.
    unique_teachers = sorted({str(ep["teacher"]) for ep in episodes_plan})
    teacher_meta = {
        tid: resolve_verified_teacher(tid, repo_root=repo_root) for tid in unique_teachers
    }

    expected_episodes: list[dict[str, Any]] = []
    seen_eids: set[str] = set()
    for ep in episodes_plan:
        b = str(ep["building"])
        w = str(ep["weather"])
        tid = str(ep["teacher"])
        occ_s = int(ep.get("occupancy_seed", occupancy_seed))
        rnd_s = int(ep.get("random_seed", random_seed))
        scen_info = assert_allowed_training_scenario(
            b, w, splits_path=splits_path, repo_root=repo_root
        )
        eid = make_episode_id(
            building=b,
            weather=w,
            teacher_policy_id=tid,
            occupancy_seed=occ_s,
            random_seed=rnd_s,
            dataset_kind=exp_cfg.dataset_kind,
        )
        if eid in seen_eids:
            raise CollectionError(f"Duplicate episode specification in plan: {eid}")
        seen_eids.add(eid)
        expected_episodes.append(
            {
                "episode_id": eid,
                "split": scen_info["split"],
                "building": b,
                "weather": w,
                "building_seed": scen_info["building_seed"],
                "teacher_policy_id": tid,
                "occupancy_seed": occ_s,
                "random_seed": rnd_s,
                "climate": ep.get("climate"),
            }
        )

    splits_sha = splits_manifest_sha256(splits_path)
    sim_fp = compute_simulator_fingerprint(repo_root=repo_root)
    contract_sha = feature_contract_sha256()
    collection_cfg = {
        "workers": workers,
        "storage_format": "npz_compressed",
        "allow_pickle": False,
        "splits_path": str(splits_path),
        "min_available_ram_mb": min_available_ram_mb,
    }

    store = DatasetManifestStore(
        dataset_id=dataset_id,
        output_dir=output_dir,
        dataset_kind=exp_cfg.dataset_kind,
        split_name="training_set",
        splits_manifest_sha256=splits_sha,
        episode_steps=episode_steps,
        random_seed=random_seed,
        occupancy_seed=occupancy_seed,
        expected_episodes=expected_episodes,
        teachers=teacher_meta,
        collection_configuration=collection_cfg,
        exploration_configuration=exp_cfg.to_dict(),
        resume=resume,
        simulator_fingerprint=sim_fp,
        contract_sha256=contract_sha,
    )

    interrupted = False
    had_failure = False

    for ep in expected_episodes:
        eid = ep["episode_id"]
        b = ep["building"]
        w = ep["weather"]
        tid = ep["teacher_policy_id"]
        tinfo = teacher_meta[tid]

        existing = store.load_verified_completed_record(eid)
        if existing is not None:
            # Recover a committed record if interruption preceded the manifest update.
            if store.manifest["episodes"].get(eid) != existing:
                store.record_episode(existing)
            print(f"[SKIP/RESUME] {eid} (sha={existing['trajectory_sha256'][:12]})", flush=True)
            continue

        req_ram = estimate_required_ram_mb(
            b, ram_safety_cfg=ram_safety_cfg, override_min_ram_mb=min_available_ram_mb
        )
        mem_now = get_memory_stats_mb()
        avail_mb = mem_now.get("system_avail_ram_mb")
        if avail_mb is not None and avail_mb < req_ram:
            print(
                f"[SAFE STOP] Available RAM {avail_mb:.1f} MB < required {req_ram:.1f} MB "
                f"before {eid}. Preserving completed episodes and stopping safely.",
                flush=True,
            )
            interrupted = True
            break

        try:
            traj, ep_meta = episode_runner_fn(
                building=b,
                weather=w,
                teacher_policy_id=tid,
                steps=episode_steps,
                occupancy_seed=ep["occupancy_seed"],
                random_seed=ep["random_seed"],
                exploration=exp_cfg,
                scenarios_dir=scenarios_dir,
                generated_scenarios_dir=generated_scenarios_dir,
                splits_path=splits_path,
                repo_root=repo_root,
            )
            npz_path = store.episode_npz_path(eid)
            traj_sha, size_bytes = save_episode_npz(npz_path, traj, contract_sha256=contract_sha)

            record = {
                "schema_version": TRAJECTORY_SCHEMA_VERSION,
                "dataset_id": dataset_id,
                "dataset_kind": exp_cfg.dataset_kind,
                "episode_id": eid,
                "split": ep_meta["split"],
                "building": b,
                "weather": w,
                "climate": ep.get("climate"),
                "building_seed": ep_meta["building_seed"],
                "occupancy_seed": ep["occupancy_seed"],
                "random_seed": ep["random_seed"],
                "episode_steps": int(traj.num_transitions),
                "num_ahus": int(ep_meta["num_ahus"]),
                "num_zones": int(ep_meta["num_zones"]),
                "teacher_policy_id": tid,
                "teacher_source_sha256": tinfo["source_sha256"],
                "teacher_configuration": tinfo["policy_config"],
                "teacher_configuration_sha256": tinfo["policy_config_sha256"],
                "git_commit": store.git_commit,
                "simulator_fingerprint": sim_fp,
                "splits_manifest_sha256": splits_sha,
                "feature_contract_sha256": contract_sha,
                "collection_configuration": collection_cfg,
                "exploration_configuration": exp_cfg.to_dict(),
                "trajectory_sha256": traj_sha,
                "artifact_relpath": npz_path.relative_to(output_dir).as_posix(),
                "runtime_seconds": ep_meta["runtime_seconds"],
                "peak_ram_mb": ep_meta["peak_ram_mb"],
                "artifact_size_bytes": size_bytes,
                "mean_benchmark_score": ep_meta.get("mean_benchmark_score"),
                "status": "completed",
            }
            if "equipment_energy_audit" in ep_meta:
                record["equipment_energy_audit"] = ep_meta["equipment_energy_audit"]
            store.record_episode(record)
            print(
                f"[COLLECTED] {eid} | T={traj.num_transitions} K={ep_meta['num_ahus']} "
                f"V={ep_meta['num_zones']} | size={size_bytes / 1024:.1f}KB "
                f"wall={ep_meta['runtime_seconds']:.1f}s peak={ep_meta['peak_ram_mb']}MB "
                f"score={ep_meta.get('mean_benchmark_score', float('nan')):.6f}",
                flush=True,
            )
            del traj
            gc.collect()
        except KeyboardInterrupt:
            print(f"[INTERRUPTED] Preserving completed episodes before {eid}.", flush=True)
            interrupted = True
            break
        except Exception as exc:
            had_failure = True
            mem_err = get_memory_stats_mb()
            store.record_episode(
                {
                    "schema_version": TRAJECTORY_SCHEMA_VERSION,
                    "dataset_id": dataset_id,
                    "dataset_kind": exp_cfg.dataset_kind,
                    "episode_id": eid,
                    "split": ep["split"],
                    "building": b,
                    "weather": w,
                    "climate": ep.get("climate"),
                    "building_seed": ep["building_seed"],
                    "occupancy_seed": ep["occupancy_seed"],
                    "random_seed": ep["random_seed"],
                    "episode_steps": 0,
                    "num_ahus": 0,
                    "num_zones": 0,
                    "teacher_policy_id": tid,
                    "teacher_source_sha256": tinfo["source_sha256"],
                    "teacher_configuration": tinfo["policy_config"],
                    "teacher_configuration_sha256": tinfo["policy_config_sha256"],
                    "git_commit": store.git_commit,
                    "simulator_fingerprint": sim_fp,
                    "splits_manifest_sha256": splits_sha,
                    "feature_contract_sha256": contract_sha,
                    "collection_configuration": collection_cfg,
                    "exploration_configuration": exp_cfg.to_dict(),
                    "trajectory_sha256": "",
                    "artifact_relpath": "",
                    "runtime_seconds": 0.0,
                    "peak_ram_mb": mem_err["peak_ram_mb"],
                    "artifact_size_bytes": 0,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[FAILED] {eid}: {exc}", flush=True)
            gc.collect()

    final_status = "interrupted" if interrupted else ("failed" if had_failure else "completed")
    return store.finalize(status=final_status)


def official_expert_plan(
    *, splits_path: Path = DEFAULT_SPLITS_PATH, repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the official preset and derive its complete scenario plan from the split."""
    defaults = yaml.safe_load(DEFAULT_COLLECTION_CONFIG_PATH.read_text(encoding="utf-8"))
    spec = defaults["expert_7d_preset"]
    rows = get_split_scenarios(spec["split"], splits_path=splits_path, repo_root=repo_root)
    pairs = {(row["building"], row["weather"]) for row in rows}
    if len(rows) != spec["expected_episodes"] or len(pairs) != len(rows):
        raise CollectionError("Official 7-day preset requires 20 unique training scenarios.")
    return spec, [{**row, "teacher": spec["teacher"]} for row in rows]


def main(argv: list[str] | None = None) -> int:
    defaults = yaml.safe_load(DEFAULT_COLLECTION_CONFIG_PATH.read_text(encoding="utf-8"))
    execution = defaults["execution"]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["pilot", "expert_7d"], default="pilot")
    parser.add_argument("--dataset-id")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--occupancy-seed", type=int)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--min-avail-ram-mb", type=float, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.preset == "expert_7d":
        spec, plan = official_expert_plan()
    else:
        spec = {**execution, **defaults["pilot_preset"]}
        plan = spec["scenarios"]
    for arg_name, config_key in (
        ("dataset_id", "dataset_id"), ("steps", "episode_steps"),
        ("occupancy_seed", "occupancy_seed"), ("random_seed", "random_seed"),
        ("workers", "workers"),
    ):
        value = getattr(args, arg_name)
        if value is None:
            setattr(args, arg_name, spec[config_key])
        elif args.preset == "expert_7d" and value != spec[config_key]:
            parser.error(f"expert_7d requires --{arg_name.replace('_', '-')}={spec[config_key]}")
    if args.preset == "expert_7d" and args.min_avail_ram_mb is not None:
        parser.error("expert_7d uses the configured building-size RAM guards.")
    if args.preset != "expert_7d" and args.dataset_id == defaults["expert_7d_preset"]["dataset_id"]:
        parser.error("train_bc_v9_7d requires --preset expert_7d.")

    out_dir = args.output_dir or (
        REPO_ROOT / defaults["execution"]["datasets_root"] / args.dataset_id
    )
    manifest = collect_dataset(
        dataset_id=args.dataset_id,
        episodes_plan=plan,
        output_dir=out_dir,
        episode_steps=args.steps,
        occupancy_seed=args.occupancy_seed,
        random_seed=args.random_seed,
        workers=args.workers,
        exploration=ExplorationConfig(enabled=False),
        resume=args.resume,
        min_available_ram_mb=args.min_avail_ram_mb,
    )
    print(
        f"\nDataset manifest saved -> {out_dir / 'manifest.json'} | "
        f"status={manifest['status']} ({manifest['completed_episodes']}/{manifest['expected_episode_count']})",
        flush=True,
    )
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
