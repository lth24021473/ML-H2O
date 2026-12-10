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
    """Controlled learner/expert mixture & optional safety intervention parameters."""

    beta_expert: float = 0.0  # probability of executing expert action instead of learner (0.0 = pure learner rollout)
    mixture_seed: int = 2026
    intervention_temp_margin_k: float | None = None  # optional extreme recovery cap (e.g., 10.0 K); None = disabled

    def __post_init__(self) -> None:
        if not (0.0 <= self.beta_expert <= 1.0):
            raise ValueError(f"beta_expert must be in [0, 1], got {self.beta_expert}")
        if self.intervention_temp_margin_k is not None and self.intervention_temp_margin_k <= 0.0:
            raise ValueError("intervention_temp_margin_k must be positive when set.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    idx_zt = ZONE_FEATURE_NAMES.index("zone_temp_norm")
    idx_hsp = ZONE_FEATURE_NAMES.index("zone_heat_sp_norm")
    idx_csp = ZONE_FEATURE_NAMES.index("zone_cool_sp_norm")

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
        K = codec.num_ahus
        V = codec.num_zones

        learner = learner_cls(env.building_meta_data, env.action_spec)
        teacher = V9ExpertTeacherAdapter(
            env.building_meta_data,
            env.action_spec,
            repo_root=repo_root,
            frozen_baselines_path=frozen_baselines_path,
        )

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

        # Telemetry counters
        learner_exec_steps = 0
        expert_mix_steps = 0
        intervention_steps = 0
        occ_steps = 0
        cm_steps = 0
        occ_comfort_viol_steps = 0
        recovery_cold_gt_1k_steps = 0
        recovery_cold_gt_2k_steps = 0
        recovery_hot_gt_1k_steps = 0
        max_cold_undershoot_k = 0.0
        max_hot_overshoot_k = 0.0
        disagree_p_disc = 0
        disagree_a_disc = 0
        disagree_z_damper_sum = 0.0
        disagree_z_reheat_sum = 0.0
        disagree_ahu_sat_sum = 0.0
        disagree_plant_w_sum = 0.0

        for t in range(steps):
            occ_now = float(s_obs.global_features[idx_occ]) > 1e-6
            cm_now = float(s_obs.global_features[idx_cm]) > 0.5
            if occ_now:
                occ_steps += 1
            if cm_now:
                cm_steps += 1

            heat_margin_k = (s_obs.zone_features[:, idx_zt] - s_obs.zone_features[:, idx_hsp]) * 5.0
            cool_margin_k = (s_obs.zone_features[:, idx_zt] - s_obs.zone_features[:, idx_csp]) * 5.0
            cold_u = float(np.max(np.maximum(0.0, -heat_margin_k)))
            hot_o = float(np.max(np.maximum(0.0, cool_margin_k)))
            max_cold_undershoot_k = max(max_cold_undershoot_k, cold_u)
            max_hot_overshoot_k = max(max_hot_overshoot_k, hot_o)
            if occ_now:
                if cold_u > 1.0:
                    recovery_cold_gt_1k_steps += 1
                if cold_u > 2.0:
                    recovery_cold_gt_2k_steps += 1
                if hot_o > 1.0:
                    recovery_hot_gt_1k_steps += 1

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

            # 2. Decide executed action (learner, beta-mixture expert, or optional extreme intervention)
            intervene = (
                dagger_cfg.intervention_temp_margin_k is not None
                and occ_now
                and max(cold_u, hot_o) >= dagger_cfg.intervention_temp_margin_k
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
        "dagger_telemetry": {
            "learner_executed_steps": learner_exec_steps,
            "expert_mixture_steps": expert_mix_steps,
            "intervention_steps": intervention_steps,
            "occupied_steps": occ_steps,
            "comfort_mode_steps": cm_steps,
            "occ_comfort_violation_steps": occ_comfort_viol_steps,
            "occ_comfort_violation_rate": round(occ_comfort_viol_steps / max(occ_steps, 1), 4),
            "recovery_occ_cold_gt_1k_steps": recovery_cold_gt_1k_steps,
            "recovery_occ_cold_gt_2k_steps": recovery_cold_gt_2k_steps,
            "recovery_occ_hot_gt_1k_steps": recovery_hot_gt_1k_steps,
            "max_cold_undershoot_k": round(max_cold_undershoot_k, 3),
            "max_hot_overshoot_k": round(max_hot_overshoot_k, 3),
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
            else estimate_required_ram_mb(85 if exp["building"] == "building_train_2" else 60)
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
            "dagger_telemetry": meta["dagger_telemetry"],
            "status": "completed",
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
        store.record_episode(record)
        dt = meta["dagger_telemetry"]
        print(
            f"[DAGGER] {eid} | T={episode_steps} K={meta['num_ahus']} V={meta['num_zones']} | "
            f"occ={dt['occupied_steps']} rec_cold>1K={dt['recovery_occ_cold_gt_1k_steps']} "
            f"max_cold={dt['max_cold_undershoot_k']:.2f}K | z_damp_dis={dt['zone_damper_disagreement_mae']:.3f} | "
            f"wall={meta['runtime_seconds']:.1f}s ram={meta['peak_ram_mb']}MB",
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
    parser.add_argument("--preset", choices=["pilot_4", "train_15"], required=True)
    parser.add_argument("--steps", type=int, default=2016)
    parser.add_argument("--beta-expert", type=float, default=0.0)
    parser.add_argument("--mixture-seed", type=int, default=2026)
    parser.add_argument("--intervention-margin-k", type=float, default=None)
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
    else:
        scenarios = all_train

    cfg = DAggerRolloutConfig(
        beta_expert=args.beta_expert,
        mixture_seed=args.mixture_seed,
        intervention_temp_margin_k=args.intervention_margin_k,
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
