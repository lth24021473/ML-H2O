"""Shared ML/RL environment wrapper over the unmodified official Smart Buildings simulator.

Provides a unified, reproducible interface for Behavior Cloning, Offline RL, and Online RL:
- Scale-free ``StructuredObservation`` via ``CausalObservationExtractor``.
- Device-level ``StructuredAction`` (or raw hybrid dict) via ``HybridActionCodec``.
- Exact official simulator reward and C/E/G reward decomposition (never modified).
- Explicit distinction between MDP ``terminated`` (False for continuing HVAC control)
  and time-limit ``truncated`` (True at simulator horizon or ``max_steps``).
- Never auto-resets before returning the terminal/truncated next observation ``o_{t+1}``.
- Deterministic seeding, history reset, and explicit memory cleanup via ``close()``.
"""

from __future__ import annotations

from collections.abc import Mapping
import gc
import os
from pathlib import Path
import random
from typing import Any

import numpy as np

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT
from ml_rl.envs.action_codec import HybridActionCodec, StructuredAction
from ml_rl.envs.representation import CausalObservationExtractor, StructuredObservation
from ml_rl.eval.splits import (
    LeakageError,
    assert_not_strict_final_ood,
    materialize_scenario,
)


class WrapperError(RuntimeError):
    """Raised on lifecycle violations (e.g., stepping before reset or after episode end)."""


def _equipment_energy_for_audit(reward_info: Any) -> dict[str, float]:
    """Summarize signed HVAC telemetry using the simulator's cost convention."""
    return {
        "cooling_w": sum(
            abs(float(ahu.air_conditioning_electrical_energy_rate))
            for ahu in reward_info.air_handler_reward_infos.values()
        ),
        "heating_w": sum(
            float(boiler.natural_gas_heating_energy_rate)
            for boiler in reward_info.boiler_reward_infos.values()
        ) + sum(
            max(0.0, float(pump.electricity_heating_energy_rate))
            for pump in reward_info.heat_pump_reward_infos.values()
        ),
    }


class SmartBuildingMLRLEnv:
    """Thin, zero-modification ML/RL wrapper around ``HybridActionEnvironment``."""

    def __init__(
        self,
        *,
        building: str | None = None,
        weather: str | None = None,
        config_dir: Path | None = None,
        max_steps: int | None = None,
        occupancy_seed: int = 17321,
        random_seed: int = 42,
        scenarios_dir: Path | None = None,
        generated_scenarios_dir: Path | None = None,
        splits_path: Path = DEFAULT_SPLITS_PATH,
        allow_strict_final_ood: bool = False,
    ) -> None:
        if config_dir is None:
            if not building or not weather:
                raise WrapperError("Provide either config_dir or both building and weather.")
            if not allow_strict_final_ood:
                try:
                    assert_not_strict_final_ood(
                        building=building,
                        weather=weather,
                        splits_path=splits_path,
                        repo_root=REPO_ROOT,
                    )
                except LeakageError as exc:
                    raise WrapperError(
                        f"{exc} Pass allow_strict_final_ood=True only at final milestone evaluation."
                    ) from exc
            resolved_dir = materialize_scenario(
                building,
                weather,
                scenarios_dir=scenarios_dir,
                generated_scenarios_dir=generated_scenarios_dir,
                splits_path=splits_path,
                repo_root=REPO_ROOT,
            )
        else:
            resolved_dir = Path(config_dir)
            if not (resolved_dir / "config.gin").is_file():
                raise FileNotFoundError(f"Scenario config.gin not found: {resolved_dir / 'config.gin'}")
            building = building or resolved_dir.parent.name
            weather = weather or resolved_dir.name
            if not allow_strict_final_ood:
                try:
                    assert_not_strict_final_ood(
                        building=building,
                        weather=weather,
                        config_dir=resolved_dir,
                        splits_path=splits_path,
                        repo_root=REPO_ROOT,
                    )
                except LeakageError as exc:
                    raise WrapperError(
                        f"{exc} Pass allow_strict_final_ood=True only at final milestone evaluation."
                    ) from exc

        self.building = str(building)
        self.weather = str(weather)
        self.config_dir = resolved_dir
        self.max_steps = int(max_steps) if max_steps is not None else None
        if self.max_steps is not None and self.max_steps <= 0:
            raise WrapperError(f"max_steps must be positive, got {self.max_steps}")

        self.occupancy_seed = int(occupancy_seed)
        self.random_seed = int(random_seed)

        self._env: Any = None
        self.building_meta_data: dict[str, Any] | None = None
        self.action_spec: dict[str, Any] | None = None
        self.action_codec: HybridActionCodec | None = None
        self.obs_extractor: CausalObservationExtractor | None = None

        self._step_count: int = 0
        self._is_reset: bool = False
        self._episode_done: bool = False
        self._closed: bool = False
        self._env_fresh: bool = True

        # Build initial simulator instance so metadata/codec/extractor are inspectable immediately.
        self._build_simulator(occupancy_seed=self.occupancy_seed, random_seed=self.random_seed)

    def _build_simulator(self, *, occupancy_seed: int, random_seed: int) -> None:
        for env_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[env_var] = "1"
        os.environ["MPLBACKEND"] = "Agg"

        from absl import logging
        import gin
        from smart_buildings import evaluate

        logging.set_verbosity(logging.ERROR)

        if self._env is not None:
            self._env = None
            gc.collect()

        random.seed(random_seed)
        np.random.seed(random_seed)
        gin.clear_config()
        with gin.unlock_config():
            gin.parse_config_file(str(self.config_dir / "config.gin"))
            gin.bind_parameter(
                "randomized_occupancy/RandomizedArrivalDepartureOccupancy.seed",
                int(occupancy_seed),
            )

        env = evaluate.hybrid_action_environment.HybridActionEnvironment()
        env.metrics_path = None

        meta = evaluate.create_building_meta_data(env, self.config_dir)
        meta["occupancy_normalization_constant"] = float(env.occupancy_normalization_constant)
        spec = env.action_spec()
        codec = HybridActionCodec(meta, spec)
        extractor = CausalObservationExtractor(meta, action_codec=codec)

        self._env = env
        self.building_meta_data = meta
        self.action_spec = spec
        self.action_codec = codec
        self.obs_extractor = extractor
        self._env_fresh = True

    @property
    def episode_metadata(self) -> dict[str, Any]:
        if self.building_meta_data is None or self.action_codec is None:
            raise WrapperError("Environment has been closed.")
        return {
            "building": self.building,
            "weather": self.weather,
            "config_dir": str(self.config_dir),
            "num_ahus": self.action_codec.num_ahus,
            "num_zones": self.action_codec.num_zones,
            "num_floors": int(self.building_meta_data.get("num_floors", 1)),
            "n_continuous_action": self.action_codec.n_continuous,
            "n_discrete_action": self.action_codec.n_discrete,
            "occupancy_seed": self.occupancy_seed,
            "random_seed": self.random_seed,
            "max_steps": self.max_steps,
            "step_count": self._step_count,
        }

    def reset(
        self,
        *,
        occupancy_seed: int | None = None,
        random_seed: int | None = None,
        recreate_env: bool = True,
    ) -> tuple[StructuredObservation, dict[str, Any]]:
        """Reset simulator and all causal feature buffers with deterministic seeding."""
        if self._closed:
            raise WrapperError("Cannot reset a closed SmartBuildingMLRLEnv.")

        occ_seed_changed = occupancy_seed is not None and int(occupancy_seed) != self.occupancy_seed
        if not recreate_env:
            if occ_seed_changed:
                raise WrapperError(
                    "Cannot change occupancy_seed with recreate_env=False because "
                    "RandomizedArrivalDepartureOccupancy initializes its RNG only at construction. "
                    "Use recreate_env=True (default) for truthful seeded resets."
                )
            if not self._env_fresh:
                raise WrapperError(
                    "Cannot guarantee deterministic occupancy reset with recreate_env=False after "
                    "stepping because RandomizedArrivalDepartureOccupancy retains internal RNG state. "
                    "Use recreate_env=True (default)."
                )

        if occupancy_seed is not None:
            self.occupancy_seed = int(occupancy_seed)
        if random_seed is not None:
            self.random_seed = int(random_seed)

        # Recreating the simulator guarantees 100% identical RNG and occupancy trajectories
        # across repeated reset() calls and truthfully applies any new occupancy_seed.
        if self._env is None or (recreate_env and (occ_seed_changed or not self._env_fresh)):
            self._build_simulator(
                occupancy_seed=self.occupancy_seed,
                random_seed=self.random_seed,
            )
        else:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)

        assert self._env is not None and self.obs_extractor is not None
        self.obs_extractor.reset()
        raw_obs, raw_info = self._env.reset()
        raw_obs = np.asarray(raw_obs, dtype=np.float32)

        self._step_count = 0
        self._is_reset = True
        self._episode_done = False
        self._env_fresh = False

        structured_obs = self.obs_extractor.extract(raw_obs, prev_action=None)
        info = {
            "raw_obs": raw_obs.copy(),
            "raw_info": dict(raw_info) if isinstance(raw_info, Mapping) else {},
            "step_index": 0,
            "episode_metadata": self.episode_metadata,
        }
        return structured_obs, info

    def step(
        self,
        action: StructuredAction | Mapping[str, Any],
        *,
        clip_continuous: bool = False,
    ) -> tuple[StructuredObservation, float, bool, bool, dict[str, Any]]:
        """Apply action_t, advance simulator one 5-min step, and return (o_{t+1}, r_t, terminated, truncated, info)."""
        if self._closed:
            raise WrapperError("Cannot step a closed SmartBuildingMLRLEnv.")
        if not self._is_reset:
            raise WrapperError("Must call reset() before step().")
        if self._episode_done:
            raise WrapperError(
                "Episode has ended (terminated or truncated). Call reset() before stepping again; "
                "wrapper never auto-resets before terminal/truncated observation is returned."
            )

        assert (
            self._env is not None
            and self.action_codec is not None
            and self.obs_extractor is not None
        )

        if isinstance(action, StructuredAction):
            raw_action = self.action_codec.decode(action, clip_continuous=clip_continuous)
            structured_action = self.action_codec.encode(raw_action)
        elif isinstance(action, Mapping):
            structured_action = self.action_codec.encode(action, clip_continuous=clip_continuous)
            raw_action = self.action_codec.decode(structured_action)
        else:
            raise TypeError(f"Unsupported action type: {type(action).__name__}")

        raw_next_obs, raw_reward, raw_terminated, raw_truncated, raw_info = self._env.step(
            raw_action
        )
        raw_next_obs = np.asarray(raw_next_obs, dtype=np.float32)
        reward = float(raw_reward)
        if not np.isfinite(reward):
            raise WrapperError(f"Simulator returned non-finite reward {reward!r} at step {self._step_count}")

        self._step_count += 1

        # Extract official reward decomposition without modifying the reward value.
        reward_decomp: dict[str, float] | None = None
        equipment_energy: dict[str, float] | None = None
        if hasattr(self._env, "get_reward_info_and_response"):
            ri, rr = self._env.get_reward_info_and_response()
            c_loss = -float(rr.productivity_weight) * float(rr.normalized_productivity_regret)
            e_cost = float(rr.energy_cost_weight) * float(rr.normalized_energy_cost)
            g_cost = float(rr.carbon_emission_weight) * float(rr.normalized_carbon_emission)
            reward_decomp = {
                "comfort_loss": c_loss,
                "energy_cost": e_cost,
                "carbon_cost": g_cost,
                "total_cost": c_loss + e_cost + g_cost,
            }
            # Audit only. These simulator outcomes never enter model features.
            equipment_energy = _equipment_energy_for_audit(ri)

        # Causal transition alignment: o_{t+1} receives a_t as its previous action.
        next_obs = self.obs_extractor.extract(raw_next_obs, prev_action=structured_action)

        # Continuing finite-horizon HVAC task: no true absorbing MDP terminal state.
        # Simulator sets raw_terminated=True strictly at its time horizon (_step_count >= num_timesteps).
        terminated = False
        time_limit_hit = bool(
            raw_terminated
            or raw_truncated
            or (self.max_steps is not None and self._step_count >= self.max_steps)
        )
        truncated = time_limit_hit
        self._episode_done = terminated or truncated

        info = {
            "raw_obs": raw_next_obs.copy(),
            "raw_action": {
                "continuous_action": raw_action["continuous_action"].copy(),
                "discrete_action": raw_action["discrete_action"].copy(),
            },
            "structured_action": structured_action,
            "reward_decomposition": reward_decomp,
            "equipment_energy_audit": equipment_energy,
            "raw_terminated": bool(raw_terminated),
            "raw_truncated": bool(raw_truncated),
            "time_limit_truncated": time_limit_hit,
            "step_index": self._step_count,
            "raw_info": dict(raw_info) if isinstance(raw_info, Mapping) else {},
        }
        return next_obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Release simulator, metadata, and feature buffers and trigger GC."""
        self._env = None
        self.building_meta_data = None
        self.action_spec = None
        self.action_codec = None
        self.obs_extractor = None
        self._is_reset = False
        self._episode_done = False
        self._closed = True
        gc.collect()

    def __enter__(self) -> "SmartBuildingMLRLEnv":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
