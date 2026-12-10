"""Stateful V9 Expert Teacher Adapter for Controlled DAgger Data Collection (Task 3.1B).

Wraps the unmodified frozen ``v_9`` controller without touching ``submissions/physics/adaptive_empc/v_9.py``.
During learner/mixed rollouts, ``v_9.get_action(obs_t)`` produces the expert action label for the
learner-visited state ``obs_t``, and ``sync_executed_action(obs_t, executed_action_t)`` synchronizes
all action-dependent internal state variables of ``v_9`` to reflect what was ACTUALLY executed by
the simulator:

- ``prev_ahu_on`` (used for AHU startup hysteresis on step t+1)
- ``prev_ahu_t_ret`` (return air temperature estimate per AHU)
- ``last_water_sp_cmd`` (used for online boiler/ASHP response check)
- ``prev_zone_f_act`` (VAV airflow weights for return-air mixing)
- ``hist_km1["g_air"]``, ``hist_km1["t_sup"]``, ``hist_km1["q_rh"]`` (used by ``_observer_step``
  to identify zone thermal dynamics without corrupting parameters when learner != expert)

When ``executed_action_t == expert_action_t``, internal state is left untouched, guaranteeing
bit-for-bit parity with unmodified frozen ``v_9``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ml_rl import DEFAULT_FROZEN_BASELINES_PATH, REPO_ROOT
from ml_rl.data.collector import resolve_verified_teacher
from ml_rl.envs.action_codec import HybridActionCodec
from submissions.registry import load_policy_class

# Exact physical constants matching submissions/physics/adaptive_empc/v_9.py
_AIR_RHO_CP = 1.2 * 1006.0
_WATER_RHO_CP = 1000.0 * 4180.0
_AHU_MAX_FLOW = 20.0
_VAV_MAX_FLOW = 2.0
_VAV_MIN_DAMPER = 0.10
_VAV_MAX_DISCHARGE_K = 308.15
_VAV_REHEAT_KV = 0.108
_MIN_STATIC_PRESSURE_PA = 200.0
_MAX_STATIC_PRESSURE_PA = 2000.0
_MAX_RECIRCULATION = 0.70
_BOILER_HEAT_RATE_K_PER_STEP = 2.5


def _denorm(val: float, lo: float, hi: float) -> float:
    return float(lo + 0.5 * (float(np.clip(val, -1.0, 1.0)) + 1.0) * (hi - lo))


class V9ExpertTeacherAdapter:
    """Data-collection-only adapter keeping frozen V9's state aligned with executed actions."""

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: dict[str, Any],
        *,
        repo_root: Path = REPO_ROOT,
        frozen_baselines_path: Path = DEFAULT_FROZEN_BASELINES_PATH,
    ) -> None:
        self.provenance = resolve_verified_teacher(
            "v_9",
            repo_root=repo_root,
            frozen_baselines_path=frozen_baselines_path,
        )
        v9_cls = load_policy_class("v_9", repo_root=repo_root, verify_interface=True)
        self.v9 = v9_cls(building_meta_data, action_spec)
        self.action_codec = HybridActionCodec(building_meta_data, action_spec)
        self._last_proposed_action: dict[str, np.ndarray] | None = None
        self.total_labeled_steps: int = 0
        self.exact_match_steps: int = 0
        self.synced_divergent_steps: int = 0

    def label_state(self, raw_obs: np.ndarray) -> dict[str, np.ndarray]:
        """Compute frozen V9's expert action label on the current learner-visited state."""
        obs_arr = np.asarray(raw_obs, dtype=np.float32)
        act = self.v9.get_action(obs_arr)
        proposed = {
            "continuous_action": np.asarray(act["continuous_action"], dtype=np.float32).copy(),
            "discrete_action": np.asarray(act["discrete_action"], dtype=np.int32).copy(),
        }
        self._last_proposed_action = proposed
        self.total_labeled_steps += 1
        return proposed

    def sync_executed_action(
        self,
        raw_obs: np.ndarray,
        executed_action: dict[str, np.ndarray],
    ) -> bool:
        """Synchronize V9's action-dependent internal state to the actually executed action.

        Returns True if ``executed_action`` differed from V9's proposed action and state was
        recomputed; returns False if identical (bit-for-bit V9 state preserved).
        """
        if self._last_proposed_action is None:
            raise RuntimeError("sync_executed_action() called before label_state().")

        exec_c = np.asarray(executed_action["continuous_action"], dtype=np.float32)
        exec_d = np.asarray(executed_action["discrete_action"], dtype=np.int32)
        prop_c = self._last_proposed_action["continuous_action"]
        prop_d = self._last_proposed_action["discrete_action"]

        if np.array_equal(exec_d, prop_d) and np.allclose(exec_c, prop_c, atol=1e-6):
            self.exact_match_steps += 1
            return False

        self.synced_divergent_steps += 1
        v9 = self.v9
        if v9.num_zones == 0 or v9.num_ahus == 0:
            return True

        obs_arr = np.asarray(raw_obs, dtype=np.float64)
        oat_global = float(v9.prev_oat)
        water_temp_now = float(v9.prev_water_temp)

        zone_f_act = np.zeros(v9.num_zones, dtype=np.float64)
        zone_g_air = np.zeros(v9.num_zones, dtype=np.float64)
        zone_t_sup = np.full(v9.num_zones, 293.0, dtype=np.float64)

        for ctrl in v9.ahu_controllers:
            a_idx = ctrl["ahu_idx"]
            z_idx = ctrl["zone_indices"]
            run_idx = ctrl["run_discrete_idx"]
            ahu_run = int(exec_d[run_idx]) if (0 <= run_idx < exec_d.size) else 0
            v9.prev_ahu_on[a_idx] = ahu_run

            if len(z_idx) == 0:
                continue
            ta_z = v9.t_air_est[z_idx]
            if ahu_run == 0:
                t_ret_idle = float(np.mean(ta_z))
                v9.prev_ahu_t_ret[a_idx] = t_ret_idle
                zone_t_sup[z_idx] = t_ret_idle
                continue

            ahu_oat = oat_global
            if ctrl["oat_obs_idx"] is not None:
                ahu_oat = v9._to_kelvin(float(obs_arr[ctrl["oat_obs_idx"]]), v9.oat_mean, v9.oat_std)

            t_cmd = _denorm(
                float(exec_c[ctrl["temp_act_idx"]]), v9.sup_air_min, v9.sup_air_max
            )
            if ctrl["pressure_act_idx"] is not None:
                p_static = _denorm(
                    float(exec_c[ctrl["pressure_act_idx"]]), v9.static_p_min, v9.static_p_max
                )
            else:
                p_static = _MIN_STATIC_PRESSURE_PA
            p_static = float(np.clip(p_static, _MIN_STATIC_PRESSURE_PA, _MAX_STATIC_PRESSURE_PA))

            if ctrl["recirc_act_idx"] is not None:
                recirc = _denorm(float(exec_c[ctrl["recirc_act_idx"]]), 0.0, 1.0)
            else:
                recirc = _MAX_RECIRCULATION
            recirc = float(np.clip(recirc, 0.0, _MAX_RECIRCULATION))

            dampers = np.empty(len(z_idx), dtype=np.float64)
            for k_local, z_i in enumerate(z_idx):
                d_act_idx = v9._z_damper_act[z_i]
                d_val = _denorm(float(exec_c[d_act_idx]), 0.0, 1.0) if d_act_idx is not None else _VAV_MIN_DAMPER
                dampers[k_local] = max(_VAV_MIN_DAMPER, min(1.0, d_val))

            fmax = _VAV_MAX_FLOW * math.sqrt(p_static / _MAX_STATIC_PRESSURE_PA)
            f_unres = dampers * fmax
            f_sum = float(np.sum(f_unres))
            flow_ratio = min(1.0, _AHU_MAX_FLOW / max(f_sum, 1e-6))
            f_act = f_unres * flow_ratio
            f_ahu = float(np.sum(f_act))
            g_air = _AIR_RHO_CP * f_act

            t_ret = float(np.sum(f_act * ta_z) / max(f_ahu, 1e-9))
            t_mix = recirc * t_ret + (1.0 - recirc) * ahu_oat
            t_sup_actual = min(t_mix, t_cmd)

            v9.prev_ahu_t_ret[a_idx] = t_ret
            zone_f_act[z_idx] = f_act
            zone_g_air[z_idx] = g_air
            zone_t_sup[z_idx] = t_sup_actual

        # Synchronize Hot Water System state & delivered reheat power
        hws_run = int(exec_d[v9.water_discrete_idx]) if (0 <= v9.water_discrete_idx < exec_d.size) else 0
        actual_reheat = np.zeros(v9.num_zones, dtype=np.float64)
        if hws_run == 1:
            water_sp = (
                _denorm(float(exec_c[v9.water_temp_idx]), v9.water_min, v9.water_max)
                if v9.water_temp_idx is not None
                else v9.water_min
            )
            dp_bar = (
                _denorm(float(exec_c[v9.water_dp_idx]), v9.dp_min, v9.dp_max)
                if v9.water_dp_idx is not None
                else max(0.005, v9.dp_min)
            )
            dp_bar = float(np.clip(dp_bar, max(0.005, v9.dp_min), v9.dp_max))
            v9.last_water_sp_cmd = float(water_sp)

            if v9.is_ashp:
                t_w_eff = float(water_sp)
            else:
                t_w_eff = min(water_sp, water_temp_now + _BOILER_HEAT_RATE_K_PER_STEP)
                if water_sp < water_temp_now:
                    t_w_eff = max(water_sp, water_temp_now - 0.5)

            denom_v = _VAV_REHEAT_KV * math.sqrt(dp_bar) / 3600.0
            for z_i in range(v9.num_zones):
                r_act_idx = v9._z_reheat_act[z_i]
                valve = _denorm(float(exec_c[r_act_idx]), 0.0, 1.0) if r_act_idx is not None else 0.0
                valve = float(np.clip(valve, 0.0, 1.0))
                if zone_g_air[z_i] > 1e-6 and valve > 0.0:
                    fw_z = valve * denom_v
                    q_hyd = _WATER_RHO_CP * fw_z * max(0.0, t_w_eff - zone_t_sup[z_i])
                    q_air_cap = zone_g_air[z_i] * max(0.0, _VAV_MAX_DISCHARGE_K - zone_t_sup[z_i])
                    actual_reheat[z_i] = min(q_hyd, q_air_cap)
        else:
            v9.last_water_sp_cmd = None

        v9.prev_zone_f_act = zone_f_act
        if v9.hist_km1 is not None:
            v9.hist_km1["g_air"] = zone_g_air
            v9.hist_km1["t_sup"] = zone_t_sup
            v9.hist_km1["q_rh"] = actual_reheat
        return True
