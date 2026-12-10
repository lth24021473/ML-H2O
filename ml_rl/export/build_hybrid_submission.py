"""Reproducible single-file Kaggle exporter for Hybrid v_9_plus + Bounded Residual ML/RL.

Assembles a self-contained pure-NumPy Kaggle submission:
1. Exact verbatim frozen `submissions/physics/adaptive_empc/v_9_plus.py` physics core (renamed `_V9PlusBasePolicy`).
2. Clean Causal Multi-Horizon OAT Forecaster + Bounded Contextual Residual Policy hooks.
3. Embedded verified JSON weights + SHA-256 integrity check at load time.
4. Official `TransferPolicy(building_meta_data, action_spec)` class + Kaggle
   `SmartBuildingsInferenceServer(SubmissionPolicy).run(...)` `__main__` entrypoint.

Zero dependency on `ml_rl/`, `torch`, external files, or local paths.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ml_rl.hybrid.v9_plus_hybrid import (
    CONTEXT_DIM,
    N_RESIDUALS,
    OAT_FEATURE_DIM,
    OAT_HORIZONS,
    RESIDUAL_HI,
    RESIDUAL_LO,
    hybrid_weights_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_V9_PLUS_PATH = REPO_ROOT / "submissions" / "physics" / "adaptive_empc" / "v_9_plus.py"


def build_hybrid_v9_plus_submission(
    *,
    weights_json_path: Path,
    output_submission_path: Path,
    policy_id: str = "hybrid_v9_plus_res_v1",
) -> dict[str, Any]:
    weights_raw = json.loads(weights_json_path.read_text(encoding="utf-8"))
    weights_clean = {
        "schema_version": int(weights_raw.get("schema_version", 1)),
        "oat_alpha": float(weights_raw["oat_alpha"]),
        "oat_W": weights_raw["oat_W"],
        "res_W": weights_raw["res_W"],
        "res_active": bool(weights_raw.get("res_active", False)),
    }
    w_sha = hybrid_weights_sha256(weights_clean)

    v9p_src = FROZEN_V9_PLUS_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    v9p_sha = hashlib.sha256(v9p_src.encode("utf-8")).hexdigest()

    main_anchor = '\nif __name__ == "__main__":\n'
    if main_anchor not in v9p_src:
        raise RuntimeError("Could not locate __main__ block in frozen v_9_plus.py")
    v9p_core = v9p_src.split(main_anchor, 1)[0]

    # Remove `from __future__ import annotations` for notebook-cell safety and rename base class
    v9p_core = v9p_core.replace("from __future__ import annotations\n", "", 1)
    if "\nclass TransferPolicy:\n" not in v9p_core:
        raise RuntimeError("Could not locate class TransferPolicy in frozen v_9_plus.py")
    v9p_core = v9p_core.replace("\nclass TransferPolicy:\n", "\nclass _V9PlusBasePolicy:\n", 1)

    weights_compact = json.dumps(weights_clean, sort_keys=True, separators=(",", ":"))

    hybrid_tail = f'''

# =============================================================================
# HYBRID PHYSICS (FROZEN v_9_plus) + CLEAN CAUSAL OAT + BOUNDED RESIDUAL RL
# =============================================================================

import hashlib as _hashlib

HYBRID_PROVENANCE = {{
    "policy_id": "{policy_id}",
    "base_physics_id": "v_9_plus",
    "base_physics_sha256_lf": "{v9p_sha}",
    "hybrid_weights_sha256": "{w_sha}",
    "requires_torch": False,
    "kaggle_inference_server_entrypoint": True,
}}

_HYBRID_OAT_HORIZONS = {tuple(OAT_HORIZONS)!r}
_HYBRID_OAT_KNOTS = np.array([0.0] + [float(h) for h in _HYBRID_OAT_HORIZONS], dtype=np.float64)
_HYBRID_RES_LO = np.array({RESIDUAL_LO.tolist()!r}, dtype=np.float64)
_HYBRID_RES_HI = np.array({RESIDUAL_HI.tolist()!r}, dtype=np.float64)
_HYBRID_WEIGHTS_SHA256 = "{w_sha}"
_HYBRID_WEIGHTS_JSON = {weights_compact!r}


def _load_verified_hybrid_weights() -> dict[str, Any]:
    w = json.loads(_HYBRID_WEIGHTS_JSON)
    blob = json.dumps(w, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual = _hashlib.sha256(blob).hexdigest()
    if actual != _HYBRID_WEIGHTS_SHA256:
        raise ValueError(f"Hybrid weight checksum mismatch: {{actual}} != {{_HYBRID_WEIGHTS_SHA256}}")
    return w


def _hybrid_map_bounded(raw: np.ndarray) -> np.ndarray:
    t = np.tanh(raw)
    return np.where(t >= 0.0, t * _HYBRID_RES_HI, -t * _HYBRID_RES_LO)


_CACHED_HYBRID_WEIGHTS = None


class TransferPolicy:
    """Standalone Kaggle Hybrid Physics (v_9_plus) + Bounded Contextual Residual RL policy."""

    name = "{policy_id}"

    def __init__(self, building_meta_data: Mapping[str, Any], action_spec: Any) -> None:
        global _CACHED_HYBRID_WEIGHTS
        if _CACHED_HYBRID_WEIGHTS is None:
            _CACHED_HYBRID_WEIGHTS = _load_verified_hybrid_weights()
        w = _CACHED_HYBRID_WEIGHTS

        self.building_meta_data = building_meta_data
        self.action_spec = action_spec
        self.base = _V9PlusBasePolicy(building_meta_data, action_spec)

        self.oat_alpha = float(np.clip(float(w.get("oat_alpha", 0.0)), 0.0, 1.0))
        self.oat_W = np.asarray(w["oat_W"], dtype=np.float64)
        self.res_W = np.asarray(w["res_W"], dtype=np.float64)
        self.res_active = bool(w.get("res_active", False)) or bool(np.any(np.abs(self.res_W) > 1e-12))

        self._oat_ema_fast = None
        self._oat_ema_slow = None
        self._cur_hod_sin = 0.0
        self._cur_hod_cos = 1.0
        self._cur_u = np.zeros({N_RESIDUALS}, dtype=np.float64)

        if self.oat_alpha > 0.0 or self.res_active:
            self._install_hooks()

    def _compute_oat_features_now(self, oat_now: float) -> np.ndarray:
        hist = self.base.oat_hist_24h
        n = len(hist)
        arr = np.asarray(hist, dtype=np.float64) if n > 0 else np.array([oat_now], dtype=np.float64)
        ef = oat_now if self._oat_ema_fast is None else self._oat_ema_fast
        es = oat_now if self._oat_ema_slow is None else self._oat_ema_slow
        d15 = oat_now - float(arr[max(0, n - 4)])
        d30 = oat_now - float(arr[max(0, n - 7)])
        d1h = oat_now - float(arr[max(0, n - 13)])
        d3h = oat_now - float(arr[max(0, n - 37)])
        d6h = oat_now - float(arr[max(0, n - 73)])
        m24 = float(np.mean(arr))
        s24 = float(np.std(arr))
        has24 = 1.0 if n >= 288 else 0.0
        lag1h = (float(arr[12]) - float(arr[0])) if n >= 288 else 0.0
        lag3h = (float(arr[36]) - float(arr[0])) if n >= 288 else 0.0
        lag6h = (float(arr[72]) - float(arr[0])) if n >= 288 else 0.0
        hs = self._cur_hod_sin
        hc = self._cur_hod_cos
        hs2 = 2.0 * hs * hc
        return np.array(
            [
                (oat_now - 293.15) / 20.0,
                d15 / 5.0,
                d30 / 5.0,
                d1h / 5.0,
                d3h / 10.0,
                d6h / 10.0,
                (oat_now - ef) / 5.0,
                (oat_now - es) / 10.0,
                (oat_now - m24) / 10.0,
                s24 / 10.0,
                has24 * lag1h / 5.0,
                has24 * lag3h / 10.0,
                has24 * lag6h / 10.0,
                hs,
                hc,
                hs2,
                1.0,
            ],
            dtype=np.float64,
        )

    def _predict_clean_oat_deltas(self, oat_now: float) -> np.ndarray:
        return self._compute_oat_features_now(oat_now) @ self.oat_W

    def _compute_context_features(
        self, oat_k: float, hour_f: float, day_i: int, mode: str, is_cold_all_day: bool
    ) -> np.ndarray:
        c_lo, c_hi = self.base.comfort_window
        c_mid = 0.5 * (c_lo + c_hi)
        oat_cold = float(np.clip((c_lo - oat_k) / 15.0, 0.0, 2.0))
        oat_hot = float(np.clip((oat_k - c_hi) / 15.0, 0.0, 2.0))
        oat_mild = 1.0 if (c_lo - 4.0 <= oat_k <= c_hi + 4.0) else 0.0
        if np.any(self.oat_W != 0.0):
            deltas = self._predict_clean_oat_deltas(oat_k)
            d3h = 0.5 * (float(deltas[3]) + float(deltas[4]))
        else:
            d3h = float(self.base.d_oat_ema * 3.6)
        oat_pred_3h = float(np.clip(d3h, -8.0, 8.0)) / 5.0
        is_wd = day_i < 5
        is_peak = 1.0 if (is_wd and 12.0 <= hour_f < 19.0) else 0.0
        is_prepeak = float(np.clip((hour_f - 8.0) / 4.0, 0.0, 1.0)) if (is_wd and 8.0 <= hour_f < 12.0) else 0.0
        is_early = 1.0 if (is_wd and 6.0 <= hour_f < 9.0) else 0.0
        is_eod = 1.0 if (is_wd and 17.0 <= hour_f < 19.0) else 0.0
        is_pre = 1.0 if mode.startswith("PRE") else 0.0
        ta_m = float(np.mean(self.base.t_air_est)) if self.base.num_zones > 0 else c_mid
        tm_m = float(np.mean(self.base.t_mass_est)) if self.base.num_zones > 0 else c_mid
        mean_err = float(np.clip((ta_m - c_mid) / 3.0, -2.0, 2.0))
        slab_diff = float(np.clip((tm_m - ta_m) / 3.0, -2.0, 2.0))
        occ_f = float(np.clip(self.base.occ_per_zone_est / 1.5, 0.0, 1.5))
        cold_day = 1.0 if is_cold_all_day else 0.0
        return np.array(
            [
                1.0, oat_cold, oat_hot, oat_mild, oat_pred_3h,
                is_peak, is_prepeak, is_early, is_eod, is_pre,
                mean_err, slab_diff, occ_f, cold_day,
            ],
            dtype=np.float64,
        )

    def _install_hooks(self) -> None:
        base = self.base
        orig_forecast = base._forecast_oat_seq
        orig_ctx = base._compute_step_context
        orig_roll = base._rollout_future_closed_loop
        orig_hws = base._solve_hot_water_system
        hybrid = self

        if hybrid.oat_alpha > 0.0:
            def _hybrid_forecast_oat_seq(oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
                base_seq = orig_forecast(oat_now, n_steps, max_delta=max_delta)
                if n_steps <= 0:
                    return base_seq
                deltas = hybrid._predict_clean_oat_deltas(oat_now)
                y_knots = np.concatenate([[0.0], deltas])
                ks = np.arange(1, n_steps + 1, dtype=np.float64)
                ml_delta = np.interp(ks, _HYBRID_OAT_KNOTS, y_knots)
                ml_seq = oat_now + np.clip(ml_delta, -max_delta, max_delta)
                a = hybrid.oat_alpha
                return (1.0 - a) * base_seq + a * ml_seq

            base._forecast_oat_seq = _hybrid_forecast_oat_seq

        if not hybrid.res_active:
            return

        def _hybrid_ctx(*args, **kwargs):
            ctx = orig_ctx(*args, **kwargs)
            mode = str(ctx.get("mode", "IDLE"))
            oat_k = float(ctx.get("oat_k", base.prev_oat))
            hour_f = float(ctx.get("hour_f", 12.0))
            day_i = int(ctx.get("day_i", 0))
            is_cold_all_day = bool(ctx.get("is_cold_all_day", False))
            phi = hybrid._compute_context_features(oat_k, hour_f, day_i, mode, is_cold_all_day)
            u = _hybrid_map_bounded(hybrid.res_W @ phi)
            hybrid._cur_u = u

            if mode == "COMFORT":
                u_lo, u_hi, u_ow = float(u[0]), float(u[1]), float(u[2])
                if abs(u_lo) > 1e-9 or abs(u_hi) > 1e-9 or abs(u_ow) > 1e-9:
                    ctx = dict(ctx)
                    blo, bhi = ctx["band_lo"], ctx["band_hi"]
                    tlo = ctx["target_lo"].copy()
                    thi = ctx["target_hi"].copy()
                    if abs(u_lo) > 1e-9:
                        tlo = np.clip(tlo + u_lo, blo + 0.005, bhi - 0.25)
                    if abs(u_hi) > 1e-9:
                        thi = np.clip(thi + u_hi, blo + 0.25, bhi - 0.005)
                    tlo = np.minimum(tlo, thi - 0.15)
                    thi = np.maximum(thi, tlo + 0.15)
                    ctx["target_lo"] = tlo
                    ctx["target_hi"] = thi
                    if abs(u_ow) > 1e-9:
                        ctx["occ_weight"] = ctx["occ_weight"] * math.exp(u_ow)
            elif mode == "PRE_ACTIVE":
                u_pre_ow, u_pre_t = float(u[5]), float(u[6])
                if abs(u_pre_ow) > 1e-9 or abs(u_pre_t) > 1e-9:
                    ctx = dict(ctx)
                    if abs(u_pre_ow) > 1e-9:
                        ctx["occ_weight"] = ctx["occ_weight"] * math.exp(u_pre_ow)
                    if abs(u_pre_t) > 1e-9:
                        eco_lo, eco_hi = base.eco_window
                        c_lo, c_hi = base.comfort_window
                        tlo = ctx["target_lo"].copy()
                        thi = ctx["target_hi"].copy()
                        act_h = tlo > (eco_lo + 0.5)
                        act_c = thi < (eco_hi - 0.5)
                        if np.any(act_h):
                            tlo = np.where(act_h, np.clip(tlo + u_pre_t, eco_lo, c_lo + 0.40), tlo)
                        if np.any(act_c):
                            thi = np.where(act_c, np.clip(thi - u_pre_t, c_hi - 0.40, eco_hi), thi)
                        ctx["target_lo"] = tlo
                        ctx["target_hi"] = thi
            return ctx

        base._compute_step_context = _hybrid_ctx

        def _hybrid_roll(*args, **kwargs):
            fut, twp = orig_roll(*args, **kwargs)
            u_bank = float(hybrid._cur_u[3])
            u_sw = float(hybrid._cur_u[4])
            if (abs(u_bank) > 1e-9 or abs(u_sw) > 1e-9) and len(fut) > 1:
                fut = fut.copy()
                if abs(u_bank) > 1e-9:
                    ta_start, lo, hi, ca_dt = args[0], args[21], args[22], args[8]
                    d_ta = ta_start - ta_start[0:1]
                    we_last = float(args[4][-1]) if len(args[4]) > 0 else 0.0
                    wh_last = float(args[5][-1]) if len(args[5]) > 0 else 0.0
                    oat_last = float(args[3][-1]) if len(args[3]) > 0 else 293.0
                    if oat_last < float(np.mean(lo)):
                        stored = wh_last * (ca_dt[None, :] * np.maximum(0.0, d_ta).clip(0.0, 2.0)).sum(1)
                    elif oat_last > float(np.mean(hi)):
                        stored = (we_last / 3.5) * (ca_dt[None, :] * np.maximum(0.0, -d_ta).clip(0.0, 2.0)).sum(1)
                    else:
                        stored = 0.0
                    fut = fut - u_bank * 0.5 * stored
                if abs(u_sw) > 1e-9:
                    fut[1:] += u_sw
            return fut, twp

        base._rollout_future_closed_loop = _hybrid_roll

        def _hybrid_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx):
            u_blr = float(hybrid._cur_u[7])
            if abs(u_blr) > 1e-9 and ctx.get("mode") == "COMFORT":
                ctx2 = dict(ctx)
                rem_d = int(ctx.get("rem_day_heat_steps", 0))
                ctx2["rem_day_heat_steps"] = max(0, int(round(rem_d * (1.0 + u_blr))))
                return orig_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx2)
            return orig_hws(zone_reheat_w, zone_t_sup, water_temp_now, tw_future_need, ctx)

        base._solve_hot_water_system = _hybrid_hws

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        if self.oat_alpha > 0.0 or self.res_active:
            obs_arr = np.asarray(obs, dtype=np.float64).reshape(-1)
            b = self.base
            if b.hod_sin_idx is not None and b.hod_cos_idx is not None:
                self._cur_hod_sin = float(obs_arr[b.hod_sin_idx])
                self._cur_hod_cos = float(obs_arr[b.hod_cos_idx])
            if b.global_oat_idx is not None:
                oat_k = b._to_kelvin(float(obs_arr[b.global_oat_idx]), b.oat_mean, b.oat_std)
            else:
                oat_k = b.prev_oat
            if self._oat_ema_fast is None:
                self._oat_ema_fast = oat_k
                self._oat_ema_slow = oat_k
            else:
                self._oat_ema_fast = (1.0 - 2.0 / 13.0) * self._oat_ema_fast + (2.0 / 13.0) * oat_k
                self._oat_ema_slow = (1.0 - 2.0 / 73.0) * self._oat_ema_slow + (2.0 / 73.0) * oat_k
        act = self.base.get_action(obs)
        return {{
            "continuous_action": np.ascontiguousarray(
                np.clip(np.nan_to_num(act["continuous_action"], nan=-1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0),
                dtype=np.float32,
            ),
            "discrete_action": np.ascontiguousarray(
                np.clip(act["discrete_action"], 0, 1), dtype=np.int32
            ),
        }}


if __name__ == "__main__":
    _candidates = [
        Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
        Path("/kaggle/input/neurips-2026-smart-buildings"),
    ]
    DATA_ROOT = next((p for p in _candidates if (p / "kaggle_evaluation").exists()), None)
    if DATA_ROOT is None:
        raise FileNotFoundError(
            "Data folder not found. Please attach neurips-2026-smart-buildings."
        )

    sys.path.insert(0, str(DATA_ROOT))
    sys.path.insert(0, str(DATA_ROOT / "kaggle_evaluation"))

    from kaggle_evaluation import smart_buildings_inference_server

    class SubmissionPolicy(TransferPolicy, smart_buildings_inference_server.Policy):
        def __init__(self, building_meta_data, action_spec):
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
            TransferPolicy.__init__(self, building_meta_data, action_spec)

    smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(
        competition_data_folder=str(DATA_ROOT)
    )
'''

    full_src = (v9p_core + hybrid_tail).replace("\r\n", "\n")
    output_submission_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_submission_path.with_suffix(".py.tmp")
    tmp.write_bytes(full_src.encode("utf-8"))
    os.replace(tmp, output_submission_path)

    sub_sha = hashlib.sha256(full_src.encode("utf-8")).hexdigest()
    return {
        "policy_id": policy_id,
        "submission_path": str(output_submission_path),
        "submission_bytes": output_submission_path.stat().st_size,
        "submission_sha256_lf": sub_sha,
        "base_physics_sha256_lf": v9p_sha,
        "hybrid_weights_sha256": w_sha,
        "built_utc": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export standalone Hybrid v_9_plus Kaggle submission.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "submissions" / "hybrid" / "physics_rl" / "hybrid_v9_plus_res_v1.py",
    )
    parser.add_argument("--policy-id", type=str, default="hybrid_v9_plus_res_v1")
    args = parser.parse_args(argv)
    res = build_hybrid_v9_plus_submission(
        weights_json_path=args.weights,
        output_submission_path=args.output,
        policy_id=args.policy_id,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
