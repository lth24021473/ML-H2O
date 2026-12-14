"""Build self-contained pure-NumPy Offline ML + ACI + 3R3C Physics EMPC (`v_4.py`).

Base physics backbone: `submissions/Physics-based Adaptive EMPC/v_9.py` (`v_9_plus`)
plus 3 lightweight physics guards (`bim_vav_cap_v1`, `sensor_guard_v1`, `ashp_online_cap_v1`).
All Stage 1-4 ML & ACI pillars are embedded via pure-NumPy weights and gated behind
`_TUNE_DEFAULTS` flags.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ARTIFACTS_DIR, ML_SUBMISSIONS_DIR
from ml.build_submission import check_ast_imports

BASE_V9_PATH = PROJECT_ROOT / "submissions" / "Physics-based Adaptive EMPC" / "v_9.py"
DEFAULT_OUT_PATH = ML_SUBMISSIONS_DIR / "v_4.py"
DEFAULT_BUNDLE_PATH = ARTIFACTS_DIR / "v4_ml_bundle.json"

DEFAULT_V4_FLAGS: dict[str, int | float] = {
    # --- Stage 0: Lightweight Physics Guards (from ver_1_paper) ---
    "bim_vav_cap_v1": 1,
    "sensor_guard_v1": 1,
    "ashp_online_cap_v1": 1,
    # --- Stage 1: Multi-horizon OAT ML + Mahalanobis Gate + Online Bias Adapt ---
    "use_ml_oat": 0,
    "use_ml_oat12_daymax": 0,
    "oat_maha_gate": 0,
    "oat_maha_tau": 40.0,
    "oat_maha_kappa": 20.0,
    "oat_online_adapt": 0,
    "oat_adapt_beta": 0.12,
    # --- Stage 2: Clean 3R3C Day-1 Prior + Mahalanobis Gate + Fusion with uext_id_v9 ---
    "use_ml_prior_v4": 1,
    "prior_maha_gate": 1,
    "prior_fuse_fd": 1,
    "prior_cmass_only": 0,
    "prior_maha_tau": 12.0,
    "prior_maha_kappa": 8.0,
    # --- Stage 3: Asymmetric Adaptive Conformal Inference (ACI) Comfort Margins ---
    "use_aci_margin": 0,
    "aci_gamma": 0.015,
    "aci_win": 72,
    "aci_blend": 1.0,
    "aci_safe_cold": 0,
    # --- Stage 4: Ensemble Deconfounded 3R3C Value Critic & Conditional DFL Residual ---
    "use_ml_val_v4": 0,
    "val_alpha": 0.25,
    "val_unc_k": 1.5,
    "val_maha_gate": 1,
    "val_maha_tau": 25.6,
    "val_maha_kappa": 16.0,
    "val_gate_mild": 1,
    "use_ml_res_dfl": 0,
    "res_alpha": 0.35,
    "res_maha_gate": 1,
    "res_maha_tau": 24.5,
    "res_maha_kappa": 12.0,
}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise ValueError(f"Anchor {label!r}: expected 1 match, got {cnt}")
    return src.replace(old, new, 1)


def _load_bundle(bundle_path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    empty: dict[str, Any] = {
        "oat": {"kind": "none", "out_dim": 8},
        "prior": {"kind": "none", "out_dim": 2},
        "value": {"kind": "none", "out_dim": 1},
        "residual": {"kind": "none", "out_dim": 1},
    }
    if bundle_path is None or not bundle_path.exists():
        return empty, {"source": "none"}
    raw = json.loads(bundle_path.read_text(encoding="utf-8"))
    models = raw.get("models", raw)
    out = dict(empty)
    for k in ("oat", "prior", "value", "residual"):
        if k in models and isinstance(models[k], dict):
            out[k] = models[k]
    return out, raw.get("manifest", {"source": bundle_path.name})


def build_v4(
    base_path: Path = BASE_V9_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    bundle_path: Path | None = DEFAULT_BUNDLE_PATH,
    flag_overrides: dict[str, int | float] | None = None,
) -> Path:
    src = base_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    models, manifest = _load_bundle(bundle_path)
    flags = dict(DEFAULT_V4_FLAGS)
    if flag_overrides:
        for k, v in flag_overrides.items():
            if k not in flags:
                raise KeyError(f"Unknown v_4 flag override: {k!r}")
            flags[k] = v

    models_json = json.dumps(models, separators=(",", ":"))

    provenance = f'''"""Offline ML + Online ACI + 3R3C Physics EMPC (v_4).

Provenance:
  - Base physics core : submissions/Physics-based Adaptive EMPC/v_9.py (`v_9_plus`)
  - Physics guards    : bim_vav_cap_v1, sensor_guard_v1, ashp_online_cap_v1
  - ML bundle meta    : {json.dumps(manifest, separators=(",", ":"))}
  - Holdout discipline: ZERO overlap with building_train_7, building_train_8, ml/gen_scenarios, minneapolis
"""
'''
    src = provenance + src

    # 1. Replace _TUNE_DEFAULTS tail, env loader, and TransferPolicy header with ML helpers + V4 flags
    old_tune_block = '''    # --- v9_plus Pure-Physics Orthogonal Pillars (0 ML, 0 RL) ---
    "pgrid_v9": 1,          # Dense low-P critical-zone static pressure reset
    "uext_id_v9": 1,        # 1D isothermal free-drift WLS u_ext ID at step 12
    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
}
try:
    _TUNE = dict(_TUNE_DEFAULTS)
    for _env_k in ("V9_PLUS_TUNE", "V9_TUNE"):
        _raw_v = os.environ.get(_env_k, "").strip()
        if _raw_v:
            _TUNE.update(json.loads(_raw_v))
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)'''

    flag_lines = [
        f'    "{k}": {repr(v)},'
        for k, v in flags.items()
    ]
    new_tune_block = (
        '''    # --- v9_plus Pure-Physics Orthogonal Pillars ---
    "pgrid_v9": 1,          # Dense low-P critical-zone static pressure reset
    "uext_id_v9": 1,        # 1D isothermal free-drift WLS u_ext ID at step 12
    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
    # --- v_4 Offline ML + Online ACI + Physics Guards ---
'''
        + "\n".join(flag_lines)
        + '''
}
try:
    _TUNE = dict(_TUNE_DEFAULTS)
    for _env_k in ("V4_TUNE", "V4_ML_TUNE", "V4_TUNE_JSON"):
        _raw_v = os.environ.get(_env_k, "").strip()
        if _raw_v:
            _TUNE.update(json.loads(_raw_v))
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


_OAT_XP = np.array([0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 108.0, 144.0], dtype=np.float64)
_V4_ML_RAW_JSON = '''
        + repr(models_json)
        + '''


def _prep_ml_models(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    prepped: dict[str, dict[str, Any]] = {}
    for name, m in raw.items():
        if not isinstance(m, dict):
            prepped[name] = {"kind": "none", "out_dim": 1}
            continue
        d = dict(m)
        kind = d.get("kind", "none")
        if "horizons" in d:
            d["horizons"] = np.asarray(d["horizons"], dtype=np.float64)
        if "x_mean" in d:
            d["x_mean"] = np.ascontiguousarray(d["x_mean"], dtype=np.float64)
        if "x_inv_cov" in d:
            d["x_inv_cov"] = np.ascontiguousarray(d["x_inv_cov"], dtype=np.float64)
        if kind == "ridge":
            d["W"] = np.ascontiguousarray(d["W"], dtype=np.float64)
            d["b"] = np.ascontiguousarray(d["b"], dtype=np.float64)
        elif kind == "mlp":
            d["x_scale"] = np.maximum(np.ascontiguousarray(d["x_scale"], dtype=np.float64), 1e-12)
            d["W1"] = np.ascontiguousarray(d["W1"], dtype=np.float64)
            d["b1"] = np.ascontiguousarray(d["b1"], dtype=np.float64)
            d["W2"] = np.ascontiguousarray(d["W2"], dtype=np.float64)
            d["b2"] = np.ascontiguousarray(d["b2"], dtype=np.float64)
        elif kind == "ensemble_mlp":
            d["x_scale"] = np.maximum(np.ascontiguousarray(d["x_scale"], dtype=np.float64), 1e-12)
            members = []
            for mem in d.get("members", []):
                members.append({
                    "weights": [np.ascontiguousarray(w, dtype=np.float64) for w in mem["weights"]],
                    "biases": [np.ascontiguousarray(b, dtype=np.float64) for b in mem["biases"]],
                })
            d["members"] = members
        else:
            d["out_dim"] = int(d.get("out_dim", len(d.get("horizons", [])) or 1))
        prepped[name] = d
    return prepped


_V4_ML_MODELS = _prep_ml_models(json.loads(_V4_ML_RAW_JSON))


def _ml_predict(
    X: np.ndarray,
    model: dict[str, Any],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
    """Evaluate exported Ridge, tanh-MLP, or none model in pure NumPy."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    kind = model.get("kind", "none")
    if kind == "none":
        out_dim = int(model.get("out_dim", 1))
        out = (
            np.zeros(X2.shape[0], dtype=np.float64)
            if out_dim == 1
            else np.zeros((X2.shape[0], out_dim), dtype=np.float64)
        )
    elif kind == "ridge":
        W = model["W"]
        b = model["b"]
        out = (X2 @ W + float(b)) if W.ndim == 1 else (X2 @ W.T + b[None, :])
    elif kind == "mlp":
        Xs = (X2 - model["x_mean"][None, :]) / model["x_scale"][None, :]
        h = np.tanh(Xs @ model["W1"] + model["b1"][None, :])
        W2 = model["W2"]
        b2 = model["b2"]
        out = (h @ W2 + float(b2)) if W2.ndim == 1 else (h @ W2 + b2[None, :])
    else:
        raise ValueError(f"Unsupported model kind: {kind!r}")
    if clip_min is not None or clip_max is not None:
        out = np.clip(
            out,
            -np.inf if clip_min is None else float(clip_min),
            np.inf if clip_max is None else float(clip_max),
        )
    return out[0] if is_1d else out


def _ml_ensemble_predict(X: np.ndarray, model: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_pred, epistemic_std) across ensemble_mlp members."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    members = model.get("members", [])
    if model.get("kind") != "ensemble_mlp" or not members:
        z = np.zeros(X2.shape[0], dtype=np.float64)
        return (z[0], z[0]) if is_1d else (z, z)
    Xs = (X2 - model["x_mean"][None, :]) / model["x_scale"][None, :]
    preds = np.empty((len(members), X2.shape[0]), dtype=np.float64)
    for m_i, mem in enumerate(members):
        h = Xs
        ws = mem["weights"]
        bs = mem["biases"]
        for l_i in range(len(ws) - 1):
            h = np.tanh(h @ ws[l_i] + bs[l_i][None, :])
        out = h @ ws[-1] + bs[-1][None, :]
        preds[m_i] = out[:, 0] if out.ndim == 2 else out
    mean_p = np.mean(preds, axis=0)
    std_p = np.std(preds, axis=0)
    return (float(mean_p[0]), float(std_p[0])) if is_1d else (mean_p, std_p)


def _maha_gate(X: np.ndarray, model: dict[str, Any], tau: float, kappa: float) -> np.ndarray:
    """Smooth Mahalanobis OOD decay weight in (0, 1]; returns 1.0 if stats unavailable."""
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    mu = model.get("x_mean")
    inv_cov = model.get("x_inv_cov")
    if mu is None or inv_cov is None:
        ones = np.ones(X2.shape[0], dtype=np.float64)
        return ones[0] if is_1d else ones
    diff = X2 - mu[None, :]
    d2 = np.sum((diff @ inv_cov) * diff, axis=1)
    d2 = np.maximum(0.0, d2)
    g = np.exp(-np.maximum(0.0, d2 - float(tau)) / max(float(kappa), 1e-6))
    return float(g[0]) if is_1d else g'''
    )
    src = _replace_once(src, old_tune_block, new_tune_block, "tune_block")

    # 2. Class header & name
    old_cls = '''class TransferPolicy:
    """100% Pure-Physics Multi-Zone Graph 3R3C + Coil/Newsvendor/Adjoint EMPC (v9_plus)."""

    name = "v_9_plus"'''
    new_cls = '''class TransferPolicy:
    """Offline ML + Online ACI + 3R3C Physics-Adaptive EMPC (v_4)."""

    name = "v_4"'''
    src = _replace_once(src, old_cls, new_cls, "class_header")

    # 3. __init__ OAT history & auxiliary state buffers
    old_init_oat = '''        self.oat_hist_24h: deque[float] = deque(maxlen=288)
        self.reheat_avg_w = 0.0'''
    new_init_oat = '''        self.oat_hist_24h: deque[float] = deque(maxlen=289)
        self.reheat_avg_w = 0.0
        self._hour_f = 6.0
        self._oat_adapt_bias = np.zeros(3, dtype=np.float64)  # h in {3, 12, 36}
        self._oat_fc_ring: dict[int, np.ndarray] = {}'''
    src = _replace_once(src, old_init_oat, new_init_oat, "init_oat")

    old_init_end = '''        self._htc_cache: dict[str, Any] = {}'''
    new_init_end = '''        self._htc_cache: dict[str, Any] = {}
        self.off_steps_ahu = np.zeros(self.num_ahus, dtype=np.float64)
        self.prev_ta_res = np.full(self.num_zones, 294.0, dtype=np.float64)
        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)
        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)
        self._num_floors = int(self.metadata.get("num_floors", 1))
        self._prior_ta_hist: list[np.ndarray] = []
        self._prior_oat_hist: list[float] = []
        self._prior_applied = False
        self._ashp_cap_est_w = 400000.0
        self._ashp_tw_cap_k = float(self.water_max)
        aci_w = max(16, int(_TUNE["aci_win"]))
        self._aci_buf_lo = np.zeros((aci_w, self.num_zones), dtype=np.float64)
        self._aci_buf_hi = np.zeros((aci_w, self.num_zones), dtype=np.float64)
        self._aci_alpha_lo = np.full(self.num_zones, 0.15, dtype=np.float64)
        self._aci_alpha_hi = np.full(self.num_zones, 0.15, dtype=np.float64)
        self._aci_ptr = 0
        self._aci_len = 0
        self._aci_last_lo_q = np.full(self.num_zones, 0.08, dtype=np.float64)
        self._aci_last_hi_q = np.full(self.num_zones, 0.08, dtype=np.float64)
        self._aci_alpha_target = np.full(self.num_zones, 0.15, dtype=np.float64)'''
    src = _replace_once(src, old_init_end, new_init_end, "init_end")

    # 4. bim_vav_cap_v1 in _init_thermal_model_and_observer + _build_bim_ontology_summary
    old_vav_cap = '''        self._vav_max_flow = self._detect_vav_max_flow() if int(_TUNE["dynamic_vav_cap_v9"]) else VAV_MAX_FLOW'''
    new_vav_cap = '''        self._vav_max_flow = self._detect_vav_max_flow() if (int(_TUNE["dynamic_vav_cap_v9"]) or int(_TUNE["bim_vav_cap_v1"])) else VAV_MAX_FLOW
        self._bim_summary = self._build_bim_ontology_summary() if int(_TUNE["bim_vav_cap_v1"]) else {}'''
    src = _replace_once(src, old_vav_cap, new_vav_cap, "vav_cap_init")

    old_vav_det_end = '''        return VAV_MAX_FLOW

    def _energy_weights('''
    new_vav_det_end = '''        return VAV_MAX_FLOW

    def _build_bim_ontology_summary(self) -> dict[str, Any]:
        """Per-AHU exposure & topology summary from metadata."""
        tot_area = float(np.sum(self.zone_area)) if self.num_zones > 0 else 1.0
        ahu_stats: list[dict[str, float]] = []
        for ctrl in self.ahu_controllers:
            zi = ctrl["zone_indices"]
            if len(zi) == 0:
                ahu_stats.append({"area_share": 0.0, "ext_ratio": 0.0, "n_zones": 0.0})
            else:
                area_a = float(np.sum(self.zone_area[zi]))
                ext_a = float(np.sum(self.zone_ext_area[zi]))
                ahu_stats.append(
                    {
                        "area_share": area_a / max(tot_area, 1.0),
                        "ext_ratio": ext_a / max(area_a, 1.0),
                        "n_zones": float(len(zi)),
                    }
                )
        return {"total_area_m2": tot_area, "ahu_stats": ahu_stats}

    def _energy_weights('''
    src = _replace_once(src, old_vav_det_end, new_vav_det_end, "bim_summary_method")

    # 5. ashp_online_cap_v1 in _rollout_future_closed_loop and _optimize_ahu
    old_tw_roll = '''        t_w_f = np.full(
            m_cnt,
            self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )'''
    new_tw_roll = '''        _ashp_tw_r = self._ashp_tw_cap_k if int(_TUNE["ashp_online_cap_v1"]) else self.water_max
        t_w_f = np.full(
            m_cnt,
            _ashp_tw_r if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )'''
    src = _replace_once(src, old_tw_roll, new_tw_roll, "tw_roll")

    old_tw_opt = '''        t_w_avail = self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))'''
    new_tw_opt = '''        _ashp_tw = self._ashp_tw_cap_k if int(_TUNE["ashp_online_cap_v1"]) else self.water_max
        t_w_avail = _ashp_tw if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))'''
    src = _replace_once(src, old_tw_opt, new_tw_opt, "tw_opt")

    # 6. sensor_guard_v1 + ashp_online_cap_v1 update + _hour_f in _get_action_core
    old_guard_hook = '''        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown'''
    new_guard_hook = '''        if int(_TUNE["sensor_guard_v1"]):
            bad_tm = (~np.isfinite(t_meas)) | (t_meas < 210.0) | (t_meas > 340.0)
            if self.step_count >= 1:
                bad_tm = bad_tm | (np.abs(t_meas - self.t_air_est) > 15.0)
            if np.any(bad_tm):
                t_meas = np.where(bad_tm, self.t_air_est, t_meas)
            if (
                (not math.isfinite(oat_k))
                or oat_k < 200.0
                or oat_k > 340.0
                or (self.step_count >= 1 and abs(oat_k - self.prev_oat) > 18.0)
            ):
                oat_k = self.prev_oat
            if (not math.isfinite(water_temp_now)) or water_temp_now < 260.0 or water_temp_now > 380.0:
                water_temp_now = self.prev_water_temp

        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown'''
    src = _replace_once(src, old_guard_hook, new_guard_hook, "sensor_guard_v1")

    old_ashp_cap_hook = '''        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):'''
    new_ashp_cap_hook = '''        if int(_TUNE["ashp_online_cap_v1"]) and self.is_ashp and self.step_count >= 1 and self.last_water_sp_cmd is not None:
            _prev_qr_ashp = float(np.sum(self.hist_km1["q_rh"])) if self.hist_km1 is not None else 0.0
            _tw_gap = float(self.last_water_sp_cmd) - float(water_temp_now)
            if _tw_gap > 1.5 and _prev_qr_ashp > 60000.0:
                self._ashp_cap_est_w = 0.70 * self._ashp_cap_est_w + 0.30 * _prev_qr_ashp
                self._ashp_tw_cap_k = float(
                    np.clip(0.50 * water_temp_now + 0.50 * self._ashp_tw_cap_k, self.water_min + 5.0, self.water_max)
                )
            elif _tw_gap < 0.5:
                self._ashp_tw_cap_k = min(float(self.water_max), self._ashp_tw_cap_k + 1.5)

        self._hour_f = hour_f
        if int(_TUNE["use_ml_oat"]) and int(_TUNE["oat_online_adapt"]):
            self._update_oat_online_adapt(oat_k)
        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):'''
    src = _replace_once(src, old_ashp_cap_hook, new_ashp_cap_hook, "ashp_online_cap_v1")

    # 7. Stage 1: OAT 12h Ridge Forecaster + Mahalanobis Gate + Online Recursive Bias Adapt
    old_fc_oat = '''    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal OAT forecast blending damped short-term slope and 24-hour diurnal cycle."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        if len(self.oat_hist_24h) >= 288:
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta = trend_delta
        return oat_now + np.clip(delta, -max_delta, max_delta)'''

    new_fc_oat = '''    def _build_oat_feat(self, oat_now: float, oat_m: dict[str, Any]) -> np.ndarray:
        h = np.asarray(self.oat_hist_24h, dtype=np.float64)
        win_288 = h[-288:]
        mean_24 = float(np.mean(win_288))
        std_24 = float(np.std(win_288))
        yb = float(h[-289])
        hod_rad = ((self._hour_f % 24.0) / 24.0) * (2.0 * math.pi)
        hz_list = oat_m.get("horizons", _OAT_XP[1:])
        return np.array(
            [
                oat_now - float(h[-4]),
                oat_now - float(h[-13]),
                oat_now - float(h[-37]),
                oat_now - float(h[-73]),
                oat_now - mean_24,
                std_24,
                *[float(h[-289 + int(hz)]) - yb for hz in hz_list],
                math.sin(hod_rad),
                math.cos(hod_rad),
                math.sin(2.0 * hod_rad),
                math.cos(2.0 * hod_rad),
            ],
            dtype=np.float64,
        )

    def _update_oat_online_adapt(self, oat_now: float) -> None:
        oat_m = _V4_ML_MODELS.get("oat")
        if oat_m is None or oat_m.get("kind", "none") == "none" or len(self.oat_hist_24h) < 289:
            return
        beta = float(_TUNE["oat_adapt_beta"])
        targets_h = (3, 12, 36)
        for j, h_step in enumerate(targets_h):
            rec = self._oat_fc_ring.pop(self.step_count - h_step, None)
            if rec is not None:
                err = float(np.clip(oat_now - float(rec[j]), -3.0, 3.0))
                self._oat_adapt_bias[j] = (1.0 - beta) * self._oat_adapt_bias[j] + beta * err
        x = self._build_oat_feat(oat_now, oat_m)
        pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
        hz_list = oat_m.get("horizons", _OAT_XP[1:])
        xp = np.concatenate([[0.0], hz_list])
        raw_3 = oat_now + np.interp(targets_h, xp, np.concatenate(([0.0], pred_h)))
        self._oat_fc_ring[self.step_count] = raw_3
        stale_keys = [k for k in self._oat_fc_ring if k < self.step_count - 40]
        for k in stale_keys:
            self._oat_fc_ring.pop(k, None)

    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal OAT forecast: ML 12h Ridge + Mahalanobis + online bias adapt, else diurnal."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        if len(self.oat_hist_24h) >= 288:
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta_phys = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta_phys = trend_delta

        oat_m = _V4_ML_MODELS.get("oat")
        if (
            int(_TUNE["use_ml_oat"])
            and oat_m is not None
            and oat_m.get("kind", "none") != "none"
            and len(self.oat_hist_24h) >= 289
        ):
            x = self._build_oat_feat(oat_now, oat_m)
            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
            hz_list = oat_m.get("horizons", _OAT_XP[1:])
            if int(_TUNE["oat_online_adapt"]):
                b3, b12, b36 = self._oat_adapt_bias
                bias_h = np.interp(
                    hz_list,
                    np.array([0.0, 3.0, 12.0, 36.0, 144.0], dtype=np.float64),
                    np.array([0.0, b3, b12, b36, 0.35 * b36], dtype=np.float64),
                )
                pred_h = pred_h + bias_h
            xp = np.concatenate([[0.0], hz_list])
            delta_ml = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))
            if int(_TUNE["oat_maha_gate"]):
                g_oat = float(_maha_gate(x, oat_m, float(_TUNE["oat_maha_tau"]), float(_TUNE["oat_maha_kappa"])))
                delta = g_oat * delta_ml + (1.0 - g_oat) * delta_phys
            else:
                delta = delta_ml
        else:
            delta = delta_phys
        return oat_now + np.clip(delta, -max_delta, max_delta)'''
    src = _replace_once(src, old_fc_oat, new_fc_oat, "forecast_oat_seq")

    old_daymax = '''        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )'''
    new_daymax = '''        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )
        if (
            int(_TUNE["use_ml_oat"])
            and int(_TUNE["use_ml_oat12_daymax"])
            and len(self.oat_hist_24h) >= 289
        ):
            oat_fc12 = self._forecast_oat_seq(oat_k, 144, max_delta=12.0)
            if len(oat_fc12) > 0:
                oat_day_max = max(oat_k, 0.5 * oat_day_max + 0.5 * float(np.max(oat_fc12)))'''
    src = _replace_once(src, old_daymax, new_daymax, "oat_day_max")

    # 8. Stage 2: Day-1 3R3C Thermal Prior + Mahalanobis Gate + Precision Fusion with uext_id_v9
    old_prior_hook = '''        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):
            hvac_ran = bool(np.any(self.prev_ahu_on > 0)) or (
                self.hist_km1 is not None and float(np.sum(self.hist_km1["q_rh"])) > 20.0
            )
            if hvac_ran:
                if len(self._fd_ta) >= 6:
                    self._run_uext_free_drift_id()
                else:
                    self._fd_aborted = True
                self._fd_done = True
            else:
                self._fd_ta.append(t_meas.copy())
                self._fd_oat.append(float(oat_k))
                if len(self._fd_ta) >= 13:
                    self._run_uext_free_drift_id()
                    self._fd_done = True'''

    new_prior_hook = old_prior_hook + '''

        if self.step_count <= 12:
            self._prior_ta_hist.append(t_meas.copy())
            self._prior_oat_hist.append(float(oat_k))
            _prior_m = _V4_ML_MODELS.get("prior") if int(_TUNE["use_ml_prior_v4"]) else None
            _p_step_tgt = int(_prior_m.get("step", 12)) if (_prior_m is not None and _prior_m.get("kind", "none") != "none") else 12
            if (
                self.step_count == _p_step_tgt
                and (not self._prior_applied)
                and int(_TUNE["use_ml_prior_v4"])
                and _prior_m is not None
                and _prior_m.get("kind", "none") != "none"
                and len(self._prior_ta_hist) >= 2
                and self.num_zones > 0
            ):
                ta_h = np.asarray(self._prior_ta_hist, dtype=np.float64)
                oat_h = np.asarray(self._prior_oat_hist, dtype=np.float64)
                d_ta = np.diff(ta_h, axis=0)
                mean_dt = np.clip(np.mean(d_ta, axis=0), -2.0, 2.0)
                std_dt = np.clip(np.std(d_ta, axis=0), 0.0, 2.0)
                gap_oat = np.maximum(np.abs(np.mean(ta_h, axis=0) - float(np.mean(oat_h))), 1.0)
                dt_per_doat = np.clip((ta_h[-1] - ta_h[0]) / gap_oat, -2.0, 2.0)
                x_p = np.column_stack(
                    [
                        np.log1p(np.maximum(self.zone_area, 1.0) / 50.0),
                        self._ext_ratio,
                        self._int_ratio,
                        np.full(self.num_zones, float(self._num_floors) / 4.0, dtype=np.float64),
                        np.full(self.num_zones, float(self.num_zones) / 50.0, dtype=np.float64),
                        mean_dt,
                        dt_per_doat,
                        std_dt,
                    ]
                ).astype(np.float64)
                clip_p = float(_prior_m.get("clip", 0.35))
                pred_p = np.asarray(
                    _ml_predict(x_p, _prior_m, clip_min=-clip_p, clip_max=clip_p),
                    dtype=np.float64,
                )
                if pred_p.ndim == 2 and pred_p.shape[1] == 2:
                    if int(_TUNE["prior_maha_gate"]):
                        g_ood = np.asarray(
                            _maha_gate(x_p, _prior_m, float(_TUNE["prior_maha_tau"]), float(_TUNE["prior_maha_kappa"])),
                            dtype=np.float64,
                        )
                        pred_p = pred_p * g_ood[:, None]
                    fd_ok = bool(int(_TUNE["uext_id_v9"])) and self._fd_done and (not self._fd_aborted)
                    if not int(_TUNE["prior_cmass_only"]):
                        if fd_ok:
                            if int(_TUNE["prior_fuse_fd"]):
                                du_rel = 0.50 * (pred_p[:, 0] - float(np.mean(pred_p[:, 0])))
                                mult_u = np.exp(np.clip(du_rel, -clip_p, clip_p))
                                self.u_ext = np.clip(self.u_ext * mult_u, self.u_ext_min, self.u_ext_max)
                                self.rls_theta[:, 2] = np.clip(
                                    self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]
                                )
                                self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()
                                self._rls_theta_geom[:, 2] = self.rls_theta0[:, 2].copy()
                        else:
                            mult_u = np.exp(pred_p[:, 0])
                            self.u_ext = np.clip(self.u_ext * mult_u, self.u_ext_min, self.u_ext_max)
                            self.rls_theta[:, 2] = np.clip(
                                self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]
                            )
                            self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()
                            self._rls_theta_geom[:, 2] = self.rls_theta0[:, 2].copy()
                    mult_c = np.exp(pred_p[:, 1])
                    self.c_mass = np.clip(self.c_mass * mult_c, self.c_mass_min, self.c_mass_max)
                    self._prior_applied = True'''
    src = _replace_once(src, old_prior_hook, new_prior_hook, "prior_v4_hook")

    # 9. Stage 3: Asymmetric Adaptive Conformal Inference (ACI) update in _observer_step + margins in _compute_step_context
    old_obs_err = '''        err_floor = float(_TUNE["err_floor"]) if int(_TUNE["tight_goal"]) else 0.04
        active_z = (g2 > 20.0) | (np.abs(h2["q_rh"]) > 200.0)
        self.err_ema = np.where(active_z, 0.90 * self.err_ema + 0.10 * np.abs(innov), self.err_ema)
        self.err_ema = np.clip(self.err_ema, err_floor, 1.2)'''

    new_obs_err = old_obs_err + '''
        if int(_TUNE["use_aci_margin"]) and self.num_zones > 0:
            s_lo = np.clip(-innov, -0.5, 2.0)
            s_hi = np.clip(innov, -0.5, 2.0)
            if self._aci_len >= 1:
                miss_lo = (s_lo > self._aci_last_lo_q).astype(np.float64)
                miss_hi = (s_hi > self._aci_last_hi_q).astype(np.float64)
                gam = float(_TUNE["aci_gamma"])
                a_tgt = self._aci_alpha_target
                self._aci_alpha_lo = np.where(
                    active_z,
                    np.clip(self._aci_alpha_lo + gam * (a_tgt - miss_lo), 0.01, 0.50),
                    self._aci_alpha_lo,
                )
                self._aci_alpha_hi = np.where(
                    active_z,
                    np.clip(self._aci_alpha_hi + gam * (a_tgt - miss_hi), 0.01, 0.50),
                    self._aci_alpha_hi,
                )
            if np.any(active_z):
                buf_cap = self._aci_buf_lo.shape[0]
                ptr = self._aci_ptr
                prev_ptr = (ptr - 1) % buf_cap
                prev_lo = self._aci_buf_lo[prev_ptr] if self._aci_len > 0 else np.zeros(self.num_zones, dtype=np.float64)
                prev_hi = self._aci_buf_hi[prev_ptr] if self._aci_len > 0 else np.zeros(self.num_zones, dtype=np.float64)
                self._aci_buf_lo[ptr] = np.where(active_z, s_lo, prev_lo)
                self._aci_buf_hi[ptr] = np.where(active_z, s_hi, prev_hi)
                self._aci_ptr = (ptr + 1) % buf_cap
                self._aci_len = min(buf_cap, self._aci_len + 1)'''
    src = _replace_once(src, old_obs_err, new_obs_err, "aci_observer_hook")

    old_margin_blk = '''        rho = np.clip(c_e_z / max(lam_c, 1e-6), 0.02, 0.46)
        z_q = np.clip(self._norm_ppf(1.0 - rho), 0.15, 1.80)
        margin_lo = np.clip(z_q * self.err_ema, float(_TUNE["margin_min"]), float(_TUNE["margin_max"]))
        margin_hi = margin_lo'''

    new_margin_blk = '''        rho = np.clip(c_e_z / max(lam_c, 1e-6), 0.02, 0.46)
        self._aci_alpha_target = np.clip(rho, 0.03, 0.35)
        z_q = np.clip(self._norm_ppf(1.0 - rho), 0.15, 1.80)
        margin_lo = np.clip(z_q * self.err_ema, float(_TUNE["margin_min"]), float(_TUNE["margin_max"]))
        margin_hi = margin_lo
        if int(_TUNE["use_aci_margin"]) and self._aci_len >= 12 and self.num_zones > 0:
            l_act = self._aci_len
            m_min_v = float(_TUNE["margin_min"])
            m_max_v = float(_TUNE["margin_max"])
            s_lo_sorted = np.sort(self._aci_buf_lo[:l_act], axis=0)
            s_hi_sorted = np.sort(self._aci_buf_hi[:l_act], axis=0)
            idx_lo = np.clip(np.ceil((1.0 - self._aci_alpha_lo) * (l_act - 1)).astype(np.intp), 0, l_act - 1)
            idx_hi = np.clip(np.ceil((1.0 - self._aci_alpha_hi) * (l_act - 1)).astype(np.intp), 0, l_act - 1)
            q_lo_aci = np.clip(np.take_along_axis(s_lo_sorted, idx_lo[None, :], axis=0)[0], m_min_v, m_max_v)
            q_hi_aci = np.clip(np.take_along_axis(s_hi_sorted, idx_hi[None, :], axis=0)[0], m_min_v, m_max_v)
            self._aci_last_lo_q = q_lo_aci
            self._aci_last_hi_q = q_hi_aci
            blend_aci = float(np.clip(_TUNE["aci_blend"], 0.0, 1.0))
            if int(_TUNE["aci_safe_cold"]) and oat_k < float(band_lo.mean()) - 2.0:
                margin_lo = np.maximum(margin_lo, (1.0 - blend_aci) * margin_lo + blend_aci * q_lo_aci)
            else:
                margin_lo = (1.0 - blend_aci) * margin_lo + blend_aci * q_lo_aci
            margin_hi = (1.0 - blend_aci) * margin_hi + blend_aci * q_hi_aci'''
    src = _replace_once(src, old_margin_blk, new_margin_blk, "aci_margin_hook")

    # 10. Stage 4: Ensemble Deconfounded Terminal Value + Conditional DFL 3R3C Residual
    old_res_method = '''    def _future_tariff_seq('''
    new_res_method = '''    def _mild_ashp_gate(self, oat_k: float, c_lo: float, c_hi: float) -> float:
        if self.is_ashp:
            return 0.0
        if oat_k <= c_lo - 8.0 or oat_k >= c_hi + 3.0:
            return 1.0
        if oat_k < c_lo - 2.0:
            return float(np.clip((c_lo - 2.0 - oat_k) / 6.0, 0.0, 1.0))
        if oat_k > c_hi:
            return float(np.clip((oat_k - c_hi) / 3.0, 0.0, 1.0))
        return 0.0

    def _predict_ml_res(
        self,
        zi: np.ndarray | None,
        ta: np.ndarray,
        tm: np.ndarray,
        te: np.ndarray,
        oat: float,
        ta_full: np.ndarray,
        g_air: np.ndarray,
        q_rh: np.ndarray,
        k_base: np.ndarray,
        is_comf: bool,
        hour_f: float,
        d_ta_prev: np.ndarray,
        off_z: np.ndarray,
        err_ema_z: np.ndarray,
    ) -> np.ndarray:
        """Pure-NumPy DFL 3R3C residual prediction with Mahalanobis & mild/ASHP gate."""
        res_m = _V4_ML_MODELS.get("residual")
        alpha = float(_TUNE["res_alpha"])
        if (
            not int(_TUNE["use_ml_res_dfl"])
            or alpha <= 0.0
            or res_m is None
            or res_m.get("kind", "none") == "none"
            or len(ta) == 0
        ):
            return np.zeros(len(ta), dtype=np.float64)
        g_mild = self._mild_ashp_gate(oat, float(self.comfort_window[0]), float(self.comfort_window[1]))
        if g_mild <= 1e-6:
            return np.zeros(len(ta), dtype=np.float64)
        adj_rows = self.adj_g if zi is None else self.adj_g[zi]
        adj_s = np.sum(adj_rows, axis=1)
        t_nbr = np.where(adj_s > 1e-6, (adj_rows @ ta_full) / np.maximum(adj_s, 1e-6), ta)
        ext_r = self._ext_ratio if zi is None else self._ext_ratio[zi]
        int_r = self._int_ratio if zi is None else self._int_ratio[zi]
        hod_rad = (float(hour_f) / 24.0) * (2.0 * math.pi)
        n_loc = len(ta)
        X = np.column_stack(
            [
                (ta - tm) / 5.0,
                (ta - te) / 10.0,
                (ta - float(oat)) / 20.0,
                (ta - t_nbr) / 5.0,
                ext_r,
                int_r,
                np.clip(g_air / np.maximum(k_base, 1.0), 0.0, 5.0),
                np.clip(q_rh / np.maximum(k_base * 5.0, 1.0), 0.0, 3.0),
                np.full(n_loc, 1.0 if is_comf else 0.0, dtype=np.float64),
                np.clip(off_z / 72.0, 0.0, 2.0),
                np.clip(err_ema_z, 0.0, 1.5),
                np.full(n_loc, math.sin(hod_rad), dtype=np.float64),
                np.full(n_loc, math.cos(hod_rad), dtype=np.float64),
                np.clip(d_ta_prev, -3.0, 3.0) / 2.0,
            ]
        )
        clip_r = float(res_m.get("clip", 0.30))
        pred = _ml_predict(X, res_m, clip_min=-clip_r, clip_max=clip_r)
        if int(_TUNE["res_maha_gate"]):
            g_maha = np.asarray(_maha_gate(X, res_m, float(_TUNE["res_maha_tau"]), float(_TUNE["res_maha_kappa"])), dtype=np.float64)
            pred = pred * g_maha
        return alpha * g_mild * pred

    def _future_tariff_seq('''
    src = _replace_once(src, old_res_method, new_res_method, "res_method")

    old_obs_res = '''        innov = np.clip(t_meas - ta_pred, -6.0, 6.0)'''
    new_obs_res = '''        if int(_TUNE["use_ml_res_dfl"]) and "te_est" in h2:
            ta_pred = ta_pred + self._predict_ml_res(
                None, x_prev_air, x_prev_mass, h2["te_est"], h2["oat"], x_prev_air,
                g2, h2["q_rh"], k_base, h2["is_comf"], h2["hour_f"],
                h2["d_ta_prev"], h2["off_z"], self.err_ema,
            )
        innov = np.clip(t_meas - ta_pred, -6.0, 6.0)'''
    src = _replace_once(src, old_obs_res, new_obs_res, "obs_res_hook")

    old_opt_res = '''        n_z_vec = ca_dt * ta + g_m_eff_z * tm + q_ext_o0 + q_inter_z + q_int_z + q_bias_z'''
    new_opt_res = '''        q_ml_res_z = np.zeros(n_z, dtype=np.float64)
        if int(_TUNE["use_ml_res_dfl"]):
            d_ta_z = ta - self.prev_ta_res[z_idx]
            dt_res_z = self._predict_ml_res(
                z_idx, ta, tm, self.te_est[z_idx], oat_k, self.t_air_est,
                self.prev_zone_f_act[z_idx] * AIR_RHO_CP, np.zeros(n_z, dtype=np.float64),
                k_base_z, comfort_end, ctx["hour_f"], d_ta_z,
                np.full(n_z, self.off_steps_ahu[a_idx]), self.err_ema[z_idx],
            )
            q_ml_res_z = k_base_z * dt_res_z
        n_z_vec = ca_dt * ta + g_m_eff_z * tm + q_ext_o0 + q_inter_z + q_int_z + q_bias_z + q_ml_res_z'''
    src = _replace_once(src, old_opt_res, new_opt_res, "opt_res_hook")

    old_val_hook = '''            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            total_fut -= val_bank'''
    new_val_hook = old_val_hook + '''

            val_m = _V4_ML_MODELS.get("value")
            if (
                int(_TUNE["use_ml_val_v4"])
                and float(_TUNE["val_alpha"]) > 0.0
                and m_cnt > 1
                and val_m is not None
                and val_m.get("kind", "none") == "ensemble_mlp"
            ):
                c_lo_m = float(lo.mean())
                c_hi_m = float(hi.mean())
                g_mild_v = self._mild_ashp_gate(oat_end, c_lo_m, c_hi_m) if int(_TUNE["val_gate_mild"]) else 1.0
                if g_mild_v > 1e-6:
                    ta_mean_z = ta.mean(0)
                    te_m = float(te_z.mean()) if te_z is not None else float(ta_mean_z.mean())
                    oat_fc_long = self._forecast_oat_seq(oat_end, 72, max_delta=12.0)
                    ua_tau_m = float(np.mean(u_ext_z / np.maximum(ca_dt, 1.0)))
                    e_bk_h = float(np.sum(ca_dt * np.clip(ta_mean_z - c_lo_m, 0.0, 2.5)))
                    e_bk_c = float(np.sum(ca_dt * np.clip(c_hi_m - ta_mean_z, 0.0, 2.5)))
                    tm_means = tm.mean(1)
                    tm_ref_m = float(tm_ref_z.mean())
                    base_feat = np.array(
                        [
                            float(np.mean(ta_mean_z - c_lo_m)) / 5.0,
                            float(np.min(ta_mean_z - c_lo_m)) / 5.0,
                            float(np.max(ta_mean_z - c_hi_m)) / 5.0,
                            (tm_ref_m - c_lo_m) / 5.0,
                            (te_m - c_lo_m) / 10.0,
                            (oat_end - c_lo_m) / 20.0,
                            (float(oat_fc_long[23]) - oat_end) / 10.0,
                            (float(oat_fc_long[71]) - oat_end) / 10.0,
                            (oat_day_max - c_lo_m) / 20.0,
                            float(rem_occ_steps - n_roll) / 156.0,
                            0.0,
                            0.0,
                            we_end * 1e6,
                            wh_end * 1e6,
                            ua_tau_m,
                            e_bk_h * wh_end,
                            e_bk_c * (we_end / 3.5),
                            float(self._k_ahus),
                        ],
                        dtype=np.float64,
                    )
                    X_cand = np.broadcast_to(base_feat, (m_cnt, 18)).copy()
                    X_cand[:, 3] = (tm_means - c_lo_m) / 5.0
                    v_ref, _ = _ml_ensemble_predict(base_feat, val_m)
                    v_cand, std_cand = _ml_ensemble_predict(X_cand, val_m)
                    g_unc = 1.0 / (1.0 + float(_TUNE["val_unc_k"]) * std_cand)
                    g_maha = (
                        np.asarray(_maha_gate(X_cand, val_m, float(_TUNE["val_maha_tau"]), float(_TUNE["val_maha_kappa"])), dtype=np.float64)
                        if int(_TUNE["val_maha_gate"])
                        else 1.0
                    )
                    dv_slab = np.clip(v_cand - v_ref, -0.05, 0.05)
                    total_fut += float(_TUNE["val_alpha"]) * g_mild_v * g_unc * g_maha * dv_slab'''
    src = _replace_once(src, old_val_hook, new_val_hook, "val_v4_hook")

    old_hist_km1 = '''        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
        }'''
    new_hist_km1 = '''        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
            "te_est": self.te_est.copy(),
            "is_comf": comfort_now,
            "hour_f": hour_f,
            "d_ta_prev": self.t_air_est - self.prev_ta_res,
            "off_z": self.off_steps_ahu[self._z_ahu_idx].copy(),
        }
        self.off_steps_ahu = np.where(self.prev_ahu_on == 0, self.off_steps_ahu + 1.0, 0.0)
        self.prev_ta_res = self.t_air_est.copy()'''
    src = _replace_once(src, old_hist_km1, new_hist_km1, "hist_km1_ext")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    imports = check_ast_imports(out_path)
    print(f"Built {out_path} ({len(src.splitlines())} lines, imports={imports})", flush=True)
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Offline ML + Physics EMPC v_4.py")
    p.add_argument("--base", type=Path, default=BASE_V9_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--ml-bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    p.add_argument("--flag-overrides", type=str, default="{}")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = json.loads(args.flag_overrides) if args.flag_overrides.strip() else {}
    build_v4(
        base_path=args.base,
        out_path=args.out,
        bundle_path=args.ml_bundle if args.ml_bundle.exists() else None,
        flag_overrides=overrides,
    )


if __name__ == "__main__":
    main()
