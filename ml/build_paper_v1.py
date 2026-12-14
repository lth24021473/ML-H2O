"""Build clean, reproducible 4-Layer Paper Unified BMS submission (`ver_1_paper.py`).

Base policy: `submissions/Physics-based Adaptive EMPC/v_9.py` (100% pure physics, 0 ML/RL).
Embedded artifacts (optional, pure-NumPy, reproducible from surviving repo scripts):
  - `ml/artifacts/paper_v1_ml.json` (OAT 12h Ridge + Clean 3R3C Day-1 Prior Ridge)
  - `ml/artifacts/paper_v1_rl_critic.json` (5-seed Ensemble Deconfounded IQL Critic)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ARTIFACTS_DIR

BASE_V9_PATH = PROJECT_ROOT / "submissions" / "Physics-based Adaptive EMPC" / "v_9.py"
DEFAULT_OUT_PATH = PROJECT_ROOT / "submissions" / "Paper Unified BMS" / "ver_1_paper.py"
DEFAULT_ML_JSON = ARTIFACTS_DIR / "paper_v1_ml.json"
DEFAULT_RL_JSON = ARTIFACTS_DIR / "paper_v1_rl_critic.json"

# Default Paper 4-layer flags (updated step-by-step via CLI overrides / ablation winners)
PAPER_DEFAULT_FLAGS: dict[str, int | float] = {
    # Layer 1: BIM Spatial Abstraction + IoT Sensor Guard
    "bim_vav_cap_v1": 0,
    "sensor_guard_v1": 0,
    # Layer 2: 3R3C Observer + ASHP Online Cap + Reproducible Offline ML
    "ashp_online_cap_v1": 0,
    "use_ml_oat": 0,
    "use_ml_oat12_daymax": 0,
    "use_ml_prior_paper": 0,
    "prior_ood_gate_v1": 0,
    # Layer 3: Bi-Level 15-min LP/DP Planner + Reproducible IQL Critic
    "bilevel_lp_v1": 0,
    "use_rl_critic_paper": 0,
    "rl_critic_alpha": 0.25,
    "rl_unc_k": 1.5,
    "rl_macro_steps": 3,
    "critic_fast_v1": 1,
    "critic_gate_mild": 1,
    "critic_ashp_off_v1": 1,
    # Layer 4: Lower-Level Part-Load DCV
    "partload_dcv_v1": 0,
}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise ValueError(f"Anchor {label!r}: expected 1 match, got {cnt}")
    return src.replace(old, new, 1)


def _load_ml_bundle(ml_json: Path | None) -> tuple[dict, dict]:
    if ml_json is None or not ml_json.exists():
        return {"oat": {"kind": "none"}, "prior_3r3c": {"kind": "none"}}, {"source": "none"}
    data = json.loads(ml_json.read_text(encoding="utf-8"))
    models = {
        "oat": data.get("oat", {"kind": "none"}),
        "prior_3r3c": data.get("prior_3r3c", {"kind": "none"}),
    }
    return models, data.get("manifest", {"source": str(ml_json.name)})


def _load_rl_bundle(rl_json: Path | None) -> tuple[dict, dict]:
    if rl_json is None or not rl_json.exists():
        return {"critic_ens": {"kind": "none", "out_dim": 1}}, {"source": "none"}
    data = json.loads(rl_json.read_text(encoding="utf-8"))
    critic_ens = data.get("critic_ens", {"kind": "none", "out_dim": 1})
    return {"critic_ens": critic_ens}, data.get("manifest", {"source": str(rl_json.name)})


def build_paper_v1(
    base_path: Path = BASE_V9_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    ml_json: Path | None = DEFAULT_ML_JSON,
    rl_json: Path | None = DEFAULT_RL_JSON,
    flag_overrides: dict[str, int | float] | None = None,
) -> Path:
    src = base_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    ml_models, ml_manifest = _load_ml_bundle(ml_json)
    rl_models, rl_manifest = _load_rl_bundle(rl_json)

    flags = dict(PAPER_DEFAULT_FLAGS)
    if flag_overrides:
        for k, v in flag_overrides.items():
            flags[k] = v

    ml_raw_str = json.dumps(ml_models, separators=(",", ":"))
    rl_raw_str = json.dumps(rl_models, separators=(",", ":"))

    prior_m = ml_models.get("prior_3r3c", {})
    prior_mean = prior_m.get("x_mean", [0.0] * 8)
    prior_std = prior_m.get("x_std", [1.0] * 8)

    provenance_header = f'''"""Paper-Unified 4-Layer BIM-Informed Bi-Level Adaptive BMS (ver_1_paper).

Provenance & Reproducibility Manifest:
  - Base physics core : submissions/Physics-based Adaptive EMPC/v_9.py (v_9_plus, 0 ML/RL)
  - Builder script    : ml/build_paper_v1.py
  - Offline ML source : ml/collect_data.py (--oat-only) + ml/train_oat.py + ml/train_paper_ml.py
  - Offline ML meta   : {json.dumps(ml_manifest, separators=(",", ":"))}
  - Offline RL source : ml/train_paper_rl.py (pure-NumPy 5-seed Ensemble Deconfounded IQL Critic)
  - Offline RL meta   : {json.dumps(rl_manifest, separators=(",", ":"))}
  - Holdout policy    : ZERO overlap with building_train_7, building_train_8, ml/gen_scenarios, minneapolis
"""
'''

    # 1. Prepend provenance docstring & add optional scipy.optimize.linprog import
    src = provenance_header + src
    src = _replace_once(
        src,
        """try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None""",
        """try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None
try:
    from scipy.optimize import linprog as _scipy_linprog
except ImportError:
    _scipy_linprog = None""",
        "scipy_imports",
    )

    # 2. Insert pure-NumPy ML & RL helpers + Paper flags + VER1_TUNE loader
    paper_helpers_block = f'''_OAT_XP = np.array([0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0], dtype=np.float64)
_PAPER_ML_RAW_JSON = {ml_raw_str!r}
_PAPER_RL_RAW_JSON = {rl_raw_str!r}
_PRIOR_PAPER_X_MEAN = np.array({json.dumps(prior_mean)}, dtype=np.float64)
_PRIOR_PAPER_X_STD = np.maximum(np.array({json.dumps(prior_std)}, dtype=np.float64), 1e-6)


def _prep_ml_models(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {{}}
    for name, m in raw.items():
        if not isinstance(m, dict):
            out[name] = {{"kind": "none"}}
            continue
        kind = m.get("kind", "none")
        d = dict(m)
        if kind == "ridge":
            d["W"] = np.ascontiguousarray(d["W"], dtype=np.float64)
            d["b"] = np.ascontiguousarray(d["b"], dtype=np.float64)
        elif kind == "mlp":
            d["x_mean"] = np.ascontiguousarray(d["x_mean"], dtype=np.float64)
            d["x_scale"] = np.maximum(np.ascontiguousarray(d["x_scale"], dtype=np.float64), 1e-12)
            d["weights"] = [np.ascontiguousarray(w, dtype=np.float64) for w in d["weights"]]
            d["biases"] = [np.ascontiguousarray(b, dtype=np.float64) for b in d["biases"]]
        if "horizons" in d:
            d["horizons"] = np.asarray(d["horizons"], dtype=np.float64)
        out[name] = d
    return out


def _ml_predict(
    x: np.ndarray,
    model: dict[str, Any],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray | float:
    kind = model.get("kind", "none")
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[None, :] if is_1d else arr
    if kind == "ridge":
        out = x2 @ model["W"].T + model["b"][None, :]
    elif kind == "mlp":
        h = (x2 - model["x_mean"][None, :]) / model["x_scale"][None, :]
        weights = model["weights"]
        biases = model["biases"]
        for i in range(len(weights) - 1):
            h = np.tanh(h @ weights[i] + biases[i][None, :])
        out = h @ weights[-1] + biases[-1][None, :]
    else:
        out = np.zeros((x2.shape[0], 1), dtype=np.float64)
    if clip_min is not None or clip_max is not None:
        out = np.clip(out, -1.0e12 if clip_min is None else clip_min, 1.0e12 if clip_max is None else clip_max)
    if out.shape[1] == 1:
        out = out[:, 0]
    return out[0] if is_1d else out


def _prep_rl_ensemble(model: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(model, dict):
        return {{"kind": "none", "out_dim": 1}}
    kind = model.get("kind", "none")
    d = dict(model)
    if kind == "rl_mlp":
        d["x_mean"] = np.ascontiguousarray(d["x_mean"], dtype=np.float64)
        d["x_scale"] = np.maximum(np.ascontiguousarray(d["x_scale"], dtype=np.float64), 1e-12)
        d["weights"] = [np.ascontiguousarray(w, dtype=np.float64) for w in d["weights"]]
        d["biases"] = [np.ascontiguousarray(b, dtype=np.float64) for b in d["biases"]]
        return d
    if kind == "rl_ensemble" and d.get("models"):
        prepped = [_prep_rl_ensemble(m) for m in d["models"]]
        d["models"] = prepped
        dims0 = [w.shape for w in prepped[0]["weights"]]
        act0 = prepped[0].get("output_activation", "linear")
        if all([w.shape for w in m["weights"]] == dims0 and m.get("output_activation", "linear") == act0 for m in prepped):
            d["_batched"] = True
            d["_xm3"] = np.ascontiguousarray(np.stack([m["x_mean"] for m in prepped], axis=0)[:, None, :])
            d["_xs3"] = np.ascontiguousarray(np.stack([m["x_scale"] for m in prepped], axis=0)[:, None, :])
            n_l = len(prepped[0]["weights"])
            d["_w3"] = [np.ascontiguousarray(np.stack([m["weights"][i] for m in prepped], axis=0)) for i in range(n_l)]
            d["_b3"] = [np.ascontiguousarray(np.stack([m["biases"][i] for m in prepped], axis=0)[:, None, :]) for i in range(n_l)]
            d["_out_act"] = act0
        return d
    return {{"kind": "none", "out_dim": int(d.get("out_dim", 1))}}


def _rl_ens_forward(x: np.ndarray, ensemble: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[None, :] if is_1d else arr
    kind = ensemble.get("kind", "none") if isinstance(ensemble, dict) else "none"
    if kind == "rl_mlp":
        h = (x2 - ensemble["x_mean"][None, :]) / ensemble["x_scale"][None, :]
        weights = ensemble["weights"]
        biases = ensemble["biases"]
        for i in range(len(weights) - 1):
            h = np.tanh(h @ weights[i] + biases[i][None, :])
        out = h @ weights[-1] + biases[-1][None, :]
        if ensemble.get("output_activation", "linear") == "tanh":
            out = np.tanh(out)
        if out.shape[1] == 1:
            out = out[:, 0]
        zeros = np.zeros_like(out)
        return (out[0], zeros[0]) if is_1d else (out, zeros)
    if kind == "rl_ensemble" and ensemble.get("_batched"):
        h = (x2[None, :, :] - ensemble["_xm3"]) / ensemble["_xs3"]
        w3 = ensemble["_w3"]
        b3 = ensemble["_b3"]
        for i in range(len(w3) - 1):
            h = np.tanh(h @ w3[i] + b3[i])
        out = h @ w3[-1] + b3[-1]
        if ensemble.get("_out_act", "linear") == "tanh":
            out = np.tanh(out)
        if out.shape[2] == 1:
            out = out[:, :, 0]
        mean_out = np.mean(out, axis=0)
        std_out = np.std(out, axis=0)
        return (mean_out[0], std_out[0]) if is_1d else (mean_out, std_out)
    models = ensemble.get("models") if (kind == "rl_ensemble" and isinstance(ensemble, dict)) else None
    if not models:
        out_dim = int(ensemble.get("out_dim", 1)) if isinstance(ensemble, dict) else 1
        z = np.zeros(x2.shape[0], dtype=np.float64) if out_dim == 1 else np.zeros((x2.shape[0], out_dim), dtype=np.float64)
        return (z[0], z[0]) if is_1d else (z, z)
    preds = []
    for m in models:
        p_m, _ = _rl_ens_forward(x2, m)
        preds.append(p_m)
    stack = np.stack(preds, axis=0)
    mean_out = np.mean(stack, axis=0)
    std_out = np.std(stack, axis=0)
    return (mean_out[0], std_out[0]) if is_1d else (mean_out, std_out)


def _extract_ahu_rl_state_paper(
    ta: np.ndarray,
    tm: np.ndarray,
    te: np.ndarray,
    err_ema: np.ndarray,
    u_ext: np.ndarray,
    c_mass: np.ndarray,
    ext_ratio: np.ndarray,
    c_lo: float,
    c_hi: float,
    oat_k: float,
    d_oat_1h: float,
    d_oat_4h: float,
    d_oat_12h: float,
    oat_day_max: float,
    oat_span24: float,
    hour_f: float,
    day_i: int,
    is_weekday: bool,
    comfort_now: bool,
    mins_to_next_shift: float,
    rem_occ_steps: float,
    w_elec_now: float,
    w_elec_peak: float,
    water_temp_now: float,
    is_ashp: bool,
    off_steps_ahu: float,
    p_occ: float,
) -> np.ndarray:
    """Build scale-free 30-D per-AHU RL belief state vector in pure NumPy."""
    if len(ta) == 0:
        return np.zeros(30, dtype=np.float64)
    ta_mean = float(np.mean(ta))
    ta_min = float(np.min(ta))
    ta_max = float(np.max(ta))
    tm_mean = float(np.mean(tm))
    te_mean = float(np.mean(te))
    err_mean = float(np.mean(err_ema))
    cm_dt = np.maximum(c_mass / DT_SEC, 1.0)
    ua_cm = float(np.mean(u_ext / cm_dt)) * 10.0
    ext_r = float(np.mean(ext_ratio))
    hod_rad = (float(hour_f) / 24.0) * (2.0 * math.pi)
    vent_h = min(max(0.30 * max(0.0, ta_mean - oat_k) / max(3.0, 308.15 - ta_mean), 0.0), 3.0) / 3.0
    vent_c = min(max(0.30 * max(0.0, oat_k - ta_mean) / max(3.0, ta_mean - 286.0), 0.0), 2.0) / 2.0
    vf_now = 1.0 + 0.30 * max(0.0, oat_k - c_hi) / 11.0
    vf_pk = 1.0 + 0.30 * max(0.0, oat_day_max - c_hi) / 11.0
    precool_adv = min(max((w_elec_peak * vf_pk) / max(w_elec_now * vf_now, 1e-12) - 1.0, -1.0), 2.0)
    if day_i == 0:
        dow_reg = -1.0
    elif day_i == 4:
        dow_reg = 1.0
    elif day_i >= 5:
        dow_reg = 0.5
    else:
        dow_reg = 0.0
    feat = np.array(
        [
            (ta_mean - c_lo) / 5.0,
            (ta_min - c_lo) / 5.0,
            (ta_max - c_hi) / 5.0,
            (tm_mean - c_lo) / 5.0,
            (te_mean - c_lo) / 10.0,
            (ta_max - ta_min) / 5.0,
            err_mean / 0.5,
            (oat_k - c_lo) / 20.0,
            d_oat_1h / 10.0,
            d_oat_4h / 10.0,
            d_oat_12h / 10.0,
            (oat_day_max - c_lo) / 20.0,
            oat_span24 / 10.0,
            math.sin(hod_rad),
            math.cos(hod_rad),
            1.0 if is_weekday else 0.0,
            1.0 if comfort_now else 0.0,
            mins_to_next_shift / 720.0,
            rem_occ_steps / 156.0,
            w_elec_peak / max(w_elec_now, 1e-12) - 1.0,
            ua_cm,
            ext_r,
            (water_temp_now - 310.0) / 40.0,
            1.0 if is_ashp else 0.0,
            min(float(off_steps_ahu), 24.0) / 12.0,
            float(p_occ),
            vent_h,
            vent_c,
            precool_adv,
            dow_reg,
        ],
        dtype=np.float64,
    )
    feat = np.nan_to_num(feat, nan=0.0, posinf=5.0, neginf=-5.0)
    return np.clip(feat, -5.0, 5.0)


_PAPER_ML_MODELS = _prep_ml_models(json.loads(_PAPER_ML_RAW_JSON))
_PAPER_RL_MODELS = {{k: _prep_rl_ensemble(v) for k, v in json.loads(_PAPER_RL_RAW_JSON).items()}}
'''

    src = _replace_once(
        src,
        "PRE_POST_HORIZON_STEPS = 18\n\n\n_TUNE_DEFAULTS = {",
        "PRE_POST_HORIZON_STEPS = 18\n\nASHP_MAX_CAPACITY_W = 180000.0\n\n" + paper_helpers_block + "\n_TUNE_DEFAULTS = {",
        "helpers_and_tune_start",
    )

    paper_flags_lines = "\n".join(
        f'    "{k}": {v!r},' for k, v in flags.items()
    )
    src = _replace_once(
        src,
        '''    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
}
try:
    _TUNE = dict(_TUNE_DEFAULTS)
    for _env_k in ("V9_PLUS_TUNE", "V9_TUNE"):
        _raw_v = os.environ.get(_env_k, "").strip()
        if _raw_v:
            _TUNE.update(json.loads(_raw_v))
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)''',
        f'''    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
    # --- Paper Unified 4-Layer Smart BMS Flags ---
{paper_flags_lines}
}}
try:
    _TUNE = dict(_TUNE_DEFAULTS)
    for _env_k in ("VER1_TUNE", "VER1_TUNE_JSON"):
        _raw_v = os.environ.get(_env_k, "").strip()
        if _raw_v:
            _TUNE.update(json.loads(_raw_v))
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)''',
        "tune_defaults_and_env",
    )

    # 3. Rename class docstring and name
    src = _replace_once(
        src,
        '''class TransferPolicy:
    """100% Pure-Physics Multi-Zone Graph 3R3C + Coil/Newsvendor/Adjoint EMPC (v9_plus)."""

    name = "v_9_plus"''',
        '''class TransferPolicy:
    """Paper-Unified 4-Layer BIM-Informed Bi-Level Adaptive BMS (ver_1_paper)."""

    name = "ver_1_paper"''',
        "class_name",
    )

    # 4. Initialize new state fields in __init__
    src = _replace_once(
        src,
        "        self._htc_cache: dict[str, Any] = {}",
        """        self._htc_cache: dict[str, Any] = {}
        self.off_steps_ahu = np.zeros(self.num_ahus, dtype=np.float64)
        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)
        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)
        self._num_floors = int(self.metadata.get("num_floors", 1))
        self._hour_f = 0.0
        self._prior_ta_hist: list[np.ndarray] = []
        self._prior_oat_hist: list[float] = []
        self._prior_applied = False
        self._ashp_cap_est_w = 400000.0
        self._ashp_tw_cap_k = float(self.water_max)
        self._bilevel_cache: dict[str, Any] = {}
        self._ext_critic_paper: dict[str, Any] | None = None
        self._ext_rl_bias: np.ndarray | None = None
        self._cached_crit_rl_states: np.ndarray | None = None
        self._last_rl_states: np.ndarray | None = None
        self._prev_rl_comfort_now = False
        self._rl_step_counter = 0
        self._last_critic_std = np.zeros(self.num_ahus, dtype=np.float64)""",
        "init_fields",
    )

    # 5. Layer 1 BIM summary & VAV cap detection
    src = _replace_once(
        src,
        '        self._vav_max_flow = self._detect_vav_max_flow() if int(_TUNE["dynamic_vav_cap_v9"]) else VAV_MAX_FLOW',
        '        self._vav_max_flow = self._detect_vav_max_flow() if (int(_TUNE["dynamic_vav_cap_v9"]) or int(_TUNE["bim_vav_cap_v1"])) else VAV_MAX_FLOW\n        self._bim_summary = self._build_bim_ontology_summary() if int(_TUNE["bim_vav_cap_v1"]) else {}',
        "init_bim_vav",
    )

    # 6. Insert Layer 1 BIM ontology summary + Layer 3 Bi-Level LP/DP planner + RL helpers after _detect_vav_max_flow
    bilevel_and_bim_methods = '''
    def _build_bim_ontology_summary(self) -> dict[str, Any]:
        """Layer 1 BIM Spatial Abstraction: per-AHU exposure & topology summary."""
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

    def _run_bilevel_thermal_planner(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        rem_occ_steps: int,
        band_lo: np.ndarray,
        band_hi: np.ndarray,
    ) -> dict[int, float]:
        """Layer 3 Upper-Level 15-min Bi-Level LP (HiGHS) + 1D DP Thermal Reservoir planner."""
        slot_key = (int(day_i), int(hour_f * 4.0))
        cached = self._bilevel_cache.get("slot")
        if (
            cached == slot_key
            and abs(float(oat_k) - float(self._bilevel_cache.get("oat_k", -1.0e9))) < 2.0
            and isinstance(self._bilevel_cache.get("shifts"), dict)
        ):
            return self._bilevel_cache["shifts"]

        n_macro = min(48, max(2, int(round(float(rem_occ_steps) * DT_SEC / 900.0))))
        dt_macro = 900.0
        oat_fine = self._forecast_oat_seq(float(oat_k), n_macro * 3, max_delta=8.0)
        if len(oat_fine) >= n_macro * 3:
            oat_m = oat_fine[: n_macro * 3].reshape(n_macro, 3).mean(axis=1)
        else:
            oat_m = np.full(n_macro, float(oat_k), dtype=np.float64)

        is_wd = int(day_i) < 5
        we_m = np.empty(n_macro, dtype=np.float64)
        wh_m = np.empty(n_macro, dtype=np.float64)
        for k in range(n_macro):
            hk = (float(hour_f) + (k + 0.5) * 0.25) % 24.0
            we_k, wh_k = self._energy_weights(hk, is_wd, float(oat_m[k]))
            we_m[k] = we_k
            wh_m[k] = wh_k

        shifts: dict[int, float] = {}
        act_fracs = np.array([-1.0, -0.45, 0.0, 0.45, 1.0], dtype=np.float64)

        for ctrl in self.ahu_controllers:
            ai = int(ctrl["ahu_idx"])
            zi = ctrl["zone_indices"]
            if len(zi) == 0:
                shifts[ai] = 0.0
                continue
            try:
                c_m_tot = max(1.0e5, float(self.c_mass[zi].sum()))
                g_am_tot = float(self.g_am[zi].sum())
                u_ext_tot = float(self.u_ext[zi].sum())
                g_eff = g_am_tot * u_ext_tot / max(g_am_tot + u_ext_tot, 1.0)
                decay = math.exp(-dt_macro * g_eff / c_m_tot)
                gain_q = (1.0 - decay) / max(g_eff, 1.0)

                t_m0 = float(np.dot(self.c_mass[zi], self.t_mass_est[zi]) / c_m_tot)
                c_lo = float(band_lo[zi].mean())
                c_hi = float(band_hi[zi].mean())
                q_cap_w = max(5000.0, float(len(zi)) * 6500.0)

                wh_eff = wh_m * (
                    1.0 + np.minimum(1.0, 0.25 * np.maximum(0.0, c_lo - oat_m) / max(3.0, VAV_MAX_DISCHARGE_K - c_lo))
                )
                wc_eff = (we_m / COOLING_COP) * (1.0 + 0.25 * np.maximum(0.0, oat_m - c_hi) / 10.0)
                w_s = max(float(np.max(wh_eff)), float(np.max(wc_eff)), 1.0e-12) * q_cap_w * 3.0 * 8.0

                q_h_opt: np.ndarray | None = None
                q_c_opt: np.ndarray | None = None

                if _scipy_linprog is not None:
                    nv = 4 * n_macro
                    c_obj = np.zeros(nv, dtype=np.float64)
                    c_obj[n_macro : 2 * n_macro] = 3.0 * wh_eff
                    c_obj[2 * n_macro : 3 * n_macro] = 3.0 * wc_eff
                    c_obj[3 * n_macro : 4 * n_macro] = w_s

                    a_eq = np.zeros((n_macro, nv), dtype=np.float64)
                    b_eq = np.zeros(n_macro, dtype=np.float64)
                    for k in range(n_macro):
                        a_eq[k, k] = 1.0
                        a_eq[k, n_macro + k] = -gain_q
                        a_eq[k, 2 * n_macro + k] = gain_q
                        if k == 0:
                            b_eq[k] = decay * t_m0 + (1.0 - decay) * float(oat_m[0])
                        else:
                            a_eq[k, k - 1] = -decay
                            b_eq[k] = (1.0 - decay) * float(oat_m[k])

                    a_ub = np.zeros((2 * n_macro, nv), dtype=np.float64)
                    b_ub = np.zeros(2 * n_macro, dtype=np.float64)
                    for k in range(n_macro):
                        a_ub[2 * k, k] = -1.0
                        a_ub[2 * k, 3 * n_macro + k] = -1.0
                        b_ub[2 * k] = -c_lo
                        a_ub[2 * k + 1, k] = 1.0
                        a_ub[2 * k + 1, 3 * n_macro + k] = -1.0
                        b_ub[2 * k + 1] = c_hi

                    bounds = (
                        [(240.0, 340.0)] * n_macro
                        + [(0.0, q_cap_w)] * n_macro
                        + [(0.0, q_cap_w)] * n_macro
                        + [(0.0, 50.0)] * n_macro
                    )
                    res = _scipy_linprog(
                        c_obj,
                        A_ub=a_ub,
                        b_ub=b_ub,
                        A_eq=a_eq,
                        b_eq=b_eq,
                        bounds=bounds,
                        method="highs",
                    )
                    if res is not None and bool(getattr(res, "success", False)) and res.x is not None:
                        q_h_opt = np.asarray(res.x[n_macro : 2 * n_macro], dtype=np.float64)
                        q_c_opt = np.asarray(res.x[2 * n_macro : 3 * n_macro], dtype=np.float64)

                if q_h_opt is None or q_c_opt is None:
                    g_min = min(c_lo - 1.5, t_m0 - 0.5)
                    g_max = max(c_hi + 1.5, t_m0 + 0.5)
                    grid_tm = np.linspace(g_min, g_max, 25, dtype=np.float64)
                    q_grid = act_fracs * q_cap_w
                    q_h_cand = np.maximum(0.0, q_grid)
                    q_c_cand = np.maximum(0.0, -q_grid)
                    v_next = np.zeros(25, dtype=np.float64)
                    pol_idx = np.zeros((n_macro, 25), dtype=np.intp)
                    for k in range(n_macro - 1, -1, -1):
                        tm_next = (
                            decay * grid_tm[:, None]
                            + (1.0 - decay) * float(oat_m[k])
                            + gain_q * q_grid[None, :]
                        )
                        viol = np.maximum(0.0, c_lo - tm_next) + np.maximum(0.0, tm_next - c_hi)
                        step_cost = (
                            3.0 * (float(wh_eff[k]) * q_h_cand[None, :] + float(wc_eff[k]) * q_c_cand[None, :])
                            + w_s * viol
                        )
                        fut_v = np.interp(tm_next, grid_tm, v_next)
                        tot_v = step_cost + fut_v
                        best_a = np.argmin(tot_v, axis=1)
                        pol_idx[k] = best_a
                        v_next = tot_v[np.arange(25), best_a]
                    q_h_opt = np.zeros(n_macro, dtype=np.float64)
                    q_c_opt = np.zeros(n_macro, dtype=np.float64)
                    tm_cur = t_m0
                    for k in range(n_macro):
                        gi = int(np.argmin(np.abs(grid_tm - tm_cur)))
                        ai_best = int(pol_idx[k, gi])
                        q_v = float(q_grid[ai_best])
                        if q_v >= 0.0:
                            q_h_opt[k] = q_v
                        else:
                            q_c_opt[k] = -q_v
                        tm_cur = decay * tm_cur + (1.0 - decay) * float(oat_m[k]) + gain_q * q_v

                if n_macro >= 2:
                    if float(np.mean(q_h_opt)) >= float(np.mean(q_c_opt)):
                        raw_sig = (float(q_h_opt[0]) - float(np.mean(q_h_opt[1:]))) / q_cap_w
                    else:
                        raw_sig = (float(q_c_opt[0]) - float(np.mean(q_c_opt[1:]))) / q_cap_w
                else:
                    raw_sig = 0.0
                if math.isfinite(raw_sig):
                    shifts[ai] = float(np.clip(0.25 * raw_sig, -0.35, 0.35))
                else:
                    shifts[ai] = 0.0
            except Exception:
                shifts[ai] = 0.0

        self._bilevel_cache = {"slot": slot_key, "oat_k": float(oat_k), "shifts": shifts}
        return shifts

    def set_external_critic(self, model: dict[str, Any] | None) -> None:
        self._ext_critic_paper = _prep_rl_ensemble(model) if model is not None else None

    def set_external_rl_bias(self, bias: np.ndarray | float | None) -> None:
        """Set external per-AHU supervisory thermal-bank bias in [-1, 1] for offline RL collection."""
        if bias is None:
            self._ext_rl_bias = None
        else:
            arr = np.asarray(bias, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(self.num_ahus, float(arr), dtype=np.float64)
            self._ext_rl_bias = np.clip(np.nan_to_num(arr, nan=0.0), -1.0, 1.0)

    def _compute_rl_states_paper(
        self,
        oat_k: float,
        water_temp_now: float,
        hour_f: float,
        day_i: int,
        is_weekday: bool,
        comfort_now: bool,
        has_people: bool,
        w_elec: float,
    ) -> np.ndarray:
        """Compute 30-D scale-free belief state per AHU for supervisory IQL Critic."""
        states = np.zeros((self.num_ahus, 30), dtype=np.float64)
        if self.num_ahus == 0:
            return states
        h_arr = np.asarray(self.oat_hist_24h, dtype=np.float64) if len(self.oat_hist_24h) > 0 else np.array([oat_k])
        oat_day_max = float(np.max(h_arr)) if len(h_arr) >= 48 else (oat_k + 6.0)
        oat_span24 = float(np.max(h_arr) - np.min(h_arr)) if len(h_arr) >= 12 else 6.0
        d_oat_1h = oat_k - float(h_arr[-13]) if len(h_arr) >= 13 else self.d_oat_ema * 6.0
        d_oat_4h = oat_k - float(h_arr[-49]) if len(h_arr) >= 49 else self.d_oat_ema * 12.0
        oat_fc12 = self._forecast_oat_seq(oat_k, 144, max_delta=12.0)
        d_oat_12h = (float(oat_fc12[-1]) - oat_k) if len(oat_fc12) > 0 else 0.0
        if len(oat_fc12) > 0:
            oat_day_max = max(oat_k, 0.5 * oat_day_max + 0.5 * float(np.max(oat_fc12)))

        c_lo, c_hi = self.comfort_window
        if is_weekday and comfort_now:
            mins_to_next = max(0.0, (self.evening_start_hour - hour_f) * 60.0)
            rem_occ = max(1.0, mins_to_next / 5.0)
        elif is_weekday and hour_f < self.morning_start_hour:
            mins_to_next = max(0.0, (self.morning_start_hour - hour_f) * 60.0)
            rem_occ = 0.0
        elif is_weekday:
            extra_days = 48.0 if day_i == 4 else 0.0
            mins_to_next = ((24.0 - hour_f) + extra_days + self.morning_start_hour) * 60.0
            rem_occ = 0.0
        else:
            days_to_mon = 2.0 if day_i == 5 else 1.0
            mins_to_next = ((24.0 - hour_f) + (days_to_mon - 1.0) * 24.0 + self.morning_start_hour) * 60.0
            rem_occ = 0.0

        w_elec_peak, _ = self._energy_weights(15.0, True, oat_k)
        p_occ = 1.0 if has_people else (0.0 if (comfort_now and self.workday_zero_occ_steps >= 3 and not self.workday_seen_occ) else (0.5 if comfort_now else 0.0))

        for ctrl in self.ahu_controllers:
            a_idx = ctrl["ahu_idx"]
            zi = ctrl["zone_indices"]
            if len(zi) == 0:
                continue
            states[a_idx] = _extract_ahu_rl_state_paper(
                ta=self.t_air_est[zi],
                tm=self.t_mass_est[zi],
                te=self.te_est[zi],
                err_ema=self.err_ema[zi],
                u_ext=self.u_ext[zi],
                c_mass=self.c_mass[zi],
                ext_ratio=self._ext_ratio[zi],
                c_lo=c_lo,
                c_hi=c_hi,
                oat_k=oat_k,
                d_oat_1h=d_oat_1h,
                d_oat_4h=d_oat_4h,
                d_oat_12h=d_oat_12h,
                oat_day_max=oat_day_max,
                oat_span24=oat_span24,
                hour_f=hour_f,
                day_i=day_i,
                is_weekday=is_weekday,
                comfort_now=comfort_now,
                mins_to_next_shift=mins_to_next,
                rem_occ_steps=rem_occ,
                w_elec_now=w_elec,
                w_elec_peak=w_elec_peak,
                water_temp_now=water_temp_now,
                is_ashp=self.is_ashp,
                off_steps_ahu=float(self.off_steps_ahu[a_idx]),
                p_occ=p_occ,
            )
        return states
'''
    src = _replace_once(
        src,
        "    def _energy_weights(",
        bilevel_and_bim_methods + "\n    def _energy_weights(",
        "insert_bilevel_bim_rl",
    )

    # 7. _forecast_oat_seq with reproducible ML OAT Ridge forecaster
    src = _replace_once(
        src,
        '''    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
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
        return oat_now + np.clip(delta, -max_delta, max_delta)''',
        '''    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal OAT forecast: ML 12h Ridge when enabled, else 24h diurnal + trend."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        oat_m = _PAPER_ML_MODELS.get("oat")
        if (
            int(_TUNE["use_ml_oat"])
            and oat_m is not None
            and oat_m.get("kind", "none") != "none"
            and len(self.oat_hist_24h) >= 289
        ):
            h = np.asarray(self.oat_hist_24h, dtype=np.float64)
            win_288 = h[-288:]
            mean_24 = float(np.mean(win_288))
            std_24 = float(np.std(win_288))
            yb = float(h[-289])
            hod_rad = ((self._hour_f % 24.0) / 24.0) * (2.0 * math.pi)
            hz_list = oat_m.get("horizons", _OAT_XP[1:])
            x = np.array(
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
            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
            xp = np.concatenate([[0.0], hz_list])
            delta = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))
        elif len(self.oat_hist_24h) >= 288:
            trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
            delta = trend_delta
        return oat_now + np.clip(delta, -max_delta, max_delta)''',
        "forecast_oat_seq",
    )

    # 8. oat_day_max 12h blend + bilevel_shifts in _compute_step_context
    src = _replace_once(
        src,
        '''        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )
        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)''',
        '''        oat_day_max = (
            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)
        )
        if (
            int(_TUNE["use_ml_oat"])
            and int(_TUNE["use_ml_oat12_daymax"])
            and len(self.oat_hist_24h) >= 289
        ):
            oat_fc12 = self._forecast_oat_seq(oat_k, 144, max_delta=12.0)
            if len(oat_fc12) > 0:
                oat_day_max = max(oat_k, 0.5 * oat_day_max + 0.5 * float(np.max(oat_fc12)))
        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)''',
        "oat_day_max_blend",
    )

    # Attach bilevel_shifts to all return dicts of _compute_step_context cleanly via a small helper wrapper or at all 4 returns:
    # Actually let's check how many returns _compute_step_context has: thaw, idle, pre, comfort = 4 returns, or even simpler:
    # We can compute bilevel_shifts once right inside _get_action_core after ctx = self._compute_step_context(...)!
    # Wait: _compute_step_context only runs bilevel planner for COMFORT/PRE, not needed in IDLE?
    # Let's check: in ver_1_paper.py line 2971, bilevel_shifts is attached in COMFORT return (the 4th return). Putting it on COMFORT return in _compute_step_context matches ver_1_paper.py!
    src = _replace_once(
        src,
        '''            "we_seq": we_seq,
            "wh_seq": wh_seq,
        }

    @staticmethod
    def _comfort_regret(''',
        '''            "we_seq": we_seq,
            "wh_seq": wh_seq,
            "bilevel_shifts": (
                self._run_bilevel_thermal_planner(oat_k, hour_f, day_i, rem_occ_steps, band_lo, band_hi)
                if int(_TUNE["bilevel_lp_v1"])
                else {}
            ),
        }

    @staticmethod
    def _comfort_regret(''',
        "ctx_comfort_bilevel",
    )

    # 9. _rollout_future_closed_loop: signature + ASHP online cap + bank_bias + Reproducible IQL Critic
    src = _replace_once(
        src,
        '''        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:''',
        '''        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
        rl_state_base: np.ndarray | None = None,
        bank_bias: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:''',
        "rollout_signature",
    )

    src = _replace_once(
        src,
        '''        t_w_f = np.full(
            m_cnt,
            self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )''',
        '''        _ashp_tw_r = self._ashp_tw_cap_k if int(_TUNE["ashp_online_cap_v1"]) else self.water_max
        t_w_f = np.full(
            m_cnt,
            _ashp_tw_r if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max)),
            dtype=np.float64,
        )''',
        "rollout_ashp_tw",
    )

    src = _replace_once(
        src,
        '''            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            total_fut -= val_bank''',
        '''            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            if abs(bank_bias) > 1e-12:
                val_bank = val_bank * math.exp(float(np.clip(0.50 * bank_bias, -0.5, 0.5)))
            total_fut -= val_bank

            _crit_m = self._ext_critic_paper if self._ext_critic_paper is not None else _PAPER_RL_MODELS.get("critic_ens")
            _crit_gate = (
                0.0
                if (int(_TUNE["critic_ashp_off_v1"]) and self.is_ashp)
                else (
                    1.0
                    if not int(_TUNE["critic_gate_mild"])
                    else float(np.clip((float(self.comfort_window[0]) - float(oat_end) - 3.0) / 5.0, 0.0, 1.0))
                )
            )
            if (
                (self._ext_critic_paper is not None or bool(int(_TUNE["use_rl_critic_paper"])))
                and float(_TUNE["rl_critic_alpha"]) * _crit_gate > 0.0
                and m_cnt > 1
                and _crit_m is not None
                and _crit_m.get("kind", "none") in ("rl_ensemble", "rl_mlp")
                and rl_state_base is not None
            ):
                c_lo_m = float(lo.mean())
                c_hi_m = float(hi.mean())
                ta_mean_z = ta.mean(0)
                s_ref_rl = rl_state_base.copy()
                s_ref_rl[0] = (float(np.mean(ta_mean_z)) - c_lo_m) / 5.0
                s_ref_rl[1] = (float(np.min(ta_mean_z)) - c_lo_m) / 5.0
                s_ref_rl[2] = (float(np.max(ta_mean_z)) - c_hi_m) / 5.0
                s_ref_rl[3] = (float(tm_ref_z.mean()) - c_lo_m) / 5.0
                s_ref_rl[5] = (float(np.max(ta_mean_z) - np.min(ta_mean_z))) / 5.0
                s_ref_rl[22] = (float(water_temp_now) - 310.0) / 40.0
                s_ref_rl = np.clip(s_ref_rl, -5.0, 5.0)
                X_cand_rl = np.broadcast_to(s_ref_rl, (m_cnt, 30)).copy()
                X_cand_rl[:, 0] = (ta.mean(1) - c_lo_m) / 5.0
                X_cand_rl[:, 1] = (ta.min(1) - c_lo_m) / 5.0
                X_cand_rl[:, 2] = (ta.max(1) - c_hi_m) / 5.0
                X_cand_rl[:, 3] = (tm.mean(1) - c_lo_m) / 5.0
                X_cand_rl[:, 5] = (ta.max(1) - ta.min(1)) / 5.0
                X_cand_rl[:, 22] = (t_w_f - 310.0) / 40.0
                X_cand_rl = np.clip(X_cand_rl, -5.0, 5.0)
                r_scale = float(_crit_m.get("reward_scale", 100.0))
                v_ref_rl, _ = _rl_ens_forward(s_ref_rl, _crit_m)
                v_cand_rl, v_std_rl = _rl_ens_forward(X_cand_rl, _crit_m)
                unc_g = 1.0 / (1.0 + float(_TUNE["rl_unc_k"]) * np.maximum(0.0, v_std_rl))
                dv_rl = np.clip((float(v_ref_rl) - v_cand_rl) / r_scale, -0.08, 0.08)
                total_fut += float(_TUNE["rl_critic_alpha"]) * _crit_gate * unc_g * dv_rl''',
        "rollout_terminal_critic",
    )

    # 10. _optimize_ahu: ashp_online_cap_v1 + partload_dcv_v1 + pass bank_bias/rl_state_base
    src = _replace_once(
        src,
        "        t_w_avail = self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))",
        """        _ashp_tw = self._ashp_tw_cap_k if int(_TUNE["ashp_online_cap_v1"]) else self.water_max
        t_w_avail = _ashp_tw if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))""",
        "opt_ahu_ashp_tw",
    )

    src = _replace_once(
        src,
        '''            anchors = np.broadcast_to(anc_v9[None, :], (n_tc, len(anc_v9)))
            p_mat = np.column_stack([p1, p2, p3, p_q25, p_mid, anchors])
        else:
            anchors = np.broadcast_to(self._p_anchors[None, :], (n_tc, len(self._p_anchors)))
            p_mat = np.column_stack([p1, p2, p_mid, anchors])''',
        '''            p_cols = [p1, p2, p3, p_q25, p_mid, np.broadcast_to(anc_v9[None, :], (n_tc, len(anc_v9)))]
            if int(_TUNE["partload_dcv_v1"]) and ahu_mode == "COMFORT" and float(np.max(p1)) <= 750.0:
                dcv_anc = np.clip(np.array([245.0, 300.0], dtype=np.float64), self._p_min_eff, self._p_max_eff)
                p_cols.append(np.broadcast_to(dcv_anc[None, :], (n_tc, len(dcv_anc))))
            p_mat = np.column_stack(p_cols)
        else:
            p_cols = [p1, p2, p_mid, np.broadcast_to(self._p_anchors[None, :], (n_tc, len(self._p_anchors)))]
            if int(_TUNE["partload_dcv_v1"]) and ahu_mode == "COMFORT" and float(np.max(p1)) <= 750.0:
                dcv_anc = np.clip(np.array([200.0, 245.0, 300.0], dtype=np.float64), self._p_min_eff, self._p_max_eff)
                p_cols.append(np.broadcast_to(dcv_anc[None, :], (n_tc, len(dcv_anc))))
            p_mat = np.column_stack(p_cols)''',
        "opt_ahu_dcv_pgrid",
    )

    src = _replace_once(
        src,
        '''        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
            te_z=(te_free if use_3r_opt else self.te_est[z_idx]),
            ext_area_z=(self.zone_ext_area[z_idx] if use_3r_opt else None),
        )''',
        '''        _ext_b = float(self._ext_rl_bias[a_idx]) if self._ext_rl_bias is not None else 0.0
        _bilevel_b = float((ctx.get("bilevel_shifts") or {}).get(a_idx, 0.0))
        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
            te_z=(te_free if use_3r_opt else self.te_est[z_idx]),
            ext_area_z=(self.zone_ext_area[z_idx] if use_3r_opt else None),
            rl_state_base=self._last_rl_states[a_idx] if self._last_rl_states is not None else None,
            bank_bias=_ext_b + _bilevel_b,
        )''',
        "opt_ahu_rollout_call",
    )

    src = _replace_once(
        src,
        '''        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_pen''',
        '''        if self.prev_ahu_on[a_idx] == 1:
            if int(_TUNE["partload_dcv_v1"]) and ahu_mode == "COMFORT" and float(np.mean(need_heat | need_cool)) <= 0.45:
                _sp_off = min(switch_pen, 0.10 * max(abs(cost_off), 1e-6))
                choose_on = cost_on <= cost_off + _sp_off
            else:
                choose_on = cost_on <= cost_off + switch_pen''',
        "opt_ahu_dcv_hysteresis",
    )

    # 11. _get_action_core: sensor_guard_v1 + ashp_online_cap_v1 + Day-1 Prior + RL state cache
    src = _replace_once(
        src,
        '''        else:
            water_temp_now = self.prev_water_temp

        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown''',
        '''        else:
            water_temp_now = self.prev_water_temp

        if int(_TUNE["sensor_guard_v1"]):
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

        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown''',
        "sensor_guard",
    )

    src = _replace_once(
        src,
        '''        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):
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
                    self._fd_done = True

        self._observer_step(t_meas, oat_k)

        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)''',
        '''        if int(_TUNE["ashp_online_cap_v1"]) and self.is_ashp and self.step_count >= 1 and self.last_water_sp_cmd is not None:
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
        if self.step_count <= 12:
            self._prior_ta_hist.append(t_meas.copy())
            self._prior_oat_hist.append(float(oat_k))
            _prior_m = _PAPER_ML_MODELS.get("prior_3r3c") if int(_TUNE["use_ml_prior_paper"]) else None
            _p_step_tgt = int(_prior_m.get("step", 12)) if (_prior_m is not None and _prior_m.get("kind", "none") != "none") else 12
            if (
                self.step_count == _p_step_tgt
                and (not self._prior_applied)
                and int(_TUNE["use_ml_prior_paper"])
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
                    if int(_TUNE["prior_ood_gate_v1"]):
                        _z_p = (x_p - _PRIOR_PAPER_X_MEAN[None, :]) / _PRIOR_PAPER_X_STD[None, :]
                        _d_p = np.sqrt(np.mean(_z_p * _z_p, axis=1))
                        _g_ood = 1.0 / (1.0 + 0.15 * (np.maximum(0.0, _d_p - 2.0) ** 2))
                        pred_p = pred_p * _g_ood[:, None]
                    mult = np.exp(pred_p)
                    self.u_ext = np.clip(self.u_ext * mult[:, 0], self.u_ext_min, self.u_ext_max)
                    self.c_mass = np.clip(self.c_mass * mult[:, 1], self.c_mass_min, self.c_mass_max)
                    self.rls_theta[:, 2] = np.clip(
                        self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]
                    )
                    self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()
                    self._prior_applied = True

        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted) and (not self._prior_applied):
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
                    self._fd_done = True

        self._observer_step(t_meas, oat_k)

        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)

        _crit_m_top = self._ext_critic_paper if self._ext_critic_paper is not None else _PAPER_RL_MODELS.get("critic_ens")
        _has_crit_top = _crit_m_top is not None and _crit_m_top.get("kind", "none") in ("rl_ensemble", "rl_mlp")
        need_rl_states = (self._ext_critic_paper is not None) or (bool(int(_TUNE["use_rl_critic_paper"])) and _has_crit_top)
        if int(_TUNE["critic_fast_v1"]) and need_rl_states and (self._ext_critic_paper is None):
            _need_crit_now = (comfort_now or comfort_soon) and (
                (not int(_TUNE["critic_gate_mild"])) or (oat_k < float(self.comfort_window[0]) - 1.5)
            )
            if int(_TUNE["critic_ashp_off_v1"]) and self.is_ashp:
                _need_crit_now = False
            if not _need_crit_now:
                need_rl_states = False

        rl_states = None
        if need_rl_states:
            _m_crit = max(1, int(_TUNE["rl_macro_steps"]))
            if (
                int(_TUNE["critic_fast_v1"])
                and self._cached_crit_rl_states is not None
                and (self._rl_step_counter % _m_crit != 0)
                and (self._prev_rl_comfort_now == comfort_now)
            ):
                rl_states = self._cached_crit_rl_states
            else:
                try:
                    rl_states = self._compute_rl_states_paper(
                        oat_k, water_temp_now, hour_f, day_i, is_weekday, comfort_now, has_people, w_elec
                    )
                    if int(_TUNE["critic_fast_v1"]):
                        self._cached_crit_rl_states = rl_states
                except Exception:
                    rl_states = None
        self._last_rl_states = rl_states
        self._prev_rl_comfort_now = comfort_now
        self._rl_step_counter += 1''',
        "get_action_core_ml_rl_hooks",
    )

    src = _replace_once(
        src,
        "        self.prev_zone_f_act = zone_f_act",
        """        ahu_on_vec = discrete[: self.num_ahus]
        self.off_steps_ahu = np.where(ahu_on_vec == 0, self.off_steps_ahu + 1.0, 0.0)
        self.prev_zone_f_act = zone_f_act""",
        "update_off_steps_ahu",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build clean reproducible ver_1_paper.py")
    p.add_argument("--base", type=Path, default=BASE_V9_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--ml-json", type=Path, default=DEFAULT_ML_JSON)
    p.add_argument("--rl-json", type=Path, default=DEFAULT_RL_JSON)
    p.add_argument("--flags-json", type=str, default="{}")
    p.add_argument("--flags-file", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.flags_file is not None:
        overrides = json.loads(args.flags_file.read_text(encoding="utf-8"))
    elif args.flags_json.strip():
        overrides = json.loads(args.flags_json)
    else:
        overrides = {}
    out = build_paper_v1(
        base_path=args.base,
        out_path=args.out,
        ml_json=args.ml_json,
        rl_json=args.rl_json,
        flag_overrides=overrides,
    )
    print(f"Built {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
