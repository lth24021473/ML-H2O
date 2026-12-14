"""Build self-contained pure-NumPy Offline ML + Physics EMPC (`v_5.py`).

Base physics core: `submissions/Physics-based Adaptive EMPC/v_9.py` (`v_9_plus`)
+ `v_4` locked pillars (`bim_vav_cap_v1`, `sensor_guard_v1`, `ashp_online_cap_v1`,
  `use_ml_prior_v4`, `prior_maha_gate`, `prior_fuse_fd`)
+ Stage 0..4 `v_5` upgrades gated behind `_TUNE_DEFAULTS` flags.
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
DEFAULT_OUT_PATH = ML_SUBMISSIONS_DIR / "v_5.py"
DEFAULT_BUNDLE_PATH = ARTIFACTS_DIR / "v5_ml_bundle.json"

DEFAULT_V5_FLAGS: dict[str, int | float] = {
    # --- Inherited v_4 Locked Physics Guards & Day-1 Prior ---
    "bim_vav_cap_v1": 1,
    "sensor_guard_v1": 1,
    "ashp_online_cap_v1": 1,
    "use_ml_prior_v4": 1,
    "prior_maha_gate": 1,
    "prior_fuse_fd": 1,
    "prior_maha_tau": 12.0,
    "prior_maha_kappa": 8.0,
    # --- Stage 0: Lightweight Part-Load DCV & Bi-Level 15-min DP/LP ---
    "partload_dcv_v5": 3,
    "bilevel_dp_v5": 0,
    "bilevel_lp_v5": 0,
    "bilevel_cache_min": 15,
    # --- Stage 1: Decision-Focused Morning Optimal-Start ML ---
    "use_ml_preheat_v5": 0,
    "preheat_maha_gate": 1,
    "preheat_maha_tau": 18.0,
    "preheat_maha_kappa": 10.0,
    "preheat_alpha": 1.0,
    # --- Stage 2: 20-Scenario Prior + Bayesian Precision Fusion ---
    "prior_bayes_v5": 1,
    "prior_bayes_cfd": 2.0,
    # --- Stage 3: 30-D 5-Seed Ensemble Deconfounded Expectile Critic ---
    "use_ml_critic_v5": 0,
    "critic_alpha_v5": 0.25,
    "critic_unc_k_v5": 1.5,
    "critic_macro_steps": 3,
    "critic_fast_v5": 1,
    "critic_maha_gate": 1,
    "critic_maha_tau": 35.0,
    "critic_maha_kappa": 20.0,
    "critic_gate_mild": 1,
    "critic_ashp_off": 1,
    # --- Stage 4: Optional Offline-Calibrated Margin Multiplier ---
    "use_ml_margin_v5": 0,
    "margin_ml_alpha": 1.0,
}


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise ValueError(f"Anchor {label!r}: expected 1 match, got {cnt}")
    return src.replace(old, new, 1)


def _load_bundle(bundle_path: Path | None) -> tuple[dict[str, Any], dict[str, Any]]:
    empty: dict[str, Any] = {
        "prior": {"kind": "none", "out_dim": 2},
        "preheat": {"kind": "none", "out_dim": 1},
        "critic": {"kind": "none", "out_dim": 1},
        "margin": {"kind": "none", "out_dim": 1},
    }
    if bundle_path is not None and bundle_path.exists():
        raw = json.loads(bundle_path.read_text(encoding="utf-8"))
        models = raw.get("models", raw)
        out = dict(empty)
        for k in empty:
            if k in models and isinstance(models[k], dict):
                out[k] = models[k]
        return out, raw.get("manifest", {"source": bundle_path.name})
    # Fallback to v4_prior_model.json if v5 bundle hasn't been exported yet
    v4_prior = ARTIFACTS_DIR / "v4_prior_model.json"
    if v4_prior.exists():
        out = dict(empty)
        out["prior"] = json.loads(v4_prior.read_text(encoding="utf-8"))
        return out, {"source": "v4_prior_model.json"}
    return empty, {"source": "none"}


def build_v5(
    base_path: Path = BASE_V9_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    bundle_path: Path | None = DEFAULT_BUNDLE_PATH,
    flag_overrides: dict[str, int | float] | None = None,
) -> Path:
    src = base_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    models, manifest = _load_bundle(bundle_path)
    flags = dict(DEFAULT_V5_FLAGS)
    if flag_overrides:
        for k, v in flag_overrides.items():
            if k not in flags:
                raise KeyError(f"Unknown v_5 flag override: {k!r}")
            flags[k] = v

    models_json = json.dumps(models, separators=(",", ":"))

    provenance = f'''"""Offline ML + 3R3C Physics-Adaptive EMPC (v_5).

Provenance:
  - Base physics core : submissions/Physics-based Adaptive EMPC/v_9.py (`v_9_plus`)
  - Inherited v_4     : 3 guards + Day-1 3R3C Thermal Prior + Maha gate + FD fusion
  - ML bundle meta    : {json.dumps(manifest, separators=(",", ":"))}
  - Holdout discipline: ZERO overlap with building_train_7, building_train_8, ml/gen_scenarios, minneapolis
"""
'''
    src = provenance + src

    # 1. Optional scipy.optimize.linprog import
    src = _replace_once(
        src,
        '''try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None''',
        '''try:
    from scipy import ndimage as _scipy_ndimage
except ImportError:
    _scipy_ndimage = None
try:
    from scipy.optimize import linprog as _scipy_linprog
except ImportError:
    _scipy_linprog = None''',
        "scipy_imports",
    )

    # 2. _TUNE_DEFAULTS + V5_TUNE loader + pure-NumPy ML helpers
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

    flag_lines = [f'    "{k}": {repr(v)},' for k, v in flags.items()]
    new_tune_block = (
        '''    # --- v9_plus Pure-Physics Orthogonal Pillars ---
    "pgrid_v9": 1,          # Dense low-P critical-zone static pressure reset
    "uext_id_v9": 1,        # 1D isothermal free-drift WLS u_ext ID at step 12
    "dynamic_vav_cap_v9": 1, # Metadata-aware VAV max flow detection (fallback 2.0)
    # --- v_5 Offline ML + Planning + Physics Guards ---
'''
        + "\n".join(flag_lines)
        + '''
}
try:
    _TUNE = dict(_TUNE_DEFAULTS)
    for _env_k in ("V5_TUNE", "V5_ML_TUNE", "V5_TUNE_JSON"):
        _raw_v = os.environ.get(_env_k, "").strip()
        if _raw_v:
            _TUNE.update(json.loads(_raw_v))
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


_V5_ML_RAW_JSON = '''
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
        elif kind == "rl_ensemble":
            members = []
            for mem in d.get("models", []):
                members.append({
                    "x_mean": np.ascontiguousarray(mem["x_mean"], dtype=np.float64),
                    "x_scale": np.maximum(np.ascontiguousarray(mem["x_scale"], dtype=np.float64), 1e-12),
                    "weights": [np.ascontiguousarray(w, dtype=np.float64) for w in mem["weights"]],
                    "biases": [np.ascontiguousarray(b, dtype=np.float64) for b in mem["biases"]],
                })
            d["models"] = members
        else:
            d["out_dim"] = int(d.get("out_dim", 1))
        prepped[name] = d
    return prepped


_V5_ML_MODELS = _prep_ml_models(json.loads(_V5_ML_RAW_JSON))


def _ml_predict(
    X: np.ndarray,
    model: dict[str, Any],
    clip_min: float | None = None,
    clip_max: float | None = None,
) -> np.ndarray:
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
        out = (X2 @ W + float(np.asarray(b).reshape(-1)[0])) if W.ndim == 1 else (X2 @ W.T + b[None, :])
    elif kind == "mlp":
        Xs = (X2 - model["x_mean"][None, :]) / model["x_scale"][None, :]
        h = np.tanh(Xs @ model["W1"] + model["b1"][None, :])
        W2 = model["W2"]
        b2 = model["b2"]
        out = (h @ W2 + float(np.asarray(b2).reshape(-1)[0])) if W2.ndim == 1 else (h @ W2 + b2[None, :])
    else:
        raise ValueError(f"Unsupported model kind: {kind!r}")
    if clip_min is not None or clip_max is not None:
        out = np.clip(
            out,
            -np.inf if clip_min is None else float(clip_min),
            np.inf if clip_max is None else float(clip_max),
        )
    return out[0] if is_1d else out


def _rl_ens_forward(X: np.ndarray, ensemble: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    members = ensemble.get("models") if ensemble.get("kind") == "rl_ensemble" else None
    if not members:
        z = np.zeros(X2.shape[0], dtype=np.float64)
        return (float(z[0]), float(z[0])) if is_1d else (z, z)
    preds = np.empty((len(members), X2.shape[0]), dtype=np.float64)
    for m_i, mem in enumerate(members):
        h = (X2 - mem["x_mean"][None, :]) / mem["x_scale"][None, :]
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
    arr = np.asarray(X, dtype=np.float64)
    is_1d = arr.ndim == 1
    X2 = arr[None, :] if is_1d else arr
    mu = model.get("x_mean")
    inv_cov = model.get("x_inv_cov")
    if mu is None or inv_cov is None:
        ones = np.ones(X2.shape[0], dtype=np.float64)
        return float(ones[0]) if is_1d else ones
    diff = X2 - mu[None, :]
    d2 = np.maximum(0.0, np.sum((diff @ inv_cov) * diff, axis=1))
    g = np.exp(-np.maximum(0.0, d2 - float(tau)) / max(float(kappa), 1e-6))
    return float(g[0]) if is_1d else g'''
    )
    src = _replace_once(src, old_tune_block, new_tune_block, "tune_block")

    # 3. Class header & name
    src = _replace_once(
        src,
        '''class TransferPolicy:
    """100% Pure-Physics Multi-Zone Graph 3R3C + Coil/Newsvendor/Adjoint EMPC (v9_plus)."""

    name = "v_9_plus"''',
        '''class TransferPolicy:
    """Offline ML + 3R3C Physics-Adaptive EMPC (v_5)."""

    name = "v_5"''',
        "class_header",
    )

    # 4. __init__ state buffers
    src = _replace_once(
        src,
        '''        self.oat_hist_24h: deque[float] = deque(maxlen=288)
        self.reheat_avg_w = 0.0''',
        '''        self.oat_hist_24h: deque[float] = deque(maxlen=289)
        self.reheat_avg_w = 0.0
        self._hour_f = 6.0''',
        "init_oat",
    )

    src = _replace_once(
        src,
        '''        self._htc_cache: dict[str, Any] = {}''',
        '''        self._htc_cache: dict[str, Any] = {}
        self.off_steps_ahu = np.zeros(self.num_ahus, dtype=np.float64)
        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)
        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)
        self._num_floors = int(self.metadata.get("num_floors", 1))
        self._prior_ta_hist: list[np.ndarray] = []
        self._prior_oat_hist: list[float] = []
        self._prior_applied = False
        self._fd_conf = 0.0
        self._ashp_cap_est_w = 400000.0
        self._ashp_tw_cap_k = float(self.water_max)
        self._bilevel_cache: dict[str, Any] = {}
        self._ext_rl_bias: np.ndarray | None = None
        self._last_rl_states: np.ndarray | None = None
        self._cached_crit_rl_states: np.ndarray | None = None
        self._prev_rl_comfort_now = False
        self._rl_step_counter = 0
        self._ext_preheat_mult: np.ndarray | None = None
        self._m_pre_cached_day = -1
        self._m_pre_cached_step = -999
        self._m_pre_cached = np.ones(max(1, self.num_ahus), dtype=np.float64)''',
        "init_end",
    )

    # 5. bim_vav_cap_v1 + _fd_conf in _run_uext_free_drift_id
    src = _replace_once(
        src,
        '''        self._vav_max_flow = self._detect_vav_max_flow() if int(_TUNE["dynamic_vav_cap_v9"]) else VAV_MAX_FLOW''',
        '''        self._vav_max_flow = self._detect_vav_max_flow() if (int(_TUNE["dynamic_vav_cap_v9"]) or int(_TUNE["bim_vav_cap_v1"])) else VAV_MAX_FLOW
        self._bim_summary = self._build_bim_ontology_summary() if int(_TUNE["bim_vav_cap_v1"]) else {}''',
        "vav_cap_init",
    )

    src = _replace_once(
        src,
        '''        shrink = float(np.clip(0.20 + 0.35 * conf, 0.0, 0.55))
        mu_eff = 1.0 + shrink * (float(mu_g[best_i]) - 1.0)''',
        '''        self._fd_conf = float(conf)
        shrink = float(np.clip(0.20 + 0.35 * conf, 0.0, 0.55))
        mu_eff = 1.0 + shrink * (float(mu_g[best_i]) - 1.0)''',
        "fd_conf_save",
    )

    # 6. BIM summary + Bi-Level 15-min DP/LP planner + 30-D RL state extractor
    bilevel_methods = '''        return VAV_MAX_FLOW

    def _build_bim_ontology_summary(self) -> dict[str, Any]:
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

    def _run_bilevel_thermal_planner_v5(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        rem_occ_steps: int,
        band_lo: np.ndarray,
        band_hi: np.ndarray,
    ) -> dict[int, float]:
        """15-min macro-horizon Bi-Level DP (pure NumPy) or LP (HiGHS with DP fallback)."""
        c_min = max(15, int(_TUNE["bilevel_cache_min"]))
        slot_key = (int(day_i), int(hour_f * 60.0 // c_min))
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
        use_lp = bool(int(_TUNE["bilevel_lp_v5"])) and (_scipy_linprog is not None)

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

                if use_lp:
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
                        c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs"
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
                        tm_next = decay * grid_tm[:, None] + (1.0 - decay) * float(oat_m[k]) + gain_q * q_grid[None, :]
                        viol = np.maximum(0.0, c_lo - tm_next) + np.maximum(0.0, tm_next - c_hi)
                        step_cost = 3.0 * (float(wh_eff[k]) * q_h_cand[None, :] + float(wc_eff[k]) * q_c_cand[None, :]) + w_s * viol
                        tot_v = step_cost + np.interp(tm_next, grid_tm, v_next)
                        best_a = np.argmin(tot_v, axis=1)
                        pol_idx[k] = best_a
                        v_next = tot_v[np.arange(25), best_a]
                    q_h_opt = np.zeros(n_macro, dtype=np.float64)
                    q_c_opt = np.zeros(n_macro, dtype=np.float64)
                    tm_cur = t_m0
                    for k in range(n_macro):
                        gi = int(np.argmin(np.abs(grid_tm - tm_cur)))
                        q_v = float(q_grid[int(pol_idx[k, gi])])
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
                shifts[ai] = float(np.clip(0.25 * raw_sig, -0.35, 0.35)) if math.isfinite(raw_sig) else 0.0
            except Exception:
                shifts[ai] = 0.0

        self._bilevel_cache = {"slot": slot_key, "oat_k": float(oat_k), "shifts": shifts}
        return shifts

    def set_external_rl_bias(self, bias: np.ndarray | float | None) -> None:
        if bias is None:
            self._ext_rl_bias = None
        else:
            arr = np.asarray(bias, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(self.num_ahus, float(arr), dtype=np.float64)
            self._ext_rl_bias = np.clip(np.nan_to_num(arr, nan=0.0), -1.0, 1.0)

    def set_external_preheat_mult(self, mult: np.ndarray | float | None) -> None:
        if mult is None:
            self._ext_preheat_mult = None
        else:
            arr = np.asarray(mult, dtype=np.float64)
            if arr.ndim == 0:
                arr = np.full(max(1, self.num_ahus), float(arr), dtype=np.float64)
            self._ext_preheat_mult = np.clip(np.nan_to_num(arr, nan=1.0), 0.70, 1.80)

    def _compute_preheat_features_v5(
        self,
        oat_k: float,
        water_temp_now: float,
        day_i: int,
        c_lo: float,
    ) -> np.ndarray:
        """Compute 12-D scale-free per-AHU state for Stage 1 morning optimal-start predictor."""
        n_a = max(1, self.num_ahus)
        feats = np.zeros((n_a, 12), dtype=np.float64)
        if self.num_ahus == 0:
            return feats
        t_mix_r = MAX_RECIRCULATION * 290.0 + (1.0 - MAX_RECIRCULATION) * float(oat_k)
        q_hyd = HYDRAULIC_CAP_COEFF * max(10.0, float(water_temp_now) - t_mix_r)
        is_mon = 1.0 if int(day_i) == 0 else 0.0
        is_ashp = 1.0 if self.is_ashp else 0.0
        for ctrl in self.ahu_controllers:
            ai = int(ctrl["ahu_idx"])
            zi = ctrl["zone_indices"]
            if len(zi) == 0:
                feats[ai, 10] = is_mon
                feats[ai, 11] = is_ashp
                continue
            ta = self.t_air_est[zi]
            tm = self.t_mass_est[zi]
            te = self.te_est[zi]
            cold_a = np.maximum(0.0, float(c_lo) - ta)
            cold_max = float(np.max(cold_a)) / 10.0
            cold_p90 = float(np.percentile(cold_a, 90.0)) / 10.0
            tm_mean = (float(np.mean(tm)) - float(c_lo)) / 10.0
            te_mean = (float(np.mean(te)) - float(c_lo)) / 15.0
            oat_rel = (float(oat_k) - float(c_lo)) / 20.0
            g_eff = (self.g_am[zi] * self.u_ext[zi]) / np.maximum(self.g_am[zi] + self.u_ext[zi], 1.0)
            tau_mass_h = float(np.mean(self.c_mass[zi] / np.maximum(g_eff, 1.0))) / (3600.0 * 24.0)
            uext_cair = float(np.mean(self.u_ext[zi] / np.maximum(self.c_air[zi], 1.0))) * 3600.0
            ext_r = float(np.mean(self._ext_ratio[zi]))
            t_mid = 0.5 * (min(float(np.mean(ta)), float(c_lo)) + float(c_lo))
            q_air = AIR_RHO_CP * VAV_MAX_FLOW * max(2.0, VAV_MAX_DISCHARGE_K - t_mid)
            q_coil = min(
                q_hyd * max(0.15, (VAV_MAX_DISCHARGE_K - t_mid) / max(1.0, VAV_MAX_DISCHARGE_K - t_mix_r)),
                q_air,
            )
            q_loss = float(np.mean(self.u_ext[zi])) * max(1.0, float(c_lo) - float(oat_k))
            q_cap_r = math.log1p(max(0.0, q_coil / max(q_loss, 500.0)))
            tw_def = (float(water_temp_now) - 310.0) / 40.0
            f = np.array(
                [
                    cold_max,
                    cold_p90,
                    tm_mean,
                    te_mean,
                    oat_rel,
                    tau_mass_h,
                    uext_cair,
                    ext_r,
                    q_cap_r,
                    tw_def,
                    is_mon,
                    is_ashp,
                ],
                dtype=np.float64,
            )
            feats[ai] = np.clip(np.nan_to_num(f, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        return feats

    def _compute_rl_states_v5(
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
        """Compute 30-D scale-free per-AHU belief state for Stage 3 Expectile Critic."""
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
            rem_occ_steps = max(1.0, math.floor(mins_to_next / 5.0) + 1.0)
        else:
            rem_occ_steps = 0.0
            if is_weekday and hour_f < self.morning_start_hour:
                mins_to_next = (self.morning_start_hour - hour_f) * 60.0
            else:
                mins_to_next = max(0.0, (24.0 - hour_f + self.morning_start_hour) * 60.0)

        we_seq, _ = self._future_tariff_seq(hour_f, day_i, np.full(144, oat_k, dtype=np.float64))
        w_elec_peak = float(np.max(we_seq)) if len(we_seq) > 0 else w_elec
        p_occ = 1.0 if (comfort_now and has_people) else (0.5 if comfort_now else 0.0)
        hod_rad = (float(hour_f) / 24.0) * (2.0 * math.pi)
        dow_reg = -1.0 if day_i == 0 else (1.0 if day_i == 4 else (0.5 if day_i >= 5 else 0.0))

        for ctrl in self.ahu_controllers:
            ai = int(ctrl["ahu_idx"])
            zi = ctrl["zone_indices"]
            if len(zi) == 0:
                continue
            ta = self.t_air_est[zi]
            tm = self.t_mass_est[zi]
            te = self.te_est[zi]
            ta_mean, ta_min, ta_max = float(np.mean(ta)), float(np.min(ta)), float(np.max(ta))
            tm_mean, te_mean = float(np.mean(tm)), float(np.mean(te))
            err_mean = float(np.mean(self.err_ema[zi]))
            cm_dt = np.maximum(self.c_mass[zi] / DT_SEC, 1.0)
            ua_cm = float(np.mean(self.u_ext[zi] / cm_dt)) * 10.0
            ext_r = float(np.mean(self._ext_ratio[zi]))
            vent_h = min(max(0.30 * max(0.0, ta_mean - oat_k) / max(3.0, 308.15 - ta_mean), 0.0), 3.0) / 3.0
            vent_c = min(max(0.30 * max(0.0, oat_k - ta_mean) / max(3.0, ta_mean - 286.0), 0.0), 2.0) / 2.0
            vf_now = 1.0 + 0.30 * max(0.0, oat_k - c_hi) / 11.0
            vf_pk = 1.0 + 0.30 * max(0.0, oat_day_max - c_hi) / 11.0
            precool_adv = min(max((w_elec_peak * vf_pk) / max(w_elec * vf_now, 1e-12) - 1.0, -1.0), 2.0)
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
                    mins_to_next / 720.0,
                    rem_occ_steps / 156.0,
                    w_elec_peak / max(w_elec, 1e-12) - 1.0,
                    ua_cm,
                    ext_r,
                    (water_temp_now - 310.0) / 40.0,
                    1.0 if self.is_ashp else 0.0,
                    min(float(self.off_steps_ahu[ai]), 24.0) / 12.0,
                    float(p_occ),
                    vent_h,
                    vent_c,
                    precool_adv,
                    dow_reg,
                ],
                dtype=np.float64,
            )
            states[ai] = np.clip(np.nan_to_num(feat, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
        return states

    def _energy_weights('''
    src = _replace_once(src, '''        return VAV_MAX_FLOW

    def _energy_weights(''', bilevel_methods, "bilevel_and_rl_methods")

    # 7. Bi-Level shifts in _compute_step_context COMFORT return
    src = _replace_once(
        src,
        '''            "we_seq": we_seq,
            "wh_seq": wh_seq,
        }

    @staticmethod
    def _comfort_regret''',
        '''            "we_seq": we_seq,
            "wh_seq": wh_seq,
            "bilevel_shifts": (
                self._run_bilevel_thermal_planner_v5(oat_k, hour_f, day_i, rem_occ_steps, band_lo, band_hi)
                if (int(_TUNE["bilevel_dp_v5"]) or int(_TUNE["bilevel_lp_v5"]))
                else {}
            ),
        }

    @staticmethod
    def _comfort_regret''',
        "ctx_bilevel_shifts",
    )

    # 7b. Stage 1 Decision-Focused Morning Optimal-Start hook in _compute_step_context
    src = _replace_once(
        src,
        '''        c_lo_w, _ = self.comfort_window
        cold_z = np.maximum(0.0, c_lo_w - self.t_air_est)
        cold_def = float(cold_z.max())
        dyn_w = (
            min(150.0, max(75.0, math.ceil(cold_def / 0.85) * 5.0 + 15.0))
            if (is_weekday_now and cold_def > 5.0)
            else PRE_MAX_WINDOW_MIN
        )
        cold_ext = is_weekday_now and ((mins_to_morning <= 60.0 and comfort_soon) or cold_def > 12.0)
        eff_max_win = max(120.0, dyn_w) if cold_ext else PRE_MAX_WINDOW_MIN
        eff_boiler_win = (dyn_w + 45.0) if cold_ext else PRE_BOILER_WINDOW_MIN''',
        '''        c_lo_w, _ = self.comfort_window
        self._last_pre_ctx = (float(oat_k), float(water_temp_now), int(day_i), float(c_lo_w))
        cold_z = np.maximum(0.0, c_lo_w - self.t_air_est)
        cold_def = float(cold_z.max())
        _n_a_pre = max(1, self.num_ahus)
        if self._ext_preheat_mult is not None:
            _m_pre_vec = self._ext_preheat_mult
        elif (
            int(_TUNE["use_ml_preheat_v5"])
            and (not comfort_end)
            and is_weekday_now
            and (0.0 < mins_to_morning <= 245.0)
            and (cold_def > 1.5 or oat_k < 292.0)
            and _V5_ML_MODELS.get("preheat", {}).get("kind", "none") != "none"
            and self.num_ahus > 0
        ):
            _pre_m = _V5_ML_MODELS["preheat"]
            if (day_i != self._m_pre_cached_day) or (self.step_count - self._m_pre_cached_step >= 180):
                _xp = self._compute_preheat_features_v5(oat_k, water_temp_now, day_i, c_lo_w)
                _yp = np.asarray(_ml_predict(_xp, _pre_m, clip_min=-0.6, clip_max=0.6), dtype=np.float64).reshape(-1)
                _gp = (
                    np.asarray(_maha_gate(_xp, _pre_m, float(_TUNE["preheat_maha_tau"]), float(_TUNE["preheat_maha_kappa"])), dtype=np.float64).reshape(-1)
                    if int(_TUNE["preheat_maha_gate"])
                    else np.ones(self.num_ahus, dtype=np.float64)
                )
                _alpha_p = float(_TUNE["preheat_alpha"])
                self._m_pre_cached = np.exp(np.clip(_alpha_p * _gp * _yp, math.log(0.75), math.log(1.50)))
                self._m_pre_cached_day = int(day_i)
                self._m_pre_cached_step = int(self.step_count)
            _m_pre_vec = self._m_pre_cached
        else:
            _m_pre_vec = np.ones(_n_a_pre, dtype=np.float64)
        _m_pre_glob = float(np.clip(np.max(_m_pre_vec), 0.70, 1.80)) if len(_m_pre_vec) > 0 else 1.0

        dyn_w = (
            min(150.0, max(75.0, math.ceil(cold_def / 0.85) * 5.0 + 15.0))
            if (is_weekday_now and cold_def > 5.0)
            else PRE_MAX_WINDOW_MIN
        )
        cold_ext = is_weekday_now and ((mins_to_morning <= 60.0 and comfort_soon) or cold_def > 12.0)
        eff_max_win = max(120.0, dyn_w) if cold_ext else PRE_MAX_WINDOW_MIN
        eff_boiler_win = (dyn_w + 45.0) if cold_ext else PRE_BOILER_WINDOW_MIN
        if abs(_m_pre_glob - 1.0) > 1e-6:
            dyn_w = min(220.0, max(60.0, dyn_w * _m_pre_glob))
            eff_max_win = min(240.0, max(60.0, eff_max_win * _m_pre_glob))
            eff_boiler_win = min(260.0, max(90.0, eff_boiler_win * _m_pre_glob))''',
        "preheat_m_pre_ctx",
    )

    src = _replace_once(
        src,
        '''                tau_rec_min = (e_need_z / q_net_z) / 60.0
                max_tau_rec = float(tau_rec_min.max())''',
        '''                tau_rec_min = (e_need_z / q_net_z) / 60.0
                if np.any(np.abs(_m_pre_vec - 1.0) > 1e-6) and self.num_zones > 0:
                    _mz_pre = _m_pre_vec[np.clip(self._z_ahu_idx, 0, len(_m_pre_vec) - 1)]
                    tau_rec_min = tau_rec_min * _mz_pre
                max_tau_rec = float(tau_rec_min.max())''',
        "preheat_thaw_scale",
    )

    src = _replace_once(
        src,
        '''                            force_cold = (cold_def > 7.0) and (
                                steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90)))
                            )''',
        '''                            _m_pre_a = float(_m_pre_vec[ai]) if (0 <= ai < len(_m_pre_vec)) else 1.0
                            force_cold = (cold_def > 7.0) and (
                                steps_to_6am <= max(6, int(math.ceil(cold_def * 0.90 * _m_pre_a)))
                            )''',
        "preheat_force_cold",
    )

    src = _replace_once(
        src,
        '''                                tau_zs = (e_need_zs / q_net_zs) / 60.0
                                eff_mins_s = max(mins_to_morning - 5.0, 5.0)''',
        '''                                _m_pre_a2 = float(_m_pre_vec[ai]) if (0 <= ai < len(_m_pre_vec)) else 1.0
                                tau_zs = ((e_need_zs / q_net_zs) / 60.0) * _m_pre_a2
                                eff_mins_s = max(mins_to_morning - 5.0, 5.0)''',
        "preheat_tau_zs",
    )

    # 8. Rollout future closed loop: ashp_online_cap_v1 + bank_bias + Stage 3 critic hook
    src = _replace_once(
        src,
        '''        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:''',
        '''        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
        ext_area_z: np.ndarray | None = None,
        rl_state_base: np.ndarray | None = None,
        bank_bias: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:''',
        "rollout_sig",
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
        "tw_roll",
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
                val_bank = val_bank * math.exp(float(np.clip(0.50 * bank_bias, -0.35, 0.35)))
            total_fut -= val_bank

            _crit_m = _V5_ML_MODELS.get("critic")
            _crit_gate = (
                0.0
                if (int(_TUNE["critic_ashp_off"]) and self.is_ashp)
                else (
                    1.0
                    if not int(_TUNE["critic_gate_mild"])
                    else float(np.clip((float(self.comfort_window[0]) - float(oat_end) - 3.0) / 5.0, 0.0, 1.0))
                )
            )
            if (
                int(_TUNE["use_ml_critic_v5"])
                and float(_TUNE["critic_alpha_v5"]) * _crit_gate > 0.0
                and m_cnt > 1
                and _crit_m is not None
                and _crit_m.get("kind", "none") == "rl_ensemble"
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
                unc_g = 1.0 / (1.0 + float(_TUNE["critic_unc_k_v5"]) * np.maximum(0.0, v_std_rl))
                maha_g = (
                    np.asarray(_maha_gate(X_cand_rl, _crit_m, float(_TUNE["critic_maha_tau"]), float(_TUNE["critic_maha_kappa"])), dtype=np.float64)
                    if int(_TUNE["critic_maha_gate"])
                    else 1.0
                )
                dv_rl = np.clip((float(v_ref_rl) - v_cand_rl) / r_scale, -0.08, 0.08)
                total_fut += float(_TUNE["critic_alpha_v5"]) * _crit_gate * unc_g * maha_g * dv_rl''',
        "val_bank_and_critic",
    )

    # 9. _optimize_ahu: ashp_online_cap_v1 + partload_dcv_v5 + pass bank_bias/rl_state_base
    src = _replace_once(
        src,
        '''        t_w_avail = self.water_max if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))''',
        '''        _ashp_tw = self._ashp_tw_cap_k if int(_TUNE["ashp_online_cap_v1"]) else self.water_max
        t_w_avail = _ashp_tw if self.is_ashp else float(np.clip(water_temp_now, self.water_min, self.water_max))''',
        "tw_opt",
    )

    src = _replace_once(
        src,
        '''            anchors = np.broadcast_to(anc_v9[None, :], (n_tc, len(anc_v9)))
            p_mat = np.column_stack([p1, p2, p3, p_q25, p_mid, anchors])''',
        '''            p_cols = [p1, p2, p3, p_q25, p_mid, np.broadcast_to(anc_v9[None, :], (n_tc, len(anc_v9)))]
            if int(_TUNE["partload_dcv_v5"]) and ahu_mode == "COMFORT" and float(np.max(p1)) <= 750.0:
                dcv_anc = np.clip(np.array([245.0, 300.0], dtype=np.float64), self._p_min_eff, self._p_max_eff)
                p_cols.append(np.broadcast_to(dcv_anc[None, :], (n_tc, len(dcv_anc))))
            p_mat = np.column_stack(p_cols)''',
        "partload_dcv_pgrid",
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
        "opt_rollout_call",
    )

    src = _replace_once(
        src,
        '''        if self.prev_ahu_on[a_idx] == 1:
            choose_on = cost_on <= cost_off + switch_pen
        else:
            choose_on = cost_on + switch_pen < cost_off''',
        '''        if self.prev_ahu_on[a_idx] == 1:
            _dcv_m = int(_TUNE["partload_dcv_v5"])
            _dcv_ok = (
                (_dcv_m == 2 and bool(np.all(ta >= lo - 0.10)) and bool(np.all(ta <= hi + 0.10)))
                or (_dcv_m >= 3 and bool(np.all(ta >= t_lo)) and bool(np.all(ta <= t_hi)))
            )
            if _dcv_ok and ahu_mode == "COMFORT" and float(np.mean(need_heat | need_cool)) <= 0.45:
                _sp_off = min(switch_pen, 0.10 * max(abs(cost_off), 1e-6))
                choose_on = cost_on <= cost_off + _sp_off
            else:
                choose_on = cost_on <= cost_off + switch_pen
        else:
            choose_on = cost_on + switch_pen < cost_off''',
        "partload_dcv_switch",
    )

    # 10. _get_action_core: sensor_guard_v1 + ashp_online_cap_v1 + Prior (v4/v5 Bayesian) + RL state cache + off_steps_ahu
    src = _replace_once(
        src,
        '''        # Online tankless-ASHP detector: step-1 instantaneous jump/drop or low-load cooldown''',
        '''        if int(_TUNE["sensor_guard_v1"]):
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
        "sensor_guard_v1",
    )

    old_fd_hook = '''        if int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):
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

    new_fd_hook = (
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
'''
        + old_fd_hook
        + '''

        if self.step_count <= 12:
            self._prior_ta_hist.append(t_meas.copy())
            self._prior_oat_hist.append(float(oat_k))
            _prior_m = _V5_ML_MODELS.get("prior") if int(_TUNE["use_ml_prior_v4"]) else None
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
                base_cols = [
                    np.log1p(np.maximum(self.zone_area, 1.0) / 50.0),
                    self._ext_ratio,
                    self._int_ratio,
                    np.full(self.num_zones, float(self._num_floors) / 4.0, dtype=np.float64),
                    np.full(self.num_zones, float(self.num_zones) / 50.0, dtype=np.float64),
                    mean_dt,
                    dt_per_doat,
                    std_dt,
                ]
                if int(_prior_m.get("feature_dim", 8)) == 10:
                    log_v_ext = np.log1p(np.maximum(self.zone_area, 1.0) / np.maximum(self.zone_ext_area, 1.0))
                    nbr_r = np.clip(np.sum(self.adj_g, axis=1) / np.maximum(self.u_ext, 1.0), 0.0, 5.0)
                    base_cols.extend([log_v_ext, nbr_r])
                x_p = np.column_stack(base_cols).astype(np.float64)
                clip_p = float(_prior_m.get("clip", 0.35))
                pred_p = np.asarray(
                    _ml_predict(x_p, _prior_m, clip_min=-clip_p, clip_max=clip_p),
                    dtype=np.float64,
                )
                if pred_p.ndim == 2 and pred_p.shape[1] == 2:
                    g_ood = (
                        np.asarray(_maha_gate(x_p, _prior_m, float(_TUNE["prior_maha_tau"]), float(_TUNE["prior_maha_kappa"])), dtype=np.float64)
                        if int(_TUNE["prior_maha_gate"])
                        else np.ones(self.num_zones, dtype=np.float64)
                    )
                    pred_p = pred_p * g_ood[:, None]
                    fd_ok = bool(int(_TUNE["uext_id_v9"])) and self._fd_done and (not self._fd_aborted)
                    if fd_ok:
                        if int(_TUNE["prior_bayes_v5"]):
                            mean_g = float(np.mean(g_ood))
                            w_ml = mean_g / max(mean_g + float(_TUNE["prior_bayes_cfd"]) * float(self._fd_conf), 1e-6)
                            du_zone = w_ml * float(np.mean(pred_p[:, 0])) + 0.50 * (pred_p[:, 0] - float(np.mean(pred_p[:, 0])))
                            mult_u = np.exp(np.clip(du_zone, -clip_p, clip_p))
                            self.u_ext = np.clip(self.u_ext * mult_u, self.u_ext_min, self.u_ext_max)
                        elif int(_TUNE["prior_fuse_fd"]):
                            du_rel = 0.50 * (pred_p[:, 0] - float(np.mean(pred_p[:, 0])))
                            mult_u = np.exp(np.clip(du_rel, -clip_p, clip_p))
                            self.u_ext = np.clip(self.u_ext * mult_u, self.u_ext_min, self.u_ext_max)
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
    )
    src = _replace_once(src, old_fd_hook, new_fd_hook, "fd_and_prior_hook")

    # 11. Cache 30-D RL state in _get_action_core before _compute_step_context + track off_steps_ahu
    src = _replace_once(
        src,
        '''        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)
        ctx = self._compute_step_context(''',
        '''        w_elec, w_heat = self._energy_weights(hour_f, is_weekday, oat_k)
        if int(_TUNE["use_ml_critic_v5"]):
            m_cad = max(1, int(_TUNE["critic_macro_steps"]))
            if (
                int(_TUNE["critic_fast_v5"])
                and self._cached_crit_rl_states is not None
                and (self._rl_step_counter % m_cad != 0)
                and (bool(comfort_now) == self._prev_rl_comfort_now)
            ):
                self._last_rl_states = self._cached_crit_rl_states
            else:
                self._last_rl_states = self._compute_rl_states_v5(
                    oat_k=oat_k,
                    water_temp_now=water_temp_now,
                    hour_f=hour_f,
                    day_i=day_i,
                    is_weekday=is_weekday,
                    comfort_now=comfort_now,
                    has_people=has_people,
                    w_elec=w_elec,
                )
                self._cached_crit_rl_states = self._last_rl_states
            self._prev_rl_comfort_now = bool(comfort_now)
            self._rl_step_counter += 1
        else:
            self._last_rl_states = None
        ctx = self._compute_step_context(''',
        "rl_state_cache_hook",
    )

    src = _replace_once(
        src,
        '''        self.prev_zone_f_act = zone_f_act''',
        '''        self.off_steps_ahu = np.where(self.prev_ahu_on == 0, self.off_steps_ahu + 1.0, 0.0)
        self.prev_zone_f_act = zone_f_act''',
        "off_steps_update",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    imports = check_ast_imports(out_path)
    print(f"Built {out_path} ({len(src.splitlines())} lines, imports={imports})", flush=True)
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Offline ML + Physics EMPC v_5.py")
    p.add_argument("--base", type=Path, default=BASE_V9_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--ml-bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    p.add_argument("--flag-overrides", type=str, default="{}")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = json.loads(args.flag_overrides) if args.flag_overrides.strip() else {}
    build_v5(
        base_path=args.base,
        out_path=args.out,
        bundle_path=args.ml_bundle if args.ml_bundle.exists() else None,
        flag_overrides=overrides,
    )


if __name__ == "__main__":
    main()
