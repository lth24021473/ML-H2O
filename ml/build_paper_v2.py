"""Build clean, reproducible 4-Layer Paper Unified BMS v2 submission (`ver_2_paper.py`).

Builds standalone `submissions/Paper Unified BMS/ver_2_paper.py` from:
  - Physics foundation: `submissions/Physics-based Adaptive EMPC/v_9.py` + verified v1 4-layer hooks
  - Offline ML bundle : `ml/artifacts/paper_v2_ml.json` (12h Ridge OAT + 18-D Maha; 20-sc 3R3C Prior + 8-D Maha)
  - Offline RL bundle : `ml/artifacts/paper_v2_rl_supervisor.json` (5-seed Sign-Consistent Macro Shadow-Price MLP)

Holdout discipline: ZERO overlap with `building_train_7`, `building_train_8`, `ml/gen_scenarios`, `minneapolis`.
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
from ml.build_paper_v1 import (
    BASE_V9_PATH,
    DEFAULT_ML_JSON as V1_ML_JSON,
    PAPER_DEFAULT_FLAGS as V1_DEFAULT_FLAGS,
    _load_ml_bundle,
    _replace_once,
    build_paper_v1,
)

DEFAULT_OUT_PATH = PROJECT_ROOT / "submissions" / "Paper Unified BMS" / "ver_2_paper.py"
DEFAULT_ML_JSON = ARTIFACTS_DIR / "paper_v2_ml.json"
DEFAULT_RL_JSON = ARTIFACTS_DIR / "paper_v2_rl_supervisor.json"

# Reproducibility manifest (20 clean training scenarios across b1/b2/b4/b5)
CLEAN_TRAIN_SCENARIOS_20 = [
    "building_train_1/atlanta_2",
    "building_train_1/denver_7",
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_1/singapore_8",
    "building_train_2/atlanta_3",
    "building_train_2/denver_8",
    "building_train_2/fairbanks_2",
    "building_train_2/phoenix_6",
    "building_train_2/singapore_1",
    "building_train_4/atlanta_5",
    "building_train_4/denver_2",
    "building_train_4/fairbanks_4",
    "building_train_4/phoenix_8",
    "building_train_4/singapore_3",
    "building_train_5/atlanta_6",
    "building_train_5/denver_3",
    "building_train_5/fairbanks_5",
    "building_train_5/phoenix_1",
    "building_train_5/singapore_4",
]
EXCLUDED_HOLDOUTS = ["building_train_7", "building_train_8", "ml/gen_scenarios", "minneapolis"]

V2_DEFAULT_FLAGS: dict[str, int | float] = {
    # Inherited v1 4-layer baseline defaults (override freely via --flags-file)
    "bim_vav_cap_v1": 1,
    "sensor_guard_v1": 1,
    "ashp_online_cap_v1": 1,
    "bilevel_lp_v1": 1,
    "partload_dcv_v1": 1,
    "use_ml_oat": 1,
    "use_ml_oat12_daymax": 1,
    "use_ml_prior_paper": 1,
    "prior_ood_gate_v1": 1,
    "uext_id_v9": 1,
    "use_rl_critic_paper": 0,
    # v2 Gate 1: Bayesian-Fused Prior + Mahalanobis/ASHP/Shoulder Gated OAT
    "prior_maha_gate_v2": 0,
    "prior_maha_tau": 12.0,
    "prior_maha_kappa": 8.0,
    "prior_fuse_fd_v2": 0,
    "oat_maha_gate_v2": 0,
    "oat_maha_tau": 28.0,
    "oat_maha_kappa": 16.0,
    "oat_ashp_off_v2": 0,
    "oat_shoulder_off_v2": 0,
    "oat_daymax_only_v2": 0,
    # v2 Gate 2: Deep Physics Tier-2, Bottleneck Guard, Bilevel LP v2, Fast DCV
    "shared_mat_id": 0,
    "plant_coopt": 0,
    "tou_precool": 0,
    "partload_duty": 0,
    "tight_temper": 0,
    "htc_plan": 0,
    "bottleneck_guard_v2": 0,
    "bilevel_lp_v2": 0,
    "bilevel_fast_cache_v2": 0,
    "dcv_fast_v2": 0,
    # v2 Gate 3: Sign-Consistent Macro Shadow-Price RL Supervisor
    "use_rl_supervisor_v2": 0,
    "rl_sup_alpha": 0.20,
    "rl_sup_unc_k": 1.5,
    "rl_sup_maha_tau": 24.0,
    "rl_sup_maha_kappa": 14.0,
}


def _load_v2_rl_bundle(rl_json: Path | None) -> tuple[dict, dict]:
    if rl_json is None or not rl_json.exists():
        return {"macro_sup": {"kind": "none", "out_dim": 1}}, {"source": "none"}
    data = json.loads(rl_json.read_text(encoding="utf-8"))
    sup = data.get("macro_sup", data.get("critic_ens", {"kind": "none", "out_dim": 1}))
    return {"macro_sup": sup}, data.get("manifest", {"source": str(rl_json.name)})


def build_paper_v2(
    base_path: Path = BASE_V9_PATH,
    out_path: Path = DEFAULT_OUT_PATH,
    ml_json: Path | None = DEFAULT_ML_JSON,
    rl_json: Path | None = DEFAULT_RL_JSON,
    flag_overrides: dict[str, int | float] | None = None,
) -> Path:
    ml_path = ml_json if (ml_json is not None and ml_json.exists()) else V1_ML_JSON
    ml_models, ml_manifest = _load_ml_bundle(ml_path)
    rl_models, rl_manifest = _load_v2_rl_bundle(rl_json)

    merged_flags = dict(V1_DEFAULT_FLAGS)
    merged_flags.update(V2_DEFAULT_FLAGS)
    if flag_overrides:
        for k, v in flag_overrides.items():
            merged_flags[k] = v

    # Render v1 base transform into memory via out_path, then upgrade cleanly to v2
    build_paper_v1(
        base_path=base_path,
        out_path=out_path,
        ml_json=ml_path,
        rl_json=None,
        flag_overrides=merged_flags,
    )
    src = out_path.read_text(encoding="utf-8").replace("\r\n", "\n")

    # 1. Replace top provenance docstring with explicit v2 reproducibility manifest
    v1_doc_end = '  - Holdout policy    : ZERO overlap with building_train_7, building_train_8, ml/gen_scenarios, minneapolis\n"""'
    manifest_summary = {
        "train_scenarios_count": len(CLEAN_TRAIN_SCENARIOS_20),
        "train_scenarios": CLEAN_TRAIN_SCENARIOS_20,
        "excluded_holdouts": EXCLUDED_HOLDOUTS,
        "ml_artifact": str(ml_path.name) if ml_path is not None else "none",
        "rl_artifact": str(rl_json.name) if (rl_json is not None and rl_json.exists()) else "none",
        "default_flags": merged_flags,
    }
    v2_doc = f'''"""Paper-Unified 4-Layer BIM-Informed Bi-Level Adaptive BMS v2 (ver_2_paper).

Provenance & Reproducibility Manifest:
  - Base physics core : submissions/Physics-based Adaptive EMPC/v_9.py + ver_1_paper hooks
  - Builder script    : ml/build_paper_v2.py
  - Offline ML source : ml/train_v4_oat.py + ml/train_paper_v2_ml.py (20 clean scenarios)
  - Offline ML meta   : {json.dumps(ml_manifest, separators=(",", ":"))}
  - Offline RL source : ml/train_paper_v2_rl.py (5-seed Sign-Consistent Macro Shadow-Price MLP)
  - Offline RL meta   : {json.dumps(rl_manifest, separators=(",", ":"))}
  - Manifest JSON     : {json.dumps(manifest_summary, separators=(",", ":"))}
"""'''
    idx_doc = src.find(v1_doc_end)
    if idx_doc < 0:
        raise ValueError("Could not locate v1 docstring end marker")
    src = v2_doc + src[idx_doc + len(v1_doc_end) :]

    # 2. Switch env tune loader to VER2_TUNE / VER2_TUNE_JSON
    src = _replace_once(
        src,
        'for _env_k in ("VER1_TUNE", "VER1_TUNE_JSON"):',
        'for _env_k in ("VER2_TUNE", "VER2_TUNE_JSON"):',
        "env_tune_v2",
    )

    # 3. Embed _PAPER_V2_RL_RAW_JSON and upgrade _prep_ml_models to preserve x_mean/x_inv_cov + add _maha_gate + _softplus_ens_forward
    v2_rl_raw_str = json.dumps(rl_models, separators=(",", ":"))
    src = _replace_once(
        src,
        '_PAPER_RL_RAW_JSON = \'{"critic_ens":{"kind":"none","out_dim":1}}\'',
        f'_PAPER_RL_RAW_JSON = \'{{"critic_ens":{{"kind":"none","out_dim":1}}}}\'\n_PAPER_V2_RL_RAW_JSON = {v2_rl_raw_str!r}',
        "embed_v2_rl_json",
    )

    src = _replace_once(
        src,
        '''        if "horizons" in d:
            d["horizons"] = np.asarray(d["horizons"], dtype=np.float64)''',
        '''        if "x_mean" in d and kind != "mlp":
            d["x_mean"] = np.ascontiguousarray(d["x_mean"], dtype=np.float64)
        if "x_inv_cov" in d:
            d["x_inv_cov"] = np.ascontiguousarray(d["x_inv_cov"], dtype=np.float64)
        if "horizons" in d:
            d["horizons"] = np.asarray(d["horizons"], dtype=np.float64)''',
        "prep_ml_maha_stats",
    )

    src = _replace_once(
        src,
        '_PAPER_RL_MODELS = {k: _prep_rl_ensemble(v) for k, v in json.loads(_PAPER_RL_RAW_JSON).items()}',
        '''def _maha_gate(X: np.ndarray, model: dict[str, Any], tau: float, kappa: float) -> np.ndarray | float:
    """Smooth Mahalanobis OOD decay weight in (0, 1]; returns 1.0 if stats unavailable."""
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
    return float(g[0]) if is_1d else g


def _prep_sup_ensemble(model: dict[str, Any] | None) -> dict[str, Any]:
    d = _prep_rl_ensemble(model)
    if isinstance(model, dict):
        if "x_mean" in model and d.get("kind") == "rl_ensemble":
            d["x_mean"] = np.ascontiguousarray(model["x_mean"], dtype=np.float64)
        if "x_inv_cov" in model:
            d["x_inv_cov"] = np.ascontiguousarray(model["x_inv_cov"], dtype=np.float64)
    return d


def _sup_softplus_forward(x: np.ndarray, ensemble: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
    """Forward pass through 5-seed Macro Shadow-Price MLP with softplus >= 0 output."""
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    x2 = arr[None, :] if is_1d else arr
    if not isinstance(ensemble, dict) or ensemble.get("kind", "none") != "rl_ensemble":
        z = np.zeros(x2.shape[0], dtype=np.float64)
        return (float(z[0]), float(z[0])) if is_1d else (z, z)
    if ensemble.get("_batched"):
        h = (x2[None, :, :] - ensemble["_xm3"]) / ensemble["_xs3"]
        w3 = ensemble["_w3"]
        b3 = ensemble["_b3"]
        for i in range(len(w3) - 1):
            h = np.tanh(h @ w3[i] + b3[i])
        raw = h @ w3[-1] + b3[-1]
        if raw.shape[2] == 1:
            raw = raw[:, :, 0]
        m = np.log1p(np.exp(np.clip(raw, -20.0, 20.0)))
        mean_m = np.mean(m, axis=0)
        std_m = np.std(m, axis=0)
        return (float(mean_m[0]), float(std_m[0])) if is_1d else (mean_m, std_m)
    preds = []
    for mem in ensemble.get("models", []):
        raw, _ = _rl_ens_forward(x2, mem)
        preds.append(np.log1p(np.exp(np.clip(np.asarray(raw, dtype=np.float64), -20.0, 20.0))))
    if not preds:
        z = np.zeros(x2.shape[0], dtype=np.float64)
        return (float(z[0]), float(z[0])) if is_1d else (z, z)
    st = np.stack(preds, axis=0)
    mean_m = np.mean(st, axis=0)
    std_m = np.std(st, axis=0)
    return (float(mean_m[0]), float(std_m[0])) if is_1d else (mean_m, std_m)


_PAPER_RL_MODELS = {k: _prep_rl_ensemble(v) for k, v in json.loads(_PAPER_RL_RAW_JSON).items()}
_PAPER_V2_RL_MODELS = {k: _prep_sup_ensemble(v) for k, v in json.loads(_PAPER_V2_RL_RAW_JSON).items()}''',
        "v2_maha_and_sup_helpers",
    )

    # 4. Initialize v2 state trackers in __init__ (set_external_macro_shift + v2 bilevel cache)
    src = _replace_once(
        src,
        "        self._last_critic_std = np.zeros(self.num_ahus, dtype=np.float64)",
        """        self._last_critic_std = np.zeros(self.num_ahus, dtype=np.float64)
        self._ext_macro_shift: dict[int, float] | None = None
        self._ext_macro_sup: dict[str, Any] | None = None""",
        "init_v2_trackers",
    )

    # 5. Add set_external_macro_shift & macro feature extraction & _predict_macro_shadow_price,
    #    and upgrade _run_bilevel_thermal_planner with bilevel_lp_v2 + bilevel_fast_cache_v2 + RL supervisor
    src = _replace_once(
        src,
        '''    def _run_bilevel_thermal_planner(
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

        n_macro = min(48, max(2, int(round(float(rem_occ_steps) * DT_SEC / 900.0))))''',
        '''    def set_external_macro_shift(self, shifts_by_ahu: dict[int, float] | float | None) -> None:
        """Set external per-AHU 15-min macro slab-target shifts for RL data collection."""
        if shifts_by_ahu is None:
            self._ext_macro_shift = None
        elif isinstance(shifts_by_ahu, Mapping):
            self._ext_macro_shift = {int(k): float(np.clip(v, -0.5, 0.5)) for k, v in shifts_by_ahu.items()}
        else:
            v = float(np.clip(shifts_by_ahu, -0.5, 0.5))
            self._ext_macro_shift = {int(c["ahu_idx"]): v for c in self.ahu_controllers}

    def set_external_macro_supervisor(self, model: dict[str, Any] | None) -> None:
        self._ext_macro_sup = _prep_sup_ensemble(model) if model is not None else None

    def extract_ahu_macro_features(
        self,
        ai: int,
        zi: np.ndarray,
        oat_k: float,
        hour_f: float,
        c_lo: float,
        c_hi: float,
        rem_occ_steps: int,
        oat_m: np.ndarray,
        we_m: np.ndarray,
        wh_m: np.ndarray,
        we_now: float,
        wh_now: float,
    ) -> np.ndarray:
        """Build scale-free 24-D macro belief state vector per AHU."""
        ta = self.t_air_est[zi]
        tm = self.t_mass_est[zi]
        d_oa6 = float(oat_m[min(len(oat_m) - 1, 23)]) - oat_k if len(oat_m) > 0 else 0.0
        d_oa12 = float(oat_m[-1]) - oat_k if len(oat_m) > 0 else 0.0
        we_fut = float(np.max(we_m)) if len(we_m) > 0 else we_now
        wh_fut = float(np.mean(wh_m)) if len(wh_m) > 0 else wh_now
        hod = ((hour_f % 24.0) / 24.0) * (2.0 * math.pi)
        act_f = float(np.mean((ta < c_lo + 0.3) | (ta > c_hi - 0.3)))
        c_m_tot = max(1.0e5, float(self.c_mass[zi].sum()))
        u_e_tot = max(1.0, float(self.u_ext[zi].sum()))
        feat = np.array(
            [
                (float(np.mean(ta)) - c_lo) / 5.0,
                (float(np.min(ta)) - c_lo) / 5.0,
                (float(np.max(ta)) - c_hi) / 5.0,
                (float(np.dot(self.c_mass[zi], tm) / c_m_tot) - c_lo) / 5.0,
                (float(np.min(tm)) - c_lo) / 5.0,
                (float(np.max(tm)) - c_hi) / 5.0,
                (oat_k - c_lo) / 20.0,
                (oat_k - c_hi) / 20.0,
                d_oa6 / 10.0,
                d_oa12 / 10.0,
                math.sin(hod),
                math.cos(hod),
                math.sin(2.0 * hod),
                math.cos(2.0 * hod),
                float(np.clip(we_fut / max(we_now, 1e-12) - 1.0, -1.0, 2.0)),
                float(np.clip(wh_fut / max(wh_now, 1e-12) - 1.0, -1.0, 2.0)),
                min(1.0, float(rem_occ_steps) / 156.0),
                float(np.mean(self._ext_ratio[zi])),
                math.log1p(c_m_tot / (max(1, len(zi)) * 1.0e6)),
                math.log1p(u_e_tot / max(1, len(zi)) / 100.0),
                act_f,
                float(np.clip(float(np.mean(self.err_ema[zi])) / 0.5, 0.0, 4.0)),
                float(np.clip(float(np.mean(self.q_bias[zi])) / 300.0, -3.0, 3.0)),
                float(self._ashp_cap_est_w / 400000.0) if self.is_ashp else 1.0,
            ],
            dtype=np.float64,
        )
        return np.clip(np.nan_to_num(feat, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def _predict_macro_shadow_price(
        self,
        x_macro: np.ndarray,
        oat_k: float,
        c_lo: float,
        c_hi: float,
        is_peak_soon: bool,
        is_ashp: bool,
    ) -> tuple[float, float, float]:
        """Sign-consistent softplus shadow price lambda_m(s) with Dual OOD Gate."""
        if is_ashp:
            return 0.0, 0.0, 0.0
        sup_m = self._ext_macro_sup if self._ext_macro_sup is not None else _PAPER_V2_RL_MODELS.get("macro_sup")
        if sup_m is None or sup_m.get("kind", "none") == "none":
            return 0.0, 0.0, 0.0
        if oat_k < c_lo - 2.0:
            sign = -1.0
        elif oat_k > c_hi - 2.0 and is_peak_soon:
            sign = 1.0
        else:
            return 0.0, 0.0, 0.0
        m_mean, m_std = _sup_softplus_forward(x_macro, sup_m)
        g_maha = float(_maha_gate(x_macro, sup_m, float(_TUNE["rl_sup_maha_tau"]), float(_TUNE["rl_sup_maha_kappa"])))
        g_ens = 1.0 / (1.0 + float(_TUNE["rl_sup_unc_k"]) * float(m_std) / max(float(m_mean), 0.05))
        g_dual = g_maha * g_ens
        lam_m = sign * float(m_mean)
        return float(lam_m), float(m_std), float(g_dual)

    def _run_bilevel_thermal_planner(
        self,
        oat_k: float,
        hour_f: float,
        day_i: int,
        rem_occ_steps: int,
        band_lo: np.ndarray,
        band_hi: np.ndarray,
    ) -> dict[int, float]:
        """Layer 3 Upper-Level Bi-Level LP (HiGHS) + 1D DP + Sign-Consistent RL Supervisor."""
        if self._ext_macro_shift is not None:
            return dict(self._ext_macro_shift)
        fast_cache = bool(int(_TUNE["bilevel_fast_cache_v2"]))
        slot_key = (int(day_i), int(hour_f * (2.0 if fast_cache else 4.0)))
        cached = self._bilevel_cache.get("slot")
        tm_global = float(np.mean(self.t_mass_est)) if self.num_zones > 0 else 294.0
        if (
            cached == slot_key
            and abs(float(oat_k) - float(self._bilevel_cache.get("oat_k", -1.0e9))) < (1.5 if fast_cache else 2.0)
            and ((not fast_cache) or abs(tm_global - float(self._bilevel_cache.get("tm_global", -1.0e9))) < 0.25)
            and isinstance(self._bilevel_cache.get("shifts"), dict)
        ):
            return self._bilevel_cache["shifts"]

        n_macro = min(48, max(2, int(round(float(rem_occ_steps) * DT_SEC / 900.0))))''',
        "bilevel_v2_header",
    )

    src = _replace_once(
        src,
        '''                q_cap_w = max(5000.0, float(len(zi)) * 6500.0)''',
        '''                if int(_TUNE["bilevel_lp_v2"]):
                    q_cap_w = max(5000.0, float(len(zi)) * float(self._vav_max_flow) * AIR_RHO_CP * 12.0)
                    if self.is_ashp:
                        q_cap_w = min(q_cap_w, max(5000.0, float(self._ashp_cap_est_w) / max(1, self.num_ahus)))
                    q_dist = float(
                        np.clip(
                            float(
                                np.sum(
                                    self.zone_area[zi] * 10.0
                                    + (1.5 * OCC_SENSIBLE_HEAT_W if rem_occ_steps > 0 else 0.0)
                                    + self.q_bias[zi]
                                )
                            ),
                            -0.35 * q_cap_w,
                            0.35 * q_cap_w,
                        )
                    )
                else:
                    q_cap_w = max(5000.0, float(len(zi)) * 6500.0)
                    q_dist = 0.0''',
        "bilevel_v2_qcap",
    )

    src = _replace_once(
        src,
        '''                        if k == 0:
                            b_eq[k] = decay * t_m0 + (1.0 - decay) * float(oat_m[0])
                        else:
                            a_eq[k, k - 1] = -decay
                            b_eq[k] = (1.0 - decay) * float(oat_m[k])''',
        '''                        if k == 0:
                            b_eq[k] = decay * t_m0 + (1.0 - decay) * float(oat_m[0]) + gain_q * q_dist
                        else:
                            a_eq[k, k - 1] = -decay
                            b_eq[k] = (1.0 - decay) * float(oat_m[k]) + gain_q * q_dist''',
        "bilevel_v2_lp_qdist",
    )

    src = _replace_once(
        src,
        '''                        tm_next = (
                            decay * grid_tm[:, None]
                            + (1.0 - decay) * float(oat_m[k])
                            + gain_q * q_grid[None, :]
                        )''',
        '''                        tm_next = (
                            decay * grid_tm[:, None]
                            + (1.0 - decay) * float(oat_m[k])
                            + gain_q * (q_grid[None, :] + q_dist)
                        )''',
        "bilevel_v2_dp_qdist",
    )

    src = _replace_once(
        src,
        '''                        tm_cur = decay * tm_cur + (1.0 - decay) * float(oat_m[k]) + gain_q * q_v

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

        self._bilevel_cache = {"slot": slot_key, "oat_k": float(oat_k), "shifts": shifts}''',
        '''                        tm_cur = decay * tm_cur + (1.0 - decay) * float(oat_m[k]) + gain_q * (q_v + q_dist)

                if n_macro >= 2:
                    if float(np.mean(q_h_opt)) >= float(np.mean(q_c_opt)):
                        raw_sig = (float(q_h_opt[0]) - float(np.mean(q_h_opt[1:]))) / q_cap_w
                    else:
                        raw_sig = (float(q_c_opt[0]) - float(np.mean(q_c_opt[1:]))) / q_cap_w
                else:
                    raw_sig = 0.0
                sh_val = float(np.clip(0.25 * raw_sig, -0.35, 0.35)) if math.isfinite(raw_sig) else 0.0

                if int(_TUNE["use_rl_supervisor_v2"]):
                    we_now, wh_now = self._energy_weights(hour_f, is_wd, float(oat_k))
                    is_pk_soon = is_wd and (float(np.max(we_m)) > we_now * 1.05 if len(we_m) > 0 else False)
                    x_mac = self.extract_ahu_macro_features(
                        ai, zi, float(oat_k), float(hour_f), c_lo, c_hi,
                        rem_occ_steps, oat_m, we_m, wh_m, we_now, wh_now,
                    )
                    lam_m, _, g_dual = self._predict_macro_shadow_price(
                        x_mac, float(oat_k), c_lo, c_hi, is_pk_soon, self.is_ashp,
                    )
                    rl_shift = float(np.clip(float(_TUNE["rl_sup_alpha"]) * g_dual * abs(lam_m), -0.30, 0.30))
                    sh_val = float(np.clip(sh_val + rl_shift, -0.35, 0.35))
                shifts[ai] = sh_val
            except Exception:
                shifts[ai] = 0.0

        self._bilevel_cache = {
            "slot": slot_key,
            "oat_k": float(oat_k),
            "tm_global": tm_global,
            "shifts": shifts,
        }''',
        "bilevel_v2_rl_supervisor_shift",
    )

    # 6. Upgrade _forecast_oat_seq + oat_day_max with Mahalanobis/ASHP/Shoulder/Daymax gating
    src = _replace_once(
        src,
        '''            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
            xp = np.concatenate([[0.0], hz_list])
            delta = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))''',
        '''            use_full_oat_v2 = True
            if int(_TUNE["oat_daymax_only_v2"]) and max_delta < 10.0:
                use_full_oat_v2 = False
            elif int(_TUNE["oat_ashp_off_v2"]) and self.is_ashp:
                use_full_oat_v2 = False
            elif int(_TUNE["oat_shoulder_off_v2"]) and (283.15 <= oat_now <= 298.15):
                use_full_oat_v2 = False

            if not use_full_oat_v2:
                hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
                idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
                diurnal_delta = hist_arr[idx_k] - hist_arr[0]
                trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
                delta = 0.35 * trend_delta + 0.65 * diurnal_delta
            else:
                pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
                xp = np.concatenate([[0.0], hz_list])
                delta_ml = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))
                if int(_TUNE["oat_maha_gate_v2"]):
                    g_oat = float(
                        _maha_gate(x, oat_m, float(_TUNE["oat_maha_tau"]), float(_TUNE["oat_maha_kappa"]))
                    )
                    if g_oat < 0.999:
                        hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
                        idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
                        diurnal_delta = hist_arr[idx_k] - hist_arr[0]
                        trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
                        delta_phys = 0.35 * trend_delta + 0.65 * diurnal_delta
                        delta = g_oat * delta_ml + (1.0 - g_oat) * delta_phys
                    else:
                        delta = delta_ml
                else:
                    delta = delta_ml''',
        "forecast_oat_seq_v2",
    )

    # 7. Gate 2 bottleneck_guard_v2 inside _compute_step_context COMFORT
    src = _replace_once(
        src,
        '''        if int(_TUNE["htc_plan"]):''',
        '''        if int(_TUNE["bottleneck_guard_v2"]) and oat_k < float(band_lo.mean()) - 4.0 and self.num_zones > 0:
            tau_z_est = self.c_mass / np.maximum(self.u_ext, 1.0)
            tau_med = max(float(np.median(tau_z_est)), 600.0)
            slow_perim = (tau_z_est > 1.35 * tau_med) & (self._ext_ratio > 0.0) & (self.t_air_est < band_lo + 0.45)
            if np.any(slow_perim):
                lift_bn = np.minimum(0.18, 0.06 + 0.35 * self._err_neg_ema)
                target_lo = np.where(
                    slow_perim,
                    np.minimum(band_hi - 0.20, np.maximum(target_lo, band_lo + lift_bn)),
                    target_lo,
                )

        if int(_TUNE["htc_plan"]):''',
        "bottleneck_guard_v2",
    )

    # 8. Gate 2 dcv_fast_v2 inside _optimize_ahu pgrid sweep
    src = _replace_once(
        src,
        '''            if int(_TUNE["partload_dcv_v1"]) and ahu_mode == "COMFORT" and float(np.max(p1)) <= 750.0:
                dcv_anc = np.clip(np.array([245.0, 300.0], dtype=np.float64), self._p_min_eff, self._p_max_eff)
                p_cols.append(np.broadcast_to(dcv_anc[None, :], (n_tc, len(dcv_anc))))''',
        '''            _dcv_ok = int(_TUNE["partload_dcv_v1"]) and ahu_mode == "COMFORT" and float(np.max(p1)) <= (
                650.0 if int(_TUNE["dcv_fast_v2"]) else 750.0
            )
            if _dcv_ok and int(_TUNE["dcv_fast_v2"]) and float(np.mean(need_heat | need_cool)) > 0.80:
                _dcv_ok = False
            if _dcv_ok:
                dcv_anc = np.clip(np.array([245.0, 300.0], dtype=np.float64), self._p_min_eff, self._p_max_eff)
                p_cols.append(np.broadcast_to(dcv_anc[None, :], (n_tc, len(dcv_anc))))''',
        "dcv_fast_v2",
    )

    # 9. Gate 1: Run uext_id_v9 BEFORE Day-1 Prior when prior_fuse_fd_v2=1 + Maha gate + relative Bayesian fusion
    old_prior_fd_block = '''        self._hour_f = hour_f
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
                    self._fd_done = True'''

    new_prior_fd_block = '''        self._hour_f = hour_f
        _fuse_fd_v2 = bool(int(_TUNE["prior_fuse_fd_v2"]))
        if _fuse_fd_v2 and int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted):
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
                    if int(_TUNE["prior_maha_gate_v2"]) and (_prior_m.get("x_inv_cov") is not None):
                        _g_ood = np.asarray(
                            _maha_gate(x_p, _prior_m, float(_TUNE["prior_maha_tau"]), float(_TUNE["prior_maha_kappa"])),
                            dtype=np.float64,
                        )
                        pred_p = pred_p * _g_ood[:, None]
                    elif int(_TUNE["prior_ood_gate_v1"]):
                        _z_p = (x_p - _PRIOR_PAPER_X_MEAN[None, :]) / _PRIOR_PAPER_X_STD[None, :]
                        _d_p = np.sqrt(np.mean(_z_p * _z_p, axis=1))
                        _g_ood = 1.0 / (1.0 + 0.15 * (np.maximum(0.0, _d_p - 2.0) ** 2))
                        pred_p = pred_p * _g_ood[:, None]
                    fd_ok = bool(int(_TUNE["uext_id_v9"])) and self._fd_done and (not self._fd_aborted)
                    if _fuse_fd_v2 and fd_ok:
                        du_rel = 0.50 * (pred_p[:, 0] - float(np.mean(pred_p[:, 0])))
                        mult_u = np.exp(np.clip(du_rel, -clip_p, clip_p))
                    else:
                        mult_u = np.exp(pred_p[:, 0])
                    self.u_ext = np.clip(self.u_ext * mult_u, self.u_ext_min, self.u_ext_max)
                    self.c_mass = np.clip(self.c_mass * np.exp(pred_p[:, 1]), self.c_mass_min, self.c_mass_max)
                    self.rls_theta[:, 2] = np.clip(
                        self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]
                    )
                    self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()
                    if _fuse_fd_v2:
                        self._rls_theta_geom[:, 2] = self.rls_theta0[:, 2].copy()
                    self._prior_applied = True

        if (not _fuse_fd_v2) and int(_TUNE["uext_id_v9"]) and (not self._fd_done) and (not self._fd_aborted) and (not self._prior_applied):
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

    src = _replace_once(src, old_prior_fd_block, new_prior_fd_block, "prior_fd_fusion_v2")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build clean reproducible ver_2_paper.py")
    p.add_argument("--base", type=Path, default=BASE_V9_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    p.add_argument("--ml-json", type=Path, default=DEFAULT_ML_JSON)
    p.add_argument("--rl-json", type=Path, default=DEFAULT_RL_JSON)
    p.add_argument("--flags-file", type=Path, default=None)
    p.add_argument("--flags-json", type=str, default="{}")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.flags_file is not None:
        overrides = json.loads(args.flags_file.read_text(encoding="utf-8"))
    elif args.flags_json.strip():
        overrides = json.loads(args.flags_json)
    else:
        overrides = {}
    out = build_paper_v2(
        base_path=args.base,
        out_path=args.out,
        ml_json=args.ml_json,
        rl_json=args.rl_json,
        flag_overrides=overrides,
    )
    print(f"Built {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
