"""Generate self-contained pure-NumPy Offline ML + Physics EMPC submission (v_8.py)."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ARTIFACTS_DIR, DEFAULT_POLICY_PATH, ML_SUBMISSIONS_DIR

ALLOWED_TOP_IMPORTS = {
    "__future__",
    "collections",
    "json",
    "math",
    "os",
    "pathlib",
    "re",
    "sys",
    "typing",
    "numpy",
    "scipy",
}


def check_ast_imports(path: Path) -> list[str]:
    """Verify submission only imports stdlib + numpy (+ optional scipy) outside __main__."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If):
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for n in sub.names:
                    top_imports.add(n.name.split(".")[0])
            elif isinstance(sub, ast.ImportFrom) and sub.module:
                top_imports.add(sub.module.split(".")[0])
    bad = top_imports - ALLOWED_TOP_IMPORTS
    if bad:
        raise AssertionError(f"Disallowed top-level imports in {path}: {sorted(bad)}")
    return sorted(top_imports)


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise ValueError(f"Anchor {label!r}: expected 1 match, got {cnt}")
    return src.replace(old, new, 1)


def build_v8(
    base_policy: Path,
    weights_path: Path,
    out_path: Path,
    use_ml_oat: int,
    use_ml_res: int,
    use_ml_val: int,
    res_alpha: float,
    val_alpha: float,
) -> Path:
    """Build pure-NumPy v_8.py from v_7.py and exported ML weights."""
    src = base_policy.read_text(encoding="utf-8")
    bundle = json.loads(weights_path.read_text(encoding="utf-8"))
    models_json = json.dumps(bundle["models"], separators=(",", ":"))

    # 1. Embed ML weights, pure-NumPy predictor, and V8_TUNE header
    old_hdr = '''_TUNE_DEFAULTS = {
    "horizon": 5,           # Multi-step MPC rollout steps during occupied period
    "hol_steps": 4,         # Workday 0-occupant steps before holiday shutdown (20 min -> 06:20)
    "margin_min": 0.02,     # Minimum Newsvendor comfort safety buffer (K)
    "margin_max": 0.28,     # Maximum Newsvendor comfort safety buffer (K)
}
try:
    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V7_TUNE", "{}"))}
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


class TransferPolicy:
    """Multi-Zone Graph 2R2C Regularized RLS + Physics-Exact Economic MPC & Boiler/Pump Co-Optimizer (v7)."""

    name = "v_7"'''

    new_hdr = f'''_OAT_XP = np.array([0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0], dtype=np.float64)
_ML_RAW_JSON = {models_json!r}


def _prep_ml_models(raw: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    prepped: dict[str, dict[str, Any]] = {{}}
    for name, m in raw.items():
        d: dict[str, Any] = {{"kind": m.get("kind", "none")}}
        if "horizons" in m:
            d["horizons"] = np.asarray(m["horizons"], dtype=np.float64)
        if d["kind"] == "ridge":
            d["W"] = np.asarray(m["W"], dtype=np.float64)
            d["b"] = np.asarray(m["b"], dtype=np.float64)
        elif d["kind"] == "mlp":
            d["x_mean"] = np.asarray(m["x_mean"], dtype=np.float64)
            d["x_scale"] = np.maximum(np.asarray(m["x_scale"], dtype=np.float64), 1e-12)
            d["W1"] = np.asarray(m["W1"], dtype=np.float64)
            d["b1"] = np.asarray(m["b1"], dtype=np.float64)
            d["W2"] = np.asarray(m["W2"], dtype=np.float64)
            d["b2"] = np.asarray(m["b2"], dtype=np.float64)
        else:
            d["out_dim"] = int(m.get("out_dim", len(m.get("horizons", [])) or 1))
        prepped[name] = d
    return prepped


_ML_MODELS = _prep_ml_models(json.loads(_ML_RAW_JSON))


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
        out = np.zeros(X2.shape[0], dtype=np.float64) if out_dim == 1 else np.zeros((X2.shape[0], out_dim), dtype=np.float64)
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
        raise ValueError(f"Unsupported model kind: {{kind!r}}")
    if clip_min is not None or clip_max is not None:
        out = np.clip(
            out,
            -np.inf if clip_min is None else float(clip_min),
            np.inf if clip_max is None else float(clip_max),
        )
    return out[0] if is_1d else out


_TUNE_DEFAULTS = {{
    "horizon": 5,           # Multi-step MPC rollout steps during occupied period
    "hol_steps": 4,         # Workday 0-occupant steps before holiday shutdown (20 min -> 06:20)
    "margin_min": 0.02,     # Minimum Newsvendor comfort safety buffer (K)
    "margin_max": 0.28,     # Maximum Newsvendor comfort safety buffer (K)
    "use_ml_oat": {int(use_ml_oat)},        # Offline-trained Ridge multi-horizon OAT forecaster
    "use_ml_res": {int(use_ml_res)},        # Offline-trained per-zone thermal residual model
    "use_ml_val": {int(use_ml_val)},        # Offline-trained per-AHU terminal value function V_theta
    "res_alpha": {float(res_alpha)},       # Trust weight on bounded thermal residual
    "val_alpha": {float(val_alpha)},      # Trust weight on deconfounded slab terminal value
}}
try:
    _TUNE = {{**_TUNE_DEFAULTS, **json.loads(os.environ.get("V8_TUNE", "{{}}"))}}
except Exception:
    _TUNE = dict(_TUNE_DEFAULTS)


class TransferPolicy:
    """Offline ML + Multi-Zone Graph 2R2C Physics-Exact Economic MPC (v8)."""

    name = "v_8"'''
    src = _replace_once(src, old_hdr, new_hdr, "header")

    # 2. 289-step OAT history + hour tracking
    old_oat_init = '''        self.oat_hist_24h: deque[float] = deque(maxlen=288)
        self.reheat_avg_w = 0.0'''
    new_oat_init = '''        self.oat_hist_24h: deque[float] = deque(maxlen=289)
        self.reheat_avg_w = 0.0
        self._hour_f = 6.0'''
    src = _replace_once(src, old_oat_init, new_oat_init, "oat_hist_24h")

    # 3. Auxiliary state buffers for residual / value features
    old_qb_init = '''        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 12.0, 200.0, 1200.0)'''
    new_qb_init = '''        self.q_bias = np.zeros(self.num_zones, dtype=np.float64)
        self.q_bias_limit = np.clip(self.zone_area * 12.0, 200.0, 1200.0)
        self.te_est = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.prev_ta_res = np.full(self.num_zones, 294.0, dtype=np.float64)
        self.off_steps_ahu = np.zeros(self.num_ahus, dtype=np.float64)
        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)
        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)'''
    src = _replace_once(src, old_qb_init, new_qb_init, "qb_init")

    # 4. Model 1 (OAT) + Model 2 (Residual helper)
    old_fc = '''    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal OAT forecast blending damped short-term slope and 24-hour diurnal cycle."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        if len(self.oat_hist_24h) >= 288:
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(287, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta = trend_delta
        return oat_now + np.clip(delta, -max_delta, max_delta)'''

    new_fc = '''    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:
        """Causal multi-horizon ML OAT forecaster with 24h diurnal + trend fallback."""
        if n_steps <= 0:
            return np.empty(0, dtype=np.float64)
        ks = np.arange(1, n_steps + 1, dtype=np.float64)
        oat_m = _ML_MODELS.get("oat")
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
            x = np.array(
                [
                    oat_now - float(h[-4]),
                    oat_now - float(h[-13]),
                    oat_now - float(h[-37]),
                    oat_now - float(h[-73]),
                    oat_now - mean_24,
                    std_24,
                    float(h[-286]) - yb,
                    float(h[-283]) - yb,
                    float(h[-277]) - yb,
                    float(h[-265]) - yb,
                    float(h[-241]) - yb,
                    float(h[-217]) - yb,
                    math.sin(hod_rad),
                    math.cos(hod_rad),
                    math.sin(2.0 * hod_rad),
                    math.cos(2.0 * hod_rad),
                ],
                dtype=np.float64,
            )
            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()
            xp = np.concatenate([[0.0], oat_m.get("horizons", _OAT_XP[1:])])
            delta = np.interp(ks, xp, np.concatenate(([0.0], pred_h)))
        elif len(self.oat_hist_24h) >= 288:
            trend_delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)
            idx_k = np.minimum(len(hist_arr) - 1, ks.astype(np.int32))
            diurnal_delta = hist_arr[idx_k] - hist_arr[0]
            delta = 0.35 * trend_delta + 0.65 * diurnal_delta
        else:
            delta = self.d_oat_ema * (1.0 - 0.85 ** ks) / (1.0 - 0.85) * 0.55
        return oat_now + np.clip(delta, -max_delta, max_delta)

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
        """Pure-NumPy per-zone thermal residual prediction, clamped to [-0.35, 0.35] K."""
        res_m = _ML_MODELS.get("residual")
        alpha = float(_TUNE["res_alpha"])
        if (
            not int(_TUNE["use_ml_res"])
            or alpha <= 0.0
            or res_m is None
            or res_m.get("kind", "none") == "none"
            or len(ta) == 0
        ):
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
        return alpha * _ml_predict(X, res_m, clip_min=-0.35, clip_max=0.35)'''
    src = _replace_once(src, old_fc, new_fc, "forecast_oat")

    # 5. Apply Model 2 residual in _observer_step Stage 1 and Stage 2
    old_obs1 = '''        ta_pred, tm_pred = self._step_2state_implicit(
            ta=x_prev_air,
            tm=x_prev_mass,
            oat=h2["oat"],
            q_int=h2["q_int"],
            g_air=g2,
            t_sup=h2["t_sup"],
            q_rh=h2["q_rh"],
        )'''
    new_obs1 = '''        ta_pred, tm_pred = self._step_2state_implicit(
            ta=x_prev_air,
            tm=x_prev_mass,
            oat=h2["oat"],
            q_int=h2["q_int"],
            g_air=g2,
            t_sup=h2["t_sup"],
            q_rh=h2["q_rh"],
        )
        if int(_TUNE["use_ml_res"]) and "te_est" in h2:
            ta_pred = ta_pred + self._predict_ml_res(
                None, x_prev_air, x_prev_mass, h2["te_est"], h2["oat"], x_prev_air,
                g2, h2["q_rh"], k_base, h2["is_comf"], h2["hour_f"],
                h2["d_ta_prev"], h2["off_z"], self.err_ema,
            )'''
    src = _replace_once(src, old_obs1, new_obs1, "obs_stage1")

    old_obs2 = '''        # Stage 2: Propagate filtered X_{k-1} -> true current state X_k via known action_{k-1}
        h1 = self.hist_km1
        ta_now, tm_now = self._step_2state_implicit(
            ta=self.x_lag_air,
            tm=self.x_lag_mass,
            oat=h1["oat"],
            q_int=h1["q_int"],
            g_air=h1["g_air"],
            t_sup=h1["t_sup"],
            q_rh=h1["q_rh"],
        )'''
    new_obs2 = '''        # Stage 2: Propagate filtered X_{k-1} -> true current state X_k via known action_{k-1}
        h1 = self.hist_km1
        ta_now, tm_now = self._step_2state_implicit(
            ta=self.x_lag_air,
            tm=self.x_lag_mass,
            oat=h1["oat"],
            q_int=h1["q_int"],
            g_air=h1["g_air"],
            t_sup=h1["t_sup"],
            q_rh=h1["q_rh"],
        )
        if int(_TUNE["use_ml_res"]) and "te_est" in h1:
            _, _, k_base_now = self._implicit_coeffs()
            ta_now = ta_now + self._predict_ml_res(
                None, self.x_lag_air, self.x_lag_mass, h1["te_est"], h1["oat"], self.x_lag_air,
                h1["g_air"], h1["q_rh"], k_base_now, h1["is_comf"], h1["hour_f"],
                h1["d_ta_prev"], h1["off_z"], self.err_ema,
            )'''
    src = _replace_once(src, old_obs2, new_obs2, "obs_stage2")

    # 6. Model 3 (Value) inside _rollout_future_closed_loop
    old_roll_sig = '''        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
    ) -> tuple[np.ndarray, np.ndarray]:'''
    new_roll_sig = '''        is_cold_all_day: bool = True,
        oat_day_max: float = 290.0,
        te_z: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:'''
    src = _replace_once(src, old_roll_sig, new_roll_sig, "roll_sig")

    old_val_bank = '''            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            total_fut -= val_bank'''
    new_val_bank = '''            val_bank = (
                wh_bank * ((eta_air_h * ca_dt)[None, :] * bank_h + (eta_mass_h * cm_dt_z)[None, :] * bank_tm_h).sum(1)
                + c_cool_fut * ((eta_air_c * ca_dt)[None, :] * bank_c + (eta_mass_c * cm_dt_z)[None, :] * bank_tm_c).sum(1)
            )
            total_fut -= val_bank

            val_m = _ML_MODELS.get("value")
            if (
                int(_TUNE["use_ml_val"])
                and float(_TUNE["val_alpha"]) > 0.0
                and m_cnt > 1
                and val_m is not None
                and val_m.get("kind", "none") != "none"
            ):
                c_lo_m = float(lo.mean())
                c_hi_m = float(hi.mean())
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
                v_ref = float(_ml_predict(base_feat, val_m, clip_min=0.0))
                v_cand = _ml_predict(X_cand, val_m, clip_min=0.0)
                dv_slab = np.clip(v_cand - v_ref, -0.06, 0.06)
                total_fut += float(_TUNE["val_alpha"]) * dv_slab'''
    src = _replace_once(src, old_val_bank, new_val_bank, "val_bank")

    # 7. _optimize_ahu residual + rollout call
    old_opt_prep = '''        n_z_vec = ca_dt * ta + g_m_eff_z * tm + u_ext_z * oat_k + q_inter_z + q_int_z + q_bias_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free'''
    new_opt_prep = '''        q_ml_res_z = np.zeros(n_z, dtype=np.float64)
        if int(_TUNE["use_ml_res"]):
            d_ta_z = ta - self.prev_ta_res[z_idx]
            dt_res_z = self._predict_ml_res(
                z_idx, ta, tm, self.te_est[z_idx], oat_k, self.t_air_est,
                self.prev_zone_f_act[z_idx] * AIR_RHO_CP, np.zeros(n_z, dtype=np.float64),
                k_base_z, comfort_end, ctx["hour_f"], d_ta_z,
                np.full(n_z, self.off_steps_ahu[a_idx]), self.err_ema[z_idx],
            )
            q_ml_res_z = k_base_z * dt_res_z
        n_z_vec = ca_dt * ta + g_m_eff_z * tm + u_ext_z * oat_k + q_inter_z + q_int_z + q_bias_z + q_ml_res_z
        ta_free = n_z_vec / k_base_z
        tm_free = (1.0 - gamma_m_z) * tm + gamma_m_z * ta_free'''
    src = _replace_once(src, old_opt_prep, new_opt_prep, "opt_n_z_vec")

    old_roll_call = '''        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_z, q_bias_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
        )'''
    new_roll_call = '''        roll_fut, roll_tw = self._rollout_future_closed_loop(
            ta_roll, tm_roll, h_roll,
            oat_seq, we_seq, wh_seq,
            water_temp_now, t_ret,
            ca_dt, cm_dt_z, tm_free, g_am_z, g_m_eff_z, gamma_m_z, k_base_z, u_ext_z,
            adj_sub, q_inter_ext_z, q_int_z, q_bias_z + q_ml_res_z,
            lo, hi, t_lo, t_hi, ow, ctx["rem_occ_steps"], comfort_end,
            is_cold_all_day=is_cold_all_day, oat_day_max=oat_day_max,
            te_z=self.te_est[z_idx],
        )'''
    src = _replace_once(src, old_roll_call, new_roll_call, "roll_call")

    # 8. get_action state tracking
    old_obs_call = '''        self._observer_step(t_meas)'''
    new_obs_call = '''        self._hour_f = hour_f
        self._observer_step(t_meas)'''
    src = _replace_once(src, old_obs_call, new_obs_call, "obs_call")

    old_hist_end = '''        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
        }
        self.prev_zone_f_act = zone_f_act'''
    new_hist_end = '''        d_ta_cur = self.t_air_est - self.prev_ta_res
        off_z_cur = self.off_steps_ahu[self._z_ahu_idx].copy()

        self.hist_km2 = self.hist_km1
        self.hist_km1 = {
            "oat": oat_k,
            "q_int": q_int_cur,
            "g_air": zone_g_air,
            "t_sup": zone_t_sup,
            "q_rh": actual_reheat,
            "te_est": self.te_est.copy(),
            "is_comf": comfort_now,
            "hour_f": hour_f,
            "d_ta_prev": d_ta_cur,
            "off_z": off_z_cur,
        }

        if self.step_count == 0:
            self.te_est = t_meas.copy()
        else:
            c_ext = np.maximum(1.0, self.zone_ext_area * 1.65e5)
            ce_dt = c_ext / DT_SEC
            g_ae = self.u_ext * 2.2
            g_eo = self.u_ext * (2.2 / 1.2)
            self.te_est = np.where(
                self.zone_ext_area > 0.1,
                (ce_dt * self.te_est + g_ae * t_meas + g_eo * oat_k) / np.maximum(ce_dt + g_ae + g_eo, 1e-6),
                t_meas,
            )
        self.prev_ta_res = self.t_air_est.copy()
        ahu_on_vec = discrete[: self.num_ahus]
        self.off_steps_ahu = np.where(ahu_on_vec == 0, self.off_steps_ahu + 1.0, 0.0)
        self.prev_zone_f_act = zone_f_act'''
    src = _replace_once(src, old_hist_end, new_hist_end, "hist_km1")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    top_imports = check_ast_imports(out_path)
    print(
        f"[BUILD] Wrote {out_path} ({out_path.stat().st_size} bytes, "
        f"{len(src.splitlines())} lines) | imports={top_imports}"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pure-NumPy Offline ML + Physics EMPC submission from v_7.py + weights.json."
    )
    parser.add_argument("--base-policy", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--weights", type=Path, default=ARTIFACTS_DIR / "weights.json")
    parser.add_argument("--out", type=Path, default=ML_SUBMISSIONS_DIR / "v_8.py")
    parser.add_argument("--use-ml-oat", type=int, default=1)
    parser.add_argument("--use-ml-res", type=int, default=1)
    parser.add_argument("--use-ml-val", type=int, default=0)
    parser.add_argument("--res-alpha", type=float, default=1.0)
    parser.add_argument("--val-alpha", type=float, default=0.25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_v8(
        base_policy=args.base_policy,
        weights_path=args.weights,
        out_path=args.out,
        use_ml_oat=args.use_ml_oat,
        use_ml_res=args.use_ml_res,
        use_ml_val=args.use_ml_val,
        res_alpha=args.res_alpha,
        val_alpha=args.val_alpha,
    )


if __name__ == "__main__":
    main()
