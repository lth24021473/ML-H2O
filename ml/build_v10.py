"""Generate self-contained `submissions/Offline ML + Physics EMPC/v_10.py` from `v_9.py` + `weights.json`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml import ARTIFACTS_DIR, ML_SUBMISSIONS_DIR
from ml.build_submission import check_ast_imports

DEFAULT_BASE = ML_SUBMISSIONS_DIR / "v_9.py"
DEFAULT_WEIGHTS = ARTIFACTS_DIR / "weights.json"
DEFAULT_OUT = ML_SUBMISSIONS_DIR / "v_10.py"


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    count = src.count(target)
    if count != 1:
        raise ValueError(f"Expected exactly 1 match for {label!r}, found {count}")
    return src.replace(target, replacement, 1)


def _replace_line_prefix(src: str, prefix: str, new_line: str, label: str) -> str:
    lines = src.splitlines(keepends=True)
    matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 line with prefix {prefix!r} ({label}), found {len(matches)}")
    idx = matches[0]
    ending = "\r\n" if lines[idx].endswith("\r\n") else "\n"
    lines[idx] = new_line + ending
    return "".join(lines)


def build_v10(
    base_path: Path,
    weights_path: Path,
    out_path: Path,
    res_alpha: float = 1.0,
    val_alpha: float = 0.25,
    use_ml_prior: int = 1,
    use_ml_oat12_daymax: int = 1,
    use_ml_oat: int = 1,
    use_ml_res: int = 1,
    use_ml_val: int = 1,
) -> Path:
    src = base_path.read_text(encoding="utf-8")
    weights = json.loads(weights_path.read_text(encoding="utf-8"))
    models_payload = weights.get("models", weights)
    if not {"oat", "residual", "value", "prior"}.issubset(models_payload.keys()):
        raise ValueError(f"Missing required models in {weights_path}: found {sorted(models_payload.keys())}")

    horizons = [
        int(h)
        for h in weights.get(
            "horizons",
            models_payload.get("oat", {}).get("horizons", [3, 6, 12, 24, 48, 72, 108, 144]),
        )
    ]
    xp_vals = ", ".join(f"{float(v):.1f}" for v in [0.0, *horizons])
    src = _replace_line_prefix(
        src,
        "_OAT_XP = ",
        f"_OAT_XP = np.array([{xp_vals}], dtype=np.float64)",
        "oat_xp",
    )

    raw_json_str = json.dumps(models_payload, separators=(",", ":"))
    src = _replace_line_prefix(
        src,
        "_ML_RAW_JSON = ",
        f"_ML_RAW_JSON = {raw_json_str!r}",
        "ml_raw_json",
    )

    src = _replace_once(
        src,
        '    "use_ml_oat": 1,        # Offline-trained Ridge multi-horizon OAT forecaster\n'
        '    "use_ml_res": 1,        # Offline-trained per-zone thermal residual model\n'
        '    "use_ml_val": 1,        # Offline-trained per-AHU terminal value function V_theta\n'
        '    "res_alpha": 1.0,       # Trust weight on bounded thermal residual\n'
        '    "val_alpha": 0.25,      # Trust weight on deconfounded slab terminal value',
        f'    "use_ml_oat": {int(use_ml_oat)},        # Offline-trained Ridge multi-horizon OAT forecaster (12h)\n'
        f'    "use_ml_res": {int(use_ml_res)},        # Offline-trained per-zone thermal residual model (balanced)\n'
        f'    "use_ml_val": {int(use_ml_val)},        # Offline-trained per-AHU terminal value function V_theta\n'
        f'    "use_ml_prior": {int(use_ml_prior)},      # Offline-trained Day-1 thermal prior multiplier (u_ext, c_mass)\n'
        f'    "use_ml_oat12_daymax": {int(use_ml_oat12_daymax)},  # Blend 12h ML OAT peak forecast into oat_day_max\n'
        f'    "res_alpha": {float(res_alpha)},       # Trust weight on bounded thermal residual\n'
        f'    "val_alpha": {float(val_alpha)},      # Trust weight on deconfounded slab terminal value',
        "ml_tune_defaults",
    )

    src = _replace_once(
        src,
        '    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V9_TUNE", "{}"))}',
        '    _TUNE = {**_TUNE_DEFAULTS, **json.loads(os.environ.get("V10_TUNE", "{}"))}',
        "v10_tune_env",
    )

    src = _replace_once(
        src,
        'class TransferPolicy:\n'
        '    """Offline ML + Dual-Timescale 2R2C + Deep-Freeze Thaw Economic MPC (v9)."""\n'
        '\n'
        '    name = "v_9"',
        'class TransferPolicy:\n'
        '    """Offline ML (10-Building Scaled) + Dual-Timescale 2R2C + Deep-Freeze Thaw EMPC (v10)."""\n'
        '\n'
        '    name = "v_10"',
        "policy_name",
    )

    src = _replace_once(
        src,
        '        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)\n'
        '        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)',
        '        self._ext_ratio = np.clip(self.zone_ext_area / np.maximum(self.zone_area, 1.0), 0.0, 2.0)\n'
        '        self._int_ratio = np.clip(self.zone_int_wall_area / np.maximum(self.zone_area, 1.0), 0.0, 4.0)\n'
        '        self._num_floors = int(self.metadata.get("num_floors", 1))\n'
        '        self._prior_ta_hist: list[np.ndarray] = []\n'
        '        self._prior_oat_hist: list[float] = []\n'
        '        self._prior_applied = False',
        "init_prior_state",
    )

    src = _replace_once(
        src,
        '            x = np.array(\n'
        '                [\n'
        '                    oat_now - float(h[-4]),\n'
        '                    oat_now - float(h[-13]),\n'
        '                    oat_now - float(h[-37]),\n'
        '                    oat_now - float(h[-73]),\n'
        '                    oat_now - mean_24,\n'
        '                    std_24,\n'
        '                    float(h[-286]) - yb,\n'
        '                    float(h[-283]) - yb,\n'
        '                    float(h[-277]) - yb,\n'
        '                    float(h[-265]) - yb,\n'
        '                    float(h[-241]) - yb,\n'
        '                    float(h[-217]) - yb,\n'
        '                    math.sin(hod_rad),\n'
        '                    math.cos(hod_rad),\n'
        '                    math.sin(2.0 * hod_rad),\n'
        '                    math.cos(2.0 * hod_rad),\n'
        '                ],\n'
        '                dtype=np.float64,\n'
        '            )\n'
        '            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()\n'
        '            xp = np.concatenate([[0.0], oat_m.get("horizons", _OAT_XP[1:])])',
        '            hz_list = oat_m.get("horizons", _OAT_XP[1:])\n'
        '            x = np.array(\n'
        '                [\n'
        '                    oat_now - float(h[-4]),\n'
        '                    oat_now - float(h[-13]),\n'
        '                    oat_now - float(h[-37]),\n'
        '                    oat_now - float(h[-73]),\n'
        '                    oat_now - mean_24,\n'
        '                    std_24,\n'
        '                    *[float(h[-289 + int(hz)]) - yb for hz in hz_list],\n'
        '                    math.sin(hod_rad),\n'
        '                    math.cos(hod_rad),\n'
        '                    math.sin(2.0 * hod_rad),\n'
        '                    math.cos(2.0 * hod_rad),\n'
        '                ],\n'
        '                dtype=np.float64,\n'
        '            )\n'
        '            pred_h = np.asarray(_ml_predict(x, oat_m), dtype=np.float64).ravel()\n'
        '            xp = np.concatenate([[0.0], hz_list])',
        "oat_12h_features",
    )

    src = _replace_once(
        src,
        '        oat_day_max = (\n'
        '            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)\n'
        '        )\n'
        '        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)',
        '        oat_day_max = (\n'
        '            float(max(self.oat_hist_24h)) if len(self.oat_hist_24h) >= 48 else (oat_k + 6.0)\n'
        '        )\n'
        '        if (\n'
        '            int(_TUNE["use_ml_oat"])\n'
        '            and int(_TUNE["use_ml_oat12_daymax"])\n'
        '            and len(self.oat_hist_24h) >= 289\n'
        '        ):\n'
        '            oat_fc12 = self._forecast_oat_seq(oat_k, 144, max_delta=12.0)\n'
        '            if len(oat_fc12) > 0:\n'
        '                oat_day_max = max(oat_k, 0.5 * oat_day_max + 0.5 * float(np.max(oat_fc12)))\n'
        '        is_cold_all_day = oat_day_max < (c_lo_w - 4.0)',
        "oat_day_max_12h",
    )

    src = _replace_once(
        src,
        '        self._hour_f = hour_f\n'
        '        self._observer_step(t_meas)',
        '        self._hour_f = hour_f\n'
        '        if self.step_count <= 12:\n'
        '            self._prior_ta_hist.append(t_meas.copy())\n'
        '            self._prior_oat_hist.append(float(oat_k))\n'
        '            if self.step_count == 12 and not self._prior_applied and int(_TUNE["use_ml_prior"]):\n'
        '                prior_m = _ML_MODELS.get("prior")\n'
        '                if (\n'
        '                    prior_m is not None\n'
        '                    and prior_m.get("kind", "none") != "none"\n'
        '                    and len(self._prior_ta_hist) >= 2\n'
        '                    and self.num_zones > 0\n'
        '                ):\n'
        '                    ta_h = np.asarray(self._prior_ta_hist, dtype=np.float64)\n'
        '                    oat_h = np.asarray(self._prior_oat_hist, dtype=np.float64)\n'
        '                    d_ta = np.diff(ta_h, axis=0)\n'
        '                    mean_dt = np.clip(np.mean(d_ta, axis=0), -2.0, 2.0)\n'
        '                    std_dt = np.clip(np.std(d_ta, axis=0), 0.0, 2.0)\n'
        '                    gap_oat = np.maximum(np.abs(np.mean(ta_h, axis=0) - float(np.mean(oat_h))), 1.0)\n'
        '                    dt_per_doat = np.clip((ta_h[-1] - ta_h[0]) / gap_oat, -2.0, 2.0)\n'
        '                    x_p = np.column_stack(\n'
        '                        [\n'
        '                            np.log1p(np.maximum(self.zone_area, 1.0) / 50.0),\n'
        '                            self._ext_ratio,\n'
        '                            self._int_ratio,\n'
        '                            np.full(self.num_zones, float(self._num_floors) / 4.0, dtype=np.float64),\n'
        '                            np.full(self.num_zones, float(self.num_zones) / 50.0, dtype=np.float64),\n'
        '                            mean_dt,\n'
        '                            dt_per_doat,\n'
        '                            std_dt,\n'
        '                        ]\n'
        '                    ).astype(np.float64)\n'
        '                    clip_p = float(prior_m.get("clip", 0.35))\n'
        '                    pred_p = np.asarray(\n'
        '                        _ml_predict(x_p, prior_m, clip_min=-clip_p, clip_max=clip_p),\n'
        '                        dtype=np.float64,\n'
        '                    )\n'
        '                    if pred_p.ndim == 2 and pred_p.shape[1] == 2:\n'
        '                        mult = np.exp(pred_p)\n'
        '                        self.u_ext = np.clip(self.u_ext * mult[:, 0], self.u_ext_min, self.u_ext_max)\n'
        '                        self.c_mass = np.clip(self.c_mass * mult[:, 1], self.c_mass_min, self.c_mass_max)\n'
        '                        self.rls_theta[:, 2] = np.clip(\n'
        '                            self.u_ext / 10.0, self.rls_theta_min[:, 2], self.rls_theta_max[:, 2]\n'
        '                        )\n'
        '                        self.rls_theta0[:, 2] = self.rls_theta[:, 2].copy()\n'
        '                        self._prior_applied = True\n'
        '        self._observer_step(t_meas)',
        "prior_day1_inject",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(src, encoding="utf-8")
    imports = check_ast_imports(out_path)
    print(f"Generated {out_path} ({len(src)} bytes) | AST imports={imports}")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Offline ML + Physics EMPC v_10.py")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--res-alpha", type=float, default=1.0)
    parser.add_argument("--val-alpha", type=float, default=0.25)
    parser.add_argument("--use-ml-prior", type=int, default=1)
    parser.add_argument("--use-ml-oat12-daymax", type=int, default=1)
    parser.add_argument("--use-ml-oat", type=int, default=1)
    parser.add_argument("--use-ml-res", type=int, default=1)
    parser.add_argument("--use-ml-val", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_v10(
        base_path=args.base,
        weights_path=args.weights,
        out_path=args.out,
        res_alpha=args.res_alpha,
        val_alpha=args.val_alpha,
        use_ml_prior=args.use_ml_prior,
        use_ml_oat12_daymax=args.use_ml_oat12_daymax,
        use_ml_oat=args.use_ml_oat,
        use_ml_res=args.use_ml_res,
        use_ml_val=args.use_ml_val,
    )


if __name__ == "__main__":
    main()
