"""Build the standalone V10 policy from V9 and the models exported with V8."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from submissions.registry import resolve_policy_path
from v10_residual import transform as add_residual
from v10_value import transform as add_value


V9 = resolve_policy_path("v_9")
V8_ML = resolve_policy_path("v_8")
OUTPUT = resolve_policy_path("v_10")


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Expected one source anchor: {old[:100]!r}")
    return source.replace(old, new, 1)


def add_oat(source: str) -> str:
    source = replace_once(
        source, "deque(maxlen=288)",
        'deque(maxlen=289 if _TUNE["use_ml_oat"] else 288)\n'
        "        self._oat_ml_delta: np.ndarray | None = None",
    )
    source = replace_once(
        source,
        "        self.oat_hist_24h.append(oat_k)\n",
        "        self.oat_hist_24h.append(oat_k)\n        self._update_ml_oat(hour_f)\n",
    )
    source = replace_once(
        source,
        "    def _forecast_oat_seq(self, oat_now: float, n_steps: int, max_delta: float = 4.0) -> np.ndarray:\n",
        '''    def _update_ml_oat(self, hour_f: float) -> None:
        if not _TUNE["use_ml_oat"] or len(self.oat_hist_24h) < 289:
            return
        history = np.asarray(self.oat_hist_24h, dtype=np.float64)
        window = history[-288:]
        now = history[-1]
        yesterday = history[0]
        horizons = _ML_MODELS["oat"]["horizons"].astype(np.intp)
        phase = hour_f * math.tau / 24.0
        # Match the training feature order using only already observed samples.
        features = np.concatenate((
            now - history[-1 - np.array([3, 12, 36, 72])],
            [now - window.mean(), window.std()],
            history[horizons] - yesterday,
            [math.sin(phase), math.cos(phase), math.sin(2 * phase), math.cos(2 * phase)],
        ))
        prediction = _ml_predict(features, _ML_MODELS["oat"])
        self._oat_ml_delta = prediction if np.all(np.isfinite(prediction)) else None

    def _forecast_oat_seq(
        self,
        oat_now: float,
        n_steps: int,
        max_delta: float = 4.0,
        *,
        for_storage: bool = False,
    ) -> np.ndarray:
''',
    )
    source = replace_once(
        source,
        "            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)\n",
        "            hist_arr = np.asarray(self.oat_hist_24h, dtype=np.float64)[-288:]\n",
    )
    source = replace_once(
        source,
        "float(max(self.oat_hist_24h))",
        "float(max(list(self.oat_hist_24h)[-288:]))",
    )
    source = replace_once(
        source,
        "        return oat_now + np.clip(delta, -max_delta, max_delta)\n",
        '''        if self._oat_ml_delta is not None and (for_storage or not _TUNE["oat_bank_only"]):
            horizons = _ML_MODELS["oat"]["horizons"]
            last_horizon = horizons[-1]
            learned = np.interp(ks, np.r_[0.0, horizons], np.r_[0.0, self._oat_ml_delta])
            correction = learned - delta
            beyond = ks > last_horizon
            if np.any(beyond):
                # Fade the learned correction back to the V9 forecast beyond 6 h.
                boundary = int(last_horizon) - 1
                decay = np.maximum(0.0, (288.0 - ks[beyond]) / (288.0 - last_horizon))
                correction[beyond] = correction[boundary] * decay
            delta += float(np.clip(_TUNE["oat_alpha"], 0.0, 1.0)) * correction
        return oat_now + np.clip(delta, -max_delta, max_delta)
''',
    )
    old = "self._forecast_oat_seq(oat, future_steps, max_delta=20.0)"
    if source.count(old) != 2:
        raise ValueError("Expected two outdoor-air storage planners")
    return source.replace(old, "self._forecast_oat_seq(oat, future_steps, max_delta=20.0, for_storage=True)")


def build(defaults: dict[str, float]) -> str:
    source = V9.read_text(encoding="utf-8")
    v8 = V8_ML.read_text(encoding="utf-8")
    start = v8.index("_ML_RAW_JSON = ")
    stop = v8.index("_TUNE_DEFAULTS = ", start)
    source = replace_once(source, "_TUNE_DEFAULTS = ", v8[start:stop] + "_TUNE_DEFAULTS = ")
    switches = dict(
        use_ml_oat=1, oat_alpha=1.0, oat_bank_only=1,
        use_ml_res=0, res_alpha=0.5, use_ml_val=0, val_alpha=0.25,
    )
    if defaults.keys() - switches.keys() or any(type(v) not in (int, float) for v in defaults.values()):
        raise ValueError("Expected numeric V10 model settings")
    switches.update(defaults)
    lines = "".join(f'    "{name}": {value!r},\n' for name, value in switches.items())
    source = replace_once(source, "_TUNE_DEFAULTS = {\n", "_TUNE_DEFAULTS = {\n" + lines)
    source = replace_once(source, '"V9_TUNE"', '"V10_TUNE"')
    source = replace_once(source, '    name = "v_9"', '    name = "v_10"')
    source = replace_once(
        source,
        '"""Causal MPC with optional occupied-hour outdoor-air thermal storage."""',
        '"""Economic MPC with outdoor-air thermal storage and trained model corrections."""',
    )
    return add_value(add_residual(add_oat(source)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defaults", type=json.loads, default={})
    args = parser.parse_args()
    source = build(args.defaults)
    ast.parse(source, filename=str(OUTPUT))
    OUTPUT.write_text(source, encoding="utf-8", newline="\n")
    print(OUTPUT)


if __name__ == "__main__":
    main()
