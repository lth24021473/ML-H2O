"""Validate, bundle, and export compact pure-NumPy ML weights for submissions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml import ARTIFACTS_DIR
from ml.features import (
    OAT_FEATURE_NAMES,
    OAT_HORIZONS,
    PRIOR_FEATURE_NAMES,
    RESIDUAL_FEATURE_NAMES,
    VALUE_FEATURE_NAMES,
    predict_linear_or_mlp,
    predict_oat_seq,
)

MODEL_SPECS = {
    "oat": {
        "file": "oat_model.json",
        "dataset": "oat_dataset.npz",
        "x_key": "X_hold",
        "n_features": len(OAT_FEATURE_NAMES),
        "out_dim": len(OAT_HORIZONS),
        "feature_names": OAT_FEATURE_NAMES,
    },
    "residual": {
        "file": "residual_model.json",
        "dataset": "residual_dataset.npz",
        "x_key": "X",
        "n_features": len(RESIDUAL_FEATURE_NAMES),
        "out_dim": 1,
        "feature_names": RESIDUAL_FEATURE_NAMES,
    },
    "value": {
        "file": "value_model.json",
        "dataset": "value_dataset.npz",
        "x_key": "X",
        "n_features": len(VALUE_FEATURE_NAMES),
        "out_dim": 1,
        "feature_names": VALUE_FEATURE_NAMES,
    },
    "prior": {
        "file": "prior_model.json",
        "dataset": "prior_dataset.npz",
        "x_key": "X",
        "n_features": len(PRIOR_FEATURE_NAMES),
        "out_dim": 2,
        "feature_names": PRIOR_FEATURE_NAMES,
    },
}


def _count_params_and_validate(name: str, model: dict, n_feat: int, out_dim: int) -> int:
    kind = model.get("kind")
    if kind == "none":
        return 0
    if kind == "ridge":
        W = np.asarray(model["W"], dtype=np.float64)
        b = np.asarray(model["b"], dtype=np.float64)
        assert np.all(np.isfinite(W)) and np.all(np.isfinite(b)), f"{name}: non-finite Ridge weights"
        if out_dim == 1:
            assert W.shape == (n_feat,), f"{name}: expected W shape ({n_feat},), got {W.shape}"
            assert b.ndim == 0, f"{name}: expected scalar b, got {b.shape}"
        else:
            assert W.shape == (out_dim, n_feat), (
                f"{name}: expected W shape ({out_dim}, {n_feat}), got {W.shape}"
            )
            assert b.shape == (out_dim,), f"{name}: expected b shape ({out_dim},), got {b.shape}"
        return int(W.size + b.size)
    if kind == "mlp":
        xm = np.asarray(model["x_mean"], dtype=np.float64)
        xs = np.asarray(model["x_scale"], dtype=np.float64)
        W1 = np.asarray(model["W1"], dtype=np.float64)
        b1 = np.asarray(model["b1"], dtype=np.float64)
        W2 = np.asarray(model["W2"], dtype=np.float64)
        b2 = np.asarray(model["b2"], dtype=np.float64)
        for arr in (xm, xs, W1, b1, W2, b2):
            assert np.all(np.isfinite(arr)), f"{name}: non-finite MLP weights"
        assert xm.shape == (n_feat,) and xs.shape == (n_feat,)
        assert np.all(xs > 0.0), f"{name}: x_scale must be strictly positive"
        hidden = W1.shape[1]
        assert W1.shape == (n_feat, hidden) and b1.shape == (hidden,)
        if out_dim == 1:
            assert W2.shape == (hidden,) and b2.ndim == 0
        else:
            assert W2.shape == (hidden, out_dim) and b2.shape == (out_dim,)
        return int(xm.size + xs.size + W1.size + b1.size + W2.size + b2.size)
    raise ValueError(f"{name}: unknown model kind {kind!r}")


def export_bundle(
    artifacts_dir: Path,
    out_json: Path,
    emit_py: Path | None,
    max_kb: float,
) -> dict:
    models: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for name, spec in MODEL_SPECS.items():
        m_path = artifacts_dir / spec["file"]
        if not m_path.exists():
            continue
        model = json.loads(m_path.read_text(encoding="utf-8"))
        n_feat = spec["n_features"]
        out_dim = spec["out_dim"]
        n_params = _count_params_and_validate(name, model, n_feat, out_dim)

        # Round-trip JSON + pure-NumPy inference check
        reloaded = json.loads(json.dumps(model))
        rng = np.random.default_rng(0)
        x_syn = rng.normal(size=(8, n_feat))
        y1 = predict_linear_or_mlp(x_syn, model)
        y2 = predict_linear_or_mlp(x_syn, reloaded)
        diff = float(np.max(np.abs(y1 - y2)))
        assert diff < 1e-12, f"{name}: JSON round-trip diff {diff}"
        assert np.all(np.isfinite(y1)), f"{name}: non-finite synthetic prediction"

        if name == "oat":
            seq = predict_oat_seq(285.0, x_syn[0], reloaded, 72, max_delta=12.0)
            assert seq.shape == (72,) and np.all(np.isfinite(seq))

        ds_path = artifacts_dir / spec["dataset"]
        if ds_path.exists():
            ds = np.load(ds_path)
            X_smoke = ds[spec["x_key"]][:32]
            y_smoke = predict_linear_or_mlp(X_smoke, reloaded)
            assert np.all(np.isfinite(y_smoke)), f"{name}: non-finite dataset smoke prediction"

        models[name] = reloaded
        summary[name] = {
            "kind": reloaded["kind"],
            "n_features": n_feat,
            "out_dim": out_dim,
            "n_params": n_params,
            "roundtrip_max_diff": diff,
        }

    if not models:
        raise FileNotFoundError(
            f"No trained model JSON files found in {artifacts_dir}. "
            "Run train_oat.py / train_residual.py / train_value.py first."
        )

    bundle = {
        "schema_version": 1,
        "horizons": list(OAT_HORIZONS),
        "features": {
            name: list(MODEL_SPECS[name]["feature_names"]) for name in models
        },
        "summary": summary,
        "models": models,
    }

    payload = json.dumps(bundle, separators=(",", ":"))
    size_kb = len(payload.encode("utf-8")) / 1024.0
    if size_kb > max_kb:
        raise ValueError(
            f"Exported bundle size {size_kb:.1f} KB exceeds limit {max_kb:.1f} KB"
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(payload, encoding="utf-8")
    print(f"[EXPORT] Wrote {out_json} ({size_kb:.2f} KB)")
    for name, info in summary.items():
        print(
            f"  - {name:8s}: kind={info['kind']:5s}, params={info['n_params']:4d}, "
            f"in={info['n_features']}, out={info['out_dim']}"
        )

    if emit_py is not None:
        py_lines = [
            '"""Auto-generated pure-NumPy offline ML weights for submissions."""',
            "from __future__ import annotations",
            "",
            f"WEIGHTS_JSON = {payload!r}",
            "",
            "import json as _json",
            "WEIGHT_BUNDLE = _json.loads(WEIGHTS_JSON)",
            "MODELS = WEIGHT_BUNDLE['models']",
            "",
        ]
        emit_py.parent.mkdir(parents=True, exist_ok=True)
        emit_py.write_text("\n".join(py_lines), encoding="utf-8")
        print(f"[EXPORT] Wrote {emit_py} ({emit_py.stat().st_size / 1024.0:.2f} KB)")

    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and export trained ML weights into compact JSON/Python."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help=f"Directory containing *_model.json files (default: {ARTIFACTS_DIR})",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=ARTIFACTS_DIR / "weights.json",
        help="Combined compact JSON output path",
    )
    parser.add_argument(
        "--emit-py",
        type=Path,
        default=ARTIFACTS_DIR / "embedded_weights.py",
        help="Optional Python module output path for direct embedding",
    )
    parser.add_argument(
        "--no-py", action="store_true", help="Skip generating embedded_weights.py"
    )
    parser.add_argument(
        "--max-kb",
        type=float,
        default=200.0,
        help="Maximum allowed bundle size in KB (default: 200.0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_bundle(
        artifacts_dir=args.artifacts_dir,
        out_json=args.out_json,
        emit_py=None if args.no_py else args.emit_py,
        max_kb=args.max_kb,
    )


if __name__ == "__main__":
    main()
