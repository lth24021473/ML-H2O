"""Build a capacity-only V13 trial without modifying any submission source."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys


_ROOT = Path(__file__).resolve().parents[2]
_V13 = _ROOT / "submissions" / "physics" / "adaptive_empc" / "v_13_physics.py"
_GEOMETRY = _ROOT / "ml_rl" / "eval" / "task12_geometry.py"
_V13_SHA256 = "3eabc07cac2f3ef11a4c66d16fa4aa7395db3dd1d7432f8a05883b5bc8f899e4"


def _replace(source: str, before: str, after: str, count: int = 1) -> str:
    found = source.count(before)
    if found != count:
        raise ValueError(f"Expected {count} occurrences of {before!r}, found {found}")
    return source.replace(before, after)


def build_wall_trial_source() -> str:
    """Return standalone-style trial code, with the geometry helper inlined."""
    source = _V13.read_text(encoding="utf-8")
    if sha256(source.encode("utf-8")).hexdigest() != _V13_SHA256:
        raise ValueError("The Task 12 trial requires the frozen V13 source.")

    # Reuse V13's optional SciPy import. Preserve the helper's unchanged V13
    # capacity fallback when SciPy or usable geometry is unavailable.
    geometry = _GEOMETRY.read_text(encoding="utf-8")
    geometry = geometry[geometry.index("_CELL_SIDE_M = "):].rstrip()
    source = _replace(
        source,
        "\n\nclass TransferPolicy:",
        "\n\nlabel = _scipy_ndimage.label if _scipy_ndimage is not None else None\n\n"
        + geometry + "\n\n\nclass TransferPolicy:",
    )
    source = _replace(
        source,
        "        ) = self._extract_geometry_priors()\n",
        "        ) = self._extract_geometry_priors()\n"
        "        self.zone_ext_capacity = wall_capacity(self)\n",
    )
    # The free-drift ID, shared 3R3C coefficients and dormant 2R wall history
    # have separate copies of V13's nominal formula.
    source = _replace(
        source,
        "np.maximum(1.0, self.zone_ext_area * 1.65e5)",
        "self.zone_ext_capacity",
        count=3,
    )
    # PRE, idle coast, immediate COMFORT, OFF and terminal propagation use
    # _ext_coeffs or the per-AHU roll coefficients initialized below.
    source = _replace(
        source,
        "        ext_area_z: np.ndarray | None = None,\n",
        "        ext_area_z: np.ndarray | None = None,\n"
        "        ext_capacity_z: np.ndarray | None = None,\n",
    )
    source = _replace(
        source,
        "                    c_ext_f = np.maximum(1.0, ext_area_z * 1.65e5)\n",
        "                    c_ext_f = (\n"
        "                        np.maximum(1.0, ext_area_z * _V13_AREAL_CAPACITY)\n"
        "                        if ext_capacity_z is None\n"
        "                        else ext_capacity_z\n"
        "                    )\n",
    )
    return _replace(
        source,
        "            ext_area_z=(self.zone_ext_area[z_idx] if use_3r_opt else None),\n",
        "            ext_area_z=(self.zone_ext_area[z_idx] if use_3r_opt else None),\n"
        "            ext_capacity_z=(self.zone_ext_capacity[z_idx] if use_3r_opt else None),\n",
    )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(build_wall_trial_source(), end="")
