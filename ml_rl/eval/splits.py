"""Six-tier experimental split loader and multi-dimensional leakage validator."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import random
from typing import Any

import yaml

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT

REQUIRED_SPLITS = frozenset(
    {
        "training_set",
        "fast_dev",
        "validation_set",
        "dev_ood",
        "strict_final_ood",
        "full_official_training_benchmark",
    }
)
REQUIRED_GENERALIZATION_AXES = frozenset(
    {
        "building_generalization",
        "weather_generalization",
        "combined_generalization",
    }
)


class LeakageError(ValueError):
    """Raised when data splits violate isolation or leakage constraints."""


def splits_manifest_sha256(splits_path: Path = DEFAULT_SPLITS_PATH) -> str:
    """Return canonical LF-normalized SHA-256 of the splits manifest."""
    raw = Path(splits_path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def load_splits_manifest(
    splits_path: Path = DEFAULT_SPLITS_PATH,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Load ``ml_rl/configs/splits.yaml`` and expand ``full_official_training_benchmark``."""
    path = Path(splits_path)
    if not path.is_file():
        raise LeakageError(f"Splits manifest not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "splits" not in data:
        raise LeakageError(f"Invalid splits manifest format: {path}")

    splits = data["splits"]
    missing = REQUIRED_SPLITS - set(splits.keys())
    if missing:
        raise LeakageError(f"Splits manifest missing required splits: {sorted(missing)}")

    full_cfg = splits["full_official_training_benchmark"]
    if "scenarios" not in full_cfg:
        src = repo_root / full_cfg["source_manifest"]
        if not src.is_file():
            raise LeakageError(f"Missing official training_set.yaml: {src}")
        ts = yaml.safe_load(src.read_text(encoding="utf-8"))
        full_cfg["scenarios"] = [
            {"building": item["building"], "weather": item["weather"]}
            for item in ts["scenarios"]
        ]
    return data


def get_split_scenarios(
    split_name: str,
    *,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> list[dict[str, Any]]:
    """Return the ordered list of scenario entries for a named split."""
    data = load_splits_manifest(splits_path, repo_root=repo_root)
    if split_name not in data["splits"]:
        raise LeakageError(
            f"Unknown split {split_name!r}. Available: {sorted(data['splits'].keys())}"
        )
    return list(data["splits"][split_name]["scenarios"])


def _load_weather_window(
    weather_name: str,
    *,
    duration_days: int,
    buffer_days: int,
    repo_root: Path,
) -> tuple[str, datetime, datetime]:
    weather_yaml = repo_root / "smart_buildings" / "weather" / f"{weather_name}.yaml"
    if not weather_yaml.is_file():
        raise LeakageError(f"Weather preset YAML not found: {weather_yaml}")
    cfg = yaml.safe_load(weather_yaml.read_text(encoding="utf-8"))
    csv_rel = str(cfg["weather_csv"])
    start_dt = datetime.strptime(str(cfg["start_timestamp"]), "%Y-%m-%d %H:%M")
    end_dt = start_dt + timedelta(days=duration_days)
    return (
        csv_rel,
        start_dt - timedelta(days=buffer_days),
        end_dt + timedelta(days=buffer_days),
    )


def _load_building_descriptor(
    building_name: str,
    procedural_specs: dict[str, dict[str, Any]],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Return seed and geometry tuple for a shipped or procedural building."""
    shipped_yaml = repo_root / "smart_buildings" / "buildings" / f"{building_name}.yaml"
    if shipped_yaml.is_file():
        cfg = yaml.safe_load(shipped_yaml.read_text(encoding="utf-8"))
        fp = cfg["floor_plan"]
        return {
            "name": building_name,
            "source": "shipped",
            "seed": int(cfg["seed"]),
            "geometry": (
                int(fp["width"]),
                int(fp["height"]),
                int(fp["num_floors"]),
                int(fp["min_room_size"]),
                int(fp["max_room_size"]),
                round(float(fp["shape_ratio"]), 6),
            ),
        }

    if building_name in procedural_specs:
        from smart_buildings.run_floor_generator import build_config
        from smart_buildings.smart_control.utils.materials import draw_materials

        spec = procedural_specs[building_name]
        mats = draw_materials(
            random.Random(int(spec["batch_material_seed"])),
            int(spec["batch_size"]),
        )[int(spec["batch_index"])]
        cfg = build_config(
            seed=int(spec["seed"]),
            name=building_name,
            building_shape=str(spec.get("building_shape", "composite")),
            materials=mats,
        )
        fp = cfg["floor_plan"]
        return {
            "name": building_name,
            "source": "procedural",
            "seed": int(spec["seed"]),
            "geometry": (
                int(fp["width"]),
                int(fp["height"]),
                int(fp["num_floors"]),
                int(fp["min_room_size"]),
                int(fp["max_room_size"]),
                round(float(fp["shape_ratio"]), 6),
            ),
        }

    raise LeakageError(
        f"Building {building_name!r} is neither a shipped YAML nor declared in procedural_buildings."
    )


def verify_no_data_leakage(
    splits_path: Path = DEFAULT_SPLITS_PATH,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run strict multi-dimensional data-leakage verification on ``splits.yaml``.

    Checks:
    1. Building ID, building seed, and geometry isolation across Training,
       Validation, Dev OOD procedural buildings, Strict Final OOD procedural
       buildings, and reserved procedural training seed range.
    2. Weather source & time-range isolation (with ±buffer_days) across all
       disjoint split pairs (training_set, validation_set, dev_ood, strict_final_ood).
    3. Governance flags (fast_dev subset of validation_set & not final test;
       strict_final_ood locked & forbidden for training/tuning; generalization
       axes coverage; ASHP isolated as out-of-official-distribution stress test).
    """
    data = load_splits_manifest(splits_path, repo_root=repo_root)
    splits = data["splits"]
    proc_specs = data.get("procedural_buildings", {})
    duration_days = int(data.get("episode_duration_days", 30))
    buffer_days = int(data.get("weather_buffer_days", 1))

    # 1. Governance checks
    fast_dev_pairs = {(s["building"], s["weather"]) for s in splits["fast_dev"]["scenarios"]}
    val_pairs = {(s["building"], s["weather"]) for s in splits["validation_set"]["scenarios"]}
    if not fast_dev_pairs <= val_pairs:
        raise LeakageError(
            f"fast_dev scenarios must be a subset of validation_set; extras={sorted(fast_dev_pairs - val_pairs)}"
        )
    if splits["fast_dev"].get("is_final_test", False) or splits["validation_set"].get("is_final_test", False):
        raise LeakageError("fast_dev and validation_set must never be marked as final test.")

    strict_ood = splits["strict_final_ood"]
    if (
        strict_ood.get("allowed_for_training", True)
        or strict_ood.get("allowed_for_tuning", True)
        or not strict_ood.get("is_final_test", False)
        or not strict_ood.get("locked", False)
    ):
        raise LeakageError(
            "strict_final_ood must be locked, marked is_final_test=true, and forbidden for training/tuning."
        )

    for ood_name in ("dev_ood", "strict_final_ood"):
        axes = {s.get("generalization_axis") for s in splits[ood_name]["scenarios"]}
        missing_axes = REQUIRED_GENERALIZATION_AXES - axes
        if missing_axes:
            raise LeakageError(
                f"{ood_name} must cover all generalization axes; missing {sorted(missing_axes)}"
            )

    stress = data.get("stress_tests", {}).get("ashp_plant_shift")
    if not stress or not stress.get("out_of_official_distribution", False):
        raise LeakageError(
            "ASHP must be isolated in stress_tests.ashp_plant_shift with out_of_official_distribution=true."
        )

    # 2. Building ID, seed, and geometry isolation
    train_buildings = {s["building"] for s in splits["training_set"]["scenarios"]}
    val_buildings = {s["building"] for s in splits["validation_set"]["scenarios"]}
    if train_buildings & val_buildings:
        raise LeakageError(
            f"Training and Validation share buildings: {sorted(train_buildings & val_buildings)}"
        )

    dev_ood_proc = {b for b, sp in proc_specs.items() if sp["split"] == "dev_ood"}
    strict_ood_proc = {b for b, sp in proc_specs.items() if sp["split"] == "strict_final_ood"}
    if dev_ood_proc & strict_ood_proc:
        raise LeakageError(
            f"dev_ood and strict_final_ood share procedural buildings: {sorted(dev_ood_proc & strict_ood_proc)}"
        )

    # Ensure no training building appears in any OOD split
    for ood_name in ("dev_ood", "strict_final_ood"):
        ood_b = {s["building"] for s in splits[ood_name]["scenarios"]}
        if ood_b & train_buildings:
            raise LeakageError(
                f"{ood_name} leaks training buildings: {sorted(ood_b & train_buildings)}"
            )
        # Ensure strict_final_ood never uses dev_ood procedural buildings and vice versa
        other_proc = dev_ood_proc if ood_name == "strict_final_ood" else strict_ood_proc
        if ood_b & other_proc:
            raise LeakageError(
                f"{ood_name} references procedural buildings from another OOD split: {sorted(ood_b & other_proc)}"
            )

    # Check unique building seeds and geometries across all declared buildings
    all_buildings = sorted(train_buildings | val_buildings | set(proc_specs.keys()))
    descriptors = {
        b: _load_building_descriptor(b, proc_specs, repo_root=repo_root)
        for b in all_buildings
    }
    seen_seeds: dict[int, str] = {}
    seen_geoms: dict[tuple[Any, ...], str] = {}
    proc_train_lo, proc_train_hi = data["reserved_seed_blocks"]["procedural_training_range"]
    for b, desc in descriptors.items():
        seed = desc["seed"]
        if seed in seen_seeds:
            raise LeakageError(
                f"Duplicate building seed {seed} shared by {seen_seeds[seed]!r} and {b!r}"
            )
        seen_seeds[seed] = b
        if b in proc_specs and proc_train_lo <= seed <= proc_train_hi:
            raise LeakageError(
                f"OOD procedural building {b!r} seed {seed} falls inside reserved procedural_training_range "
                f"[{proc_train_lo}, {proc_train_hi}]"
            )
        geom = desc["geometry"]
        if geom in seen_geoms:
            raise LeakageError(
                f"Duplicate building geometry {geom} shared by {seen_geoms[geom]!r} and {b!r}"
            )
        seen_geoms[geom] = b

    # 3. Weather source & time-range isolation across mutually disjoint splits
    disjoint_splits = ("training_set", "validation_set", "dev_ood", "strict_final_ood")
    windows_by_split: dict[str, list[tuple[str, str, str, datetime, datetime]]] = {}
    for sp_name in disjoint_splits:
        entries = []
        seen_pairs: set[tuple[str, str]] = set()
        for sc in splits[sp_name]["scenarios"]:
            pair = (sc["building"], sc["weather"])
            if pair in seen_pairs:
                raise LeakageError(f"Duplicate scenario {pair} inside split {sp_name!r}")
            seen_pairs.add(pair)
            csv_rel, t0, t1 = _load_weather_window(
                sc["weather"],
                duration_days=duration_days,
                buffer_days=buffer_days,
                repo_root=repo_root,
            )
            entries.append((sc["building"], sc["weather"], csv_rel, t0, t1))
        windows_by_split[sp_name] = entries

    for i, sp_a in enumerate(disjoint_splits):
        for sp_b in disjoint_splits[i + 1 :]:
            for ba, wa, csv_a, a0, a1 in windows_by_split[sp_a]:
                for bb, wb, csv_b, b0, b1 in windows_by_split[sp_b]:
                    if csv_a == csv_b and (a0 <= b1 and b0 <= a1):
                        raise LeakageError(
                            f"Weather time-window leakage between {sp_a}:{ba}/{wa} and "
                            f"{sp_b}:{bb}/{wb} on {csv_a} "
                            f"([{a0.date()}..{a1.date()}] overlaps [{b0.date()}..{b1.date()}])"
                        )

    # 4. Full official benchmark covers exact union of training_set + validation_set (30 scenarios)
    full_pairs = {
        (s["building"], s["weather"])
        for s in splits["full_official_training_benchmark"]["scenarios"]
    }
    train_pairs = {(s["building"], s["weather"]) for s in splits["training_set"]["scenarios"]}
    if full_pairs != (train_pairs | val_pairs) or len(full_pairs) != 30:
        raise LeakageError(
            "full_official_training_benchmark must equal the exact 30-scenario union of "
            "training_set (20) and validation_set (10)."
        )

    return {
        "passed": True,
        "manifest_sha256": splits_manifest_sha256(splits_path),
        "building_count": len(descriptors),
        "unique_building_seeds": len(seen_seeds),
        "unique_building_geometries": len(seen_geoms),
        "split_counts": {k: len(v["scenarios"]) for k, v in splits.items()},
        "weather_buffer_days": buffer_days,
        "disjoint_weather_splits_checked": list(disjoint_splits),
    }
