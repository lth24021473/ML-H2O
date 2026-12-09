"""Six-tier experimental split loader and multi-dimensional leakage validator."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import random
import re
from typing import Any

import yaml

from ml_rl import DEFAULT_SPLITS_PATH, REPO_ROOT

DEFAULT_GENERATED_SCENARIOS_DIR = REPO_ROOT / "results" / "ml_rl_generated_scenarios"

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


def build_procedural_building_config(
    building_name: str,
    *,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Deterministically reconstruct a declared procedural building config dict."""
    from smart_buildings.run_floor_generator import build_config
    from smart_buildings.smart_control.utils.materials import draw_materials

    data = load_splits_manifest(splits_path, repo_root=repo_root)
    proc_specs = data.get("procedural_buildings", {})
    if building_name not in proc_specs:
        raise LeakageError(
            f"Building {building_name!r} is not declared in procedural_buildings of {splits_path}"
        )
    spec = proc_specs[building_name]
    mats = draw_materials(
        random.Random(int(spec["batch_material_seed"])),
        int(spec["batch_size"]),
    )[int(spec["batch_index"])]
    return build_config(
        seed=int(spec["seed"]),
        name=building_name,
        building_shape=str(spec.get("building_shape", "composite")),
        materials=mats,
    )


def verify_procedural_floor_areas(
    splits_path: Path = DEFAULT_SPLITS_PATH,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, dict[str, Any]]:
    """Verify every declared procedural building passes simulator minimum zone-area checks."""
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        scenario_config_from_dict,
    )

    data = load_splits_manifest(splits_path, repo_root=repo_root)
    proc_specs = data.get("procedural_buildings", {})
    report: dict[str, dict[str, Any]] = {}
    for b_name, spec in sorted(proc_specs.items()):
        cfg = build_procedural_building_config(b_name, splits_path=splits_path, repo_root=repo_root)
        check_zone_floor_areas(scenario_config_from_dict(cfg))
        fp = cfg["floor_plan"]
        report[b_name] = {
            "split": spec["split"],
            "seed": int(spec["seed"]),
            "floor_area_valid": True,
            "width": int(fp["width"]),
            "height": int(fp["height"]),
            "num_floors": int(fp["num_floors"]),
        }
    return report


def materialize_scenario(
    building: str,
    weather: str,
    *,
    scenarios_dir: Path | None = None,
    generated_scenarios_dir: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Resolve or deterministically generate ``config.gin`` for any shipped or procedural scenario.

    - If the scenario already exists under ``scenarios_dir`` (default:
      ``smart_buildings/training_scenarios``), return it directly without modifying it.
    - Otherwise, deterministically generate the building + weather scenario into
      ``generated_scenarios_dir`` (default: ``results/ml_rl_generated_scenarios``),
      so clean clones can reproduce procedural and cross-product scenarios without
      mutating shipped directories.
    """
    shipped_base = scenarios_dir or (repo_root / "smart_buildings" / "training_scenarios")
    shipped_dir = shipped_base / building / weather
    if (shipped_dir / "config.gin").is_file():
        return shipped_dir

    gen_base = generated_scenarios_dir or (repo_root / "results" / "ml_rl_generated_scenarios")
    gen_dir = gen_base / building / weather
    if (gen_dir / "config.gin").is_file():
        return gen_dir

    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_weather_config,
        scenario_config_from_dict,
    )

    shipped_building_yaml = repo_root / "smart_buildings" / "buildings" / f"{building}.yaml"
    if shipped_building_yaml.is_file():
        building_cfg = yaml.safe_load(shipped_building_yaml.read_text(encoding="utf-8"))
    else:
        building_cfg = build_procedural_building_config(
            building, splits_path=splits_path, repo_root=repo_root
        )

    weather_yaml = repo_root / "smart_buildings" / "weather" / f"{weather}.yaml"
    if not weather_yaml.is_file():
        raise FileNotFoundError(f"Weather preset YAML not found: {weather_yaml}")

    scenario_cfg = scenario_config_from_dict(building_cfg)
    scenario_cfg.weather = load_weather_config(str(weather_yaml))
    scenario_cfg.output_base_dir = (gen_base / building).as_posix()
    scenario_cfg.name = weather

    gen_dir.parent.mkdir(parents=True, exist_ok=True)
    result = generate_scenario_from_config(scenario_cfg)
    resolved_dir = Path(result["output_dir"])
    gin_path = resolved_dir / "config.gin"
    if not gin_path.is_file():
        raise RuntimeError(f"Failed to materialize scenario config.gin at {resolved_dir}")

    # Normalize Windows backslashes in generated path literals so gin's Python-string parser
    # never trips over \U / \w escape sequences on Windows.
    raw_gin = gin_path.read_text(encoding="utf-8")
    fixed_lines = []
    for line in raw_gin.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(
            ("floor_plan_filepath", "zone_map_filepath", "weather_csv_path", "metrics_path")
        ):
            line = line.replace("\\", "/")
        fixed_lines.append(line)
    gin_path.write_text("\n".join(fixed_lines) + "\n", encoding="utf-8")
    return resolved_dir


def get_procedural_building_status(
    *,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    generated_scenarios_dir: Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, dict[str, Any]]:
    """Report lifecycle state (declared vs generated on disk) for each procedural building."""
    data = load_splits_manifest(splits_path, repo_root=repo_root)
    gen_base = generated_scenarios_dir or (repo_root / "results" / "ml_rl_generated_scenarios")
    status: dict[str, dict[str, Any]] = {}
    for b_name, spec in sorted(data.get("procedural_buildings", {}).items()):
        b_dir = gen_base / b_name
        generated_weathers = (
            sorted(p.name for p in b_dir.iterdir() if p.is_dir() and (p / "config.gin").is_file())
            if b_dir.is_dir()
            else []
        )
        status[b_name] = {
            "split": spec["split"],
            "seed": int(spec["seed"]),
            "declared": True,
            "generated_on_disk": len(generated_weathers) > 0,
            "generated_weathers": generated_weathers,
        }
    return status


def inspect_config_dir_provenance(config_dir: Path) -> dict[str, Any]:
    """Extract weather CSV, start_timestamp, and building seed directly from a scenario dir.

    Used to enforce OOD/leakage guards by content even when callers pass a direct
    ``config_dir`` path, alias, or renamed directory.
    """
    cfg_dir = Path(config_dir)
    gin_path = cfg_dir / "config.gin"
    if not gin_path.is_file():
        raise FileNotFoundError(f"Scenario config.gin not found: {gin_path}")

    gin_text = gin_path.read_text(encoding="utf-8")
    weather_csv: str | None = None
    start_ts_str: str | None = None
    num_days: int | None = None

    for raw_line in gin_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("weather_csv_path"):
            m = re.search(r"=\s*['\"]([^'\"]+)['\"]", line)
            if m:
                weather_csv = m.group(1).replace("\\", "/")
        elif line.startswith("start_timestamp"):
            m = re.search(r"=\s*['\"]([^'\"]+)['\"]", line)
            if m:
                start_ts_str = m.group(1)
        elif line.startswith("num_days_in_episode"):
            m = re.search(r"=\s*(\d+)", line)
            if m:
                num_days = int(m.group(1))

    building_seed: int | None = None
    config_yaml = cfg_dir / "config.yaml"
    if config_yaml.is_file():
        cfg_data = yaml.safe_load(config_yaml.read_text(encoding="utf-8")) or {}
        if "seed" in cfg_data and cfg_data["seed"] is not None:
            building_seed = int(cfg_data["seed"])

    weather_stem = Path(weather_csv).stem.lower() if weather_csv else None
    start_dt: datetime | None = None
    if start_ts_str:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                start_dt = datetime.strptime(start_ts_str, fmt)
                break
            except ValueError:
                continue

    return {
        "config_dir": str(cfg_dir),
        "weather_csv": weather_csv,
        "weather_station": weather_stem,
        "start_timestamp": start_ts_str,
        "start_dt": start_dt,
        "num_days": num_days,
        "building_seed": building_seed,
    }


def assert_not_strict_final_ood(
    *,
    building: str | None = None,
    weather: str | None = None,
    config_dir: Path | None = None,
    splits_path: Path = DEFAULT_SPLITS_PATH,
    repo_root: Path = REPO_ROOT,
) -> None:
    """Reject any scenario matching LOCKED strict_final_ood by name, seed, or weather window."""
    data = load_splits_manifest(splits_path, repo_root=repo_root)
    strict_cfg = data["splits"]["strict_final_ood"]
    duration_days = int(data.get("episode_duration_days", 30))
    buffer_days = int(data.get("weather_buffer_days", 1))

    locked_pairs = {(s["building"], s["weather"]) for s in strict_cfg["scenarios"]}
    locked_proc_buildings = {
        b for b, sp in data.get("procedural_buildings", {}).items() if sp.get("split") == "strict_final_ood"
    }
    locked_seeds = {
        int(s) for s in data.get("reserved_seed_blocks", {}).get("strict_final_ood_procedural_seeds", [])
    }

    if building is not None and building in locked_proc_buildings:
        raise LeakageError(
            f"Building {building!r} belongs to LOCKED strict_final_ood."
        )
    if building is not None and weather is not None and (building, weather) in locked_pairs:
        raise LeakageError(
            f"Scenario {building}/{weather} belongs to LOCKED strict_final_ood."
        )

    # Build locked weather time windows
    locked_windows: list[tuple[str, str, datetime, datetime]] = []
    for sc in strict_cfg["scenarios"]:
        csv_rel, t0, t1 = _load_weather_window(
            sc["weather"],
            duration_days=duration_days,
            buffer_days=buffer_days,
            repo_root=repo_root,
        )
        locked_windows.append((sc["weather"], Path(csv_rel).stem.lower(), t0, t1))

    if weather is not None:
        weather_yaml = repo_root / "smart_buildings" / "weather" / f"{weather}.yaml"
        if weather_yaml.is_file():
            csv_rel, q0, q1 = _load_weather_window(
                weather,
                duration_days=duration_days,
                buffer_days=0,
                repo_root=repo_root,
            )
            q_station = Path(csv_rel).stem.lower()
            for lw_name, lw_station, lt0, lt1 in locked_windows:
                if q_station == lw_station and (q0 <= lt1 and lt0 <= q1):
                    raise LeakageError(
                        f"Weather {weather!r} overlaps LOCKED strict_final_ood weather {lw_name!r}."
                    )

    if config_dir is not None:
        prov = inspect_config_dir_provenance(config_dir)
        if prov["building_seed"] is not None and prov["building_seed"] in locked_seeds:
            raise LeakageError(
                f"config_dir {config_dir} has building seed {prov['building_seed']} "
                "belonging to LOCKED strict_final_ood."
            )
        if prov["weather_station"] is not None and prov["start_dt"] is not None:
            q0 = prov["start_dt"]
            q1 = q0 + timedelta(days=int(prov["num_days"] or duration_days))
            for lw_name, lw_station, lt0, lt1 in locked_windows:
                if prov["weather_station"] == lw_station and (q0 <= lt1 and lt0 <= q1):
                    raise LeakageError(
                        f"config_dir {config_dir} weather window ({prov['weather_station']} "
                        f"{q0.date()}..{q1.date()}) overlaps LOCKED strict_final_ood weather {lw_name!r}."
                    )
