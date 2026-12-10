"""Unified registry loader, validator, and policy resolver for submissions/."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from types import ModuleType
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY_PATH = REPO_ROOT / "submissions" / "registry.json"

REQUIRED_POLICY_FIELDS = frozenset(
    {
        "id",
        "path",
        "category",
        "method",
        "parent",
        "key_changes",
        "source_sha256",
        "source_commit",
        "status",
        "benchmark_evidence",
    }
)
VALID_CATEGORIES = frozenset({"physics", "ml", "machine_learning", "rl", "hybrid", "experimental"})
VALID_STATUSES = frozenset({"Experimental", "Candidate", "Stable", "Archived"})
REQUIRED_BEST_TRACKERS = frozenset(
    {"best_physics", "best_ml", "best_rl", "best_hybrid", "best_overall"}
)


class RegistryError(ValueError):
    """Raised when submissions/registry.json or a registered policy is invalid."""


def compute_sha256(path: Path, *, normalize_eol: bool = True) -> str:
    """Return the hex SHA-256 digest of a file.

    When ``normalize_eol=True`` (default), CRLF is normalized to LF so digests
    match Git blobs identically across Windows, Linux, and macOS checkouts.
    """
    raw = path.read_bytes()
    if normalize_eol:
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def _resolve_repo_relative(rel_path: str, repo_root: Path) -> Path:
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise RegistryError(f"Policy path must be a non-empty relative string, got {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise RegistryError(f"Policy path must be relative to repo root, got {rel_path!r}")
    resolved = (repo_root / candidate).resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise RegistryError(f"Policy path escapes repository root: {rel_path!r}") from exc
    return resolved


def load_registry(
    registry_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    verify_paths: bool = True,
    verify_hashes: bool = False,
) -> dict[str, Any]:
    """Load and strictly validate submissions/registry.json."""
    reg_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    root = Path(repo_root) if repo_root is not None else REPO_ROOT

    if not reg_path.is_file():
        raise RegistryError(f"Registry file not found: {reg_path}")

    try:
        data = json.loads(reg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RegistryError(f"Invalid JSON in registry {reg_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise RegistryError(f"Registry root must be a JSON object in {reg_path}")

    for key in ("schema_version", "policies", "best_trackers"):
        if key not in data:
            raise RegistryError(f"Missing required top-level key {key!r} in {reg_path}")

    policies = data["policies"]
    if not isinstance(policies, list) or not policies:
        raise RegistryError(f"'policies' must be a non-empty list in {reg_path}")

    seen_ids: set[str] = set()
    for idx, entry in enumerate(policies):
        if not isinstance(entry, dict):
            raise RegistryError(f"Policy entry at index {idx} must be an object")
        missing = REQUIRED_POLICY_FIELDS - set(entry.keys())
        if missing:
            raise RegistryError(
                f"Policy entry {entry.get('id', f'#{idx}')!r} missing required fields: {sorted(missing)}"
            )
        pid = entry["id"]
        if not isinstance(pid, str) or not pid.strip():
            raise RegistryError(f"Invalid policy id at index {idx}: {pid!r}")
        if pid in seen_ids:
            raise RegistryError(f"Duplicate policy id in registry: {pid!r}")
        seen_ids.add(pid)

        if entry["category"] not in VALID_CATEGORIES:
            raise RegistryError(
                f"Policy {pid!r} has invalid category {entry['category']!r}; "
                f"expected one of {sorted(VALID_CATEGORIES)}"
            )
        if entry["status"] not in VALID_STATUSES:
            raise RegistryError(
                f"Policy {pid!r} has invalid status {entry['status']!r}; "
                f"expected one of {sorted(VALID_STATUSES)}"
            )
        key_changes = entry["key_changes"]
        if isinstance(key_changes, str):
            if not key_changes.strip():
                raise RegistryError(f"Policy {pid!r} field 'key_changes' must be non-empty")
        elif isinstance(key_changes, list):
            if not key_changes or not all(isinstance(x, str) and x.strip() for x in key_changes):
                raise RegistryError(f"Policy {pid!r} field 'key_changes' must be a non-empty list of strings")
        else:
            raise RegistryError(f"Policy {pid!r} field 'key_changes' must be a string or list of strings")
        if not isinstance(entry["benchmark_evidence"], dict):
            raise RegistryError(f"Policy {pid!r} field 'benchmark_evidence' must be an object")

        resolved = _resolve_repo_relative(entry["path"], root)
        if verify_paths and not resolved.is_file():
            raise RegistryError(
                f"Registered file for policy {pid!r} does not exist: {entry['path']}"
            )
        if verify_hashes:
            if not resolved.is_file():
                raise RegistryError(
                    f"Cannot verify hash for policy {pid!r}; file missing: {entry['path']}"
                )
            actual_sha = compute_sha256(resolved)
            if actual_sha != entry["source_sha256"]:
                raise RegistryError(
                    f"SHA-256 mismatch for policy {pid!r} ({entry['path']}): "
                    f"expected {entry['source_sha256']}, got {actual_sha}"
                )

    aliases = data.get("aliases", {})
    if not isinstance(aliases, dict):
        raise RegistryError("'aliases' must be a JSON object")
    for alias, spec in aliases.items():
        if not isinstance(alias, str) or not alias.strip():
            raise RegistryError(f"Invalid alias name: {alias!r}")
        if alias in seen_ids:
            raise RegistryError(f"Alias {alias!r} collides with a canonical policy id")
        if isinstance(spec, str):
            target = spec
        elif isinstance(spec, dict) and isinstance(spec.get("target"), str):
            target = spec["target"]
            if "tuning" in spec and not isinstance(spec["tuning"], dict):
                raise RegistryError(f"Alias {alias!r} field 'tuning' must be a JSON object")
        else:
            raise RegistryError(
                f"Alias {alias!r} must be a target policy id string or object with 'target'"
            )
        if target not in seen_ids:
            raise RegistryError(
                f"Alias {alias!r} references unknown target policy {target!r}"
            )

    trackers = data["best_trackers"]
    if not isinstance(trackers, dict):
        raise RegistryError("'best_trackers' must be a JSON object")
    missing_trackers = REQUIRED_BEST_TRACKERS - set(trackers.keys())
    if missing_trackers:
        raise RegistryError(
            f"'best_trackers' missing required keys: {sorted(missing_trackers)}"
        )
    for tracker_name, info in trackers.items():
        if not isinstance(info, dict) or "policy_id" not in info:
            raise RegistryError(f"Best tracker {tracker_name!r} must be an object with 'policy_id'")
        tracked_id = info["policy_id"]
        if tracked_id is not None and tracked_id not in seen_ids:
            raise RegistryError(
                f"Best tracker {tracker_name!r} references unknown policy {tracked_id!r}"
            )

    return data


def verify_registry_hashes(
    registry_path: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Verify SHA-256 of every registered policy and return {policy_id: sha256}."""
    data = load_registry(
        registry_path,
        repo_root=repo_root,
        verify_paths=True,
        verify_hashes=True,
    )
    return {entry["id"]: entry["source_sha256"] for entry in data["policies"]}


def list_policy_ids(
    *,
    include_aliases: bool = False,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
) -> list[str]:
    """Return canonical policy IDs (and optionally alias IDs) from registry.json."""
    data = load_registry(registry_path, repo_root=repo_root, verify_paths=False)
    ids = [entry["id"] for entry in data["policies"]]
    if include_aliases:
        ids.extend(sorted(data.get("aliases", {}).keys()))
    return ids


def resolve_policy_entry(
    policy_id: str,
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve a canonical policy ID or alias to its full registry entry.

    Raises RegistryError for unknown IDs; never falls back silently.
    """
    data = load_registry(registry_path, repo_root=repo_root, verify_paths=True)
    by_id = {entry["id"]: entry for entry in data["policies"]}
    if policy_id in by_id:
        return dict(by_id[policy_id])

    aliases = data.get("aliases", {})
    if policy_id in aliases:
        alias_spec = aliases[policy_id]
        target = alias_spec if isinstance(alias_spec, str) else alias_spec["target"]
        resolved = dict(by_id[target])
        resolved["resolved_from_alias"] = policy_id
        if isinstance(alias_spec, dict) and "tuning" in alias_spec:
            resolved["alias_tuning"] = dict(alias_spec["tuning"])
        return resolved

    known = sorted(set(by_id) | set(aliases))
    raise RegistryError(
        f"Unknown submission policy {policy_id!r}. Registered policies/aliases: {known}"
    )


def resolve_policy_path(
    policy_id: str,
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
) -> Path:
    """Resolve a registered policy ID or alias to its absolute source Path."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    entry = resolve_policy_entry(policy_id, registry_path=registry_path, repo_root=root)
    return _resolve_repo_relative(entry["path"], root)


def resolve_tuning_var(
    policy_id: str,
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
) -> str:
    """Return the environment variable name controlling tuning for a policy/alias."""
    entry = resolve_policy_entry(policy_id, registry_path=registry_path, repo_root=repo_root)
    env_var = entry.get("tuning_env_var")
    if isinstance(env_var, str) and env_var.strip():
        return env_var
    return f"{entry['id'].replace('_', '').upper()}_TUNE"


def validate_policy_interface(policy_cls: Any, policy_id: str) -> type[Any]:
    """Verify that a loaded TransferPolicy class satisfies the competition contract."""
    if not isinstance(policy_cls, type):
        raise RegistryError(
            f"Policy {policy_id!r} must define class 'TransferPolicy', got {type(policy_cls).__name__}"
        )
    get_action = getattr(policy_cls, "get_action", None)
    if not callable(get_action):
        raise RegistryError(
            f"Policy {policy_id!r} TransferPolicy is missing a callable 'get_action(self, obs)' method"
        )
    init_sig = inspect.signature(policy_cls.__init__)
    params = list(init_sig.parameters.values())[1:]  # skip self
    accepts_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not accepts_varargs and len(positional) < 2:
        raise RegistryError(
            f"Policy {policy_id!r} TransferPolicy.__init__ must accept "
            "(building_meta_data, action_spec)"
        )
    return policy_cls


def load_policy_module(
    policy_id: str,
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
    module_name: str | None = None,
    tuning_override: dict[str, Any] | None = None,
) -> ModuleType:
    """Import a registered policy module by ID or alias without silent fallbacks.

    If ``policy_id`` is a configured alias carrying ``alias_tuning`` (such as
    ``v10_phys`` or ``v10_all``), or if ``tuning_override`` is supplied, the
    corresponding ``*_TUNE`` environment variable is applied while executing
    the module in an isolated namespace and restored afterwards.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    entry = resolve_policy_entry(policy_id, registry_path=registry_path, repo_root=root)
    path = _resolve_repo_relative(entry["path"], root)
    mod_name = module_name or f"submissions._loaded.{policy_id}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RegistryError(f"Unable to build import spec for policy {policy_id!r} at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module

    effective_tuning: dict[str, Any] | None = None
    if "alias_tuning" in entry:
        effective_tuning = dict(entry["alias_tuning"])
    if tuning_override is not None:
        effective_tuning = {**(effective_tuning or {}), **tuning_override}

    tuning_var = entry.get("tuning_env_var") or f"{entry['id'].replace('_', '').upper()}_TUNE"
    previous_env = os.environ.get(tuning_var)
    try:
        if effective_tuning is not None:
            os.environ[tuning_var] = json.dumps(effective_tuning, sort_keys=True)
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise RegistryError(
            f"Failed to import policy {policy_id!r} from {path}: {exc}"
        ) from exc
    finally:
        if effective_tuning is not None:
            if previous_env is None:
                os.environ.pop(tuning_var, None)
            else:
                os.environ[tuning_var] = previous_env
    return module


def load_policy_class(
    policy_id: str,
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
    verify_interface: bool = True,
    tuning_override: dict[str, Any] | None = None,
) -> type[Any]:
    """Load and validate TransferPolicy for a registered policy ID or alias."""
    module = load_policy_module(
        policy_id,
        registry_path=registry_path,
        repo_root=repo_root,
        tuning_override=tuning_override,
    )
    if not hasattr(module, "TransferPolicy"):
        raise RegistryError(
            f"Policy {policy_id!r} module has no 'TransferPolicy' attribute"
        )
    policy_cls = getattr(module, "TransferPolicy")
    if verify_interface:
        validate_policy_interface(policy_cls, policy_id)
    policy_cls.name = policy_id
    return policy_cls


def discover_policy_map(
    *,
    registry_path: Path | None = None,
    repo_root: Path | None = None,
    include_aliases: bool = False,
    reserved_keys: frozenset[str] = frozenset(),
) -> dict[str, type[Any]]:
    """Build {policy_id: TransferPolicy} strictly from registry.json."""
    data = load_registry(registry_path, repo_root=repo_root, verify_paths=True)
    discovered: dict[str, type[Any]] = {}

    for entry in data["policies"]:
        pid = entry["id"]
        if pid in reserved_keys:
            raise RegistryError(
                f"Registered policy id {pid!r} collides with a built-in policy key"
            )
        policy_cls = load_policy_class(
            pid,
            registry_path=registry_path,
            repo_root=repo_root,
            verify_interface=True,
        )
        policy_cls.name = pid
        discovered[pid] = policy_cls

    if include_aliases:
        for alias, spec in data.get("aliases", {}).items():
            if alias in reserved_keys or alias in discovered:
                raise RegistryError(f"Policy alias {alias!r} collides with an existing key")
            if isinstance(spec, dict) and "tuning" in spec:
                discovered[alias] = load_policy_class(
                    alias,
                    registry_path=registry_path,
                    repo_root=repo_root,
                    verify_interface=True,
                )
            else:
                target = spec if isinstance(spec, str) else spec["target"]
                discovered[alias] = discovered[target]

    return discovered
