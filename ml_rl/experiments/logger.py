"""Reproducible, non-overwriting, resumable experiment logger for ml_rl."""

from __future__ import annotations

import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
from typing import Any

from ml_rl import REPO_ROOT

OFFICIAL_FULL_STEPS = 8640
OFFICIAL_FULL_SCENARIOS = 30
SIMULATOR_FINGERPRINT_FILES = (
    "smart_buildings/evaluate.py",
    "score_leaderboard.py",
    "smart_buildings/smart_control/environment/hybrid_action_environment.py",
    "smart_buildings/smart_control/reward/setpoint_energy_carbon_regret.py",
    "smart_buildings/smart_control/simulator/hvac_floorplan_based.py",
    "smart_buildings/smart_control/simulator/simulator_flexible_floor_plan.py",
    "smart_buildings/smart_control/utils/scenario_generator.py",
)
OPERATIONAL_CONFIG_KEYS = frozenset({"min_available_ram_mb", "workers"})
VALID_STATUSES = frozenset({"completed", "failed", "interrupted"})
REQUIRED_RECORD_FIELDS = frozenset(
    {
        "experiment_id",
        "git_commit",
        "policy_id",
        "policy_source_sha256",
        "dataset_manifest_sha256",
        "configuration",
        "random_seed",
        "occupancy_seed",
        "building",
        "weather",
        "episode_steps",
        "total_reward",
        "comfort_loss",
        "energy_cost",
        "carbon_cost",
        "mean_per_step_reward",
        "benchmark_score",
        "wall_clock_runtime_s",
        "policy_inference_ms",
        "peak_ram_mb",
        "status",
    }
)


class ExperimentError(RuntimeError):
    """Raised on invalid experiment state, overwrite attempts, or resume mismatch."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_config_sha256(cfg: Any) -> str:
    """Return a deterministic SHA-256 digest of a JSON-serializable config object."""
    blob = json.dumps(cfg if cfg is not None else {}, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def compute_simulator_fingerprint(repo_root: Path = REPO_ROOT) -> str:
    """Compute canonical LF-normalized SHA-256 over core simulator/reward/eval files."""
    hasher = hashlib.sha256()
    for rel in SIMULATOR_FINGERPRINT_FILES:
        path = repo_root / rel
        if not path.is_file():
            raise ExperimentError(f"Missing simulator fingerprint file: {path}")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(hashlib.sha256(raw).hexdigest().encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _semantic_configuration(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in cfg.items() if k not in OPERATIONAL_CONFIG_KEYS}


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return current HEAD commit SHA (or 'unknown' if unavailable)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def get_memory_stats_mb() -> dict[str, float | None]:
    """Return process RSS, peak RSS, and system available/total RAM in MiB."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)

        ms = MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(ms)
        k32.GlobalMemoryStatusEx(ctypes.byref(ms))

        return {
            "rss_mb": round(pmc.WorkingSetSize / (1024**2), 2),
            "peak_ram_mb": round(pmc.PeakWorkingSetSize / (1024**2), 2),
            "system_total_ram_mb": round(ms.ullTotalPhys / (1024**2), 2),
            "system_avail_ram_mb": round(ms.ullAvailPhys / (1024**2), 2),
        }

    # POSIX fallback
    peak_mb: float | None = None
    try:
        import resource

        ru = resource.getrusage(resource.RUSAGE_SELF)
        # Linux reports KiB; macOS reports bytes.
        divisor = (1024**2) if platform.system() == "Darwin" else 1024.0
        peak_mb = round(ru.ru_maxrss / divisor, 2)
    except Exception:
        pass
    return {
        "rss_mb": peak_mb,
        "peak_ram_mb": peak_mb,
        "system_total_ram_mb": None,
        "system_avail_ram_mb": None,
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class ExperimentLogger:
    """Tracks experiment manifests, per-scenario records, resume state, and summaries.

    Guarantees:
    - Refuses to overwrite an existing experiment directory unless ``resume=True``
      and immutable run parameters match.
    - Never marks an incomplete or non-8640-step run as a valid full benchmark.
    """

    def __init__(
        self,
        *,
        experiment_id: str,
        output_dir: Path,
        split_name: str,
        dataset_manifest_sha256: str,
        expected_scenarios: list[tuple[str, str]],
        policies: dict[str, dict[str, Any]],
        episode_steps: int,
        random_seed: int,
        occupancy_seed: int,
        configuration: dict[str, Any] | None = None,
        resume: bool = False,
        git_commit: str | None = None,
        simulator_fingerprint: str | None = None,
    ) -> None:
        if not experiment_id or not experiment_id.strip():
            raise ExperimentError("experiment_id must be non-empty.")
        if episode_steps <= 0:
            raise ExperimentError(f"episode_steps must be positive, got {episode_steps}")
        if not expected_scenarios:
            raise ExperimentError("expected_scenarios must be non-empty.")
        if not policies:
            raise ExperimentError("policies must be non-empty.")

        self.experiment_id = experiment_id
        self.output_dir = Path(output_dir)
        self.manifest_path = self.output_dir / "manifest.json"
        self.records_jsonl_path = self.output_dir / "records.jsonl"
        self.summary_path = self.output_dir / "summary.json"
        self.runs_dir = self.output_dir / "runs"

        self.split_name = split_name
        self.dataset_manifest_sha256 = dataset_manifest_sha256
        self.expected_scenarios = [(b, w) for b, w in expected_scenarios]
        self.policies = {}
        for k, v in policies.items():
            entry = dict(v)
            if "policy_config_sha256" not in entry:
                entry["policy_config_sha256"] = canonical_config_sha256(
                    entry.get("policy_config", {})
                )
            self.policies[k] = entry
        self.episode_steps = int(episode_steps)
        self.random_seed = int(random_seed)
        self.occupancy_seed = int(occupancy_seed)
        self.configuration = dict(configuration or {})
        self.git_commit = git_commit or get_git_commit()
        self.simulator_fingerprint = simulator_fingerprint or compute_simulator_fingerprint()

        if self.manifest_path.exists():
            if not resume:
                raise ExperimentError(
                    f"Refusing to overwrite existing experiment at {self.output_dir}. "
                    "Pass resume=True to continue an interrupted run, or choose a new experiment_id."
                )
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            self._validate_resume_compatibility(existing)
            self.manifest = existing
            self.manifest["resumed_utc"] = utc_now_iso()
            self.manifest["status"] = "running"
            _atomic_write_json(self.manifest_path, self.manifest)
        else:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.runs_dir.mkdir(parents=True, exist_ok=True)
            self.manifest = {
                "schema_version": 1,
                "experiment_id": self.experiment_id,
                "created_utc": utc_now_iso(),
                "git_commit": self.git_commit,
                "simulator_fingerprint": self.simulator_fingerprint,
                "split_name": self.split_name,
                "dataset_manifest_sha256": self.dataset_manifest_sha256,
                "episode_steps": self.episode_steps,
                "random_seed": self.random_seed,
                "occupancy_seed": self.occupancy_seed,
                "expected_scenarios": [
                    {"building": b, "weather": w} for b, w in self.expected_scenarios
                ],
                "policies": self.policies,
                "configuration": self.configuration,
                "status": "running",
                "conclusion": None,
            }
            _atomic_write_json(self.manifest_path, self.manifest)

    def _validate_resume_compatibility(self, existing: dict[str, Any]) -> None:
        checks = {
            "experiment_id": self.experiment_id,
            "split_name": self.split_name,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "simulator_fingerprint": self.simulator_fingerprint,
            "episode_steps": self.episode_steps,
            "random_seed": self.random_seed,
            "occupancy_seed": self.occupancy_seed,
            "expected_scenarios": [
                {"building": b, "weather": w} for b, w in self.expected_scenarios
            ],
        }
        for key, expected_val in checks.items():
            if existing.get(key) != expected_val:
                raise ExperimentError(
                    f"Cannot resume experiment {self.experiment_id!r}: mismatch on {key!r} "
                    f"(existing={existing.get(key)!r}, requested={expected_val!r})"
                )
        prev_sem_cfg = _semantic_configuration(existing.get("configuration", {}))
        curr_sem_cfg = _semantic_configuration(self.configuration)
        if prev_sem_cfg != curr_sem_cfg:
            raise ExperimentError(
                f"Cannot resume experiment {self.experiment_id!r}: semantic configuration changed "
                f"(existing={prev_sem_cfg!r}, requested={curr_sem_cfg!r})"
            )
        for pid, pinfo in self.policies.items():
            if pid in existing.get("policies", {}):
                prev_policy = existing["policies"][pid]
                prev_sha = prev_policy.get("source_sha256")
                if prev_sha != pinfo.get("source_sha256"):
                    raise ExperimentError(
                        f"Cannot resume experiment {self.experiment_id!r}: policy {pid!r} "
                        f"SHA-256 changed ({prev_sha} != {pinfo.get('source_sha256')})"
                    )
                prev_cfg_sha = prev_policy.get(
                    "policy_config_sha256",
                    canonical_config_sha256(prev_policy.get("policy_config", {})),
                )
                if prev_cfg_sha != pinfo["policy_config_sha256"]:
                    raise ExperimentError(
                        f"Cannot resume experiment {self.experiment_id!r}: policy {pid!r} "
                        f"configuration changed ({prev_cfg_sha} != {pinfo['policy_config_sha256']})"
                    )
            else:
                existing.setdefault("policies", {})[pid] = pinfo

    def run_record_path(self, policy_id: str, building: str, weather: str) -> Path:
        return self.runs_dir / policy_id / f"{building}__{weather}.json"

    def load_completed_record(
        self, policy_id: str, building: str, weather: str
    ) -> dict[str, Any] | None:
        """Return a verified completed record for (policy, building, weather), or None."""
        path = self.run_record_path(policy_id, building, weather)
        if not path.is_file():
            return None
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("status") != "completed":
            return None
        expected_sha = self.policies[policy_id]["source_sha256"]
        expected_cfg_sha = self.policies[policy_id]["policy_config_sha256"]
        record_cfg_sha = record.get(
            "policy_config_sha256",
            canonical_config_sha256(record.get("policy_config", {})),
        )
        record_sim_fp = record.get("simulator_fingerprint")
        record_sem_cfg = _semantic_configuration(record.get("configuration", {}))
        if (
            record.get("experiment_id") != self.experiment_id
            or record.get("policy_source_sha256") != expected_sha
            or record_cfg_sha != expected_cfg_sha
            or (record_sim_fp is not None and record_sim_fp != self.simulator_fingerprint)
            or record.get("dataset_manifest_sha256") != self.dataset_manifest_sha256
            or record.get("episode_steps") != self.episode_steps
            or record.get("occupancy_seed") != self.occupancy_seed
            or record.get("random_seed") != self.random_seed
            or record_sem_cfg != _semantic_configuration(self.configuration)
        ):
            return None
        return record

    def log_scenario_result(self, record: dict[str, Any]) -> Path:
        """Validate and atomically persist one scenario evaluation record."""
        missing = REQUIRED_RECORD_FIELDS - set(record.keys())
        if missing:
            raise ExperimentError(f"Experiment record missing required fields: {sorted(missing)}")
        if record["status"] not in VALID_STATUSES:
            raise ExperimentError(
                f"Invalid record status {record['status']!r}; expected one of {sorted(VALID_STATUSES)}"
            )
        enriched = {
            "simulator_fingerprint": self.simulator_fingerprint,
            **record,
            "logged_utc": utc_now_iso(),
        }
        out_path = self.run_record_path(
            str(record["policy_id"]), str(record["building"]), str(record["weather"])
        )
        _atomic_write_json(out_path, enriched)
        with self.records_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
        return out_path

    def build_summary(
        self,
        *,
        status: str = "completed",
        conclusion: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate all completed scenario records and enforce full-benchmark validity."""
        if status not in VALID_STATUSES:
            raise ExperimentError(f"Invalid experiment status {status!r}")

        expected_keys = [f"{b}/{w}" for b, w in self.expected_scenarios]
        expected_set = set(expected_keys)
        per_policy: dict[str, dict[str, Any]] = {}
        all_complete = True

        for pid, pinfo in self.policies.items():
            completed_rows: dict[str, dict[str, Any]] = {}
            failed_rows: list[str] = []
            for b, w in self.expected_scenarios:
                rec = self.load_completed_record(pid, b, w)
                if rec is not None:
                    completed_rows[f"{b}/{w}"] = rec
                else:
                    raw_path = self.run_record_path(pid, b, w)
                    if raw_path.is_file():
                        raw = json.loads(raw_path.read_text(encoding="utf-8"))
                        if raw.get("status") == "failed":
                            failed_rows.append(f"{b}/{w}")

            missing_scenarios = sorted(expected_set - set(completed_rows))
            is_complete = len(missing_scenarios) == 0
            if not is_complete:
                all_complete = False

            entry: dict[str, Any] = {
                "policy_id": pid,
                "policy_source_sha256": pinfo["source_sha256"],
                "completed_scenarios": len(completed_rows),
                "expected_scenarios": len(expected_keys),
                "missing_scenarios": missing_scenarios,
                "failed_scenarios": failed_rows,
                "complete": is_complete,
                "per_scenario": completed_rows,
            }
            if completed_rows:
                vals = list(completed_rows.values())
                entry["mean_benchmark_score"] = statistics.mean(
                    r["benchmark_score"] for r in vals
                )
                entry["mean_per_step_reward"] = statistics.mean(
                    r["mean_per_step_reward"] for r in vals
                )
                entry["mean_comfort_loss"] = statistics.mean(r["comfort_loss"] for r in vals)
                entry["mean_energy_cost"] = statistics.mean(r["energy_cost"] for r in vals)
                entry["mean_carbon_cost"] = statistics.mean(r["carbon_cost"] for r in vals)
                entry["mean_policy_inference_ms"] = statistics.mean(
                    r["policy_inference_ms"] for r in vals
                )
                entry["total_wall_clock_s"] = sum(r["wall_clock_runtime_s"] for r in vals)
                peak_vals = [r["peak_ram_mb"] for r in vals if r["peak_ram_mb"] is not None]
                entry["max_peak_ram_mb"] = max(peak_vals) if peak_vals else None
            per_policy[pid] = entry

        is_valid_full = (
            self.split_name == "full_official_training_benchmark"
            and self.episode_steps == OFFICIAL_FULL_STEPS
            and len(expected_keys) == OFFICIAL_FULL_SCENARIOS
            and all_complete
            and status == "completed"
        )
        effective_status = status
        if status == "completed" and not all_complete:
            effective_status = "interrupted"

        summary = {
            "schema_version": 1,
            "experiment_id": self.experiment_id,
            "git_commit": self.git_commit,
            "simulator_fingerprint": self.simulator_fingerprint,
            "split_name": self.split_name,
            "dataset_manifest_sha256": self.dataset_manifest_sha256,
            "episode_steps": self.episode_steps,
            "random_seed": self.random_seed,
            "occupancy_seed": self.occupancy_seed,
            "expected_scenarios": expected_keys,
            "all_policies_complete": all_complete,
            "is_valid_full_official_benchmark": is_valid_full,
            "status": effective_status,
            "conclusion": conclusion,
            "updated_utc": utc_now_iso(),
            "policies": per_policy,
        }
        self.manifest["status"] = effective_status
        self.manifest["conclusion"] = conclusion
        self.manifest["updated_utc"] = summary["updated_utc"]
        _atomic_write_json(self.manifest_path, self.manifest)
        _atomic_write_json(self.summary_path, summary)
        return summary
