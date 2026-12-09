"""Compare paired simulator runs; mismatched seeds/horizons/configs are rejected."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from benchmark_versions import matches_job, write_json


def load_runs(directory: Path, policy: str) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    runs = {}
    for job in manifest["jobs"]:
        if job["policy"] != policy:
            continue
        path = Path(job["summary_path"])
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if matches_job(result, job):
            runs[job["scenario"]] = result
    return runs


def compare(baselines: dict, candidates: dict) -> dict:
    rows = []
    common = sorted(set(baselines) & set(candidates))
    if not common:
        raise ValueError("No complete paired scenarios")
    for scenario in common:
        base, candidate = baselines[scenario], candidates[scenario]
        for key in ("seed", "steps", "config_hashes"):
            if base[key] != candidate[key]:
                raise ValueError(f"{scenario}: mismatched {key}")
        rows.append({
            "scenario": scenario, "steps": base["steps"], "seed": base["seed"],
            "baseline_loss": base["mean_loss"], "candidate_loss": candidate["mean_loss"],
            "improvement_percent": 100 * (base["mean_loss"] - candidate["mean_loss"]) / base["mean_loss"],
            "baseline_comfort_loss": base["comfort_loss"], "candidate_comfort_loss": candidate["comfort_loss"],
            "baseline_energy_loss": base["energy_loss"], "candidate_energy_loss": candidate["energy_loss"],
            "baseline_carbon_loss": base["carbon_loss"], "candidate_carbon_loss": candidate["carbon_loss"],
            "baseline_source_sha256": base["source_sha256"], "candidate_source_sha256": candidate["source_sha256"],
        })
    base_mean = statistics.mean(row["baseline_loss"] for row in rows)
    candidate_mean = statistics.mean(row["candidate_loss"] for row in rows)
    return {
        "paired_scenarios": len(rows), "rows": rows,
        "baseline_loss": base_mean, "candidate_loss": candidate_mean,
        "improvement_percent": 100 * (base_mean - candidate_mean) / base_mean,
        "wins": sum(row["candidate_loss"] < row["baseline_loss"] for row in rows),
        "worst_regression_percent": max(0.0, -min(row["improvement_percent"] for row in rows)),
        "unpaired_baseline_scenarios": sorted(set(baselines) - set(candidates)),
        "unpaired_candidate_scenarios": sorted(set(candidates) - set(baselines)),
        "note": "Matched public-simulator comparison; this is not a Kaggle score.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("candidate_dir", type=Path)
    parser.add_argument("--baseline", default="v_8")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expect", type=int)
    args = parser.parse_args()
    report = compare(load_runs(args.baseline_dir, args.baseline), load_runs(args.candidate_dir, args.candidate))
    if args.expect is not None and report["paired_scenarios"] != args.expect:
        raise ValueError(f"Expected {args.expect} pairs, found {report['paired_scenarios']}")
    report["baseline_policy"] = args.baseline
    report["candidate_policy"] = args.candidate
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
