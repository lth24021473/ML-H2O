"""Collect completed V10 comparisons across benchmark runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from benchmark_versions import ROOT, digest, write_json
from compare_policies import compare, load_runs


DISPLAY_NAMES = {
    "v8_ml": "V8 có ML",
    "v10_phys": "V10 tắt ML",
    "v10_oat": "Ridge thời tiết",
    "v10_oat_bank": "Ridge chỉ dùng khi tích lạnh",
    "v10_res": "Ridge bù sai số nhiệt",
    "v10_val": "MLP giá trị nhiệt dự trữ",
    "v10_all": "Kết hợp cả ba",
    "v_10": "V10 cấu hình mặc định",
}


def load_v9(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if "v_9" in manifest["policies"]:
        return load_runs(directory, "v_9")
    # Reuse the archived 30-day runs only while the promoted source is equal.
    archive = ROOT / "submissions/experiments/v_9_bank.py"
    released = ROOT / "submissions/v_9.py"
    archived_source = archive.read_text(encoding="utf-8")
    promoted_source = archived_source.replace(
        '    name = "v_9_bank"', '    name = "v_9"',
    ).replace('"V9BANK_TUNE"', '"V9_TUNE"')
    if promoted_source != released.read_text(encoding="utf-8"):
        raise ValueError("Archived V9 source differs from the released policy")
    runs = load_runs(directory, "v_9_bank")
    if not runs or any(row["source_sha256"] != digest(archive) or json.loads(row["tuning"])
                       for row in runs.values()):
        raise ValueError("Archived V9 run uses a different source or tuning")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", action="append", nargs=3, metavar=("NAME", "BASELINE", "CANDIDATES"),
        required=True,
    )
    parser.add_argument("--output", type=Path, default=Path("results/v10_report"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    groups = []
    lines = [
        "V10 — So sánh trên mô phỏng local",
        "Loss thấp hơn là tốt hơn. Mức giảm dương thể hiện cải thiện so với V9.",
        "Các lượt ghép cặp dùng cùng kịch bản, seed và số bước.",
    ]
    for name, baseline, candidates in args.group:
        baseline, candidates = Path(baseline), Path(candidates)
        metadata = json.loads((candidates / "manifest.json").read_text(encoding="utf-8"))
        baseline_runs = load_v9(baseline)
        rows = {}
        lines.extend(("", f"{name} | seed {metadata['seed']} | {metadata['steps']} bước"))
        for policy in metadata["policies"]:
            if policy == "v_9":
                continue
            candidate_runs = load_runs(candidates, policy)
            expected = sum(job["policy"] == policy for job in metadata["jobs"])
            if not baseline_runs.keys() & candidate_runs.keys():
                lines.append(f"{DISPLAY_NAMES.get(policy, policy)} | 0/{expected} cặp")
                continue
            result = compare(baseline_runs, candidate_runs)
            result["expected_pairs"] = expected
            rows[policy] = result
            lines.append(
                f"{DISPLAY_NAMES.get(policy, policy)} | {result['paired_scenarios']}/{expected} cặp"
                f" | {result['baseline_loss']:.8f} → {result['candidate_loss']:.8f}"
                f" | giảm {result['improvement_percent']:+.4f}%"
            )
            for row in result["rows"]:
                lines.append(
                    f"  {row['scenario']} | {row['baseline_loss']:.8f} → "
                    f"{row['candidate_loss']:.8f} ({row['improvement_percent']:+.4f}%)"
                )
        groups.append({"name": name, "seed": metadata["seed"], "steps": metadata["steps"], "rows": rows})
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "report.json", groups)
    report = "\n".join(lines) + "\n"
    (args.output / "report.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
