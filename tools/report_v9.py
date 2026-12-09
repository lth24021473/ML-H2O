"""Build a V9 report only from complete, matched simulator episodes."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from benchmark_versions import ROOT, digest, policy_source, write_json
from compare_policies import compare, load_runs

CORE_PHASES = (
    ("development", "v8_mixing", "v9_dev", 5),
    ("validation", "v9_validation", "v9_validation_candidate", 5),
    ("full_episodes", "v9_full_episodes", "v9_full_candidate", 3),
)
BANK_PHASES = (
    ("development", "v8_mixing", "v9_bank_dev", 5),
    ("validation", "v9_validation", ("v9_bank_validation", "v9_bank_validation_cold"), 4),
    ("full_episodes", "v9_full_episodes", "v9_bank_full", 3),
)
ABLATIONS = (
    ("Night storage (first prototype)", "v9_night_dev", "v_9_night"),
    ("Cooling pulses", "v9_pulse_dev", "v_9_pulse"),
    ("Heating pulses", "v9_heat_pulse_dev", "v_9_water"),
    ("Outdoor-air heating", "v9_free_heat_dev", "v_9_model"),
    ("Night start scheduling", "v9_schedule_dev", "v_9_schedule"),
    ("Occupied free-cooling storage", "v9_bank_dev", "v_9_bank"),
    ("Tempered occupied storage (single-case prototype)", "v9_temper_dev", "v_9_temper"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Show progress; do not label it a final result")
    parser.add_argument("--profile", choices=("core", "bank"), default="core")
    args = parser.parse_args()
    candidate_policy = "v_9_bank" if args.profile == "bank" else "v_9"
    tested_source = policy_source(candidate_policy)
    if args.profile == "core" and (ROOT / "results/v9_core_report/v9_core_source.py").exists():
        tested_source = ROOT / "results/v9_core_report/v9_core_source.py"
    source_hash = digest(tested_source)
    release_source = ROOT / "submissions/v_9.py"
    released = release_source.read_text(encoding="utf-8")
    if args.profile == "bank":
        expected_release = tested_source.read_text(encoding="utf-8").replace(
            'os.environ.get("V9BANK_TUNE",', 'os.environ.get("V9_TUNE",'
        ).replace('name = "v_9_bank"', 'name = "v_9"')
        equivalent_release = released == expected_release
    else:
        equivalent_release = digest(release_source) == source_hash
    if not args.partial and args.profile == "bank" and not equivalent_release:
        raise ValueError("Released V9 does not match this tested profile; use --partial for an experimental report")
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": source_hash,
        "profile": args.profile,
        "tested_policy": candidate_policy,
        "released_source_sha256": digest(release_source),
        "release_matches_tested_behavior": equivalent_release,
        "kaggle_best_user_reported": 0.00952,
        "status": "partial" if args.partial else "complete",
        "phases": {}, "ablations": [],
        "limitations": [
            "Các kết quả dùng kịch bản công khai của simulator, không phải điểm chấm riêng trên Kaggle.",
            "Vòng 7 ngày và các episode 30 ngày được báo cáo riêng; chưa chạy đủ 30 kịch bản × 30 ngày.",
            "Chỉ một occupancy seed; chưa đo độ dao động qua nhiều seed ngẫu nhiên.",
        ],
    }
    phases = BANK_PHASES if args.profile == "bank" else CORE_PHASES
    for name, base_dir, candidate_dir, expected in phases:
        base_path = ROOT / "results" / base_dir
        baseline = load_runs(base_path, "v_8")
        candidate = {}
        candidate_dirs = (candidate_dir,) if isinstance(candidate_dir, str) else candidate_dir
        for directory in candidate_dirs:
            candidate_path = ROOT / "results" / directory
            additions = load_runs(candidate_path, candidate_policy)
            if set(additions) & set(candidate):
                raise ValueError(f"{name}: duplicate candidate scenario across result roots")
            candidate.update(additions)
        paired_count = len(set(baseline) & set(candidate))
        if not args.partial and paired_count != expected:
            raise ValueError(f"{name}: expected {expected} complete pairs, found {paired_count}")
        if not set(baseline) & set(candidate):
            report["phases"][name] = {"paired_scenarios": 0, "expected": expected}
            continue
        phase = compare(baseline, candidate)
        phase["expected"] = expected
        if any(row["candidate_source_sha256"] != source_hash for row in phase["rows"]):
            raise ValueError(f"{name}: results do not match the current V9 source")
        report["phases"][name] = phase
    baselines = load_runs(ROOT / "results/v8_mixing", "v_8")
    for label, directory, policy in ABLATIONS:
        path = ROOT / "results" / directory
        if not (path / "manifest.json").exists():
            continue
        candidate = load_runs(path, policy)
        if not set(candidate) & set(baselines):
            continue
        comparison = compare(baselines, candidate)
        report["ablations"].append({"label": label, "policy": policy, **comparison})
    output = ROOT / "results" / ("v9_report" if args.profile == "bank" else "v9_core_report")
    write_json(output / "report.json", report)
    lines = [
        "V9 — BÁO CÁO KIỂM CHỨNG LOCAL",
        f"Biến thể đã đo: {candidate_policy}",
        f"Trạng thái: {report['status']}",
        f"SHA-256 bản đã benchmark: {source_hash}",
        f"SHA-256 file V9 giao: {report['released_source_sha256']}",
        f"File giao khớp hành vi bản đã đo (chỉ đổi nhãn policy/biến cấu hình): {equivalent_release}",
        "Loss càng thấp càng tốt. % cải thiện = (loss V8 - loss V9) / loss V8 × 100.",
        "Mốc Kaggle do người dùng cung cấp: 0.00952; các số local dưới đây không phải điểm Kaggle.",
        "", "Giai đoạn | Số cặp hoàn tất | Loss V8 | Loss V9 | Cải thiện",
    ]
    for name, phase in report["phases"].items():
        if not phase["paired_scenarios"]:
            lines.append(f"{name} | 0/{phase['expected']} | đang chạy")
            continue
        lines.append(f"{name} | {phase['paired_scenarios']}/{phase['expected']} | "
                     f"{phase['baseline_loss']:.8f} | {phase['candidate_loss']:.8f} | {phase['improvement_percent']:.4f}%")
        for row in phase["rows"]:
            lines.append(f"  {row['scenario']} ({row['steps']} bước): {row['baseline_loss']:.8f} -> "
                         f"{row['candidate_loss']:.8f} ({row['improvement_percent']:+.4f}%)")
    lines.extend(["", "CÁC BIẾN THỂ ĐÃ THỬ (phạm vi khác nhau, so theo các cặp của từng biến thể)"])
    for experiment in report["ablations"]:
        lines.append(f"{experiment['label']} | {experiment['paired_scenarios']} cặp | "
                     f"{experiment['improvement_percent']:+.4f}%")
    lines.extend(["", "GIỚI HẠN"] + report["limitations"])
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
