"""Export the paired version table and compare V7 horizon experiments.

Run after the sweep finishes:
  python tools/analyze_benchmark.py
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics

from benchmark_versions import ROOT, build_report, matches_job, write_json

FEATURES = {
    "v_1": "Kalman 2 trạng thái + MPC ngắn hạn",
    "v_2": "Mô hình nhiệt implicit; đưa giá điện, carbon và công suất bơm vào tối ưu",
    "v_3": "Giữ nhiệt bình nước khi sưởi; thêm tham số thử nghiệm",
    "v_4": "Bù trễ cảm biến; MPC mô phỏng phản hồi nhiều bước",
    "v_5": "Truyền nhiệt giữa phòng; RLS; biên an toàn theo sai số; reset áp suất",
    "v_6": "Dự báo thời tiết nhân quả; tối ưu boiler/bơm và khởi động sáng",
    "v_7": "Vector hóa khởi động sáng; lọc ứng viên MPC; chỉnh mô hình nhiệt",
}


def load_valid_results(directory: Path) -> dict:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    results = {}
    for job in manifest["jobs"]:
        path = Path(job["summary_path"])
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if matches_job(row, job):
                results[(job["policy"], job["scenario"])] = row
    return results


def main():
    output = ROOT / "results/v1_v7_screening"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    report = build_report(output, manifest)
    results = load_valid_results(output)
    scenarios = report["paired_scenarios"]
    report["features"] = FEATURES
    report["limitations"] = [
        "One public building, five public weather strips, one occupancy seed, first seven days only.",
        "This is a local screening comparison, not a Kaggle score or a generalization guarantee.",
        "Policy timing was measured under parallel load; use it as an approximate runtime comparison.",
    ]
    report["per_scenario"] = {
        scenario: {policy: results[(policy, scenario)]["mean_loss"] for policy in FEATURES}
        for scenario in scenarios
    }
    report["horizon_experiments"] = []
    for horizon in (3, 8):
        directory = ROOT / f"results/v7_horizon{horizon}"
        if not (directory / "manifest.json").exists():
            continue
        variants = load_valid_results(directory)
        matched = sorted(set(variants) & set(results))
        if not matched:
            continue
        # Match all experimental conditions except the intended horizon change.
        for key in matched:
            for field in ("seed", "steps", "source_sha256", "config_hashes"):
                if variants[key][field] != results[key][field]:
                    raise ValueError(f"Incompatible ablation: {key} {field}")
        baseline = statistics.mean(results[key]["mean_loss"] for key in matched)
        variant = statistics.mean(variants[key]["mean_loss"] for key in matched)
        report["horizon_experiments"].append({
            "horizon": horizon, "scenarios": [key[1] for key in matched],
            "baseline_h5_loss": baseline, "variant_loss": variant,
            "improvement_percent": 100 * (baseline - variant) / baseline,
            "variant_policy_ms": statistics.mean(variants[key]["policy_ms"] for key in matched),
            "per_scenario": {key[1]: {"h5": results[key]["mean_loss"],
                                      f"h{horizon}": variants[key]["mean_loss"]} for key in matched},
        })
    v8_directory = ROOT / "results/v8_mixing"
    if (v8_directory / "manifest.json").exists():
        variants = load_valid_results(v8_directory)
        matched_scenarios = sorted(s for p, s in variants if ("v_7", s) in results)
        if matched_scenarios:
            for scenario in matched_scenarios:
                for field in ("seed", "steps", "config_hashes"):
                    if variants[("v_8", scenario)][field] != results[("v_7", scenario)][field]:
                        raise ValueError(f"Incompatible V8 comparison: {scenario} {field}")
            baseline = statistics.mean(results[("v_7", s)]["mean_loss"] for s in matched_scenarios)
            variant = statistics.mean(variants[("v_8", s)]["mean_loss"] for s in matched_scenarios)
            report["v8_experiment"] = {
                "scenarios": matched_scenarios, "v7_loss": baseline, "v8_loss": variant,
                "improvement_percent": 100 * (baseline - variant) / baseline,
                "per_scenario": {s: {"v7": results[("v_7", s)]["mean_loss"],
                                     "v8": variants[("v_8", s)]["mean_loss"]} for s in matched_scenarios},
            }
    margin_directory = ROOT / "results/v7_margin012"
    if (margin_directory / "manifest.json").exists():
        variants = load_valid_results(margin_directory)
        matched = sorted(set(variants) & set(results))
        if matched:
            for key in matched:
                for field in ("seed", "steps", "source_sha256", "config_hashes"):
                    if variants[key][field] != results[key][field]:
                        raise ValueError(f"Incompatible margin experiment: {key} {field}")
            baseline = statistics.mean(results[key]["mean_loss"] for key in matched)
            variant = statistics.mean(variants[key]["mean_loss"] for key in matched)
            report["margin_experiment"] = {
                "tuning": {"margin_min": 0.0, "margin_max": 0.12},
                "scenarios": [key[1] for key in matched],
                "baseline_loss": baseline, "variant_loss": variant,
                "improvement_percent": 100 * (baseline - variant) / baseline,
                "per_scenario": {key[1]: {"baseline": results[key]["mean_loss"],
                                          "variant": variants[key]["mean_loss"]} for key in matched},
            }
    v7_results = [results[("v_7", scenario)] for scenario in scenarios]
    if v7_results:
        total_loss = sum(-row["total_reward"] for row in v7_results)
        report["v7_diagnostics"] = {
            "morning_06_08_fraction_of_loss": sum(row["diagnostic"]["morning_loss_sum"] for row in v7_results) / total_loss,
            "empty_building_fraction_of_loss": sum(row["diagnostic"]["empty_loss_sum"] for row in v7_results) / total_loss,
        }
        v7_row = next(row for row in report["rows"] if row["policy"] == "v_7")
        report["v7_diagnostics"]["comfort_fraction_of_loss"] = v7_row["comfort_loss"] / v7_row["mean_loss"]
    report["next_directions"] = [
        {
            "priority": 1,
            "direction": "MPC nhiều thang thời gian và tối ưu khởi động sáng",
            "implementation": "Giữ bước 5 phút gần hiện tại, thêm bước 30–60 phút cho 6–12 giờ tới; định giá nhiệt tích trữ trong sàn và bình nước qua giờ cao điểm.",
            "evidence": "Horizon 3/5/8 bước chỉ thay đổi rất ít điểm; 26.5% loss V7 trong vòng sàng lọc nằm ở 06:00–08:00 khi có người.",
            "status": "Đề xuất cần benchmark, chưa chứng minh tăng điểm.",
        },
        {
            "priority": 2,
            "direction": "Tối ưu chung các AHU với boiler và bơm nước",
            "implementation": "Đưa trạng thái bình và lượng gas đốt thực vào hàm chi phí; tính áp suất bơm chung do phòng đòi hỏi lớn nhất quyết định; thử tối ưu luân phiên AHU–HWS.",
            "evidence": "Chi phí hiện tại của MPC theo AHU dùng nhiệt reheat và công suất bơm cục bộ; solver nước chung được gọi sau khi các AHU đã chọn hành động.",
            "status": "Đề xuất cần benchmark, chưa chứng minh tăng điểm.",
        },
        {
            "priority": 3,
            "direction": "Kiểm chứng khả năng chuyển sang tòa nhà và thời tiết khác",
            "implementation": "Chạy đủ 30 ngày × 30 kịch bản; tune trên các tòa nhà phát triển, kiểm chứng trên tòa nhà công khai được giữ riêng hoặc sinh mới, và thêm occupancy seeds.",
            "evidence": "Bảng hiện tại chỉ bao phủ một tòa nhà, một seed và bảy ngày mỗi khí hậu; mốc Kaggle 0.00952 nằm trên bộ chấm khác.",
            "status": "Điều kiện cần trước khi nhận bản mới tốt hơn để nộp.",
        },
    ]
    write_json(output / "analysis.json", report)
    lines = [
        "SO SÁNH V1–V7 — BENCHMARK LOCAL",
        f"Phạm vi: {len(scenarios)} kịch bản ghép cặp, 2016 bước = 7 ngày mỗi kịch bản.",
        "Cùng tòa nhà building_train_8, 5 khí hậu, occupancy seed 17321.",
        "Loss càng thấp càng tốt. % cải thiện = (loss V1 - loss bản đang xét) / loss V1 × 100.",
        "Đây là vòng sàng lọc; không phải điểm Kaggle hoặc bài đo đầy đủ 30 ngày × 30 kịch bản.",
        "Mốc Kaggle người dùng cung cấp: 0.00952; chưa biết phiên bản.",
        "", "Bản | Số dòng | Loss trung bình | Cải thiện so V1 | ms/lần quyết định | Thay đổi chính",
    ]
    for row in report["rows"]:
        if "mean_loss" not in row:
            continue
        lines.append(f"{row['policy']} | {row['lines']} | {row['mean_loss']:.8f} | "
                     f"{row['improvement_vs_v1_percent']:.2f}% | {row['policy_ms']:.2f} | {FEATURES[row['policy']]}")
    lines.extend(["", "LOSS THEO KHÍ HẬU", "Khí hậu | " + " | ".join(FEATURES)])
    for scenario, values in report["per_scenario"].items():
        lines.append(scenario + " | " + " | ".join(f"{values[p]:.8f}" for p in FEATURES))
    lines.extend(["", "THỬ NGHIỆM HORIZON V7 (chỉ so sánh các kịch bản trùng nhau)"])
    for experiment in report["horizon_experiments"]:
        lines.append(f"H={experiment['horizon']}: loss {experiment['variant_loss']:.8f}; "
                     f"H=5 mặc định {experiment['baseline_h5_loss']:.8f}; "
                     f"cải thiện {experiment['improvement_percent']:.4f}%.")
    if "v8_experiment" in report:
        experiment = report["v8_experiment"]
        lines.extend(["", "V8 THỬ NGHIỆM: SỬA TRỘN GIÓ HỒI",
                      f"V7 loss {experiment['v7_loss']:.8f}; V8 loss {experiment['v8_loss']:.8f}; "
                      f"cải thiện {experiment['improvement_percent']:.4f}% trên các kịch bản ghép cặp.",
                      "Cần kiểm chứng thêm trên tòa nhà khác và bài đo đầy đủ trước khi dùng làm bản nộp."])
    if "margin_experiment" in report:
        experiment = report["margin_experiment"]
        lines.extend(["", "THỬ GIẢM BIÊN AN TOÀN NHIỆT ĐỘ V7",
                      f"Mặc định {experiment['baseline_loss']:.8f}; "
                      f"margin_min=0, margin_max=0.12: {experiment['variant_loss']:.8f}; "
                      f"cải thiện {experiment['improvement_percent']:.2f}%."])
    lines.extend(["", "HƯỚNG ĐI TIẾP THEO (chưa phải kết quả đã tăng điểm)"])
    for direction in report["next_directions"]:
        lines.extend([f"{direction['priority']}. {direction['direction']}",
                      f"   {direction['implementation']}", f"   Cơ sở: {direction['evidence']}"])
    lines.extend(["", "CHẠY BÀI ĐO ĐẦY ĐỦ",
                  r".\.venv\Scripts\python.exe tools/benchmark_versions.py --workers 8 --output results/v1_v7_full",
                  "Lệnh mặc định chạy đủ 8640 bước × 30 kịch bản cho mỗi phiên bản, hỗ trợ tiếp tục lượt đang dở."])
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"analysis": str(output / "analysis.json"),
                      "report": str(output / "report.txt"),
                      "horizon_experiments": report["horizon_experiments"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
