"""Persistent Markdown benchmark ledger (`docs/BENCHMARKS.md`) to avoid re-running past final versions."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BENCHMARKS_MD = PROJECT_ROOT / "docs" / "BENCHMARKS.md"

SCENARIO_SHORT_MAP = {
    "building_train_7/fairbanks_7": "fairbanks_7",
    "building_train_7/phoenix_3": "phoenix_3",
    "building_train_8/denver_6": "denver_6",
    "building_train_8/atlanta_1": "atlanta_1",
    "building_train_1/fairbanks_1": "fairbanks_1",
    "building_train_8/fairbanks_8": "fairbanks_8",
    "building_train_2/fairbanks_2": "fairbanks_2",
    "building_train_8/phoenix_4": "phoenix_4",
    "building_train_1/phoenix_5": "phoenix_5",
    "building_train_2/phoenix_6": "phoenix_6",
    "gen:building_0500/fairbanks_2": "b0500_fb2",
    "gen:building_0501/phoenix_1": "b0501_phx1",
    "gen:building_0502/denver_2": "b0502_den2",
    "gen:building_0504/atlanta_2": "b0504_atl2",
    "gen:building_0505/singapore_1": "b0505_sg1",
    "gen:building_0506/fairbanks_5": "b0506_fb5",
}

SUITE_SCHEMAS: dict[str, dict] = {
    "7d": {
        "score_col": "Mean Score",
        "vs_col": "vs v_8",
        "baseline_version": "v_8",
        "scenarios": ["fairbanks_7", "phoenix_3", "denver_6", "atlanta_1", "fairbanks_1"],
        "columns": [
            "Version", "Mean Score", "vs v_8", "C", "E", "G",
            "fairbanks_7", "phoenix_3", "denver_6", "atlanta_1", "fairbanks_1",
            "ms/step", "Note",
        ],
    },
    "30d": {
        "score_col": "Mean Score",
        "vs_col": "vs v_8",
        "baseline_version": "v_8",
        "scenarios": ["fairbanks_7", "phoenix_3", "fairbanks_8", "denver_6"],
        "columns": [
            "Version", "Mean Score", "vs v_8", "C", "E", "G",
            "fairbanks_7", "phoenix_3", "fairbanks_8", "denver_6",
            "ms/step", "Note",
        ],
    },
    "ood1000": {
        "score_col": "Score",
        "vs_col": "vs v_8",
        "baseline_version": "v_8",
        "scenarios": [],
        "columns": [
            "Version", "Score", "vs v_8", "C", "E", "G",
            "ASHP", "ms/step", "Note",
        ],
    },
    "heavy7d": {
        "score_col": "Mean Score",
        "vs_col": "vs v_11",
        "baseline_version": "v_11",
        "scenarios": ["fairbanks_1", "fairbanks_8", "fairbanks_2", "phoenix_4", "phoenix_5", "phoenix_6"],
        "columns": [
            "Version", "Mean Score", "vs v_11", "C", "E", "G",
            "fairbanks_1", "fairbanks_8", "fairbanks_2", "phoenix_4", "phoenix_5", "phoenix_6",
            "ms/step", "Note",
        ],
    },
    "gen7d": {
        "score_col": "Mean Score",
        "vs_col": "vs v_11",
        "baseline_version": "v_11",
        "scenarios": ["b0500_fb2", "b0501_phx1", "b0502_den2", "b0504_atl2", "b0505_sg1", "b0506_fb5"],
        "columns": [
            "Version", "Mean Score", "vs v_11", "C", "E", "G",
            "b0500_fb2", "b0501_phx1", "b0502_den2", "b0504_atl2", "b0505_sg1", "b0506_fb5",
            "ms/step", "Note",
        ],
    },
    "proxy30": {
        "score_col": "Mean Score",
        "vs_col": "vs v_11",
        "baseline_version": "v_11",
        "scenarios": ["Fairbanks", "Phoenix", "Denver", "Atlanta", "Singapore"],
        "columns": [
            "Version", "Mean Score", "vs v_11", "C", "E", "G",
            "Fairbanks", "Phoenix", "Denver", "Atlanta", "Singapore",
            "ms/step", "Note",
        ],
    },
}


def _strip_md(cell: str) -> str:
    return cell.strip().strip("*").strip("`").strip()


def _parse_float(cell: str) -> float | None:
    s = _strip_md(cell).rstrip("%")
    if not s or s == "-":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _short_sc(name: str) -> str:
    return SCENARIO_SHORT_MAP.get(name, name.split("/")[-1])


def _extract_region(text: str, suite: str) -> tuple[str, str, str]:
    start_tag = f"<!-- TABLE:{suite}:START -->"
    end_tag = f"<!-- TABLE:{suite}:END -->"
    i0 = text.find(start_tag)
    i1 = text.find(end_tag)
    if i0 < 0 or i1 < 0 or i1 < i0:
        raise ValueError(f"Missing markers {start_tag} / {end_tag} in benchmarks markdown.")
    head = text[: i0 + len(start_tag)]
    body = text[i0 + len(start_tag) : i1]
    tail = text[i1:]
    return head, body, tail


def load_benchmark_table(suite: str, md_path: Path = BENCHMARKS_MD) -> dict[str, dict]:
    """Parse rows inside `<!-- TABLE:<suite>:START/END -->` into `{version: row_dict}`."""
    if suite not in SUITE_SCHEMAS:
        raise ValueError(f"Unknown suite {suite!r}; expected one of {sorted(SUITE_SCHEMAS)}")
    if not md_path.exists():
        return {}

    text = md_path.read_text(encoding="utf-8")
    _, body, _ = _extract_region(text, suite)
    lines = [ln.strip() for ln in body.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return {}

    headers = [_strip_md(h) for h in lines[0].strip("|").split("|")]
    schema = SUITE_SCHEMAS[suite]
    rows: dict[str, dict] = {}
    for ln in lines[2:]:
        cells = [_strip_md(c) for c in ln.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        rec = dict(zip(headers, cells))
        ver = rec.get("Version", "")
        if not ver:
            continue
        score = _parse_float(rec.get(schema["score_col"], ""))
        vs_col = schema.get("vs_col", "vs v_8")
        entry: dict = {
            "version": ver,
            "mean": score,
            "score": score,
            "pct_vs_base": _parse_float(rec.get(vs_col, "")),
            "C": _parse_float(rec.get("C", "")),
            "E": _parse_float(rec.get("E", "")),
            "G": _parse_float(rec.get("G", "")),
            "ms_step": _parse_float(rec.get("ms/step", "")),
            "note": rec.get("Note", ""),
        }
        if schema["scenarios"]:
            entry["scenarios"] = {
                sc: _parse_float(rec.get(sc, ""))
                for sc in schema["scenarios"]
                if _parse_float(rec.get(sc, "")) is not None
            }
        if suite == "ood1000":
            entry["ashp"] = rec.get("ASHP", "-")
        rows[ver] = entry
    return rows


def _fmt_table(suite: str, rows: dict[str, dict], baseline_version: str | None = None) -> str:
    schema = SUITE_SCHEMAS[suite]
    cols = schema["columns"]
    vs_col = schema.get("vs_col", "vs v_8")
    base_ver = baseline_version or schema.get("baseline_version", "v_8")
    base_entry = rows.get(base_ver) or (next(iter(rows.values())) if rows else None)
    base_score = None if base_entry is None else base_entry.get("mean")

    out_lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join("---:" if c not in ("Version", "ASHP", "Note") else "---" for c in cols) + " |",
    ]
    for ver, r in rows.items():
        score = r.get("mean") if r.get("mean") is not None else r.get("score")
        if base_score and score is not None and base_score > 0:
            pct_str = f"{100.0 * (score - base_score) / base_score:+.2f}%"
        else:
            pct_str = "-"
        sc_map = {_short_sc(k): v for k, v in (r.get("scenarios") or {}).items()}
        vals: list[str] = []
        for c in cols:
            if c == "Version":
                vals.append(f"`{ver}`")
            elif c == schema["score_col"]:
                vals.append(f"{score:.6f}" if score is not None else "-")
            elif c == vs_col:
                vals.append(pct_str)
            elif c in ("C", "E", "G"):
                v = r.get(c)
                vals.append(f"{v:.5f}" if v is not None else "-")
            elif c == "ms/step":
                v = r.get("ms_step")
                vals.append(f"{v:.2f}" if v is not None else "-")
            elif c == "ASHP":
                vals.append(str(r.get("ashp") or "-"))
            elif c == "Note":
                vals.append(str(r.get("note") or ""))
            else:
                v = sc_map.get(c)
                vals.append(f"{v:.6f}" if v is not None else "-")
        out_lines.append("| " + " | ".join(vals) + " |")
    return "\n" + "\n".join(out_lines) + "\n"


def upsert_benchmark_row(
    suite: str,
    version: str,
    row: dict,
    md_path: Path = BENCHMARKS_MD,
    baseline_version: str | None = None,
) -> None:
    """Insert or update `version` inside `docs/BENCHMARKS.md` table for `suite`."""
    schema = SUITE_SCHEMAS[suite]
    base_ver = baseline_version or schema.get("baseline_version", "v_8")
    rows = load_benchmark_table(suite, md_path=md_path)
    norm_row = dict(row)
    if norm_row.get("mean") is None and norm_row.get("score") is not None:
        norm_row["mean"] = norm_row["score"]
    if "scenarios" in norm_row and norm_row["scenarios"] is not None:
        norm_row["scenarios"] = {_short_sc(k): float(v) for k, v in norm_row["scenarios"].items()}
    rows[version] = norm_row

    text = md_path.read_text(encoding="utf-8")
    head, _, tail = _extract_region(text, suite)
    table_md = _fmt_table(suite, rows, baseline_version=base_ver)
    md_path.write_text(head + table_md + tail, encoding="utf-8")


def compare_against_md(
    suite: str,
    version: str,
    mean_score: float,
    sc_scores: dict[str, float] | None = None,
    md_path: Path = BENCHMARKS_MD,
    baseline_version: str | None = None,
) -> str:
    """Format a comparison report for `version` against cached final versions in `md_path`."""
    rows = load_benchmark_table(suite, md_path=md_path)
    if not rows:
        return f"[BENCHMARK] No cached rows found in {md_path} for suite={suite!r}."

    schema = SUITE_SCHEMAS[suite]
    base_ver = baseline_version or schema.get("baseline_version", "v_8")
    lines = [f"=== COMPARISON VS STORED {suite.upper()} BASELINES ({md_path.name}) ==="]
    base_score = (rows.get(base_ver) or {}).get("mean")
    best_prev_ver, best_prev_score = min(
        ((k, v["mean"]) for k, v in rows.items() if v.get("mean") is not None and k != version),
        key=lambda kv: kv[1],
        default=(None, None),
    )

    for ver, r in rows.items():
        if ver == version or r.get("mean") is None:
            continue
        prev = float(r["mean"])
        diff = mean_score - prev
        pct = 100.0 * diff / prev
        lines.append(f"  vs {ver:8s} ({prev:.6f}): {version}={mean_score:.6f} ({diff:+.6f} / {pct:+.2f}%)")

    if best_prev_ver and best_prev_score is not None:
        tag = "NEW BEST" if mean_score < best_prev_score else "BEHIND BEST"
        lines.append(
            f"  Verdict vs previous best {best_prev_ver} ({best_prev_score:.6f}): "
            f"{tag} ({100.0 * (mean_score - best_prev_score) / best_prev_score:+.2f}%)"
        )
    if base_score and sc_scores:
        short_new = {_short_sc(k): float(v) for k, v in sc_scores.items()}
        if best_prev_ver and rows[best_prev_ver].get("scenarios"):
            prev_sc = rows[best_prev_ver]["scenarios"]
            diffs = [
                f"{sc}:{short_new[sc]:.6f} vs {prev_sc[sc]:.6f} ({100.0 * (short_new[sc] - prev_sc[sc]) / prev_sc[sc]:+.2f}%)"
                for sc in short_new
                if sc in prev_sc
            ]
            if diffs:
                lines.append("  Per-scenario vs " + best_prev_ver + ": " + " | ".join(diffs))
    return "\n".join(lines)


def _format_cli_summary(md_path: Path) -> str:
    parts: list[str] = []
    for suite in ("7d", "30d", "ood1000", "heavy7d", "gen7d", "proxy30"):
        rows = load_benchmark_table(suite, md_path=md_path)
        parts.append(f"[{suite}] ({len(rows)} versions)")
        for ver, r in rows.items():
            pct = f"{r['pct_vs_base']:+.2f}%" if r.get("pct_vs_base") is not None else "n/a"
            ms = f"{r['ms_step']:.2f}ms" if r.get("ms_step") is not None else "-"
            parts.append(f"  {ver:8s}: {r['mean']:.6f} ({pct:>7s}) | {ms} | {r.get('note', '')}")
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect persistent ML+EMPC benchmarks.")
    parser.add_argument("--md", type=Path, default=BENCHMARKS_MD)
    parser.add_argument("--show", action="store_true", help="Print cached benchmark tables.")
    args = parser.parse_args()
    if args.show or True:
        print(_format_cli_summary(args.md))


if __name__ == "__main__":
    main()
