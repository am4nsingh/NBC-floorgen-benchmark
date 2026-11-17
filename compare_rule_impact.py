#!/usr/bin/env python3
"""
compare_rule_impact.py
======================
Research comparison: how do generation compliance rates change when the
6 new NBC rules (RD-RATIO, RD-BALCONY, RD-ROOM-COUNT, VL-BATH-WINDOW-AREA,
FS-STAIRWIDTH-HIGHRISE, SF-FOOTPRINT-CONSISTENCY) are explicitly communicated
in the generation prompt?

Compares v1 runs (original prompts) vs v2 runs (updated prompts):

  v1 baseline: results/final_baseline_frontier_200/
  v2 baseline: results/final_baseline_frontier_200_v2/
  ... etc.

Usage:
    python compare_rule_impact.py               # full report to stdout + file
    python compare_rule_impact.py --csv         # also emit comparison.csv
    python compare_rule_impact.py --only overall per_rule

Output:
    results/rule_impact_comparison.txt
    results/rule_impact_comparison.csv  (if --csv)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULTS_ROOT = Path(__file__).parent / "results"

# v1 tag -> v2 tag pairs
RUN_PAIRS: List[Tuple[str, str]] = [
    ("final_baseline_frontier_200",          "final_baseline_frontier_200_v2"),
    ("final_2s_frontier_200",                "final_2s_frontier_200_v2"),
    ("final_2s_frontier_200_llama_retry",    "final_2s_frontier_200_llama_retry_v2"),
    ("final_2s_T0_200_both",                 "final_2s_T0_200_both_v2"),
    ("final_baseline_T0_200_both",           "final_baseline_T0_200_both_v2"),
]

NEW_RULES = [
    "RD-RATIO",
    "RD-BALCONY",
    "RD-ROOM-COUNT",
    "VL-BATH-WINDOW-AREA",
    "FS-STAIRWIDTH-HIGHRISE",
    "SF-FOOTPRINT-CONSISTENCY",
]


# ── helpers ───────────────────────────────────────────────────────────────────

def _load(tag: str) -> Optional[Dict[str, Any]]:
    p = RESULTS_ROOT / tag / "generation_results.json"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _pct(v: Optional[float], decimals: int = 2) -> str:
    if v is None:
        return "   ---"
    return f"{100 * v:6.{decimals}f}%"


def _signed_pp(delta: Optional[float]) -> str:
    """Format a delta as ±pp string."""
    if delta is None:
        return "    ---"
    sign = "+" if delta >= 0 else ""
    return f"{sign}{100 * delta:.2f}pp"


def _rule_pass_rate(records: List[dict], rule_id: str) -> Optional[float]:
    """Fraction of records where the given rule_id is compliant (among those checked)."""
    compliant = 0
    total = 0
    for rec in records:
        checks = rec.get("checks") or []
        for chk in checks:
            if chk.get("rule_id") == rule_id:
                total += 1
                if chk.get("compliant"):
                    compliant += 1
    if total == 0:
        return None
    return compliant / total


def _overall_compliance(records: List[dict]) -> Optional[float]:
    """Average compliance_rate from summary dicts."""
    rates = []
    for rec in records:
        s = rec.get("summary")
        if s and s.get("compliance_rate") is not None:
            rates.append(s["compliance_rate"])
    return sum(rates) / len(rates) if rates else None


def _fully_compliant_rate(records: List[dict]) -> Optional[float]:
    total = len(records)
    if total == 0:
        return None
    fully = sum(
        1 for rec in records
        if (rec.get("summary") or {}).get("failed", 1) == 0
    )
    return fully / total


# ── main comparison logic ─────────────────────────────────────────────────────

def compare_pair(v1_tag: str, v2_tag: str) -> Optional[Dict[str, Any]]:
    """Return comparison dict for one tag pair, or None if either is missing."""
    d1 = _load(v1_tag)
    d2 = _load(v2_tag)
    if d1 is None:
        print(f"  [SKIP] {v1_tag} not found", file=sys.stderr)
        return None
    if d2 is None:
        print(f"  [SKIP] {v2_tag} not found — run rerun_updated_prompts.py first",
              file=sys.stderr)
        return None

    out: Dict[str, Any] = {
        "v1_tag": v1_tag,
        "v2_tag": v2_tag,
        "style": d1.get("style"),
        "models": {},
    }

    models_v1 = d1.get("results", {})
    models_v2 = d2.get("results", {})
    all_models = sorted(set(models_v1) | set(models_v2))

    for model in all_models:
        md1 = models_v1.get(model, {})
        md2 = models_v2.get(model, {})
        recs1 = md1.get("records", [])
        recs2 = md2.get("records", [])

        entry: Dict[str, Any] = {
            "n_v1": len(recs1),
            "n_v2": len(recs2),
        }

        # overall compliance
        oc1 = _overall_compliance(recs1)
        oc2 = _overall_compliance(recs2)
        entry["overall_v1"] = oc1
        entry["overall_v2"] = oc2
        entry["overall_delta"] = (oc2 - oc1) if (oc1 is not None and oc2 is not None) else None

        # fully compliant rate
        fc1 = _fully_compliant_rate(recs1)
        fc2 = _fully_compliant_rate(recs2)
        entry["fully_compliant_v1"] = fc1
        entry["fully_compliant_v2"] = fc2
        entry["fully_compliant_delta"] = (fc2 - fc1) if (fc1 is not None and fc2 is not None) else None

        # per-rule pass rates for the 6 new rules
        rule_stats: Dict[str, Dict[str, Any]] = {}
        for rule in NEW_RULES:
            r1 = _rule_pass_rate(recs1, rule)
            r2 = _rule_pass_rate(recs2, rule)
            rule_stats[rule] = {
                "v1": r1,
                "v2": r2,
                "delta": (r2 - r1) if (r1 is not None and r2 is not None) else None,
            }
        entry["rule_stats"] = rule_stats

        out["models"][model] = entry

    return out


def format_report(comparisons: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("RESEARCH FINDING: Impact of Explicit Rule Communication on Generation Quality")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Question: When the 6 new NBC rules are explicitly stated in the generation")
    lines.append("prompt, do LLMs generate more compliant floor plans?")
    lines.append("")
    lines.append("New rules added to prompts:")
    for r in NEW_RULES:
        lines.append(f"  - {r}")
    lines.append("")
    lines.append("v1 = original prompts (rules NOT communicated)")
    lines.append("v2 = updated prompts  (rules explicitly stated)")
    lines.append("Delta = v2 - v1  (positive = improvement)")
    lines.append("")

    for cmp in comparisons:
        if cmp is None:
            continue
        lines.append("─" * 78)
        lines.append(f"Run: {cmp['v1_tag']}  (style: {cmp['style']})")
        lines.append("")

        for model, entry in cmp["models"].items():
            n1, n2 = entry["n_v1"], entry["n_v2"]
            lines.append(f"  Model: {model}  (n_v1={n1}, n_v2={n2})")
            lines.append("")
            lines.append(f"  {'Metric':<30} {'v1':>9} {'v2':>9} {'delta':>10}")
            lines.append(f"  {'-'*30} {'-'*9} {'-'*9} {'-'*10}")
            lines.append(f"  {'Overall compliance rate':<30} "
                         f"{_pct(entry['overall_v1']):>9} "
                         f"{_pct(entry['overall_v2']):>9} "
                         f"{_signed_pp(entry['overall_delta']):>10}")
            lines.append(f"  {'Fully compliant rate':<30} "
                         f"{_pct(entry['fully_compliant_v1']):>9} "
                         f"{_pct(entry['fully_compliant_v2']):>9} "
                         f"{_signed_pp(entry['fully_compliant_delta']):>10}")
            lines.append("")
            lines.append(f"  Per-rule pass rates (6 new rules):")
            lines.append(f"  {'Rule':<28} {'v1':>9} {'v2':>9} {'delta':>10}")
            lines.append(f"  {'-'*28} {'-'*9} {'-'*9} {'-'*10}")
            for rule in NEW_RULES:
                rs = entry["rule_stats"].get(rule, {})
                lines.append(f"  {rule:<28} "
                             f"{_pct(rs.get('v1')):>9} "
                             f"{_pct(rs.get('v2')):>9} "
                             f"{_signed_pp(rs.get('delta')):>10}")
            lines.append("")

    lines.append("=" * 78)
    lines.append("END OF COMPARISON")
    lines.append("=" * 78)
    return "\n".join(lines)


def to_csv_rows(comparisons: List[Dict[str, Any]]) -> List[dict]:
    rows = []
    for cmp in comparisons:
        if cmp is None:
            continue
        for model, entry in cmp["models"].items():
            base_row = {
                "run_v1": cmp["v1_tag"],
                "run_v2": cmp["v2_tag"],
                "style": cmp["style"],
                "model": model,
                "n_v1": entry["n_v1"],
                "n_v2": entry["n_v2"],
                "overall_compliance_v1": entry["overall_v1"],
                "overall_compliance_v2": entry["overall_v2"],
                "overall_compliance_delta": entry["overall_delta"],
                "fully_compliant_v1": entry["fully_compliant_v1"],
                "fully_compliant_v2": entry["fully_compliant_v2"],
                "fully_compliant_delta": entry["fully_compliant_delta"],
            }
            for rule in NEW_RULES:
                rs = entry["rule_stats"].get(rule, {})
                base_row[f"{rule}_v1"] = rs.get("v1")
                base_row[f"{rule}_v2"] = rs.get("v2")
                base_row[f"{rule}_delta"] = rs.get("delta")
            rows.append(base_row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare v1 vs v2 generation runs to quantify prompt rule impact."
    )
    parser.add_argument("--csv", action="store_true",
                        help="Also write results/rule_impact_comparison.csv")
    parser.add_argument(
        "--pairs", nargs="+", metavar="V1_TAG:V2_TAG",
        help="Custom v1:v2 tag pairs (e.g. my_run:my_run_v2). "
             "Default: the 5 standard pairs.",
    )
    args = parser.parse_args()

    pairs = RUN_PAIRS
    if args.pairs:
        pairs = []
        for p in args.pairs:
            if ":" not in p:
                print(f"[ERROR] --pairs expects V1_TAG:V2_TAG format, got: {p!r}")
                sys.exit(1)
            v1, v2 = p.split(":", 1)
            pairs.append((v1, v2))

    comparisons = []
    for v1_tag, v2_tag in pairs:
        cmp = compare_pair(v1_tag, v2_tag)
        comparisons.append(cmp)

    valid = [c for c in comparisons if c is not None]
    if not valid:
        print("No complete pairs found. Run rerun_updated_prompts.py first.")
        sys.exit(1)

    report = format_report(valid)
    print(report)

    out_path = RESULTS_ROOT / "rule_impact_comparison.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport written to: {out_path}")

    if args.csv:
        import csv
        rows = to_csv_rows(valid)
        csv_path = RESULTS_ROOT / "rule_impact_comparison.csv"
        if rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"CSV written to:    {csv_path}")


if __name__ == "__main__":
    main()
