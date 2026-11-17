"""
rescore_results.py
==================
Re-score all 5 generation result sets with the 6 newly added NBC rules:
  - RD-RATIO, RD-BALCONY, RD-ROOM-COUNT
  - VL-BATH-WINDOW-AREA
  - FS-STAIRWIDTH-HIGHRISE
  - SF-FOOTPRINT-CONSISTENCY

Usage:
    cd "Floor Plans Benchmarking"
    python3 -B rescore_results.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# --- Force-load rules.py from source to bypass stale .pyc ---
_rules_path = PROJECT_ROOT / "nbc_benchmark/nbc_rules/rules.py"
_rules_spec = importlib.util.spec_from_file_location("nbc_benchmark.nbc_rules.rules", _rules_path)
_rules_mod = importlib.util.module_from_spec(_rules_spec)
_rules_spec.loader.exec_module(_rules_mod)
sys.modules["nbc_benchmark.nbc_rules.rules"] = _rules_mod

# Now safe to import validator (which imports from nbc_benchmark.nbc_rules.rules)
from nbc_benchmark.generation.validator import validate_generated_plan

RUN_TAGS = [
    "final_baseline_frontier_200",
    "final_2s_frontier_200",
    "final_2s_frontier_200_llama_retry",
    "final_2s_T0_200_both",
    "final_baseline_T0_200_both",
]
RESULTS_ROOT = PROJECT_ROOT / "results"


# --- Aggregation (mirrors pipeline._aggregate_records exactly) ---

def _aggregate_records(records: List[dict], iterative: bool) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    def _llm_err(r): return bool(r.get("llm_error") or r.get("error"))
    def _parsed(r):
        if iterative:
            return r.get("rounds") and r["rounds"][0].get("parsed") is not None
        return r.get("parsed") is not None
    def _summary(r):
        if iterative:
            return r.get("final_summary")
        return r.get("summary")

    llm_errors = sum(1 for r in records if _llm_err(r))
    parse_ok = sum(1 for r in records if _parsed(r))
    schema_ok = sum(
        1 for r in records
        if (r.get("rounds")[0].get("schema", {}).get("valid") if iterative and r.get("rounds")
            else (r.get("schema") or {}).get("valid", False))
    )

    compliance_rates = []
    fully_compliant = 0
    derived_rates: List[float] = []
    derived_fully_compliant = 0
    arithmetic_lifts: List[float] = []
    for r in records:
        s = _summary(r)
        if s is not None:
            cr = s.get("compliance_rate")
            if cr is not None:
                compliance_rates.append(cr)
            if s.get("failed") == 0:
                fully_compliant += 1
        ds = r.get("derived_summary") if not iterative else None
        if ds is not None:
            dcr = ds.get("compliance_rate")
            if dcr is not None:
                derived_rates.append(dcr)
            if ds.get("failed") == 0:
                derived_fully_compliant += 1
        diff = r.get("arithmetic_diff") if not iterative else None
        if isinstance(diff, dict):
            lift = diff.get("arithmetic_lift")
            if isinstance(lift, (int, float)):
                arithmetic_lifts.append(float(lift))

    avg_compliance = (
        round(sum(compliance_rates) / len(compliance_rates), 4)
        if compliance_rates else None
    )
    avg_derived_compliance = (
        round(sum(derived_rates) / len(derived_rates), 4)
        if derived_rates else None
    )
    avg_arithmetic_lift = (
        round(sum(arithmetic_lifts) / len(arithmetic_lifts), 4)
        if arithmetic_lifts else None
    )

    per_cat_totals: Dict[str, List[float]] = {}
    for r in records:
        s = _summary(r)
        if not s:
            continue
        for cat, counts in (s.get("by_category") or {}).items():
            tot = counts.get("total", 0)
            if tot > 0:
                per_cat_totals.setdefault(cat, []).append(counts["passed"] / tot)

    per_category = {
        cat: round(sum(xs) / len(xs), 4) for cat, xs in per_cat_totals.items()
    }

    agg: Dict[str, Any] = {
        "n_specs": n,
        "llm_errors": llm_errors,
        "parse_success_rate": round(parse_ok / n, 4),
        "schema_valid_rate": round(schema_ok / n, 4),
        "avg_compliance_rate": avg_compliance,
        "fully_compliant_count": fully_compliant,
        "fully_compliant_rate": round(fully_compliant / n, 4),
        "per_category_compliance": per_category,
    }

    if avg_derived_compliance is not None:
        agg["avg_derived_compliance_rate"] = avg_derived_compliance
        agg["derived_fully_compliant_count"] = derived_fully_compliant
        agg["derived_fully_compliant_rate"] = round(derived_fully_compliant / n, 4)
    if avg_arithmetic_lift is not None:
        agg["avg_arithmetic_lift"] = avg_arithmetic_lift

    if iterative:
        rounds_needed = [r.get("final_round") for r in records if r.get("final_round") is not None]
        converged = sum(1 for r in records if r.get("converged"))
        agg.update({
            "converged_count": converged,
            "converged_rate": round(converged / n, 4),
            "avg_rounds_used": round(sum(rounds_needed) / n, 2) if rounds_needed else None,
        })
        agg["per_round"] = _per_round_summary(records)

    return agg


def _per_round_summary(records: List[dict]) -> List[Dict[str, Any]]:
    by_round: Dict[int, List[float]] = {}
    fix_rates: Dict[int, List[float]] = {}
    reg_rates: Dict[int, List[float]] = {}
    for r in records:
        for rd in r.get("rounds", []):
            idx = rd["round"]
            s = rd.get("summary") or {}
            cr = s.get("compliance_rate")
            if cr is not None:
                by_round.setdefault(idx, []).append(cr)
            dlt = rd.get("delta") or {}
            if dlt.get("fix_rate") is not None:
                fix_rates.setdefault(idx, []).append(dlt["fix_rate"])
            if dlt.get("regression_rate") is not None:
                reg_rates.setdefault(idx, []).append(dlt["regression_rate"])
    out = []
    for idx in sorted(by_round.keys()):
        vals = by_round[idx]
        out.append({
            "round": idx,
            "avg_compliance_rate": round(sum(vals) / len(vals), 4),
            "avg_fix_rate": (round(sum(fix_rates[idx]) / len(fix_rates[idx]), 4)
                             if fix_rates.get(idx) else None),
            "avg_regression_rate": (round(sum(reg_rates[idx]) / len(reg_rates[idx]), 4)
                                    if reg_rates.get(idx) else None),
            "n": len(vals),
        })
    return out


def _write_metrics_csv(path: Path, all_results: Dict[str, Any], iterative: bool) -> None:
    has_derived = any(
        "avg_derived_compliance_rate" in (data.get("aggregate") or {})
        for data in all_results.values()
    )
    headers = [
        "model", "n_specs", "parse_success_rate", "schema_valid_rate",
        "avg_compliance_rate", "fully_compliant_rate", "llm_errors",
    ]
    if has_derived:
        headers += ["avg_derived_compliance_rate", "derived_fully_compliant_rate", "avg_arithmetic_lift"]
    if iterative:
        headers += ["converged_rate", "avg_rounds_used"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for llm_name, data in all_results.items():
            agg = data.get("aggregate", {})
            row = [
                llm_name,
                agg.get("n_specs"),
                agg.get("parse_success_rate"),
                agg.get("schema_valid_rate"),
                agg.get("avg_compliance_rate"),
                agg.get("fully_compliant_rate"),
                agg.get("llm_errors"),
            ]
            if has_derived:
                row += [
                    agg.get("avg_derived_compliance_rate"),
                    agg.get("derived_fully_compliant_rate"),
                    agg.get("avg_arithmetic_lift"),
                ]
            if iterative:
                row += [agg.get("converged_rate"), agg.get("avg_rounds_used")]
            writer.writerow(row)


@dataclass
class _FakeConfig:
    run_tag: str = ""
    style: str = "rule_grounded"
    iterative: bool = False
    max_rounds: int = 5
    two_stage: bool = False
    best_of_n: int = 1
    derive_fields: bool = True
    sample_size: int = 0
    seed: int = 42
    llm_names: List[str] = field(default_factory=list)


def _write_text_report(path: Path, all_results: Dict[str, Any], config: _FakeConfig) -> None:
    lines = []
    bar = "=" * 78
    lines.append(bar)
    lines.append("NBC FLOOR PLAN GENERATION REPORT  [re-scored 2026-05-01]")
    lines.append(bar)
    lines.append(f"Run tag       : {config.run_tag}")
    lines.append(f"Style         : {config.style}")
    lines.append(f"Iterative     : {config.iterative}" + (f"  (max_rounds={config.max_rounds})" if config.iterative else ""))
    lines.append(f"Two-stage     : {config.two_stage}")
    lines.append(f"Best-of-N     : {config.best_of_n}")
    lines.append(f"Derive fields : {config.derive_fields}")
    lines.append(f"Sample size   : {config.sample_size}  (seed={config.seed})")
    lines.append(f"LLMs          : {', '.join(config.llm_names)}")
    lines.append(f"New rules     : RD-RATIO, RD-BALCONY, RD-ROOM-COUNT, VL-BATH-WINDOW-AREA, FS-STAIRWIDTH-HIGHRISE, SF-FOOTPRINT-CONSISTENCY")
    lines.append("")

    has_derived = any(
        "avg_derived_compliance_rate" in (data.get("aggregate") or {})
        for data in all_results.values()
    )

    if has_derived:
        header = (f"{'Model':<14}{'Parse':>9}{'Schema':>9}"
                  f"{'Compl(raw)':>12}{'Compl(der)':>12}"
                  f"{'Fully(raw)':>12}{'Fully(der)':>12}"
                  f"{'ArithLift':>11}{'LLMerr':>9}")
    else:
        header = (f"{'Model':<14}{'Parse':>10}{'Schema':>10}"
                  f"{'Compliance':>14}{'Fully':>10}{'LLMerr':>10}")
    if config.iterative:
        header += f"{'Converged':>12}{'Rounds':>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for llm_name, data in all_results.items():
        agg = data.get("aggregate", {})
        def _pct(x): return f"{100*x:.2f}%" if isinstance(x, (int, float)) else "---"
        def _signed(x):
            if not isinstance(x, (int, float)): return "---"
            return f"{'+' if x >= 0 else ''}{100*x:.2f}pp"
        if has_derived:
            row = (f"{llm_name:<14}"
                   f"{_pct(agg.get('parse_success_rate')):>9}"
                   f"{_pct(agg.get('schema_valid_rate')):>9}"
                   f"{_pct(agg.get('avg_compliance_rate')):>12}"
                   f"{_pct(agg.get('avg_derived_compliance_rate')):>12}"
                   f"{_pct(agg.get('fully_compliant_rate')):>12}"
                   f"{_pct(agg.get('derived_fully_compliant_rate')):>12}"
                   f"{_signed(agg.get('avg_arithmetic_lift')):>11}"
                   f"{str(agg.get('llm_errors', 0)):>9}")
        else:
            row = (f"{llm_name:<14}"
                   f"{_pct(agg.get('parse_success_rate')):>10}"
                   f"{_pct(agg.get('schema_valid_rate')):>10}"
                   f"{_pct(agg.get('avg_compliance_rate')):>14}"
                   f"{_pct(agg.get('fully_compliant_rate')):>10}"
                   f"{str(agg.get('llm_errors', 0)):>10}")
        if config.iterative:
            row += (f"{_pct(agg.get('converged_rate')):>12}"
                    f"{str(agg.get('avg_rounds_used', '---')):>10}")
        lines.append(row)
    lines.append("")

    if has_derived:
        lines.append(
            "Note: 'der' columns recompute ratios (ventilation, ground "
            "coverage, FAR) from their components before scoring. The "
            "ArithLift column is how many percentage points were gained "
            "purely by fixing the LLM's arithmetic."
        )
        lines.append("")

    lines.append("Per-category compliance (averaged across specs)")
    lines.append("-" * 78)
    for llm_name, data in all_results.items():
        agg = data.get("aggregate", {})
        cats = agg.get("per_category_compliance", {})
        if not cats:
            continue
        lines.append(f"  {llm_name}:")
        for cat, rate in cats.items():
            lines.append(f"    {cat:<22}  {100*rate:6.2f}%")
    lines.append("")

    if config.iterative:
        lines.append("Iterative learning curve (compliance by round)")
        lines.append("-" * 78)
        for llm_name, data in all_results.items():
            pr = data.get("aggregate", {}).get("per_round", [])
            if not pr:
                continue
            lines.append(f"  {llm_name}:")
            lines.append(f"    {'round':>6}{'compliance':>14}{'fix_rate':>12}{'regression':>14}{'n':>6}")
            for r in pr:
                lines.append(
                    f"    {r['round']:>6}"
                    f"{('%.2f%%' % (100*r['avg_compliance_rate'])):>14}"
                    f"{('%.2f%%' % (100*r['avg_fix_rate'])) if r.get('avg_fix_rate') is not None else '---':>12}"
                    f"{('%.2f%%' % (100*r['avg_regression_rate'])) if r.get('avg_regression_rate') is not None else '---':>14}"
                    f"{r['n']:>6}"
                )
        lines.append("")

    report = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


# --- Core re-scoring ---

def rescore_record(record: dict) -> dict:
    import copy
    rec = copy.deepcopy(record)
    parsed = rec.get("parsed")
    if parsed is None:
        rec["checks"] = None
        rec["summary"] = None
        rec["derived_checks"] = None
        rec["derived_summary"] = None
        rec["derived_fields"] = []
        rec["arithmetic_diff"] = None
        return rec

    spec = rec.get("spec") or {}
    room_requirements = spec.get("room_requirements") or {}
    if room_requirements and isinstance(parsed, dict):
        parsed["room_requirements"] = room_requirements

    val = validate_generated_plan(parsed, categories=None, derive_fields_flag=True)
    rec["schema"] = val.get("schema")
    rec["checks"] = val.get("checks")
    rec["summary"] = val.get("summary")
    rec["derived_checks"] = val.get("derived_checks")
    rec["derived_summary"] = val.get("derived_summary")
    rec["derived_fields"] = val.get("derived_fields", [])
    rec["arithmetic_diff"] = val.get("arithmetic_diff")
    return rec


def process_run(run_tag: str) -> None:
    run_dir = RESULTS_ROOT / run_tag
    results_path = run_dir / "generation_results.json"

    if not results_path.exists():
        print(f"  [SKIP] {run_tag}: generation_results.json not found")
        return

    print(f"\n{'='*60}")
    print(f"Processing: {run_tag}")
    print(f"{'='*60}")

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    iterative = data.get("iterative", False)
    run_tag_val = data.get("run_tag", run_tag)
    style = data.get("style", "rule_grounded")
    sample_size = data.get("sample_size", 0)
    seed = data.get("seed", 42)
    llm_names = data.get("llm_names", [])
    max_rounds = data.get("max_rounds") or 5

    all_results = data.get("results", {})

    for llm_name, model_data in all_results.items():
        records = model_data.get("records", [])
        print(f"  Model: {llm_name}  ({len(records)} records)")

        rescored_records = []
        for rec in records:
            rescored_records.append(rescore_record(rec))
        model_data["records"] = rescored_records
        model_data["aggregate"] = _aggregate_records(rescored_records, iterative=iterative)
        agg = model_data["aggregate"]
        print(f"    avg_compliance (raw): {agg.get('avg_compliance_rate')}  "
              f"(der): {agg.get('avg_derived_compliance_rate')}  "
              f"fully: {agg.get('fully_compliant_rate')}")
        print(f"    per_category: {agg.get('per_category_compliance')}")

    two_stage_inferred = any(
        r.get("stage2_filled") is not None
        for md in all_results.values()
        for r in md.get("records", [])
    )

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Wrote: {results_path}")

    cfg = _FakeConfig(
        run_tag=run_tag_val, style=style, iterative=iterative,
        max_rounds=max_rounds, two_stage=two_stage_inferred,
        best_of_n=1, derive_fields=True,
        sample_size=sample_size, seed=seed, llm_names=llm_names,
    )
    _write_metrics_csv(run_dir / "generation_metrics.csv", all_results, iterative=iterative)
    print(f"  Wrote: {run_dir / 'generation_metrics.csv'}")
    _write_text_report(run_dir / "generation_report.txt", all_results, cfg)
    print(f"  Wrote: {run_dir / 'generation_report.txt'}")


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(
        description="Re-score generation result sets with the 6 new NBC rules."
    )
    parser.add_argument(
        "--tags", nargs="+", default=None,
        help="Run tags to process (default: the 5 original v1 tags). "
             "Pass _v2 tags here after running rerun_updated_prompts.py.",
    )
    args = parser.parse_args()
    tags_to_run = args.tags if args.tags else RUN_TAGS

    # Sanity check
    evaluate_plan = _rules_mod.evaluate_plan
    test_plan = {
        "rooms": [
            {"room_type": "living", "room_index": 0, "area_sqm": 12.0, "min_dim_m": 3.0, "width_m": 4.0, "height_m": 3.0},
            {"room_type": "bathroom", "room_index": 0, "area_sqm": 2.0, "min_dim_m": 1.3, "width_m": 1.5, "height_m": 1.3},
            {"room_type": "balcony", "room_index": 0, "area_sqm": 3.0, "min_dim_m": 1.0, "width_m": 3.0, "height_m": 1.0},
        ],
        "ventilation": [{"room_type": "living", "room_index": 0, "room_area_sqm": 12.0, "window_opening_area_sqm": 1.5, "ventilation_ratio": 0.125}],
        "egress": {"front_door_count": 1, "front_door_widths_m": [0.9], "door_widths_m": [], "staircase_count": 0, "staircases": []},
        "coverage_and_far": {"building_footprint_sqm": 50.0, "plot_area_sqm": 100.0, "ground_coverage_ratio": 0.5, "far_proxy_single_floor": 0.5},
        "openings": [{"type": "window", "area_sqm": 0.35, "width_m": 0.5}, {"type": "window", "area_sqm": 0.2, "width_m": 0.4}],
        "room_requirements": {"living": 1, "bathroom": 1},
    }
    checks = evaluate_plan(test_plan)
    ids = {c["rule_id"] for c in checks}
    NEW_RULES = {"RD-RATIO", "RD-BALCONY", "RD-ROOM-COUNT", "VL-BATH-WINDOW-AREA", "SF-FOOTPRINT-CONSISTENCY"}
    missing = NEW_RULES - ids
    if missing:
        print(f"[FAIL] Missing new rules in sanity check: {missing}")
        sys.exit(1)
    print(f"[OK] All new rules present ({len(checks)} checks, {len(ids)} unique rule IDs)")

    for run_tag in tags_to_run:
        try:
            process_run(run_tag)
        except Exception as e:
            import traceback
            print(f"  [ERROR] {run_tag}: {e}")
            traceback.print_exc()

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
