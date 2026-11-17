#!/usr/bin/env python3
"""
Generate metrics files (report, CSV, charts) for an extracted results.json
that is missing the standard top-level metadata fields.

This script reads the results.json, reconstructs the metadata the report
functions expect (run_tag, mode, timestamp, config, dataset_stats), and
then calls the same report/chart/CSV functions used by run_paper_benchmark.py.

All metrics are derived directly from the pre-computed aggregates already
present in the results.json — no recomputation or approximation.
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.evaluation.report import (
    generate_violation_detection_report,
    export_violation_detection_csv,
    plot_violation_detection_chart,
    plot_difficulty_comparison,
)


def main():
    target_dir = Path(r"results/paper_s42_baseline_or_llama_70b_300a")
    results_path = target_dir / "results.json"

    with open(results_path, "r") as f:
        results = json.load(f)

    # ── Reconstruct metadata from the data itself ──────────────────────
    # The report functions expect: run_tag, mode, timestamp, config, dataset_stats
    run_tag = target_dir.name
    plans = results["per_llm"]["or_llama_70b"]["plans"]
    llm_names = list(results["per_llm"].keys())

    n_legal = sum(1 for p in plans if not p["is_illegal"])
    n_illegal = sum(1 for p in plans if p["is_illegal"])
    total_mutations = sum(len(p.get("mutations", [])) for p in plans)

    diff_counts = Counter(
        p.get("difficulty") for p in plans if p["is_illegal"]
    )

    # Mutation stats by category and rule
    muts_by_cat = defaultdict(int)
    muts_by_rule = defaultdict(int)
    for p in plans:
        for m in p.get("mutations", []):
            muts_by_cat[m.get("category", "unknown")] += 1
            muts_by_rule[m.get("rule_id", "unknown")] += 1

    # Avg/min/max violations per illegal plan
    illegal_viol_counts = [
        p.get("n_mutations", 0) for p in plans if p["is_illegal"]
    ]
    avg_viol = (
        sum(illegal_viol_counts) / len(illegal_viol_counts)
        if illegal_viol_counts else 0
    )
    min_viol = min(illegal_viol_counts) if illegal_viol_counts else 0
    max_viol = max(illegal_viol_counts) if illegal_viol_counts else 0

    vd = results["per_llm"]["or_llama_70b"]["violation_detection"]
    gated_rules = vd.get("gated_rules", ["SF-COVERAGE", "SF-FAR", "VL-RATIO"])

    # Build the standardised results dict the report functions expect
    standardised = {
        "run_tag": run_tag,
        "mode": "violation_detection",
        "timestamp": results.get("timestamp", "extracted"),
        "config": {
            "sample_size": len(plans),
            "seed": 42,
            "categories": [
                "room_dimensions",
                "ventilation_light",
                "fire_safety_egress",
                "setbacks_far",
            ],
            "llm_names": llm_names,
            "enable_mutations": True,
            "illegal_ratio": 0.5,
            "mutation_difficulty": "paper",
            "min_violations": min_viol,
            "max_violations": max_viol,
            "decomposed": False,
            "strategy": "baseline",
            "gated_rules": gated_rules,
            "n_legal": n_legal,
            "n_subtle": diff_counts.get("subtle", 0),
            "n_medium": diff_counts.get("medium", 0),
            "n_obvious": diff_counts.get("obvious", 0),
        },
        "dataset_stats": {
            "total_plans": len(plans),
            "legal_plans": n_legal,
            "illegal_plans": n_illegal,
            "illegal_ratio": round(n_illegal / len(plans), 4) if plans else 0,
            "total_mutations_injected": total_mutations,
            "avg_violations_per_illegal_plan": round(avg_viol, 2),
            "min_violations_per_plan": min_viol,
            "max_violations_per_plan": max_viol,
            "by_difficulty": {
                "subtle": diff_counts.get("subtle", 0),
                "medium": diff_counts.get("medium", 0),
                "obvious": diff_counts.get("obvious", 0),
            },
            "by_split": {
                "legal": n_legal,
                "illegal_subtle": diff_counts.get("subtle", 0),
                "illegal_medium": diff_counts.get("medium", 0),
                "illegal_obvious": diff_counts.get("obvious", 0),
            },
            "mutations_by_category": dict(muts_by_cat),
            "mutations_by_rule": dict(
                sorted(muts_by_rule.items(), key=lambda x: -x[1])
            ),
        },
        "per_llm": results["per_llm"],
    }

    # ── Generate outputs ───────────────────────────────────────────────
    # 1. Text report
    report = generate_violation_detection_report(standardised)
    report_path = target_dir / "violation_detection_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report written to {report_path}")

    # 2. CSV metrics
    csv_path = target_dir / "violation_detection_metrics.csv"
    export_violation_detection_csv(standardised, str(csv_path))
    print(f"CSV written to {csv_path}")

    # 3. Violation detection chart
    chart_path = target_dir / "violation_detection_chart.png"
    plot_violation_detection_chart(standardised, str(chart_path))

    # 4. Difficulty comparison chart
    diff_path = target_dir / "difficulty_comparison.png"
    plot_difficulty_comparison(standardised, str(diff_path))

    # 5. Dataset statistics JSON
    stats_path = target_dir / "dataset_statistics.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(standardised["dataset_stats"], f, indent=2)
    print(f"Dataset statistics written to {stats_path}")

    # ── Print report to console ────────────────────────────────────────
    try:
        print("\n" + report)
    except UnicodeEncodeError:
        print("\n" + report.encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
