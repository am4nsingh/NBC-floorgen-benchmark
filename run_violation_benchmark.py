#!/usr/bin/env python3
"""
run_violation_benchmark.py — Run the violation-detection benchmark.

Creates a mixed dataset of legal + illegal (mutated) floor plans
and tests whether LLMs can correctly identify NBC violations.

Usage:
    # Default: 50% illegal plans, medium difficulty
    python run_violation_benchmark.py --pkl path/to/ResPlan.pkl --sample 100

    # All obvious violations (easy test)
    python run_violation_benchmark.py --pkl path/to/ResPlan.pkl --difficulty obvious

    # Subtle violations (hard test)
    python run_violation_benchmark.py --pkl path/to/ResPlan.pkl --difficulty subtle

    # Difficulty sweep (1/3 subtle + 1/3 medium + 1/3 obvious)
    python run_violation_benchmark.py --pkl path/to/ResPlan.pkl --difficulty sweep

    # 70% illegal plans, 1-5 violations each
    python run_violation_benchmark.py --pkl path/to/ResPlan.pkl \
        --illegal-ratio 0.7 --min-violations 1 --max-violations 5

    # Reuse a saved dataset across frontier models (fair comparison)
    python generate_dataset.py --pkl path/to/ResPlan.pkl --output datasets/paper_100.json \
        --n-legal 50 --n-subtle 15 --n-medium 15 --n-obvious 20
    python run_violation_benchmark.py --dataset datasets/paper_100.json \
        --llms or_gpt4o or_claude or_gemini --tag frontier_paper_100

Environment variables:
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, OPENROUTER_API_KEY
    (or paste OpenRouter key directly into nbc_benchmark/config.py)
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.config import BenchmarkConfig, RESULTS_DIR
from nbc_benchmark.evaluation.pipeline import run_violation_detection_benchmark
from nbc_benchmark.evaluation.report import (
    generate_violation_detection_report,
    export_violation_detection_csv,
    plot_violation_detection_chart,
    plot_difficulty_comparison,
    # Also generate standard reports for the accuracy sub-scores
    export_aggregate_csv,
    export_per_category_csv,
)
from nbc_benchmark.utils.helpers import setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="NBC Violation Detection Benchmark — test LLMs on illegal floor plans"
    )
    parser.add_argument(
        "--pkl", default=None,
        help="Path to ResPlan.pkl dataset (not needed if --dataset is used).",
    )
    parser.add_argument(
        "--dataset", default=None,
        help=(
            "Path to a pre-generated dataset JSON (from generate_dataset.py). "
            "When provided, the same mutated plans are reused across all LLM "
            "runs — required for fair frontier-model comparisons."
        ),
    )
    parser.add_argument(
        "--sample", type=int, default=0,
        help=(
            "Number of plans to sample. Default 0 means 'use ALL plans in "
            "the dataset' when --dataset is set, and falls back to 100 when "
            "--pkl is set (since that path needs an explicit count for "
            "ResPlan extraction). Set explicitly (e.g., --sample 50) to "
            "subsample for a quick run."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--tag", default="violation_run_001",
        help="Run tag for output directory",
    )
    parser.add_argument(
        "--llms", nargs="+", default=["gpt4o", "claude", "gemini"],
        help="LLMs to evaluate",
    )
    parser.add_argument(
        "--illegal-ratio", type=float, default=0.5,
        help="Fraction of plans to make illegal (default: 0.5)",
    )
    parser.add_argument(
        "--difficulty", default="medium",
        choices=["subtle", "medium", "obvious", "sweep"],
        help="Violation difficulty (default: medium)",
    )
    parser.add_argument(
        "--min-violations", type=int, default=1,
        help="Minimum violations per illegal plan (default: 1)",
    )
    parser.add_argument(
        "--max-violations", type=int, default=3,
        help="Maximum violations per illegal plan (default: 3)",
    )
    parser.add_argument(
        "--decomposed", action="store_true",
        help=(
            "Use decomposed prompting: one LLM call per NBC category "
            "(room_dimensions, ventilation_light, fire_safety_egress, "
            "setbacks_far) with category-specific few-shot, instead of "
            "one all-at-once prompt. Costs ~4x more tokens but typically "
            "lifts category detection for small local models."
        ),
    )
    parser.add_argument(
        "--gated-rules", default=None,
        help=(
            "Comma-separated rule IDs to exclude from mutation-only "
            "scoring (Route 1+2). Default: 'VL-RATIO,SF-COVERAGE'. "
            "These rules can't be evaluated fairly on ResPlan source "
            "data (no per-room window area, no plot area). Pass '' to "
            "disable gating entirely, or a custom list like "
            "'VL-RATIO,SF-COVERAGE,FS-DOORWIDTH'."
        ),
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()

    # Need at least one source of plans
    if not args.dataset and not args.pkl:
        parser.error("Either --pkl or --dataset is required.")

    # Resolve --sample default. 0 means "use all plans" when --dataset is
    # set (the pipeline will skip subsampling). For the --pkl path we
    # need an explicit count to know how many ResPlan plans to load, so
    # 0 falls back to 100 there.
    if args.sample == 0 and args.pkl and not args.dataset:
        args.sample = 100
        print("[run_violation_benchmark] --sample not set; defaulting to "
              "100 for --pkl extraction. Pass --sample N to override.")

    setup_logging(level=args.log_level)

    # Parse gated rules (None => scorer default; '' => no gating)
    if args.gated_rules is None:
        gated_rules = None
    elif args.gated_rules.strip() == "":
        gated_rules = []
    else:
        gated_rules = [r.strip().upper() for r in args.gated_rules.split(",") if r.strip()]

    config = BenchmarkConfig(
        sample_size=args.sample,
        seed=args.seed,
        llm_names=args.llms,
        run_tag=args.tag,
        enable_mutations=True,
        illegal_ratio=args.illegal_ratio,
        mutation_difficulty=args.difficulty,
        min_violations=args.min_violations,
        max_violations=args.max_violations,
    )

    # Run benchmark
    results = run_violation_detection_benchmark(
        config=config,
        resplan_path=args.pkl,
        dataset_path=args.dataset,
        decomposed=args.decomposed,
        gated_rules=gated_rules,
    )

    # Generate reports
    run_dir = RESULTS_DIR / args.tag

    report = generate_violation_detection_report(results)
    print("\n" + report)

    report_path = run_dir / "violation_detection_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved to {report_path}")

    # CSVs
    export_violation_detection_csv(results, str(run_dir / "violation_detection_metrics.csv"))

    # Charts
    plot_violation_detection_chart(results, str(run_dir / "violation_detection_chart.png"))
    plot_difficulty_comparison(results, str(run_dir / "difficulty_comparison.png"))

    print(f"\nBenchmark complete! All outputs in: {run_dir}")


if __name__ == "__main__":
    main()
