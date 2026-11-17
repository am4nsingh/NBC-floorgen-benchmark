#!/usr/bin/env python3
"""
run_paper_benchmark.py — Paper-ready benchmark with the recommended split:

    300 legal (clean) plans
    100 subtle violations  (80-99% of NBC thresholds)
    100 medium violations  (50-80% of NBC thresholds)
    100 obvious violations (10-50% of NBC thresholds)
    ─────────────────────────────────────────────────
    600 total plans

This is the recommended configuration for a publishable evaluation.

Usage:
    # Default paper split (600 plans) — generate from ResPlan.pkl
    python run_paper_benchmark.py --pkl path/to/ResPlan.pkl

    # Use a pre-generated dataset (no ResPlan.pkl or Shapely needed)
    python run_paper_benchmark.py --dataset datasets/paper_600.json --llms gpt4o claude

    # Custom split sizes
    python run_paper_benchmark.py --pkl path/to/ResPlan.pkl \
        --n-legal 400 --n-subtle 150 --n-medium 150 --n-obvious 100

    # Only test specific LLMs
    python run_paper_benchmark.py --pkl path/to/ResPlan.pkl --llms gpt4o claude

    # More violations per plan (stress test)
    python run_paper_benchmark.py --pkl path/to/ResPlan.pkl \
        --min-violations 2 --max-violations 5

Environment variables:
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY
"""

import argparse
import json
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
)
from nbc_benchmark.utils.helpers import setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="Paper-ready NBC Violation Detection Benchmark (300/100/100/100 split)"
    )
    parser.add_argument("--pkl", default=None,
                        help="Path to ResPlan.pkl (not needed if --dataset is used)")
    parser.add_argument("--dataset", default=None,
                        help="Path to a pre-generated dataset JSON file (from generate_dataset.py). "
                             "When provided, skips ResPlan loading and mutation entirely.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--tag", default="paper_run", help="Run tag for output dir")
    parser.add_argument(
        "--llms", nargs="+", default=["gpt4o", "claude", "gemini"],
        help="LLMs to evaluate. Ollama models: llama3, mistral, phi3, gemma2",
    )

    # Split sizes
    parser.add_argument("--n-legal", type=int, default=300,
                        help="Number of legal (clean) plans (default: 300)")
    parser.add_argument("--n-subtle", type=int, default=100,
                        help="Number of subtle-violation plans (default: 100)")
    parser.add_argument("--n-medium", type=int, default=100,
                        help="Number of medium-violation plans (default: 100)")
    parser.add_argument("--n-obvious", type=int, default=100,
                        help="Number of obvious-violation plans (default: 100)")

    # Violation parameters
    parser.add_argument("--min-violations", type=int, default=1,
                        help="Min violations per illegal plan (default: 1)")
    parser.add_argument("--max-violations", type=int, default=3,
                        help="Max violations per illegal plan (default: 3)")

    # Strategy
    parser.add_argument("--strategy", default="baseline",
                        choices=["baseline", "decomposed", "fewshot_decomposed", "intermediate"],
                        help="Detection strategy (default: baseline)")

    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = parser.parse_args()

    # Validate: need either --pkl or --dataset
    if not args.dataset and not args.pkl:
        parser.error("Either --pkl or --dataset is required.")

    setup_logging(level=args.log_level)

    total = args.n_legal + args.n_subtle + args.n_medium + args.n_obvious

    if args.dataset:
        print(f"Paper Benchmark Configuration (pre-generated dataset):")
        print(f"  Dataset       : {args.dataset}")
    else:
        print(f"Paper Benchmark Configuration:")
        print(f"  Legal (clean) : {args.n_legal}")
        print(f"  Subtle        : {args.n_subtle}")
        print(f"  Medium        : {args.n_medium}")
        print(f"  Obvious       : {args.n_obvious}")
        print(f"  Total         : {total}")
        print(f"  Violations    : {args.min_violations}-{args.max_violations} per illegal plan")
    print(f"  LLMs          : {', '.join(args.llms)}")
    print(f"  Strategy      : {args.strategy}")
    print()

    config = BenchmarkConfig(
        sample_size=total,
        seed=args.seed,
        llm_names=args.llms,
        run_tag=args.tag,
        enable_mutations=True,
        mutation_difficulty="paper",
        min_violations=args.min_violations,
        max_violations=args.max_violations,
        n_legal=args.n_legal,
        n_subtle=args.n_subtle,
        n_medium=args.n_medium,
        n_obvious=args.n_obvious,
    )

    # Run
    results = run_violation_detection_benchmark(
        config=config,
        resplan_path=args.pkl,
        dataset_path=args.dataset,
        strategy=args.strategy,
    )

    # Reports
    run_dir = RESULTS_DIR / args.tag

    report = generate_violation_detection_report(results)
    print("\n" + report)

    with open(run_dir / "violation_detection_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    export_violation_detection_csv(results, str(run_dir / "violation_detection_metrics.csv"))
    plot_violation_detection_chart(results, str(run_dir / "violation_detection_chart.png"))
    plot_difficulty_comparison(results, str(run_dir / "difficulty_comparison.png"))

    # Save dataset stats as a separate human-readable file
    ds_stats = results.get("dataset_stats", {})
    with open(run_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump(ds_stats, f, indent=2)

    print(f"\nPaper benchmark complete! All outputs in: {run_dir}")
    print(f"\nDataset statistics:")
    print(json.dumps(ds_stats, indent=2))


if __name__ == "__main__":
    main()
