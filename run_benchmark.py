#!/usr/bin/env python3
"""
run_benchmark.py — Main entry point for the NBC Floor Plan Benchmark.

Usage:
    # Full benchmark (requires API keys set as env vars)
    python run_benchmark.py --pkl path/to/ResPlan.pkl --sample 100

    # Quick test with 5 plans
    python run_benchmark.py --pkl path/to/ResPlan.pkl --sample 5 --tag test_run

    # Only specific LLMs
    python run_benchmark.py --pkl path/to/ResPlan.pkl --llms gpt4o claude

    # Combined prompt mode (one prompt per plan instead of per-category)
    python run_benchmark.py --pkl path/to/ResPlan.pkl --combined

    # Violation-detection mode (mixed legal + mutated-illegal plans)
    python run_benchmark.py --pkl path/to/ResPlan.pkl --mutations --illegal-ratio 0.5

    # Difficulty sweep (subtle + medium + obvious violations)
    python run_benchmark.py --pkl path/to/ResPlan.pkl --mutations --difficulty sweep

Environment variables (set before running):
    OPENAI_API_KEY      — for GPT-4o
    ANTHROPIC_API_KEY   — for Claude
    GOOGLE_API_KEY      — for Gemini
    OLLAMA_BASE_URL     — (optional) Ollama endpoint, default: http://localhost:11434
"""

import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.config import BenchmarkConfig, RESULTS_DIR
from nbc_benchmark.evaluation.pipeline import run_benchmark
from nbc_benchmark.evaluation.report import (
    generate_text_report,
    generate_violation_detection_report,
    export_aggregate_csv,
    export_per_category_csv,
    export_violation_detection_csv,
    plot_comparison_chart,
    plot_category_heatmap,
    plot_violation_detection_chart,
    plot_difficulty_comparison,
)
from nbc_benchmark.utils.helpers import setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="NBC Floor Plan Benchmark — evaluate LLMs on NBC 2016 compliance"
    )
    parser.add_argument(
        "--pkl", default=None,
        help="Path to ResPlan.pkl dataset file (not needed if --dataset is used)",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="Path to a pre-generated dataset JSON file (from generate_dataset.py). "
             "When provided, skips ResPlan loading and mutation entirely.",
    )
    parser.add_argument(
        "--sample", type=int, default=100,
        help="Number of plans to sample (default: 100)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--tag", default="run_001",
        help="Run tag for output directory (default: run_001)",
    )
    parser.add_argument(
        "--llms", nargs="+", default=["gpt4o", "claude", "gemini"],
        help="LLMs to evaluate (default: gpt4o claude gemini). "
             "Ollama models: llama3, mistral, phi3, gemma2",
    )
    parser.add_argument(
        "--categories", nargs="+",
        default=["room_dimensions", "ventilation_light",
                 "fire_safety_egress", "setbacks_far"],
        help="NBC check categories to run",
    )
    parser.add_argument(
        "--combined", action="store_true",
        help="Use a single combined prompt per plan instead of per-category",
    )
    # Mutation / violation-detection flags
    parser.add_argument(
        "--mutations", action="store_true",
        help="Enable violation-detection mode (inject illegal mutations into plans)",
    )
    parser.add_argument(
        "--illegal-ratio", type=float, default=0.5,
        help="Fraction of plans to make illegal (default: 0.5). Only with --mutations",
    )
    parser.add_argument(
        "--difficulty", default="medium",
        choices=["subtle", "medium", "obvious", "sweep", "paper"],
        help="Violation difficulty level (default: medium). 'paper' = 300/100/100/100 split",
    )
    parser.add_argument(
        "--min-violations", type=int, default=1,
        help="Min violations per illegal plan (default: 1). Only with --mutations",
    )
    parser.add_argument(
        "--max-violations", type=int, default=3,
        help="Max violations per illegal plan (default: 3). Only with --mutations",
    )
    # Paper split sizes (used when --difficulty paper)
    parser.add_argument(
        "--n-legal", type=int, default=300,
        help="Legal plans in paper split (default: 300). Only with --difficulty paper",
    )
    parser.add_argument(
        "--n-subtle", type=int, default=100,
        help="Subtle-violation plans in paper split (default: 100). Only with --difficulty paper",
    )
    parser.add_argument(
        "--n-medium", type=int, default=100,
        help="Medium-violation plans in paper split (default: 100). Only with --difficulty paper",
    )
    parser.add_argument(
        "--n-obvious", type=int, default=100,
        help="Obvious-violation plans in paper split (default: 100). Only with --difficulty paper",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Number of times to run the benchmark (default: 1). "
             "Each run uses a different seed and gets its own tag (tag_run1, tag_run2, ...).",
    )

    args = parser.parse_args()

    # Validate: need either --pkl or --dataset
    if not args.dataset and not args.pkl:
        parser.error("Either --pkl or --dataset is required.")

    setup_logging(level=args.log_level)

    # When loading a pre-saved dataset, auto-enable mutations mode
    if args.dataset:
        args.mutations = True
        print(f"Loading pre-generated dataset: {args.dataset}")
        print("(Skipping ResPlan loading and mutation generation)")
        print()

    # Auto-set sample_size for paper split
    if args.difficulty == "paper" and args.mutations:
        total_paper = args.n_legal + args.n_subtle + args.n_medium + args.n_obvious
        sample = max(args.sample, total_paper)
    else:
        sample = args.sample

    base_tag = args.tag
    base_seed = args.seed
    n_runs = args.runs

    for run_i in range(1, n_runs + 1):
        # Each run gets its own tag and seed
        run_tag = f"{base_tag}_run{run_i}" if n_runs > 1 else base_tag
        run_seed = base_seed + (run_i - 1)

        if n_runs > 1:
            print(f"\n{'=' * 60}")
            print(f"  RUN {run_i}/{n_runs}  |  tag={run_tag}  |  seed={run_seed}")
            print(f"{'=' * 60}\n")

        config = BenchmarkConfig(
            sample_size=sample,
            seed=run_seed,
            categories=args.categories,
            llm_names=args.llms,
            run_tag=run_tag,
            enable_mutations=args.mutations,
            illegal_ratio=args.illegal_ratio,
            mutation_difficulty=args.difficulty,
            min_violations=args.min_violations,
            max_violations=args.max_violations,
            n_legal=args.n_legal,
            n_subtle=args.n_subtle,
            n_medium=args.n_medium,
            n_obvious=args.n_obvious,
        )

        # Run benchmark
        results = run_benchmark(
            config=config,
            resplan_path=args.pkl,
            use_combined_prompt=args.combined,
            dataset_path=args.dataset,
        )

        # Generate reports
        run_dir = RESULTS_DIR / run_tag

        if args.mutations:
            # Violation-detection reports
            report_text = generate_violation_detection_report(results)
            try:
                print("\n" + report_text)
            except UnicodeEncodeError:
                print("\n" + report_text.encode("ascii", "replace").decode("ascii"))
            report_path = run_dir / "violation_detection_report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            export_violation_detection_csv(results, str(run_dir / "violation_detection_metrics.csv"))
            plot_violation_detection_chart(results, str(run_dir / "violation_detection_chart.png"))
            plot_difficulty_comparison(results, str(run_dir / "difficulty_comparison.png"))
        else:
            # Standard reports
            report_text = generate_text_report(results)
            print("\n" + report_text)
            report_path = run_dir / "report.txt"
            with open(report_path, "w", encoding="utf-8") as f:
                f.write(report_text)
            export_aggregate_csv(results, str(run_dir / "aggregate_metrics.csv"))
            export_per_category_csv(results, str(run_dir / "per_category_metrics.csv"))
            plot_comparison_chart(results, str(run_dir / "comparison_chart.png"))
            plot_category_heatmap(results, str(run_dir / "category_heatmap.png"))

        print(f"\nRun {run_i}/{n_runs} complete! Outputs in: {run_dir}")

    if n_runs > 1:
        print(f"\nAll {n_runs} runs complete. Results in: {RESULTS_DIR / base_tag}_run1 … _run{n_runs}")


if __name__ == "__main__":
    main()
