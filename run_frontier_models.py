#!/usr/bin/env python3
"""
Frontier Model Batch Runner

Runs generation benchmarks on frontier models via OpenRouter API.

SETUP:
    1. Export your OpenRouter API key:
       export OPENROUTER_API_KEY="sk-or-v1-..."

    2. Run the script:
       python run_frontier_models.py [COMMAND]

MODELS:
    - deepseek      Deepseek R1 (reasoning-focused)
    - gpt5          OpenAI GPT-5 (new frontier model)
    - haiku         Claude Haiku 4.5 (cost-efficient)
    - llama70b      Meta Llama 3.3 70B (high capacity)

COMMANDS:
    deepseek        Run Deepseek-R1 only
    gpt5            Run GPT-5 only
    haiku           Run Claude Haiku only
    llama70b        Run Llama 70B only
    all             Run all four sequentially (default)
    compare         Comparison: 2s vs baseline on frontier models
    help            Show usage

EXAMPLES:
    python run_frontier_models.py deepseek
    python run_frontier_models.py all
    python run_frontier_models.py compare
"""

import subprocess
import sys
import os
from pathlib import Path
from typing import List, Tuple
from datetime import datetime


class FrontierBenchmark:
    """Manages frontier model generation runs."""

    # Model configurations
    MODELS = {
        "deepseek": {
            "llm": "or_deepseek_r1",
            "tag": "final_deepseek_r1_T0_v1",
            "desc": "Deepseek-R1 (Reasoning-focused)",
        },
        "gpt5": {
            "llm": "or_gpt5",
            "tag": "final_gpt5_T0_v1",
            "desc": "GPT-5 (New frontier model)",
        },
        "haiku": {
            "llm": "or_claude_haiku",
            "tag": "final_claude_haiku_T0_v1",
            "desc": "Claude Haiku 4.5 (Cost-efficient)",
        },
        "llama70b": {
            "llm": "or_llama_70b",
            "tag": "final_llama_70b_T0_v1",
            "desc": "Llama 3.3 70B (High capacity)",
        },
    }

    # Default settings
    SEED = 42
    SAMPLE = 20
    STYLE = "zero_shot"
    TWO_STAGE = True
    DERIVE_FIELDS = True

    def __init__(self):
        """Initialize benchmark runner."""
        self.project_root = Path(__file__).parent
        self.script = self.project_root / "run_generation.py"
        self._check_setup()

    def _check_setup(self):
        """Verify setup and dependencies."""
        if not self.script.exists():
            raise FileNotFoundError(
                f"run_generation.py not found in {self.project_root}\n"
                "Make sure you run this from the Floor Plans Benchmarking root directory."
            )

        # Check for API key (optional warning only)
        if not os.environ.get("OPENROUTER_API_KEY"):
            print(
                "⚠️  Warning: OPENROUTER_API_KEY not set in environment.\n"
                "   Set it with: export OPENROUTER_API_KEY='sk-or-v1-...'\n"
                "   Or edit nbc_benchmark/config.py to paste the key.\n"
            )

    def _build_command(
        self, model: str, style: str, two_stage: bool, derive: bool
    ) -> List[str]:
        """Build python command for a single run."""
        cmd = [
            "python",
            str(self.script),
            "--llms",
            model,
            "--style",
            style,
            "--sample",
            str(self.SAMPLE),
            "--seed",
            str(self.SEED),
        ]

        if two_stage:
            cmd.append("--two-stage")
        if derive:
            cmd.append("--derive-fields")

        return cmd

    def run_single_model(self, key: str) -> bool:
        """Run benchmark for a single model."""
        if key not in self.MODELS:
            print(f"❌ Unknown model: {key}")
            return False

        config = self.MODELS[key]
        llm = config["llm"]
        tag = config["tag"]
        desc = config["desc"]

        self._print_header(f"{desc} Generation Run")
        print(f"Tag: {tag}")
        print(f"Model: {llm}")
        print(f"Sample size: {self.SAMPLE}, Seed: {self.SEED}")
        print(f"Style: {self.STYLE}, Two-stage: {self.TWO_STAGE}, Derive: {self.DERIVE_FIELDS}")
        print()

        cmd = self._build_command(llm, self.STYLE, self.TWO_STAGE, self.DERIVE_FIELDS)
        cmd.extend(["--tag", tag])

        print(f"Running: {' '.join(cmd)}\n")

        try:
            result = subprocess.run(cmd, check=True)
            print(f"\n✓ Completed: {tag}")
            return result.returncode == 0
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Failed: {tag} (exit code: {e.returncode})")
            return False

    def run_all_models(self) -> None:
        """Run all four models sequentially."""
        self._print_header("RUNNING ALL FRONTIER MODELS SEQUENTIALLY")
        print(f"Total: {len(self.MODELS)} models")
        print("Estimated time: ~40-60 minutes\n")

        start_time = datetime.now()
        results = {}

        for key in self.MODELS.keys():
            success = self.run_single_model(key)
            results[key] = success
            print()

        elapsed = datetime.now() - start_time

        self._print_summary("BATCH COMPLETE", results, elapsed)

    def run_comparison(self) -> None:
        """Run comparison: two-stage vs baseline."""
        self._print_header("COMPARISON: Two-Stage vs Baseline")
        print("Running GPT-5 and Claude Haiku with both approaches\n")

        comparison_pairs = [
            ("gpt5", "rule_grounded", False),  # baseline
            ("gpt5", "zero_shot", True),  # two-stage
            ("haiku", "rule_grounded", False),  # baseline
            ("haiku", "zero_shot", True),  # two-stage
        ]

        results = {}
        start_time = datetime.now()

        for model_key, style, two_stage in comparison_pairs:
            config = self.MODELS[model_key]
            llm = config["llm"]

            # Build custom tag
            if two_stage:
                tag = f"final_{model_key}_2s_compare_T0_v1"
                desc = f"{config['desc']} with Two-Stage"
            else:
                tag = f"final_{model_key}_baseline_compare_T0_v1"
                desc = f"{config['desc']} Baseline"

            self._print_header(desc)
            print(f"Tag: {tag}\n")

            cmd = self._build_command(llm, style, two_stage, self.DERIVE_FIELDS)
            cmd.extend(["--tag", tag])

            print(f"Running: {' '.join(cmd)}\n")

            try:
                result = subprocess.run(cmd, check=True)
                success = result.returncode == 0
            except subprocess.CalledProcessError as e:
                success = False
                print(f"❌ Failed: {tag} (exit code: {e.returncode})")

            results[tag] = success
            print()

        elapsed = datetime.now() - start_time
        self._print_summary("COMPARISON COMPLETE", results, elapsed)

    def _print_header(self, title: str) -> None:
        """Print a formatted section header."""
        width = 75
        line = "=" * width
        print(f"\n{line}")
        print(f" {title.center(width - 2)}")
        print(f"{line}\n")

    def _print_summary(self, title: str, results: dict, elapsed) -> None:
        """Print a run summary."""
        self._print_header(title)

        passed = sum(1 for v in results.values() if v)
        total = len(results)

        print(f"Results: {passed}/{total} passed\n")

        for tag, success in results.items():
            status = "✓" if success else "❌"
            print(f"{status} {tag}")

        print(f"\nElapsed time: {elapsed}")

        # Results directory
        results_dir = self.project_root / "results"
        print(f"\nResults saved to:")
        for tag in results.keys():
            print(f"  {results_dir / tag}/")

    @staticmethod
    def print_usage():
        """Print usage information."""
        print(
            """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    FRONTIER MODEL BATCH RUNNER                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

SETUP REQUIRED:
  Set your OpenRouter API key:
    export OPENROUTER_API_KEY="sk-or-v1-YOUR_KEY_HERE"

  Or edit: nbc_benchmark/config.py
    OPENROUTER_API_KEY = "sk-or-v1-..."

USAGE:
  python run_frontier_models.py [COMMAND]

COMMANDS:

  deepseek        Run Deepseek-R1 only (~10 min)
  gpt5            Run GPT-5 only (~10 min)
  haiku           Run Claude Haiku 4.5 only (~5 min)
  llama70b        Run Llama 70B only (~10 min)

  all             Run all four models sequentially (default) (~40 min)
  compare         Comparison: 2s vs baseline on frontier models (~30 min)

  help            Show this message

EXAMPLES:

  # Run Deepseek-R1
  python run_frontier_models.py deepseek

  # Run all four sequentially
  python run_frontier_models.py all

  # Run comparison between two-stage and baseline
  python run_frontier_models.py compare

SETTINGS:
  Sample size:     20
  Seed:            42
  Style:           zero_shot
  Mode:            two-stage with field derivation
  Categories:      room_dimensions, ventilation_light, fire_safety_egress, setbacks_far

OUTPUT:
  Results saved to: results/final_[model]_T0_v1/

  Files created:
    - generation_report.txt
    - generation_metrics.csv
    - generation_results.json

MONITORING:
  Check live progress (on Linux/Mac):
    tail -f results/final_[model]_T0_v1/generation_report.txt

  View metrics after completion:
    cat results/final_*/generation_metrics.csv

MODELS:
  or_deepseek_r1   Deepseek R1 - Excels at reasoning tasks
  or_gpt5          GPT-5 - New frontier model from OpenAI
  or_claude_haiku  Claude Haiku 4.5 - Cost-efficient
  or_llama_70b     Llama 3.3 70B - High capacity open model
"""
        )


def main():
    """Main entry point."""
    if len(sys.argv) > 1:
        command = sys.argv[1].lower()
    else:
        command = "all"

    try:
        runner = FrontierBenchmark()

        if command == "help":
            FrontierBenchmark.print_usage()
            sys.exit(0)

        elif command == "all":
            runner.run_all_models()

        elif command == "compare":
            runner.run_comparison()

        elif command in runner.MODELS:
            success = runner.run_single_model(command)
            sys.exit(0 if success else 1)

        else:
            print(f"Unknown command: {command}\n")
            FrontierBenchmark.print_usage()
            sys.exit(1)

    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
