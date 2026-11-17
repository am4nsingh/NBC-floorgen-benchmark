#!/usr/bin/env python3
"""
run_expanded_benchmark.py — Orchestrate all expanded experimental runs.

This script runs the full paper-ready benchmark battery:

  Phase 1 (Primary — seed 42):
    6 models × 4 strategies = 24 runs on local_600_balanced_seed42.json

  Phase 2 (Variance — seeds 0, 1):
    2 representative models × 2 strategies × 2 seeds = 8 runs

  Phase 3 (appendix ablation not run here — use run_paper_benchmark.py
    directly with --strategy intermediate for individual runs)

Strategies:
    baseline              — single all-at-once prompt (1 LLM call/plan)
    decomposed            — per-category 1-shot prompts (4 calls/plan)
    fewshot_decomposed    — per-category 3-shot prompts (4 calls/plan)
    intermediate          — 2-group RD+VL, FS+SF prompts (2 calls/plan)

Models (primary battery):
    llama3, qwen25           (local Ollama)
    or_llama_70b, or_gpt4o_mini, or_deepseek, or_claude_haiku  (OpenRouter)

Models (variance):
    or_llama_70b, or_claude_haiku  (best frontier pair from prior results)

Usage:
    # Full battery (all phases)
    python run_expanded_benchmark.py --dataset-dir datasets/

    # Phase 1 only (primary seed)
    python run_expanded_benchmark.py --dataset-dir datasets/ --phase 1

    # Phase 2 only (variance seeds)
    python run_expanded_benchmark.py --dataset-dir datasets/ --phase 2

    # Dry run — print the run matrix without executing
    python run_expanded_benchmark.py --dataset-dir datasets/ --dry-run

    # Single strategy for testing
    python run_expanded_benchmark.py --dataset-dir datasets/ --strategies baseline
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent

# ── Model lists ─────────────────────────────────────────────────────
PRIMARY_MODELS = [
    "qwen3.5",                # local small model (floor)
    "or_llama_70b",           # best open-source
    "or_deepseek_r1",         # reasoning model
    "or_claude_haiku",        # fast frontier
]

VARIANCE_MODELS = ["or_llama_70b", "or_claude_haiku"]

ALL_STRATEGIES = ["baseline", "decomposed", "fewshot_decomposed", "intermediate"]

VARIANCE_STRATEGIES = ["baseline", "decomposed"]

# ── Dataset paths ───────────────────────────────────────────────────
DATASET_TEMPLATES = {
    42: "local_600_balanced_seed42.json",
    0:  "local_600_balanced_seed0.json",
    1:  "local_600_balanced_seed1.json",
}


def build_run_matrix(phase: int, strategies: list, dataset_dir: str) -> list:
    """Build list of (tag, dataset_path, models, strategy, seed) tuples."""
    runs = []
    ds_dir = Path(dataset_dir)

    if phase in (0, 1):
        # Phase 1: primary seed 42, all models, requested strategies
        ds_path = ds_dir / DATASET_TEMPLATES[42]
        for strat in strategies:
            for model in PRIMARY_MODELS:
                tag = f"paper_s42_{strat}_{model}"
                runs.append({
                    "tag": tag,
                    "dataset": str(ds_path),
                    "models": [model],
                    "strategy": strat,
                    "seed": 42,
                })

    if phase in (0, 2):
        # Phase 2: variance seeds 0 and 1, representative models
        for seed in [0, 1]:
            ds_path = ds_dir / DATASET_TEMPLATES[seed]
            for strat in VARIANCE_STRATEGIES:
                for model in VARIANCE_MODELS:
                    tag = f"paper_s{seed}_{strat}_{model}"
                    runs.append({
                        "tag": tag,
                        "dataset": str(ds_path),
                        "models": [model],
                        "strategy": strat,
                        "seed": seed,
                    })

    return runs


def run_single(run_spec: dict, log_level: str = "INFO") -> dict:
    """Execute a single benchmark run via subprocess."""
    cmd = [
        sys.executable, str(ROOT / "run_paper_benchmark.py"),
        "--dataset", run_spec["dataset"],
        "--tag", run_spec["tag"],
        "--llms", *run_spec["models"],
        "--strategy", run_spec["strategy"],
        "--seed", str(run_spec["seed"]),
        "--log-level", log_level,
    ]

    print(f"\n{'='*70}")
    print(f"RUN: {run_spec['tag']}")
    print(f"  Strategy : {run_spec['strategy']}")
    print(f"  Models   : {', '.join(run_spec['models'])}")
    print(f"  Dataset  : {run_spec['dataset']}")
    print(f"  Command  : {' '.join(cmd)}")
    print(f"{'='*70}\n")

    t0 = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - t0

    return {
        "tag": run_spec["tag"],
        "returncode": result.returncode,
        "elapsed_s": round(elapsed, 1),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Expanded paper benchmark — multi-strategy, multi-seed runs"
    )
    parser.add_argument("--dataset-dir", default="datasets/",
                        help="Directory containing local_600_balanced_seed*.json files")
    parser.add_argument("--phase", type=int, default=0, choices=[0, 1, 2],
                        help="0=all phases, 1=primary seed only, 2=variance seeds only")
    parser.add_argument("--strategies", nargs="+", default=ALL_STRATEGIES,
                        choices=ALL_STRATEGIES,
                        help="Which strategies to run (default: all four)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the run matrix without executing")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = parser.parse_args()

    runs = build_run_matrix(args.phase, args.strategies, args.dataset_dir)

    print(f"Expanded Benchmark Run Matrix")
    print(f"  Phase       : {'all' if args.phase == 0 else args.phase}")
    print(f"  Strategies  : {', '.join(args.strategies)}")
    print(f"  Total runs  : {len(runs)}")
    print()

    # Validate datasets exist
    missing = set()
    for r in runs:
        if not Path(r["dataset"]).exists():
            missing.add(r["dataset"])
    if missing:
        print("ERROR: Missing dataset files:")
        for m in sorted(missing):
            print(f"  {m}")
        print("\nGenerate them first with generate_dataset.py + build_balanced_600.py")
        sys.exit(1)

    if args.dry_run:
        print(f"\n{'Tag':<45} {'Strategy':<25} {'Models':<20} {'Seed'}")
        print("-" * 100)
        for r in runs:
            print(f"{r['tag']:<45} {r['strategy']:<25} {','.join(r['models']):<20} {r['seed']}")
        print(f"\nTotal: {len(runs)} runs (dry run — nothing executed)")
        return

    # Execute
    results = []
    failed = []
    for i, run_spec in enumerate(runs):
        print(f"\n[{i+1}/{len(runs)}] Starting: {run_spec['tag']}")
        result = run_single(run_spec, args.log_level)
        results.append(result)

        if result["returncode"] != 0:
            failed.append(result["tag"])
            print(f"  FAILED (exit code {result['returncode']}) after {result['elapsed_s']}s")
        else:
            print(f"  OK in {result['elapsed_s']}s")

    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY: {len(results)} runs completed")
    print(f"  Passed: {len(results) - len(failed)}")
    print(f"  Failed: {len(failed)}")
    if failed:
        print(f"  Failed tags: {', '.join(failed)}")

    total_time = sum(r["elapsed_s"] for r in results)
    print(f"  Total time: {total_time/60:.1f} min")

    # Save run log
    log_path = ROOT / "results" / "expanded_run_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump({
            "phase": args.phase,
            "strategies": args.strategies,
            "runs": results,
            "total_time_s": total_time,
            "failed": failed,
        }, f, indent=2)
    print(f"  Run log: {log_path}")


if __name__ == "__main__":
    main()
