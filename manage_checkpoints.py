#!/usr/bin/env python3
"""
Checkpoint management utility for violation detection benchmarks.

Commands:
    python manage_checkpoints.py list [TAG]          # List checkpoints for a run
    python manage_checkpoints.py status [TAG]        # Show detailed checkpoint status
    python manage_checkpoints.py recover [TAG] [LLM] # Show recovery info for a checkpoint
    python manage_checkpoints.py cleanup [TAG] [LLM] # Delete checkpoint(s)
    python manage_checkpoints.py resume [TAG] [LLM]  # Resume from checkpoint
"""

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.config import RESULTS_DIR
from nbc_benchmark.evaluation.checkpoint import CheckpointManager


def list_checkpoints(run_tag: Optional[str] = None):
    """List all checkpoints across runs or for a specific run."""
    if run_tag:
        run_dir = RESULTS_DIR / run_tag
        if not run_dir.exists():
            print(f"✗ Run directory not found: {run_dir}")
            return

        cm = CheckpointManager(run_dir)
        checkpoints = cm.list_checkpoints()

        if not checkpoints:
            print(f"✓ No active checkpoints for run: {run_tag}")
            return

        print(f"\n📋 Checkpoints for run: {run_tag}\n")
        for llm_name, stats in sorted(checkpoints.items()):
            print(f"  {llm_name}:")
            print(f"    Progress:   {stats['progress']} ({stats['percentage']})")
            print(f"    Saved:      {stats['saved_at']}")
            print(f"    Fingerprint: {stats['fingerprint']}")
        print()
    else:
        # List all checkpoints across all runs
        all_checkpoints = {}
        for run_dir in sorted(RESULTS_DIR.iterdir()):
            if run_dir.is_dir():
                cm = CheckpointManager(run_dir)
                checkpoints = cm.list_checkpoints()
                if checkpoints:
                    all_checkpoints[run_dir.name] = checkpoints

        if not all_checkpoints:
            print("✓ No active checkpoints found")
            return

        print(f"\n📋 All active checkpoints:\n")
        for run_tag, checkpoints in sorted(all_checkpoints.items()):
            print(f"  {run_tag}:")
            for llm_name, stats in sorted(checkpoints.items()):
                print(f"    {llm_name}: {stats['progress']} ({stats['percentage']})")
        print()


def show_status(run_tag: str):
    """Show detailed checkpoint status for a run."""
    run_dir = RESULTS_DIR / run_tag
    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        return

    cm = CheckpointManager(run_dir)
    checkpoints = cm.list_checkpoints()

    if not checkpoints:
        print(f"✓ No active checkpoints for run: {run_tag}")
        # Show if run is complete
        if (run_dir / "run_history.json").exists():
            with open(run_dir / "run_history.json", "r") as f:
                history = json.load(f)
            print(f"\n✓ Run has completed history with {len(history)} LLM run(s)")
            for entry in history:
                vd_acc = entry.get("violation_detection", {}).get("binary_accuracy", 0)
                print(f"  {entry['llm_name']}: {vd_acc*100:.1f}% accuracy")
        print()
        return

    print(f"\n📊 Checkpoint Status for: {run_tag}\n")
    for llm_name, stats in sorted(checkpoints.items()):
        print(f"  {llm_name}:")
        print(f"    ├─ Progress:   {stats['progress']} ({stats['percentage']})")
        print(f"    ├─ Saved:      {stats['saved_at']}")
        print(f"    └─ Fingerprint: {stats['fingerprint']}")
    print()


def show_recovery_info(run_tag: str, llm_name: Optional[str] = None):
    """Show recovery/resume instructions."""
    run_dir = RESULTS_DIR / run_tag
    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        return

    cm = CheckpointManager(run_dir)
    checkpoints = cm.list_checkpoints()

    if not checkpoints:
        print(f"✓ No active checkpoints for run: {run_tag}")
        return

    if llm_name:
        if llm_name not in checkpoints:
            print(f"✗ No checkpoint found for {llm_name} in run {run_tag}")
            return
        targets = [llm_name]
    else:
        targets = list(checkpoints.keys())

    print(f"\n🔄 Recovery Instructions for: {run_tag}\n")
    for target_llm in targets:
        instr = cm.recovery_instructions(target_llm)
        if instr:
            print(instr)
            print("\n  Command to resume:")
            print(f"    python run_violation_benchmark.py \\")
            print(f"      --dataset datasets/local_200_balanced.json \\")
            print(f"      --llms {target_llm} \\")
            print(f"      --tag {run_tag}")
            print()


def cleanup_checkpoints(run_tag: str, llm_name: Optional[str] = None):
    """Delete checkpoint(s)."""
    run_dir = RESULTS_DIR / run_tag
    if not run_dir.exists():
        print(f"✗ Run directory not found: {run_dir}")
        return

    cm = CheckpointManager(run_dir)

    if llm_name:
        if not cm.checkpoint_exists(llm_name):
            print(f"✗ No checkpoint found for {llm_name}")
            return
        cm.delete_checkpoint(llm_name)
        print(f"✓ Deleted checkpoint for {llm_name}")
    else:
        cm.cleanup_all_checkpoints()
        print(f"✓ Cleaned up all checkpoints for {run_tag}")


def main():
    parser = argparse.ArgumentParser(
        description="Manage checkpoints for violation detection benchmarks",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # list
    list_parser = subparsers.add_parser("list", help="List all checkpoints")
    list_parser.add_argument(
        "run_tag", nargs="?", default=None,
        help="Specific run tag (optional)",
    )

    # status
    status_parser = subparsers.add_parser("status", help="Show checkpoint status")
    status_parser.add_argument("run_tag", help="Run tag")

    # recover
    recover_parser = subparsers.add_parser(
        "recover", help="Show recovery/resume instructions",
    )
    recover_parser.add_argument("run_tag", help="Run tag")
    recover_parser.add_argument(
        "llm_name", nargs="?", default=None,
        help="Specific LLM (optional)",
    )

    # cleanup
    cleanup_parser = subparsers.add_parser("cleanup", help="Delete checkpoint(s)")
    cleanup_parser.add_argument("run_tag", help="Run tag")
    cleanup_parser.add_argument(
        "llm_name", nargs="?", default=None,
        help="Specific LLM (optional, delete all if not specified)",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    if args.command == "list":
        list_checkpoints(args.run_tag)
    elif args.command == "status":
        show_status(args.run_tag)
    elif args.command == "recover":
        show_recovery_info(args.run_tag, args.llm_name)
    elif args.command == "cleanup":
        cleanup_checkpoints(args.run_tag, args.llm_name)


if __name__ == "__main__":
    main()
