#!/usr/bin/env python3
"""
generate_dataset.py — One-time dataset generator.

Generates the 600-plan paper dataset (300 legal + 100 subtle + 100 medium
+ 100 obvious violations) and saves it to a JSON file.  Subsequent benchmark
runs can load this file with --dataset, skipping all regeneration.

Usage:
    # Default paper split (600 plans)
    python generate_dataset.py --pkl path/to/ResPlan.pkl

    # Custom split sizes
    python generate_dataset.py --pkl path/to/ResPlan.pkl \
        --n-legal 400 --n-subtle 150 --n-medium 150 --n-obvious 100

    # Custom output path
    python generate_dataset.py --pkl path/to/ResPlan.pkl \
        --output datasets/my_dataset.json

Output:
    A single JSON file containing all plans with their labels, mutations,
    difficulty tiers, and ground-truth metadata.  This file is fully
    self-contained — no ResPlan.pkl or Shapely needed at evaluation time.
"""

import argparse
import json
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.data.loader import prepare_benchmark_data
from nbc_benchmark.data.mutator import (
    create_paper_dataset,
    get_paper_dataset_stats,
)
from nbc_benchmark.nbc_rules.rules import evaluate_plan, summarise_results
from nbc_benchmark.utils.helpers import setup_logging
from rescale_dataset import rescale_plan  # rescale before mutation


# ─────────────────────────────────────────────────────────────────────
# Mutation-vs-plan zombie audit
# ─────────────────────────────────────────────────────────────────────

# Tolerances for numerical comparison between manifest and plan data
_TOL_AREA = 0.02     # m²
_TOL_LEN = 0.02      # m
_TOL_RATIO = 0.001   # ratio


def _audit_mutation_present(plan: dict, mut: dict) -> Tuple[bool, str]:
    """Return (present, observed_str) for a single mutation entry.

    A mutation is "present" if the plan's actual data matches the
    mutation's `mutated_value` for the rule's target field. If present
    is False the mutation is a zombie — recorded but not observable.
    """
    rule = mut.get("rule_id")
    target = mut.get("target", "")
    mutated = mut.get("mutated_value")

    if rule == "FS-FRONTDOOR":
        observed = plan.get("egress", {}).get("front_door_count", 0)
        return (observed == mutated, str(observed))

    if rule in ("RD-AREA", "RD-WIDTH"):
        try:
            rt, idx_str = target.rsplit("_", 1)
            idx = int(idx_str)
        except (ValueError, AttributeError):
            return (False, "(unparseable target)")
        room = next(
            (r for r in plan.get("rooms", [])
             if r.get("room_type") == rt and r.get("room_index") == idx),
            None,
        )
        if room is None:
            return (False, "(room missing)")
        if rule == "RD-AREA":
            return (abs(room["area_sqm"] - mutated) <= _TOL_AREA, str(room["area_sqm"]))
        return (abs(room["min_dim_m"] - mutated) <= _TOL_LEN, str(room["min_dim_m"]))

    if rule == "RD-HABITABLE":
        observed = sum(
            1 for r in plan.get("rooms", [])
            if r.get("room_type") in ("living", "bedroom")
        )
        return (observed == mutated, str(observed))

    if rule == "VL-RATIO":
        try:
            rt, idx_str = target.rsplit("_", 1)
            idx = int(idx_str)
        except (ValueError, AttributeError):
            return (False, "(unparseable target)")
        v_entry = next(
            (v for v in plan.get("ventilation", [])
             if v.get("room_type") == rt and v.get("room_index") == idx),
            None,
        )
        if v_entry is None:
            return (False, "(ventilation entry missing)")
        observed = v_entry.get("ventilation_ratio")
        return (abs(observed - mutated) <= _TOL_RATIO, str(observed))

    if rule == "VL-BATH-WINDOW":
        observed = sum(
            1 for o in plan.get("openings", []) if o.get("type") == "window"
        )
        return (observed == mutated, str(observed))

    if rule in ("FS-FDWIDTH", "FS-DOORWIDTH"):
        try:
            kind, idx_str = target.rsplit("_", 1)
            idx = int(idx_str)
        except (ValueError, AttributeError):
            return (False, "(unparseable target)")
        list_key = (
            "front_door_widths_m" if rule == "FS-FDWIDTH" else "door_widths_m"
        )
        widths = plan.get("egress", {}).get(list_key, [])
        if idx >= len(widths):
            return (False, f"(index {idx} >= len {len(widths)})")
        return (abs(widths[idx] - mutated) <= _TOL_LEN, str(widths[idx]))

    if rule == "FS-STAIRWIDTH":
        try:
            _, idx_str = target.rsplit("_", 1)
            idx = int(idx_str)
        except (ValueError, AttributeError):
            return (False, "(unparseable target)")
        stairs = plan.get("egress", {}).get("staircases", [])
        stair = next((s for s in stairs if s.get("index") == idx), None)
        if stair is None:
            return (False, "(stair missing)")
        return (abs(stair.get("min_dim_m", 0) - mutated) <= _TOL_LEN,
                str(stair.get("min_dim_m")))

    if rule == "SF-COVERAGE":
        observed = plan.get("coverage_and_far", {}).get("ground_coverage_ratio")
        if observed is None:
            return (False, "(coverage missing)")
        return (abs(observed - mutated) <= _TOL_RATIO, str(observed))

    if rule == "SF-FAR":
        observed = plan.get("coverage_and_far", {}).get("far_proxy_single_floor")
        if observed is None:
            return (False, "(far missing)")
        return (abs(observed - mutated) <= _TOL_RATIO, str(observed))

    # Unknown rule — be conservative and flag as not auditable
    return (False, f"(unknown rule {rule})")


def audit_zombies(mixed_dataset: list) -> list:
    """Walk every illegal plan; return a list of (plan_id, mutation, observed)
    tuples for any zombie mutation. Empty list = clean.
    """
    zombies = []
    for entry in mixed_dataset:
        if not entry.get("is_illegal", False):
            continue
        pid = entry["plan"].get("plan_id")
        for mut in entry.get("mutations_applied", []):
            present, observed = _audit_mutation_present(entry["plan"], mut)
            if not present:
                zombies.append({
                    "plan_id": pid,
                    "rule_id": mut.get("rule_id"),
                    "target": mut.get("target"),
                    "mutated_value": mut.get("mutated_value"),
                    "observed": observed,
                })
    return zombies


# Default output directory
DATASETS_DIR = Path(__file__).parent / "datasets"


def main():
    parser = argparse.ArgumentParser(
        description="Generate and save the NBC benchmark dataset (one-time)"
    )
    parser.add_argument(
        "--pkl", required=True,
        help="Path to ResPlan.pkl dataset file",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON file path (default: datasets/paper_600.json)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")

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

    # NBC check categories (stored in the dataset for reference)
    parser.add_argument(
        "--categories", nargs="+",
        default=["room_dimensions", "ventilation_light",
                 "fire_safety_egress", "setbacks_far"],
        help="NBC check categories",
    )

    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = parser.parse_args()
    setup_logging(level=args.log_level)

    total = args.n_legal + args.n_subtle + args.n_medium + args.n_obvious

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DATASETS_DIR / f"paper_{total}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  NBC Benchmark — Dataset Generator")
    print("=" * 60)
    print(f"  ResPlan.pkl   : {args.pkl}")
    print(f"  Legal (clean) : {args.n_legal}")
    print(f"  Subtle        : {args.n_subtle}")
    print(f"  Medium        : {args.n_medium}")
    print(f"  Obvious       : {args.n_obvious}")
    print(f"  Total         : {total}")
    print(f"  Violations    : {args.min_violations}-{args.max_violations} per illegal plan")
    print(f"  Seed          : {args.seed}")
    print(f"  Output        : {output_path}")
    print("=" * 60)
    print()

    # ── 1. Load plans from ResPlan.pkl ──────────────────────────────
    print("[1/5] Loading and sampling plans from ResPlan.pkl...")
    plans = prepare_benchmark_data(
        pkl_path=args.pkl,
        n=total,
        seed=args.seed,
    )
    print(f"       Loaded {len(plans)} structured plans.")

    # ── 2. Rescale plans BEFORE mutation ────────────────────────────
    # Rescaling converts CAD/pixel units to real metres. The mutator's
    # NBC thresholds (e.g., min_area=9.5 m²) are in metres, so the
    # mutator MUST run on rescaled plans for the unit calculus to be
    # correct. Rescaling-after-mutation (the legacy ordering) caused
    # zombie mutations: mutated values got divided by the area_factor,
    # producing sub-artefact-filter values that were dropped during
    # rescaling, leaving the manifest pointing at non-existent rooms.
    print("[2/5] Rescaling plans (CAD units → real metres)...")
    rescaled_plans = [rescale_plan(p) for p in plans]
    rooms_before = sum(len(p.get("rooms", [])) for p in plans)
    rooms_after = sum(len(p.get("rooms", [])) for p in rescaled_plans)
    print(f"       Rooms: {rooms_before} before → {rooms_after} after "
          f"({rooms_before - rooms_after} artefacts dropped).")

    # ── 3. Create mutated dataset (now in real metres) ──────────────
    print("[3/5] Creating paper-ready dataset with mutations...")
    mixed_dataset = create_paper_dataset(
        rescaled_plans,
        n_legal=args.n_legal,
        n_subtle=args.n_subtle,
        n_medium=args.n_medium,
        n_obvious=args.n_obvious,
        min_violations=args.min_violations,
        max_violations=args.max_violations,
        seed=args.seed,
    )

    n_illegal = sum(1 for d in mixed_dataset if d["is_illegal"])
    n_legal_actual = len(mixed_dataset) - n_illegal
    total_mutations = sum(d["n_violations_injected"] for d in mixed_dataset)
    print(f"       Created {len(mixed_dataset)} plans: "
          f"{n_legal_actual} legal + {n_illegal} illegal "
          f"({total_mutations} total mutations)")

    # ── 3b. Zombie-mutation audit ───────────────────────────────────
    # Every recorded mutation must be observable in the plan data.
    # Refuse to write a dataset that contains ground-truth manifest
    # entries the LLM cannot verify against the plan.
    print("[3b/5] Auditing mutations vs. plan data (zombie check)...")
    zombies = audit_zombies(mixed_dataset)
    if zombies:
        print(f"       FOUND {len(zombies)} ZOMBIE MUTATIONS:")
        for z in zombies[:20]:
            print(f"         pid={z['plan_id']} {z['rule_id']:<14} "
                  f"target={z['target']:<22} "
                  f"mutated={z['mutated_value']!s:<8} "
                  f"observed={z['observed']}")
        raise SystemExit(
            "Refusing to write dataset with zombie mutations. The mutator "
            "produced a manifest entry that does not match the plan data. "
            "Inspect the listed mutations and fix the mutator before retrying."
        )
    print(f"       OK: all {total_mutations} mutations match plan data.")

    # ── 4. Compute ground truth for every plan ──────────────────────
    print("[4/5] Computing ground-truth NBC checks for all plans...")
    ground_truths = []
    for entry in mixed_dataset:
        gt = evaluate_plan(entry["plan"], categories=args.categories)
        ground_truths.append(gt)
    print(f"       Computed ground truth for {len(ground_truths)} plans.")

    # ── 5. Save to JSON ─────────────────────────────────────────────
    print(f"[5/5] Saving dataset to {output_path}...")

    dataset_stats = get_paper_dataset_stats(mixed_dataset)

    dataset_file = {
        "metadata": {
            "description": "NBC Floor Plan Benchmark — Pre-generated dataset",
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": "generate_dataset.py",
            "generator_version": "v2 (rescale-before-mutate, zombie-audited)",
            "seed": args.seed,
            "split": {
                "n_legal": args.n_legal,
                "n_subtle": args.n_subtle,
                "n_medium": args.n_medium,
                "n_obvious": args.n_obvious,
                "total": total,
            },
            "violations_per_plan": {
                "min": args.min_violations,
                "max": args.max_violations,
            },
            "categories": args.categories,
            "statistics": dataset_stats,
            # Output of generate_dataset.py is already in real metres.
            # rescale_dataset.py is a no-op on this output and only useful
            # for legacy datasets produced by older versions.
            "rescaled": True,
            "rescaled_at": datetime.utcnow().isoformat() + "Z",
            "rescaling_method": (
                "Rescaling integrated into generate_dataset.py: each "
                "structured plan is rescaled (carpet/reported area_factor; "
                "lengths divided by sqrt(area_factor); door widths from "
                "max(bbox); rooms < 0.5 m² dropped) BEFORE mutation. "
                "Mutations therefore operate on real-metre values and are "
                "preserved unchanged in the final output. Post-generation "
                "zombie audit verifies every mutation is observable in the "
                "plan data."
            ),
        },
        "plans": [],
    }

    for entry, gt in zip(mixed_dataset, ground_truths):
        dataset_file["plans"].append({
            "plan": entry["plan"],
            "is_illegal": entry["is_illegal"],
            "mutations_applied": entry["mutations_applied"],
            "original_plan_id": entry["original_plan_id"],
            "difficulty": entry.get("difficulty"),
            "n_violations_injected": entry["n_violations_injected"],
            "split": entry.get("split"),
            "ground_truth": {
                "checks": gt,
                "summary": summarise_results(gt),
            },
        })

    with open(output_path, "w") as f:
        json.dump(dataset_file, f, indent=2, default=str)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print()
    print("=" * 60)
    print("  DATASET GENERATED SUCCESSFULLY")
    print("=" * 60)
    print(f"  File     : {output_path}")
    print(f"  Size     : {file_size_mb:.1f} MB")
    print(f"  Plans    : {len(dataset_file['plans'])}")
    print(f"  Legal    : {n_legal_actual}")
    print(f"  Illegal  : {n_illegal} ({total_mutations} mutations)")
    print()
    print("  To run the benchmark with this dataset:")
    print(f"    python run_benchmark.py --dataset \"{output_path}\" --llms llama3")
    print(f"    python run_paper_benchmark.py --dataset \"{output_path}\" --llms gpt4o claude")
    print("=" * 60)


if __name__ == "__main__":
    main()
