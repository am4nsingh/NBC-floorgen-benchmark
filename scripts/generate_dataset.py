#!/usr/bin/env python3
"""
generate_dataset.py -- One-time dataset generator.

Generates the paper dataset and saves it to a JSON file.  Subsequent benchmark
runs can load this file with --dataset, skipping all regeneration.

Usage:
    python scripts/generate_dataset.py --pkl path/to/ResPlan.pkl
    python scripts/generate_dataset.py --pkl path/to/ResPlan.pkl \
        --n-legal 500 --n-subtle 200 --n-medium 200 --n-obvious 200
    python scripts/generate_dataset.py --pkl path/to/ResPlan.pkl \
        --output datasets/my_dataset.json
"""

import argparse
import json
import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nbc_benchmark.data.loader import prepare_benchmark_data
from nbc_benchmark.data.mutator import (
    create_paper_dataset,
    get_paper_dataset_stats,
)
from nbc_benchmark.nbc_rules.rules import evaluate_plan, summarise_results
from nbc_benchmark.utils.helpers import setup_logging
from rescale_dataset import rescale_plan


# -----------------------------------------------------------------------
# Mutation-vs-plan zombie audit
# -----------------------------------------------------------------------

_TOL_AREA = 0.02     # m2
_TOL_LEN = 0.02      # m
_TOL_RATIO = 0.001   # ratio


def _audit_mutation_present(plan, mut):
    """Return (present, observed_str) for a single mutation entry."""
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

    if rule == "RD-RATIO":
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
        w = room.get("width_m", 0)
        h = room.get("height_m", 0)
        md = room.get("min_dim_m", 0)
        if md <= 0:
            return (False, "(min_dim_m is zero)")
        max_dim = max(w, h) if (w > 0 and h > 0) else (w or h)
        observed_ratio = round(max_dim / md, 4)
        return (abs(observed_ratio - mutated) <= 0.02, str(observed_ratio))

    if rule == "RD-BALCONY":
        try:
            _, idx_str = target.rsplit("_", 1)
            idx = int(idx_str)
        except (ValueError, AttributeError):
            return (False, "(unparseable target)")
        room = next(
            (r for r in plan.get("rooms", [])
             if r.get("room_type") == "balcony" and r.get("room_index") == idx),
            None,
        )
        if room is None:
            return (False, "(balcony missing)")
        return (abs(room["min_dim_m"] - mutated) <= _TOL_LEN, str(room["min_dim_m"]))

    if rule == "RD-HABITABLE":
        observed = sum(
            1 for r in plan.get("rooms", [])
            if r.get("room_type") in ("living", "bedroom")
        )
        return (observed == mutated, str(observed))

    if rule == "VL-BATH-WINDOW-AREA":
        observed = sum(
            1 for o in plan.get("openings", [])
            if o.get("type") == "window" and (o.get("area_sqm") or 0.0) >= 0.3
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

    return (False, f"(unknown rule {rule})")


def audit_zombies(mixed_dataset):
    """Walk every illegal plan; return zombie mutation list. Empty = clean."""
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


DATASETS_DIR = Path(__file__).resolve().parent.parent / "datasets"


def main():
    parser = argparse.ArgumentParser(
        description="Generate and save the NBC benchmark dataset (one-time)"
    )
    parser.add_argument("--pkl", required=True, help="Path to ResPlan.pkl dataset file")
    parser.add_argument("--output", default=None, help="Output JSON file path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--n-legal", type=int, default=300)
    parser.add_argument("--n-subtle", type=int, default=100)
    parser.add_argument("--n-medium", type=int, default=100)
    parser.add_argument("--n-obvious", type=int, default=100)
    parser.add_argument("--min-violations", type=int, default=1)
    parser.add_argument("--max-violations", type=int, default=3)
    parser.add_argument(
        "--categories", nargs="+",
        default=["room_dimensions", "ventilation_light",
                 "fire_safety_egress", "setbacks_far"],
    )
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    args = parser.parse_args()
    setup_logging(level=args.log_level)

    total = args.n_legal + args.n_subtle + args.n_medium + args.n_obvious

    if args.output:
        output_path = Path(args.output)
    else:
        DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = DATASETS_DIR / f"paper_{total}.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  NBC Benchmark -- Dataset Generator")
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

    print("[1/5] Loading and sampling plans from ResPlan.pkl...")
    plans = prepare_benchmark_data(pkl_path=args.pkl, n=total, seed=args.seed)
    print(f"       Loaded {len(plans)} structured plans.")

    print("[2/5] Rescaling plans (CAD units -> real metres)...")
    rescaled_plans = [rescale_plan(p) for p in plans]
    rooms_before = sum(len(p.get("rooms", [])) for p in plans)
    rooms_after = sum(len(p.get("rooms", [])) for p in rescaled_plans)
    print(f"       Rooms: {rooms_before} before -> {rooms_after} after "
          f"({rooms_before - rooms_after} artefacts dropped).")

    print("[3/5] Creating paper-ready dataset with mutations...")
    mixed_dataset = create_paper_dataset(
        rescaled_plans,
        n_legal=args.n_legal, n_subtle=args.n_subtle,
        n_medium=args.n_medium, n_obvious=args.n_obvious,
        min_violations=args.min_violations, max_violations=args.max_violations,
        seed=args.seed,
    )

    n_illegal = sum(1 for d in mixed_dataset if d["is_illegal"])
    n_legal_actual = len(mixed_dataset) - n_illegal
    total_mutations = sum(d["n_violations_injected"] for d in mixed_dataset)
    print(f"       Created {len(mixed_dataset)} plans: "
          f"{n_legal_actual} legal + {n_illegal} illegal "
          f"({total_mutations} total mutations)")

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
            "Refusing to write dataset with zombie mutations. "
            "Inspect the listed mutations and fix the mutator before retrying."
        )
    print(f"       OK: all {total_mutations} mutations match plan data.")

    print("[4/5] Computing ground-truth NBC checks for all plans...")
    ground_truths = []
    for entry in mixed_dataset:
        gt = evaluate_plan(entry["plan"], categories=args.categories)
        ground_truths.append(gt)
    print(f"       Computed ground truth for {len(ground_truths)} plans.")

    print(f"[5/5] Saving dataset to {output_path}...")
    dataset_stats = get_paper_dataset_stats(mixed_dataset)

    dataset_file = {
        "metadata": {
            "description": "NBC Floor Plan Benchmark -- Pre-generated dataset",
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "generator": "generate_dataset.py",
            "generator_version": "v3 (rescale-before-mutate, zombie-audited, 11-rule)",
            "seed": args.seed,
            "split": {
                "n_legal": args.n_legal, "n_subtle": args.n_subtle,
                "n_medium": args.n_medium, "n_obvious": args.n_obvious,
                "total": total,
            },
            "violations_per_plan": {
                "min": args.min_violations, "max": args.max_violations,
            },
            "categories": args.categories,
            "statistics": dataset_stats,
            "rescaled": True,
            "rescaled_at": datetime.utcnow().isoformat() + "Z",
            "rescaling_method": (
                "Per-plan rescaling integrated into generate_dataset.py. "
                "Mutations operate on real-metre values. "
                "Post-generation zombie audit verifies observability."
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
    print(f"    python run_paper_benchmark.py --dataset \"{output_path}\"")
    print("=" * 60)


if __name__ == "__main__":
    main()
