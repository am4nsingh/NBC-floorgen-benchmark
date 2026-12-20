#!/usr/bin/env python3
"""
rescale_dataset.py — Fix unit scaling in the pre-generated dataset.

Problems with the current dataset:
  1. Room areas/dimensions are in CAD/pixel units, not real metres.
  2. Door widths in egress use min(bbox) = wall thickness, not opening width.
  3. Some "rooms" are geometry artefacts (tiny polygon slivers).

This script:
  1. Computes a per-plan scale factor from reported_area / total_carpet_area.
  2. Rescales all room areas (÷ area_factor) and lengths (÷ length_factor).
  3. Fixes door widths: real opening = max(bbox) from openings, then scaled.
  4. Filters artefact rooms (< 1 m² after scaling for habitable types).
  5. Recomputes ground truth on the rescaled plans.
  6. Saves a backup of the original and writes the new dataset.
"""

import argparse
import json
import copy
import math
import shutil
import sys
import os
from datetime import datetime, timezone
from pathlib import Path

# Add project root so we can import the rules engine
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nbc_benchmark.nbc_rules.rules import evaluate_plan


def rescale_plan(plan: dict) -> dict:
    """Rescale a single plan from CAD units to real-world metres."""
    plan = copy.deepcopy(plan)

    reported = plan.get("reported_area_sqm", 0)
    carpet = plan.get("total_carpet_area_sqm", 0)

    if reported <= 0 or carpet <= 0:
        return plan  # can't scale — leave as-is

    area_factor = carpet / reported
    length_factor = math.sqrt(area_factor)

    # ── 1. Rescale rooms ────────────────────────────────────────────
    rescaled_rooms = []
    for room in plan.get("rooms", []):
        r = copy.deepcopy(room)
        r["area_sqm"] = round(r["area_sqm"] / area_factor, 2)
        r["width_m"] = round(r["width_m"] / length_factor, 2)
        r["height_m"] = round(r["height_m"] / length_factor, 2)
        r["min_dim_m"] = round(r["min_dim_m"] / length_factor, 2)
        rescaled_rooms.append(r)

    # Filter artefact rooms: tiny slivers that aren't real rooms
    # Keep rooms >= 0.5 m² for habitable types, or any non-habitable
    filtered_rooms = []
    habitable_types = {"living", "bedroom", "kitchen", "bathroom"}
    for r in rescaled_rooms:
        if r["room_type"] in habitable_types and r["area_sqm"] < 0.5:
            continue  # artefact — skip
        filtered_rooms.append(r)

    # Re-index rooms after filtering
    type_counters = {}
    for r in filtered_rooms:
        rt = r["room_type"]
        idx = type_counters.get(rt, 0)
        r["room_index"] = idx
        type_counters[rt] = idx + 1

    plan["rooms"] = filtered_rooms

    # Update room_summary
    plan["room_summary"] = {
        "bedroom_count": sum(1 for r in filtered_rooms if r["room_type"] == "bedroom"),
        "bathroom_count": sum(1 for r in filtered_rooms if r["room_type"] == "bathroom"),
        "kitchen_count": sum(1 for r in filtered_rooms if r["room_type"] == "kitchen"),
        "living_count": sum(1 for r in filtered_rooms if r["room_type"] == "living"),
        "balcony_count": sum(1 for r in filtered_rooms if r["room_type"] == "balcony"),
    }

    # ── 2. Fix door widths from openings ────────────────────────────
    # Door rectangles have one side = wall thickness, the other = opening width.
    # Real opening width = max(width_m, area/width_m) then scale.
    wall_depth = plan.get("wall_depth_m", 0)
    scaled_wall_depth = round(wall_depth / length_factor, 3)

    openings = plan.get("openings", [])
    door_openings = []      # interior doors
    front_door_openings = []  # front doors

    rescaled_openings = []
    for o in openings:
        o = copy.deepcopy(o)
        o_width = o.get("width_m", 0)
        o_area = o.get("area_sqm", 0)

        if o_width > 0 and o_area > 0:
            other_dim = o_area / o_width
            real_opening = max(o_width, other_dim)
            scaled_opening = round(real_opening / length_factor, 2)

            # Rescale the stored values
            o["area_sqm"] = round(o_area / area_factor, 2)
            o["width_m"] = scaled_opening  # now the real opening width
        elif o_width > 0:
            o["width_m"] = round(o_width / length_factor, 2)

        if "length_m" in o:
            o["length_m"] = round(o["length_m"] / length_factor, 2)

        rescaled_openings.append(o)

        if o["type"] == "door":
            door_openings.append(o)
        elif o["type"] == "front_door":
            front_door_openings.append(o)

    plan["openings"] = rescaled_openings

    # ── 3. Rebuild egress with correct door widths ──────────────────
    egress = plan.get("egress", {})

    # Interior door widths — use the real opening width from openings
    egress["door_widths_m"] = [o["width_m"] for o in door_openings]
    egress["door_count"] = len(door_openings)

    # Front door widths
    egress["front_door_widths_m"] = [o["width_m"] for o in front_door_openings]
    egress["front_door_count"] = len(front_door_openings)

    # Rescale staircases
    for stair in egress.get("staircases", []):
        stair["area_sqm"] = round(stair.get("area_sqm", 0) / area_factor, 2)
        stair["width_m"] = round(stair.get("width_m", 0) / length_factor, 2)
        stair["height_m"] = round(stair.get("height_m", 0) / length_factor, 2)
        stair["min_dim_m"] = round(stair.get("min_dim_m", 0) / length_factor, 2)

    plan["egress"] = egress

    # ── 4. Rescale ventilation values (ratios stay same) ────────────
    for v in plan.get("ventilation", []):
        v["room_area_sqm"] = round(v["room_area_sqm"] / area_factor, 2)
        v["window_opening_area_sqm"] = round(
            v["window_opening_area_sqm"] / area_factor, 3
        )
        # Ratio stays the same (area/area cancels), but recalculate for precision
        if v["room_area_sqm"] > 0:
            v["ventilation_ratio"] = round(
                v["window_opening_area_sqm"] / v["room_area_sqm"], 4
            )

    # Filter out ventilation entries for rooms that were removed as artefacts
    remaining_room_keys = {
        (r["room_type"], r["room_index"]) for r in filtered_rooms
    }
    # Note: ventilation room_index refers to OLD indices, but we need to map
    # We'll keep ventilation entries whose room_type still exists
    plan["ventilation"] = [
        v for v in plan.get("ventilation", [])
        if v["room_area_sqm"] >= 0.5  # filter out artefact rooms' ventilation
    ]

    # ── 5. Rescale coverage/FAR absolute values (ratios stay same) ──
    cf = plan.get("coverage_and_far", {})
    cf["building_footprint_sqm"] = round(
        cf.get("building_footprint_sqm", 0) / area_factor, 2
    )
    cf["plot_area_sqm"] = round(
        cf.get("plot_area_sqm", 0) / area_factor, 2
    )
    # Ratios stay the same
    plan["coverage_and_far"] = cf

    # ── 6. Update summary fields ────────────────────────────────────
    plan["total_carpet_area_sqm"] = round(
        sum(r["area_sqm"] for r in filtered_rooms), 2
    )
    plan["wall_depth_m"] = scaled_wall_depth

    return plan


def rescale_mutation(mut: dict, area_factor: float, length_factor: float) -> dict:
    """Rescale the values in a mutation record for reference."""
    mut = copy.deepcopy(mut)
    rule_id = mut.get("rule_id", "")

    # Area-based values
    if rule_id in ("RD-AREA",):
        for key in ("original_value", "mutated_value", "threshold"):
            if mut.get(key) is not None:
                try:
                    mut[key] = round(float(mut[key]) / area_factor, 2)
                except (ValueError, TypeError):
                    pass

    # Length-based values
    elif rule_id in ("RD-WIDTH", "FS-FDWIDTH", "FS-DOORWIDTH", "FS-STAIRWIDTH"):
        for key in ("original_value", "mutated_value", "threshold"):
            if mut.get(key) is not None:
                try:
                    mut[key] = round(float(mut[key]) / length_factor, 2)
                except (ValueError, TypeError):
                    pass

    # Count-based or ratio-based — leave as-is
    # RD-HABITABLE, VL-RATIO, VL-BATH-WINDOW, SF-COVERAGE, SF-FAR

    return mut


def main():
    parser = argparse.ArgumentParser(
        description="Rescale a pre-generated dataset JSON from CAD units to real metres."
    )
    parser.add_argument(
        "--input", "-i", default="datasets/paper_600.json",
        help="Path to the dataset JSON to rescale (in place).",
    )
    parser.add_argument(
        "--output", "-o", default=None,
        help="Optional output path. Defaults to overwriting --input.",
    )
    parser.add_argument(
        "--backup-suffix", default="_original_unscaled",
        help="Suffix used for the one-time backup of the input file.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.input)
    out_path = Path(args.output) if args.output else dataset_path

    if not dataset_path.exists():
        print(f"ERROR: {dataset_path} not found.")
        sys.exit(1)

    # ── Load ────────────────────────────────────────────────────────
    print(f"Loading {dataset_path}...")
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    plans = dataset.get("plans", [])
    print(f"  {len(plans)} plans loaded.")

    # ── Backup ──────────────────────────────────────────────────────
    backup_path = dataset_path.with_name(
        f"{dataset_path.stem}{args.backup_suffix}{dataset_path.suffix}"
    )
    if not backup_path.exists():
        print(f"  Backing up original to {backup_path}...")
        shutil.copy2(dataset_path, backup_path)
    else:
        print(f"  Backup already exists at {backup_path}.")

    # ── Rescale each plan ───────────────────────────────────────────
    print("Rescaling plans...")
    stats = {
        "rooms_removed_as_artefacts": 0,
        "rooms_total_before": 0,
        "rooms_total_after": 0,
    }

    for entry in plans:
        original_plan = entry["plan"]
        reported = original_plan.get("reported_area_sqm", 0)
        carpet = original_plan.get("total_carpet_area_sqm", 0)

        stats["rooms_total_before"] += len(original_plan.get("rooms", []))

        # Rescale the plan
        entry["plan"] = rescale_plan(original_plan)

        stats["rooms_total_after"] += len(entry["plan"].get("rooms", []))

        # Rescale mutation metadata
        if reported > 0 and carpet > 0:
            af = carpet / reported
            lf = math.sqrt(af)
            entry["mutations_applied"] = [
                rescale_mutation(m, af, lf)
                for m in entry.get("mutations_applied", [])
            ]

        # Recompute ground truth on the rescaled plan
        gt_checks = evaluate_plan(entry["plan"])
        entry["ground_truth"] = {"checks": gt_checks}

    stats["rooms_removed_as_artefacts"] = (
        stats["rooms_total_before"] - stats["rooms_total_after"]
    )

    print(f"  Rooms before: {stats['rooms_total_before']}")
    print(f"  Rooms after:  {stats['rooms_total_after']}")
    print(f"  Artefacts removed: {stats['rooms_removed_as_artefacts']}")

    # ── Update metadata ─────────────────────────────────────────────
    metadata = dataset.get("metadata", {})
    metadata["rescaled"] = True
    metadata["rescaled_at"] = datetime.now(timezone.utc).isoformat()
    metadata["rescaling_method"] = (
        "Per-plan factor: area_factor = total_carpet_area / reported_area. "
        "Rooms scaled by area_factor (areas) and sqrt(area_factor) (lengths). "
        "Door widths fixed to use max(bbox) instead of min(bbox). "
        "Artefact rooms (< 0.5 m² after scaling) removed."
    )
    dataset["metadata"] = metadata

    # Recompute statistics
    from nbc_benchmark.data.mutator import get_paper_dataset_stats
    mixed_dataset = [
        {
            "plan": e["plan"],
            "is_illegal": e["is_illegal"],
            "mutations_applied": e.get("mutations_applied", []),
            "original_plan_id": e.get("original_plan_id"),
            "difficulty": e.get("difficulty"),
            "n_violations_injected": e.get("n_violations_injected", 0),
            "split": e.get("split"),
        }
        for e in plans
    ]
    metadata["statistics"] = get_paper_dataset_stats(mixed_dataset)

    # ── Save ────────────────────────────────────────────────────────
    print(f"Saving rescaled dataset to {out_path}...")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2, default=str)

    print(f"\nDone! Dataset rescaled and saved.")
    print(f"Original backed up to: {backup_path}")

    # ── Quick sanity check ──────────────────────────────────────────
    print("\n--- Sanity Check (first 5 plans) ---")
    for entry in plans[:5]:
        p = entry["plan"]
        rooms = p.get("rooms", [])
        egress = p.get("egress", {})
        cf = p.get("coverage_and_far", {})
        print(f"\nPlan {p['plan_id']} (reported={p['reported_area_sqm']} m2):")
        for r in rooms[:4]:
            print(f"  {r['room_type']:>10}: area={r['area_sqm']:>6} m2, min_dim={r['min_dim_m']:>5} m")
        fd = egress.get("front_door_widths_m", [])
        dw = egress.get("door_widths_m", [])[:3]
        print(f"  Front doors: {fd}")
        print(f"  Door widths: {dw}")
        print(f"  Coverage: {cf.get('ground_coverage_ratio')}, FAR: {cf.get('far_proxy_single_floor')}")


if __name__ == "__main__":
    main()
