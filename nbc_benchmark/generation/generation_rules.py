"""
Generation-only NBC 2016 compliance rules — 28-rule engine.

This module extends the frozen 16-rule engine (nbc_rules.rules) with
12 additional rules for the generation pipeline WITHOUT modifying the
shared rules.py that the violation detection pipeline depends on.

Architecture (Method 1 — segregation by composition):
    - Imports the 16 existing rules from rules.py READ-ONLY.
    - Wraps each category check to inject generation-specific overrides:
      • RD-BATHROOM-TYPES: combined bathroom threshold raised to 2.8 m²
      • RD-STORE-AREA / RD-STORE-WIDTH: storage room minimums enforced
      • RD-HEIGHT: ceiling height check for all room types
      • RD-KITCHEN-CUM-DINING: kitchen-cum-dining thresholds
    - Adds entirely new rules for stair geometry, door height, corridor
      width, and kitchen ventilation boost.
    - Provides evaluate_generation_plan() as the entry point (used only
      by generation/validator.py).

The violation detection pipeline (mutator, scorer, pipeline.py,
run_violation_benchmark.py) continues to import from nbc_rules.rules
unchanged.

Field naming: generation prompts use ``depth_m`` for the second
horizontal dimension (formerly ``height_m``). This engine reads
``depth_m`` first, falling back to ``height_m`` for backward
compatibility with existing data.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any, Dict, List, Optional

from nbc_benchmark.nbc_rules.rules import (
    CheckResult,
    NBC_ROOM_MINIMUMS,
    NBC_MIN_VENTILATION_RATIO,
    NBC_MIN_DOOR_WIDTH_M,
    NBC_MIN_FRONT_DOOR_WIDTH_M,
    NBC_MIN_STAIR_WIDTH_M,
    NBC_MIN_STAIR_WIDTH_HIGHRISE_M,
    NBC_MAX_GROUND_COVERAGE,
    NBC_MAX_FAR,
    # Re-use the setbacks/far checker and ventilation checker as-is,
    # then augment with new rules.
    check_setbacks_far,
    summarise_results,
)


# =====================================================================
# Generation-specific constants
# =====================================================================

# Bathroom: combined bath+WC threshold per NBC Cl. 12.4.2
GEN_BATHROOM_COMBINED_MIN_AREA = 2.8   # m²  (rules.py uses 1.8)
GEN_BATHROOM_COMBINED_MIN_WIDTH = 1.2  # m   (same as rules.py)

# Storage: NBC Cl. 12.7.2
GEN_STORE_MIN_AREA = 3.0    # m²
GEN_STORE_MIN_WIDTH = 1.0   # m (practical minimum)

# Ceiling heights: NBC Cl. 12.2.1, 12.3.1, 12.4.1
GEN_CEILING_HEIGHT_HABITABLE = 2.75    # m (living, bedroom, kitchen)
GEN_CEILING_HEIGHT_BATHROOM = 2.2      # m

# Kitchen ventilation boost: Cl. 12.3.3(d) — 25% more than habitable
GEN_KITCHEN_VENTILATION_RATIO = 0.125  # 0.10 × 1.25

# Kitchen-cum-dining: Cl. 12.3.2
GEN_KCD_MIN_AREA = 7.5    # m²
GEN_KCD_MIN_WIDTH = 2.1   # m

# Staircase geometry: Cl. 12.18.1.2, 12.18.1.3, 12.18.2
GEN_STAIR_TREAD_MIN_MM = 250      # mm
GEN_STAIR_RISER_MAX_MM = 190      # mm
GEN_STAIR_RISERS_PER_FLIGHT = 12  # max
GEN_STAIR_HEADROOM_MIN_M = 2.2    # m

# Door height: Part 4, Cl. 4.4.2.4.1(a)
GEN_DOOR_HEIGHT_MIN_M = 2.0  # m

# Corridor width: Cl. 12.19
GEN_CORRIDOR_WIDTH_MIN_M = 1.0  # m


# =====================================================================
# Helper: read depth_m with height_m fallback
# =====================================================================

def _room_depth(room: dict) -> float:
    """Read the second horizontal dimension, preferring depth_m over height_m."""
    return float(room.get("depth_m") or room.get("height_m") or 0.0)


# =====================================================================
# 1. ROOM DIMENSIONS — generation override (original 5 + 5 new = 10)
# =====================================================================

# Generation-specific room minimums: override bathroom and add storage
_GEN_ROOM_MINIMUMS = {
    "living":   {"min_area": 9.5,  "min_width": 2.4, "label": "Habitable room (living)"},
    "bedroom":  {"min_area": 9.5,  "min_width": 2.4, "label": "Habitable room (bedroom)"},
    "kitchen":  {"min_area": 5.0,  "min_width": 1.8, "label": "Kitchen"},
    "bathroom": {"min_area": GEN_BATHROOM_COMBINED_MIN_AREA,
                 "min_width": GEN_BATHROOM_COMBINED_MIN_WIDTH,
                 "label": "Bathroom (combined bath+WC, NBC Cl. 12.4.2)"},
    "storage":  {"min_area": GEN_STORE_MIN_AREA,
                 "min_width": GEN_STORE_MIN_WIDTH,
                 "label": "Store room (NBC Cl. 12.7.2)"},
    "balcony":  {"min_area": 0.0,  "min_width": 0.0, "label": "Balcony"},
    "stair":    {"min_area": 0.0,  "min_width": 0.0, "label": "Staircase"},
    "veranda":  {"min_area": 0.0,  "min_width": 0.0, "label": "Veranda"},
}


def check_room_dimensions_gen(plan: dict) -> List[CheckResult]:
    """
    Generation-pipeline room dimension checks.

    Includes all 5 original rule IDs (RD-AREA, RD-WIDTH, RD-HABITABLE,
    RD-RATIO, RD-BALCONY) plus 3 new:
      - RD-STORE-AREA / RD-STORE-WIDTH (via threshold change)
      - RD-HEIGHT (ceiling height)
      - RD-KITCHEN-CUM-DINING (kitchen subtype)
    """
    results = []
    rooms = plan.get("rooms", [])

    # Group bedrooms for the "second bedroom" relaxation
    bedrooms = [r for r in rooms if r.get("room_type") == "bedroom"]
    bedrooms_sorted = sorted(bedrooms, key=lambda r: r.get("area_sqm", 0), reverse=True)

    for room in rooms:
        rtype = room.get("room_type", "")
        mins = _GEN_ROOM_MINIMUMS.get(rtype)
        if mins is None or mins["min_area"] == 0.0:
            continue

        target = f"{rtype}_{room.get('room_index', 0)}"

        # Bedroom relaxation for 2nd+
        min_area = mins["min_area"]
        min_width = mins["min_width"]
        if rtype == "bedroom" and len(bedrooms_sorted) > 1:
            if room != bedrooms_sorted[0]:
                min_area = 7.5
                min_width = 2.1

        # Kitchen-cum-dining override (RD-KITCHEN-CUM-DINING)
        if rtype == "kitchen" and room.get("room_subtype") == "kitchen_cum_dining":
            min_area = GEN_KCD_MIN_AREA
            min_width = GEN_KCD_MIN_WIDTH

        # RD-AREA
        area = float(room.get("area_sqm", 0))
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-AREA",
            rule_description=f"{mins['label']} minimum area >= {min_area} m2 (NBC 2016 Part 3, Clause 8)",
            target=target,
            value=area,
            threshold=min_area,
            compliant=area >= min_area,
            severity="major",
            details=f"Measured area: {area} m2; required: {min_area} m2",
        ))

        # RD-WIDTH
        min_dim = float(room.get("min_dim_m", 0))
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-WIDTH",
            rule_description=f"{mins['label']} minimum width >= {min_width} m (NBC 2016 Part 3, Clause 8)",
            target=target,
            value=min_dim,
            threshold=min_width,
            compliant=min_dim >= min_width,
            severity="major",
            details=f"Measured min dimension: {min_dim} m; required: {min_width} m",
        ))

    # RD-HABITABLE: at least one habitable room
    habitable_count = sum(1 for r in rooms if r.get("room_type") in ("living", "bedroom"))
    results.append(CheckResult(
        category="room_dimensions",
        rule_id="RD-HABITABLE",
        rule_description="At least one habitable room (living/bedroom) required (NBC 2016)",
        target="plan",
        value=habitable_count,
        threshold=1,
        compliant=habitable_count >= 1,
        severity="critical",
    ))

    # RD-RATIO: aspect ratio <= 2.5
    _RATIO_TYPES = {"living", "bedroom", "kitchen"}
    for room in rooms:
        rtype = room.get("room_type", "")
        if rtype not in _RATIO_TYPES:
            continue
        w = float(room.get("width_m") or 0.0)
        h = _room_depth(room)
        min_d = float(room.get("min_dim_m") or 0.0)
        if min_d <= 0 or (w <= 0 and h <= 0):
            continue
        max_dim = max(w, h) if (w > 0 and h > 0) else (w or h)
        ratio = round(max_dim / min_d, 4)
        target = f"{rtype}_{room.get('room_index', 0)}"
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-RATIO",
            rule_description="Room aspect ratio (max_dim / min_dim) <= 2.5 (design best practice)",
            target=target,
            value=ratio,
            threshold=2.5,
            compliant=ratio <= 2.5,
            severity="minor",
            details=f"width_m={w}, depth_m={h}, min_dim_m={min_d}, ratio={ratio}",
        ))

    # RD-BALCONY: minimum balcony depth >= 0.9 m
    NBC_MIN_BALCONY_DEPTH_M = 0.9
    for room in rooms:
        if room.get("room_type") != "balcony":
            continue
        target = f"balcony_{room.get('room_index', 0)}"
        min_dim = float(room.get("min_dim_m", 0))
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-BALCONY",
            rule_description=f"Balcony minimum depth >= {NBC_MIN_BALCONY_DEPTH_M} m",
            target=target,
            value=min_dim,
            threshold=NBC_MIN_BALCONY_DEPTH_M,
            compliant=min_dim >= NBC_MIN_BALCONY_DEPTH_M,
            severity="minor",
            details=f"Balcony min_dim_m={min_dim}",
        ))

    # ── NEW: RD-HEIGHT — ceiling height check ──────────────────────────
    for room in rooms:
        rtype = room.get("room_type", "")
        ceiling = float(room.get("ceiling_height_m") or 0.0)
        if ceiling <= 0:
            continue  # field not present — skip (backward compat)

        target = f"{rtype}_{room.get('room_index', 0)}"
        if rtype in ("living", "bedroom", "kitchen"):
            threshold = GEN_CEILING_HEIGHT_HABITABLE
        elif rtype == "bathroom":
            threshold = GEN_CEILING_HEIGHT_BATHROOM
        else:
            continue  # no ceiling height rule for balcony/storage/stair

        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-HEIGHT",
            rule_description=f"Minimum ceiling height >= {threshold} m (NBC 2016 Part 3, Cl. 12.2.1/12.4.1)",
            target=target,
            value=ceiling,
            threshold=threshold,
            compliant=ceiling >= threshold,
            severity="major",
            details=f"ceiling_height_m={ceiling}; required >= {threshold}",
        ))

    return results


# =====================================================================
# 2. VENTILATION & LIGHT — generation override (original 3 + 1 new = 4)
# =====================================================================

def check_ventilation_light_gen(plan: dict) -> List[CheckResult]:
    """
    Generation-pipeline ventilation checks.

    Includes original VL-RATIO, VL-BATH-WINDOW, VL-BATH-WINDOW-AREA
    plus new VL-KITCHEN-BOOST.
    """
    results = []
    ventilation = plan.get("ventilation", [])

    for v in ventilation:
        target = f"{v['room_type']}_{v['room_index']}"
        ratio = v.get("ventilation_ratio", 0)
        rtype = v.get("room_type", "")

        # Standard VL-RATIO (same as rules.py)
        results.append(CheckResult(
            category="ventilation_light",
            rule_id="VL-RATIO",
            rule_description=(
                "Window opening area >= 1/10 of floor area for habitable rooms & kitchens "
                "(NBC 2016 Part 3, Clause 9)"
            ),
            target=target,
            value=round(ratio, 4),
            threshold=NBC_MIN_VENTILATION_RATIO,
            compliant=ratio >= NBC_MIN_VENTILATION_RATIO,
            severity="major",
            details=(
                f"Window opening area: {v.get('window_opening_area_sqm', 0)} m2, "
                f"room area: {v.get('room_area_sqm', 0)} m2, ratio: {ratio:.4f}"
            ),
        ))

        # NEW: VL-KITCHEN-BOOST — kitchen needs 25% more ventilation
        if rtype == "kitchen":
            results.append(CheckResult(
                category="ventilation_light",
                rule_id="VL-KITCHEN-BOOST",
                rule_description=(
                    f"Kitchen ventilation >= {GEN_KITCHEN_VENTILATION_RATIO} "
                    f"(25% above habitable minimum, NBC Cl. 12.3.3(d))"
                ),
                target=target,
                value=round(ratio, 4),
                threshold=GEN_KITCHEN_VENTILATION_RATIO,
                compliant=ratio >= GEN_KITCHEN_VENTILATION_RATIO,
                severity="major",
                details=(
                    f"Kitchen ventilation ratio: {ratio:.4f}; "
                    f"required >= {GEN_KITCHEN_VENTILATION_RATIO}"
                ),
            ))

    # Bathroom window checks (same as rules.py)
    rooms = plan.get("rooms", [])
    openings = plan.get("openings", [])
    bathroom_rooms = [r for r in rooms if r.get("room_type") == "bathroom"]
    window_count = sum(1 for o in openings if o.get("type") == "window")

    if bathroom_rooms:
        results.append(CheckResult(
            category="ventilation_light",
            rule_id="VL-BATH-WINDOW",
            rule_description=(
                "Bathrooms must have window opening >= 0.3 m2 or mechanical exhaust "
                "(NBC 2016 Part 3, Cl. 12.4.3(f)). Engine: 1 window per bathroom."
            ),
            target="bathrooms",
            value=window_count,
            threshold=len(bathroom_rooms),
            compliant=window_count >= len(bathroom_rooms),
            severity="minor",
            details=f"{len(bathroom_rooms)} bathrooms, {window_count} windows in plan",
        ))

        qualifying_windows = sum(
            1 for o in openings
            if o.get("type") == "window" and float(o.get("area_sqm") or 0.0) >= 0.3
        )
        results.append(CheckResult(
            category="ventilation_light",
            rule_id="VL-BATH-WINDOW-AREA",
            rule_description="Windows with area >= 0.3 m2 must be >= bathroom count (NBC Cl. 12.4.3(f))",
            target="bathrooms",
            value=qualifying_windows,
            threshold=len(bathroom_rooms),
            compliant=qualifying_windows >= len(bathroom_rooms),
            severity="major",
            details=(
                f"{len(bathroom_rooms)} bathrooms; "
                f"{qualifying_windows} qualifying window(s) (>= 0.3 m2) "
                f"of {window_count} total"
            ),
        ))

    return results


# =====================================================================
# 3. FIRE SAFETY & EGRESS — generation override (original 5 + 5 new = 10)
# =====================================================================

def check_fire_safety_egress_gen(plan: dict) -> List[CheckResult]:
    """
    Generation-pipeline fire safety checks.

    Includes original FS-FRONTDOOR, FS-FDWIDTH, FS-DOORWIDTH,
    FS-STAIRWIDTH, FS-STAIRWIDTH-HIGHRISE plus new:
      - FS-STAIR-TREAD, FS-STAIR-RISER, FS-STAIR-RISERS-FLIGHT,
        FS-STAIR-HEADROOM, FS-DOOR-HEIGHT, FS-CORRIDOR-WIDTH
    """
    results = []
    egress = plan.get("egress", {})

    # ── Original rules (identical to rules.py) ────────────────────────

    fd_count = egress.get("front_door_count", 0)
    results.append(CheckResult(
        category="fire_safety_egress",
        rule_id="FS-FRONTDOOR",
        rule_description="At least one main exit/front door required (NBC 2016 Part 4)",
        target="front_door",
        value=fd_count,
        threshold=1,
        compliant=fd_count >= 1,
        severity="critical",
    ))

    for i, w in enumerate(egress.get("front_door_widths_m", [])):
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-FDWIDTH",
            rule_description=f"Front door width >= {NBC_MIN_FRONT_DOOR_WIDTH_M} m (NBC Cl. 4.4.2.4.1(b))",
            target=f"front_door_{i}",
            value=w,
            threshold=NBC_MIN_FRONT_DOOR_WIDTH_M,
            compliant=w >= NBC_MIN_FRONT_DOOR_WIDTH_M,
            severity="major",
        ))

    for i, w in enumerate(egress.get("door_widths_m", [])):
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-DOORWIDTH",
            rule_description=f"Interior door width >= {NBC_MIN_DOOR_WIDTH_M} m (design standard)",
            target=f"door_{i}",
            value=w,
            threshold=NBC_MIN_DOOR_WIDTH_M,
            compliant=w >= NBC_MIN_DOOR_WIDTH_M,
            severity="minor",
        ))

    for stair in egress.get("staircases", []):
        stair_idx = stair.get("index", 0)
        stair_width = float(stair.get("min_dim_m") or 0.0)

        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-STAIRWIDTH",
            rule_description=f"Staircase width >= {NBC_MIN_STAIR_WIDTH_M} m (NBC Cl. 12.18.1.1)",
            target=f"stair_{stair_idx}",
            value=stair_width,
            threshold=NBC_MIN_STAIR_WIDTH_M,
            compliant=stair_width >= NBC_MIN_STAIR_WIDTH_M,
            severity="major",
        ))

    # FS-STAIRWIDTH-HIGHRISE (conditional)
    stair_count = egress.get("staircase_count", 0)
    if stair_count > 0:
        rooms = plan.get("rooms", [])
        cf = plan.get("coverage_and_far", {})
        plot_area = float(cf.get("plot_area_sqm") or 0.0)
        sum_room_area = sum(float(r.get("area_sqm") or 0.0) for r in rooms)
        implied_far = sum_room_area / plot_area if plot_area > 0 else 0.0
        if implied_far > 1.0:
            for stair in egress.get("staircases", []):
                stair_idx = stair.get("index", 0)
                stair_width = float(stair.get("min_dim_m") or 0.0)
                results.append(CheckResult(
                    category="fire_safety_egress",
                    rule_id="FS-STAIRWIDTH-HIGHRISE",
                    rule_description=(
                        f"Staircase width >= {NBC_MIN_STAIR_WIDTH_HIGHRISE_M} m "
                        "for multi-story (implied FAR > 1.0) (NBC Part 4)"
                    ),
                    target=f"stair_{stair_idx}",
                    value=stair_width,
                    threshold=NBC_MIN_STAIR_WIDTH_HIGHRISE_M,
                    compliant=stair_width >= NBC_MIN_STAIR_WIDTH_HIGHRISE_M,
                    severity="major",
                    details=f"Implied FAR: {implied_far:.3f}",
                ))

    # ── NEW: Staircase geometry rules ──────────────────────────────────

    for stair in egress.get("staircases", []):
        stair_idx = stair.get("index", 0)

        # FS-STAIR-TREAD
        tread = stair.get("tread_depth_mm")
        if tread is not None:
            tread = float(tread)
            results.append(CheckResult(
                category="fire_safety_egress",
                rule_id="FS-STAIR-TREAD",
                rule_description=f"Stair tread depth >= {GEN_STAIR_TREAD_MIN_MM} mm (NBC Cl. 12.18.1.2)",
                target=f"stair_{stair_idx}",
                value=tread,
                threshold=GEN_STAIR_TREAD_MIN_MM,
                compliant=tread >= GEN_STAIR_TREAD_MIN_MM,
                severity="major",
                details=f"tread_depth_mm={tread}",
            ))

        # FS-STAIR-RISER
        riser = stair.get("riser_height_mm")
        if riser is not None:
            riser = float(riser)
            results.append(CheckResult(
                category="fire_safety_egress",
                rule_id="FS-STAIR-RISER",
                rule_description=f"Stair riser height <= {GEN_STAIR_RISER_MAX_MM} mm (NBC Cl. 12.18.1.3)",
                target=f"stair_{stair_idx}",
                value=riser,
                threshold=GEN_STAIR_RISER_MAX_MM,
                compliant=riser <= GEN_STAIR_RISER_MAX_MM,
                severity="major",
                details=f"riser_height_mm={riser}",
            ))

        # FS-STAIR-RISERS-FLIGHT
        risers_flight = stair.get("risers_per_flight")
        if risers_flight is not None:
            risers_flight = int(risers_flight)
            results.append(CheckResult(
                category="fire_safety_egress",
                rule_id="FS-STAIR-RISERS-FLIGHT",
                rule_description=f"Max {GEN_STAIR_RISERS_PER_FLIGHT} risers per flight (NBC Cl. 12.18.1.3)",
                target=f"stair_{stair_idx}",
                value=risers_flight,
                threshold=GEN_STAIR_RISERS_PER_FLIGHT,
                compliant=risers_flight <= GEN_STAIR_RISERS_PER_FLIGHT,
                severity="minor",
                details=f"risers_per_flight={risers_flight}",
            ))

        # FS-STAIR-HEADROOM
        headroom = stair.get("headroom_m")
        if headroom is not None:
            headroom = float(headroom)
            results.append(CheckResult(
                category="fire_safety_egress",
                rule_id="FS-STAIR-HEADROOM",
                rule_description=f"Staircase headroom >= {GEN_STAIR_HEADROOM_MIN_M} m (NBC Cl. 12.18.2)",
                target=f"stair_{stair_idx}",
                value=headroom,
                threshold=GEN_STAIR_HEADROOM_MIN_M,
                compliant=headroom >= GEN_STAIR_HEADROOM_MIN_M,
                severity="major",
                details=f"headroom_m={headroom}",
            ))

    # ── NEW: FS-DOOR-HEIGHT ────────────────────────────────────────────

    for i, h in enumerate(egress.get("front_door_heights_m", [])):
        h = float(h)
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-DOOR-HEIGHT",
            rule_description=f"Exit door height >= {GEN_DOOR_HEIGHT_MIN_M} m (NBC Cl. 4.4.2.4.1(a))",
            target=f"front_door_{i}",
            value=h,
            threshold=GEN_DOOR_HEIGHT_MIN_M,
            compliant=h >= GEN_DOOR_HEIGHT_MIN_M,
            severity="major",
            details=f"door height={h} m",
        ))

    # Also check door heights in openings[] if present
    openings = plan.get("openings", [])
    for idx, o in enumerate(openings):
        if o.get("type") not in ("door", "front_door"):
            continue
        h = o.get("height_m")
        if h is None:
            continue
        h = float(h)
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-DOOR-HEIGHT",
            rule_description=f"Door height >= {GEN_DOOR_HEIGHT_MIN_M} m (NBC Cl. 4.4.2.4.1(a))",
            target=f"opening_door_{idx}",
            value=h,
            threshold=GEN_DOOR_HEIGHT_MIN_M,
            compliant=h >= GEN_DOOR_HEIGHT_MIN_M,
            severity="major",
            details=f"door height={h} m",
        ))

    # ── NEW: FS-CORRIDOR-WIDTH ─────────────────────────────────────────

    # Corridors can appear as rooms with room_type="corridor" or in a
    # dedicated corridors[] list.
    rooms_all = plan.get("rooms", [])
    for room in rooms_all:
        if room.get("room_type") != "corridor":
            continue
        w = float(room.get("min_dim_m") or room.get("width_m") or 0.0)
        target = f"corridor_{room.get('room_index', 0)}"
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-CORRIDOR-WIDTH",
            rule_description=f"Corridor width >= {GEN_CORRIDOR_WIDTH_MIN_M} m (NBC Cl. 12.19)",
            target=target,
            value=w,
            threshold=GEN_CORRIDOR_WIDTH_MIN_M,
            compliant=w >= GEN_CORRIDOR_WIDTH_MIN_M,
            severity="major",
            details=f"corridor width={w} m",
        ))

    for idx, corr in enumerate(plan.get("corridors", [])):
        w = float(corr.get("width_m") or 0.0)
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-CORRIDOR-WIDTH",
            rule_description=f"Corridor width >= {GEN_CORRIDOR_WIDTH_MIN_M} m (NBC Cl. 12.19)",
            target=f"corridor_{idx}",
            value=w,
            threshold=GEN_CORRIDOR_WIDTH_MIN_M,
            compliant=w >= GEN_CORRIDOR_WIDTH_MIN_M,
            severity="major",
            details=f"corridor width={w} m",
        ))

    return results


# =====================================================================
# 4. SETBACKS & FAR — reuse rules.py directly (no changes)
# =====================================================================
# check_setbacks_far is imported from rules.py and used as-is.


# =====================================================================
# Master evaluator — generation pipeline
# =====================================================================

GEN_ALL_CHECKS = {
    "room_dimensions":     check_room_dimensions_gen,
    "ventilation_light":   check_ventilation_light_gen,
    "fire_safety_egress":  check_fire_safety_egress_gen,
    "setbacks_far":        check_setbacks_far,  # reused from rules.py
}


def evaluate_generation_plan(
    plan: dict,
    categories: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Run all (or selected) NBC compliance checks on a generated plan.

    This is the generation-pipeline equivalent of rules.evaluate_plan().
    It runs 28 rules (16 original + 12 new) but ONLY affects the
    generation pipeline — the violation detection pipeline is untouched.
    """
    if categories is None:
        categories = list(GEN_ALL_CHECKS.keys())

    results = []
    for cat in categories:
        fn = GEN_ALL_CHECKS.get(cat)
        if fn is None:
            continue
        checks = fn(plan)
        for r in checks:
            if isinstance(r, CheckResult):
                results.append(r.to_dict())
            else:
                results.append(r)

    return results


# Re-export summarise_results unchanged (it's a pure aggregator)
# so validator.py can import both from this module.
__all__ = [
    "evaluate_generation_plan",
    "summarise_results",
    "GEN_ALL_CHECKS",
]
