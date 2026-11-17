"""
NBC 2016 Compliance Rules Engine
=================================
Deterministic ground-truth evaluator for residential floor plans
against India's National Building Code (NBC 2016).

Each rule function takes a structured plan dict (from data.loader)
and returns a list of CheckResult dicts.

References:
    - NBC 2016 Part 3 (Development Control Rules and General Building Requirements)
    - NBC 2016 Part 4 (Fire and Life Safety)
    - BIS SP 7:2016
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional


@dataclass
class CheckResult:
    """Result of a single NBC compliance check."""
    category: str          # "room_dimensions" | "ventilation_light" | ...
    rule_id: str           # unique rule identifier
    rule_description: str  # human-readable NBC requirement
    target: str            # what was checked (e.g. "bedroom_0")
    value: Any             # measured value
    threshold: Any         # NBC required value
    compliant: bool        # True if the plan passes this check
    severity: str = "major"  # "critical" | "major" | "minor"
    details: str = ""      # extra context

    def to_dict(self) -> dict:
        return asdict(self)


# =====================================================================
# 1. ROOM DIMENSIONS (NBC 2016, Part 3, Clause 8)
# =====================================================================

# NBC minimum areas (sq m) and minimum widths (m) for residential
NBC_ROOM_MINIMUMS = {
    "living":   {"min_area": 9.5,  "min_width": 2.4, "label": "Habitable room (living)"},
    "bedroom":  {"min_area": 9.5,  "min_width": 2.4, "label": "Habitable room (bedroom)"},
    "kitchen":  {"min_area": 5.0,  "min_width": 1.8, "label": "Kitchen"},
    "bathroom": {"min_area": 1.8,  "min_width": 1.2, "label": "Bathroom (bath-only)"},
    "balcony":  {"min_area": 0.0,  "min_width": 0.0, "label": "Balcony"},
    "storage":  {"min_area": 0.0,  "min_width": 0.0, "label": "Storage"},
    "stair":    {"min_area": 0.0,  "min_width": 0.0, "label": "Staircase"},
    "veranda":  {"min_area": 0.0,  "min_width": 0.0, "label": "Veranda"},
}

# NOTE: NBC_MIN_HEIGHT_M (2.75 m, NBC ceiling-height minimum) was removed
# 2026-07-05: it was defined but never used — ResPlan carries no height data,
# so no height rule exists in the engine and none is claimed in the papers.


def check_room_dimensions(plan: dict) -> List[CheckResult]:
    """
    Check every room against NBC minimum area and width requirements.

    NBC 2016 Part 3:
      - Single habitable room: >= 9.5 m2, min width 2.4 m
      - Second habitable room: >= 7.5 m2, min width 2.1 m
      - Kitchen (separate dining): >= 5.0 m2, min width 1.8 m
      - Kitchen-cum-dining: >= 7.5 m2, min width 2.1 m
      - Bathroom (bath-only): >= 1.8 m2, min width 1.2 m
        (NBC 2016 Part 3 Cl. 12.4.2 specifies 2.8 m2 for combined
         bath+WC and 1.8 m2 for bath-only. Since the ResPlan schema
         does not encode WC fixtures, we conservatively apply the
         bath-only threshold. Patched 2026-04-25 to align with
         NBC 2016 Part 3 Cl. 8.2.1.)
    """
    results = []
    rooms = plan.get("rooms", [])

    # Group rooms by type for the "second bedroom" relaxation
    bedrooms = [r for r in rooms if r["room_type"] == "bedroom"]
    bedrooms_sorted = sorted(bedrooms, key=lambda r: r["area_sqm"], reverse=True)

    for room in rooms:
        rtype = room["room_type"]
        mins = NBC_ROOM_MINIMUMS.get(rtype)
        if mins is None or mins["min_area"] == 0.0:
            continue

        target = f"{rtype}_{room['room_index']}"

        # Relax threshold for 2nd+ bedroom
        min_area = mins["min_area"]
        min_width = mins["min_width"]
        if rtype == "bedroom" and len(bedrooms_sorted) > 1:
            if room != bedrooms_sorted[0]:
                min_area = 7.5
                min_width = 2.1

        # Area check
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-AREA",
            rule_description=f"{mins['label']} minimum area >= {min_area} m2 (NBC 2016 Part 3, Clause 8)",
            target=target,
            value=room["area_sqm"],
            threshold=min_area,
            compliant=room["area_sqm"] >= min_area,
            severity="major",
            details=f"Measured area: {room['area_sqm']} m2; required: {min_area} m2",
        ))

        # Minimum width check
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-WIDTH",
            rule_description=f"{mins['label']} minimum width >= {min_width} m (NBC 2016 Part 3, Clause 8)",
            target=target,
            value=room["min_dim_m"],
            threshold=min_width,
            compliant=room["min_dim_m"] >= min_width,
            severity="major",
            details=f"Measured min dimension: {room['min_dim_m']} m; required: {min_width} m",
        ))

    # At least one habitable room required
    habitable_count = sum(1 for r in rooms if r["room_type"] in ("living", "bedroom"))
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

    # RD-RATIO: aspect ratio <= 2.5 for habitable rooms and kitchen
    _RATIO_TYPES = {"living", "bedroom", "kitchen"}
    for room in rooms:
        rtype = room["room_type"]
        if rtype not in _RATIO_TYPES:
            continue
        w = room.get("width_m") or 0.0
        h = room.get("height_m") or 0.0
        min_d = room.get("min_dim_m") or 0.0
        if min_d <= 0 or (w <= 0 and h <= 0):
            continue
        max_dim = max(w, h) if (w > 0 and h > 0) else (w or h)
        ratio = round(max_dim / min_d, 4)
        target = f"{rtype}_{room['room_index']}"
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-RATIO",
            rule_description="Room aspect ratio (max_dim / min_dim) <= 2.5 (design best practice for usable room proportions; no explicit NBC clause)",
            target=target,
            value=ratio,
            threshold=2.5,
            compliant=ratio <= 2.5,
            severity="minor",
            details=f"width_m={w}, height_m={h}, min_dim_m={min_d}, ratio={ratio}",
        ))

    # RD-BALCONY: minimum balcony depth >= 0.9 m
    NBC_MIN_BALCONY_DEPTH_M = 0.9
    for room in rooms:
        if room["room_type"] != "balcony":
            continue
        target = f"balcony_{room['room_index']}"
        results.append(CheckResult(
            category="room_dimensions",
            rule_id="RD-BALCONY",
            rule_description=f"Balcony minimum depth >= {NBC_MIN_BALCONY_DEPTH_M} m (usability heuristic; NBC Cl. 8.4.1(d) sets max projection 1.2 m, no min depth)",
            target=target,
            value=room["min_dim_m"],
            threshold=NBC_MIN_BALCONY_DEPTH_M,
            compliant=room["min_dim_m"] >= NBC_MIN_BALCONY_DEPTH_M,
            severity="minor",
            details=f"Balcony min_dim_m={room['min_dim_m']}",
        ))

    # NOTE: RD-ROOM-COUNT removed 2026-05-02. The rule required
    # plan["room_requirements"] but no code path supplies that field --
    # the dataset loader (data/loader.py) doesn't add it, and the
    # generation validator (generation/validator.py) doesn't inject the
    # spec into the plan before evaluation. Result: the rule never fired
    # for any input, so it could not be honestly scored against an LLM.
    # If room-count enforcement is added back, the spec must be bundled
    # into the plan dict before evaluate_plan() is called, and the rule
    # must be added to the prompts in nbc_benchmark.prompts.templates.

    return results


# =====================================================================
# 2. VENTILATION & LIGHT (NBC 2016, Part 3, Clause 9)
# =====================================================================

NBC_MIN_VENTILATION_RATIO = 0.10  # 1/10 of floor area


def check_ventilation_light(plan: dict) -> List[CheckResult]:
    """
    Check natural ventilation requirements:
      - Every habitable room and kitchen must have window openings
        with aggregate area >= 1/10 of floor area  (VL-RATIO).
      - Each bathroom must be matched by at least one window
        of area >= 0.3 m2  (VL-BATH-WINDOW-AREA).

    NOTE on the 0.3 m^2 threshold: NBC 2016 Part 3, Cl. 12.4.3(f)
    specifies bathroom windows shall have area >= 0.3 m^2. The
    pipeline threshold of 0.3 m^2 is the correct NBC value (an
    earlier comment erroneously cited Cl. 9.4.4 and 0.37 m^2 --
    that was incorrect; corrected 2026-05-21).
    """
    results = []
    ventilation = plan.get("ventilation", [])

    for v in ventilation:
        target = f"{v['room_type']}_{v['room_index']}"
        ratio = v["ventilation_ratio"]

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
                f"Window opening area: {v['window_opening_area_sqm']} m2, "
                f"room area: {v['room_area_sqm']} m2, ratio: {ratio:.4f}"
            ),
        ))

    rooms = plan.get("rooms", [])
    openings = plan.get("openings", [])
    bathroom_rooms = [r for r in rooms if r["room_type"] == "bathroom"]

    total_window_area = sum(
        o.get("area_sqm", 0.0) for o in openings if o["type"] == "window"
    )
    window_count = sum(1 for o in openings if o["type"] == "window")

    if bathroom_rooms:
        results.append(CheckResult(
            category="ventilation_light",
            rule_id="VL-BATH-WINDOW",
            rule_description="Bathrooms must have window opening >= 0.3 m2 (100% openable) or mechanical exhaust (NBC 2016 Part 3, Cl. 12.4.3(f)). Engine encodes a count heuristic: 1 window per bathroom.",
            target="bathrooms",
            value=window_count,
            threshold=len(bathroom_rooms),
            compliant=window_count >= len(bathroom_rooms),
            severity="minor",
            details=f"{len(bathroom_rooms)} bathrooms, {window_count} windows detected in plan",
        ))

        # VL-BATH-WINDOW-AREA: qualifying windows (area >= 0.3 m2) >= bathroom count
        qualifying_windows = sum(
            1 for o in openings
            if o.get("type") == "window" and (o.get("area_sqm") or 0.0) >= 0.3
        )
        results.append(CheckResult(
            category="ventilation_light",
            rule_id="VL-BATH-WINDOW-AREA",
            rule_description="Windows with area >= 0.3 m2 must be >= bathroom count (NBC 2016 Part 3, Cl. 12.4.3(f))",
            target="bathrooms",
            value=qualifying_windows,
            threshold=len(bathroom_rooms),
            compliant=qualifying_windows >= len(bathroom_rooms),
            severity="major",
            details=(
                f"{len(bathroom_rooms)} bathrooms; "
                f"{qualifying_windows} qualifying window(s) (area >= 0.3 m2) "
                f"of {window_count} total windows"
            ),
        ))

    return results


# =====================================================================
# 3. FIRE SAFETY & EGRESS (NBC 2016, Part 4)
# =====================================================================

NBC_MIN_DOOR_WIDTH_M = 0.9           # Interior (non-exit) doors -- design standard, no specific NBC clause
NBC_MIN_FRONT_DOOR_WIDTH_M = 1.0     # NBC 2016 Part 4, Cl. 4.4.2.4.1(b): exit doorway >= 1000 mm
NBC_MIN_STAIR_WIDTH_M = 1.0          # NBC 2016 Part 3, Cl. 12.18.1.1 / Part 4, Cl. 4.4.2.4.3: residential staircase >= 1.0 m
NBC_MIN_STAIR_WIDTH_HIGHRISE_M = 1.25


def check_fire_safety_egress(plan: dict) -> List[CheckResult]:
    """
    Check fire safety and means of egress:
      - Front door / main exit presence and width (>= 1.0 m per NBC Cl. 4.4.2.4.1)
      - Interior door widths (>= 0.9 m design standard)
      - Staircase width (>= 1.0 m residential per Cl. 12.18.1.1, >= 1.25 m high-rise)
      - At least one means of egress
    """
    results = []
    egress = plan.get("egress", {})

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
            rule_description=f"Front door width >= {NBC_MIN_FRONT_DOOR_WIDTH_M} m (NBC 2016 Part 4, Cl. 4.4.2.4.1(b))",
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
            rule_description=f"Interior door width >= {NBC_MIN_DOOR_WIDTH_M} m (design standard; NBC exit-door minimum is 1.0 m per Cl. 4.4.2.4.1)",
            target=f"door_{i}",
            value=w,
            threshold=NBC_MIN_DOOR_WIDTH_M,
            compliant=w >= NBC_MIN_DOOR_WIDTH_M,
            severity="minor",
        ))

    for stair in egress.get("staircases", []):
        results.append(CheckResult(
            category="fire_safety_egress",
            rule_id="FS-STAIRWIDTH",
            rule_description=f"Staircase width >= {NBC_MIN_STAIR_WIDTH_M} m (NBC 2016 Part 3, Cl. 12.18.1.1 / Part 4, Cl. 4.4.2.4.3)",
            target=f"stair_{stair['index']}",
            value=stair["min_dim_m"],
            threshold=NBC_MIN_STAIR_WIDTH_M,
            compliant=stair["min_dim_m"] >= NBC_MIN_STAIR_WIDTH_M,
            severity="major",
        ))

    # FS-STAIRWIDTH-HIGHRISE: 1.25 m threshold when implied FAR > 1.0 (multi-story)
    # KNOWN DISCREPANCY (documented 2026-07-05, behaviour unchanged to preserve
    # the scoring provenance of the published runs): the engine derives the
    # trigger from implied_far = sum(room areas)/plot_area below, while the
    # evaluation prompts (templates.py) instruct models to trigger on
    # coverage_far.far > 1.0 (the mutable far proxy). On SF-FAR-mutated plans
    # a model following the prompt flags HIGHRISE where the engine does not;
    # such flags count toward false positives. Align both predicates before
    # any future re-run.
    stair_count_hs = egress.get("staircase_count", 0)
    if stair_count_hs > 0:
        rooms_hs = plan.get("rooms", [])
        cf_hs = plan.get("coverage_and_far", {})
        plot_area_hs = float(cf_hs.get("plot_area_sqm") or 0.0)
        sum_room_area = sum(float(r.get("area_sqm") or 0.0) for r in rooms_hs)
        implied_far = sum_room_area / plot_area_hs if plot_area_hs > 0 else 0.0
        if implied_far > 1.0:
            for stair in egress.get("staircases", []):
                results.append(CheckResult(
                    category="fire_safety_egress",
                    rule_id="FS-STAIRWIDTH-HIGHRISE",
                    rule_description=(
                        f"Staircase width >= {NBC_MIN_STAIR_WIDTH_HIGHRISE_M} m "
                        "for multi-story buildings (implied FAR > 1.0) "
                        "(NBC 2016 Part 4)"
                    ),
                    target=f"stair_{stair['index']}",
                    value=stair["min_dim_m"],
                    threshold=NBC_MIN_STAIR_WIDTH_HIGHRISE_M,
                    compliant=stair["min_dim_m"] >= NBC_MIN_STAIR_WIDTH_HIGHRISE_M,
                    severity="major",
                    details=f"Implied FAR: {implied_far:.3f}; stair min_dim_m: {stair['min_dim_m']} m",
                ))

    return results


# =====================================================================
# 4. SETBACKS & FAR (NBC 2016, Part 3, Development Control)
# =====================================================================

NBC_MAX_GROUND_COVERAGE = 0.75
NBC_MAX_FAR = 2.5
NBC_MIN_OPEN_SKY_SETBACK = 0.30


def check_setbacks_far(plan: dict) -> List[CheckResult]:
    """
    Check floor area ratio and ground coverage:
      - Ground coverage <= 75% (typical for residential plots)
      - FAR within permissible limits
      - Plot area should be reported
    """
    results = []
    cf = plan.get("coverage_and_far", {})

    coverage = cf.get("ground_coverage_ratio")
    far = cf.get("far_proxy_single_floor")
    plot_area = cf.get("plot_area_sqm", 0.0)
    footprint = cf.get("building_footprint_sqm", 0.0)

    if coverage is not None:
        results.append(CheckResult(
            category="setbacks_far",
            rule_id="SF-COVERAGE",
            rule_description=f"Ground coverage <= {NBC_MAX_GROUND_COVERAGE*100:.0f}% (NBC 2016 Part 3)",
            target="plan",
            value=round(coverage, 4),
            threshold=NBC_MAX_GROUND_COVERAGE,
            compliant=coverage <= NBC_MAX_GROUND_COVERAGE,
            severity="major",
            details=f"Footprint: {footprint} m2, plot: {plot_area} m2, coverage: {coverage:.2%}",
        ))
    else:
        results.append(CheckResult(
            category="setbacks_far",
            rule_id="SF-COVERAGE",
            rule_description="Ground coverage check (requires plot boundary data)",
            target="plan",
            value=None,
            threshold=NBC_MAX_GROUND_COVERAGE,
            compliant=True,
            severity="minor",
            details="Plot boundary (land polygon) not available; coverage cannot be computed",
        ))

    if far is not None:
        results.append(CheckResult(
            category="setbacks_far",
            rule_id="SF-FAR",
            rule_description=f"Floor Area Ratio <= {NBC_MAX_FAR} (NBC 2016 Part 3, typical residential)",
            target="plan",
            value=round(far, 4),
            threshold=NBC_MAX_FAR,
            compliant=far <= NBC_MAX_FAR,
            severity="major",
            details=f"FAR (single floor proxy): {far:.4f}",
        ))

    # SF-FOOTPRINT-CONSISTENCY: footprint >= 90% of enclosed room areas
    _ENCLOSED_TYPES = {"living", "bedroom", "kitchen", "bathroom", "storage"}
    rooms_fc = plan.get("rooms", [])
    sum_enclosed = sum(
        float(r.get("area_sqm") or 0.0)
        for r in rooms_fc
        if r.get("room_type") in _ENCLOSED_TYPES
    )
    footprint_val = float(cf.get("building_footprint_sqm") or 0.0)
    if sum_enclosed > 0:
        threshold_fc = round(sum_enclosed * 0.9, 2)
        results.append(CheckResult(
            category="setbacks_far",
            rule_id="SF-FOOTPRINT-CONSISTENCY",
            rule_description="Building footprint >= 90% of enclosed room areas (physical consistency)",
            target="plan",
            value=round(footprint_val, 2),
            threshold=threshold_fc,
            compliant=footprint_val >= threshold_fc,
            severity="major",
            details=(
                f"Footprint: {footprint_val} m2; "
                f"enclosed rooms sum: {sum_enclosed:.2f} m2; "
                f"90% threshold: {threshold_fc} m2"
            ),
        ))

    return results


# =====================================================================
# Master evaluator
# =====================================================================

ALL_CHECKS = {
    "room_dimensions":     check_room_dimensions,
    "ventilation_light":   check_ventilation_light,
    "fire_safety_egress":  check_fire_safety_egress,
    "setbacks_far":        check_setbacks_far,
}


def evaluate_plan(
    plan: dict,
    categories: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Run all (or selected) NBC compliance checks on a structured plan.
    Returns a list of check-result dicts (ground truth).
    """
    if categories is None:
        categories = list(ALL_CHECKS.keys())

    results = []
    for cat in categories:
        fn = ALL_CHECKS.get(cat)
        if fn is None:
            continue
        results.extend(r.to_dict() for r in fn(plan))

    return results


def summarise_results(results: List[dict]) -> Dict[str, Any]:
    """Compute summary statistics for a set of check results."""
    total = len(results)
    passed = sum(1 for r in results if r["compliant"])
    failed = total - passed

    by_category = {}
    for r in results:
        cat = r["category"]
        if cat not in by_category:
            by_category[cat] = {"total": 0, "passed": 0, "failed": 0}
        by_category[cat]["total"] += 1
        if r["compliant"]:
            by_category[cat]["passed"] += 1
        else:
            by_category[cat]["failed"] += 1

    by_severity = {}
    for r in results:
        if not r["compliant"]:
            sev = r["severity"]
            by_severity[sev] = by_severity.get(sev, 0) + 1

    return {
        "total_checks": total,
        "passed": passed,
        "failed": failed,
        "compliance_rate": round(passed / total, 4) if total > 0 else 1.0,
        "by_category": by_category,
        "violations_by_severity": by_severity,
    }
