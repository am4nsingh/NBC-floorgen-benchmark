"""
Two-stage generation: LLM emits rooms only -> deterministic code fills the rest.

Motivation
----------
In our single-shot experiments the dominant failure modes were *arithmetic*,
not *design*:
  - Ground coverage reported inconsistently with footprint/plot_area.
  - Ventilation ratios hand-rolled incorrectly.
  - Bathroom window counts mismatching bathroom room counts.
  - Missing front door / undersized interior doors that any template would fix.

Two-stage generation asks the LLM only for the hard, creative part (rooms with
areas + minimum widths) and derives every other field that can be written as
a closed-form function of rooms + the spec. The cost is that the LLM loses
the freedom to vary ventilation/egress choices -- but for compliance-rate
experiments this is a feature, not a bug: we isolate the rooms-only decision
from arithmetic execution errors.

This module exposes:
    - fill_from_rooms(partial_plan, spec)  -> complete_plan
    - TWO_STAGE_DEFAULTS: the magic numbers used for the fill

The defaults are deliberately conservative (chosen to pass NBC checks) so
that a plausible rooms-only generation succeeds on every non-room rule.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from nbc_benchmark.generation.specs import Spec


# --- Defaults chosen to be comfortably NBC-compliant ----------------------
TWO_STAGE_DEFAULTS = {
    # Window-to-room ratio (NBC minimum is 0.10). We use 0.14 so the plan
    # passes even if the LLM's room areas push the required window area
    # slightly higher than a first-cut estimate.
    "ventilation_ratio_target": 0.14,
    # Bathroom window area -- engine threshold (rules.py) is 0.3 m2
    # per NBC 2016 Cl. 12.4.3(f). 0.5 m2 gives comfortable headroom.
    "bathroom_window_area_sqm": 0.50,
    # Door widths: front door >= 1.0 m (NBC Cl. 4.4.2.4.1(b)), interior >= 0.9 m (design standard).
    # Thin margins (0.01 m) guard against floating-point rounding at the threshold boundary.
    "front_door_width_m": 1.01,
    "interior_door_width_m": 0.91,
    # Staircase width for single-floor plans is N/A; we omit stairs entirely
    # unless the LLM requested them in rooms.
    "staircase_width_m": 1.01,
    # Building footprint policy. "interior" = sum of enclosed rooms only
    # (living + bedroom + kitchen + bathroom + storage). "all" = everything.
    "footprint_mode": "interior",
    # Door height (NBC Cl. 4.4.2.4.1(a): >= 2.0 m)
    "front_door_height_m": 2.1,
    # Ceiling heights (NBC Cl. 12.2.1, 12.4.1)
    "habitable_ceiling_height_m": 2.85,
    "bathroom_ceiling_height_m": 2.4,
    # Staircase geometry (NBC Cl. 12.18)
    "tread_depth_mm": 260,
    "riser_height_mm": 180,
    "risers_per_flight": 11,
    "staircase_headroom_m": 2.3,
}

_INTERIOR_ROOM_TYPES = {"living", "bedroom", "kitchen", "bathroom", "storage"}


def _ventilation_entries(rooms: List[dict], ratio: float) -> List[dict]:
    """
    Build one ventilation entry per habitable room + kitchen. Each entry's
    window area is sized to `ratio` x room_area so the VL-RATIO check
    passes comfortably.
    """
    entries: List[dict] = []
    for r in rooms:
        rtype = r.get("room_type")
        if rtype not in ("living", "bedroom", "kitchen"):
            continue
        area = float(r.get("area_sqm", 0.0) or 0.0)
        window_area = round(area * ratio, 3)
        entries.append({
            "room_type": rtype,
            "room_index": int(r.get("room_index", 0)),
            "room_area_sqm": area,
            "window_opening_area_sqm": window_area,
            "ventilation_ratio": round(ratio, 4),
        })
    return entries


def _openings_for(rooms: List[dict], defaults: dict) -> List[dict]:
    """
    Build the openings list. One window per habitable/kitchen room, one
    window per bathroom sized to NBC minimum + margin, one front door,
    and one interior door per non-living room.
    """
    openings: List[dict] = []

    # Windows for habitable + kitchen (sized in _ventilation_entries already,
    # but openings list carries its own record).
    for r in rooms:
        rtype = r.get("room_type")
        if rtype in ("living", "bedroom", "kitchen"):
            area = float(r.get("area_sqm", 0.0) or 0.0)
            openings.append({
                "type": "window",
                "target": f"{rtype}_{r.get('room_index', 0)}",
                "area_sqm": round(area * defaults["ventilation_ratio_target"], 3),
            })
        elif rtype == "bathroom":
            openings.append({
                "type": "window",
                "target": f"bathroom_{r.get('room_index', 0)}",
                "area_sqm": defaults["bathroom_window_area_sqm"],
            })

    # Front door + one interior door per non-living, non-balcony room.
    openings.append({
        "type": "front_door",
        "is_front_door": True,
        "width_m": defaults["front_door_width_m"],
        "height_m": defaults.get("front_door_height_m", 2.1),
    })
    for r in rooms:
        rtype = r.get("room_type")
        if rtype in ("living", "balcony", "stair"):
            continue
        openings.append({
            "type": "door",
            "is_front_door": False,
            "target": f"{rtype}_{r.get('room_index', 0)}",
            "width_m": defaults["interior_door_width_m"],
            "height_m": defaults.get("front_door_height_m", 2.1),
        })

    return openings


def _egress_block(rooms: List[dict], defaults: dict) -> dict:
    """Front door + interior door widths + staircase widths if present."""
    interior_doors = [
        defaults["interior_door_width_m"]
        for r in rooms
        if r.get("room_type") not in ("living", "balcony", "stair")
    ]
    staircases = []
    for i, r in enumerate(rooms):
        if r.get("room_type") == "stair":
            staircases.append({
                "index": r.get("room_index", i),
                "min_dim_m": defaults["staircase_width_m"],
                "tread_depth_mm": defaults.get("tread_depth_mm", 260),
                "riser_height_mm": defaults.get("riser_height_mm", 180),
                "risers_per_flight": defaults.get("risers_per_flight", 11),
                "headroom_m": defaults.get("staircase_headroom_m", 2.3),
            })
    return {
        "front_door_count": 1,
        "front_door_widths_m": [defaults["front_door_width_m"]],
        "front_door_heights_m": [defaults.get("front_door_height_m", 2.1)],
        "door_widths_m": interior_doors,
        "staircase_count": len(staircases),
        "staircases": staircases,
    }


def _coverage_block(rooms: List[dict], spec: Spec, defaults: dict) -> dict:
    """Sum interior room areas -> footprint; divide by plot -> coverage & FAR."""
    plot_area = spec.plot_area_sqm
    if defaults["footprint_mode"] == "interior":
        footprint = sum(
            float(r.get("area_sqm", 0.0) or 0.0)
            for r in rooms
            if r.get("room_type") in _INTERIOR_ROOM_TYPES
        )
    else:
        footprint = sum(float(r.get("area_sqm", 0.0) or 0.0) for r in rooms)

    total_area = sum(float(r.get("area_sqm", 0.0) or 0.0) for r in rooms)

    coverage = footprint / plot_area if plot_area else 0.0
    far = total_area / plot_area if plot_area else 0.0

    return {
        "plot_area_sqm": round(plot_area, 2),
        "building_footprint_sqm": round(footprint, 2),
        "ground_coverage_ratio": round(coverage, 4),
        "far_proxy_single_floor": round(far, 4),
    }


def _inject_ceiling_heights(rooms: List[dict], defaults: dict) -> List[dict]:
    """
    Inject ceiling_height_m into rooms that don't already have it.
    Uses type-specific defaults (habitable vs bathroom).
    Returns a new list (does not mutate input).
    """
    out = []
    hab_height = defaults.get("habitable_ceiling_height_m", 2.85)
    bath_height = defaults.get("bathroom_ceiling_height_m", 2.4)
    for r in rooms:
        r2 = dict(r)
        if "ceiling_height_m" not in r2 or r2["ceiling_height_m"] is None:
            rtype = r2.get("room_type", "")
            if rtype == "bathroom":
                r2["ceiling_height_m"] = bath_height
            elif rtype in ("living", "bedroom", "kitchen"):
                r2["ceiling_height_m"] = hab_height
        out.append(r2)
    return out


def fill_from_rooms(
    partial_plan: Any,
    spec: Spec,
    defaults: Dict[str, Any] = None,
) -> Tuple[dict, List[str]]:
    """
    Given a rooms-only plan (or a partial plan that may have extra fields)
    and the spec it was generated against, return a fully populated plan
    ready for the NBC rule engine.

    The LLM's reported rooms are preserved verbatim. Any ventilation /
    egress / coverage_and_far / openings fields the LLM provided are
    *replaced* by deterministic values -- the point of the mode is to
    strip out arithmetic error.

    Returns:
        (complete_plan, fields_filled)
        fields_filled is a list of top-level keys that were deterministic.
    """
    if not isinstance(partial_plan, dict):
        # Caller should have guarded for this, but don't crash either way.
        return {"rooms": [], "ventilation": [], "egress": {},
                "coverage_and_far": {}, "openings": []}, []

    if defaults is None:
        defaults = TWO_STAGE_DEFAULTS

    out = copy.deepcopy(partial_plan)
    rooms = out.get("rooms", []) or []
    if not isinstance(rooms, list):
        rooms = []

    filled: List[str] = []

    # Inject ceiling heights if missing
    rooms_with_heights = _inject_ceiling_heights(rooms, defaults)
    if rooms_with_heights != rooms:
        out["rooms"] = rooms_with_heights
        rooms = rooms_with_heights
        filled.append("ceiling_heights")

    new_vent = _ventilation_entries(rooms, defaults["ventilation_ratio_target"])
    if out.get("ventilation") != new_vent:
        out["ventilation"] = new_vent
        filled.append("ventilation")

    new_egress = _egress_block(rooms, defaults)
    if out.get("egress") != new_egress:
        out["egress"] = new_egress
        filled.append("egress")

    new_cov = _coverage_block(rooms, spec, defaults)
    if out.get("coverage_and_far") != new_cov:
        out["coverage_and_far"] = new_cov
        filled.append("coverage_and_far")

    new_openings = _openings_for(rooms, defaults)
    if out.get("openings") != new_openings:
        out["openings"] = new_openings
        filled.append("openings")

    return out, filled
