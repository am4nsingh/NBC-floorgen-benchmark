"""
Validator -- runs NBC compliance checks + schema fidelity on a generated plan.

This is the "reward signal" for the generation experiments. It is purely a
thin wrapper around the generation-specific 28-rule engine
(`generation_rules.evaluate_generation_plan`) + `summarise_results`,
plus a lightweight schema-fidelity check that catches structural defects
before they confuse the rule engine.

NOTE: This module imports from generation_rules (28 rules) -- NOT from
nbc_rules.rules (16 rules). The violation detection pipeline continues
to use nbc_rules.rules directly and is completely unaffected.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nbc_benchmark.generation.generation_rules import (
    evaluate_generation_plan,
    summarise_results,
)
from nbc_benchmark.generation.deterministic import derive_fields, diff_summaries


REQUIRED_TOP_LEVEL = ("rooms", "ventilation", "egress", "coverage_and_far", "openings")

VALID_ROOM_TYPES = {
    "living", "bedroom", "bathroom", "kitchen", "balcony",
    "storage", "stair", "veranda", "corridor",
}


# -----------------------------------------------------------------
# Schema fidelity
# -----------------------------------------------------------------

def schema_fidelity_check(plan: Any) -> Dict[str, Any]:
    """
    Check structural integrity of a generated plan *before* running NBC rules.

    Catches:
      - non-dict inputs
      - missing top-level keys
      - wrong types (e.g. rooms not a list)
      - unknown room_type values
      - missing numeric fields in rooms

    Returns:
        {
            "valid": bool,
            "issues": [str, ...],   # empty when valid
            "normalised": dict | None,   # shallow-repaired copy when fixable
        }
    """
    issues: List[str] = []

    if not isinstance(plan, dict):
        return {"valid": False, "issues": [f"plan is not a dict: {type(plan).__name__}"], "normalised": None}

    normalised = dict(plan)  # shallow copy so we can backfill empty lists

    # Top-level keys
    for key in REQUIRED_TOP_LEVEL:
        if key not in normalised:
            issues.append(f"missing top-level key: '{key}'")
            # Backfill empty structures so the rule engine doesn't crash
            if key in ("rooms", "ventilation", "openings"):
                normalised[key] = []
            elif key in ("egress", "coverage_and_far"):
                normalised[key] = {}

    # rooms -- must be list of dicts with required numeric fields
    rooms = normalised.get("rooms", [])
    if not isinstance(rooms, list):
        issues.append("'rooms' is not a list")
        normalised["rooms"] = []
        rooms = []

    for idx, room in enumerate(rooms):
        if not isinstance(room, dict):
            issues.append(f"rooms[{idx}] is not a dict")
            continue
        for field in ("room_type", "room_index", "area_sqm", "min_dim_m"):
            if field not in room:
                issues.append(f"rooms[{idx}] missing '{field}'")
        rtype = room.get("room_type")
        if rtype is not None and rtype not in VALID_ROOM_TYPES:
            issues.append(f"rooms[{idx}] has invalid room_type='{rtype}'")

    # ventilation -- must be list
    vent = normalised.get("ventilation", [])
    if not isinstance(vent, list):
        issues.append("'ventilation' is not a list")
        normalised["ventilation"] = []

    # egress -- must be dict
    egress = normalised.get("egress", {})
    if not isinstance(egress, dict):
        issues.append("'egress' is not a dict")
        normalised["egress"] = {}
    else:
        # defaults so the rule engine's .get() calls work
        egress.setdefault("front_door_count", 0)
        egress.setdefault("front_door_widths_m", [])
        egress.setdefault("front_door_heights_m", [])
        egress.setdefault("door_widths_m", [])
        egress.setdefault("staircase_count", 0)
        egress.setdefault("staircases", [])

    # coverage_and_far -- must be dict
    cf = normalised.get("coverage_and_far", {})
    if not isinstance(cf, dict):
        issues.append("'coverage_and_far' is not a dict")
        normalised["coverage_and_far"] = {}

    # openings -- must be list
    ops = normalised.get("openings", [])
    if not isinstance(ops, list):
        issues.append("'openings' is not a list")
        normalised["openings"] = []

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "normalised": normalised,
    }


# -----------------------------------------------------------------
# Full validation -- schema + NBC rules (28-rule generation engine)
# -----------------------------------------------------------------

def validate_generated_plan(
    parsed: Any,
    categories: Optional[List[str]] = None,
    derive_fields_flag: bool = False,
) -> Dict[str, Any]:
    """
    Run schema fidelity check + NBC compliance on a generated plan.

    Uses the 28-rule generation engine (generation_rules.py), NOT the
    shared 16-rule engine in nbc_rules.rules. This ensures the generation
    pipeline evaluates against all NBC rules including ceiling height,
    bathroom 2.8 m2, stair geometry, etc.

    When `derive_fields_flag` is True, the plan is *also* evaluated with
    derivable numeric fields recomputed from their components.

    Returns:
        {
            "schema":   {"valid": bool, "issues": [..]},
            "checks":   [dict, ...] | None,
            "summary":  dict | None,
            "derived_checks":  [...] | None,
            "derived_summary": dict | None,
            "derived_fields":  [str, ...],
            "arithmetic_diff": dict | None,
        }
    """
    schema = schema_fidelity_check(parsed)

    # Short-circuit on total structural failure
    if schema["normalised"] is None:
        return {
            "schema": {"valid": schema["valid"], "issues": schema["issues"]},
            "checks": None, "summary": None,
            "derived_checks": None, "derived_summary": None,
            "derived_fields": [], "arithmetic_diff": None,
        }

    # Run 28-rule generation engine on the normalised plan.
    try:
        checks = evaluate_generation_plan(schema["normalised"], categories=categories)
        summary = summarise_results(checks)
    except Exception as e:
        return {
            "schema": {"valid": schema["valid"], "issues": schema["issues"] + [f"evaluate_generation_plan crashed: {e}"]},
            "checks": None, "summary": None,
            "derived_checks": None, "derived_summary": None,
            "derived_fields": [], "arithmetic_diff": None,
        }

    derived_checks = None
    derived_summary = None
    derived_field_names: List[str] = []
    arithmetic_diff = None

    if derive_fields_flag:
        try:
            derived_plan, derived_field_names = derive_fields(schema["normalised"])
            derived_checks = evaluate_generation_plan(derived_plan, categories=categories)
            derived_summary = summarise_results(derived_checks)
            arithmetic_diff = diff_summaries(summary, derived_summary)
        except Exception as e:
            arithmetic_diff = {"error": f"derive_fields failed: {e}"}

    return {
        "schema": {"valid": schema["valid"], "issues": schema["issues"]},
        "checks": checks,
        "summary": summary,
        "derived_checks": derived_checks,
        "derived_summary": derived_summary,
        "derived_fields": derived_field_names,
        "arithmetic_diff": arithmetic_diff,
    }
