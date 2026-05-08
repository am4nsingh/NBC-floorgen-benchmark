"""
Validator — runs NBC compliance checks + schema fidelity on a generated plan.

This is the "reward signal" for the generation experiments. It is purely a
thin wrapper around the existing `nbc_rules.evaluate_plan` + `summarise_results`,
plus a lightweight schema-fidelity check that catches structural defects
before they confuse the rule engine.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from nbc_benchmark.nbc_rules.rules import evaluate_plan, summarise_results
from nbc_benchmark.generation.deterministic import derive_fields, diff_summaries


REQUIRED_TOP_LEVEL = ("rooms", "ventilation", "egress", "coverage_and_far", "openings")

VALID_ROOM_TYPES = {
    "living", "bedroom", "bathroom", "kitchen", "balcony",
    "storage", "stair", "veranda",
}


# ─────────────────────────────────────────────────────────────────────
# Schema fidelity
# ─────────────────────────────────────────────────────────────────────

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
            # Backfill empty structures so evaluate_plan doesn't crash
            if key in ("rooms", "ventilation", "openings"):
                normalised[key] = []
            elif key in ("egress", "coverage_and_far"):
                normalised[key] = {}

    # rooms — must be list of dicts with required numeric fields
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

    # ventilation — must be list
    vent = normalised.get("ventilation", [])
    if not isinstance(vent, list):
        issues.append("'ventilation' is not a list")
        normalised["ventilation"] = []

    # egress — must be dict
    egress = normalised.get("egress", {})
    if not isinstance(egress, dict):
        issues.append("'egress' is not a dict")
        normalised["egress"] = {}
    else:
        # defaults so evaluate_plan's .get() calls work
        egress.setdefault("front_door_count", 0)
        egress.setdefault("front_door_widths_m", [])
        egress.setdefault("door_widths_m", [])
        egress.setdefault("staircase_count", 0)
        egress.setdefault("staircases", [])

    # coverage_and_far — must be dict
    cf = normalised.get("coverage_and_far", {})
    if not isinstance(cf, dict):
        issues.append("'coverage_and_far' is not a dict")
        normalised["coverage_and_far"] = {}

    # openings — must be list
    ops = normalised.get("openings", [])
    if not isinstance(ops, list):
        issues.append("'openings' is not a list")
        normalised["openings"] = []

    # "Valid" = no schema issues at all. (Earlier code had a redundant
    # top_level_ok branch that reduced to the same thing — removed
    # 2026-05-02.)
    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "normalised": normalised,
    }


# ─────────────────────────────────────────────────────────────────────
# Full validation — schema + NBC rules
# ─────────────────────────────────────────────────────────────────────

def validate_generated_plan(
    parsed: Any,
    categories: Optional[List[str]] = None,
    derive_fields_flag: bool = False,
) -> Dict[str, Any]:
    """
    Run schema fidelity check + NBC compliance on a generated plan.

    When `derive_fields_flag` is True, the plan is *also* evaluated with
    derivable numeric fields (ventilation_ratio, ground_coverage_ratio,
    far_proxy_single_floor, building_footprint_sqm) recomputed from their
    components. The report then contains a "derived" block alongside the
    "raw" block — the delta isolates LLM arithmetic error from LLM design
    error.

    Returns:
        {
            "schema":   {"valid": bool, "issues": [..]},
            "checks":   [dict, ...] | None,   # raw per-rule results
            "summary":  dict | None,          # raw compliance summary
            "derived_checks":  [...] | None,  # (only if derive_fields_flag)
            "derived_summary": dict | None,   # (only if derive_fields_flag)
            "derived_fields":  [str, ...],    # names of fields that changed
            "arithmetic_diff": dict | None,   # raw vs derived lift
        }

    If the schema check fails hard (plan is not a dict or has no rooms),
    checks/summary will be None.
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

    # Run NBC rules on the normalised plan. Issues in schema are recorded
    # but don't prevent the rule engine from running — this lets us still
    # score partial compliance even on slightly malformed outputs.
    try:
        checks = evaluate_plan(schema["normalised"], categories=categories)
        summary = summarise_results(checks)
    except Exception as e:
        return {
            "schema": {"valid": schema["valid"], "issues": schema["issues"] + [f"evaluate_plan crashed: {e}"]},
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
            derived_checks = evaluate_plan(derived_plan, categories=categories)
            derived_summary = summarise_results(derived_checks)
            arithmetic_diff = diff_summaries(summary, derived_summary)
        except Exception as e:
            # Non-fatal — derivation is a diagnostic augmentation, not the
            # primary signal. Preserve the raw result even if derivation
            # explodes.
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
