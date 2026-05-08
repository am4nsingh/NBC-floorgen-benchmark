"""
Deterministic derivation helpers for generated floor plans.

The rule engine in `nbc_rules.rules` consumes *precomputed* fields such as
`ventilation_ratio`, `building_footprint_sqm`, and `ground_coverage_ratio`.
LLMs frequently:
  - Forget to compute these (leaving them missing).
  - Compute them wrong (rounding errors, inverted ratios).
  - Set them *inconsistently* with the underlying components they reported
    (e.g. a plan whose rooms+openings are internally fine but whose
    `ground_coverage_ratio` is stated as 0.9 when footprint/plot_area gives
    0.6).

These mismatches cause the rule engine to flag plans that would actually be
compliant if the ratios were trusted to be derivable. That noise contaminates
the research signal on *whether the LLM designed a compliant plan*, vs.
*whether it can also do the arithmetic correctly*.

This module computes each derivable field from its components and returns
a "derived" copy of the plan. Paired with `validate_generated_plan(..., derive_fields=True)`,
reports can show two columns:
    - raw:     compliance against what the LLM literally wrote.
    - derived: compliance against what the LLM's components imply.

The DELTA between the two is its own interesting paper result: it isolates
the arithmetic error from the design error.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

# Room types whose area contributes to building footprint (enclosed interior).
# Balconies and stairs are excluded because they are commonly reported as
# outside the "footprint" in Indian residential byelaws.
_FOOTPRINT_ROOM_TYPES = {"living", "bedroom", "kitchen", "bathroom", "storage"}


def _safe_div(num: float, den: float) -> float:
    if not den:
        return 0.0
    return float(num) / float(den)


def _sum_room_area(rooms: List[dict]) -> float:
    return sum(float(r.get("area_sqm", 0.0) or 0.0) for r in rooms)


def _sum_interior_footprint(rooms: List[dict]) -> float:
    return sum(
        float(r.get("area_sqm", 0.0) or 0.0)
        for r in rooms
        if r.get("room_type") in _FOOTPRINT_ROOM_TYPES
    )


def derive_fields(plan: dict) -> Tuple[dict, List[str]]:
    """
    Return a deep copy of `plan` with all derivable numeric fields
    recomputed from their components, plus a list of field names that were
    actually changed (for diagnostics).

    Fields derived:
      - ventilation[i].ventilation_ratio  = window_opening_area_sqm / room_area_sqm
      - coverage_and_far.ground_coverage_ratio = building_footprint_sqm / plot_area_sqm
      - coverage_and_far.far_proxy_single_floor = sum(room areas) / plot_area_sqm
      - coverage_and_far.building_footprint_sqm (if missing and rooms present)

    Nothing else about the plan is mutated — counts, widths, presence/absence
    of keys all stay exactly as the LLM reported them.
    """
    if not isinstance(plan, dict):
        return plan, []

    out = copy.deepcopy(plan)
    changed: List[str] = []

    # ─── ventilation ratios ────────────────────────────────────────────
    vent = out.get("ventilation", [])
    if isinstance(vent, list):
        for idx, v in enumerate(vent):
            if not isinstance(v, dict):
                continue
            window_area = v.get("window_opening_area_sqm")
            room_area = v.get("room_area_sqm")
            if window_area is None or room_area is None:
                continue
            try:
                derived = _safe_div(float(window_area), float(room_area))
            except (TypeError, ValueError):
                continue
            raw = v.get("ventilation_ratio")
            # Only rewrite if missing or differs by > 1e-3 (round-off tolerance).
            if raw is None or abs(float(raw) - derived) > 1e-3:
                v["ventilation_ratio"] = round(derived, 4)
                changed.append(f"ventilation[{idx}].ventilation_ratio")

    # ─── coverage_and_far ──────────────────────────────────────────────
    cf = out.setdefault("coverage_and_far", {})
    if isinstance(cf, dict):
        rooms = out.get("rooms", []) or []

        plot_area = cf.get("plot_area_sqm")
        footprint = cf.get("building_footprint_sqm")

        # Fill missing footprint from rooms if possible.
        if (footprint in (None, 0) or footprint == 0.0) and rooms:
            derived_fp = _sum_interior_footprint(rooms)
            if derived_fp > 0:
                cf["building_footprint_sqm"] = round(derived_fp, 4)
                changed.append("coverage_and_far.building_footprint_sqm")
                footprint = derived_fp

        # ground_coverage_ratio
        if plot_area not in (None, 0) and footprint not in (None, 0):
            try:
                derived_cov = _safe_div(float(footprint), float(plot_area))
                raw_cov = cf.get("ground_coverage_ratio")
                if raw_cov is None or abs(float(raw_cov) - derived_cov) > 1e-3:
                    cf["ground_coverage_ratio"] = round(derived_cov, 4)
                    changed.append("coverage_and_far.ground_coverage_ratio")
            except (TypeError, ValueError):
                pass

        # far_proxy_single_floor = sum(room areas) / plot_area
        if plot_area not in (None, 0) and rooms:
            try:
                derived_far = _safe_div(_sum_room_area(rooms), float(plot_area))
                raw_far = cf.get("far_proxy_single_floor")
                if raw_far is None or abs(float(raw_far) - derived_far) > 1e-3:
                    cf["far_proxy_single_floor"] = round(derived_far, 4)
                    changed.append("coverage_and_far.far_proxy_single_floor")
            except (TypeError, ValueError):
                pass

    return out, changed


def diff_summaries(raw_summary: Dict[str, Any],
                   derived_summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Given two `summarise_results` dicts (raw and derived), compute the
    arithmetic-error lift: how many more checks pass purely because we
    recomputed the ratios.
    """
    if not raw_summary or not derived_summary:
        return {"arithmetic_lift": 0.0, "derived_only_passes": 0}

    raw_rate = raw_summary.get("compliance_rate", 0.0)
    derived_rate = derived_summary.get("compliance_rate", 0.0)
    raw_passed = raw_summary.get("passed", 0)
    derived_passed = derived_summary.get("passed", 0)

    return {
        "raw_compliance_rate": raw_rate,
        "derived_compliance_rate": derived_rate,
        "arithmetic_lift": round(derived_rate - raw_rate, 4),
        "derived_only_passes": max(0, derived_passed - raw_passed),
    }
