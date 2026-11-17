"""
Plan Mutation Engine
====================
Takes structured (JSON-serialisable) floor plans and deliberately
injects NBC 2016 violations to create "illegal" plans.

Each mutation function:
  - Operates on the STRUCTURED plan dict (not raw Shapely geometry)
  - Returns a mutated copy + a manifest of injected violations
  - Preserves a label so ground truth knows what was broken

Mutation categories mirror the four NBC check categories:
  1. Room dimension violations (shrink rooms below minimums)
  2. Ventilation violations (reduce/remove window openings)
  3. Fire safety violations (narrow/remove doors, remove front door)
  4. Setback/FAR violations (inflate coverage beyond limits)

The engine supports:
  - Single-violation injection (test one thing at a time)
  - Multi-violation injection (stack several per plan)
  - Difficulty levels (subtle vs. obvious violations)
  - Reproducible randomness
"""

import copy
import math
import random
from typing import Any, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────
# Violation manifest entry
# ─────────────────────────────────────────────────────────────────────

def _violation(
    category: str,
    rule_id: str,
    target: str,
    original_value: Any,
    mutated_value: Any,
    threshold: Any,
    description: str,
) -> dict:
    """Create a standardised violation record."""
    return {
        "category": category,
        "rule_id": rule_id,
        "target": target,
        "original_value": original_value,
        "mutated_value": mutated_value,
        "threshold": threshold,
        "description": description,
    }


# =====================================================================
# 1. ROOM DIMENSION MUTATIONS
# =====================================================================

# NBC minimums — single source of truth in rules.NBC_ROOM_MINIMUMS.
# We project that table down to the {min_area, min_width} subset the
# mutator needs, dropping non-mutable types (balcony/storage/stair/veranda
# all have 0.0 minimums and aren't valid mutation targets).
from nbc_benchmark.nbc_rules.rules import NBC_ROOM_MINIMUMS as _NBC_ROOM_MINIMUMS

_ROOM_MINS = {
    rt: {"min_area": spec["min_area"], "min_width": spec["min_width"]}
    for rt, spec in _NBC_ROOM_MINIMUMS.items()
    if spec["min_area"] > 0.0
}
# Sanity check: confirm at the import time that the rules table still has
# the room types the mutator targets. If rules.py is edited and a type is
# dropped, the mutator will fail loudly here rather than silently.
assert {"living", "bedroom", "kitchen", "bathroom"}.issubset(_ROOM_MINS), (
    f"_ROOM_MINS missing required room types after derivation; got {set(_ROOM_MINS)}"
)


def _effective_room_minimums(plan: dict, room: dict) -> Tuple[float, float]:
    """
    Return the (min_area, min_width) thresholds the mutator must use to
    GUARANTEE the rules engine flags the mutated value.

    The engine relaxes bedroom thresholds to (7.5, 2.1) for every
    bedroom that isn't the largest by area at evaluation time. A naive
    "use the threshold for THIS room" would still ghost-mutate, because
    shrinking the largest bedroom can flip the sort order and trigger
    the relaxation on the (now-not-largest) target room.

    Pessimistic rule: when the plan has 2+ bedrooms we always use the
    *relaxed* (7.5, 2.1) threshold for any bedroom we mutate. The
    mutated value is then below the relaxed floor, so it fails ground
    truth regardless of which bedroom ends up sorting as "primary"
    after the mutation. With a single bedroom, the standard 9.5 / 2.4
    applies (no relaxation possible).

    Non-bedroom rooms use their NBC table threshold directly.
    """
    rtype = room["room_type"]
    base = _ROOM_MINS.get(rtype)
    if base is None:
        return 0.0, 0.0
    if rtype != "bedroom":
        return base["min_area"], base["min_width"]
    bedrooms = [r for r in plan.get("rooms", []) if r["room_type"] == "bedroom"]
    if len(bedrooms) <= 1:
        return base["min_area"], base["min_width"]
    # 2+ bedrooms: relaxation may apply to ANY of them after mutation
    # reshuffles the sort order. Always target the relaxed floor.
    return 7.5, 2.1


def mutate_room_dimensions(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    max_rooms: int = 2,
) -> Tuple[dict, List[dict]]:
    """
    Shrink room areas and/or widths below NBC minimums.

    Difficulty:
      - "subtle"  : reduce to 80-99% of threshold (barely illegal)
      - "medium"  : reduce to 50-80% of threshold
      - "obvious" : reduce to 10-50% of threshold

    The threshold used here is the *effective* threshold the rules
    engine will apply to each room — not the table base value. This
    matters for the 2nd+ bedroom (relaxed to 7.5 m² / 2.1 m); see
    _effective_room_minimums() for details.
    """
    plan = copy.deepcopy(plan)
    violations = []

    factor_ranges = {
        "subtle":  (0.80, 0.99),
        "medium":  (0.50, 0.80),
        "obvious": (0.10, 0.50),
    }
    lo, hi = factor_ranges.get(difficulty, (0.50, 0.80))

    eligible_rooms = [
        r for r in plan.get("rooms", [])
        if r["room_type"] in _ROOM_MINS
    ]

    if not eligible_rooms:
        return plan, violations

    targets = rng.sample(eligible_rooms, min(max_rooms, len(eligible_rooms)))

    for room in targets:
        rtype = room["room_type"]
        target_name = f"{rtype}_{room['room_index']}"
        # Use the threshold the rules engine will actually apply, so the
        # mutated value is guaranteed to be below it.
        eff_min_area, eff_min_width = _effective_room_minimums(plan, room)
        if eff_min_area <= 0 and eff_min_width <= 0:
            continue

        mutation_type = rng.choice(["area", "width", "both"])

        if mutation_type in ("area", "both") and eff_min_area > 0:
            original = room["area_sqm"]
            # Force below the effective threshold
            illegal_area = round(eff_min_area * rng.uniform(lo, hi), 2)
            room["area_sqm"] = illegal_area
            violations.append(_violation(
                category="room_dimensions",
                rule_id="RD-AREA",
                target=target_name,
                original_value=original,
                mutated_value=illegal_area,
                threshold=eff_min_area,
                description=f"Shrunk {rtype} area from {original} to {illegal_area} m² "
                            f"(effective minimum: {eff_min_area} m²)",
            ))

        if mutation_type in ("width", "both") and eff_min_width > 0:
            original = room["min_dim_m"]
            illegal_width = round(eff_min_width * rng.uniform(lo, hi), 2)
            room["min_dim_m"] = illegal_width
            # Also adjust width_m and height_m to be consistent
            if room["width_m"] < room["height_m"]:
                room["width_m"] = illegal_width
            else:
                room["height_m"] = illegal_width
            violations.append(_violation(
                category="room_dimensions",
                rule_id="RD-WIDTH",
                target=target_name,
                original_value=original,
                mutated_value=illegal_width,
                threshold=eff_min_width,
                description=f"Narrowed {rtype} width from {original} to {illegal_width} m "
                            f"(effective minimum: {eff_min_width} m)",
            ))

    return plan, violations


def mutate_remove_habitable_rooms(
    plan: dict,
    rng: random.Random,
) -> Tuple[dict, List[dict]]:
    """
    Remove ALL habitable rooms (living + bedrooms) to violate the
    'at least one habitable room' requirement.
    """
    plan = copy.deepcopy(plan)
    violations = []

    rooms = plan.get("rooms", [])
    habitable = [r for r in rooms if r["room_type"] in ("living", "bedroom")]

    if habitable:
        plan["rooms"] = [r for r in rooms if r["room_type"] not in ("living", "bedroom")]
        # Also clear room_summary
        plan["room_summary"]["living_count"] = 0
        plan["room_summary"]["bedroom_count"] = 0
        violations.append(_violation(
            category="room_dimensions",
            rule_id="RD-HABITABLE",
            target="plan",
            original_value=len(habitable),
            mutated_value=0,
            threshold=1,
            description=f"Removed all {len(habitable)} habitable rooms (living/bedroom)",
        ))

    return plan, violations


def mutate_room_ratio(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    max_rooms: int = 2,
) -> Tuple[dict, List[dict]]:
    """
    Distort room aspect ratios beyond the 2.5 limit by stretching one
    dimension while shrinking the other, keeping area approximately constant.

    Targets habitable rooms and kitchens (the types checked by RD-RATIO).

    Difficulty:
      - "subtle"  : ratio in (2.6, 3.0)  — just over the 2.5 limit
      - "medium"  : ratio in (3.0, 4.0)
      - "obvious" : ratio in (4.0, 6.0)  — extremely elongated
    """
    plan = copy.deepcopy(plan)
    violations = []

    ratio_ranges = {
        "subtle":  (2.6, 3.0),
        "medium":  (3.0, 4.0),
        "obvious": (4.0, 6.0),
    }
    lo, hi = ratio_ranges.get(difficulty, (3.0, 4.0))

    _RATIO_TYPES = {"living", "bedroom", "kitchen"}
    eligible = [
        r for r in plan.get("rooms", [])
        if r["room_type"] in _RATIO_TYPES
        and r.get("min_dim_m", 0) > 0
        and (r.get("width_m", 0) > 0 or r.get("height_m", 0) > 0)
    ]

    if not eligible:
        return plan, violations

    targets = rng.sample(eligible, min(max_rooms, len(eligible)))

    for room in targets:
        target_name = f"{room['room_type']}_{room['room_index']}"
        w = room["width_m"]
        h = room["height_m"]
        old_min = min(w, h)
        old_max = max(w, h)
        old_ratio = round(old_max / old_min, 4) if old_min > 0 else 0.0

        # Pick an illegal ratio
        illegal_ratio = round(rng.uniform(lo, hi), 4)

        # Stretch: keep area ≈ constant.  area ≈ max_dim * min_dim.
        # New min_dim = sqrt(area / illegal_ratio)
        # New max_dim = illegal_ratio * new_min_dim
        area = w * h if (w > 0 and h > 0) else room.get("area_sqm", old_max * old_min)
        new_min = round(math.sqrt(area / illegal_ratio), 2)
        new_max = round(illegal_ratio * new_min, 2)

        # Assign so the shorter axis stays shorter
        if w <= h:
            room["width_m"] = new_min
            room["height_m"] = new_max
        else:
            room["width_m"] = new_max
            room["height_m"] = new_min
        room["min_dim_m"] = new_min

        violations.append(_violation(
            category="room_dimensions",
            rule_id="RD-RATIO",
            target=target_name,
            original_value=old_ratio,
            mutated_value=illegal_ratio,
            threshold=2.5,
            description=f"Distorted {room['room_type']} aspect ratio from "
                        f"{old_ratio} to {illegal_ratio} "
                        f"(max_dim={new_max} m, min_dim={new_min} m; limit: 2.5)",
        ))

    return plan, violations


def mutate_balcony_depth(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    max_balconies: int = 2,
) -> Tuple[dict, List[dict]]:
    """
    Shrink balcony depth (min_dim_m) below the 0.9 m minimum.

    Difficulty:
      - "subtle"  : reduce to 80-99% of 0.9 m  (0.72 – 0.89 m)
      - "medium"  : reduce to 50-80% of 0.9 m  (0.45 – 0.72 m)
      - "obvious" : reduce to 10-50% of 0.9 m  (0.09 – 0.45 m)
    """
    plan = copy.deepcopy(plan)
    violations = []

    factor_ranges = {
        "subtle":  (0.80, 0.99),
        "medium":  (0.50, 0.80),
        "obvious": (0.10, 0.50),
    }
    lo, hi = factor_ranges.get(difficulty, (0.50, 0.80))

    balconies = [
        r for r in plan.get("rooms", [])
        if r["room_type"] == "balcony" and r.get("min_dim_m", 0) > 0
    ]

    if not balconies:
        return plan, violations

    targets = rng.sample(balconies, min(max_balconies, len(balconies)))
    threshold = 0.9  # NBC_MIN_BALCONY_DEPTH_M

    for room in targets:
        target_name = f"balcony_{room['room_index']}"
        original = room["min_dim_m"]

        illegal_depth = round(threshold * rng.uniform(lo, hi), 2)
        room["min_dim_m"] = illegal_depth

        # Keep width_m / height_m consistent
        if room["width_m"] <= room["height_m"]:
            room["width_m"] = illegal_depth
        else:
            room["height_m"] = illegal_depth

        violations.append(_violation(
            category="room_dimensions",
            rule_id="RD-BALCONY",
            target=target_name,
            original_value=original,
            mutated_value=illegal_depth,
            threshold=threshold,
            description=f"Shrunk balcony depth from {original} to {illegal_depth} m "
                        f"(minimum: {threshold} m)",
        ))

    return plan, violations


# =====================================================================
# 2. VENTILATION & LIGHT MUTATIONS
# =====================================================================

def mutate_ventilation(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    max_rooms: int = 2,
) -> Tuple[dict, List[dict]]:
    """
    Reduce ventilation ratios below the 1/10 threshold.
    """
    plan = copy.deepcopy(plan)
    violations = []

    factor_ranges = {
        "subtle":  (0.06, 0.09),   # ratio just under 0.10
        "medium":  (0.03, 0.06),   # noticeably under
        "obvious": (0.00, 0.03),   # almost no ventilation
    }
    lo, hi = factor_ranges.get(difficulty, (0.03, 0.06))

    vent = plan.get("ventilation", [])
    if not vent:
        return plan, violations

    targets = rng.sample(vent, min(max_rooms, len(vent)))

    for v in targets:
        target_name = f"{v['room_type']}_{v['room_index']}"
        original_ratio = v["ventilation_ratio"]
        original_window = v["window_opening_area_sqm"]

        # Set illegal ratio
        illegal_ratio = round(rng.uniform(lo, hi), 4)
        # Back-calculate window area
        illegal_window = round(illegal_ratio * v["room_area_sqm"], 3)

        v["ventilation_ratio"] = illegal_ratio
        v["window_opening_area_sqm"] = illegal_window

        violations.append(_violation(
            category="ventilation_light",
            rule_id="VL-RATIO",
            target=target_name,
            original_value=original_ratio,
            mutated_value=illegal_ratio,
            threshold=0.10,
            description=f"Reduced ventilation ratio from {original_ratio:.4f} to "
                        f"{illegal_ratio:.4f} (window area: {original_window} → "
                        f"{illegal_window} m²; minimum ratio: 0.10)",
        ))

    return plan, violations


def mutate_remove_bathroom_windows(
    plan: dict,
    rng: random.Random,
) -> Tuple[dict, List[dict]]:
    """
    Make bathrooms fail their window requirement.

    Implementation note (2026-05-02 rewrite):
    Previously this function deleted whole window entries, which had
    two problems: (a) the dataset's window entries are not tagged with
    a target room, so the "first N windows" might serve a habitable
    room instead, dropping that room's VL-RATIO and adding an
    unmanifested side-effect violation; (b) only one rule (VL-BATH-WINDOW)
    was recorded in the manifest even though VL-BATH-WINDOW-AREA was
    typically also breached.

    The current strategy SHRINKS the area of existing windows below the
    0.3 m² qualifying threshold, so:
      - VL-BATH-WINDOW-AREA fails (qualifying_windows < bathroom_count)
      - The TOTAL window count is unchanged, so VL-BATH-WINDOW behaviour
        is unaffected unless the original count was already low (in
        which case we additionally drop one window to also tank the
        count check, and the manifest records both).
      - Habitable-room VL-RATIO is unaffected because the windows are
        still physically there (their area in the openings list is
        cosmetic — VL-RATIO uses ventilation[].window_opening_area_sqm).

    The manifest now records every rule the mutation actually breaks.
    """
    plan = copy.deepcopy(plan)
    violations = []

    bathroom_count = plan.get("room_summary", {}).get("bathroom_count", 0)
    if bathroom_count == 0:
        return plan, violations

    openings = plan.get("openings", [])
    windows = [o for o in openings if o.get("type") == "window"]
    if not windows:
        return plan, violations

    # ── Step 1: shrink qualifying windows so VL-BATH-WINDOW-AREA fails ──
    qualifying = [o for o in windows if (o.get("area_sqm") or 0.0) >= 0.3]
    target_qualifying = max(0, bathroom_count - 1)  # below threshold
    n_to_shrink = len(qualifying) - target_qualifying
    shrunk = 0
    if n_to_shrink > 0:
        to_shrink = qualifying[:n_to_shrink]
        for o in to_shrink:
            o["area_sqm"] = round(rng.uniform(0.05, 0.25), 3)  # < 0.3 m^2
            shrunk += 1
        new_qualifying = sum(
            1 for o in plan.get("openings", [])
            if o.get("type") == "window" and (o.get("area_sqm") or 0.0) >= 0.3
        )
        violations.append(_violation(
            category="ventilation_light",
            rule_id="VL-BATH-WINDOW-AREA",
            target="bathrooms",
            original_value=len(qualifying),
            mutated_value=new_qualifying,
            threshold=bathroom_count,
            description=(
                f"Shrunk {shrunk} qualifying window(s) below 0.3 m^2 area: "
                f"now {new_qualifying} qualifying for {bathroom_count} bathroom(s)."
            ),
        ))

    # ── Step 2: optionally also tank VL-BATH-WINDOW count ──
    # The count rule (VL-BATH-WINDOW) only fails when window_count <
    # bathroom_count. If the plan currently has more windows than
    # bathrooms, dropping a single window still leaves the count rule
    # passing — manifesting a VL-BATH-WINDOW entry in that case would
    # be a ghost. So we only drop windows when the result is GUARANTEED
    # to fail the count check (and we drop enough to fully clear the
    # threshold, not just one).
    opens = plan["openings"]
    win_count_now = sum(1 for o in opens if o.get("type") == "window")
    can_drop_to_fail = win_count_now > 0  # need at least one window to drop
    if can_drop_to_fail and rng.random() < 0.5:
        # Drop until count < bathroom_count. Prefer non-qualifying
        # (already-shrunk) windows so habitable rooms keep their
        # opening polygons in the openings list.
        target_count = max(0, bathroom_count - 1)  # strictly below
        drops_needed = win_count_now - target_count
        # Order: drop sub-qualifying windows first, then qualifying.
        sub_qual = [i for i, o in enumerate(opens)
                    if o.get("type") == "window"
                    and (o.get("area_sqm") or 0.0) < 0.3]
        qual = [i for i, o in enumerate(opens)
                if o.get("type") == "window"
                and (o.get("area_sqm") or 0.0) >= 0.3]
        order = sub_qual + qual
        to_drop_indices = sorted(order[:drops_needed], reverse=True)
        if to_drop_indices:
            for i in to_drop_indices:
                del opens[i]
            new_count = sum(1 for o in opens if o.get("type") == "window")
            if new_count < bathroom_count:  # guard: only manifest if real
                violations.append(_violation(
                    category="ventilation_light",
                    rule_id="VL-BATH-WINDOW",
                    target="bathrooms",
                    original_value=win_count_now,
                    mutated_value=new_count,
                    threshold=bathroom_count,
                    description=(
                        f"Dropped {len(to_drop_indices)} window(s): now {new_count} "
                        f"window(s) for {bathroom_count} bathroom(s)."
                    ),
                ))

    return plan, violations


# =====================================================================
# 3. FIRE SAFETY & EGRESS MUTATIONS
# =====================================================================

def mutate_remove_front_door(
    plan: dict,
    rng: random.Random,
) -> Tuple[dict, List[dict]]:
    """Remove the front door entirely — critical egress violation.

    Scrubs the front_door entries from BOTH the derived `egress` block
    (front_door_count, front_door_widths_m) and the upstream `openings`
    list. The openings scrub is required so any later rebuild of the
    egress block (e.g., from rescale_dataset.rescale_plan) does not
    resurrect the removed front door.
    """
    plan = copy.deepcopy(plan)
    violations = []

    egress = plan.get("egress", {})
    fd_count = egress.get("front_door_count", 0)

    if fd_count > 0:
        original_widths = egress.get("front_door_widths_m", [])
        egress["front_door_count"] = 0
        egress["front_door_widths_m"] = []
        plan["egress"] = egress

        # Also scrub front_door entries from the openings list so any
        # downstream egress-rebuild step doesn't resurrect them.
        openings = plan.get("openings", [])
        plan["openings"] = [o for o in openings if o.get("type") != "front_door"]

        violations.append(_violation(
            category="fire_safety_egress",
            rule_id="FS-FRONTDOOR",
            target="front_door",
            original_value=fd_count,
            mutated_value=0,
            threshold=1,
            description=f"Removed all {fd_count} front door(s) "
                        f"(original widths: {original_widths})",
        ))

    return plan, violations


def mutate_narrow_doors(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    max_doors: int = 3,
) -> Tuple[dict, List[dict]]:
    """
    Narrow door widths below their respective minimums.

    Front doors (FS-FDWIDTH): threshold 1.0 m (NBC Cl. 4.4.2.4.1(b))
    Interior doors (FS-DOORWIDTH): threshold 0.9 m (design standard)
    """
    plan = copy.deepcopy(plan)
    violations = []

    factor_ranges = {
        "subtle":  (0.75, 0.89),
        "medium":  (0.55, 0.75),
        "obvious": (0.30, 0.55),
    }
    lo, hi = factor_ranges.get(difficulty, (0.55, 0.75))

    egress = plan.get("egress", {})

    # Narrow front doors — threshold is 1.0 m per NBC Cl. 4.4.2.4.1(b)
    FRONT_DOOR_THRESHOLD = 1.0
    fd_widths = egress.get("front_door_widths_m", [])
    for i in range(min(len(fd_widths), max_doors)):
        original = fd_widths[i]
        illegal_width = round(rng.uniform(lo * FRONT_DOOR_THRESHOLD, hi * FRONT_DOOR_THRESHOLD), 2)
        fd_widths[i] = illegal_width
        violations.append(_violation(
            category="fire_safety_egress",
            rule_id="FS-FDWIDTH",
            target=f"front_door_{i}",
            original_value=original,
            mutated_value=illegal_width,
            threshold=FRONT_DOOR_THRESHOLD,
            description=f"Narrowed front door from {original} to {illegal_width} m "
                        f"(minimum: {FRONT_DOOR_THRESHOLD} m)",
        ))

    # Narrow interior doors — threshold is 0.9 m (design standard)
    INTERIOR_DOOR_THRESHOLD = 0.9
    door_widths = egress.get("door_widths_m", [])
    indices = list(range(len(door_widths)))
    rng.shuffle(indices)
    for i in indices[:max_doors]:
        original = door_widths[i]
        illegal_width = round(rng.uniform(lo * INTERIOR_DOOR_THRESHOLD, hi * INTERIOR_DOOR_THRESHOLD), 2)
        door_widths[i] = illegal_width
        violations.append(_violation(
            category="fire_safety_egress",
            rule_id="FS-DOORWIDTH",
            target=f"door_{i}",
            original_value=original,
            mutated_value=illegal_width,
            threshold=INTERIOR_DOOR_THRESHOLD,
            description=f"Narrowed door from {original} to {illegal_width} m "
                        f"(minimum: {INTERIOR_DOOR_THRESHOLD} m)",
        ))

    egress["front_door_widths_m"] = fd_widths
    egress["door_widths_m"] = door_widths
    plan["egress"] = egress

    return plan, violations


def mutate_narrow_stairs(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
) -> Tuple[dict, List[dict]]:
    """Narrow staircases below 1.0 m minimum (NBC Cl. 12.18.1.1)."""
    plan = copy.deepcopy(plan)
    violations = []

    STAIR_THRESHOLD = 1.0  # NBC Part 3, Cl. 12.18.1.1

    factor_ranges = {
        "subtle":  (0.75, 0.89),
        "medium":  (0.50, 0.75),
        "obvious": (0.25, 0.50),
    }
    lo, hi = factor_ranges.get(difficulty, (0.50, 0.75))

    egress = plan.get("egress", {})
    stairs = egress.get("staircases", [])

    for stair in stairs:
        original = stair["min_dim_m"]
        illegal = round(STAIR_THRESHOLD * rng.uniform(lo, hi), 2)
        stair["min_dim_m"] = illegal
        violations.append(_violation(
            category="fire_safety_egress",
            rule_id="FS-STAIRWIDTH",
            target=f"stair_{stair['index']}",
            original_value=original,
            mutated_value=illegal,
            threshold=STAIR_THRESHOLD,
            description=f"Narrowed staircase from {original} to {illegal} m "
                        f"(minimum: {STAIR_THRESHOLD} m)",
        ))

    egress["staircases"] = stairs
    plan["egress"] = egress
    return plan, violations


# =====================================================================
# 4. SETBACK & FAR MUTATIONS
# =====================================================================

def mutate_coverage_far(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
) -> Tuple[dict, List[dict]]:
    """
    Inflate ground coverage above 75% and/or FAR above 2.5.
    """
    plan = copy.deepcopy(plan)
    violations = []

    cf = plan.get("coverage_and_far", {})
    coverage = cf.get("ground_coverage_ratio")
    far = cf.get("far_proxy_single_floor")

    illegal_ranges = {
        "subtle":  (1.01, 1.15),   # just over limit
        "medium":  (1.15, 1.40),
        "obvious": (1.40, 2.00),
    }
    lo, hi = illegal_ranges.get(difficulty, (1.15, 1.40))

    if coverage is not None:
        original_cov = coverage
        # Force coverage above 0.75
        illegal_cov = round(0.75 * rng.uniform(lo, hi), 4)
        illegal_cov = min(illegal_cov, 0.99)  # coverage can't exceed 1.0
        cf["ground_coverage_ratio"] = illegal_cov
        # Adjust footprint to be consistent
        plot_area = cf.get("plot_area_sqm", 100)
        cf["building_footprint_sqm"] = round(illegal_cov * plot_area, 2)

        violations.append(_violation(
            category="setbacks_far",
            rule_id="SF-COVERAGE",
            target="plan",
            original_value=original_cov,
            mutated_value=illegal_cov,
            threshold=0.75,
            description=f"Inflated ground coverage from {original_cov:.2%} to "
                        f"{illegal_cov:.2%} (maximum: 75%)",
        ))

    if far is not None:
        original_far = far
        illegal_far = round(2.5 * rng.uniform(lo, hi), 4)
        cf["far_proxy_single_floor"] = illegal_far

        violations.append(_violation(
            category="setbacks_far",
            rule_id="SF-FAR",
            target="plan",
            original_value=original_far,
            mutated_value=illegal_far,
            threshold=2.5,
            description=f"Inflated FAR from {original_far:.4f} to "
                        f"{illegal_far:.4f} (maximum: 2.5)",
        ))

    plan["coverage_and_far"] = cf
    return plan, violations


# =====================================================================
# Mutation strategies (compose individual mutations)
# =====================================================================

# Registry of all individual mutation functions
MUTATION_REGISTRY = {
    "room_dimensions": [
        ("shrink_rooms", mutate_room_dimensions),
        ("remove_habitable", mutate_remove_habitable_rooms),
        ("distort_ratio", mutate_room_ratio),
        ("shrink_balcony", mutate_balcony_depth),
    ],
    "ventilation_light": [
        ("reduce_ventilation", mutate_ventilation),
        ("remove_bath_windows", mutate_remove_bathroom_windows),
    ],
    "fire_safety_egress": [
        ("remove_front_door", mutate_remove_front_door),
        ("narrow_doors", mutate_narrow_doors),
        ("narrow_stairs", mutate_narrow_stairs),
    ],
    "setbacks_far": [
        ("inflate_coverage_far", mutate_coverage_far),
    ],
}


def mutate_single_category(
    plan: dict,
    category: str,
    rng: random.Random,
    difficulty: str = "medium",
) -> Tuple[dict, List[dict]]:
    """
    Apply ONE random mutation from a specific category.
    Returns (mutated_plan, violations).
    """
    mutations = MUTATION_REGISTRY.get(category, [])
    if not mutations:
        return copy.deepcopy(plan), []

    name, fn = rng.choice(mutations)

    # Call with difficulty where supported
    import inspect
    sig = inspect.signature(fn)
    kwargs = {"plan": plan, "rng": rng}
    if "difficulty" in sig.parameters:
        kwargs["difficulty"] = difficulty

    return fn(**kwargs)


def mutate_multi_category(
    plan: dict,
    categories: List[str],
    rng: random.Random,
    difficulty: str = "medium",
    n_violations: int = 2,
) -> Tuple[dict, List[dict]]:
    """
    Stack multiple violations from different categories onto one plan.

    Categories are sampled WITHOUT replacement: applying the same mutation
    family twice on one plan would overwrite the first mutation's target
    field with the second's value, leaving the first manifest entry
    pointing at a stale value (a "zombie" mutation). Sampling without
    replacement guarantees each category is applied at most once per plan,
    so mutated values stay consistent with the manifest.

    The cap is len(categories): asking for more violations than available
    categories silently yields one mutation per category. Each individual
    mutation function (e.g., mutate_room_dimensions) may still emit
    multiple violation records if it targets multiple rooms in one call.
    """
    all_violations = []
    mutated = copy.deepcopy(plan)

    k = min(n_violations, len(categories))
    chosen_cats = rng.sample(categories, k)

    for cat in chosen_cats:
        mutated, viols = mutate_single_category(mutated, cat, rng, difficulty)
        all_violations.extend(viols)

    return mutated, all_violations


def mutate_plan_random(
    plan: dict,
    rng: random.Random,
    difficulty: str = "medium",
    min_violations: int = 1,
    max_violations: int = 4,
    _max_attempts: int = 20,
) -> Tuple[dict, List[dict]]:
    """
    Apply a random number of violations across random categories.
    The 'kitchen sink' mutation — used for realistic adversarial testing.

    Includes a retry loop: if the first attempt produces fewer than
    `min_violations` actual mutations (because the chosen mutation
    targets didn't exist in the plan), we retry with a fresh random
    draw. After `_max_attempts` we fall back to guaranteed mutations
    (room dimension shrinking + coverage inflation) which always succeed
    on well-formed plans.
    """
    all_categories = list(MUTATION_REGISTRY.keys())

    for attempt in range(_max_attempts):
        n = rng.randint(min_violations, max_violations)
        mutated, violations = mutate_multi_category(
            plan, all_categories, rng, difficulty, n,
        )
        if len(violations) >= min_violations:
            return mutated, violations

    # ── Fallback: use mutations that are guaranteed to produce violations ──
    # mutate_room_dimensions always works if there are rooms with known types,
    # and mutate_coverage_far always works if coverage_and_far has values.
    mutated = copy.deepcopy(plan)
    all_violations: List[dict] = []

    # Try room dimensions first (most plans have rooms)
    mutated, viols = mutate_room_dimensions(mutated, rng, difficulty=difficulty, max_rooms=3)
    all_violations.extend(viols)

    # Try coverage/FAR inflation
    if len(all_violations) < min_violations:
        mutated, viols = mutate_coverage_far(mutated, rng, difficulty=difficulty)
        all_violations.extend(viols)

    # Try ventilation
    if len(all_violations) < min_violations:
        mutated, viols = mutate_ventilation(mutated, rng, difficulty=difficulty, max_rooms=3)
        all_violations.extend(viols)

    # Try narrowing doors
    if len(all_violations) < min_violations:
        mutated, viols = mutate_narrow_doors(mutated, rng, difficulty=difficulty, max_doors=3)
        all_violations.extend(viols)

    return mutated, all_violations


# =====================================================================
# Batch mutation — create a mixed legal/illegal dataset
# =====================================================================

def create_mixed_dataset(
    plans: List[dict],
    illegal_ratio: float = 0.5,
    difficulty: str = "medium",
    seed: int = 42,
    min_violations: int = 1,
    max_violations: int = 3,
) -> List[Dict[str, Any]]:
    """
    Take a list of structured plans and produce a mixed dataset where
    `illegal_ratio` fraction have injected violations.

    Returns a list of dicts:
      {
        "plan": <structured plan dict>,
        "is_illegal": True/False,
        "mutations_applied": [...],  # list of violation records
        "original_plan_id": <id>,
        "difficulty": "subtle"|"medium"|"obvious",
      }

    The plans are shuffled so the LLM can't guess by position.
    """
    rng = random.Random(seed)
    n = len(plans)
    n_illegal = int(n * illegal_ratio)
    n_legal = n - n_illegal

    # Randomly assign which plans become illegal
    indices = list(range(n))
    rng.shuffle(indices)
    illegal_indices = set(indices[:n_illegal])

    dataset = []
    for i, plan in enumerate(plans):
        original_id = plan.get("plan_id", i)

        if i in illegal_indices:
            mutated, violations = mutate_plan_random(
                plan, rng,
                difficulty=difficulty,
                min_violations=min_violations,
                max_violations=max_violations,
                _max_attempts=20,
            )
            dataset.append({
                "plan": mutated,
                "is_illegal": True,
                "mutations_applied": violations,
                "original_plan_id": original_id,
                "difficulty": difficulty,
                "n_violations_injected": len(violations),
            })
        else:
            dataset.append({
                "plan": copy.deepcopy(plan),
                "is_illegal": False,
                "mutations_applied": [],
                "original_plan_id": original_id,
                "difficulty": None,
                "n_violations_injected": 0,
            })

    # Shuffle so position doesn't leak the label
    rng.shuffle(dataset)
    return dataset


def create_difficulty_sweep(
    plans: List[dict],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Create a dataset with three difficulty tiers:
      - 1/3 subtle violations (barely below threshold)
      - 1/3 medium violations
      - 1/3 obvious violations

    Plus an equal number of clean/legal plans.
    Useful for measuring LLM sensitivity to violation severity.
    """
    rng = random.Random(seed)
    n = len(plans)
    per_tier = n // 6  # 3 illegal tiers + same count legal = 6 buckets
    remainder = n - (per_tier * 6)

    dataset = []
    idx = 0

    for difficulty in ["subtle", "medium", "obvious"]:
        # Illegal plans at this difficulty
        for _ in range(per_tier):
            if idx >= n:
                break
            mutated, violations = mutate_plan_random(
                plans[idx], rng, difficulty=difficulty,
                min_violations=1, max_violations=3,
            )
            dataset.append({
                "plan": mutated,
                "is_illegal": True,
                "mutations_applied": violations,
                "original_plan_id": plans[idx].get("plan_id", idx),
                "difficulty": difficulty,
                "n_violations_injected": len(violations),
            })
            idx += 1

        # Matching legal plans
        for _ in range(per_tier):
            if idx >= n:
                break
            dataset.append({
                "plan": copy.deepcopy(plans[idx]),
                "is_illegal": False,
                "mutations_applied": [],
                "original_plan_id": plans[idx].get("plan_id", idx),
                "difficulty": None,
                "n_violations_injected": 0,
            })
            idx += 1

    # Any remainder goes as legal
    while idx < n:
        dataset.append({
            "plan": copy.deepcopy(plans[idx]),
            "is_illegal": False,
            "mutations_applied": [],
            "original_plan_id": plans[idx].get("plan_id", idx),
            "difficulty": None,
            "n_violations_injected": 0,
        })
        idx += 1

    rng.shuffle(dataset)
    return dataset


# =====================================================================
# Paper-ready split: 300 legal + 100 subtle + 100 medium + 100 obvious
# =====================================================================

def create_paper_dataset(
    plans: List[dict],
    n_legal: int = 300,
    n_subtle: int = 100,
    n_medium: int = 100,
    n_obvious: int = 100,
    min_violations: int = 1,
    max_violations: int = 3,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Create the recommended paper-ready dataset with explicit control
    over how many plans go into each split.

    Default split: 300 legal + 100 subtle + 100 medium + 100 obvious = 600

    The source plans are randomly shuffled and assigned to splits.
    Each illegal plan gets 1-3 violations drawn from all four NBC
    categories. Final dataset is shuffled so position leaks nothing.

    Args:
        plans:          source structured plans (need at least n_legal + n_subtle + n_medium + n_obvious)
        n_legal:        number of unmodified (clean) plans
        n_subtle:       number of plans with subtle violations (80-99% of threshold)
        n_medium:       number of plans with medium violations (50-80%)
        n_obvious:      number of plans with obvious violations (10-50%)
        min_violations: minimum violations injected per illegal plan
        max_violations: maximum violations injected per illegal plan
        seed:           random seed for reproducibility

    Returns:
        List of dataset entries, each with:
          plan, is_illegal, mutations_applied, original_plan_id,
          difficulty, n_violations_injected, split
    """
    rng = random.Random(seed)
    total_needed = n_legal + n_subtle + n_medium + n_obvious

    if len(plans) < total_needed:
        raise ValueError(
            f"Need at least {total_needed} source plans, got {len(plans)}. "
            f"Increase --sample or reduce split sizes."
        )

    # Shuffle source plans to avoid ordering bias
    indices = list(range(len(plans)))
    rng.shuffle(indices)

    dataset = []
    idx = 0

    # ── Legal (clean) plans ───────────────────────────────────────────
    for _ in range(n_legal):
        plan = plans[indices[idx]]
        dataset.append({
            "plan": copy.deepcopy(plan),
            "is_illegal": False,
            "mutations_applied": [],
            "original_plan_id": plan.get("plan_id", indices[idx]),
            "difficulty": None,
            "n_violations_injected": 0,
            "split": "legal",
        })
        idx += 1

    # ── Illegal plans by difficulty tier ──────────────────────────────
    tier_configs = [
        ("subtle",  n_subtle),
        ("medium",  n_medium),
        ("obvious", n_obvious),
    ]

    for difficulty, count in tier_configs:
        for _ in range(count):
            plan = plans[indices[idx]]
            mutated, violations = mutate_plan_random(
                plan, rng,
                difficulty=difficulty,
                min_violations=min_violations,
                max_violations=max_violations,
            )
            if len(violations) < min_violations:
                import warnings
                warnings.warn(
                    f"Plan {plan.get('plan_id', indices[idx])} at difficulty "
                    f"'{difficulty}' only got {len(violations)} violations "
                    f"(wanted >= {min_violations}). The plan may lack "
                    f"mutable fields (rooms, doors, windows, coverage)."
                )
            dataset.append({
                "plan": mutated,
                "is_illegal": True,
                "mutations_applied": violations,
                "original_plan_id": plan.get("plan_id", indices[idx]),
                "difficulty": difficulty,
                "n_violations_injected": len(violations),
                "split": f"illegal_{difficulty}",
            })
            idx += 1

    # ── Shuffle final dataset ─────────────────────────────────────────
    rng.shuffle(dataset)

    return dataset


def get_paper_dataset_stats(dataset: List[dict]) -> Dict[str, Any]:
    """
    Compute and return summary statistics for a paper dataset.
    Useful for the methodology section of the paper.
    """
    from collections import Counter

    total = len(dataset)
    n_legal = sum(1 for d in dataset if not d["is_illegal"])
    n_illegal = total - n_legal
    total_mutations = sum(d["n_violations_injected"] for d in dataset)

    # By difficulty
    by_difficulty = Counter(
        d["difficulty"] for d in dataset if d["is_illegal"]
    )

    # By split label
    by_split = Counter(d.get("split", "unknown") for d in dataset)

    # Mutation category distribution
    cat_counts = Counter()
    rule_counts = Counter()
    for d in dataset:
        for m in d["mutations_applied"]:
            cat_counts[m["category"]] += 1
            rule_counts[m["rule_id"]] += 1

    # Violations per illegal plan
    illegal_plans = [d for d in dataset if d["is_illegal"]]
    viol_counts = [d["n_violations_injected"] for d in illegal_plans]
    avg_violations = sum(viol_counts) / len(viol_counts) if viol_counts else 0

    return {
        "total_plans": total,
        "legal_plans": n_legal,
        "illegal_plans": n_illegal,
        "illegal_ratio": round(n_illegal / total, 4) if total > 0 else 0,
        "total_mutations_injected": total_mutations,
        "avg_violations_per_illegal_plan": round(avg_violations, 2),
        "min_violations_per_plan": min(viol_counts) if viol_counts else 0,
        "max_violations_per_plan": max(viol_counts) if viol_counts else 0,
        "by_difficulty": dict(by_difficulty),
        "by_split": dict(by_split),
        "mutations_by_category": dict(cat_counts.most_common()),
        "mutations_by_rule": dict(rule_counts.most_common()),
    }
