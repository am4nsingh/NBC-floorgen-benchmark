"""
Prompt templates for floor plan generation.

Five prompting strategies are supported:

    zero_shot         - minimal task description + JSON schema
    rule_grounded     - schema + explicit NBC thresholds + CRITICAL warnings
                        on the stubborn rules (SF-COVERAGE, VL-BATH-WINDOW)
    few_shot          - rule_grounded + 1-2 compliant exemplar plans
    chain_of_thought  - rule_grounded + explicit '## Reasoning' section
                        before the '## JSON:' block
    code_gen          - ask the LLM to emit a Python function that returns
                        the plan dict
    rooms_only        - minimal prompt asking for just the rooms list;
                        used by two-stage generation (deterministic fill
                        happens in nbc_benchmark.generation.deterministic)

All builders return a (system_prompt, user_prompt) tuple.
"""

from __future__ import annotations

from typing import Tuple

from nbc_benchmark.generation.specs import Spec


PROMPT_STYLES = (
    "zero_shot", "rule_grounded", "few_shot",
    "chain_of_thought", "code_gen", "rooms_only",
)


# --------------------------------------------------------------------------
# Shared pieces - schema, thresholds, critical warnings
# --------------------------------------------------------------------------

SCHEMA_DESCRIPTION = """\
Return ONE JSON object with EXACTLY these top-level keys:

{
  "rooms": [
    {"room_type": "living|bedroom|bathroom|kitchen|balcony|storage|stair|veranda|corridor",
     "room_index": <int, 0-based within type>,
     "area_sqm": <float>,
     "min_dim_m": <float>,          // the SHORTER horizontal side
     "width_m": <float>,            // one horizontal dimension
     "depth_m": <float>,            // the other horizontal dimension (plan-view depth, NOT ceiling height)
     "ceiling_height_m": <float>}   // floor-to-ceiling height in metres
  ],
  "ventilation": [
    {"room_type": "<type>",
     "room_index": <int>,
     "room_area_sqm": <float>,
     "window_opening_area_sqm": <float>,
     "ventilation_ratio": <float, = window_opening_area_sqm / room_area_sqm>}
  ],
  "egress": {
    "front_door_count": <int>,
    "front_door_widths_m": [<float>, ...],
    "front_door_heights_m": [<float>, ...],   // door height in metres
    "door_widths_m": [<float>, ...],          // interior door widths
    "staircase_count": <int>,
    "staircases": [                            // one entry per staircase (empty [] if single-floor)
      {"index": <int>,
       "min_dim_m": <float>,                   // staircase clear width
       "tread_depth_mm": <int>,                // tread depth in mm
       "riser_height_mm": <int>,               // riser height in mm
       "risers_per_flight": <int>,             // risers per flight
       "headroom_m": <float>}                  // vertical clearance above treads
    ]
  },
  "coverage_and_far": {
    "building_footprint_sqm": <float>,         // sum of room areas OR outer footprint
    "plot_area_sqm": <float>,
    "ground_coverage_ratio": <float, = footprint / plot_area>,
    "far_proxy_single_floor": <float, same as coverage for single-floor>
  },
  "openings": [
    {"type": "door|window|front_door", "area_sqm": <float>, "width_m": <float>,
     "height_m": <float>}                      // height_m required for door/front_door openings
  ]
}

CRITICAL RULES:
  - Emit ONLY the JSON object. No markdown fences, no explanation, no comments.
  - Every field must be present. Use empty lists [] when nothing applies.
  - room_index is 0-based within each room_type (bedroom 0, bedroom 1, ...).
  - ventilation entries must exist for every living/bedroom/kitchen room.
  - numbers are plain floats; do not use strings or units.
  - depth_m is a HORIZONTAL plan-view dimension, NOT ceiling height.
    ceiling_height_m is the vertical floor-to-ceiling distance.
  - If your design has corridors, include them as rooms with room_type="corridor".
"""


NBC_THRESHOLDS = """\
NBC 2016 REQUIREMENTS THIS PLAN MUST SATISFY (28 rules):

Room dimensions (Part 3, Clause 8):
  * Living room:    area >= 9.5 m2,  min width >= 2.4 m
  * Bedroom (1st):  area >= 9.5 m2,  min width >= 2.4 m
  * Bedroom (2nd+): area >= 7.5 m2,  min width >= 2.1 m
  * Kitchen:        area >= 5.0 m2,  min width >= 1.8 m
  * Bathroom (combined bath+WC): area >= 2.8 m2,  min width >= 1.2 m  (NBC Cl. 12.4.2)
  * Storage/store room: area >= 3.0 m2,  min width >= 1.0 m  (NBC Cl. 12.7.2)
  * Balcony (if present): min_dim_m >= 0.9 m (usable depth)
  * Room aspect ratio: max(width_m, depth_m) / min_dim_m <= 2.5 for living/bedroom/kitchen
  * Ceiling heights: habitable rooms & kitchen >= 2.75 m; bathroom >= 2.2 m  (Cl. 12.2.1, 12.4.1)

Ventilation & light (Part 3, Clause 9):
  * Every living/bedroom/kitchen: window_opening_area >= 0.10 x room_area
  * Kitchen ventilation must be 25% more: ventilation_ratio >= 0.125  (Cl. 12.3.3(d))
  * Every bathroom must have at least one window in openings[] with area_sqm >= 0.3 m2
  * Number of windows with area_sqm >= 0.3 m2 in openings[] must be >= number of bathrooms

Fire safety & egress (Part 4):
  * At least one front door, width >= 1.0 m (NBC Cl. 4.4.2.4.1(b))
  * All door heights >= 2.0 m (NBC Cl. 4.4.2.4.1(a))
  * All interior doors >= 0.9 m wide (design standard)
  * Any staircase width >= 1.0 m (NBC Cl. 12.18.1.1, low-rise residential)
  * Staircase width >= 1.25 m if building is multi-story (implied FAR > 1.0)
  * Stair tread depth >= 250 mm (NBC Cl. 12.18.1.2)
  * Stair riser height <= 190 mm (NBC Cl. 12.18.1.3)
  * Maximum 12 risers per flight (NBC Cl. 12.18.1.3)
  * Staircase headroom >= 2.2 m (NBC Cl. 12.18.2)
  * Corridor/passage width >= 1.0 m (NBC Cl. 12.19) -- include corridors as room_type="corridor"

Coverage & FAR (Part 3, Development Control -- typical residential):
  * Ground coverage ratio <= 0.75
  * Floor Area Ratio <= 2.5
  * building_footprint_sqm >= 90% of (sum of living + bedroom + kitchen + bathroom + storage areas)
"""


# Warnings targeting the failure modes that empirically survive
# rule_grounded prompting. These cover the seven NBC checks where LLMs
# most often slip even after seeing the threshold table -- coverage,
# bathroom windows, ventilation ratio, room width/min_dim semantics,
# aspect ratio, and footprint consistency.
CRITICAL_WARNINGS = """\
CRITICAL WARNINGS -- the most common NBC violation modes:

  1. COVERAGE RATIO: building_footprint_sqm MUST be STRICTLY LESS than
     0.75 x plot_area_sqm. Do NOT set footprint equal to plot area.
     A plot needs setbacks on every side -- use at most 70% of plot area
     for the building footprint.

  2. BATHROOM WINDOWS: every bathroom in rooms[] MUST have a matching
     "window" entry in openings[] with area_sqm >= 0.3 m2. Count your
     bathrooms, then count your qualifying windows (area >= 0.3 m2) --
     the qualifying-window count must be >= bathroom count. A window
     with area_sqm = 0.2 does NOT count.

  3. VENTILATION RATIO: for every living/bedroom/kitchen, compute
     window_opening_area_sqm / room_area_sqm and confirm it is >= 0.10.
     Budget at least 12% (0.12) to leave margin.

  4. ROOM WIDTH: min_dim_m is the SHORTER side of the room. A 3 m x 4 m
     room has min_dim_m = 3.0. Long thin rooms (e.g. 1.5 m x 7 m) fail
     the min-width rule even though they meet the area rule.

  5. ROOM ASPECT RATIO: for living/bedroom/kitchen rooms, the ratio
     max(width_m, depth_m) / min_dim_m must be <= 2.5. A 2 m x 6 m
     kitchen has ratio 3.0 -- fails even though area is 12 m2. Keep
     rooms proportionate.

  6. FOOTPRINT CONSISTENCY: building_footprint_sqm must be >= 90% of the
     sum of enclosed room areas (living + bedrooms + kitchen + bathrooms
     + storage). If your rooms total 38 m2, footprint must be >= 34.2 m2.
     Do not report a footprint smaller than your rooms imply.

  7. STAIRCASES (multi-story only): if the implied FAR (sum of room
     areas / plot area) > 1.0, every staircase width MUST be >= 1.25 m,
     not just 1.0 m. Single-floor plans (FAR <= 1.0) keep the 1.0 m
     threshold. Add staircases to rooms[] only when the design needs
     more than one floor.

  8. CEILING HEIGHT: ceiling_height_m is the VERTICAL floor-to-ceiling
     distance. Do NOT confuse with depth_m (a horizontal dimension).
     Habitable rooms and kitchens need >= 2.75 m. Bathrooms need >= 2.2 m.
     Use 2.85 for habitable rooms and 2.4 for bathrooms (safe margins).

  9. BATHROOM AREA: combined bath+WC requires area >= 2.8 m2. The old
     1.8 m2 applies only to bath-only units. All generated bathrooms
     should be treated as combined -- use >= 3.0 m2 for safe margin.

 10. STAIR GEOMETRY (when staircases are present): tread_depth_mm >= 250,
     riser_height_mm <= 190, risers_per_flight <= 12, headroom_m >= 2.2.
     Use tread=260, riser=180, risers=11, headroom=2.3 for margin.

 11. DOOR HEIGHTS: every door (front and interior) must have height >= 2.0 m.
     Include height_m in openings[] for door/front_door entries.
     Use 2.1 m for safe margin.
"""


# --------------------------------------------------------------------------
# Compliant exemplar plans for few-shot
# --------------------------------------------------------------------------

# These are hand-crafted examples that satisfy every NBC 2016 rule.
# Used by the few_shot prompt style; verified by running evaluate_plan()
# on them in the smoke test.

EXEMPLAR_1BHK = {
    "rooms": [
        {"room_type": "living",   "room_index": 0, "area_sqm": 14.0, "min_dim_m": 3.0, "width_m": 3.5, "depth_m": 4.0, "ceiling_height_m": 2.85},
        {"room_type": "bedroom",  "room_index": 0, "area_sqm": 11.0, "min_dim_m": 2.8, "width_m": 3.0, "depth_m": 3.7, "ceiling_height_m": 2.85},
        {"room_type": "kitchen",  "room_index": 0, "area_sqm": 6.0,  "min_dim_m": 2.0, "width_m": 3.0, "depth_m": 2.0, "ceiling_height_m": 2.85},
        {"room_type": "bathroom", "room_index": 0, "area_sqm": 3.0,  "min_dim_m": 1.5, "width_m": 1.5, "depth_m": 2.0, "ceiling_height_m": 2.4},
    ],
    "ventilation": [
        {"room_type": "living",  "room_index": 0, "room_area_sqm": 14.0, "window_opening_area_sqm": 1.8, "ventilation_ratio": 0.129},
        {"room_type": "bedroom", "room_index": 0, "room_area_sqm": 11.0, "window_opening_area_sqm": 1.5, "ventilation_ratio": 0.136},
        {"room_type": "kitchen", "room_index": 0, "room_area_sqm": 6.0,  "window_opening_area_sqm": 0.8, "ventilation_ratio": 0.133},
    ],
    "egress": {
        "front_door_count": 1,
        "front_door_widths_m": [1.0],
        "front_door_heights_m": [2.1],
        "door_widths_m": [0.92, 0.92, 0.92],
        "staircase_count": 0,
        "staircases": [],
    },
    "coverage_and_far": {
        "building_footprint_sqm": 34.0,
        "plot_area_sqm": 54.0,
        "ground_coverage_ratio": 0.630,
        "far_proxy_single_floor": 0.630,
    },
    "openings": [
        {"type": "front_door", "area_sqm": 2.0, "width_m": 1.0, "height_m": 2.1},
        {"type": "window",     "area_sqm": 1.8, "width_m": 1.2},
        {"type": "window",     "area_sqm": 1.5, "width_m": 1.0},
        {"type": "window",     "area_sqm": 0.8, "width_m": 0.6},
        {"type": "window",     "area_sqm": 0.5, "width_m": 0.5},
    ],
}


EXEMPLAR_2BHK = {
    "rooms": [
        {"room_type": "living",   "room_index": 0, "area_sqm": 18.0, "min_dim_m": 3.5, "width_m": 4.0, "depth_m": 4.5, "ceiling_height_m": 2.85},
        {"room_type": "bedroom",  "room_index": 0, "area_sqm": 12.0, "min_dim_m": 3.0, "width_m": 3.0, "depth_m": 4.0, "ceiling_height_m": 2.85},
        {"room_type": "bedroom",  "room_index": 1, "area_sqm": 10.0, "min_dim_m": 2.8, "width_m": 3.0, "depth_m": 3.3, "ceiling_height_m": 2.85},
        {"room_type": "kitchen",  "room_index": 0, "area_sqm": 7.0,  "min_dim_m": 2.2, "width_m": 3.0, "depth_m": 2.3, "ceiling_height_m": 2.85},
        {"room_type": "bathroom", "room_index": 0, "area_sqm": 3.0,  "min_dim_m": 1.5, "width_m": 1.5, "depth_m": 2.0, "ceiling_height_m": 2.4},
        {"room_type": "bathroom", "room_index": 1, "area_sqm": 2.8,  "min_dim_m": 1.2, "width_m": 1.4, "depth_m": 2.0, "ceiling_height_m": 2.4},
    ],
    "ventilation": [
        {"room_type": "living",  "room_index": 0, "room_area_sqm": 18.0, "window_opening_area_sqm": 2.3, "ventilation_ratio": 0.128},
        {"room_type": "bedroom", "room_index": 0, "room_area_sqm": 12.0, "window_opening_area_sqm": 1.5, "ventilation_ratio": 0.125},
        {"room_type": "bedroom", "room_index": 1, "room_area_sqm": 10.0, "window_opening_area_sqm": 1.3, "ventilation_ratio": 0.130},
        {"room_type": "kitchen", "room_index": 0, "room_area_sqm": 7.0,  "window_opening_area_sqm": 0.9, "ventilation_ratio": 0.129},
    ],
    "egress": {
        "front_door_count": 1,
        "front_door_widths_m": [1.0],
        "front_door_heights_m": [2.1],
        "door_widths_m": [0.92, 0.92, 0.92, 0.92, 0.92],
        "staircase_count": 0,
        "staircases": [],
    },
    "coverage_and_far": {
        "building_footprint_sqm": 52.8,
        "plot_area_sqm": 108.0,
        "ground_coverage_ratio": 0.489,
        "far_proxy_single_floor": 0.489,
    },
    "openings": [
        {"type": "front_door", "area_sqm": 2.1, "width_m": 1.0, "height_m": 2.1},
        {"type": "window",     "area_sqm": 2.3, "width_m": 1.5},
        {"type": "window",     "area_sqm": 1.5, "width_m": 1.2},
        {"type": "window",     "area_sqm": 1.3, "width_m": 1.0},
        {"type": "window",     "area_sqm": 0.9, "width_m": 0.8},
        {"type": "window",     "area_sqm": 0.5, "width_m": 0.5},
        {"type": "window",     "area_sqm": 0.4, "width_m": 0.5},
    ],
}


def _exemplar_for(spec: Spec) -> dict:
    """Pick the exemplar most similar to the spec's unit type."""
    if spec.unit_type == "1BHK" or spec.unit_type == "studio":
        return EXEMPLAR_1BHK
    return EXEMPLAR_2BHK


# --------------------------------------------------------------------------
# Prompt builders
# --------------------------------------------------------------------------

_SYSTEM_JSON = (
    "You are a residential architect generating NBC-compliant floor plans in India. "
    "You output ONLY valid JSON. No markdown, no prose, no code fences."
)

_SYSTEM_JSON_WITH_REASONING = (
    "You are a residential architect generating NBC-compliant floor plans in India. "
    "You think step-by-step through NBC requirements, then output the plan JSON. "
    "Follow the response format exactly."
)

_SYSTEM_CODE = (
    "You are a residential architect and Python programmer. "
    "You output ONLY a Python function. No markdown, no prose."
)


def _user_header(spec: Spec) -> str:
    return (
        f"Design a residential floor plan.\n"
        f"  Plot size:  {spec.plot_width_m} m x {spec.plot_depth_m} m "
        f"(= {spec.plot_area_sqm} m2)\n"
        f"  Unit type:  {spec.unit_type}\n"
        f"  Required rooms: {spec.room_requirements_str()}\n"
    )


def build_zero_shot(spec: Spec) -> Tuple[str, str]:
    system = _SYSTEM_JSON
    user = _user_header(spec) + "\n" + SCHEMA_DESCRIPTION
    return system, user


def build_rule_grounded(spec: Spec) -> Tuple[str, str]:
    system = _SYSTEM_JSON
    user = (
        _user_header(spec)
        + "\n" + NBC_THRESHOLDS
        + "\n" + CRITICAL_WARNINGS
        + "\n" + SCHEMA_DESCRIPTION
        + "\nYour plan MUST satisfy every threshold above. "
          "Double-check every numeric constraint before emitting the JSON."
    )
    return system, user


def build_few_shot(spec: Spec) -> Tuple[str, str]:
    """Rule-grounded + one fully-compliant exemplar close to the target unit type."""
    import json

    exemplar = _exemplar_for(spec)
    exemplar_json = json.dumps(exemplar, indent=2)

    system = _SYSTEM_JSON
    user = (
        _user_header(spec)
        + "\n" + NBC_THRESHOLDS
        + "\n" + CRITICAL_WARNINGS
        + "\n"
        + "EXAMPLE of a fully NBC-compliant plan (a similar but different spec):\n"
        + "```json\n" + exemplar_json + "\n```\n\n"
        + "Now generate a plan for the target spec above, following the same\n"
          "pattern and satisfying every NBC rule.\n\n"
        + SCHEMA_DESCRIPTION
    )
    return system, user


def build_chain_of_thought(spec: Spec) -> Tuple[str, str]:
    """
    Two-section output: the model first reasons about each NBC constraint
    in a '## Reasoning' block, then emits the final plan after '## JSON:'.

    The parser extracts the JSON *after* the '## JSON:' marker; reasoning
    is logged for analysis but ignored when scoring.
    """
    system = _SYSTEM_JSON_WITH_REASONING
    user = (
        _user_header(spec)
        + "\n" + NBC_THRESHOLDS
        + "\n" + CRITICAL_WARNINGS
        + "\n"
        + "FORMAT: produce two sections exactly in this order:\n\n"
        + "## Reasoning\n"
        + "Work through the NBC constraints step by step:\n"
        + "  1. Plot area and available footprint after 25% setback.\n"
        + "  2. Total area each required room needs (list them).\n"
        + "  3. Window area each habitable room needs (>= 12% of floor area).\n"
        + "  4. Which rooms have the tightest constraints.\n\n"
        + "## JSON:\n"
        + "Then emit the final plan on ONE line or with indentation; "
          "no prose after the JSON.\n\n"
        + SCHEMA_DESCRIPTION
    )
    return system, user


def build_code_gen(spec: Spec) -> Tuple[str, str]:
    system = _SYSTEM_CODE
    user = (
        _user_header(spec)
        + "\n" + NBC_THRESHOLDS
        + "\n" + CRITICAL_WARNINGS
        + "\n"
        + "Write a Python function `create_floor_plan()` that takes no arguments "
          "and returns a dict with the following structure:\n\n"
        + SCHEMA_DESCRIPTION
        + "\n"
        + "Return ONLY the function definition. No imports. No top-level statements. "
          "No explanation."
    )
    return system, user


def build_rooms_only(spec: Spec) -> Tuple[str, str]:
    """
    Stage-1 prompt for two-stage generation.

    Asks the model for ONLY the `rooms` array -- nothing else. Stage 2
    fills ventilation / egress / openings / coverage deterministically.

    Keeps all design-quality constraints (room count, area/width floors,
    min_dim_m semantics, coverage cap). Drops only the arithmetic-heavy
    sections (ventilation ratios, coverage ratio, openings) that stage 2
    computes deterministically.
    """
    budget = round(0.70 * spec.plot_area_sqm, 1)

    system = (
        "You are a residential architect generating NBC-compliant floor plans in India. "
        "You output ONLY valid JSON with a single 'rooms' array -- no other keys, "
        "no markdown, no prose."
    )
    user = (
        _user_header(spec)
        + "\n"
        + "STAGE 1 OF 2: emit the rooms array only. The rest of the plan "
          "(ventilation, doors, coverage) will be filled deterministically.\n\n"
        + "Return EXACTLY this JSON shape (and nothing else):\n"
        + "{\n"
          '  "rooms": [\n'
          '    {"room_type": "living|bedroom|bathroom|kitchen",\n'
          '     "room_index": <int, 0-based WITHIN TYPE>,\n'
          '     "area_sqm": <float>,\n'
          '     "min_dim_m": <float>,\n'
          '     "width_m": <float>,\n'
          '     "depth_m": <float>,\n'
          '     "ceiling_height_m": <float>}\n'
          "  ]\n"
          "}\n\n"
        + "NOTE: depth_m is a horizontal plan-view dimension (NOT ceiling height).\n"
          "      ceiling_height_m is the vertical floor-to-ceiling distance.\n\n"
        + "ROOM COUNT (match the spec exactly -- do NOT add extras):\n"
        + f"  Required rooms: {spec.room_requirements_str()}\n"
        + "  Generate one entry per required room. No extras, no missing rooms.\n\n"
        + "ROOM_INDEX is 0-based WITHIN EACH ROOM_TYPE -- NOT a global counter.\n"
        + "  Correct:  living[0], bedroom[0], bedroom[1], kitchen[0], bathroom[0]\n"
        + "  WRONG:    living[0], bedroom[1], bedroom[2], kitchen[3], bathroom[4]\n\n"
        + "NBC ROOM DIMENSION FLOORS (every room MUST satisfy these):\n"
        + "  * Living room:       area >= 9.5 m2,  min_dim_m >= 2.4 m\n"
        + "  * Bedroom index 0:   area >= 9.5 m2,  min_dim_m >= 2.4 m   <- FIRST bedroom\n"
        + "  * Bedroom index 1+:  area >= 7.5 m2,  min_dim_m >= 2.1 m\n"
        + "  * Kitchen:           area >= 5.0 m2,  min_dim_m >= 1.8 m\n"
        + "  * Bathroom (combined bath+WC): area >= 2.8 m2,  min_dim_m >= 1.2 m  (NBC Cl. 12.4.2)\n"
        + "  * Balcony (if included): min_dim_m >= 0.9 m\n"
        + "  * Aspect ratio: max(width_m, depth_m) / min_dim_m <= 2.5 for living/bedroom/kitchen\n\n"
        + "min_dim_m IS THE SHORTER SIDE of the room.\n"
        + "  A 3.0 x 4.5 m room has min_dim_m = 3.0 and width_m = 4.5.\n"
        + "  A long-thin 2.0 x 5.0 m bedroom has min_dim_m = 2.0 -- which FAILS\n"
        + "  the 2.4 m first-bedroom minimum even though the area is 10 m2.\n\n"
        + "COVERAGE BUDGET:\n"
        + f"  Sum of area_sqm across all rooms MUST be <= {budget} m2 "
          f"(70% of {spec.plot_area_sqm} m2 plot).\n"
        + "  If the budget is tight, make the first bedroom the full 9.5 m2\n"
        + "  BEFORE adding any second bedroom. Never undersize the first\n"
        + "  bedroom to squeeze in extras.\n\n"
        + "CEILING HEIGHTS (ceiling_height_m is VERTICAL, NOT a plan dimension):\n"
        + "  * Living/bedroom/kitchen: ceiling_height_m >= 2.75 m (use 2.85 for margin)\n"
        + "  * Bathroom: ceiling_height_m >= 2.2 m (use 2.4 for margin)\n\n"
        + "COMMON MISTAKES TO AVOID:\n"
        + "  1. Using room_index as a global counter (0,1,2,3,...) -- it resets\n"
        + "     per room_type. A 1BHK has bedroom[0] only; a 2BHK has\n"
        + "     bedroom[0] and bedroom[1].\n"
        + "  2. Shrinking the first bedroom below 9.5 m2 / 2.4 m to fit\n"
        + "     other rooms inside the coverage budget.\n"
        + "  3. Setting min_dim_m equal to width_m without checking the shorter\n"
        + "     side. They are only equal for square rooms.\n"
        + "  4. Reporting a long-thin room (e.g., 2.0 x 6.0) for a habitable\n"
        + "     room -- its aspect ratio (3.0) violates RD-RATIO.\n"
        + "  5. Confusing depth_m (horizontal plan dimension) with ceiling_height_m\n"
        + "     (vertical floor-to-ceiling distance). These are different fields.\n"
    )
    return system, user


_BUILDERS = {
    "zero_shot":        build_zero_shot,
    "rule_grounded":    build_rule_grounded,
    "few_shot":         build_few_shot,
    "chain_of_thought": build_chain_of_thought,
    "code_gen":         build_code_gen,
    "rooms_only":       build_rooms_only,
}


def build_prompt(spec: Spec, style: str = "zero_shot") -> Tuple[str, str]:
    """Return (system_prompt, user_prompt) for the given style."""
    if style not in _BUILDERS:
        raise ValueError(
            f"Unknown prompt style '{style}'. Choose from: {list(_BUILDERS)}"
        )
    return _BUILDERS[style](spec)


# --------------------------------------------------------------------------
# Correction / self-refinement prompt (used by feedback.py)
# --------------------------------------------------------------------------

def build_correction_user_prompt(
    spec: Spec,
    previous_plan_json: str,
    violations_text: str,
) -> str:
    return (
        _user_header(spec)
        + "\nYour previous plan (below) had NBC violations. "
          "Revise it to fix EVERY violation while keeping the same unit type "
          "and plot size. Do not introduce new violations in other rules.\n\n"
        + "PREVIOUS PLAN:\n"
        + previous_plan_json
        + "\n\nVIOLATIONS TO FIX:\n"
        + violations_text
        + "\n\n"
        + SCHEMA_DESCRIPTION
        + "\nEmit the corrected plan as a single JSON object only."
    )
