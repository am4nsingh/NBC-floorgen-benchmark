"""
Prompt templates for LLM evaluation of floor plans against NBC 2016.

Each prompt feeds the LLM a structured JSON description of a floor plan
and asks it to perform specific NBC compliance checks. The LLM must
return structured JSON responses that can be scored against ground truth.
"""

import json
from typing import Any, Dict, List

# ─────────────────────────────────────────────────────────────────────
# System prompt (shared across all checks)
# ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an NBC 2016 compliance reviewer. You receive structured floor plan data and return ONLY valid JSON — no markdown, no extra text. Read actual values from the data. Do not guess or invent data."""


# ─────────────────────────────────────────────────────────────────────
# Per-category user prompts
# ─────────────────────────────────────────────────────────────────────

def _plan_json_block(plan: dict, compact: bool = False) -> str:
    """Format the plan data as a JSON block for the prompt.

    If compact=True, strip unnecessary fields to reduce token count
    for local models with limited context windows.
    """
    if not compact:
        return json.dumps(plan, indent=2, default=str)

    # Build a minimal representation with only compliance-relevant fields.
    # Field set is the MINIMUM needed to evaluate every active rule in
    # nbc_benchmark.nbc_rules.rules — width/height for RD-RATIO,
    # qualifying_windows for VL-BATH-WINDOW-AREA, footprint_sqm for
    # SF-FOOTPRINT-CONSISTENCY. Removing any of these would re-orphan
    # one of those rules.
    p = plan.get("plan", plan)
    mini = {}

    # Rooms: type, index, area, min_dim, plus width/height (needed for
    # RD-RATIO aspect-ratio computation).
    rooms = []
    for r in p.get("rooms", []):
        entry = {
            "type": r["room_type"],
            "idx": r["room_index"],
            "area": round(r["area_sqm"], 2),
            "min_dim": round(r["min_dim_m"], 2),
        }
        if "width_m" in r:
            entry["width"] = round(r["width_m"], 2)
        if "height_m" in r:
            entry["height"] = round(r["height_m"], 2)
        rooms.append(entry)
    mini["rooms"] = rooms

    # Ventilation: only ratio per room
    vent = []
    for v in p.get("ventilation", []):
        vent.append({
            "room": f"{v['room_type']}_{v['room_index']}",
            "ratio": round(v["ventilation_ratio"], 4),
        })
    mini["ventilation"] = vent

    # Egress: compact
    eg = p.get("egress", {})
    mini["egress"] = {
        "front_doors": eg.get("front_door_count", 0),
        "front_door_widths": [round(w, 2) for w in eg.get("front_door_widths_m", [])],
        "door_widths": [round(w, 2) for w in eg.get("door_widths_m", [])],
        "stair_count": eg.get("staircase_count", 0),
        "stair_widths": [round(s.get("min_dim_m", 0), 2) for s in eg.get("staircases", [])],
    }

    # Coverage & FAR — expose raw footprint too, needed for
    # SF-FOOTPRINT-CONSISTENCY (footprint vs sum of enclosed rooms).
    cf = p.get("coverage_and_far", {})
    mini["coverage_far"] = {
        "coverage": cf.get("ground_coverage_ratio"),
        "far": cf.get("far_proxy_single_floor"),
        "footprint_sqm": cf.get("building_footprint_sqm"),
        "plot_area_sqm": cf.get("plot_area_sqm"),
    }

    # Bathroom window info — expose qualifying-window count separately
    # so VL-BATH-WINDOW-AREA can be evaluated from compact JSON without
    # serialising the full openings list.
    mini["bathroom_count"] = sum(1 for r in p.get("rooms", []) if r["room_type"] == "bathroom")
    openings = p.get("openings", [])
    mini["total_windows"] = sum(1 for o in openings if o.get("type") == "window")
    mini["qualifying_windows"] = sum(
        1 for o in openings
        if o.get("type") == "window" and (o.get("area_sqm") or 0.0) >= 0.3
    )

    return json.dumps(mini, separators=(",", ":"), default=str)


# ─────────────────────────────────────────────────────────────────────
# Violation-detection prompts (for the illegal/mutated plans benchmark)
# ─────────────────────────────────────────────────────────────────────
#
# This module exposes ONLY the two prompt formats used by the violation-
# detection pipeline:
#
#   1. VIOLATION_DETECTION_PROMPT  (single all-at-once "baseline")
#   2. DECOMPOSED_PROMPTS / build_decomposed_violation_prompt
#      (one focused pass per NBC category, each with a worked example)
#
# Earlier per-category and combined prompts (ROOM_DIMENSIONS_PROMPT,
# VENTILATION_LIGHT_PROMPT, FIRE_SAFETY_EGRESS_PROMPT, SETBACKS_FAR_PROMPT,
# CATEGORY_PROMPTS, build_prompt, build_combined_prompt) were removed on
# 2026-05-02 — they belonged to the deprecated "standard mode" benchmark
# path and were never wired into violation detection. If you need a third
# prompting arm, add it here and register it in evaluation/pipeline.py.

VIOLATION_DETECTION_PROMPT = """\
Analyze this residential floor plan for NBC 2016 compliance.

CHECK THESE RULES (use exact rule_id values):
  RD-AREA: living/bedroom1 area>=9.5, bedroom2+ area>=7.5, kitchen area>=5.0, bathroom area>=1.8
  RD-WIDTH: living/bedroom1 min_dim>=2.4, bedroom2+ min_dim>=2.1, kitchen min_dim>=1.8, bathroom min_dim>=1.2
  RD-HABITABLE: at least 1 living room or bedroom must exist
  RD-RATIO: for living/bedroom/kitchen rooms, max(width,height)/min_dim must be <= 2.5
  RD-BALCONY: any balcony room must have min_dim >= 0.9 m
  VL-RATIO: window_area/floor_area >= 0.10 for habitable rooms
  VL-BATH-WINDOW: total_windows >= bathroom_count
  VL-BATH-WINDOW-AREA: qualifying_windows >= bathroom_count (windows with area >= 0.3 m²)
  FS-FRONTDOOR: front door must exist (egress.front_doors >= 1)
  FS-FDWIDTH: EACH width in egress.front_door_widths must be >= 0.9 m
  FS-DOORWIDTH: EACH width in egress.door_widths must be >= 0.9 m
  FS-STAIRWIDTH: EACH width in egress.stair_widths must be >= 0.9 m (only if stair_count > 0)
  FS-STAIRWIDTH-HIGHRISE: if coverage_far.far > 1.0, EACH stair width must be >= 1.25 m
  SF-COVERAGE: coverage_far.coverage <= 0.75
  SF-FAR: coverage_far.far <= 2.5
  SF-FOOTPRINT-CONSISTENCY: coverage_far.footprint_sqm >= 0.9 × sum(area for living+bedroom+kitchen+bathroom+storage rooms)

FIRE-SAFETY CHECKLIST (these are the most missed — apply carefully):
- If egress.front_doors == 0 → add ONE violation with rule_id=FS-FRONTDOOR, target=front_door.
- For each index i in egress.front_door_widths where w < 0.9 → add a violation with rule_id=FS-FDWIDTH, target=front_door_i.
- For each index i in egress.door_widths where w < 0.9 → add a violation with rule_id=FS-DOORWIDTH, target=door_i.
- For each index i in egress.stair_widths where w < 0.9 → add a violation with rule_id=FS-STAIRWIDTH, target=stair_i.
- If coverage_far.far > 1.0: for each index i in egress.stair_widths where w < 1.25 → add FS-STAIRWIDTH-HIGHRISE, target=stair_i.
- Iterate over every element in each list — do not stop at the first one.

ROOM-DIMENSION CHECKLIST:
- For each room with type in (living, bedroom, kitchen): compute ratio = max(width, height) / min_dim. If > 2.5 → RD-RATIO, target=<type>_<idx>, value=ratio, threshold=2.5.
- For each balcony room: if min_dim < 0.9 → RD-BALCONY, target=balcony_<idx>, value=min_dim, threshold=0.9.

VENTILATION + COVERAGE CHECKLIST:
- If qualifying_windows < bathroom_count → ONE VL-BATH-WINDOW-AREA violation, target=bathrooms, value=qualifying_windows, threshold=bathroom_count.
- Compute enclosed_sum = sum of `area` for rooms whose type is one of {living, bedroom, kitchen, bathroom, storage}. If coverage_far.footprint_sqm < 0.9 × enclosed_sum → SF-FOOTPRINT-CONSISTENCY, target=plan, value=footprint_sqm, threshold=round(enclosed_sum*0.9, 2).

RULES:
- Read values directly from the JSON data. Do NOT guess.
- Only report actual violations found in the data.
- Do NOT invent rooms/doors not in the data.
- Missing staircases (stair_count=0) are NOT a violation.
- A plan CAN be fully legal — if every rule passes, return overall_compliant=true with violations_found=[].

TARGET FORMAT: "bedroom_0", "kitchen_0", "door_0", "front_door_0", "stair_0", "plan", "bathrooms", "front_door"

Return JSON:
{{
  "overall_compliant": true/false,
  "violations_found": [
    {{"rule_id":"<ID>","target":"<target>","value":<number>,"threshold":<number>,"compliant":false,"reasoning":"<brief>"}}
  ]
}}

Floor plan data:
```json
{{plan_json}}
```
"""


def build_violation_detection_prompt(plan: dict) -> str:
    """
    Build a prompt specifically designed for the violation-detection
    benchmark (mixed legal/illegal plans). Uses compact JSON to reduce
    token count for local models.
    """
    plan_json = _plan_json_block(plan, compact=True)
    return VIOLATION_DETECTION_PROMPT.replace("{{plan_json}}", plan_json)


# ─────────────────────────────────────────────────────────────────────
# Decomposed violation-detection prompts (one focused pass per category)
# ─────────────────────────────────────────────────────────────────────
#
# These prompts ask the LLM to evaluate ONLY one NBC category at a time,
# with a category-specific few-shot example. Motivation: the all-at-once
# prompt above asks the model to juggle 11 rules across 4 categories in
# a single pass, which is where small local models drop coverage (e.g.
# 0% fire-safety detection in showcase_20). Decomposing focuses model
# attention and lets us inject category-specific worked examples.
#
# Usage: call build_decomposed_violation_prompt(plan, category) four
# times (once per category) and merge the violations_found lists.

_DECOMP_HEADER = """\
You are an NBC 2016 compliance reviewer. Analyse the floor plan for
**{category_label}** violations ONLY. Ignore other categories.

Rules in this category:
{rules}

Steps to follow:
{steps}

Output format — return ONLY a JSON object, no prose:
{{
  "overall_compliant": true/false,   // true iff no violations in THIS category
  "violations_found": [
    {{"rule_id":"<ID>","target":"<target>","value":<number>,"threshold":<number>,"compliant":false,"reasoning":"<brief>"}}
  ]
}}

{example}

Now evaluate this plan (same category only):
```json
{{plan_json}}
```
"""


_ROOM_DIMENSIONS_DECOMP = {
    "category_label": "Room Dimensions (RD-*)",
    "rules": (
        "  RD-AREA: living/bedroom1 area>=9.5 m², bedroom2+ area>=7.5 m², kitchen>=5.0 m², bathroom>=1.8 m²\n"
        "  RD-WIDTH: living/bedroom1 min_dim>=2.4 m, bedroom2+ min_dim>=2.1 m, kitchen>=1.8 m, bathroom>=1.2 m\n"
        "  RD-HABITABLE: at least one living or bedroom room must exist\n"
        "  RD-RATIO: for living/bedroom/kitchen, max(width,height)/min_dim must be <= 2.5\n"
        "  RD-BALCONY: balcony rooms must have min_dim >= 0.9 m"
    ),
    "steps": (
        "  1. Iterate every entry in `rooms`.\n"
        "  2. For each, check area vs. the min for its type; flag RD-AREA if below.\n"
        "  3. For each, check min_dim vs. the min for its type; flag RD-WIDTH if below.\n"
        "  4. For the largest bedroom (highest area) use 9.5/2.4; for any additional bedroom use 7.5/2.1.\n"
        "  5. If no room has type 'living' or 'bedroom', add ONE RD-HABITABLE violation with target='plan'.\n"
        "  6. For rooms of type living/bedroom/kitchen with both width and height present: ratio=max(width,height)/min_dim. If ratio>2.5 → RD-RATIO, target=<type>_<idx>.\n"
        "  7. For each balcony room: if min_dim<0.9 → RD-BALCONY, target=balcony_<idx>."
    ),
    "example": """Example
-------
Input (excerpt): "rooms":[{"type":"bedroom","idx":0,"area":8.1,"min_dim":2.2}]
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"RD-AREA","target":"bedroom_0","value":8.1,"threshold":9.5,"compliant":false,"reasoning":"bedroom area 8.1 < 9.5"},
  {"rule_id":"RD-WIDTH","target":"bedroom_0","value":2.2,"threshold":2.4,"compliant":false,"reasoning":"bedroom min_dim 2.2 < 2.4"}
]}""",
}


_VENTILATION_LIGHT_DECOMP = {
    "category_label": "Ventilation & Light (VL-*)",
    "rules": (
        "  VL-RATIO: for each entry in `ventilation`, ratio must be >= 0.10\n"
        "  VL-BATH-WINDOW: `total_windows` must be >= `bathroom_count`\n"
        "  VL-BATH-WINDOW-AREA: `qualifying_windows` must be >= `bathroom_count`"
    ),
    "steps": (
        "  1. Iterate every entry in `ventilation`.\n"
        "  2. For each, flag VL-RATIO with target=<room_type>_<idx> if ratio < 0.10.\n"
        "  3. If total_windows < bathroom_count, add ONE VL-BATH-WINDOW violation with target='bathrooms'.\n"
        "  4. If qualifying_windows < bathroom_count, add ONE VL-BATH-WINDOW-AREA violation with target='bathrooms', value=qualifying_windows, threshold=bathroom_count."
    ),
    "example": """Example
-------
Input (excerpt): "ventilation":[{"room":"kitchen_0","ratio":0.06}], "total_windows":0, "bathroom_count":1
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"VL-RATIO","target":"kitchen_0","value":0.06,"threshold":0.10,"compliant":false,"reasoning":"ratio 0.06 < 0.10"},
  {"rule_id":"VL-BATH-WINDOW","target":"bathrooms","value":0,"threshold":1,"compliant":false,"reasoning":"0 windows for 1 bathroom"}
]}""",
}


_FIRE_SAFETY_DECOMP = {
    "category_label": "Fire Safety & Egress (FS-*)",
    "rules": (
        "  FS-FRONTDOOR: egress.front_doors must be >= 1\n"
        "  FS-FDWIDTH: EACH width in egress.front_door_widths must be >= 0.9 m\n"
        "  FS-DOORWIDTH: EACH width in egress.door_widths must be >= 0.9 m\n"
        "  FS-STAIRWIDTH: EACH width in egress.stair_widths must be >= 0.9 m (only if stair_count > 0)\n"
        "  FS-STAIRWIDTH-HIGHRISE: when coverage_far.far > 1.0, EACH stair width must be >= 1.25 m"
    ),
    "steps": (
        "  1. If egress.front_doors == 0 → add ONE FS-FRONTDOOR violation with target='front_door'.\n"
        "  2. Loop index i=0..len(egress.front_door_widths)-1; if width < 0.9 → FS-FDWIDTH, target='front_door_i'.\n"
        "  3. Loop index i=0..len(egress.door_widths)-1; if width < 0.9 → FS-DOORWIDTH, target='door_i'.\n"
        "  4. If egress.stair_count > 0: loop index i=0..len(egress.stair_widths)-1; if width < 0.9 → FS-STAIRWIDTH, target='stair_i'.\n"
        "  5. If coverage_far.far > 1.0 AND egress.stair_count > 0: loop index i=0..len(egress.stair_widths)-1; if width < 1.25 → FS-STAIRWIDTH-HIGHRISE, target='stair_i'.\n"
        "  6. Check EVERY list element — do not stop early. Missing stairs is NOT a violation."
    ),
    "example": """Example
-------
Input (excerpt): "egress":{"front_doors":1,"front_door_widths":[1.10],"door_widths":[0.85,0.95,0.60],"stair_count":1,"stair_widths":[0.70]}
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"FS-DOORWIDTH","target":"door_0","value":0.85,"threshold":0.9,"compliant":false,"reasoning":"width 0.85 < 0.9"},
  {"rule_id":"FS-DOORWIDTH","target":"door_2","value":0.60,"threshold":0.9,"compliant":false,"reasoning":"width 0.60 < 0.9"},
  {"rule_id":"FS-STAIRWIDTH","target":"stair_0","value":0.70,"threshold":0.9,"compliant":false,"reasoning":"stair width 0.70 < 0.9"}
]}
(Note: front_door_widths[0]=1.10 and door_widths[1]=0.95 are compliant, so NO violations for them.)""",
}


_SETBACKS_FAR_DECOMP = {
    "category_label": "Setbacks & FAR (SF-*)",
    "rules": (
        "  SF-COVERAGE: coverage_far.coverage must be <= 0.75\n"
        "  SF-FAR: coverage_far.far must be <= 2.5\n"
        "  SF-FOOTPRINT-CONSISTENCY: coverage_far.footprint_sqm must be >= 0.9 × sum(area for living+bedroom+kitchen+bathroom+storage)"
    ),
    "steps": (
        "  1. Read coverage_far.coverage; if > 0.75 → flag SF-COVERAGE with target='plan'.\n"
        "  2. Read coverage_far.far; if > 2.5 → flag SF-FAR with target='plan'.\n"
        "  3. Compute enclosed_sum = sum of `area` over rooms whose type is in {living, bedroom, kitchen, bathroom, storage}. If coverage_far.footprint_sqm is not null AND footprint_sqm < 0.9 × enclosed_sum → SF-FOOTPRINT-CONSISTENCY, target='plan', value=footprint_sqm, threshold=round(enclosed_sum*0.9, 2).\n"
        "  4. If a value is null, do NOT flag a violation for that rule (cannot be verified)."
    ),
    "example": """Example
-------
Input (excerpt): "coverage_far":{"coverage":0.82,"far":2.1}
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"SF-COVERAGE","target":"plan","value":0.82,"threshold":0.75,"compliant":false,"reasoning":"coverage 0.82 > 0.75"}
]}
(FAR 2.1 <= 2.5 is compliant, so no SF-FAR violation.)""",
}


DECOMPOSED_PROMPTS = {
    "room_dimensions":    _ROOM_DIMENSIONS_DECOMP,
    "ventilation_light":  _VENTILATION_LIGHT_DECOMP,
    "fire_safety_egress": _FIRE_SAFETY_DECOMP,
    "setbacks_far":       _SETBACKS_FAR_DECOMP,
}


def build_decomposed_violation_prompt(plan: dict, category: str) -> str:
    """
    Build a per-category violation-detection prompt with a few-shot
    example. Call once per category and merge the violations_found
    lists into a single aggregated response.
    """
    spec = DECOMPOSED_PROMPTS.get(category)
    if spec is None:
        raise ValueError(
            f"Unknown category: {category}. "
            f"Choose from {list(DECOMPOSED_PROMPTS.keys())}"
        )
    plan_json = _plan_json_block(plan, compact=True)
    header = _DECOMP_HEADER.format(
        category_label=spec["category_label"],
        rules=spec["rules"],
        steps=spec["steps"],
        example=spec["example"],
    )
    # After .format(), doubled braces {{plan_json}} have collapsed to
    # single braces {plan_json}. Replace that single-brace token.
    return header.replace("{plan_json}", plan_json)
