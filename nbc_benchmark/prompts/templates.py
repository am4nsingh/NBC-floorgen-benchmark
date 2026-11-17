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
#
# KNOWN DISCREPANCY (documented 2026-07-05, prompt text intentionally left
# exactly as used in the published runs): the FS-STAIRWIDTH-HIGHRISE trigger
# below tells the model to use `coverage_far.far > 1.0`, while the rules
# engine (nbc_rules/rules.py) derives the trigger from
# implied_far = sum(room areas) / plot_area. On SF-FAR-mutated plans a model
# following this prompt flags HIGHRISE where the engine does not; such flags
# count toward false positives. Align both predicates before any future run.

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
  FS-FDWIDTH: EACH width in egress.front_door_widths must be >= 1.0 m
  FS-DOORWIDTH: EACH width in egress.door_widths must be >= 0.9 m
  FS-STAIRWIDTH: EACH width in egress.stair_widths must be >= 1.0 m (only if stair_count > 0)
  FS-STAIRWIDTH-HIGHRISE: if coverage_far.far > 1.0, EACH stair width must be >= 1.25 m
  SF-COVERAGE: coverage_far.coverage <= 0.75
  SF-FAR: coverage_far.far <= 2.5
  SF-FOOTPRINT-CONSISTENCY: coverage_far.footprint_sqm >= 0.9 × sum(area for living+bedroom+kitchen+bathroom+storage rooms)

FIRE-SAFETY CHECKLIST (these are the most missed — apply carefully):
- If egress.front_doors == 0 → add ONE violation with rule_id=FS-FRONTDOOR, target=front_door.
- For each index i in egress.front_door_widths where w < 1.0 → add a violation with rule_id=FS-FDWIDTH, target=front_door_i.
- For each index i in egress.door_widths where w < 0.9 → add a violation with rule_id=FS-DOORWIDTH, target=door_i.
- For each index i in egress.stair_widths where w < 1.0 → add a violation with rule_id=FS-STAIRWIDTH, target=stair_i.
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
        "  FS-FDWIDTH: EACH width in egress.front_door_widths must be >= 1.0 m\n"
        "  FS-DOORWIDTH: EACH width in egress.door_widths must be >= 0.9 m\n"
        "  FS-STAIRWIDTH: EACH width in egress.stair_widths must be >= 1.0 m (only if stair_count > 0)\n"
        "  FS-STAIRWIDTH-HIGHRISE: when coverage_far.far > 1.0, EACH stair width must be >= 1.25 m"
    ),
    "steps": (
        "  1. If egress.front_doors == 0 → add ONE FS-FRONTDOOR violation with target='front_door'.\n"
        "  2. Loop index i=0..len(egress.front_door_widths)-1; if width < 1.0 → FS-FDWIDTH, target='front_door_i'.\n"
        "  3. Loop index i=0..len(egress.door_widths)-1; if width < 0.9 → FS-DOORWIDTH, target='door_i'.\n"
        "  4. If egress.stair_count > 0: loop index i=0..len(egress.stair_widths)-1; if width < 1.0 → FS-STAIRWIDTH, target='stair_i'.\n"
        "  5. If coverage_far.far > 1.0 AND egress.stair_count > 0: loop index i=0..len(egress.stair_widths)-1; if width < 1.25 → FS-STAIRWIDTH-HIGHRISE, target='stair_i'.\n"
        "  6. Check EVERY list element — do not stop early. Missing stairs is NOT a violation."
    ),
    "example": """Example
-------
Input (excerpt): "egress":{"front_doors":1,"front_door_widths":[0.95],"door_widths":[0.85,0.95,0.60],"stair_count":1,"stair_widths":[0.70]}
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"FS-FDWIDTH","target":"front_door_0","value":0.95,"threshold":1.0,"compliant":false,"reasoning":"front door width 0.95 < 1.0"},
  {"rule_id":"FS-DOORWIDTH","target":"door_0","value":0.85,"threshold":0.9,"compliant":false,"reasoning":"width 0.85 < 0.9"},
  {"rule_id":"FS-DOORWIDTH","target":"door_2","value":0.60,"threshold":0.9,"compliant":false,"reasoning":"width 0.60 < 0.9"},
  {"rule_id":"FS-STAIRWIDTH","target":"stair_0","value":0.70,"threshold":1.0,"compliant":false,"reasoning":"stair width 0.70 < 1.0"}
]}
(Note: door_widths[1]=0.95 is compliant for interior doors (threshold 0.9), so NO violation for it.)""",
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


# ─────────────────────────────────────────────────────────────────────
# Few-shot decomposed prompts (A3 expansion)
# ─────────────────────────────────────────────────────────────────────
#
# The 1-shot decomposed prompts above only show an illegal example,
# which biases the model toward over-reporting violations (FPR collapse).
# These 3-shot variants add a LEGAL example showing correct "no violations"
# output, plus a second illegal example with different violation patterns.
# This teaches the model that compliant plans exist and should be returned
# with overall_compliant=true, violations_found=[].

_DECOMP_FEWSHOT_HEADER = """\
You are an NBC 2016 compliance reviewer. Analyse the floor plan for
**{category_label}** violations ONLY. Ignore other categories.

Rules in this category:
{rules}

Steps to follow:
{steps}

Output format — return ONLY a JSON object, no prose:
{{{{
  "overall_compliant": true/false,   // true iff no violations in THIS category
  "violations_found": [
    {{{{"rule_id":"<ID>","target":"<target>","value":<number>,"threshold":<number>,"compliant":false,"reasoning":"<brief>"}}}}
  ]
}}}}

IMPORTANT: A plan CAN be fully compliant in this category. If every rule passes,
return overall_compliant=true with violations_found=[]. Do NOT invent violations.

{examples}

Now evaluate this plan (same category only):
```json
{{plan_json}}
```
"""


_RD_FEWSHOT_EXAMPLES = """Example 1 (LEGAL — all rooms pass)
------------------------------------
Input (excerpt): "rooms":[{{"type":"living","idx":0,"area":14.2,"min_dim":3.1,"width":4.58,"height":3.1}},{{"type":"bedroom","idx":0,"area":10.8,"min_dim":2.7,"width":4.0,"height":2.7}},{{"type":"kitchen","idx":0,"area":6.2,"min_dim":2.0,"width":3.1,"height":2.0}},{{"type":"bathroom","idx":0,"area":2.5,"min_dim":1.4}}]
Output:
{{"overall_compliant": true, "violations_found": []}}
(All areas and min_dims exceed thresholds. Living ratio=4.58/3.1=1.48≤2.5. No violations.)

Example 2 (ILLEGAL — undersized bedroom)
------------------------------------------
Input (excerpt): "rooms":[{{"type":"bedroom","idx":0,"area":8.1,"min_dim":2.2}}]
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"RD-AREA","target":"bedroom_0","value":8.1,"threshold":9.5,"compliant":false,"reasoning":"bedroom area 8.1 < 9.5"}},
  {{"rule_id":"RD-WIDTH","target":"bedroom_0","value":2.2,"threshold":2.4,"compliant":false,"reasoning":"bedroom min_dim 2.2 < 2.4"}}
]}}

Example 3 (ILLEGAL — bad aspect ratio)
----------------------------------------
Input (excerpt): "rooms":[{{"type":"living","idx":0,"area":12.0,"min_dim":2.5,"width":7.8,"height":2.5}},{{"type":"kitchen","idx":0,"area":5.5,"min_dim":1.9,"width":2.89,"height":1.9}}]
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"RD-RATIO","target":"living_0","value":3.12,"threshold":2.5,"compliant":false,"reasoning":"ratio max(7.8,2.5)/2.5=3.12 > 2.5"}}
]}}
(Kitchen ratio=2.89/1.9=1.52≤2.5, so no RD-RATIO for kitchen.)"""


_VL_FEWSHOT_EXAMPLES = """Example 1 (LEGAL — ventilation adequate)
------------------------------------------
Input (excerpt): "ventilation":[{{"room":"living_0","ratio":0.14}},{{"room":"kitchen_0","ratio":0.12}}], "total_windows":3, "bathroom_count":1, "qualifying_windows":2
Output:
{{"overall_compliant": true, "violations_found": []}}
(All ratios >= 0.10, total_windows 3 >= bathroom_count 1, qualifying_windows 2 >= 1. All clear.)

Example 2 (ILLEGAL — low ventilation ratio)
---------------------------------------------
Input (excerpt): "ventilation":[{{"room":"kitchen_0","ratio":0.06}}], "total_windows":0, "bathroom_count":1
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"VL-RATIO","target":"kitchen_0","value":0.06,"threshold":0.10,"compliant":false,"reasoning":"ratio 0.06 < 0.10"}},
  {{"rule_id":"VL-BATH-WINDOW","target":"bathrooms","value":0,"threshold":1,"compliant":false,"reasoning":"0 windows for 1 bathroom"}}
]}}

Example 3 (ILLEGAL — qualifying windows insufficient)
-------------------------------------------------------
Input (excerpt): "ventilation":[{{"room":"bedroom_0","ratio":0.11}}], "total_windows":2, "bathroom_count":2, "qualifying_windows":1
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"VL-BATH-WINDOW-AREA","target":"bathrooms","value":1,"threshold":2,"compliant":false,"reasoning":"only 1 qualifying window for 2 bathrooms"}}
]}}
(VL-RATIO passes at 0.11, total_windows 2>=2 so VL-BATH-WINDOW passes, but qualifying_windows 1<2.)"""


_FS_FEWSHOT_EXAMPLES = """Example 1 (LEGAL — egress adequate)
--------------------------------------
Input (excerpt): "egress":{{"front_doors":1,"front_door_widths":[1.0],"door_widths":[0.9,0.9,0.95],"stair_count":0,"stair_widths":[]}}
Output:
{{"overall_compliant": true, "violations_found": []}}
(Front door exists and width 1.0>=1.0. All interior doors >=0.9. No stairs to check.)

Example 2 (ILLEGAL — multiple fire safety violations)
-------------------------------------------------------
Input (excerpt): "egress":{{"front_doors":1,"front_door_widths":[0.95],"door_widths":[0.85,0.95,0.60],"stair_count":1,"stair_widths":[0.70]}}
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"FS-FDWIDTH","target":"front_door_0","value":0.95,"threshold":1.0,"compliant":false,"reasoning":"front door width 0.95 < 1.0"}},
  {{"rule_id":"FS-DOORWIDTH","target":"door_0","value":0.85,"threshold":0.9,"compliant":false,"reasoning":"width 0.85 < 0.9"}},
  {{"rule_id":"FS-DOORWIDTH","target":"door_2","value":0.60,"threshold":0.9,"compliant":false,"reasoning":"width 0.60 < 0.9"}},
  {{"rule_id":"FS-STAIRWIDTH","target":"stair_0","value":0.70,"threshold":1.0,"compliant":false,"reasoning":"stair width 0.70 < 1.0"}}
]}}
(door_widths[1]=0.95 passes for interior doors threshold 0.9, so NO violation for it.)

Example 3 (ILLEGAL — missing front door)
------------------------------------------
Input (excerpt): "egress":{{"front_doors":0,"front_door_widths":[],"door_widths":[0.9],"stair_count":0,"stair_widths":[]}}
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"FS-FRONTDOOR","target":"front_door","value":0,"threshold":1,"compliant":false,"reasoning":"no front door exists"}}
]}}"""


_SF_FEWSHOT_EXAMPLES = """Example 1 (LEGAL — coverage and FAR within limits)
-----------------------------------------------------
Input (excerpt): "rooms":[{{"type":"living","idx":0,"area":12.0}},{{"type":"bedroom","idx":0,"area":10.0}},{{"type":"kitchen","idx":0,"area":5.5}},{{"type":"bathroom","idx":0,"area":2.5}}], "coverage_far":{{"coverage":0.55,"far":0.55,"footprint_sqm":30.0,"plot_area_sqm":54.5}}
Output:
{{"overall_compliant": true, "violations_found": []}}
(coverage 0.55<=0.75, FAR 0.55<=2.5, footprint 30.0 >= 0.9×(12+10+5.5+2.5)=27.0. All pass.)

Example 2 (ILLEGAL — excessive coverage)
-------------------------------------------
Input (excerpt): "coverage_far":{{"coverage":0.82,"far":2.1}}
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"SF-COVERAGE","target":"plan","value":0.82,"threshold":0.75,"compliant":false,"reasoning":"coverage 0.82 > 0.75"}}
]}}
(FAR 2.1<=2.5 is compliant, so no SF-FAR violation.)

Example 3 (ILLEGAL — footprint inconsistency)
------------------------------------------------
Input (excerpt): "rooms":[{{"type":"living","idx":0,"area":15.0}},{{"type":"bedroom","idx":0,"area":12.0}},{{"type":"kitchen","idx":0,"area":6.0}},{{"type":"bathroom","idx":0,"area":3.0}}], "coverage_far":{{"coverage":0.60,"far":0.60,"footprint_sqm":28.0,"plot_area_sqm":60.0}}
Output:
{{"overall_compliant": false, "violations_found": [
  {{"rule_id":"SF-FOOTPRINT-CONSISTENCY","target":"plan","value":28.0,"threshold":32.4,"compliant":false,"reasoning":"footprint 28.0 < 0.9×(15+12+6+3)=32.4"}}
]}}"""


FEWSHOT_DECOMPOSED_PROMPTS = {
    "room_dimensions": {
        **_ROOM_DIMENSIONS_DECOMP,
        "examples": _RD_FEWSHOT_EXAMPLES,
    },
    "ventilation_light": {
        **_VENTILATION_LIGHT_DECOMP,
        "examples": _VL_FEWSHOT_EXAMPLES,
    },
    "fire_safety_egress": {
        **_FIRE_SAFETY_DECOMP,
        "examples": _FS_FEWSHOT_EXAMPLES,
    },
    "setbacks_far": {
        **_SETBACKS_FAR_DECOMP,
        "examples": _SF_FEWSHOT_EXAMPLES,
    },
}


def build_fewshot_decomposed_prompt(plan: dict, category: str) -> str:
    """
    Build a per-category violation-detection prompt with 3 few-shot
    examples (1 legal + 2 illegal). Designed to reduce false-positive
    rate by explicitly demonstrating compliant-plan outputs.
    """
    spec = FEWSHOT_DECOMPOSED_PROMPTS.get(category)
    if spec is None:
        raise ValueError(
            f"Unknown category: {category}. "
            f"Choose from {list(FEWSHOT_DECOMPOSED_PROMPTS.keys())}"
        )
    plan_json = _plan_json_block(plan, compact=True)
    header = _DECOMP_FEWSHOT_HEADER.format(
        category_label=spec["category_label"],
        rules=spec["rules"],
        steps=spec["steps"],
        examples=spec["examples"],
    )
    return header.replace("{plan_json}", plan_json)


# ─────────────────────────────────────────────────────────────────────
# Intermediate decomposition (A1 expansion) — 2 calls instead of 4
# ─────────────────────────────────────────────────────────────────────
#
# Groups: (RD + VL) and (FS + SF). This is a middle ground between the
# baseline all-at-once prompt (1 call, 16 rules) and the full decomposed
# (4 calls, ~4 rules each). It tests whether the attention benefit comes
# from decomposition itself or from the extreme focus of single-category.

_INTERMEDIATE_HEADER = """\
You are an NBC 2016 compliance reviewer. Analyse the floor plan for
**{group_label}** violations ONLY. Ignore rules outside these categories.

Rules to check:
{rules}

Steps to follow:
{steps}

Output format — return ONLY a JSON object, no prose:
{{
  "overall_compliant": true/false,
  "violations_found": [
    {{"rule_id":"<ID>","target":"<target>","value":<number>,"threshold":<number>,"compliant":false,"reasoning":"<brief>"}}
  ]
}}

IMPORTANT: A plan CAN be fully compliant. If every rule passes, return
overall_compliant=true with violations_found=[].

{example}

Now evaluate this plan:
```json
{{plan_json}}
```
"""


_RDVL_INTERMEDIATE = {
    "group_label": "Room Dimensions & Ventilation (RD-* + VL-*)",
    "rules": (
        "  RD-AREA: living/bedroom1 area>=9.5 m², bedroom2+ area>=7.5 m², kitchen>=5.0 m², bathroom>=1.8 m²\n"
        "  RD-WIDTH: living/bedroom1 min_dim>=2.4 m, bedroom2+ min_dim>=2.1 m, kitchen>=1.8 m, bathroom>=1.2 m\n"
        "  RD-HABITABLE: at least one living or bedroom room must exist\n"
        "  RD-RATIO: for living/bedroom/kitchen, max(width,height)/min_dim must be <= 2.5\n"
        "  RD-BALCONY: balcony rooms must have min_dim >= 0.9 m\n"
        "  VL-RATIO: for each entry in `ventilation`, ratio must be >= 0.10\n"
        "  VL-BATH-WINDOW: `total_windows` must be >= `bathroom_count`\n"
        "  VL-BATH-WINDOW-AREA: `qualifying_windows` must be >= `bathroom_count`"
    ),
    "steps": (
        "  ROOM DIMENSIONS:\n"
        "  1. Iterate every room. Check area vs. type minimum; flag RD-AREA if below.\n"
        "  2. Check min_dim vs. type minimum; flag RD-WIDTH if below.\n"
        "  3. Largest bedroom uses 9.5/2.4 thresholds; additional bedrooms use 7.5/2.1.\n"
        "  4. If no living or bedroom room exists → RD-HABITABLE, target='plan'.\n"
        "  5. For living/bedroom/kitchen with width+height: ratio=max(w,h)/min_dim. If >2.5 → RD-RATIO.\n"
        "  6. Balcony min_dim < 0.9 → RD-BALCONY.\n"
        "\n"
        "  VENTILATION:\n"
        "  7. For each ventilation entry, if ratio < 0.10 → VL-RATIO.\n"
        "  8. If total_windows < bathroom_count → ONE VL-BATH-WINDOW, target='bathrooms'.\n"
        "  9. If qualifying_windows < bathroom_count → ONE VL-BATH-WINDOW-AREA, target='bathrooms'."
    ),
    "example": """Example (mixed — RD violation, VL clean)
-------------------------------------------
Input (excerpt): "rooms":[{"type":"bedroom","idx":0,"area":8.1,"min_dim":2.2}], "ventilation":[{"room":"bedroom_0","ratio":0.14}], "total_windows":2, "bathroom_count":1, "qualifying_windows":2
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"RD-AREA","target":"bedroom_0","value":8.1,"threshold":9.5,"compliant":false,"reasoning":"bedroom area 8.1 < 9.5"},
  {"rule_id":"RD-WIDTH","target":"bedroom_0","value":2.2,"threshold":2.4,"compliant":false,"reasoning":"bedroom min_dim 2.2 < 2.4"}
]}
(Ventilation ratio 0.14>=0.10 passes. Windows 2>=1 passes. No VL violations.)""",
}


_FSSF_INTERMEDIATE = {
    "group_label": "Fire Safety & Setbacks (FS-* + SF-*)",
    "rules": (
        "  FS-FRONTDOOR: egress.front_doors must be >= 1\n"
        "  FS-FDWIDTH: EACH width in egress.front_door_widths must be >= 1.0 m\n"
        "  FS-DOORWIDTH: EACH width in egress.door_widths must be >= 0.9 m\n"
        "  FS-STAIRWIDTH: EACH width in egress.stair_widths must be >= 1.0 m (only if stair_count > 0)\n"
        "  FS-STAIRWIDTH-HIGHRISE: when coverage_far.far > 1.0, EACH stair width >= 1.25 m\n"
        "  SF-COVERAGE: coverage_far.coverage must be <= 0.75\n"
        "  SF-FAR: coverage_far.far must be <= 2.5\n"
        "  SF-FOOTPRINT-CONSISTENCY: coverage_far.footprint_sqm >= 0.9 × sum(area for living+bedroom+kitchen+bathroom+storage)"
    ),
    "steps": (
        "  FIRE SAFETY:\n"
        "  1. If egress.front_doors == 0 → FS-FRONTDOOR, target='front_door'.\n"
        "  2. Loop egress.front_door_widths; if width < 1.0 → FS-FDWIDTH, target='front_door_i'.\n"
        "  3. Loop egress.door_widths; if width < 0.9 → FS-DOORWIDTH, target='door_i'.\n"
        "  4. If stair_count > 0: loop stair_widths; if width < 1.0 → FS-STAIRWIDTH, target='stair_i'.\n"
        "  5. If far > 1.0 AND stair_count > 0: loop stair_widths; if width < 1.25 → FS-STAIRWIDTH-HIGHRISE.\n"
        "  6. Check EVERY list element — do not stop early. Missing stairs is NOT a violation.\n"
        "\n"
        "  SETBACKS & FAR:\n"
        "  7. If coverage > 0.75 → SF-COVERAGE, target='plan'.\n"
        "  8. If far > 2.5 → SF-FAR, target='plan'.\n"
        "  9. Compute enclosed_sum = sum(area) for {living,bedroom,kitchen,bathroom,storage}. "
        "If footprint_sqm < 0.9 × enclosed_sum → SF-FOOTPRINT-CONSISTENCY, target='plan'.\n"
        "  10. If a value is null, do NOT flag a violation for that rule."
    ),
    "example": """Example (FS violation, SF clean)
----------------------------------
Input (excerpt): "egress":{"front_doors":1,"front_door_widths":[0.95],"door_widths":[0.9],"stair_count":0,"stair_widths":[]}, "coverage_far":{"coverage":0.55,"far":0.55,"footprint_sqm":30.0,"plot_area_sqm":54.5}, "rooms":[{"type":"living","idx":0,"area":12.0},{"type":"bedroom","idx":0,"area":10.0},{"type":"kitchen","idx":0,"area":5.5},{"type":"bathroom","idx":0,"area":2.5}]
Output:
{"overall_compliant": false, "violations_found": [
  {"rule_id":"FS-FDWIDTH","target":"front_door_0","value":0.95,"threshold":1.0,"compliant":false,"reasoning":"front door width 0.95 < 1.0"}
]}
(Interior door 0.9>=0.9 passes. Coverage 0.55<=0.75, FAR 0.55<=2.5, footprint 30.0>=0.9×30=27.0 all pass.)""",
}


INTERMEDIATE_PROMPTS = {
    "rd_vl": _RDVL_INTERMEDIATE,
    "fs_sf": _FSSF_INTERMEDIATE,
}

# Map original categories to intermediate groups
INTERMEDIATE_CATEGORY_MAP = {
    "room_dimensions": "rd_vl",
    "ventilation_light": "rd_vl",
    "fire_safety_egress": "fs_sf",
    "setbacks_far": "fs_sf",
}


def build_intermediate_decomposed_prompt(plan: dict, group: str) -> str:
    """
    Build a 2-group intermediate decomposition prompt.
    Groups: 'rd_vl' (Room Dimensions + Ventilation) or 'fs_sf' (Fire Safety + Setbacks).
    """
    spec = INTERMEDIATE_PROMPTS.get(group)
    if spec is None:
        raise ValueError(
            f"Unknown group: {group}. "
            f"Choose from {list(INTERMEDIATE_PROMPTS.keys())}"
        )
    plan_json = _plan_json_block(plan, compact=True)
    header = _INTERMEDIATE_HEADER.format(
        group_label=spec["group_label"],
        rules=spec["rules"],
        steps=spec["steps"],
        example=spec["example"],
    )
    return header.replace("{plan_json}", plan_json)
