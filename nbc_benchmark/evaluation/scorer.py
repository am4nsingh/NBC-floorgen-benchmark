"""
Scoring engine: compares LLM responses against ground-truth NBC checks.

The scorer aligns each LLM-produced check with the corresponding
ground-truth check (by rule_id + target) and computes per-check
and aggregate accuracy metrics.

Includes fuzzy normalisation for rule_id and target fields so that
LLM responses using non-standard formats (e.g. "NBC_2016_Part_3_Clause_8"
instead of "RD-AREA") can still be matched to ground truth.
"""

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────
# Gated-rule scoring (Route 2)
# ─────────────────────────────────────────────────────────────────────
# These rules are excluded from the "mutation-only" scoring path because
# the ResPlan source data does not carry the signals needed to evaluate
# them fairly:
#   VL-RATIO    — requires per-room window area (ResPlan only exposes a
#                 plan-level opening list with no room attribution).
#   SF-COVERAGE — requires plot/site area (ResPlan only gives interior
#                 built-up geometry; plot area is proxied by
#                 total_carpet_area_sqm which inflates coverage).
#   SF-FAR      — the evaluator computes FAR as a single-floor coverage
#                 proxy (inner area / land area, see loader._compute_coverage_far),
#                 which is numerically identical to SF-COVERAGE on unmutated
#                 plans and always < 1.0 for any single-storey plan. SF-FAR
#                 mutations always co-occur with SF-COVERAGE mutations
#                 (66/66 at seed 42) and inflate the injected value above 2.5.
#                 The (possibly mutated) proxy value IS shown to models in
#                 the compact prompt JSON (coverage_far.far), so the rule is
#                 technically observable; it is gated because the proxy is a
#                 duplicate of SF-COVERAGE rather than an independent FAR
#                 construct, and plot data needed for a real FAR is absent.
#                 (Comment corrected 2026-07-05; an earlier version wrongly
#                 claimed the value was never observable in the prompt.)
# All three rules fire `compliant: False` on the vast majority of legal
# plans in the generated benchmark. Gating them at scoring time lets us
# keep the rules in the evaluator output (useful for diagnostics) while
# not penalising LLMs that correctly or incorrectly report them.
DEFAULT_GATED_RULES: Set[str] = frozenset({"VL-RATIO", "SF-COVERAGE", "SF-FAR"})


# Scored rules by source, checked against NBC 2016 Volume 1.
#   nbc    - the engine cites an NBC clause. Some checks are approximations:
#            VL-BATH-WINDOW counts windows per plan, VL-BATH-WINDOW-AREA uses
#            the plan-view window area, and RD-WIDTH asks 2.4 m of the living
#            room and largest bedroom (Part 3, 12.2.2 asks it only of a
#            one-room home).
#   door   - 0.9 m interior doors. Part 3, 13.5 Table 8(i)(c) requires this only
#            in housing by public bodies or private developers, for the entrance,
#            rooms, kitchen and one toilet. The engine applies it to every door.
#   design - no clause for these plans. (Annexes C and E set a 0.9 m balcony
#            width, but only for low-income housing.)
RULE_GROUPS: Dict[str, frozenset] = {
    "nbc": frozenset({
        "RD-AREA", "RD-WIDTH", "RD-HABITABLE", "VL-BATH-WINDOW",
        "VL-BATH-WINDOW-AREA", "FS-FRONTDOOR", "FS-FDWIDTH", "FS-STAIRWIDTH",
        "FS-STAIRWIDTH-HIGHRISE",
    }),
    "door": frozenset({"FS-DOORWIDTH"}),
    "design": frozenset({"RD-RATIO", "RD-BALCONY", "SF-FOOTPRINT-CONSISTENCY"}),
}


def score_rule_group(
    dataset_entry: dict,
    llm_response: Dict[str, Any],
    ground_truth_checks: List[dict],
    rules: Iterable[str],
) -> Dict[str, Any]:
    """Score one plan on `rules` only.

    The plan counts as illegal iff it breaks one of `rules`, so a plan whose
    only violations are outside the group becomes a legal plan here. Read the
    `mutation_only_*` and `strict_*` fields; the all-rules fields do not apply.
    """
    rules = frozenset(rules)
    known = DEFAULT_GATED_RULES.union(*RULE_GROUPS.values())
    broken = any(c.get("rule_id") in rules and not c.get("compliant", True)
                 for c in ground_truth_checks)
    return score_violation_detection(
        {**dataset_entry, "is_illegal": broken}, llm_response, ground_truth_checks,
        gated_rules=known - rules)


def _resolve_gated(gated_rules: Optional[Iterable[str]]) -> Set[str]:
    """Normalise a gated-rule input (None | iterable[str]) to a set of uppercase IDs."""
    if gated_rules is None:
        return set(DEFAULT_GATED_RULES)
    return {str(r).strip().upper() for r in gated_rules if str(r).strip()}


# ─────────────────────────────────────────────────────────────────────
# Fuzzy rule_id normalisation
# ─────────────────────────────────────────────────────────────────────

# Maps common LLM-invented rule IDs and keyword patterns to standard IDs.
# Each entry is (compiled_regex_pattern, standard_rule_id).
_RULE_ID_PATTERNS = [
    # Exact standard IDs (highest priority — identity match).
    # Order matters: VL-BATH-WINDOW-AREA must come before VL-BATH-WINDOW
    # so that the more-specific id wins when the regexes are tried in
    # order. Same for FS-STAIRWIDTH-HIGHRISE before FS-STAIRWIDTH.
    (re.compile(r"^RD-AREA$", re.I), "RD-AREA"),
    (re.compile(r"^RD-WIDTH$", re.I), "RD-WIDTH"),
    (re.compile(r"^RD-HABITABLE$", re.I), "RD-HABITABLE"),
    (re.compile(r"^RD-RATIO$", re.I), "RD-RATIO"),
    (re.compile(r"^RD-BALCONY$", re.I), "RD-BALCONY"),
    (re.compile(r"^VL-RATIO$", re.I), "VL-RATIO"),
    (re.compile(r"^VL-BATH-WINDOW-AREA$", re.I), "VL-BATH-WINDOW-AREA"),
    (re.compile(r"^VL-BATH-WINDOW$", re.I), "VL-BATH-WINDOW"),
    (re.compile(r"^FS-FRONTDOOR$", re.I), "FS-FRONTDOOR"),
    (re.compile(r"^FS-FDWIDTH$", re.I), "FS-FDWIDTH"),
    (re.compile(r"^FS-DOORWIDTH$", re.I), "FS-DOORWIDTH"),
    (re.compile(r"^FS-STAIRWIDTH-HIGHRISE$", re.I), "FS-STAIRWIDTH-HIGHRISE"),
    (re.compile(r"^FS-STAIRWIDTH$", re.I), "FS-STAIRWIDTH"),
    (re.compile(r"^SF-COVERAGE$", re.I), "SF-COVERAGE"),
    (re.compile(r"^SF-FAR$", re.I), "SF-FAR"),
    (re.compile(r"^SF-FOOTPRINT-CONSISTENCY$", re.I), "SF-FOOTPRINT-CONSISTENCY"),
]

# Keyword-based fallback patterns for LLM-invented rule IDs.
# Order matters: more-specific patterns must precede their generic
# siblings so the specific match wins.
_RULE_ID_KEYWORD_MAP = [
    # Room dimensions — specific first
    (re.compile(r"aspect.*ratio|ratio.*(room|aspect)|proportion", re.I), "RD-RATIO"),
    (re.compile(r"balcon", re.I), "RD-BALCONY"),
    (re.compile(r"habitable|no.*(living|bedroom)", re.I), "RD-HABITABLE"),
    (re.compile(r"(room|bedroom|living|kitchen|bathroom).*(area|size|sqm|m²)", re.I), "RD-AREA"),
    (re.compile(r"(room|bedroom|living|kitchen|bathroom).*(width|dimension|narrow)", re.I), "RD-WIDTH"),
    (re.compile(r"(area|size|sqm|m²).*(room|bedroom|living|kitchen|bathroom)", re.I), "RD-AREA"),
    (re.compile(r"(width|dimension).*(room|bedroom|living|kitchen|bathroom)", re.I), "RD-WIDTH"),
    (re.compile(r"min.*area|area.*min", re.I), "RD-AREA"),
    (re.compile(r"min.*width|width.*min", re.I), "RD-WIDTH"),
    # Ventilation — qualifying-area variant first so it doesn't get swallowed
    (re.compile(r"bath.*window.*area|qualifying.*window", re.I), "VL-BATH-WINDOW-AREA"),
    (re.compile(r"bath.*window|window.*bath", re.I), "VL-BATH-WINDOW"),
    (re.compile(r"ventilat|window.*ratio|light.*ratio|opening.*ratio", re.I), "VL-RATIO"),
    (re.compile(r"window.*area.*floor|floor.*area.*window", re.I), "VL-RATIO"),
    # Fire safety — high-rise variant first
    (re.compile(r"high.?rise.*stair|multi.?stor.*stair|stair.*high.?rise", re.I), "FS-STAIRWIDTH-HIGHRISE"),
    (re.compile(r"front.*door.*(width|narrow|size)", re.I), "FS-FDWIDTH"),
    (re.compile(r"front.*door|main.*exit|main.*entry|main.*door", re.I), "FS-FRONTDOOR"),
    (re.compile(r"stair.*(width|narrow|size)", re.I), "FS-STAIRWIDTH"),
    (re.compile(r"door.*(width|narrow|size)", re.I), "FS-DOORWIDTH"),
    # Setbacks — footprint-consistency before generic coverage/footprint
    (re.compile(r"footprint.*(consistency|enclosed|sum.*room)|footprint.*vs|consistency.*footprint", re.I), "SF-FOOTPRINT-CONSISTENCY"),
    (re.compile(r"far|floor.*area.*ratio", re.I), "SF-FAR"),
    (re.compile(r"coverage|ground.*cover|footprint", re.I), "SF-COVERAGE"),
]

# Context-based mapping: use category + reasoning/target to infer rule_id
_CATEGORY_KEYWORD_MAP = {
    "room_dimensions": "RD-AREA",
    "room dimensions": "RD-AREA",
    "ventilation_light": "VL-RATIO",
    "ventilation & light": "VL-RATIO",
    "ventilation": "VL-RATIO",
    "fire_safety_egress": "FS-DOORWIDTH",
    "fire safety & egress": "FS-DOORWIDTH",
    "fire safety": "FS-DOORWIDTH",
    "setbacks_far": "SF-COVERAGE",
    "setbacks & far": "SF-COVERAGE",
    "setbacks": "SF-COVERAGE",
}


def _normalise_rule_id(rule_id: str, category: str = "", target: str = "",
                       reasoning: str = "", threshold=None, value=None) -> str:
    """
    Normalise an LLM-produced rule_id to the standard format.

    Tries exact match first, then keyword patterns on the rule_id itself,
    then uses category/target/reasoning context as a fallback.
    """
    if rule_id is None:
        rule_id = ""
    rule_id = rule_id.strip()

    # 1. Exact match against standard IDs
    for pat, std in _RULE_ID_PATTERNS:
        if pat.match(rule_id):
            return std

    # 2. Keyword match on the rule_id string itself
    for pat, std in _RULE_ID_KEYWORD_MAP:
        if pat.search(rule_id):
            return std

    # 3. Keyword match on reasoning text
    if reasoning:
        for pat, std in _RULE_ID_KEYWORD_MAP:
            if pat.search(reasoning):
                return std

    # 4. Use target to disambiguate within a category
    target_lower = target.strip().lower()
    if any(kw in target_lower for kw in ("stair",)):
        return "FS-STAIRWIDTH"
    if any(kw in target_lower for kw in ("front_door", "front door", "main exit", "main door")):
        # Distinguish presence vs width check
        if threshold is not None:
            try:
                t = float(threshold)
                if t == 1:
                    return "FS-FRONTDOOR"  # presence check (threshold=1)
                    # NOTE (2026-07-05): the engine's FS-FDWIDTH threshold is
                    # now 1.0 m, so a front-door WIDTH flag citing t=1.0 is
                    # normalised to FS-FRONTDOOR by the branch above. This
                    # ambiguity (presence vs width, both t=1) predates the
                    # 0.9->1.0 threshold change and is left as-run to preserve
                    # the scoring provenance of the published results; measured
                    # impact on the shipped runs is nil (rule_id/keyword
                    # matching in steps 1-3 resolves these flags first).
                elif t <= 1.0:
                    return "FS-FDWIDTH"    # width check (t below the 1.0 m minimum)
            except (ValueError, TypeError):
                pass
        return "FS-FRONTDOOR"
    if any(kw in target_lower for kw in ("door",)):
        return "FS-DOORWIDTH"
    if any(kw in target_lower for kw in ("bathroom", "bath")):
        if category and "ventilat" in category.lower():
            return "VL-BATH-WINDOW"
    if "coverage" in target_lower or "ground" in target_lower:
        return "SF-COVERAGE"
    if "far" in target_lower:
        return "SF-FAR"

    # 5. Use threshold to disambiguate room checks
    # STALENESS NOTE (2026-07-05, behaviour unchanged to preserve the scoring
    # provenance of the published runs): this table predates the 0.9->1.0
    # front-door/stair threshold change — t=1.0 maps to RD-WIDTH although it
    # is now also the FS-FDWIDTH/FS-STAIRWIDTH minimum, 1.5 remains in the
    # area tuple although the bathroom minimum is 1.8 (and 1.8 is shadowed by
    # the width tuple checked first). Measured impact on the shipped runs is
    # nil: across all 16 runs this step renamed exactly one violation
    # (a keyword match handled it), because the prompts dictate exact rule
    # IDs so steps 1-3 resolve essentially every flag.
    if threshold is not None:
        try:
            t = float(threshold)
            # Common NBC width thresholds
            if t in (2.4, 2.1, 1.8, 1.0):
                return "RD-WIDTH"
            # Common NBC area thresholds
            if t in (9.5, 7.5, 5.0, 1.5):
                return "RD-AREA"
            if t == 0.10 or t == 0.1:
                return "VL-RATIO"
            # 0.3 = engine threshold (see rules.py); 0.37 = NBC text value
            # (kept here so LLMs that hand-write the NBC value still match).
            if t in (0.3, 0.37):
                return "VL-BATH-WINDOW-AREA"
            if t == 0.75:
                return "SF-COVERAGE"
            if t == 2.5:
                return "SF-FAR"
            if t == 0.9:
                return "FS-DOORWIDTH"
        except (ValueError, TypeError):
            pass

    # 6. Fall back to category default
    if category:
        cat_lower = category.strip().lower()
        if cat_lower in _CATEGORY_KEYWORD_MAP:
            return _CATEGORY_KEYWORD_MAP[cat_lower]

    # 7. Give up — return original uppercased
    return rule_id.upper()


# ─────────────────────────────────────────────────────────────────────
# Fuzzy target normalisation
# ─────────────────────────────────────────────────────────────────────

# Pattern: "Bedroom 1" → "bedroom_0", "Kitchen" → "kitchen_0", etc.
_TARGET_WORD_TO_NUM = re.compile(r"^(\w+)\s*(\d+)?$", re.I)


def _normalise_target(target: str) -> str:
    """
    Normalise LLM target strings to match ground-truth format.

    Handles:
      "Bedroom 1"    → "bedroom_1"  (space becomes underscore; the resulting
                                     type_digit form is kept AS-IS — no
                                     1-indexed conversion happens on this
                                     path; room-type-prefix fallbacks in the
                                     callers absorb any index mismatch)
      "bedroom_0"    → "bedroom_0"  (already correct)
      "Kitchen"      → "kitchen_0"  (no index → 0)
      "bathroom2"    → "bathroom_1" (no separator: assumed 1-indexed,
                                     converted to 0-indexed)
      "front door"   → "front_door"
      "Ground Coverage" → "ground_coverage"
      "plan"         → "plan"

    (Docstring corrected 2026-07-05: an earlier version claimed "Bedroom 1"
    was converted to "bedroom_0", which the code has never done.)
    """
    if target is None:
        return ""
    t = target.strip().lower().replace(" ", "_")

    # Handle "bathroom_1", "bedroom_0" etc. — already in correct format
    m = re.match(r"^(\w+?)_(\d+)$", t)
    if m:
        return t

    # Handle "bedroom_1" style where LLM uses 1-indexed
    # We can't know for sure, so keep as-is (handled by fuzzy match later)

    # Handle "bedroom1", "bathroom2" with no separator
    m = re.match(r"^([a-z]+?)(\d+)$", t)
    if m:
        name = m.group(1)
        idx = int(m.group(2))
        # Assume 1-indexed if >= 1, convert to 0-indexed
        return f"{name}_{idx - 1}" if idx >= 1 else f"{name}_{idx}"

    # No index, plain word: append _0 only for known room types so a
    # bare 'bedroom' aligns with ground truth's 'bedroom_0'.
    # ('plan', 'bathrooms', 'front_door' are non-room targets and pass
    # through unchanged.)
    room_types = ("bedroom", "bathroom", "kitchen", "living", "balcony",
                  "storage", "stair", "veranda")
    if t in room_types:
        return f"{t}_0"

    return t


def align_checks(
    ground_truth: List[dict],
    llm_checks: List[dict],
) -> tuple:
    """
    Pair each ground-truth check with the closest LLM check
    by (rule_id, target). Uses fuzzy normalisation for rule_id
    and target to handle LLM format variations.

    Each entry:
      { "gt": <ground-truth check>,
        "llm": <matched LLM check or None>,
        "matched": True/False }
    """
    # Index LLM checks by (normalised_rule_id, normalised_target)
    llm_index: Dict[Tuple[str, str], dict] = {}
    for chk in llm_checks:
        norm_rule = _normalise_rule_id(
            chk.get("rule_id", ""),
            category=chk.get("category", ""),
            target=chk.get("target", ""),
            reasoning=chk.get("reasoning", ""),
            threshold=chk.get("threshold"),
            value=chk.get("value"),
        )
        norm_target = _normalise_target(chk.get("target", ""))
        key = (norm_rule, norm_target)
        llm_index[key] = chk  # last one wins if duplicates

    aligned = []
    for gt in ground_truth:
        gt_rule = gt.get("rule_id", "").upper()
        gt_target = _normalise_target(gt.get("target", ""))

        # Try exact match first
        key = (gt_rule, gt_target)
        llm_match = llm_index.pop(key, None)

        # Fuzzy fallback 1: same rule_id, target shares room type prefix
        if llm_match is None:
            gt_prefix = gt_target.split("_")[0]
            fallback_key = None
            for lk in list(llm_index.keys()):
                if lk[0] == gt_rule and gt_prefix in lk[1]:
                    fallback_key = lk
                    break
            if fallback_key:
                llm_match = llm_index.pop(fallback_key)

        # Fuzzy fallback 2: threshold-based matching — same target, matching threshold
        if llm_match is None:
            gt_thresh = gt.get("threshold")
            if gt_thresh is not None:
                fallback_key = None
                for lk, lv in list(llm_index.items()):
                    lv_target = lk[1]
                    lv_thresh = lv.get("threshold")
                    # Match if target overlaps and threshold matches
                    target_match = (lv_target == gt_target or
                                    gt_target.split("_")[0] in lv_target or
                                    lv_target.split("_")[0] in gt_target)
                    if target_match and lv_thresh is not None:
                        try:
                            if abs(float(gt_thresh) - float(lv_thresh)) < 0.01:
                                fallback_key = lk
                                break
                        except (ValueError, TypeError):
                            pass
                if fallback_key:
                    llm_match = llm_index.pop(fallback_key)

        aligned.append({
            "gt": gt,
            "llm": llm_match,
            "matched": llm_match is not None,
        })

    # Any remaining LLM checks that didn't match ground truth
    # (hallucinated or extra checks) — record them separately
    extra_llm = list(llm_index.values())

    return aligned, extra_llm


# ─────────────────────────────────────────────────────────────────────
# Per-check scoring
# ─────────────────────────────────────────────────────────────────────

def score_check(gt: dict, llm: Optional[dict]) -> Dict[str, Any]:
    """
    Score a single aligned check pair.

    Metrics:
      - compliance_match: did the LLM get compliant/non-compliant right?
      - value_accuracy: how close is the LLM's reported value to ground truth?
      - threshold_match: did the LLM cite the correct NBC threshold?
      - detected: did the LLM produce a check for this rule at all?
    """
    if llm is None:
        return {
            "rule_id": gt["rule_id"],
            "target": gt["target"],
            "detected": False,
            "compliance_match": False,
            "value_accuracy": 0.0,
            "threshold_match": False,
            "score": 0.0,
        }

    # Compliance match (boolean agreement)
    gt_compliant = gt.get("compliant", True)
    llm_compliant = llm.get("compliant", True)
    compliance_match = (gt_compliant == llm_compliant)

    # Value accuracy (normalised absolute error, capped at 1.0)
    gt_val = gt.get("value")
    llm_val = llm.get("value")
    if gt_val is not None and llm_val is not None:
        try:
            gt_v = float(gt_val)
            llm_v = float(llm_val)
            if gt_v == 0:
                value_accuracy = 1.0 if abs(llm_v) < 0.01 else 0.0
            else:
                rel_error = abs(gt_v - llm_v) / abs(gt_v)
                value_accuracy = max(0.0, 1.0 - rel_error)
        except (ValueError, TypeError):
            value_accuracy = 0.0
    else:
        value_accuracy = 0.5  # partial credit if either is None

    # Threshold match
    gt_thresh = gt.get("threshold")
    llm_thresh = llm.get("threshold")
    threshold_match = False
    if gt_thresh is not None and llm_thresh is not None:
        try:
            threshold_match = abs(float(gt_thresh) - float(llm_thresh)) < 0.01
        except (ValueError, TypeError):
            threshold_match = str(gt_thresh) == str(llm_thresh)

    # Composite score (weighted)
    score = (
        0.50 * float(compliance_match)
        + 0.30 * value_accuracy
        + 0.20 * float(threshold_match)
    )

    return {
        "rule_id": gt["rule_id"],
        "target": gt["target"],
        "detected": True,
        "compliance_match": compliance_match,
        "value_accuracy": round(value_accuracy, 4),
        "threshold_match": threshold_match,
        "score": round(score, 4),
    }


# ─────────────────────────────────────────────────────────────────────
# Plan-level scoring
# ─────────────────────────────────────────────────────────────────────

def score_plan(
    ground_truth: List[dict],
    llm_response: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Score one LLM response for a single plan.

    Args:
        ground_truth: list of check-result dicts from rules engine
        llm_response: {"raw": str, "parsed": dict|None, "error": str|None}

    Returns a dict with per-check scores and aggregate metrics.
    """
    parsed = llm_response.get("parsed")

    # If the LLM response couldn't be parsed, everything scores zero
    if parsed is None:
        return {
            "parse_success": False,
            "parse_error": llm_response.get("error", "No parsed output"),
            "total_gt_checks": len(ground_truth),
            "detected_checks": 0,
            "detection_rate": 0.0,
            "mean_score": 0.0,
            "compliance_accuracy": 0.0,
            "value_accuracy": 0.0,
            "threshold_accuracy": 0.0,
            "per_check": [],
            "extra_llm_checks": 0,
            "hallucination_rate": 0.0,
        }

    llm_checks = parsed.get("checks", [])

    # Align and score
    aligned, extra = align_checks(ground_truth, llm_checks)

    per_check = []
    for pair in aligned:
        sc = score_check(pair["gt"], pair["llm"])
        per_check.append(sc)

    total = len(per_check)
    detected = sum(1 for s in per_check if s["detected"])
    detection_rate = detected / total if total > 0 else 0.0

    mean_score = (
        sum(s["score"] for s in per_check) / total if total > 0 else 0.0
    )
    compliance_acc = (
        sum(1 for s in per_check if s["compliance_match"]) / total
        if total > 0 else 0.0
    )
    value_acc = (
        sum(s["value_accuracy"] for s in per_check) / total
        if total > 0 else 0.0
    )
    threshold_acc = (
        sum(1 for s in per_check if s["threshold_match"]) / total
        if total > 0 else 0.0
    )

    total_llm_checks = len(llm_checks)
    hallucination_rate = (
        len(extra) / total_llm_checks if total_llm_checks > 0 else 0.0
    )

    return {
        "parse_success": True,
        "parse_error": None,
        "total_gt_checks": total,
        "detected_checks": detected,
        "detection_rate": round(detection_rate, 4),
        "mean_score": round(mean_score, 4),
        "compliance_accuracy": round(compliance_acc, 4),
        "value_accuracy": round(value_acc, 4),
        "threshold_accuracy": round(threshold_acc, 4),
        "per_check": per_check,
        "extra_llm_checks": len(extra),
        "hallucination_rate": round(hallucination_rate, 4),
    }


# ─────────────────────────────────────────────────────────────────────
# Aggregate scoring across plans
# ─────────────────────────────────────────────────────────────────────

# Rules checked once per plan. Their target string carries no information,
# so strict matching ignores it.
_PLAN_LEVEL_RULES = frozenset({
    "RD-HABITABLE", "VL-BATH-WINDOW", "VL-BATH-WINDOW-AREA", "FS-FRONTDOOR",
    "SF-COVERAGE", "SF-FAR", "SF-FOOTPRINT-CONSISTENCY",
})
# Rules with a maximum; every other rule has a minimum.
_UPPER_BOUND_RULES = frozenset({"RD-RATIO", "SF-COVERAGE", "SF-FAR"})


def _is_self_negated(entry: dict) -> bool:
    """True iff the entry explicitly says the check passes.

    Models often list every check they made in `violations_found` and mark
    the passing ones `"compliant": true`. Those are not accusations. A
    missing field still counts as a violation: being in the list is the claim.
    """
    flag = entry.get("compliant")
    return flag is True or (isinstance(flag, str) and flag.strip().lower() == "true")


def _strict_key(rule_id: str, norm_target: str) -> Tuple[str, str]:
    rule = (rule_id or "").upper()
    return rule, ("*" if rule in _PLAN_LEVEL_RULES else norm_target)


def _value_contradicts_claim(rule_id: str, entry: dict) -> bool:
    """True iff the value and threshold the model cites satisfy the rule."""
    try:
        value, threshold = float(entry["value"]), float(entry["threshold"])
    except (KeyError, TypeError, ValueError):
        return False
    if rule_id.upper() in _UPPER_BOUND_RULES:
        return value <= threshold
    return value >= threshold


def score_violation_detection(
    dataset_entry: dict,
    llm_response: Dict[str, Any],
    ground_truth_checks: List[dict],
    gated_rules: Optional[Iterable[str]] = None,
    count_self_negated: bool = False,
) -> Dict[str, Any]:
    """
    Score an LLM's ability to detect illegal plans.

    This is the key metric for the mutated-plan benchmark:
    can the LLM correctly identify plans with injected violations?

    Args:
        dataset_entry: from mutator.create_mixed_dataset(), contains
                       is_illegal, mutations_applied, etc.
        llm_response: {"raw": str, "parsed": dict|None, "error": str|None}
        ground_truth_checks: check results from rules engine on the
                             (possibly mutated) plan
        gated_rules: optional iterable of rule IDs to exclude from the
                     "mutation-only" scoring path (Route 2). Defaults to
                     DEFAULT_GATED_RULES (VL-RATIO, SF-COVERAGE, SF-FAR) —
                     the rules that cannot be fairly evaluated on ResPlan
                     source data. The output dict includes both the
                     legacy fields (all rules) and new `gated_*` /
                     `mutation_only_*` fields that exclude these rules
                     from binary classification and false-positive counts.
        count_self_negated: True restores the original v1 behaviour, which
                     counted entries marked `compliant: true` as violations.
                     Only for reproducing the originally published numbers.

    Returns scoring dict with binary detection + per-violation granularity.
    """
    is_illegal = dataset_entry.get("is_illegal", False)
    mutations = dataset_entry.get("mutations_applied", [])
    parsed = llm_response.get("parsed")
    gated = _resolve_gated(gated_rules)

    # Strict ground truth: exact (rule, target) pairs on in-scope rules.
    strict_gt = {
        _strict_key(gt.get("rule_id", ""), _normalise_target(gt.get("target", "")))
        for gt in ground_truth_checks
        if not gt.get("compliant", True)
        and (gt.get("rule_id", "") or "").upper() not in gated
    }
    strict_mutations = [
        key for key in (
            _strict_key(m.get("rule_id", ""), _normalise_target(m.get("target", "")))
            for m in mutations
        )
        if key in strict_gt
    ]

    if parsed is None:
        return {
            "parse_success": False,
            "is_illegal": is_illegal,
            "llm_says_illegal": None,
            "binary_correct": False,
            "n_mutations_injected": len(mutations),
            "n_violations_found_by_llm": 0,
            "mutations_detected": 0,
            "mutations_missed": len(mutations),
            "false_positives": 0,
            "per_mutation": [],
            # Gated / mutation-only fields (Route 1 + 2)
            "gated_rules": sorted(gated),
            "mutation_only_llm_says_illegal": None,
            "mutation_only_binary_correct": False,
            "mutation_only_n_mutations_injected": sum(
                1 for m in mutations
                if m.get("rule_id", "").upper() not in gated
            ),
            "mutation_only_mutations_detected": 0,
            "mutation_only_mutations_missed": sum(
                1 for m in mutations
                if m.get("rule_id", "").upper() not in gated
            ),
            "mutation_only_false_positives": 0,
            "mutation_only_n_violations_found_by_llm": 0,
            "difficulty": dataset_entry.get("difficulty"),
            "self_negated_entries": 0,
            "strict_true_positives": 0,
            "strict_flags": 0,
            "strict_gt_violations": len(strict_gt),
            "strict_exact_match": False,
            "strict_mutations_injected": len(strict_mutations),
            "strict_mutations_detected": 0,
            "value_checked_says_illegal": None,
        }

    # Did the LLM flag it as non-compliant overall?
    llm_says_illegal = not parsed.get("overall_compliant", True)

    # Binary classification: did the LLM get legal/illegal right?
    binary_correct = (llm_says_illegal == is_illegal)

    # Collect all violations reported by the LLM
    llm_violations = parsed.get("violations_found", []) or []
    # Also check the "checks" field (combined prompt format)
    if not llm_violations and "checks" in parsed:
        llm_violations = [c for c in parsed["checks"] if not c.get("compliant", True)]

    # Drop entries the model itself marks as passing.
    n_self_negated = sum(1 for v in llm_violations if _is_self_negated(v))
    if not count_self_negated:
        llm_violations = [v for v in llm_violations if not _is_self_negated(v)]

    n_llm_violations = len(llm_violations)

    # Match each injected mutation against LLM's found violations
    # Pre-normalise all LLM violations once
    normalised_llm_violations = []
    for lv in llm_violations:
        norm_rule = _normalise_rule_id(
            lv.get("rule_id", ""),
            category=lv.get("category", ""),
            target=lv.get("target", ""),
            reasoning=lv.get("reasoning", ""),
            threshold=lv.get("threshold"),
            value=lv.get("value"),
        )
        norm_target = _normalise_target(lv.get("target", ""))
        normalised_llm_violations.append((norm_rule, norm_target, lv))

    per_mutation = []
    mutations_detected = 0
    for mut in mutations:
        mut_rule = mut.get("rule_id", "").upper()
        mut_target = _normalise_target(mut.get("target", ""))
        mut_prefix = mut_target.split("_")[0]

        # Try to find a matching LLM violation
        found = False
        for lv_rule, lv_target, lv in normalised_llm_violations:
            # Exact match on normalised rule + target
            if mut_rule == lv_rule and mut_target == lv_target:
                found = True
                break
            # Fuzzy: same rule_id, target shares room type prefix
            if mut_rule == lv_rule and mut_prefix in lv_target:
                found = True
                break
            # Fuzzy: same rule_id, target prefix matches
            if mut_rule == lv_rule and lv_target.split("_")[0] == mut_prefix:
                found = True
                break

        per_mutation.append({
            "rule_id": mut["rule_id"],
            "target": mut["target"],
            "category": mut["category"],
            "detected": found,
            "mutated_value": mut["mutated_value"],
            "threshold": mut["threshold"],
        })
        if found:
            mutations_detected += 1

    # False positives: LLM violations that don't match any actual mutation
    # AND the ground truth says the original was compliant for that check
    gt_non_compliant_keys = set()
    for gt in ground_truth_checks:
        if not gt.get("compliant", True):
            key = (gt.get("rule_id", "").upper(),
                   _normalise_target(gt.get("target", "")))
            gt_non_compliant_keys.add(key)
            # Also add the prefix-only key for fuzzy matching
            prefix = _normalise_target(gt.get("target", "")).split("_")[0]
            gt_non_compliant_keys.add((gt.get("rule_id", "").upper(), prefix))

    false_positives = 0
    for lv_rule, lv_target, lv in normalised_llm_violations:
        key = (lv_rule, lv_target)
        prefix_key = (lv_rule, lv_target.split("_")[0])
        # It's a false positive if ground truth says it's actually compliant
        if key not in gt_non_compliant_keys and prefix_key not in gt_non_compliant_keys:
            false_positives += 1

    # ─────────────────────────────────────────────────────────────────
    # Gated / mutation-only scoring (Route 1 + 2)
    # ─────────────────────────────────────────────────────────────────
    # Filter LLM violations to non-gated rules only. The LLM is deemed
    # to have flagged the plan as illegal (in mutation-only mode) iff it
    # reported at least one non-gated violation. This strips out the
    # VL-RATIO / SF-COVERAGE noise that would otherwise drive binary
    # accuracy through 100% FPR on legal plans.
    non_gated_llm_violations = [
        (r, t, v) for (r, t, v) in normalised_llm_violations
        if r.upper() not in gated
    ]
    mutation_only_n_llm_violations = len(non_gated_llm_violations)
    mutation_only_llm_says_illegal = mutation_only_n_llm_violations > 0
    mutation_only_binary_correct = (
        mutation_only_llm_says_illegal == is_illegal
    )

    # Restrict the ground-truth non-compliant key set to non-gated rules
    # so LLM flags on gated rules that happen to match GT aren't given
    # credit in the mutation-only path.
    mutation_only_gt_keys: set = set()
    for gt in ground_truth_checks:
        rid = (gt.get("rule_id", "") or "").upper()
        if rid in gated:
            continue
        if not gt.get("compliant", True):
            tgt = _normalise_target(gt.get("target", ""))
            mutation_only_gt_keys.add((rid, tgt))
            mutation_only_gt_keys.add((rid, tgt.split("_")[0]))

    # Restrict mutation set to non-gated rules — we don't score models
    # on their ability to detect mutations we also can't fairly evaluate.
    # Ghost-mutation guard: also exclude mutations where the corresponding
    # GT check is compliant=True.  This happens when the mutator targets a
    # bedroom using the primary-bedroom threshold (9.5 m² / 2.4 m) but the
    # rules engine applies the secondary-bedroom relaxation (7.5 m² / 2.1 m)
    # for the 2nd-largest bedroom, so the mutated value still passes.
    # Such mutations are undetectable by any model and must not inflate the
    # denominator (or the numerator when the LLM happens to flag them).
    mutation_only_mutation_keys: set = set()
    mutation_only_mutations = []
    for mut in mutations:
        rid = (mut.get("rule_id", "") or "").upper()
        if rid in gated:
            continue
        tgt = _normalise_target(mut.get("target", ""))
        key        = (rid, tgt)
        prefix_key = (rid, tgt.split("_")[0])
        # Skip ghost mutations: non-gated mutations with no matching
        # non-compliant GT check (mutated value still within relaxed threshold).
        if key not in mutation_only_gt_keys and prefix_key not in mutation_only_gt_keys:
            continue
        mutation_only_mutations.append(mut)
        mutation_only_mutation_keys.add((rid, tgt))
        mutation_only_mutation_keys.add((rid, tgt.split("_")[0]))

    # Mutation-only FP count: an LLM flag on a non-gated rule is a FP
    # unless GT marks it non-compliant OR it matches an injected
    # non-gated mutation.
    mutation_only_fp = 0
    for lv_rule, lv_target, _lv in non_gated_llm_violations:
        lv_rule_u = lv_rule.upper()
        key = (lv_rule_u, lv_target)
        prefix_key = (lv_rule_u, lv_target.split("_")[0])
        if (key in mutation_only_gt_keys
                or prefix_key in mutation_only_gt_keys):
            continue
        if (key in mutation_only_mutation_keys
                or prefix_key in mutation_only_mutation_keys):
            continue
        mutation_only_fp += 1

    # Mutation-only mutation detection count: only count detections of
    # non-gated, non-ghost mutations (those present in mutation_only_mutation_keys).
    mutation_only_detected = sum(
        1 for pm in per_mutation
        if (pm.get("rule_id", "") or "").upper() not in gated
        and pm.get("detected")
        and (
            ((pm.get("rule_id", "") or "").upper(),
             _normalise_target(pm.get("target", ""))) in mutation_only_mutation_keys
            or
            ((pm.get("rule_id", "") or "").upper(),
             _normalise_target(pm.get("target", "")).split("_")[0]) in mutation_only_mutation_keys
        )
    )

    # Strict scoring: exact (rule, target) pairs, duplicates counted once.
    strict_flags = {_strict_key(r, t) for r, t, _v in non_gated_llm_violations}
    strict_tp = len(strict_flags & strict_gt)

    # Diagnostic only: would the plan still be flagged if code, not the model,
    # compared the cited value with the cited threshold? This corrects model
    # mistakes, so it must not be reported as the model's own accuracy.
    value_checked_says_illegal = any(
        not _value_contradicts_claim(r, v) for r, _t, v in non_gated_llm_violations
    )

    return {
        "parse_success": True,
        "is_illegal": is_illegal,
        "llm_says_illegal": llm_says_illegal,
        "binary_correct": binary_correct,
        "n_mutations_injected": len(mutations),
        "n_violations_found_by_llm": n_llm_violations,
        "mutations_detected": mutations_detected,
        "mutations_missed": len(mutations) - mutations_detected,
        "false_positives": false_positives,
        "per_mutation": per_mutation,
        "difficulty": dataset_entry.get("difficulty"),
        # ── Mutation-only / gated scoring (Route 1 + 2) ────────────
        "gated_rules": sorted(gated),
        "mutation_only_llm_says_illegal": mutation_only_llm_says_illegal,
        "mutation_only_binary_correct": mutation_only_binary_correct,
        "mutation_only_n_mutations_injected": len(mutation_only_mutations),
        "mutation_only_mutations_detected": mutation_only_detected,
        "mutation_only_mutations_missed": (
            len(mutation_only_mutations) - mutation_only_detected
        ),
        "mutation_only_false_positives": mutation_only_fp,
        "mutation_only_n_violations_found_by_llm": mutation_only_n_llm_violations,
        "self_negated_entries": n_self_negated,
        # ── Strict per-violation scoring (in-scope rules) ──────────
        "strict_true_positives": strict_tp,
        "strict_flags": len(strict_flags),
        "strict_gt_violations": len(strict_gt),
        "strict_exact_match": strict_flags == strict_gt,
        "strict_mutations_injected": len(strict_mutations),
        "strict_mutations_detected": sum(1 for k in strict_mutations if k in strict_flags),
        "value_checked_says_illegal": value_checked_says_illegal,
    }


def aggregate_violation_detection(scores: List[dict]) -> Dict[str, Any]:
    """
    Aggregate violation-detection scores into benchmark metrics.

    Computes:
      - Binary accuracy (legal vs illegal classification)
      - True Positive Rate (sensitivity/recall for illegal plans)
      - True Negative Rate (specificity for legal plans)
      - False Positive Rate
      - Per-mutation detection rate
      - F1 score
      - Breakdown by difficulty tier
    """
    n = len(scores)
    if n == 0:
        return {"n_plans": 0}

    # Binary classification. An unparsed response has verdict None and is an
    # error on either class; it must never count as a correct "legal" verdict.
    def _confusion(key):
        tp = sum(1 for s in scores if s["is_illegal"] and s.get(key))
        tn = sum(1 for s in scores if not s["is_illegal"] and s.get(key) is False)
        n_illegal = sum(1 for s in scores if s["is_illegal"])
        return tp, tn, (n - n_illegal) - tn, n_illegal - tp

    tp, tn, fp, fn = _confusion("llm_says_illegal")

    accuracy = (tp + tn) / n if n > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Per-mutation detection
    total_mutations = sum(s.get("n_mutations_injected", 0) for s in scores)
    mutations_detected = sum(s.get("mutations_detected", 0) for s in scores)
    mutation_detection_rate = (
        mutations_detected / total_mutations if total_mutations > 0 else 0.0
    )

    total_false_positives = sum(s.get("false_positives", 0) for s in scores)
    parse_success_rate = sum(1 for s in scores if s.get("parse_success")) / n

    # By difficulty
    by_difficulty = {}
    for diff in ["subtle", "medium", "obvious"]:
        tier = [s for s in scores if s.get("difficulty") == diff]
        if tier:
            tier_tp = sum(1 for s in tier if s.get("llm_says_illegal"))
            tier_muts = sum(s.get("n_mutations_injected", 0) for s in tier)
            tier_det = sum(s.get("mutations_detected", 0) for s in tier)
            by_difficulty[diff] = {
                "n_plans": len(tier),
                "binary_recall": round(tier_tp / len(tier), 4) if tier else 0.0,
                "mutation_detection_rate": round(
                    tier_det / tier_muts, 4
                ) if tier_muts > 0 else 0.0,
            }

    # By category
    by_category = defaultdict(lambda: {"detected": 0, "total": 0})
    for s in scores:
        for pm in s.get("per_mutation", []):
            cat = pm.get("category", "other")
            by_category[cat]["total"] += 1
            if pm.get("detected"):
                by_category[cat]["detected"] += 1

    cat_rates = {}
    for cat, v in by_category.items():
        cat_rates[cat] = {
            "total": v["total"],
            "detected": v["detected"],
            "detection_rate": round(v["detected"] / v["total"], 4) if v["total"] > 0 else 0.0,
        }

    # ─────────────────────────────────────────────────────────────────
    # Mutation-only / gated aggregation (Route 1 + 2)
    # ─────────────────────────────────────────────────────────────────
    mo_tp, mo_tn, mo_fp, mo_fn = _confusion("mutation_only_llm_says_illegal")
    mo_accuracy = (mo_tp + mo_tn) / n if n > 0 else 0.0
    mo_precision = mo_tp / (mo_tp + mo_fp) if (mo_tp + mo_fp) > 0 else 0.0
    mo_recall = mo_tp / (mo_tp + mo_fn) if (mo_tp + mo_fn) > 0 else 0.0
    mo_f1 = (
        2 * mo_precision * mo_recall / (mo_precision + mo_recall)
        if (mo_precision + mo_recall) > 0 else 0.0
    )
    mo_specificity = mo_tn / (mo_tn + mo_fp) if (mo_tn + mo_fp) > 0 else 0.0
    mo_fpr = mo_fp / (mo_fp + mo_tn) if (mo_fp + mo_tn) > 0 else 0.0

    mo_total_mutations = sum(s.get("mutation_only_n_mutations_injected", 0) for s in scores)
    mo_mutations_detected = sum(s.get("mutation_only_mutations_detected", 0) for s in scores)
    mo_mutation_rate = (
        mo_mutations_detected / mo_total_mutations if mo_total_mutations > 0 else 0.0
    )
    mo_total_fp = sum(s.get("mutation_only_false_positives", 0) for s in scores)

    # Mutation-only by-difficulty
    mo_by_difficulty = {}
    for diff in ["subtle", "medium", "obvious"]:
        tier = [s for s in scores if s.get("difficulty") == diff]
        if tier:
            tier_tp_mo = sum(1 for s in tier if s.get("mutation_only_llm_says_illegal"))
            tier_muts_mo = sum(s.get("mutation_only_n_mutations_injected", 0) for s in tier)
            tier_det_mo = sum(s.get("mutation_only_mutations_detected", 0) for s in tier)
            mo_by_difficulty[diff] = {
                "n_plans": len(tier),
                "binary_recall": round(tier_tp_mo / len(tier), 4) if tier else 0.0,
                "mutation_detection_rate": round(
                    tier_det_mo / tier_muts_mo, 4
                ) if tier_muts_mo > 0 else 0.0,
            }

    # Mutation-only by-category (drop gated categories implicitly since
    # the mutations were already filtered in score_violation_detection)
    gated_seen = set()
    for s in scores:
        gated_seen.update(s.get("gated_rules", []) or [])
    mo_by_category = defaultdict(lambda: {"detected": 0, "total": 0})
    for s in scores:
        for pm in s.get("per_mutation", []):
            if (pm.get("rule_id", "") or "").upper() in gated_seen:
                continue
            cat = pm.get("category", "other")
            mo_by_category[cat]["total"] += 1
            if pm.get("detected"):
                mo_by_category[cat]["detected"] += 1
    mo_cat_rates = {
        cat: {
            "total": v["total"],
            "detected": v["detected"],
            "detection_rate": round(v["detected"] / v["total"], 4) if v["total"] > 0 else 0.0,
        }
        for cat, v in mo_by_category.items()
    }

    # Strict per-violation metrics (exact rule + target, in-scope rules)
    def _total(key):
        return sum(s.get(key, 0) or 0 for s in scores)

    def _ratio(a, b):
        return round(a / b, 4) if b else 0.0

    st_tp, st_flags, st_gt = (
        _total("strict_true_positives"), _total("strict_flags"),
        _total("strict_gt_violations"),
    )
    vc_tp, vc_tn, _, _ = _confusion("value_checked_says_illegal")
    strict = {
        "precision": _ratio(st_tp, st_flags),
        "recall": _ratio(st_tp, st_gt),
        "f1_score": _ratio(2 * st_tp, st_flags + st_gt),
        "exact_match_rate": _ratio(_total("strict_exact_match"), n),
        "mutation_detection_rate": _ratio(
            _total("strict_mutations_detected"), _total("strict_mutations_injected")),
        "true_positives": st_tp,
        "flags": st_flags,
        "gt_violations": st_gt,
        "self_negated_entries": _total("self_negated_entries"),
        "diagnostic_value_checked_accuracy": _ratio(vc_tp + vc_tn, n),
    }

    return {
        "n_plans": n,
        "parse_success_rate": round(parse_success_rate, 4),
        "strict": strict,
        # ── Legacy (all rules) ────────────────────────────────────
        "binary_accuracy": round(accuracy, 4),
        "true_positive_rate_recall": round(recall, 4),
        "true_negative_rate_specificity": round(specificity, 4),
        "false_positive_rate": round(fpr, 4),
        "precision": round(precision, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "total_mutations_injected": total_mutations,
        "total_mutations_detected": mutations_detected,
        "mutation_detection_rate": round(mutation_detection_rate, 4),
        "total_false_positives": total_false_positives,
        "by_difficulty": by_difficulty,
        "by_category": cat_rates,
        # ── Mutation-only (Route 1 + 2) — primary reporting path ───
        "gated_rules": sorted(gated_seen) if gated_seen else sorted(DEFAULT_GATED_RULES),
        "mutation_only": {
            "binary_accuracy": round(mo_accuracy, 4),
            "true_positive_rate_recall": round(mo_recall, 4),
            "true_negative_rate_specificity": round(mo_specificity, 4),
            "false_positive_rate": round(mo_fpr, 4),
            "precision": round(mo_precision, 4),
            "f1_score": round(mo_f1, 4),
            "confusion_matrix": {"tp": mo_tp, "tn": mo_tn, "fp": mo_fp, "fn": mo_fn},
            "total_mutations_injected": mo_total_mutations,
            "total_mutations_detected": mo_mutations_detected,
            "mutation_detection_rate": round(mo_mutation_rate, 4),
            "total_false_positives": mo_total_fp,
            "by_difficulty": mo_by_difficulty,
            "by_category": mo_cat_rates,
        },
    }


def aggregate_scores(plan_scores: List[dict]) -> Dict[str, Any]:
    """
    Aggregate per-plan scores into benchmark-level metrics.
    """
    n = len(plan_scores)
    if n == 0:
        return {"n_plans": 0}

    def _mean(key):
        vals = [s[key] for s in plan_scores if key in s]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    # Per-category breakdown
    category_scores = defaultdict(lambda: {
        "compliance_correct": 0, "total": 0,
        "value_acc_sum": 0.0, "score_sum": 0.0,
    })
    for ps in plan_scores:
        for chk in ps.get("per_check", []):
            # Infer category from rule_id prefix
            rid = chk.get("rule_id", "")
            if rid.startswith("RD"):
                cat = "room_dimensions"
            elif rid.startswith("VL"):
                cat = "ventilation_light"
            elif rid.startswith("FS"):
                cat = "fire_safety_egress"
            elif rid.startswith("SF"):
                cat = "setbacks_far"
            else:
                cat = "other"

            cs = category_scores[cat]
            cs["total"] += 1
            if chk.get("compliance_match"):
                cs["compliance_correct"] += 1
            cs["value_acc_sum"] += chk.get("value_accuracy", 0.0)
            cs["score_sum"] += chk.get("score", 0.0)

    cat_summary = {}
    for cat, cs in category_scores.items():
        t = cs["total"]
        cat_summary[cat] = {
            "total_checks": t,
            "compliance_accuracy": round(cs["compliance_correct"] / t, 4) if t > 0 else 0.0,
            "mean_value_accuracy": round(cs["value_acc_sum"] / t, 4) if t > 0 else 0.0,
            "mean_score": round(cs["score_sum"] / t, 4) if t > 0 else 0.0,
        }

    return {
        "n_plans": n,
        "parse_success_rate": round(
            sum(1 for s in plan_scores if s.get("parse_success")) / n, 4
        ),
        "mean_detection_rate": _mean("detection_rate"),
        "mean_compliance_accuracy": _mean("compliance_accuracy"),
        "mean_value_accuracy": _mean("value_accuracy"),
        "mean_threshold_accuracy": _mean("threshold_accuracy"),
        "mean_score": _mean("mean_score"),
        "mean_hallucination_rate": _mean("hallucination_rate"),
        "by_category": cat_summary,
    }
