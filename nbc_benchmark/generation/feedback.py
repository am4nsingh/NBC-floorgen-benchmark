"""
Iterative correction (verifier-in-the-loop).

Algorithm:
    1. Generate a plan from spec.
    2. Run validate_generated_plan on it.
    3. If any rule fails, convert failures → correction prompt and call
       the LLM again.
    4. Repeat up to `max_rounds` times, or until compliance_rate == 1.0.

Every round's compliance rate, fix rate, and regression rate is recorded
so we can plot learning curves and analyse where the model gets stuck.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from nbc_benchmark.generation.generator import FloorPlanGenerator
from nbc_benchmark.generation.specs import Spec
from nbc_benchmark.generation.validator import validate_generated_plan

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Violation → correction prompt
# ─────────────────────────────────────────────────────────────────────

def build_correction_prompt(checks: List[dict], max_items: int = 25) -> str:
    """
    Format failed checks into a concise, structured violation list
    that the LLM can act on.
    """
    failed = [c for c in checks if not c.get("compliant", True)]
    if not failed:
        return "No violations."

    failed = failed[:max_items]  # don't flood the context window

    lines = []
    for v in failed:
        rule = v.get("rule_id", "?")
        target = v.get("target", "?")
        val = v.get("value", "?")
        thr = v.get("threshold", "?")
        details = v.get("details", "") or ""
        lines.append(
            f"- [{rule}] {target}: measured={val}, required={thr}. {details}".rstrip()
        )
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# Round-over-round diff: fix rate + regression rate
# ─────────────────────────────────────────────────────────────────────

def _rule_key(check: dict) -> str:
    """Unique key per-rule-per-target. Two rounds are comparable by this key."""
    return f"{check.get('rule_id')}::{check.get('target')}"


def round_delta(prev_checks: List[dict], curr_checks: List[dict]) -> Dict[str, Any]:
    """
    Compare two rounds' check results.

    Returns:
        fix_rate:        fraction of prev-failed rules now passing
        regression_rate: fraction of prev-passed rules now failing
        fixed:           [rule_key, ...]
        regressed:       [rule_key, ...]
    """
    if prev_checks is None or curr_checks is None:
        return {"fix_rate": None, "regression_rate": None, "fixed": [], "regressed": []}

    prev_status = {_rule_key(c): c.get("compliant", False) for c in prev_checks}
    curr_status = {_rule_key(c): c.get("compliant", False) for c in curr_checks}

    prev_failed = [k for k, ok in prev_status.items() if not ok]
    prev_passed = [k for k, ok in prev_status.items() if ok]

    fixed = [k for k in prev_failed if curr_status.get(k, False)]
    regressed = [k for k in prev_passed if not curr_status.get(k, False)]

    fix_rate = (len(fixed) / len(prev_failed)) if prev_failed else None
    regression_rate = (len(regressed) / len(prev_passed)) if prev_passed else None

    return {
        "fix_rate": fix_rate,
        "regression_rate": regression_rate,
        "fixed": fixed,
        "regressed": regressed,
    }


# ─────────────────────────────────────────────────────────────────────
# Iterative generation loop
# ─────────────────────────────────────────────────────────────────────

def iterative_generate(
    generator: FloorPlanGenerator,
    spec: Spec,
    max_rounds: int = 5,
    categories: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Run verifier-in-the-loop generation.

    Returns:
        {
            "spec_id":     str,
            "style":       str,
            "max_rounds":  int,
            "rounds": [   # one entry per round executed
                {
                    "round": int (0 = first generation),
                    "parsed": dict | None,
                    "parse_error": str | None,
                    "llm_error": str | None,
                    "raw": str,
                    "summary": {...} | None,
                    "delta": {"fix_rate": float|None, "regression_rate": float|None,
                              "fixed": [..], "regressed": [..]},
                }
            ],
            "final_round":        int,
            "final_summary":      dict | None,
            "converged":          bool,    # True iff compliance_rate == 1.0
        }
    """
    rounds: List[Dict[str, Any]] = []
    prev_checks: Optional[List[dict]] = None

    # Round 0 — initial generation
    gen = generator.generate(spec)
    val = validate_generated_plan(gen.get("parsed"), categories=categories)
    rounds.append({
        "round": 0,
        "parsed": gen.get("parsed"),
        "parse_error": gen.get("parse_error"),
        "llm_error": gen.get("llm_error"),
        "raw": gen.get("raw", ""),
        "schema": val.get("schema"),
        "summary": val.get("summary"),
        "checks": val.get("checks"),
        "delta": {"fix_rate": None, "regression_rate": None, "fixed": [], "regressed": []},
    })
    prev_checks = val.get("checks")
    prev_parsed = gen.get("parsed")

    converged = bool(val.get("summary") and val["summary"].get("failed") == 0)

    # Correction rounds
    for round_i in range(1, max_rounds + 1):
        if converged:
            break
        if prev_parsed is None or prev_checks is None:
            # Can't correct without a previous plan + violations
            break

        violations_text = build_correction_prompt(prev_checks)
        prev_json_str = json.dumps(prev_parsed, indent=2)

        gen = generator.generate_correction(spec, prev_json_str, violations_text)
        val = validate_generated_plan(gen.get("parsed"), categories=categories)

        delta = round_delta(prev_checks, val.get("checks"))
        rounds.append({
            "round": round_i,
            "parsed": gen.get("parsed"),
            "parse_error": gen.get("parse_error"),
            "llm_error": gen.get("llm_error"),
            "raw": gen.get("raw", ""),
            "schema": val.get("schema"),
            "summary": val.get("summary"),
            "checks": val.get("checks"),
            "delta": delta,
        })

        prev_checks = val.get("checks")
        prev_parsed = gen.get("parsed")
        converged = bool(val.get("summary") and val["summary"].get("failed") == 0)

    return {
        "spec_id": spec.spec_id,
        "style": generator.style,
        "max_rounds": max_rounds,
        "rounds": rounds,
        "final_round": rounds[-1]["round"],
        "final_summary": rounds[-1]["summary"],
        "converged": converged,
    }
