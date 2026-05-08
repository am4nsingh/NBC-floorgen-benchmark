"""
FloorPlanGenerator — thin wrapper around a BaseLLMClient that:
  1. builds a prompt from a Spec
  2. calls the LLM
  3. parses the response into a plan dict

Provider-agnostic: works with OpenAIClient, AnthropicClient, GeminiClient,
or OllamaClient — the same interface as the existing benchmark code.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from nbc_benchmark.llm_clients.base import BaseLLMClient
from nbc_benchmark.generation.prompts import (
    build_prompt,
    build_correction_user_prompt,
    PROMPT_STYLES,
)
from nbc_benchmark.generation.parser import parse_plan_response
from nbc_benchmark.generation.specs import Spec
from nbc_benchmark.generation.two_stage import fill_from_rooms

logger = logging.getLogger(__name__)


class FloorPlanGenerator:
    """Generate floor plans for a given Spec using an LLM client.

    If `two_stage=True`, the generator asks the LLM for rooms only (forcing
    style='rooms_only' on generate()) and then fills ventilation / egress /
    coverage / openings deterministically. This removes arithmetic error
    from the numeric compliance signal.
    """

    def __init__(
        self,
        client: BaseLLMClient,
        style: str = "zero_shot",
        two_stage: bool = False,
    ):
        if style not in PROMPT_STYLES:
            raise ValueError(
                f"Unknown prompt style '{style}'. Choose from: {list(PROMPT_STYLES)}"
            )
        self.client = client
        self.style = style
        self.two_stage = two_stage

        # Two-stage mode: stage 1 uses the rooms_only prompt. We remember
        # the user's declared style so reports still attribute results to
        # the right experiment arm ("rule_grounded + two_stage", etc.).
        self._stage1_style = "rooms_only" if two_stage else style

    # ── Basic generation ────────────────────────────────────────────

    def generate(self, spec: Spec) -> Dict[str, Any]:
        """
        Generate a plan for `spec`.

        Returns:
            {
                "spec_id":      str,
                "style":        str,
                "raw":          str,    — LLM response text
                "parsed":       dict | None,
                "parse_error":  str  | None,
                "llm_error":    str  | None,
                "method":       str,     — how it was parsed
            }
        """
        system_prompt, user_prompt = build_prompt(spec, style=self._stage1_style)
        result = self._call_and_parse(
            spec, system_prompt, user_prompt,
            parse_style_override=self._stage1_style,
        )

        # Stage 2: deterministic fill of the non-room fields.
        if self.two_stage and result.get("parsed") is not None:
            filled, filled_keys = fill_from_rooms(result["parsed"], spec)
            result["parsed"] = filled
            result["stage2_filled"] = filled_keys
            # Expose the *effective* style for downstream reporting.
            result["style"] = f"{self.style}+two_stage"
        return result

    # ── Correction / self-refinement ────────────────────────────────

    def generate_correction(
        self,
        spec: Spec,
        previous_plan_json: str,
        violations_text: str,
    ) -> Dict[str, Any]:
        """
        Generate a corrected plan given a previous attempt and its violations.
        The correction path always uses JSON output — not code_gen — for
        reliability of the feedback loop.
        """
        from nbc_benchmark.generation.prompts import _SYSTEM_JSON  # noqa: WPS450

        user_prompt = build_correction_user_prompt(
            spec, previous_plan_json, violations_text,
        )
        return self._call_and_parse(
            spec, _SYSTEM_JSON, user_prompt, force_json_parse=True,
        )

    # ── Internals ───────────────────────────────────────────────────

    def _call_and_parse(
        self,
        spec: Spec,
        system_prompt: str,
        user_prompt: str,
        force_json_parse: bool = False,
        parse_style_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        # Call the LLM
        try:
            raw = self.client.call(system_prompt, user_prompt)
        except Exception as e:
            logger.warning("LLM call failed for %s: %s", spec.spec_id, e)
            return {
                "spec_id": spec.spec_id,
                "style": self.style,
                "raw": "",
                "parsed": None,
                "parse_error": None,
                "llm_error": str(e),
                "method": "none",
            }

        # Parse the response. Parser dispatches by style (code_gen uses the
        # sandbox; chain_of_thought prefers text after ## JSON:; rooms_only
        # uses plain JSON).
        if force_json_parse:
            parse_style = "zero_shot"
        elif parse_style_override is not None:
            parse_style = parse_style_override
        else:
            parse_style = self.style
        parsed = parse_plan_response(raw, style=parse_style)

        return {
            "spec_id": spec.spec_id,
            "style": self.style,
            "raw": raw,
            "parsed": parsed["parsed"],
            "parse_error": parsed["error"],
            "llm_error": None,
            "method": parsed["method"],
        }
