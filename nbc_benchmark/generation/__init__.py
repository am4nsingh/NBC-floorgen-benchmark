"""
NBC Floor Plan Generation module.

Generates floor plans (as JSON matching the nbc_rules schema) using LLMs,
verifies them with the existing compliance engine, and supports iterative
correction (verifier-in-the-loop).

Public entry points:
    - specs.build_spec_set(...)         → list[Spec]
    - prompts.build_prompt(spec, style) → (system_prompt, user_prompt)
    - generator.FloorPlanGenerator      → wraps a BaseLLMClient
    - validator.validate_generated_plan → runs evaluate_plan + schema check
    - pipeline.run_generation           → batch orchestration
"""

from nbc_benchmark.generation.specs import Spec, build_spec_set, DEFAULT_SPEC_SET
from nbc_benchmark.generation.prompts import build_prompt, PROMPT_STYLES
from nbc_benchmark.generation.parser import parse_plan_response
from nbc_benchmark.generation.generator import FloorPlanGenerator
from nbc_benchmark.generation.validator import (
    validate_generated_plan,
    schema_fidelity_check,
)
from nbc_benchmark.generation.feedback import (
    build_correction_prompt,
    iterative_generate,
)

__all__ = [
    "Spec",
    "build_spec_set",
    "DEFAULT_SPEC_SET",
    "build_prompt",
    "PROMPT_STYLES",
    "parse_plan_response",
    "FloorPlanGenerator",
    "validate_generated_plan",
    "schema_fidelity_check",
    "build_correction_prompt",
    "iterative_generate",
]
