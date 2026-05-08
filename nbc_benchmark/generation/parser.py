"""
Robust parser for LLM-generated floor plan responses.

Handles several formats:
  - raw JSON (ideal case)
  - JSON wrapped in ```json ... ``` fences (common with code-gen LLMs)
  - Chain-of-thought responses with prose reasoning followed by
    `## JSON:` (or similar) and the plan body
  - Python function source from `code_gen` prompts — executed in a
    restricted namespace to extract the returned dict
"""

from __future__ import annotations

import ast
import json
import logging
import re
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# JSON parsing
# ─────────────────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json|python)?\s*\n?(.*?)```", re.DOTALL)

# Matches a "## JSON" / "## Json" / "JSON:" / "### JSON" header introducing
# the final plan body. We split on the last occurrence so any mentions of the
# word "JSON" earlier in the reasoning don't confuse the extractor.
_JSON_SECTION_RE = re.compile(
    r"(?im)^\s*(?:#{1,3}\s*)?json\s*[:\-]?\s*$"
)


def _strip_fences(text: str) -> str:
    """Remove ```json ... ``` or ```python ... ``` fences if present."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _split_after_json_header(text: str) -> Optional[str]:
    """
    If the text contains a `## JSON:` / `JSON:` style header, return everything
    after the last such header. Otherwise return None.
    """
    if not text:
        return None
    matches = list(_JSON_SECTION_RE.finditer(text))
    if not matches:
        return None
    last = matches[-1]
    return text[last.end():].strip()


def _extract_first_json_object(text: str) -> Optional[str]:
    """
    Find the first balanced `{ ... }` block in text. Handles nested braces
    and ignores braces inside strings. Returns None if no balanced block found.
    """
    text = text.strip()
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == "\\" and in_str:
            escape = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_json_plan(raw: str) -> Tuple[Optional[dict], Optional[str]]:
    """
    Try hard to parse a JSON object out of an LLM response.

    Returns (parsed_dict, error_message). Exactly one of the two will be
    non-None on a successful parse / failure.

    Handles chain-of-thought style responses where the plan appears after
    a `## JSON:` (or similar) header by preferring the content after the
    last such header.
    """
    if not raw or not raw.strip():
        return None, "empty response"

    # 0) chain-of-thought: if a "## JSON:" header is present, prefer
    #    everything after the LAST header — the reasoning above it may
    #    itself contain brace-wrapped snippets that would confuse the
    #    balanced-brace extractor.
    after_header = _split_after_json_header(raw)
    if after_header:
        cleaned_after = _strip_fences(after_header)
        try:
            return json.loads(cleaned_after), None
        except json.JSONDecodeError:
            block = _extract_first_json_object(cleaned_after)
            if block is not None:
                try:
                    return json.loads(block), None
                except json.JSONDecodeError:
                    pass  # fall through to general handling

    # 1) strip fences and try direct json.loads
    cleaned = _strip_fences(raw)
    try:
        return json.loads(cleaned), None
    except json.JSONDecodeError:
        pass

    # 2) pull out the first balanced {...} block and try again
    block = _extract_first_json_object(cleaned)
    if block is not None:
        try:
            return json.loads(block), None
        except json.JSONDecodeError as e:
            last_error = f"JSON parse error in extracted block: {e}"
    else:
        last_error = "no balanced JSON object found in response"

    return None, last_error


# ─────────────────────────────────────────────────────────────────────
# Code-gen parsing (executes `create_floor_plan()`)
# ─────────────────────────────────────────────────────────────────────

# Whitelisted builtins for the code-gen sandbox. Enough for normal dict
# construction but no file I/O, subprocess, imports, etc.
_SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "float": float, "int": int, "len": len,
    "list": list, "map": map, "max": max, "min": min, "range": range,
    "round": round, "set": set, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "True": True, "False": False, "None": None,
}


def _is_safe_ast(tree: ast.AST) -> Tuple[bool, str]:
    """
    Refuse any AST that contains imports, attribute access on __builtins__,
    or other obviously unsafe constructs.
    """
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "imports are not allowed in code_gen output"
        if isinstance(node, ast.Attribute):
            # disallow dunder access (e.g. ().__class__.__bases__...)
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"dunder attribute '{node.attr}' is not allowed"
        if isinstance(node, ast.Name):
            if node.id in ("exec", "eval", "compile", "open", "__import__"):
                return False, f"use of '{node.id}' is not allowed"
    return True, ""


def parse_code_gen_plan(raw: str) -> Tuple[Optional[dict], Optional[str]]:
    """
    Parse a `code_gen` LLM response by executing the emitted
    `create_floor_plan()` in a sandboxed namespace and returning
    the result dict.
    """
    if not raw or not raw.strip():
        return None, "empty response"

    source = _strip_fences(raw)

    # The model may include a __main__ block; drop anything after the function
    # body by parsing the AST and keeping function definitions only.
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return None, f"syntax error in code_gen output: {e}"

    safe, reason = _is_safe_ast(tree)
    if not safe:
        return None, reason

    # Keep only top-level FunctionDefs — drops print statements, etc.
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not any(f.name == "create_floor_plan" for f in tree.body):
        return None, "no function named 'create_floor_plan' was defined"

    try:
        code = compile(tree, "<code_gen>", "exec")
    except Exception as e:
        return None, f"code compile failed: {e}"

    namespace: Dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    try:
        exec(code, namespace)  # noqa: S102 — sandboxed
    except Exception as e:
        return None, f"function definition failed: {e}"

    fn = namespace.get("create_floor_plan")
    if not callable(fn):
        return None, "create_floor_plan is not callable"

    try:
        result = fn()
    except Exception as e:
        return None, f"create_floor_plan() raised: {e}"

    if not isinstance(result, dict):
        return None, f"create_floor_plan() returned {type(result).__name__}, expected dict"

    return result, None


# ─────────────────────────────────────────────────────────────────────
# Unified entry point
# ─────────────────────────────────────────────────────────────────────

def parse_plan_response(raw: str, style: str = "zero_shot") -> dict:
    """
    Parse an LLM response for the given prompt style.

    Returns a dict with keys:
        parsed: dict | None    — the extracted plan JSON, if any
        error:  str  | None    — error message on failure
        method: str            — how the parse was done

    Style dispatch:
        - code_gen:          sandboxed Python exec of create_floor_plan()
        - chain_of_thought:  JSON extractor, preferring text after `## JSON:`
        - rooms_only:        JSON extractor, schema is a subset (rooms only)
        - zero_shot / rule_grounded / few_shot:  plain JSON extractor
    """
    if style == "code_gen":
        parsed, error = parse_code_gen_plan(raw)
        return {"parsed": parsed, "error": error, "method": "code_gen"}

    method = "json"
    if style == "chain_of_thought":
        method = "json_with_cot_header"
    elif style == "rooms_only":
        method = "json_rooms_only"

    parsed, error = parse_json_plan(raw)
    return {"parsed": parsed, "error": error, "method": method}
