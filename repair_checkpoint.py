#!/usr/bin/env python3
"""
repair_checkpoint.py — Re-run failed plans in a checkpoint and patch results.

Handles two failure modes:
  1. Total failures: response.parsed=None (connection errors, etc.)
     → Re-runs the entire plan through all LLM calls
  2. Partial category failures (decomposed/fewshot_decomposed/intermediate):
     response.parsed exists but response.error is set because one or more
     categories failed (e.g. "Extra data" JSON parse errors).
     → Re-runs ONLY the failing categories, merges back with good results

Usage:
    # Repair a specific checkpoint
    python repair_checkpoint.py --checkpoint results/.../checkpoint_*.json \
        --dataset datasets/local_300a_balanced_seed42.json \
        --strategy baseline

    # Repair finished results.json
    python repair_checkpoint.py --results results/.../results.json \
        --dataset datasets/local_300a_balanced_seed42.json \
        --strategy fewshot_decomposed --llm or_claude_haiku

    # Dry run — show what needs repair without calling the LLM
    python repair_checkpoint.py --results results/.../results.json \
        --dataset datasets/local_300a_balanced_seed42.json \
        --strategy fewshot_decomposed --llm or_claude_haiku --dry-run
"""

import argparse
import json
import shutil
import sys
import os
import time
import logging
from typing import Dict, List, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.config import LLM_CONFIGS
from nbc_benchmark.llm_clients.base import BaseLLMClient
from nbc_benchmark.evaluation.scorer import score_violation_detection, score_plan
from nbc_benchmark.evaluation.pipeline import (
    build_violation_detection_prompt,
    _evaluate_decomposed,
    _evaluate_fewshot_decomposed,
    _evaluate_intermediate,
    SYSTEM_PROMPT,
)
# Ground truth comes from the dataset entries themselves (entry["ground_truth"]["checks"])

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ALL_CATEGORIES = ["room_dimensions", "ventilation_light", "fire_safety_egress", "setbacks_far"]
GATED_RULES = {"SF-COVERAGE", "SF-FAR", "VL-RATIO"}


# ── Helpers ──────────────────────────────────────────────────────────

def get_client(llm_name: str) -> BaseLLMClient:
    """Initialize the LLM client."""
    from nbc_benchmark.llm_clients.base import (
        OpenAIClient, AnthropicClient, GeminiClient,
        OllamaClient, OpenRouterClient,
    )
    config = LLM_CONFIGS[llm_name]
    client_map = {
        "openai": OpenAIClient,
        "anthropic": AnthropicClient,
        "google": GeminiClient,
        "ollama": OllamaClient,
        "openrouter": OpenRouterClient,
    }
    cls = client_map[config.provider]
    return cls(config)


def call_plan_full(client, plan, strategy):
    """Run all LLM calls for a plan (full re-run)."""
    if strategy == "decomposed":
        return _evaluate_decomposed(client, plan, ALL_CATEGORIES)
    elif strategy == "fewshot_decomposed":
        return _evaluate_fewshot_decomposed(client, plan, ALL_CATEGORIES)
    elif strategy == "intermediate":
        return _evaluate_intermediate(client, plan)
    else:  # baseline
        prompt = build_violation_detection_prompt(plan)
        t0 = time.time()
        response = client.evaluate(SYSTEM_PROMPT, prompt)
        elapsed = time.time() - t0
        response["latency_s"] = round(elapsed, 2)
        return response


def call_single_category(client, plan, strategy, category):
    """Run a single category call and return the raw per-category response."""
    if strategy == "fewshot_decomposed":
        from nbc_benchmark.evaluation.pipeline import build_fewshot_decomposed_prompt
        prompt = build_fewshot_decomposed_prompt(plan, category)
    elif strategy == "decomposed":
        from nbc_benchmark.evaluation.pipeline import build_decomposed_violation_prompt
        prompt = build_decomposed_violation_prompt(plan, category)
    else:
        raise ValueError(f"Category-level repair not supported for strategy: {strategy}")

    t0 = time.time()
    resp = client.evaluate(SYSTEM_PROMPT, prompt)
    elapsed = time.time() - t0
    resp["latency_s"] = round(elapsed, 2)
    return resp


def find_failed_categories(response: dict) -> List[str]:
    """
    For a decomposed/fewshot response, find which categories have errors.
    Returns list of category names that need re-running.
    """
    per_cat = response.get("per_category_raw", {})
    if not per_cat:
        return []
    return [cat for cat, cat_resp in per_cat.items() if cat_resp.get("error")]


def remerge_decomposed(response: dict, strategy: str) -> dict:
    """
    Re-merge per_category_raw into a single response after patching
    individual categories. Reproduces the merge logic from pipeline.py.
    """
    per_cat = response.get("per_category_raw", {})
    merged_violations = []
    any_non_compliant = False
    all_parsed_ok = True
    raw_chunks = []
    first_error = None
    total_elapsed = 0.0

    for cat in ALL_CATEGORIES:
        if cat not in per_cat:
            continue
        cat_resp = per_cat[cat]
        parsed = cat_resp.get("parsed")
        raw_chunks.append(f"[{cat}]\n{cat_resp.get('raw', '')}")
        total_elapsed += cat_resp.get("latency_s", 0)

        if parsed is None:
            all_parsed_ok = False
            if first_error is None:
                first_error = f"{cat}: {cat_resp.get('error', 'no parsed output')}"
            continue

        cat_violations = parsed.get("violations_found", []) or []
        if not cat_violations and "checks" in parsed:
            cat_violations = [
                c for c in parsed["checks"] if not c.get("compliant", True)
            ]
        merged_violations.extend(cat_violations)

        cat_compliant = parsed.get("overall_compliant")
        if cat_compliant is None:
            cat_compliant = len(cat_violations) == 0
        if not cat_compliant:
            any_non_compliant = True

    overall_compliant = not any_non_compliant if all_parsed_ok or merged_violations else None

    if not all_parsed_ok and not merged_violations and not any(
        per_cat[c].get("parsed") for c in per_cat
    ):
        merged_parsed = None
    else:
        merged_parsed = {
            "overall_compliant": bool(overall_compliant) if overall_compliant is not None else False,
            "violations_found": merged_violations,
            "per_category": {
                c: per_cat[c].get("parsed") for c in per_cat
            },
        }

    return {
        "raw": "\n\n".join(raw_chunks),
        "parsed": merged_parsed,
        "error": first_error,
        "latency_s": round(total_elapsed, 2),
        "decomposed": True,
        "strategy": strategy,
        "per_category_raw": per_cat,
    }


def score_response(ds_entry, response):
    """Score a response and return (vd_score, std_score)."""
    gt = ds_entry.get("ground_truth", {}).get("checks")
    vd_score = score_violation_detection(ds_entry, response, gt, gated_rules=GATED_RULES)

    if response.get("parsed"):
        all_checks = (
            response["parsed"].get("violations_found", [])
            + response["parsed"].get("compliant_checks", [])
        )
        if not all_checks:
            all_checks = response["parsed"].get("checks", [])
        std_response = {
            "raw": response["raw"],
            "parsed": {"checks": all_checks},
            "error": response.get("error"),
        }
    else:
        std_response = response

    std_score = score_plan(gt, std_response)
    return vd_score, std_score


def build_plan_entry(plan_id, ds_entry, response, vd_score, std_score):
    """Build the standard plan result dict."""
    return {
        "plan_id": plan_id,
        "is_illegal": ds_entry["is_illegal"],
        "difficulty": ds_entry.get("difficulty"),
        "n_mutations": ds_entry["n_violations_injected"],
        "mutations": ds_entry["mutations_applied"],
        "response": response,
        "detection_score": vd_score,
        "standard_score": std_score,
    }


# ── Core repair logic ────────────────────────────────────────────────

def repair_plan(client, plan, existing_response, strategy, max_retries=3):
    """
    Repair a single plan. Handles both total failures and partial
    category failures.

    Returns (new_response, success_bool).
    """
    is_decomposed = strategy in ("decomposed", "fewshot_decomposed")
    has_per_cat = bool(existing_response.get("per_category_raw"))
    failed_cats = find_failed_categories(existing_response) if has_per_cat else []

    # Case 1: decomposed strategy with per-category data — repair individual categories
    if is_decomposed and has_per_cat and failed_cats:
        per_cat = existing_response["per_category_raw"]
        all_fixed = True

        for cat in failed_cats:
            success = False
            for attempt in range(max_retries):
                cat_resp = call_single_category(client, plan, strategy, cat)
                if cat_resp.get("error") is None and cat_resp.get("parsed") is not None:
                    per_cat[cat] = cat_resp
                    success = True
                    print(f"      {cat}: fixed (attempt {attempt+1})")
                    break
                print(f"      {cat}: attempt {attempt+1}/{max_retries} failed")
                time.sleep(2 ** attempt)

            if not success:
                all_fixed = False
                print(f"      {cat}: STILL FAILING after {max_retries} attempts")

        # Re-merge all categories
        new_response = remerge_decomposed(existing_response, strategy)
        return new_response, all_fixed

    # Case 2: total failure or non-decomposed — re-run everything
    else:
        for attempt in range(max_retries):
            response = call_plan_full(client, plan, strategy)
            if response.get("error") is None:
                return response, True
            print(f"      Attempt {attempt+1}/{max_retries} failed: {response.get('error', '')[:60]}")
            time.sleep(2 ** attempt)
        return response, False


def do_repair(raw_responses, plans, strategy, llm_name, dry_run=False, max_retries=3):
    """
    Shared repair logic for both checkpoint and results modes.
    Mutates raw_responses in place.

    Returns (repaired_count, still_failed_count).
    """
    # Find all plans with errors
    failed_indices = []
    for i, resp in enumerate(raw_responses):
        if resp["response"].get("error") is not None:
            failed_indices.append(i)

    if not failed_indices:
        print("No errors found. Nothing to repair.")
        return 0, 0

    # Categorize failures
    total_failures = 0  # parsed=None
    partial_failures = 0  # parsed exists but error set (category-level)
    for i in failed_indices:
        r = raw_responses[i]
        if r["response"].get("parsed") is None:
            total_failures += 1
        else:
            partial_failures += 1

    print(f"Found {len(failed_indices)} plans with errors:")
    print(f"  Total failures (no parsed output): {total_failures}")
    print(f"  Partial failures (some categories failed): {partial_failures}")

    # Show details
    for i in failed_indices:
        r = raw_responses[i]
        err = r["response"]["error"][:80]
        is_partial = r["response"].get("parsed") is not None
        failed_cats = find_failed_categories(r["response"])
        cat_info = f" [{', '.join(failed_cats)}]" if failed_cats else ""
        tag = "PARTIAL" if is_partial else "TOTAL"
        print(f"  [{tag}] Index {i}: plan_id={r['plan_id']}{cat_info} — {err}")

    if dry_run:
        print(f"\n(Dry run — no LLM calls made)")
        return 0, 0

    # Initialize client
    print(f"\nInitializing {llm_name} client...")
    client = get_client(llm_name)

    repaired = 0
    still_failed = 0

    for idx in failed_indices:
        ds_entry = plans[idx]
        plan = ds_entry["plan"]
        plan_id = ds_entry.get("original_plan_id", idx)
        existing_response = raw_responses[idx]["response"]

        failed_cats = find_failed_categories(existing_response)
        is_partial = existing_response.get("parsed") is not None and failed_cats

        if is_partial:
            print(f"\n  Plan {idx} (id={plan_id}): repairing {len(failed_cats)} categories: {failed_cats}")
        else:
            print(f"\n  Plan {idx} (id={plan_id}): full re-run...")

        new_response, success = repair_plan(
            client, plan, existing_response, strategy, max_retries
        )

        if new_response.get("error") is not None and not success:
            still_failed += 1
            print(f"    STILL HAS ERRORS — keeping best effort result")
        else:
            repaired += 1
            print(f"    OK — fully repaired")

        # Always update with best result (even partial improvements)
        vd_score, std_score = score_response(ds_entry, new_response)
        raw_responses[idx] = build_plan_entry(plan_id, ds_entry, new_response, vd_score, std_score)

    return repaired, still_failed


# ── Entry points ─────────────────────────────────────────────────────

def repair_checkpoint(checkpoint_path, dataset_path, strategy, dry_run=False,
                      max_retries=3, llm_name_override=None):
    """Repair failed entries in a checkpoint file."""
    with open(checkpoint_path, "r") as f:
        ckpt = json.load(f)

    llm_name = llm_name_override or ckpt["llm_name"]

    with open(dataset_path, "r") as f:
        dataset = json.load(f)
    plans = dataset["plans"]

    repaired, still_failed = do_repair(
        ckpt["raw_responses"], plans, strategy, llm_name,
        dry_run=dry_run, max_retries=max_retries,
    )

    print(f"\n{'='*60}")
    print(f"Repair complete: {repaired} fixed, {still_failed} still failing")

    if repaired > 0 and not dry_run:
        ckpt["detection_scores"] = [r["detection_score"] for r in ckpt["raw_responses"]]
        ckpt["standard_scores"] = [r["standard_score"] for r in ckpt["raw_responses"]]

        backup_path = checkpoint_path + ".bak"
        shutil.copy2(checkpoint_path, backup_path)
        print(f"Backup saved: {backup_path}")

        with open(checkpoint_path, "w") as f:
            json.dump(ckpt, f, default=str)
        print(f"Patched checkpoint saved: {checkpoint_path}")


def repair_results(results_path, dataset_path, strategy, llm_name, dry_run=False,
                   max_retries=3):
    """Repair failed entries in a completed results.json file."""
    with open(results_path, "r") as f:
        results = json.load(f)

    llm_data = results["per_llm"][llm_name]
    raw_responses = llm_data["plans"]

    with open(dataset_path, "r") as f:
        dataset = json.load(f)
    plans = dataset["plans"]

    repaired, still_failed = do_repair(
        raw_responses, plans, strategy, llm_name,
        dry_run=dry_run, max_retries=max_retries,
    )

    print(f"\n{'='*60}")
    print(f"Repair complete: {repaired} fixed, {still_failed} still failing")

    if repaired > 0 and not dry_run:
        from nbc_benchmark.evaluation.scorer import aggregate_violation_detection, aggregate_scores
        all_det = [p["detection_score"] for p in raw_responses]
        all_std = [p["standard_score"] for p in raw_responses]

        llm_data["violation_detection"] = aggregate_violation_detection(all_det)
        llm_data["standard_accuracy"] = aggregate_scores(all_std)
        llm_data["plans"] = raw_responses

        backup_path = results_path + ".bak"
        shutil.copy2(results_path, backup_path)
        print(f"Backup saved: {backup_path}")

        with open(results_path, "w") as f:
            json.dump(results, f, default=str)
        print(f"Patched results saved: {results_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Repair failed plans in checkpoints or results "
                    "(supports category-level repair for decomposed strategies)"
    )
    parser.add_argument("--checkpoint", help="Path to checkpoint JSON file")
    parser.add_argument("--results", help="Path to results.json (for completed runs)")
    parser.add_argument("--dataset", required=True, help="Path to dataset JSON")
    parser.add_argument("--strategy", required=True,
                        choices=["baseline", "decomposed", "fewshot_decomposed", "intermediate"])
    parser.add_argument("--llm", help="LLM name (required for --results mode)")
    parser.add_argument("--dry-run", action="store_true", help="Show failures without fixing")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per plan (default: 3)")

    args = parser.parse_args()

    if not args.checkpoint and not args.results:
        parser.error("Either --checkpoint or --results is required")
    if args.results and not args.llm:
        parser.error("--llm is required when using --results mode")

    if args.checkpoint:
        repair_checkpoint(
            args.checkpoint, args.dataset, args.strategy,
            dry_run=args.dry_run, max_retries=args.max_retries,
        )
    else:
        repair_results(
            args.results, args.dataset, args.strategy, args.llm,
            dry_run=args.dry_run, max_retries=args.max_retries,
        )


if __name__ == "__main__":
    main()
