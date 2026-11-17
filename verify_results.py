#!/usr/bin/env python3
"""
verify_results.py — Comprehensive verification of all paper results.

Checks:
  1. Dataset integrity: split distributions, ground_truth presence, subset consistency
  2. Results integrity: plan counts, error counts, score distributions
  3. Scoring correctness: re-scores a sample of plans and compares with stored scores
  4. Repair script alignment: verifies remerge logic matches pipeline
  5. Plan-dataset alignment: verifies plan_ids and data match between results and dataset
"""

import json
import sys
import os
from collections import Counter
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.evaluation.scorer import (
    score_violation_detection, score_plan, aggregate_violation_detection
)

GATED_RULES = {"SF-COVERAGE", "SF-FAR", "VL-RATIO"}

PASS = "✓"
FAIL = "✗"
WARN = "⚠"

errors_found = []
warnings_found = []


def check(condition, msg, is_warning=False):
    if condition:
        print(f"  {PASS} {msg}")
        return True
    else:
        if is_warning:
            print(f"  {WARN} {msg}")
            warnings_found.append(msg)
        else:
            print(f"  {FAIL} {msg}")
            errors_found.append(msg)
        return False


# ═══════════════════════════════════════════════════════════════════
# 1. DATASET INTEGRITY
# ═══════════════════════════════════════════════════════════════════
def verify_datasets(ds_dir):
    print("\n" + "="*70)
    print("1. DATASET INTEGRITY")
    print("="*70)

    for seed in [42, 0, 1]:
        # Check 600-plan dataset
        f600 = ds_dir / f"local_600_balanced_seed{seed}.json"
        if not f600.exists():
            print(f"\n  SKIP: {f600} not found")
            continue

        with open(f600) as f:
            ds600 = json.load(f)
        plans600 = ds600["plans"]

        print(f"\n  Seed {seed} — 600-plan dataset:")
        check(len(plans600) == 600, f"Plan count = {len(plans600)} (expected 600)")

        dist600 = Counter(p["split"] for p in plans600)
        check(dist600["legal"] == 300, f"Legal plans = {dist600['legal']} (expected 300)")
        check(dist600["illegal_subtle"] == 100, f"Subtle = {dist600.get('illegal_subtle', 0)} (expected 100)")
        check(dist600["illegal_medium"] == 100, f"Medium = {dist600.get('illegal_medium', 0)} (expected 100)")
        check(dist600["illegal_obvious"] == 100, f"Obvious = {dist600.get('illegal_obvious', 0)} (expected 100)")

        # Check ground_truth presence
        gt_present = sum(1 for p in plans600 if p.get("ground_truth", {}).get("checks"))
        check(gt_present == 600, f"Ground truth present in {gt_present}/600 plans")

        # Check 300a subset
        f300a = ds_dir / f"local_300a_balanced_seed{seed}.json"
        if f300a.exists():
            with open(f300a) as f:
                ds300a = json.load(f)
            plans300a = ds300a["plans"]

            print(f"\n  Seed {seed} — 300a subset:")
            check(len(plans300a) == 300, f"Plan count = {len(plans300a)} (expected 300)")

            dist300a = Counter(p["split"] for p in plans300a)
            check(dist300a["legal"] == 150, f"Legal = {dist300a.get('legal', 0)} (expected 150)")
            check(dist300a.get("illegal_subtle", 0) == 50, f"Subtle = {dist300a.get('illegal_subtle', 0)} (expected 50)")
            check(dist300a.get("illegal_medium", 0) == 50, f"Medium = {dist300a.get('illegal_medium', 0)} (expected 50)")
            check(dist300a.get("illegal_obvious", 0) == 50, f"Obvious = {dist300a.get('illegal_obvious', 0)} (expected 50)")

            gt300a = sum(1 for p in plans300a if p.get("ground_truth", {}).get("checks"))
            check(gt300a == 300, f"Ground truth present in {gt300a}/300 plans")

            # Verify 300a is a proper subset of 600
            ids_600 = [p["original_plan_id"] for p in plans600]
            ids_300a = [p["original_plan_id"] for p in plans300a]
            subset_ok = all(pid in ids_600 for pid in ids_300a)
            check(subset_ok, f"300a plan IDs are all in 600-plan dataset")

        # Check 300b subset
        f300b = ds_dir / f"local_300b_balanced_seed{seed}.json"
        if f300b.exists():
            with open(f300b) as f:
                ds300b = json.load(f)
            plans300b = ds300b["plans"]

            print(f"\n  Seed {seed} — 300b subset:")
            check(len(plans300b) == 300, f"Plan count = {len(plans300b)} (expected 300)")

            # Non-overlap check
            if f300a.exists():
                ids_300b = [p["original_plan_id"] for p in plans300b]
                overlap = set(ids_300a) & set(ids_300b)
                check(len(overlap) == 0, f"No overlap between 300a and 300b ({len(overlap)} overlap)")
                coverage = set(ids_300a) | set(ids_300b)
                check(len(coverage) == 600, f"300a + 300b covers all 600 plans ({len(coverage)}/600)")

        # Check index map
        f_map = ds_dir / f"index_map_seed{seed}.json"
        if f_map.exists():
            with open(f_map) as f:
                idx_map = json.load(f)
            print(f"\n  Seed {seed} — Index map:")
            check(idx_map["seed"] == seed, f"Seed matches ({idx_map['seed']})")
            check(len(idx_map["subset_a"]["original_indices"]) == 300, f"Subset A has 300 indices")
            check(len(idx_map["subset_b"]["original_indices"]) == 300, f"Subset B has 300 indices")


# ═══════════════════════════════════════════════════════════════════
# 2. RESULTS INTEGRITY & SCORING VERIFICATION
# ═══════════════════════════════════════════════════════════════════
def verify_results(results_dir, ds_dir):
    print("\n" + "="*70)
    print("2. RESULTS INTEGRITY & SCORING VERIFICATION")
    print("="*70)

    paper_runs = [
        # (dir_name, expected_dataset, expected_plan_count, strategy, llm_name)
        ("paper_s42_baseline_or_llama_70b", "local_600_balanced_seed42.json", 600, "baseline", "or_llama_70b"),
        ("paper_s42_baseline_or_claude_haiku", "local_300a_balanced_seed42.json", 300, "baseline", "or_claude_haiku"),
        ("paper_s42_baseline_or_deepseek_r1", "local_300a_balanced_seed42.json", 300, "baseline", "or_deepseek_r1"),
        ("paper_s42_decomposed_or_llama_70b", "local_300a_balanced_seed42.json", 300, "decomposed", "or_llama_70b"),
        ("paper_s42_decomposed_or_claude_haiku", "local_300a_balanced_seed42.json", 300, "decomposed", "or_claude_haiku"),
        ("paper_s42_fewshot_decomposed_or_claude_haiku", "local_300a_balanced_seed42.json", 300, "fewshot_decomposed", "or_claude_haiku"),
        ("paper_s42_fewshot_decomposed_or_llama_70b", "local_300a_balanced_seed42.json", 300, "fewshot_decomposed", "or_llama_70b"),
        ("paper_s0_baseline_or_claude_haiku", "local_300a_balanced_seed0.json", 300, "baseline", "or_claude_haiku"),
        ("paper_s0_decomposed_or_claude_haiku", "local_300a_balanced_seed0.json", 300, "decomposed", "or_claude_haiku"),
        ("paper_s1_baseline_or_claude_haiku", "local_300a_balanced_seed1.json", 300, "baseline", "or_claude_haiku"),
    ]

    for run_name, ds_file, expected_n, strategy, llm_name in paper_runs:
        results_path = results_dir / run_name / "results.json"
        if not results_path.exists():
            print(f"\n  SKIP: {run_name} (no results.json)")
            continue

        print(f"\n  {'─'*60}")
        print(f"  {run_name} [{strategy}] [{llm_name}]")
        print(f"  {'─'*60}")

        with open(results_path) as f:
            results = json.load(f)

        if llm_name not in results.get("per_llm", {}):
            check(False, f"LLM '{llm_name}' found in results")
            continue

        llm_data = results["per_llm"][llm_name]
        plans = llm_data["plans"]

        # Plan count
        check(len(plans) == expected_n, f"Plan count = {len(plans)} (expected {expected_n})")

        # Error count
        n_errors = sum(1 for p in plans if p["response"].get("error") is not None)
        n_parse_fail = sum(1 for p in plans if p["response"].get("parsed") is None)
        if n_errors > 0:
            check(False, f"Residual errors: {n_errors} plans have errors, {n_parse_fail} have no parsed output", is_warning=True)
            # Show error details
            for i, p in enumerate(plans):
                if p["response"].get("error"):
                    err = p["response"]["error"][:100]
                    has_parsed = p["response"].get("parsed") is not None
                    print(f"      Plan {i} (id={p['plan_id']}): parsed={'YES' if has_parsed else 'NO'} — {err}")
                    if i > 10:
                        print(f"      ... and {n_errors - i - 1} more")
                        break
        else:
            check(True, f"No residual errors in any plans")

        # Score distribution sanity checks
        vd = llm_data.get("violation_detection", {})
        mo = vd.get("mutation_only", {})

        if vd:
            cm = vd.get("confusion_matrix", {})
            tp, tn, fp, fn = cm.get("tp", 0), cm.get("tn", 0), cm.get("fp", 0), cm.get("fn", 0)
            total_cm = tp + tn + fp + fn
            check(total_cm == expected_n, f"Confusion matrix total = {total_cm} (expected {expected_n})")

            # Verify FPR calculation
            if (fp + tn) > 0:
                computed_fpr = round(fp / (fp + tn), 4)
                stored_fpr = vd.get("false_positive_rate", -1)
                check(abs(computed_fpr - stored_fpr) < 0.001,
                      f"FPR computed={computed_fpr} stored={stored_fpr}")

            # Print key metrics for review
            print(f"    Legacy: acc={vd.get('binary_accuracy')}, "
                  f"recall={vd.get('true_positive_rate_recall')}, "
                  f"FPR={vd.get('false_positive_rate')}, "
                  f"F1={vd.get('f1_score')}")

        if mo:
            mo_cm = mo.get("confusion_matrix", {})
            mo_tp, mo_tn, mo_fp, mo_fn = mo_cm.get("tp", 0), mo_cm.get("tn", 0), mo_cm.get("fp", 0), mo_cm.get("fn", 0)
            mo_total = mo_tp + mo_tn + mo_fp + mo_fn
            check(mo_total == expected_n, f"Mutation-only CM total = {mo_total} (expected {expected_n})")

            print(f"    Mut-only: acc={mo.get('binary_accuracy')}, "
                  f"recall={mo.get('true_positive_rate_recall')}, "
                  f"FPR={mo.get('false_positive_rate')}, "
                  f"F1={mo.get('f1_score')}")

        # ── Re-score a sample and compare ──
        ds_path = ds_dir / ds_file
        if ds_path.exists():
            with open(ds_path) as f:
                dataset = json.load(f)
            ds_plans = dataset["plans"]

            # Verify plan-dataset alignment
            if len(ds_plans) == len(plans):
                mismatches = 0
                for i, (dp, rp) in enumerate(zip(ds_plans, plans)):
                    dp_id = dp.get("original_plan_id")
                    rp_id = rp.get("plan_id")
                    if dp_id != rp_id:
                        mismatches += 1
                        if mismatches <= 3:
                            print(f"      ID mismatch at idx {i}: dataset={dp_id}, results={rp_id}")
                check(mismatches == 0, f"Plan ID alignment: {mismatches} mismatches")

                # Re-score 10 random plans and compare
                import random
                rng = random.Random(42)
                sample_indices = rng.sample(range(len(plans)), min(10, len(plans)))
                rescore_mismatches = 0

                for idx in sample_indices:
                    ds_entry = ds_plans[idx]
                    result_plan = plans[idx]
                    response = result_plan["response"]
                    gt = ds_entry.get("ground_truth", {}).get("checks")

                    if gt is None or response.get("parsed") is None:
                        continue

                    # Re-score violation detection
                    new_vd = score_violation_detection(ds_entry, response, gt, gated_rules=GATED_RULES)
                    stored_vd = result_plan["detection_score"]

                    # Compare key fields
                    for key in ["binary_correct", "llm_says_illegal", "mutations_detected",
                                "mutation_only_binary_correct", "mutation_only_llm_says_illegal"]:
                        if new_vd.get(key) != stored_vd.get(key):
                            rescore_mismatches += 1
                            print(f"      Rescore mismatch at plan {idx}, key={key}: "
                                  f"new={new_vd.get(key)} stored={stored_vd.get(key)}")

                check(rescore_mismatches == 0, f"Re-scoring verification: {rescore_mismatches} field mismatches across {len(sample_indices)} sampled plans")
            elif expected_n == 600:
                # 600-plan run might use 600-plan dataset
                check(True, f"600-plan run — skipping per-plan alignment (dataset has {len(ds_plans)} plans)", is_warning=True)

        # ── Check decomposed runs for per_category_raw consistency ──
        if strategy in ("decomposed", "fewshot_decomposed"):
            missing_per_cat = 0
            for i, p in enumerate(plans):
                resp = p["response"]
                if resp.get("parsed") is not None and not resp.get("per_category_raw"):
                    missing_per_cat += 1
            check(missing_per_cat == 0,
                  f"Decomposed: {missing_per_cat} plans with parsed output but no per_category_raw",
                  is_warning=True)


# ═══════════════════════════════════════════════════════════════════
# 3. REPAIR SCRIPT LOGIC VERIFICATION
# ═══════════════════════════════════════════════════════════════════
def verify_repair_logic():
    print("\n" + "="*70)
    print("3. REPAIR SCRIPT REMERGE LOGIC")
    print("="*70)

    # Build a mock per_category_raw and verify remerge matches pipeline behavior
    from repair_checkpoint import remerge_decomposed, ALL_CATEGORIES

    # Test case 1: all categories parsed OK
    mock_per_cat = {}
    for cat in ALL_CATEGORIES:
        mock_per_cat[cat] = {
            "raw": f'{{"overall_compliant": true, "violations_found": []}}',
            "parsed": {"overall_compliant": True, "violations_found": []},
            "error": None,
            "latency_s": 1.5,
        }
    result = remerge_decomposed({"per_category_raw": mock_per_cat}, "decomposed")
    check(result["parsed"] is not None, "Remerge: all-good → parsed is not None")
    check(result["parsed"]["overall_compliant"] == True, "Remerge: all-good → overall_compliant=True")
    check(result["error"] is None, "Remerge: all-good → no error")
    check(len(result["parsed"]["violations_found"]) == 0, "Remerge: all-good → 0 violations")

    # Test case 2: one category has violations
    mock_per_cat["room_dimensions"]["parsed"] = {
        "overall_compliant": False,
        "violations_found": [{"rule_id": "RD-AREA", "target": "bedroom_0", "compliant": False}]
    }
    result = remerge_decomposed({"per_category_raw": mock_per_cat}, "decomposed")
    check(result["parsed"]["overall_compliant"] == False, "Remerge: one-violation → overall_compliant=False")
    check(len(result["parsed"]["violations_found"]) == 1, "Remerge: one-violation → 1 violation")

    # Test case 3: one category failed to parse
    mock_per_cat["fire_safety_egress"] = {
        "raw": "invalid json",
        "parsed": None,
        "error": "JSON parse error",
        "latency_s": 1.0,
    }
    result = remerge_decomposed({"per_category_raw": mock_per_cat}, "decomposed")
    check(result["error"] is not None, "Remerge: one-failed → error is set")
    check(result["parsed"] is not None, "Remerge: one-failed but others OK → parsed is not None")
    check(len(result["parsed"]["violations_found"]) == 1, "Remerge: one-failed → still has the 1 violation from other categories")

    # Test case 4: all categories failed
    all_failed = {}
    for cat in ALL_CATEGORIES:
        all_failed[cat] = {
            "raw": "error",
            "parsed": None,
            "error": "Connection error",
            "latency_s": 0.1,
        }
    result = remerge_decomposed({"per_category_raw": all_failed}, "decomposed")
    check(result["parsed"] is None, "Remerge: all-failed → parsed is None")
    check(result["error"] is not None, "Remerge: all-failed → error is set")

    print("  (Remerge logic unit tests complete)")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def main():
    base = Path(os.path.dirname(os.path.abspath(__file__)))
    ds_dir = base / "datasets"
    results_dir = base / "results"

    verify_datasets(ds_dir)
    verify_results(results_dir, ds_dir)
    verify_repair_logic()

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    if errors_found:
        print(f"\n  {FAIL} {len(errors_found)} ERRORS found:")
        for e in errors_found:
            print(f"    - {e}")
    else:
        print(f"\n  {PASS} No critical errors found!")

    if warnings_found:
        print(f"\n  {WARN} {len(warnings_found)} warnings:")
        for w in warnings_found:
            print(f"    - {w}")

    return 1 if errors_found else 0


if __name__ == "__main__":
    sys.exit(main())
