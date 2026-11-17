#!/usr/bin/env python3
"""
Extract the 300a subset from the llama70b 600-plan baseline results.

Uses index_map_seed42.json to pick exactly the plans in local_300a_balanced_seed42.json,
re-scores all 300 plans from scratch against the 300a ground truth, and saves.
"""
import json
import sys
import os
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbc_benchmark.evaluation.scorer import (
    score_violation_detection, score_plan,
    aggregate_violation_detection, aggregate_scores,
)

GATED_RULES = {"SF-COVERAGE", "SF-FAR", "VL-RATIO"}

def main():
    base = os.path.dirname(os.path.abspath(__file__))

    # Load index map
    with open(os.path.join(base, "datasets", "index_map_seed42.json")) as f:
        idx_map = json.load(f)
    a_orig_indices = idx_map["subset_a"]["original_indices"]
    assert len(a_orig_indices) == 300

    # Load 300a dataset (ground truth source)
    with open(os.path.join(base, "datasets", "local_300a_balanced_seed42.json")) as f:
        ds300a = json.load(f)
    plans_300a = ds300a["plans"]
    assert len(plans_300a) == 300

    # Load 600-plan llama70b results
    src_path = os.path.join(base, "results", "old results",
                            "paper_s42_baseline_or_llama_70b", "results.json")
    print(f"Loading 600-plan results from: {src_path}")
    with open(src_path) as f:
        results_600 = json.load(f)
    plans_600 = results_600["per_llm"]["or_llama_70b"]["plans"]
    assert len(plans_600) == 600, f"Expected 600, got {len(plans_600)}"

    # Extract subset A plans
    extracted = [plans_600[orig_idx] for orig_idx in a_orig_indices]

    # ── VERIFY ALIGNMENT ──
    id_mismatches = 0
    for i, (dp, rp) in enumerate(zip(plans_300a, extracted)):
        if dp["original_plan_id"] != rp["plan_id"]:
            id_mismatches += 1
            print(f"  MISMATCH at idx {i}: dataset={dp['original_plan_id']} results={rp['plan_id']}")
    assert id_mismatches == 0, f"FATAL: {id_mismatches} plan ID mismatches"
    print(f"Plan ID alignment: 300/300 PERFECT MATCH")

    # Verify split distribution
    dist = Counter(plans_300a[i]["split"] for i in range(300))
    assert dist["legal"] == 150
    assert dist["illegal_subtle"] == 50
    assert dist["illegal_medium"] == 50
    assert dist["illegal_obvious"] == 50
    print(f"Split distribution: CORRECT (150/50/50/50)")

    # ── RE-SCORE ALL 300 PLANS FROM SCRATCH ──
    print("Re-scoring all 300 plans against 300a ground truth...")
    det_scores = []
    std_scores = []

    for idx in range(300):
        ds_entry = plans_300a[idx]
        resp = extracted[idx]["response"]
        gt = ds_entry.get("ground_truth", {}).get("checks")

        vd = score_violation_detection(ds_entry, resp, gt, gated_rules=GATED_RULES)
        det_scores.append(vd)

        if resp.get("parsed"):
            ac = (resp["parsed"].get("violations_found", [])
                  + resp["parsed"].get("compliant_checks", []))
            if not ac:
                ac = resp["parsed"].get("checks", [])
            sr = {"raw": resp["raw"], "parsed": {"checks": ac}, "error": resp.get("error")}
        else:
            sr = resp
        std_scores.append(score_plan(gt, sr))

        extracted[idx]["detection_score"] = vd
        extracted[idx]["standard_score"] = std_scores[-1]

    # ── AGGREGATE ──
    vd_agg = aggregate_violation_detection(det_scores)
    std_agg = aggregate_scores(std_scores)

    mo = vd_agg.get("mutation_only", {})
    cm = vd_agg.get("confusion_matrix", {})
    mo_cm = mo.get("confusion_matrix", {})
    print(f"\nMetrics:")
    print(f"  Legacy:   acc={vd_agg.get('binary_accuracy')} recall={vd_agg.get('true_positive_rate_recall')} "
          f"FPR={vd_agg.get('false_positive_rate')} F1={vd_agg.get('f1_score')}")
    print(f"  Mut-only: acc={mo.get('binary_accuracy')} recall={mo.get('true_positive_rate_recall')} "
          f"FPR={mo.get('false_positive_rate')} F1={mo.get('f1_score')}")
    print(f"  Legacy CM: TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} "
          f"total={cm['tp']+cm['tn']+cm['fp']+cm['fn']}")
    print(f"  MO CM:     TP={mo_cm['tp']} TN={mo_cm['tn']} FP={mo_cm['fp']} FN={mo_cm['fn']} "
          f"total={mo_cm['tp']+mo_cm['tn']+mo_cm['fp']+mo_cm['fn']}")
    n_err = sum(1 for p in extracted if p["response"].get("error"))
    print(f"  Errors: {n_err}")

    # ── SAVE ──
    output = {
        "dataset": "local_300a_balanced_seed42.json",
        "source": "Extracted from paper_s42_baseline_or_llama_70b (600-plan) via index_map_seed42.json subset_a",
        "n_plans": 300,
        "strategies": ["baseline"],
        "per_llm": {
            "or_llama_70b": {
                "violation_detection": vd_agg,
                "standard_accuracy": std_agg,
                "plans": extracted,
            }
        }
    }

    out_dir = os.path.join(base, "results", "paper_s42_baseline_or_llama_70b_300a")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, default=str)
    print(f"\nSaved: {out_path}")

    # Verify written file
    with open(out_path) as f:
        v = json.load(f)
    assert len(v["per_llm"]["or_llama_70b"]["plans"]) == 300
    print(f"Verified: file is valid JSON with 300 plans")


if __name__ == "__main__":
    main()
