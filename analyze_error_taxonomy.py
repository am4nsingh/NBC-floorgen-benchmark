#!/usr/bin/env python3
"""
analyze_error_taxonomy.py — Qualitative error analysis (A6 expansion).

Categorises LLM detection errors into a taxonomy:
  1. MISSED_MUTATION    — plan has an injected violation the LLM didn't flag
  2. HALLUCINATED       — LLM reports a violation that doesn't exist in the plan
  3. WRONG_THRESHOLD    — LLM flags the right rule+target but uses the wrong threshold
  4. WRONG_RULE_ID      — LLM flags the right target but with wrong rule_id
  5. WRONG_TARGET       — LLM flags the right rule but wrong target
  6. JSON_MISREAD       — LLM's reported value doesn't match the plan JSON
  7. PARSE_FAILURE      — LLM output couldn't be parsed at all

Input: a results directory from run_paper_benchmark.py containing:
  - checkpoint_<model>.json  (raw per-plan responses)
  - dataset.json or the original dataset file

Output: error_taxonomy_<model>.csv + summary statistics

Usage:
    # Analyse a specific model's results
    python analyze_error_taxonomy.py results/paper_s42_baseline_or_llama_70b/

    # Analyse all models in a results directory
    python analyze_error_taxonomy.py results/ --all

    # Target a specific model checkpoint
    python analyze_error_taxonomy.py results/frontier_baseline_pairA/ --model or_llama_70b
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Rule thresholds for cross-checking LLM's reported values
RULE_THRESHOLDS = {
    "RD-AREA": {"living": 9.5, "bedroom": 9.5, "bedroom_primary": 9.5,
                "bedroom_secondary": 7.5, "kitchen": 5.0, "bathroom": 1.8},
    "RD-WIDTH": {"living": 2.4, "bedroom": 2.4, "bedroom_primary": 2.4,
                 "bedroom_secondary": 2.1, "kitchen": 1.8, "bathroom": 1.2},
    "RD-RATIO": 2.5,
    "RD-BALCONY": 0.9,
    "VL-RATIO": 0.10,
    "VL-BATH-WINDOW": None,  # count-based
    "VL-BATH-WINDOW-AREA": None,  # count-based
    "FS-FRONTDOOR": 1,
    "FS-FDWIDTH": 1.0,
    "FS-DOORWIDTH": 0.9,
    "FS-STAIRWIDTH": 1.0,
    "FS-STAIRWIDTH-HIGHRISE": 1.25,
    "SF-COVERAGE": 0.75,
    "SF-FAR": 2.5,
    "SF-FOOTPRINT-CONSISTENCY": None,  # computed per plan
}


def _normalise_rule_id(raw_id: str) -> str:
    """Normalise LLM-emitted rule IDs to canonical form."""
    s = raw_id.strip().upper().replace("_", "-")
    # Common LLM rewrites
    aliases = {
        "RD-ROOM-AREA": "RD-AREA", "RD-MIN-AREA": "RD-AREA",
        "RD-MIN-WIDTH": "RD-WIDTH", "RD-ROOM-WIDTH": "RD-WIDTH",
        "RD-ASPECT-RATIO": "RD-RATIO",
        "VL-VENTILATION-RATIO": "VL-RATIO", "VL-VENT-RATIO": "VL-RATIO",
        "VL-BATHROOM-WINDOW": "VL-BATH-WINDOW",
        "FS-FRONT-DOOR": "FS-FRONTDOOR", "FS-FRONT-DOOR-WIDTH": "FS-FDWIDTH",
        "FS-DOOR-WIDTH": "FS-DOORWIDTH", "FS-STAIR-WIDTH": "FS-STAIRWIDTH",
        "SF-GROUND-COVERAGE": "SF-COVERAGE", "SF-COVERAGE-RATIO": "SF-COVERAGE",
        "SF-FOOTPRINT": "SF-FOOTPRINT-CONSISTENCY",
    }
    return aliases.get(s, s)


def _extract_plan_value(plan: dict, rule_id: str, target: str) -> Optional[float]:
    """Extract the actual value from the plan JSON for a given rule+target."""
    rooms = plan.get("rooms", [])
    egress = plan.get("egress", {})
    coverage = plan.get("coverage_and_far", {})

    if rule_id in ("RD-AREA", "RD-WIDTH"):
        # Find room
        for r in rooms:
            room_key = f"{r.get('room_type', '')}_{r.get('room_index', 0)}"
            if room_key == target:
                if rule_id == "RD-AREA":
                    return r.get("area_sqm")
                else:
                    return r.get("min_dim_m")

    elif rule_id == "RD-RATIO":
        for r in rooms:
            room_key = f"{r.get('room_type', '')}_{r.get('room_index', 0)}"
            if room_key == target:
                w = r.get("width_m", 0)
                h = r.get("height_m", 0)
                md = r.get("min_dim_m", 1)
                if md > 0 and w > 0 and h > 0:
                    return round(max(w, h) / md, 3)

    elif rule_id == "FS-FDWIDTH":
        idx = _parse_target_idx(target)
        widths = egress.get("front_door_widths_m", [])
        if idx is not None and idx < len(widths):
            return widths[idx]

    elif rule_id == "FS-DOORWIDTH":
        idx = _parse_target_idx(target)
        widths = egress.get("door_widths_m", [])
        if idx is not None and idx < len(widths):
            return widths[idx]

    elif rule_id in ("FS-STAIRWIDTH", "FS-STAIRWIDTH-HIGHRISE"):
        idx = _parse_target_idx(target)
        stairs = egress.get("staircases", [])
        if idx is not None and idx < len(stairs):
            return stairs[idx].get("min_dim_m")

    elif rule_id == "SF-COVERAGE":
        return coverage.get("ground_coverage_ratio")

    elif rule_id == "SF-FAR":
        return coverage.get("far_proxy_single_floor")

    return None


def _parse_target_idx(target: str) -> Optional[int]:
    """Extract numeric index from target like 'door_2' or 'front_door_0'."""
    m = re.search(r'_(\d+)$', target)
    return int(m.group(1)) if m else None


def classify_error(
    error_type: str,  # "false_positive" or "false_negative"
    llm_violation: Optional[dict],
    gt_check: Optional[dict],
    plan: dict,
    mutations: list,
) -> Tuple[str, str]:
    """
    Classify a single error into the taxonomy.

    Returns: (category, detail_string)
    """
    if error_type == "parse_failure":
        return "PARSE_FAILURE", "LLM output could not be parsed"

    if error_type == "false_negative":
        # LLM missed a real violation
        rule_id = gt_check.get("rule_id", "?") if gt_check else "?"
        target = gt_check.get("target", "?") if gt_check else "?"
        # Check if this was an injected mutation
        is_mutation = any(
            m.get("rule_id", "").upper() == rule_id.upper()
            for m in mutations
        )
        detail = f"Missed {rule_id} on {target}"
        if is_mutation:
            detail += " (injected mutation)"
        return "MISSED_MUTATION" if is_mutation else "MISSED_NATIVE", detail

    if error_type == "false_positive":
        if llm_violation is None:
            return "HALLUCINATED", "LLM flagged plan as illegal with no specific violations"

        raw_rule = llm_violation.get("rule_id", "UNKNOWN")
        norm_rule = _normalise_rule_id(raw_rule)
        target = llm_violation.get("target", "?")
        reported_value = llm_violation.get("value")
        reported_threshold = llm_violation.get("threshold")

        # Is this rule_id even valid?
        if norm_rule not in RULE_THRESHOLDS:
            return "WRONG_RULE_ID", f"Unknown rule_id '{raw_rule}' on {target}"

        # Does the target exist in the plan?
        actual_value = _extract_plan_value(plan, norm_rule, target)
        if actual_value is None:
            # Target doesn't exist or can't be found
            return "WRONG_TARGET", f"{norm_rule} target '{target}' not found in plan"

        # Did the LLM misread the value?
        if reported_value is not None and actual_value is not None:
            try:
                if abs(float(reported_value) - float(actual_value)) > 0.05:
                    return "JSON_MISREAD", (
                        f"{norm_rule} on {target}: LLM says value={reported_value}, "
                        f"actual={actual_value}"
                    )
            except (TypeError, ValueError):
                pass

        # Did the LLM use the wrong threshold?
        expected_thresh = RULE_THRESHOLDS.get(norm_rule)
        if expected_thresh is not None and reported_threshold is not None:
            try:
                if isinstance(expected_thresh, (int, float)):
                    if abs(float(reported_threshold) - float(expected_thresh)) > 0.05:
                        return "WRONG_THRESHOLD", (
                            f"{norm_rule}: LLM threshold={reported_threshold}, "
                            f"correct={expected_thresh}"
                        )
            except (TypeError, ValueError):
                pass

        # Value is correct, threshold is correct, but the rule actually passes
        return "HALLUCINATED", (
            f"{norm_rule} on {target}: value={reported_value}, "
            f"threshold={reported_threshold}, but rule actually passes"
        )

    return "UNKNOWN", "Unclassified error"


def analyze_run(
    run_dir: Path,
    model_name: Optional[str] = None,
    dataset_path: Optional[str] = None,
) -> List[dict]:
    """
    Analyse a single run directory for error taxonomy.

    Returns list of error records.
    """
    # Find checkpoint files
    checkpoints = sorted(run_dir.glob("checkpoint_*.json"))
    if model_name:
        checkpoints = [c for c in checkpoints if model_name in c.stem]

    if not checkpoints:
        print(f"No checkpoint files found in {run_dir}")
        return []

    # Load dataset
    ds_path = None
    if dataset_path:
        ds_path = Path(dataset_path)
    else:
        # Try to find dataset.json in the run dir or from config
        config_path = run_dir / "run_history.json"
        if config_path.exists():
            with open(config_path) as f:
                history = json.load(f)
            # Look for dataset path in history
            for entry in history if isinstance(history, list) else [history]:
                dp = entry.get("config", {}).get("dataset_path")
                if dp:
                    ds_path = Path(dp)
                    break
        # Also check for dataset.json directly in run dir
        if ds_path is None and (run_dir / "dataset.json").exists():
            ds_path = run_dir / "dataset.json"

    dataset_plans = {}
    if ds_path and ds_path.exists():
        with open(ds_path) as f:
            ds = json.load(f)
        plans_list = ds.get("plans", ds) if isinstance(ds, dict) else ds
        if isinstance(plans_list, list):
            for entry in plans_list:
                pid = entry.get("original_plan_id", entry.get("plan_id"))
                if pid is not None:
                    dataset_plans[str(pid)] = entry

    all_errors = []

    for ckpt_path in checkpoints:
        model = ckpt_path.stem.replace("checkpoint_", "")
        print(f"  Analysing {model}...")

        with open(ckpt_path) as f:
            ckpt = json.load(f)

        responses = ckpt.get("raw_responses", ckpt.get("responses", []))
        scores = ckpt.get("detection_scores", [])

        for i, resp_entry in enumerate(responses):
            plan_id = str(resp_entry.get("plan_id", i))
            is_illegal = resp_entry.get("is_illegal", False)
            difficulty = resp_entry.get("difficulty")

            # Get plan data and mutations from dataset
            ds_entry = dataset_plans.get(plan_id, {})
            plan = ds_entry.get("plan", resp_entry.get("plan", {}))
            mutations = ds_entry.get("mutations_applied", [])

            # Get the LLM response
            parsed = resp_entry.get("response", {}).get("parsed")
            if parsed is None:
                all_errors.append({
                    "model": model,
                    "plan_id": plan_id,
                    "is_illegal": is_illegal,
                    "difficulty": difficulty,
                    "category": "PARSE_FAILURE",
                    "detail": "No parsed output",
                    "rule_id": None,
                    "target": None,
                })
                continue

            llm_violations = parsed.get("violations_found", [])
            llm_compliant = parsed.get("overall_compliant", len(llm_violations) == 0)

            # Get score data if available
            score = scores[i] if i < len(scores) else {}

            # Check for false positives (hallucinated violations)
            if not is_illegal and not llm_compliant:
                # Legal plan flagged as illegal
                for v in llm_violations:
                    cat, detail = classify_error(
                        "false_positive", v, None, plan, mutations
                    )
                    all_errors.append({
                        "model": model,
                        "plan_id": plan_id,
                        "is_illegal": False,
                        "difficulty": None,
                        "category": cat,
                        "detail": detail,
                        "rule_id": _normalise_rule_id(v.get("rule_id", "?")),
                        "target": v.get("target"),
                    })

            # Check for false negatives (missed mutations)
            if is_illegal:
                # Check which mutations were detected
                detected_rules = {
                    _normalise_rule_id(v.get("rule_id", ""))
                    for v in llm_violations
                }
                for mut in mutations:
                    mut_rule = mut.get("rule_id", "").upper()
                    if mut_rule not in detected_rules:
                        all_errors.append({
                            "model": model,
                            "plan_id": plan_id,
                            "is_illegal": True,
                            "difficulty": difficulty,
                            "category": "MISSED_MUTATION",
                            "detail": f"Missed {mut_rule} mutation",
                            "rule_id": mut_rule,
                            "target": mut.get("target"),
                        })

                # Also check for hallucinated violations on illegal plans
                gt_rules = {mut.get("rule_id", "").upper() for mut in mutations}
                for v in llm_violations:
                    norm = _normalise_rule_id(v.get("rule_id", ""))
                    if norm not in gt_rules:
                        cat, detail = classify_error(
                            "false_positive", v, None, plan, mutations
                        )
                        all_errors.append({
                            "model": model,
                            "plan_id": plan_id,
                            "is_illegal": True,
                            "difficulty": difficulty,
                            "category": cat,
                            "detail": detail,
                            "rule_id": norm,
                            "target": v.get("target"),
                        })

    return all_errors


def print_summary(errors: List[dict], model_filter: Optional[str] = None):
    """Print a summary of the error taxonomy."""
    if model_filter:
        errors = [e for e in errors if e["model"] == model_filter]

    if not errors:
        print("No errors to analyse.")
        return

    print(f"\n{'='*60}")
    print(f"ERROR TAXONOMY SUMMARY ({len(errors)} total errors)")
    print(f"{'='*60}\n")

    # By category
    cat_counts = Counter(e["category"] for e in errors)
    print("By Category:")
    for cat, n in cat_counts.most_common():
        pct = 100 * n / len(errors)
        print(f"  {cat:<25} {n:>5}  ({pct:5.1f}%)")

    # By rule
    print(f"\nBy Rule (top 15):")
    rule_counts = Counter(e["rule_id"] for e in errors if e["rule_id"])
    for rule, n in rule_counts.most_common(15):
        print(f"  {rule:<25} {n:>5}")

    # Missed mutations by difficulty
    missed = [e for e in errors if e["category"] == "MISSED_MUTATION"]
    if missed:
        print(f"\nMissed Mutations by Difficulty:")
        diff_counts = Counter(e["difficulty"] for e in missed)
        for diff, n in sorted(diff_counts.items(), key=lambda x: -(x[1])):
            print(f"  {str(diff):<20} {n:>5}")

    # Hallucinations by rule
    halluc = [e for e in errors if e["category"] == "HALLUCINATED"]
    if halluc:
        print(f"\nHallucinated Violations by Rule (top 10):")
        h_rules = Counter(e["rule_id"] for e in halluc)
        for rule, n in h_rules.most_common(10):
            print(f"  {rule:<25} {n:>5}")

    # By model
    models = set(e["model"] for e in errors)
    if len(models) > 1:
        print(f"\nBy Model:")
        for model in sorted(models):
            model_errors = [e for e in errors if e["model"] == model]
            cats = Counter(e["category"] for e in model_errors)
            top3 = ", ".join(f"{c}={n}" for c, n in cats.most_common(3))
            print(f"  {model:<30} {len(model_errors):>5} errors  ({top3})")


def save_csv(errors: List[dict], output_path: Path):
    """Save errors as CSV."""
    if not errors:
        return
    fieldnames = ["model", "plan_id", "is_illegal", "difficulty",
                  "category", "rule_id", "target", "detail"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(errors)
    print(f"\nSaved {len(errors)} error records to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Error taxonomy analysis for NBC detection benchmark"
    )
    parser.add_argument("run_dir", help="Results directory to analyse")
    parser.add_argument("--model", default=None,
                        help="Analyse only this model's checkpoint")
    parser.add_argument("--dataset", default=None,
                        help="Path to the dataset JSON used for the run")
    parser.add_argument("--all", action="store_true",
                        help="Scan all subdirectories in run_dir")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (default: <run_dir>/error_taxonomy.csv)")

    args = parser.parse_args()
    run_dir = Path(args.run_dir)

    if args.all:
        # Scan all subdirs
        subdirs = [d for d in run_dir.iterdir() if d.is_dir()]
        all_errors = []
        for sd in sorted(subdirs):
            print(f"\nScanning {sd.name}...")
            errors = analyze_run(sd, args.model, args.dataset)
            all_errors.extend(errors)
        errors = all_errors
        output_path = Path(args.output) if args.output else run_dir / "error_taxonomy_all.csv"
    else:
        errors = analyze_run(run_dir, args.model, args.dataset)
        output_path = Path(args.output) if args.output else run_dir / "error_taxonomy.csv"

    print_summary(errors, args.model)
    save_csv(errors, output_path)


if __name__ == "__main__":
    main()
