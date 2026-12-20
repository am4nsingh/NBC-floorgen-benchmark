#!/usr/bin/env python3
"""Re-score archived violation-detection runs with the corrected scorer.

No model is called. For each run this script:
  1. reproduces the stored per-plan scores with the original v1 behaviour, and
     stops if they do not match;
  2. re-scores the same responses with the corrected scorer;
  3. writes a report, CSV and charts per run, plus summary.csv (95% bootstrap
     CIs) and paired_tests.csv (exact McNemar, Holm-corrected);
  4. repeats the scoring per rule source (NBC, interior doors, design) in
     rule_groups.csv and rule_group_tests.csv.

Usage:
    python scripts/rescore_violation_runs.py --source <dir with paper_* runs> \
        --output results/v1_rescored
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nbc_benchmark.evaluation.report import (  # noqa: E402
    export_violation_detection_csv, generate_violation_detection_report,
    plot_difficulty_comparison, plot_violation_detection_chart,
)
from nbc_benchmark.evaluation.scorer import (  # noqa: E402
    RULE_GROUPS, aggregate_violation_detection, score_rule_group,
    score_violation_detection,
)
from nbc_benchmark.llm_clients.base import _last_answer_object  # noqa: E402

STRATEGIES = ("baseline", "decomposed", "fewshot_decomposed")
# The three groups, then sensitivity checks.
SCOPES = {
    **RULE_GROUPS,
    "nbc_plus_door": RULE_GROUPS["nbc"] | RULE_GROUPS["door"],
    "nbc_without_window_area": RULE_GROUPS["nbc"] - {"VL-BATH-WINDOW-AREA"},
    # This check has at most one real violation per 300 plans, but many false flags.
    "all_without_footprint": frozenset().union(*RULE_GROUPS.values())
                             - {"SF-FOOTPRINT-CONSISTENCY"},
}
CHECKED_FIELDS = (
    "parse_success", "mutation_only_llm_says_illegal", "mutation_only_binary_correct",
    "mutation_only_mutations_detected", "mutation_only_false_positives",
    "mutations_detected", "false_positives",
)


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_tag(tag):
    """paper_s42_decomposed_or_claude_haiku -> (42, 'decomposed', 'claude_haiku')"""
    _, seed, rest = tag.split("_", 2)
    strategy, model = rest.split("_or_")
    return int(seed[1:]), strategy, model.replace("_300a", "")


def final_answer(response):
    """The response re-parsed so that a model's last JSON answer is used."""
    parts = response.get("per_category_raw")
    if not parts:
        parsed = _last_answer_object(response.get("raw") or "")
        if response.get("parsed") is None or parsed is None or "violations_found" not in parsed:
            return response
        return {**response, "parsed": parsed}
    merged, compliant = [], True
    for part in parts.values():
        parsed = _last_answer_object(part.get("raw") or "")
        if parsed is None or "violations_found" not in parsed:
            parsed = part.get("parsed") or {}
        merged.extend(parsed.get("violations_found") or [])
        compliant = compliant and bool(parsed.get("overall_compliant", True))
    if response.get("parsed") is None:
        return response
    return {**response, "parsed": {"overall_compliant": compliant, "violations_found": merged}}


def bootstrap_ci(scores, reps=2000, seed=12345):
    """95% CIs for accuracy and specificity, resampling within each class."""
    ok = {c: [s["mutation_only_binary_correct"] for s in scores if s["is_illegal"] is c]
          for c in (True, False)}
    rng, acc, spec = random.Random(seed), [], []
    for _ in range(reps):
        hit = {c: sum(rng.choices(v, k=len(v))) for c, v in ok.items()}
        acc.append((hit[True] + hit[False]) / len(scores))
        spec.append(hit[False] / len(ok[False]))
    lo, hi = int(0.025 * reps), int(0.975 * reps) - 1
    return [round(sorted(x)[i], 4) for x in (acc, spec) for i in (lo, hi)]


def mcnemar(a, b):
    """Exact two-sided McNemar test on {plan_id: correct} dicts."""
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    n = only_a + only_b
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return only_a, only_b, min(1.0, 2 * tail / 2 ** n)


def f1_ci(scores, reps=2000, seed=12345):
    """95% CI for strict F1, resampling plans."""
    rows = [(s["strict_true_positives"], s["strict_flags"] + s["strict_gt_violations"])
            for s in scores]
    rng, f1 = random.Random(seed), []
    for _ in range(reps):
        pick = rng.choices(rows, k=len(rows))
        f1.append(2 * sum(t for t, _ in pick) / max(1, sum(d for _, d in pick)))
    f1.sort()
    return round(f1[int(0.025 * reps)], 4), round(f1[int(0.975 * reps) - 1], 4)


def paired_tests(correct):
    """McNemar tests between strategies and between models, Holm-corrected.

    `correct` maps (seed, strategy, model) to {plan_id: correct}.
    """
    tests = []

    def add(kind, seed, a, b, key_a, key_b):
        if key_a in correct and key_b in correct:
            only_a, only_b, p = mcnemar(correct[key_a], correct[key_b])
            tests.append({"comparison": kind, "seed": seed, "a": a, "b": b,
                          "only_a_correct": only_a, "only_b_correct": only_b, "p_value": p})
    models = sorted({m for _, _, m in correct})
    for seed in sorted({s for s, _, _ in correct}):
        for m in models:
            for i, a in enumerate(STRATEGIES):
                for b in STRATEGIES[i + 1:]:
                    add(f"strategy ({m})", seed, a, b, (seed, a, m), (seed, b, m))
        for s in STRATEGIES:
            for i, a in enumerate(models):
                for b in models[i + 1:]:
                    add(f"model ({s})", seed, a, b, (seed, s, a), (seed, s, b))

    running = 0.0
    for rank, row in enumerate(sorted(tests, key=lambda t: t["p_value"])):
        running = max(running, min(1.0, row["p_value"] * (len(tests) - rank)))
        row["p_holm"] = f"{running:.3g}"
        row["p_value"] = f"{row['p_value']:.3g}"
    return tests


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results/v1_rescored"))
    args = ap.parse_args()

    runs = sorted(d for d in args.source.glob("paper_*") if (d / "results.json").exists())
    if not runs:
        ap.error(f"no paper_* runs in {args.source}")
    inputs = {}  # seed -> (dataset entries, ground truth), keyed by plan id
    for run in runs:
        seed = split_tag(run.name)[0]
        if seed not in inputs and (run / "ground_truth.json").exists():
            inputs[seed] = (
                {e["plan"]["plan_id"]: e for e in read_json(run / "dataset.json")},
                {g["plan_id"]: g["checks"] for g in read_json(run / "ground_truth.json")},
            )

    summary, correct = [], {}
    group_rows, group_correct = [], {scope: {} for scope in SCOPES}
    for run in runs:
        seed, strategy, model = split_tag(run.name)
        entries, truth = inputs[seed]
        results = read_json(run / "results.json")
        (llm, block), = results["per_llm"].items()
        plans = block["plans"]
        if {p["plan_id"] for p in plans} != set(entries) or len(plans) != len(entries):
            raise SystemExit(f"{run.name}: plans do not match the seed-{seed} dataset")

        def score(response_of, **kw):
            return [score_violation_detection(entries[p["plan_id"]], response_of(p["response"]),
                                              truth[p["plan_id"]], **kw) for p in plans]

        original = score(lambda r: r, count_self_negated=True)
        bad = sum(any(new.get(k) != p["detection_score"].get(k) for k in CHECKED_FIELDS)
                  for new, p in zip(original, plans))
        if bad:
            raise SystemExit(f"{run.name}: {bad} stored scores not reproduced")

        scores = score(lambda r: r)
        vd = aggregate_violation_detection(scores)
        last = aggregate_violation_detection(score(final_answer))
        old = block["violation_detection"]["mutation_only"]
        mo, st = vd["mutation_only"], vd["strict"]
        correct[seed, strategy, model] = {
            p["plan_id"]: s["mutation_only_binary_correct"] for p, s in zip(plans, scores)}
        ci = bootstrap_ci(scores)
        summary.append({
            "run": run.name, "model": model, "strategy": strategy, "seed": seed,
            "n_plans": len(plans), "unparsed": sum(not s["parse_success"] for s in scores),
            "original_accuracy": old["binary_accuracy"],
            "original_specificity": old["true_negative_rate_specificity"],
            "accuracy": mo["binary_accuracy"], "accuracy_ci_low": ci[0], "accuracy_ci_high": ci[1],
            "specificity": mo["true_negative_rate_specificity"],
            "specificity_ci_low": ci[2], "specificity_ci_high": ci[3],
            "recall": mo["true_positive_rate_recall"],
            "strict_precision": st["precision"], "strict_recall": st["recall"],
            "strict_f1": st["f1_score"], "strict_exact_match_rate": st["exact_match_rate"],
            "strict_injected_detection": st["mutation_detection_rate"],
            "self_negated_entries_ignored": st["self_negated_entries"],
            "final_answer_accuracy": last["mutation_only"]["binary_accuracy"],
            "final_answer_strict_f1": last["strict"]["f1_score"],
            "diagnostic_value_checked_accuracy": st["diagnostic_value_checked_accuracy"],
        })

        totals = [0, 0, 0]
        for scope, rules in SCOPES.items():
            gs = [score_rule_group(entries[p["plan_id"]], p["response"],
                                   truth[p["plan_id"]], rules) for p in plans]
            g = aggregate_violation_detection(gs)
            gm, gst = g["mutation_only"], g["strict"]
            counts = [gst["true_positives"], gst["flags"], gst["gt_violations"]]
            if scope in RULE_GROUPS:
                totals = [a + b for a, b in zip(totals, counts)]
            group_correct[scope][seed, strategy, model] = {
                p["plan_id"]: s["mutation_only_binary_correct"] for p, s in zip(plans, gs)}
            lo, hi = f1_ci(gs)
            recall, spec = gm["true_positive_rate_recall"], gm["true_negative_rate_specificity"]
            group_rows.append({
                "scope": scope, "run": run.name, "model": model, "strategy": strategy,
                "seed": seed, "plans_breaking_group": sum(s["is_illegal"] for s in gs),
                "violations": counts[2], "flags": counts[1], "correct_flags": counts[0],
                "strict_precision": gst["precision"], "strict_recall": gst["recall"],
                "strict_f1": gst["f1_score"], "strict_f1_ci_low": lo, "strict_f1_ci_high": hi,
                "plan_accuracy": gm["binary_accuracy"], "plan_recall": recall,
                "plan_specificity": spec,
                "plan_balanced_accuracy": round((recall + spec) / 2, 4),
            })
        if totals != [st["true_positives"], st["flags"], st["gt_violations"]]:
            raise SystemExit(f"{run.name}: rule groups do not add up to the overall score")

        out = args.output / run.name
        out.mkdir(parents=True, exist_ok=True)
        stats_file = run / "dataset_statistics.json"
        stats = results.get("dataset_stats") or (read_json(stats_file) if stats_file.exists() else {})
        rescored = {
            "run_tag": f"{run.name} (re-scored)", "mode": "violation_detection",
            "timestamp": results.get("timestamp", "N/A"), "dataset_stats": stats,
            "config": {**results.get("config", {}), "sample_size": len(plans), "llm_names": [llm],
                       "gated_rules": vd["gated_rules"],
                       "categories": ["room_dimensions", "ventilation_light", "fire_safety_egress"]},
            "per_llm": {llm: {"violation_detection": vd}},
        }
        (out / "violation_detection_report.txt").write_text(
            generate_violation_detection_report(rescored), encoding="utf-8")
        export_violation_detection_csv(rescored, str(out / "violation_detection_metrics.csv"))
        plot_violation_detection_chart(rescored, str(out / "violation_detection_chart.png"))
        plot_difficulty_comparison(rescored, str(out / "difficulty_comparison.png"))

    tests = paired_tests(correct)
    # Holm correction is applied within each scope
    group_tests = [{"scope": scope, **row} for scope in SCOPES
                   for row in paired_tests(group_correct[scope])]
    group_rows.sort(key=lambda r: list(SCOPES).index(r["scope"]))

    for name, rows in (("summary.csv", summary), ("paired_tests.csv", tests),
                       ("rule_groups.csv", group_rows), ("rule_group_tests.csv", group_tests)):
        with open(args.output / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(runs)} runs: original scores reproduced, corrected results in {args.output}")


if __name__ == "__main__":
    main()
