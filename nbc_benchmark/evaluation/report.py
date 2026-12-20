"""
Results analysis and reporting.

Generates comparison tables, visualisations, and a summary report
from benchmark results.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_results(results_path: str) -> dict:
    """Load a results.json file."""
    with open(results_path) as f:
        return json.load(f)


# ─────────────────────────────────────────────────────────────────────
# Text report
# ─────────────────────────────────────────────────────────────────────

def generate_text_report(results: dict) -> str:
    """Generate a human-readable text comparison report."""
    lines = []
    lines.append("=" * 72)
    lines.append("NBC FLOOR PLAN BENCHMARK — RESULTS REPORT")
    lines.append("=" * 72)
    lines.append(f"Run tag     : {results.get('run_tag', 'N/A')}")
    lines.append(f"Timestamp   : {results.get('timestamp', 'N/A')}")

    cfg = results.get("config", {})
    lines.append(f"Sample size : {cfg.get('sample_size', 'N/A')}")
    lines.append(f"Categories  : {', '.join(cfg.get('categories', []))}")
    lines.append(f"LLMs        : {', '.join(cfg.get('llm_names', []))}")
    lines.append("")

    # ── Aggregate comparison table ────────────────────────────────────
    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())

    if not llm_names:
        lines.append("No LLM results found.")
        return "\n".join(lines)

    header = f"{'Metric':<30}" + "".join(f"{n:>14}" for n in llm_names)
    lines.append("─" * len(header))
    lines.append("AGGREGATE METRICS")
    lines.append("─" * len(header))
    lines.append(header)
    lines.append("─" * len(header))

    metrics = [
        ("Parse Success Rate", "parse_success_rate"),
        ("Detection Rate", "mean_detection_rate"),
        ("Compliance Accuracy", "mean_compliance_accuracy"),
        ("Value Accuracy", "mean_value_accuracy"),
        ("Threshold Accuracy", "mean_threshold_accuracy"),
        ("Mean Composite Score", "mean_score"),
        ("Hallucination Rate", "mean_hallucination_rate"),
    ]

    for label, key in metrics:
        row = f"{label:<30}"
        for name in llm_names:
            agg = llm_data[name].get("aggregate", {})
            val = agg.get(key, 0.0)
            row += f"{val:>13.2%} "
        lines.append(row)

    lines.append("")

    # ── Per-category breakdown ────────────────────────────────────────
    lines.append("─" * len(header))
    lines.append("PER-CATEGORY COMPLIANCE ACCURACY")
    lines.append("─" * len(header))

    categories = cfg.get("categories", [])
    cat_header = f"{'Category':<30}" + "".join(f"{n:>14}" for n in llm_names)
    lines.append(cat_header)
    lines.append("─" * len(cat_header))

    for cat in categories:
        row = f"{cat:<30}"
        for name in llm_names:
            by_cat = llm_data[name].get("aggregate", {}).get("by_category", {})
            cat_data = by_cat.get(cat, {})
            acc = cat_data.get("compliance_accuracy", 0.0)
            row += f"{acc:>13.2%} "
        lines.append(row)

    lines.append("")

    # ── Per-category mean score ───────────────────────────────────────
    lines.append("─" * len(header))
    lines.append("PER-CATEGORY MEAN COMPOSITE SCORE")
    lines.append("─" * len(header))

    cat_header2 = f"{'Category':<30}" + "".join(f"{n:>14}" for n in llm_names)
    lines.append(cat_header2)
    lines.append("─" * len(cat_header2))

    for cat in categories:
        row = f"{cat:<30}"
        for name in llm_names:
            by_cat = llm_data[name].get("aggregate", {}).get("by_category", {})
            cat_data = by_cat.get(cat, {})
            score = cat_data.get("mean_score", 0.0)
            row += f"{score:>13.2%} "
        lines.append(row)

    lines.append("")
    lines.append("=" * 72)
    lines.append("END OF REPORT")
    lines.append("=" * 72)

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────
# CSV export
# ─────────────────────────────────────────────────────────────────────

def export_aggregate_csv(results: dict, output_path: str):
    """Export aggregate metrics as a CSV file for easy plotting."""
    import csv

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())

    rows = []
    metrics = [
        "parse_success_rate", "mean_detection_rate",
        "mean_compliance_accuracy", "mean_value_accuracy",
        "mean_threshold_accuracy", "mean_score", "mean_hallucination_rate",
    ]

    for name in llm_names:
        agg = llm_data[name].get("aggregate", {})
        row = {"llm": name}
        for m in metrics:
            row[m] = agg.get(m, 0.0)
        rows.append(row)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["llm"] + metrics)
        writer.writeheader()
        writer.writerows(rows)


def export_per_category_csv(results: dict, output_path: str):
    """Export per-category scores as a CSV."""
    import csv

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    categories = results.get("config", {}).get("categories", [])

    rows = []
    for name in llm_names:
        by_cat = llm_data[name].get("aggregate", {}).get("by_category", {})
        for cat in categories:
            cd = by_cat.get(cat, {})
            rows.append({
                "llm": name,
                "category": cat,
                "total_checks": cd.get("total_checks", 0),
                "compliance_accuracy": cd.get("compliance_accuracy", 0.0),
                "mean_value_accuracy": cd.get("mean_value_accuracy", 0.0),
                "mean_score": cd.get("mean_score", 0.0),
            })

    fields = ["llm", "category", "total_checks",
              "compliance_accuracy", "mean_value_accuracy", "mean_score"]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# ─────────────────────────────────────────────────────────────────────
# Matplotlib charts (optional — only if matplotlib available)
# ─────────────────────────────────────────────────────────────────────

def plot_comparison_chart(results: dict, output_path: str):
    """
    Generate a grouped bar chart comparing LLM performance.
    Saves to output_path (PNG).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("matplotlib not installed — skipping chart generation.")
        return

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    if not llm_names:
        return

    metrics = {
        "Compliance\nAccuracy": "mean_compliance_accuracy",
        "Value\nAccuracy": "mean_value_accuracy",
        "Detection\nRate": "mean_detection_rate",
        "Composite\nScore": "mean_score",
    }

    x = np.arange(len(metrics))
    width = 0.8 / len(llm_names)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, name in enumerate(llm_names):
        agg = llm_data[name].get("aggregate", {})
        values = [agg.get(k, 0.0) for k in metrics.values()]
        bars = ax.bar(
            x + i * width - (len(llm_names) - 1) * width / 2,
            values,
            width,
            label=name,
            color=colors[i % len(colors)],
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.1%}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("NBC Floor Plan Benchmark — LLM Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.keys())
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Chart saved to {output_path}")


def plot_category_heatmap(results: dict, output_path: str):
    """
    Generate a heatmap of per-category compliance accuracy by LLM.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    categories = results.get("config", {}).get("categories", [])

    if not llm_names or not categories:
        return

    data = []
    for name in llm_names:
        by_cat = llm_data[name].get("aggregate", {}).get("by_category", {})
        row = [by_cat.get(c, {}).get("compliance_accuracy", 0.0) for c in categories]
        data.append(row)

    data = np.array(data)
    fig, ax = plt.subplots(figsize=(10, 5))
    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels([c.replace("_", "\n") for c in categories], fontsize=9)
    ax.set_yticks(range(len(llm_names)))
    ax.set_yticklabels(llm_names)

    for i in range(len(llm_names)):
        for j in range(len(categories)):
            ax.text(j, i, f"{data[i, j]:.1%}", ha="center", va="center", fontsize=10)

    ax.set_title("Compliance Accuracy by Category and LLM")
    fig.colorbar(im, ax=ax, label="Accuracy")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Heatmap saved to {output_path}")


# =====================================================================
# Violation-detection reports
# =====================================================================

def _render_metric_block(
    title: str,
    llm_data: dict,
    llm_names: list,
    categories: list,
    path_key: Optional[str],
    w: int,
) -> list:
    """
    Render one metric block (binary + mutation + tiers + categories).
    path_key=None selects legacy metrics (at top level of violation_detection).
    path_key="mutation_only" selects the nested mutation-only sub-dict.
    """
    out = []
    out.append("─" * w)
    out.append(title)
    out.append("─" * w)

    def _vd(name):
        vd = llm_data[name].get("violation_detection", {})
        if path_key is None:
            return vd
        return vd.get(path_key, {})

    header = f"{'Metric':<35}" + "".join(f"{n:>13}" for n in llm_names)
    out.append(header)
    out.append("─" * w)

    binary_metrics = [
        ("Binary Accuracy", "binary_accuracy"),
        ("Precision", "precision"),
        ("Recall (TPR)", "true_positive_rate_recall"),
        ("Specificity (TNR)", "true_negative_rate_specificity"),
        ("False Positive Rate", "false_positive_rate"),
        ("F1 Score", "f1_score"),
    ]
    for label, key in binary_metrics:
        row = f"{label:<35}"
        for name in llm_names:
            val = _vd(name).get(key, 0.0)
            row += f"{val:>12.2%} "
        out.append(row)
    out.append("")

    # Confusion matrices
    out.append("  Confusion matrices:")
    for name in llm_names:
        cm = _vd(name).get("confusion_matrix", {}) or {}
        out.append(
            f"    {name:<12}  TP={cm.get('tp', 0):>4}  FP={cm.get('fp', 0):>4}  "
            f"FN={cm.get('fn', 0):>4}  TN={cm.get('tn', 0):>4}"
        )
    out.append("")

    # Per-mutation
    out.append("  Per-mutation:")
    mut_metrics = [
        ("Mutation Detection Rate", "mutation_detection_rate"),
        ("Total Mutations Injected", "total_mutations_injected"),
        ("Total Mutations Detected", "total_mutations_detected"),
        ("Total False Positives", "total_false_positives"),
    ]
    mm_header = f"  {'Metric':<33}" + "".join(f"{n:>13}" for n in llm_names)
    out.append(mm_header)
    for label, key in mut_metrics:
        row = f"  {label:<33}"
        for name in llm_names:
            val = _vd(name).get(key, 0)
            if isinstance(val, float):
                row += f"{val:>12.2%} "
            else:
                row += f"{val:>12} "
        out.append(row)
    out.append("")

    # By difficulty
    out.append("  By difficulty:")
    for diff in ["subtle", "medium", "obvious"]:
        out.append(f"    {diff.upper()}:")
        for label, key in [("Binary Recall", "binary_recall"),
                           ("Mutation Detection", "mutation_detection_rate")]:
            row = f"      {label:<31}"
            for name in llm_names:
                bd = _vd(name).get("by_difficulty", {}).get(diff, {}) or {}
                row += f"{bd.get(key, 0.0):>12.2%} "
            out.append(row)
    out.append("")

    # By category
    out.append("  By category (mutation detection rate):")
    for cat in categories:
        row = f"    {cat:<31}"
        for name in llm_names:
            bc = _vd(name).get("by_category", {}).get(cat, {}) or {}
            rate = bc.get("detection_rate", 0.0)
            row += f"{rate:>12.2%} "
        out.append(row)
    out.append("")

    return out


def _render_strict_block(llm_data: dict, llm_names: list, w: int) -> list:
    """Per-violation metrics that require the exact rule and target."""
    out = ["─" * w, "STRICT PER-VIOLATION METRICS (exact rule + target)", "─" * w,
           f"{'Metric':<35}" + "".join(f"{n:>13}" for n in llm_names)]
    for label, key in [
        ("Precision", "precision"), ("Recall", "recall"), ("F1 Score", "f1_score"),
        ("Plans matched exactly", "exact_match_rate"),
        ("Injected violations detected", "mutation_detection_rate"),
        ("Entries marked compliant (ignored)", "self_negated_entries"),
        ("Diagnostic: value-checked acc.*", "diagnostic_value_checked_accuracy"),
    ]:
        row = f"{label:<35}"
        for name in llm_names:
            val = llm_data[name].get("violation_detection", {}).get("strict", {}).get(key, 0)
            row += f"{val:>12.2%} " if isinstance(val, float) else f"{val:>12} "
        out.append(row)
    out += ["  * Plan accuracy if code compared the model's cited value and threshold.",
            "    It corrects model mistakes; do not report it as model accuracy.", ""]
    return out


def generate_violation_detection_report(results: dict) -> str:
    """Generate a text report for the violation-detection benchmark.

    Renders two parallel scoring blocks:
      * PRIMARY — mutation-only (Route 1 + 2): gates rules that cannot be
        fairly evaluated on ResPlan source data (default VL-RATIO,
        SF-COVERAGE) and counts plans as "illegal per the LLM" only if
        the LLM flagged a non-gated violation.
      * SUPPLEMENTARY — legacy: scores against every rule.
    """
    lines = []
    w = 76
    lines.append("=" * w)
    lines.append("NBC FLOOR PLAN BENCHMARK — VIOLATION DETECTION REPORT")
    lines.append("=" * w)
    lines.append(f"Run tag     : {results.get('run_tag', 'N/A')}")
    lines.append(f"Mode        : {results.get('mode', 'N/A')}")
    lines.append(f"Timestamp   : {results.get('timestamp', 'N/A')}")

    cfg = results.get("config", {})
    ds = results.get("dataset_stats", {})
    lines.append(f"Sample size : {cfg.get('sample_size', 'N/A')}")
    lines.append(f"Difficulty  : {cfg.get('mutation_difficulty', 'N/A')}")
    lines.append(f"Legal plans : {ds.get('legal_plans', 'N/A')}")
    lines.append(f"Illegal plans: {ds.get('illegal_plans', 'N/A')}")
    lines.append(f"Total mutations: {ds.get('total_mutations_injected', 'N/A')}")
    lines.append(f"LLMs        : {', '.join(cfg.get('llm_names', []))}")
    gated = cfg.get("gated_rules") or []
    lines.append(
        f"Gated rules : {', '.join(gated) if gated else '(none)'}"
    )
    lines.append("")

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    if not llm_names:
        lines.append("No LLM results found.")
        return "\n".join(lines)

    categories = cfg.get("categories", [])

    # Decide whether we have mutation-only data available. If the scorer
    # emitted a `mutation_only` sub-dict, we show it as primary.
    first_vd = llm_data[llm_names[0]].get("violation_detection", {})
    has_mutation_only = "mutation_only" in first_vd

    if has_mutation_only:
        lines.extend([
            "PRIMARY — MUTATION-ONLY SCORING (Route 1 + 2)",
            (
                f"  Rules excluded from scoring: {', '.join(gated) or '(none)'}."
                "  These rules fire natively on legal source plans due to"
                " missing per-room window area and plot-area metadata in"
                " ResPlan, so including them biases FPR upward without"
                " reflecting real detection quality."
            ),
            "",
        ])
        lines.extend(_render_metric_block(
            "MUTATION-ONLY METRICS (primary)",
            llm_data, llm_names, categories, path_key="mutation_only", w=w,
        ))
        if "strict" in first_vd:
            lines.extend(_render_strict_block(llm_data, llm_names, w))
        lines.extend([
            "SUPPLEMENTARY — LEGACY SCORING (all rules)",
            (
                "  Shown for comparison; treats every NBC rule equally"
                " including the gated ones. Legal-plan FPR is usually"
                " inflated because gated rules fire on ~every legal plan."
            ),
            "",
        ])
        lines.extend(_render_metric_block(
            "LEGACY METRICS (all rules)",
            llm_data, llm_names, categories, path_key=None, w=w,
        ))
    else:
        # No mutation-only data (older results) — fall back to legacy only
        lines.extend(_render_metric_block(
            "BINARY CLASSIFICATION + MUTATION DETECTION (legacy)",
            llm_data, llm_names, categories, path_key=None, w=w,
        ))

    lines.append("=" * w)
    lines.append("END OF REPORT")
    lines.append("=" * w)
    return "\n".join(lines)


def export_violation_detection_csv(results: dict, output_path: str):
    """Export violation-detection metrics as CSV.

    Includes both legacy and mutation-only (gated) columns when the latter
    are present in the results. Mutation-only columns are prefixed ``mo_``.
    """
    import csv

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())

    legacy_metrics = [
        "binary_accuracy", "precision", "true_positive_rate_recall",
        "true_negative_rate_specificity", "false_positive_rate",
        "f1_score", "mutation_detection_rate", "parse_success_rate",
        "total_false_positives",
    ]
    mo_metrics = [
        "binary_accuracy", "precision", "true_positive_rate_recall",
        "true_negative_rate_specificity", "false_positive_rate",
        "f1_score", "mutation_detection_rate", "total_false_positives",
    ]
    strict_metrics = [
        "precision", "recall", "f1_score", "exact_match_rate",
        "mutation_detection_rate", "self_negated_entries",
        "diagnostic_value_checked_accuracy",
    ]

    rows = []
    for name in llm_names:
        vd = llm_data[name].get("violation_detection", {}) or {}
        row = {"llm": name}
        for m in legacy_metrics:
            row[m] = vd.get(m, 0.0)
        mo = vd.get("mutation_only", {}) or {}
        for m in mo_metrics:
            row[f"mo_{m}"] = mo.get(m, 0.0)
        strict = vd.get("strict", {}) or {}
        for m in strict_metrics:
            row[f"strict_{m}"] = strict.get(m, "")
        rows.append(row)

    fieldnames = (["llm"] + legacy_metrics + [f"mo_{m}" for m in mo_metrics]
                  + [f"strict_{m}" for m in strict_metrics])
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_violation_detection_chart(results: dict, output_path: str):
    """Bar chart comparing violation-detection performance."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    if not llm_names:
        return

    metrics = {
        "Binary\nAccuracy": "binary_accuracy",
        "Precision": "precision",
        "Recall\n(TPR)": "true_positive_rate_recall",
        "F1\nScore": "f1_score",
        "Mutation\nDetection": "mutation_detection_rate",
    }

    x = np.arange(len(metrics))
    width = 0.8 / len(llm_names)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, name in enumerate(llm_names):
        vd = llm_data[name].get("violation_detection", {})
        vd = vd.get("mutation_only", vd)  # in-scope rules when available
        values = [vd.get(k, 0.0) for k in metrics.values()]
        bars = ax.bar(
            x + i * width - (len(llm_names) - 1) * width / 2,
            values, width,
            label=name, color=colors[i % len(colors)],
        )
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.1%}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_ylabel("Score")
    ax.set_title("NBC Violation Detection Benchmark — LLM Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics.keys())
    ax.set_ylim(0, 1.15)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Chart saved to {output_path}")


def plot_difficulty_comparison(results: dict, output_path: str):
    """Line chart showing detection rate across difficulty tiers."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    llm_data = results.get("per_llm", {})
    llm_names = list(llm_data.keys())
    if not llm_names:
        return

    diffs = ["subtle", "medium", "obvious"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, name in enumerate(llm_names):
        vd = llm_data[name].get("violation_detection", {})
        bd = vd.get("mutation_only", vd).get("by_difficulty", {})
        rates = [bd.get(d, {}).get("mutation_detection_rate", 0.0) for d in diffs]
        ax.plot(diffs, rates, "o-", label=name, color=colors[i % len(colors)],
                linewidth=2, markersize=8)

    ax.set_ylabel("Mutation Detection Rate")
    ax.set_xlabel("Violation Difficulty")
    ax.set_title("Detection Rate by Violation Difficulty")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Chart saved to {output_path}")
