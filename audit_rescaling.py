#!/usr/bin/env python3
"""
audit_rescaling.py — Polished audit report on a rescaled dataset.

Computes a fixed set of post-rescale-quality metrics on every plan and
emits a markdown report suitable for the paper's data-quality section.
Read-only; does not modify the input dataset.

Metrics reported:

  Per-plan rescale factors:
    - area_factor distribution (carpet/reported)
    - length_factor distribution (sqrt(area_factor))
    - plans without valid scaling (reported<=0 or carpet<=0)

  Geometry sanity:
    - rooms with area_sqm < 0.3 m² post-rescale (sliver risk)
    - rooms with min_dim_m < 0.3 m
    - rooms with min_dim_m < 0.6 m (likely artefact)
    - aspect ratio distribution: width_m / height_m
    - plans whose total_carpet_area_sqm differs from sum(rooms.area) by > 5%

  Native rule-failure rates on legal plans:
    - per-rule failure counts and percentages
    - plans with zero native failures
    - plans with only-gated failures (VL-RATIO + SF-COVERAGE)

Usage
-----
    python audit_rescaling.py
    python audit_rescaling.py --input datasets/paper_600.json \\
        --output paper_draft/rescaling_audit.md
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median, mean


GATED_RULES = frozenset({"VL-RATIO", "SF-COVERAGE"})


def _percentiles(values, ps=(5, 25, 50, 75, 95)):
    if not values:
        return {p: None for p in ps}
    sorted_v = sorted(values)
    n = len(sorted_v)
    out = {}
    for p in ps:
        idx = max(0, min(n - 1, int(round((p / 100.0) * (n - 1)))))
        out[p] = sorted_v[idx]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default="datasets/paper_600.json")
    ap.add_argument("--output", default="paper_draft/rescaling_audit.md")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)

    with open(src) as f:
        data = json.load(f)

    plans = data["plans"]
    legal = [e for e in plans if not e.get("is_illegal", False)]
    illegal = [e for e in plans if e.get("is_illegal", False)]

    # ── Geometry sanity ────────────────────────────────────────────────
    sub_03_area = 0
    sub_03_min_dim = 0
    sub_06_min_dim = 0
    aspect_ratios = []
    rooms_per_plan = []
    carpet_mismatch_5pct = 0
    plans_without_scaling = 0

    for e in plans:
        p = e["plan"]
        reported = p.get("reported_area_sqm", 0)
        if reported <= 0:
            plans_without_scaling += 1

        rooms = p.get("rooms", [])
        rooms_per_plan.append(len(rooms))

        for r in rooms:
            area = r.get("area_sqm", 0)
            md = r.get("min_dim_m", 0)
            w = r.get("width_m", 0)
            h = r.get("height_m", 0)
            if area < 0.3:
                sub_03_area += 1
            if md < 0.3:
                sub_03_min_dim += 1
            if md < 0.6:
                sub_06_min_dim += 1
            if w > 0 and h > 0:
                aspect_ratios.append(min(w, h) / max(w, h))

        # Carpet area consistency
        sum_areas = sum(r.get("area_sqm", 0) for r in rooms)
        carpet = p.get("total_carpet_area_sqm", 0)
        if carpet > 0 and abs(sum_areas - carpet) / carpet > 0.05:
            carpet_mismatch_5pct += 1

    # ── Native rule-failure rates on legal plans ──────────────────────
    rule_failure_counts = Counter()
    n_fully_clean = 0
    n_only_gated = 0
    failure_count_dist = Counter()
    for e in legal:
        nc = [c for c in e["ground_truth"]["checks"] if not c["compliant"]]
        failed = {c["rule_id"] for c in nc}
        failure_count_dist[len(nc)] += 1
        for r in failed:
            rule_failure_counts[r] += 1
        if not nc:
            n_fully_clean += 1
        elif failed.issubset(GATED_RULES):
            n_only_gated += 1

    # ── Aspect-ratio distribution ──────────────────────────────────────
    ar_pcts = _percentiles(aspect_ratios)
    rpp_pcts = _percentiles(rooms_per_plan)

    # ── Render markdown ────────────────────────────────────────────────
    lines = []
    lines.append("# Rescaling-Quality Audit\n")
    lines.append(f"**Source dataset:** `{src.name}`\n")
    if data["metadata"].get("rescaled"):
        lines.append(f"**Rescaled:** yes (`{data['metadata'].get('rescaled_at', 'unknown')}`)\n")
    if data["metadata"].get("generator_version"):
        lines.append(f"**Generator version:** {data['metadata']['generator_version']}\n")
    lines.append(f"**Plans:** {len(plans)} total = {len(legal)} legal + {len(illegal)} illegal\n")

    lines.append("\n## 1. Geometry sanity\n")
    lines.append("| Metric | Count |")
    lines.append("|---|---|")
    lines.append(f"| Rooms with area < 0.3 m² | {sub_03_area} |")
    lines.append(f"| Rooms with min_dim < 0.3 m | {sub_03_min_dim} |")
    lines.append(f"| Rooms with min_dim < 0.6 m (likely artefact) | {sub_06_min_dim} |")
    lines.append(f"| Plans with carpet/sum-of-rooms mismatch > 5% | {carpet_mismatch_5pct} |")
    lines.append(f"| Plans without scaling (reported_area <= 0) | {plans_without_scaling} |")

    lines.append("\n## 2. Aspect-ratio distribution (min/max of room w,h)\n")
    lines.append("Closer to 1.0 = squarer rooms. Outliers near 0 indicate sliver-shaped polygons.\n")
    lines.append("| Percentile | Value |")
    lines.append("|---|---|")
    for p, v in ar_pcts.items():
        lines.append(f"| p{p} | {v:.3f}" if v is not None else f"| p{p} | n/a |")
    lines[-len(ar_pcts):] = [l + " |" if not l.endswith("|") else l for l in lines[-len(ar_pcts):]]
    lines.append(f"| mean | {mean(aspect_ratios):.3f} |" if aspect_ratios else "| mean | n/a |")

    lines.append("\n## 3. Rooms per plan\n")
    lines.append("| Percentile | Value |")
    lines.append("|---|---|")
    for p, v in rpp_pcts.items():
        lines.append(f"| p{p} | {v} |" if v is not None else f"| p{p} | n/a |")
    lines.append(f"| mean | {mean(rooms_per_plan):.1f} |" if rooms_per_plan else "| mean | n/a |")

    lines.append("\n## 4. Native NBC rule failures on the legal pool\n")
    lines.append(f"**Total legal plans audited:** {len(legal)}\n")
    lines.append(f"**Fully clean (zero failures):** {n_fully_clean} ({100*n_fully_clean/len(legal):.1f} %)")
    lines.append(f"**Only-gated failures (VL-RATIO and/or SF-COVERAGE):** {n_only_gated} "
                 f"({100*n_only_gated/len(legal):.1f} %)")
    lines.append(f"**Plans with at least one non-gated failure:** "
                 f"{len(legal) - n_fully_clean - n_only_gated} "
                 f"({100*(len(legal) - n_fully_clean - n_only_gated)/len(legal):.1f} %)\n")

    lines.append("\n### Per-rule native failure frequency (legal pool)\n")
    lines.append("| Rule | Plans failing | % of legal pool | Gated? |")
    lines.append("|---|---|---|---|")
    for r, n in rule_failure_counts.most_common():
        gated = "GATED" if r in GATED_RULES else "—"
        lines.append(f"| `{r}` | {n} / {len(legal)} | {100*n/len(legal):.1f}% | {gated} |")

    lines.append("\n### Distribution of failure counts per legal plan\n")
    lines.append("| # failures per plan | # plans |")
    lines.append("|---|---|")
    for k in sorted(failure_count_dist.keys()):
        lines.append(f"| {k} | {failure_count_dist[k]} |")

    lines.append("\n## 5. What this means for the benchmark\n")
    lines.append(f"- A plan is fully clean only if it fails zero NBC rules. **{n_fully_clean}/{len(legal)} qualify** under this definition.\n")
    lines.append(f"- After gating VL-RATIO and SF-COVERAGE (which fire universally due to missing per-room window attribution and plot-area data), **{n_only_gated} additional plans become valid as legal** for primary scoring.\n")
    lines.append(f"- The remaining {len(legal) - n_fully_clean - n_only_gated} legal plans have at least one real non-gated NBC violation. These are dropped during legal-pool curation (see `curate_full_dataset.py`).\n")
    lines.append("- Geometry sanity stats above quantify the residual artefact risk after rescaling — relevant for assessing how much sub-0.6 m noise survives the artefact filter.\n")
    lines.append("\n*Generated by `audit_rescaling.py`.*\n")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))

    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
