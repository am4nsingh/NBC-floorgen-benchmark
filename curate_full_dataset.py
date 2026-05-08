#!/usr/bin/env python3
"""
curate_full_dataset.py — Curate the full 600-plan paper dataset.

Applies the same two filters used in `curate_legal_pool.py` (the
20-plan pilot curation) but to the entire 300-plan legal pool of
`datasets/paper_600.json`:

  Filter 1 — Gated-rule-only failures.
      Keep a legal plan only if its sole non-compliant ground-truth
      checks lie on rules already gated from primary scoring
      (VL-RATIO, SF-COVERAGE).

  Filter 2 — LLM threshold-robust margin.
      Drop a legal plan if any habitable/kitchen room sits within
      5 % of the strict NBC threshold:
        living/bedroom area  >= 10.0 m²  (NBC strict 9.5)
        living/bedroom min_dim >= 2.5 m  (NBC 2.4)
        kitchen area        >= 5.5 m²    (NBC 5.0)
        kitchen min_dim     >= 1.9 m     (NBC 1.8)

The 300 illegal plans are kept byte-for-byte. The output dataset is
therefore "fully clean legal pool" + "unchanged illegal pool", which
means the v1 → v2 swap is a controlled ablation: only the legal pool
changes between source and curated dataset.

Output: `datasets/paper_curated.json`

Usage
-----
    python curate_full_dataset.py
    python curate_full_dataset.py --input datasets/paper_600.json \\
        --output datasets/paper_curated.json
"""
import argparse
import copy
import json
from datetime import datetime
from pathlib import Path

# Rules excluded from primary scoring (gated)
GATED_RULES = frozenset({"VL-RATIO", "SF-COVERAGE"})

# Filter-2 (LLM threshold-robust) margins — same constants as curate_legal_pool.py
HABITABLE_MIN_AREA_M2 = 10.0
HABITABLE_MIN_DIM_M = 2.5
KITCHEN_MIN_AREA_M2 = 5.5
KITCHEN_MIN_DIM_M = 1.9


def passes_gated_only_filter(entry: dict) -> bool:
    nc = [c for c in entry["ground_truth"]["checks"] if not c["compliant"]]
    if not nc:
        return True
    failed = {c["rule_id"] for c in nc}
    return failed.issubset(GATED_RULES)


def passes_llm_robust_filter(plan: dict) -> bool:
    for r in plan.get("rooms", []):
        rt = r.get("room_type", "")
        area = r.get("area_sqm", 0)
        min_dim = r.get("min_dim_m", 999)
        if rt in ("living", "bedroom"):
            if area < HABITABLE_MIN_AREA_M2 or min_dim < HABITABLE_MIN_DIM_M:
                return False
        elif rt == "kitchen":
            if area < KITCHEN_MIN_AREA_M2 or min_dim < KITCHEN_MIN_DIM_M:
                return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", default="datasets/paper_600.json",
                    help="Source dataset (already rescaled and zombie-audited).")
    ap.add_argument("--output", default="datasets/paper_curated.json",
                    help="Curated output path.")
    ap.add_argument("--report-dropped", action="store_true",
                    help="Print plan_ids dropped by each filter.")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.output)

    with open(src) as f:
        data = json.load(f)

    if not data["metadata"].get("rescaled"):
        raise SystemExit(
            f"ERROR: {src} is not marked rescaled in metadata. "
            "Run rescale_dataset.py or regenerate via generate_dataset.py."
        )

    plans = data["plans"]
    legal = [e for e in plans if not e.get("is_illegal", False)]
    illegal = [e for e in plans if e.get("is_illegal", False)]
    print(f"Source: {len(legal)} legal + {len(illegal)} illegal = {len(plans)} plans")

    # Apply filters
    kept_legal = []
    dropped_filter1 = []
    dropped_filter2 = []
    for e in legal:
        pid = e["plan"].get("plan_id")
        if not passes_gated_only_filter(e):
            dropped_filter1.append(pid)
            continue
        if not passes_llm_robust_filter(e["plan"]):
            dropped_filter2.append(pid)
            continue
        kept_legal.append(e)

    kept_illegal = list(illegal)  # unchanged

    print()
    print(f"Filter 1 (gated-only failures):  {len(legal) - len(dropped_filter1)} pass, "
          f"{len(dropped_filter1)} drop")
    print(f"Filter 2 (LLM-robust margin):    {len(kept_legal)} pass, "
          f"{len(dropped_filter2)} drop")
    print(f"Total legal kept:                {len(kept_legal)} / {len(legal)} "
          f"({100*len(kept_legal)/len(legal):.1f} %)")
    print(f"Illegal kept (unchanged):        {len(kept_illegal)}")
    print(f"Curated total:                   {len(kept_legal) + len(kept_illegal)}")

    if args.report_dropped:
        print(f"\nDropped by filter 1 ({len(dropped_filter1)}): {dropped_filter1[:30]}{'...' if len(dropped_filter1) > 30 else ''}")
        print(f"Dropped by filter 2 ({len(dropped_filter2)}): {dropped_filter2[:30]}{'...' if len(dropped_filter2) > 30 else ''}")

    # Order: legal first, then illegal (so position doesn't leak label,
    # callers should reshuffle on load; here we keep deterministic order)
    curated_plans = kept_legal + kept_illegal

    metadata = copy.deepcopy(data["metadata"])
    metadata["description"] = (
        "NBC Floor Plan Benchmark — curated full dataset. Legal pool "
        f"reduced from {len(legal)} → {len(kept_legal)} via two filters: "
        "(1) only-gated-rule native failures (VL-RATIO/SF-COVERAGE); "
        "(2) LLM threshold-robust margin (habitable area >= 10.0 m², "
        "min_dim >= 2.5 m; kitchen area >= 5.5 m², min_dim >= 1.9 m). "
        f"Illegal pool ({len(kept_illegal)} plans) unchanged."
    )
    metadata["derived_from"] = src.name
    metadata["derived_at"] = datetime.now().isoformat()
    metadata["curation"] = {
        "n_legal_source": len(legal),
        "n_legal_after_filter1": len(legal) - len(dropped_filter1),
        "n_legal_after_filter2": len(kept_legal),
        "n_illegal_source": len(illegal),
        "n_illegal_kept": len(kept_illegal),
        "n_total_curated": len(curated_plans),
        "filter_gated_rules": sorted(GATED_RULES),
        "filter_llm_robust": {
            "habitable_min_area_m2": HABITABLE_MIN_AREA_M2,
            "habitable_min_dim_m": HABITABLE_MIN_DIM_M,
            "kitchen_min_area_m2": KITCHEN_MIN_AREA_M2,
            "kitchen_min_dim_m": KITCHEN_MIN_DIM_M,
        },
        "dropped_legal_plan_ids_filter1": dropped_filter1,
        "dropped_legal_plan_ids_filter2": dropped_filter2,
    }

    out_data = {"metadata": metadata, "plans": curated_plans}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(out_data, f, indent=2, default=str)

    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
