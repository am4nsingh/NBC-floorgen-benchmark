#!/usr/bin/env python3
"""
build_balanced_200.py -- Subsample paper_600.json into a frozen,
binary-balanced and difficulty-balanced 200-plan dataset.

Output: datasets/local_200_balanced.json

Composition (seed=42, deterministic):
    100 legal
    100 illegal  =  34 subtle + 33 medium + 33 obvious
    -------------------------------------------------------
    200 total, 50% illegal binary base rate

Legal-pool curation (mirrors curate_legal_pool.py)
---------------------------------------------------
Two filters are applied to the legal pool before sampling to prevent
dataset contamination -- the same issue that affected the original
build where 48 of 100 "legal" plans had genuine non-gated NBC
violations (primarily FS-DOORWIDTH), causing frontier models to be
incorrectly penalised for correctly detecting them.

  1. passes_gated_only_filter -- keeps only plans whose ground-truth
     non-compliances lie entirely on rules excluded from primary scoring
     (VL-RATIO, SF-COVERAGE, SF-FAR). Plans failing RD-*, FS-*,
     VL-BATH-WINDOW etc. are dropped.

  2. passes_llm_robust_filter -- drops plans with habitable/kitchen rooms
     close to NBC thresholds, eliminating threshold-boundary disagreements:
       living/bedroom area  >= 10.0 m2  (NBC strict >= 9.5)
       living/bedroom dim   >= 2.5 m    (NBC strict >= 2.4)
       kitchen area         >= 5.5 m2   (NBC strict >= 5.0)
       kitchen dim          >= 1.9 m    (NBC strict >= 1.8)

Illegal-pool curation
---------------------
Plans whose only injected mutations target gated rules (VL-RATIO,
SF-COVERAGE, SF-FAR) are invisible to the primary mutation-only scorer
and would inflate binary recall without contributing to the mutation
detection denominator.  has_nongated_mutation() drops them.

paper_600.json legal pool: 300 plans
  After gated-only filter: 149
  After both filters:      144  (sufficient for N_LEGAL=100)
"""

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "datasets" / "paper_600.json"
OUT = ROOT / "datasets" / "local_200_balanced.json"
SEED = 42

# Target counts
N_LEGAL = 100
N_SUBTLE = 34
N_MEDIUM = 33
N_OBVIOUS = 33

# Rules excluded from primary scoring (must match scorer.py DEFAULT_GATED_RULES)
GATED_RULES = frozenset({"VL-RATIO", "SF-COVERAGE", "SF-FAR"})

# LLM-robust margin constants (same as curate_legal_pool.py)
HABITABLE_MIN_AREA_M2 = 10.0   # NBC strict threshold is 9.5
HABITABLE_MIN_DIM_M   = 2.5    # NBC strict threshold is 2.4
KITCHEN_MIN_AREA_M2   = 5.5    # NBC strict threshold is 5.0
KITCHEN_MIN_DIM_M     = 1.9    # NBC strict threshold is 1.8


def passes_gated_only_filter(entry: dict) -> bool:
    """True if the plan's native non-compliances are all on gated rules.

    Mirrors curate_legal_pool.passes_gated_only_filter exactly.
    """
    nc = [c for c in entry["ground_truth"]["checks"] if not c["compliant"]]
    if not nc:
        return True  # fully clean (rare)
    failed_rules = {c["rule_id"] for c in nc}
    return failed_rules.issubset(GATED_RULES)


def has_nongated_mutation(entry: dict) -> bool:
    """True if the plan has at least one injected mutation on a non-gated rule.

    Illegal plans whose only mutations are on gated rules (VL-RATIO,
    SF-COVERAGE, SF-FAR) are invisible to the primary mutation-only scorer
    and would inflate binary recall without contributing to the mutation
    detection denominator.  Dropping them keeps the benchmark honest.
    """
    mutations = entry.get("mutations_applied", [])
    return any(
        m.get("rule_id", "").upper() not in GATED_RULES
        for m in mutations
    )


def passes_llm_robust_filter(plan: dict) -> bool:
    """True if every habitable/kitchen room sits comfortably above NBC thresholds.

    Mirrors curate_legal_pool.passes_llm_robust_filter exactly.
    """
    for r in plan.get("rooms", []):
        rt   = r.get("room_type", "")
        area = r.get("area_sqm", 0)
        dim  = r.get("min_dim_m", 999)
        if rt in ("living", "bedroom"):
            if area < HABITABLE_MIN_AREA_M2 or dim < HABITABLE_MIN_DIM_M:
                return False
        elif rt == "kitchen":
            if area < KITCHEN_MIN_AREA_M2 or dim < KITCHEN_MIN_DIM_M:
                return False
    return True


def main():
    src = json.load(open(SRC, "r", encoding="utf-8"))
    plans = src["plans"]

    # Bucket the source pool by split
    pools = {"legal": [], "illegal_subtle": [], "illegal_medium": [], "illegal_obvious": []}
    for p in plans:
        split = p.get("split")
        if split in pools:
            pools[split].append(p)

    print("Source pool sizes (pre-filter):")
    for k, v in pools.items():
        print(f"  {k:20s}  {len(v)}")

    # Apply legal-pool curation filters before sampling
    raw_legal_count = len(pools["legal"])
    pools["legal"] = [
        p for p in pools["legal"]
        if passes_gated_only_filter(p) and passes_llm_robust_filter(p["plan"])
    ]
    print(f"\nLegal pool after curation filters: {len(pools['legal'])} / {raw_legal_count}")
    print(f"  gated-only + llm-robust  ->  {len(pools['legal'])} clean plans")

    # Apply illegal-pool curation: drop plans whose only mutations are on
    # gated rules (VL-RATIO, SF-COVERAGE, SF-FAR) -- they are invisible to
    # the primary mutation-only scorer and would inflate binary recall
    # without contributing to the mutation detection denominator.
    for split_key in ("illegal_subtle", "illegal_medium", "illegal_obvious"):
        before = len(pools[split_key])
        pools[split_key] = [p for p in pools[split_key] if has_nongated_mutation(p)]
        after = len(pools[split_key])
        if before != after:
            print(f"  {split_key}: dropped {before - after} gated-only plans  ({after} remain)")

    # Sanity: enough plans in each bucket
    for k, n in [("legal", N_LEGAL), ("illegal_subtle", N_SUBTLE),
                 ("illegal_medium", N_MEDIUM), ("illegal_obvious", N_OBVIOUS)]:
        if len(pools[k]) < n:
            raise RuntimeError(f"Not enough plans in {k}: have {len(pools[k])}, need {n}")

    rng = random.Random(SEED)
    sampled = []
    sampled += rng.sample(pools["legal"], N_LEGAL)
    sampled += rng.sample(pools["illegal_subtle"], N_SUBTLE)
    sampled += rng.sample(pools["illegal_medium"], N_MEDIUM)
    sampled += rng.sample(pools["illegal_obvious"], N_OBVIOUS)

    # Shuffle final order so legal/illegal aren't blocked
    rng.shuffle(sampled)

    # Verification
    c_illegal = Counter(p["is_illegal"] for p in sampled)
    c_split = Counter(p.get("split") for p in sampled)
    c_diff = Counter(p.get("difficulty") for p in sampled)

    print("\nFinal composition:")
    print(f"  total      : {len(sampled)}")
    print(f"  is_illegal : {dict(c_illegal)}")
    print(f"  split      : {dict(c_split)}")
    print(f"  difficulty : {dict(c_diff)}")

    # Mutations summary
    n_mut = sum(p.get("n_violations_injected", 0) for p in sampled)
    illegal_plans = [p for p in sampled if p["is_illegal"]]
    print(f"  total mutations injected : {n_mut}")
    print(f"  avg per illegal plan     : {n_mut / max(1, len(illegal_plans)):.2f}")

    # Non-gated mutations only (what the primary scorer sees)
    nongated_mut = sum(
        sum(1 for m in p.get("mutations_applied", [])
            if m.get("rule_id", "").upper() not in GATED_RULES)
        for p in illegal_plans
    )
    print(f"  non-gated mutations      : {nongated_mut}  (primary scorer denominator)")

    # Build output with metadata
    out = {
        "metadata": {
            "description": (
                "Balanced 200-plan subsample of paper_600.json for local-model benchmarks. "
                "Legal pool: gated-only + LLM-robust filters eliminate plans with native "
                "non-gated NBC violations. "
                "Illegal pool: plans with only gated-rule mutations (VL-RATIO, SF-COVERAGE, "
                "SF-FAR) removed so every illegal plan contributes to the primary "
                "mutation-detection denominator."
            ),
            "source": "datasets/paper_600.json",
            "source_seed": src["metadata"].get("seed"),
            "subsample_seed": SEED,
            "split": {
                "n_legal": N_LEGAL,
                "n_subtle": N_SUBTLE,
                "n_medium": N_MEDIUM,
                "n_obvious": N_OBVIOUS,
                "total": len(sampled),
            },
            "illegal_ratio": sum(1 for p in sampled if p["is_illegal"]) / len(sampled),
            "categories": src["metadata"].get("categories"),
            "violations_per_plan": src["metadata"].get("violations_per_plan"),
            "legal_pool_curation": {
                "gated_rules": sorted(GATED_RULES),
                "llm_robust_filter": {
                    "habitable_min_area_m2": HABITABLE_MIN_AREA_M2,
                    "habitable_min_dim_m": HABITABLE_MIN_DIM_M,
                    "kitchen_min_area_m2": KITCHEN_MIN_AREA_M2,
                    "kitchen_min_dim_m": KITCHEN_MIN_DIM_M,
                },
                "raw_legal_pool_size": raw_legal_count,
                "curated_legal_pool_size": len(pools["legal"]) + N_LEGAL,
            },
            "illegal_pool_curation": {
                "gated_rules": sorted(GATED_RULES),
                "requirement": "at_least_one_non_gated_mutation",
                "note": (
                    "Illegal plans with only gated-rule mutations are invisible to the "
                    "mutation-only scorer and inflate binary recall without contributing "
                    "to the mutation detection denominator."
                ),
            },
            "bathroom_threshold_note": (
                "Ground-truth bathroom checks use thresholds frozen at dataset generation "
                "time (min_area=1.5 m2, min_width=1.0 m). rules.py was patched 2026-04-25 "
                "to NBC 2016 Part-3 values (min_area=1.8 m2, min_width=1.2 m). The dataset "
                "GT is internally self-consistent; the divergence affects only re-evaluation "
                "with the current rules.py."
            ),
            "statistics": {
                "total_plans": len(sampled),
                "legal_plans": c_illegal[False],
                "illegal_plans": c_illegal[True],
                "by_difficulty": dict(c_diff),
                "by_split": dict(c_split),
                "total_mutations_injected": n_mut,
                "non_gated_mutations_injected": nongated_mut,
                "avg_violations_per_illegal_plan": round(
                    n_mut / max(1, len(illegal_plans)), 3
                ),
            },
        },
        "plans": sampled,
    }

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT}  ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
