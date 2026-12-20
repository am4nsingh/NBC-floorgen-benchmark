#!/usr/bin/env python3
"""
build_balanced_600.py -- Subsample paper_1100.json into a frozen,
binary-balanced and difficulty-balanced 600-plan dataset.

Output: datasets/local_600_balanced.json

Composition (deterministic per seed):
    300 legal
    300 illegal  =  100 subtle + 100 medium + 100 obvious
    -------------------------------------------------------
    600 total, 50% illegal binary base rate

Legal-pool curation
-------------------
Two filters are applied to the legal pool before sampling:

  1. passes_gated_only_filter -- keeps only plans whose ground-truth
     non-compliances lie entirely on rules excluded from primary scoring
     (VL-RATIO, SF-COVERAGE, SF-FAR). Plans failing RD-*, FS-*,
     VL-BATH-WINDOW, VL-BATH-WINDOW-AREA etc. are dropped.

  2. passes_llm_robust_filter -- drops plans with habitable/kitchen rooms
     close to NBC thresholds, eliminating threshold-boundary disagreements.

Illegal-pool curation
---------------------
Plans whose only injected mutations target gated rules (VL-RATIO,
SF-COVERAGE, SF-FAR) are invisible to the primary mutation-only scorer
and would inflate binary recall.  has_nongated_mutation() drops them.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "local_600_balanced.json"

# Target counts
N_LEGAL = 300
N_SUBTLE = 100
N_MEDIUM = 100
N_OBVIOUS = 100

# Rules excluded from primary scoring (must match scorer.py DEFAULT_GATED_RULES)
GATED_RULES = frozenset({"VL-RATIO", "SF-COVERAGE", "SF-FAR"})

# LLM-robust margin constants
HABITABLE_MIN_AREA_M2 = 10.0   # NBC strict threshold is 9.5
HABITABLE_MIN_DIM_M   = 2.5    # NBC strict threshold is 2.4
KITCHEN_MIN_AREA_M2   = 5.5    # NBC strict threshold is 5.0
KITCHEN_MIN_DIM_M     = 1.9    # NBC strict threshold is 1.8


def passes_gated_only_filter(entry: dict) -> bool:
    """True if the plan's native non-compliances are all on gated rules."""
    nc = [c for c in entry["ground_truth"]["checks"] if not c["compliant"]]
    if not nc:
        return True
    failed_rules = {c["rule_id"] for c in nc}
    return failed_rules.issubset(GATED_RULES)


def has_nongated_mutation(entry: dict) -> bool:
    """True if the plan has at least one injected mutation on a non-gated rule."""
    mutations = entry.get("mutations_applied", [])
    return any(
        m.get("rule_id", "").upper() not in GATED_RULES
        for m in mutations
    )


def passes_llm_robust_filter(plan: dict) -> bool:
    """True if every habitable/kitchen room sits comfortably above NBC thresholds."""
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
    if len(sys.argv) < 2:
        print("Usage: python scripts/build_balanced_600.py <source_json> [--seed N] [--output path]")
        print("Example: python scripts/build_balanced_600.py datasets/paper_1100.json")
        sys.exit(1)

    src_path = Path(sys.argv[1])
    seed = 42
    out_path = OUT

    # Parse optional args
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        if args[i] == "--seed" and i + 1 < len(args):
            seed = int(args[i + 1])
            i += 2
        elif args[i] == "--output" and i + 1 < len(args):
            out_path = Path(args[i + 1])
            i += 2
        else:
            i += 1

    src = json.load(open(src_path, "r", encoding="utf-8"))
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

    # Apply legal-pool curation filters
    raw_legal_count = len(pools["legal"])
    pools["legal"] = [
        p for p in pools["legal"]
        if passes_gated_only_filter(p) and passes_llm_robust_filter(p["plan"])
    ]
    print(f"\nLegal pool after curation filters: {len(pools['legal'])} / {raw_legal_count}")

    # Apply illegal-pool curation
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

    rng = random.Random(seed)
    sampled = []
    sampled += rng.sample(pools["legal"], N_LEGAL)
    sampled += rng.sample(pools["illegal_subtle"], N_SUBTLE)
    sampled += rng.sample(pools["illegal_medium"], N_MEDIUM)
    sampled += rng.sample(pools["illegal_obvious"], N_OBVIOUS)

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

    n_mut = sum(p.get("n_violations_injected", 0) for p in sampled)
    illegal_plans = [p for p in sampled if p["is_illegal"]]
    print(f"  total mutations injected : {n_mut}")
    print(f"  avg per illegal plan     : {n_mut / max(1, len(illegal_plans)):.2f}")

    nongated_mut = sum(
        sum(1 for m in p.get("mutations_applied", [])
            if m.get("rule_id", "").upper() not in GATED_RULES)
        for p in illegal_plans
    )
    print(f"  non-gated mutations      : {nongated_mut}  (primary scorer denominator)")

    # Rule coverage check
    from collections import defaultdict
    rule_mut_counts = defaultdict(int)
    for p in illegal_plans:
        for m in p.get("mutations_applied", []):
            rule_mut_counts[m.get("rule_id", "UNKNOWN")] += 1
    print(f"\n  Mutation coverage by rule:")
    for rid, cnt in sorted(rule_mut_counts.items(), key=lambda x: -x[1]):
        gated_tag = " [GATED]" if rid in GATED_RULES else ""
        print(f"    {rid:<25} {cnt:>4}{gated_tag}")

    out = {
        "metadata": {
            "description": (
                f"Balanced {len(sampled)}-plan subsample for benchmarks. "
                "Legal pool: gated-only + LLM-robust filters. "
                "Illegal pool: gated-only mutation plans removed."
            ),
            "source": str(src_path),
            "source_seed": src["metadata"].get("seed"),
            "subsample_seed": seed,
            "split": {
                "n_legal": N_LEGAL, "n_subtle": N_SUBTLE,
                "n_medium": N_MEDIUM, "n_obvious": N_OBVIOUS,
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
                "curated_legal_pool_size": len(pools["legal"]),
            },
            "illegal_pool_curation": {
                "gated_rules": sorted(GATED_RULES),
                "requirement": "at_least_one_non_gated_mutation",
            },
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
