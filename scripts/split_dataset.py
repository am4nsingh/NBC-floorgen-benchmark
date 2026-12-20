#!/usr/bin/env python3
"""
split_dataset.py — Split 600-plan balanced datasets into two non-overlapping
300-plan balanced halves (A and B).

Each half gets:  150 legal + 50 subtle + 50 medium + 50 obvious = 300 plans

Also produces an index mapping JSON so that results from the original 600-plan
checkpoint can be filtered to either subset without re-running.

Usage:
    # Split all three seeds
    python scripts/split_dataset.py --dataset-dir datasets/

    # Split a single seed
    python scripts/split_dataset.py --dataset-dir datasets/ --seeds 42

Output (per seed):
    datasets/local_300a_balanced_seed{S}.json   — subset A (run now)
    datasets/local_300b_balanced_seed{S}.json   — subset B (run later)
    datasets/index_map_seed{S}.json             — mapping file
"""

import argparse
import json
import random
import sys
from pathlib import Path
from collections import Counter


SPLIT_QUOTAS = {
    "legal": 150,
    "illegal_subtle": 50,
    "illegal_medium": 50,
    "illegal_obvious": 50,
}


def load_dataset(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_600_to_300s(data: dict, seed: int) -> tuple:
    """
    Split a 600-plan dataset into two balanced 300-plan halves.

    Returns (subset_a, subset_b, index_map) where:
      - subset_a/b are full dataset dicts (metadata + plans)
      - index_map records the original 600-plan index for each plan
        in both subsets, enabling checkpoint filtering.
    """
    plans = data["plans"]
    assert len(plans) == 600, f"Expected 600 plans, got {len(plans)}"

    # Group indices by split label
    by_split = {}
    for i, p in enumerate(plans):
        s = p["split"]
        by_split.setdefault(s, []).append(i)

    # Validate we have enough
    for split_name, quota in SPLIT_QUOTAS.items():
        available = len(by_split.get(split_name, []))
        assert available >= quota * 2, (
            f"Need {quota * 2} plans for split '{split_name}', only have {available}"
        )

    # Shuffle each split's indices deterministically, then deal into A and B
    rng = random.Random(seed)

    a_indices = []
    b_indices = []

    for split_name, quota in SPLIT_QUOTAS.items():
        indices = by_split[split_name][:]
        rng.shuffle(indices)
        a_indices.extend(sorted(indices[:quota]))
        b_indices.extend(sorted(indices[quota:quota * 2]))

    # Sort by original index to preserve dataset ordering
    a_indices.sort()
    b_indices.sort()

    # Build subset datasets
    def build_subset(indices, label):
        subset_plans = [plans[i] for i in indices]
        # Verify distribution
        dist = Counter(p["split"] for p in subset_plans)
        assert dist == SPLIT_QUOTAS, f"Subset {label} distribution mismatch: {dict(dist)}"
        return subset_plans

    a_plans = build_subset(a_indices, "A")
    b_plans = build_subset(b_indices, "B")

    # Build metadata for subsets
    orig_meta = data.get("metadata", {})

    def make_meta(label, indices):
        return {
            "description": (
                f"Balanced 300-plan subset {label} of 600-plan seed-{seed} dataset. "
                f"Non-overlapping with subset {'B' if label == 'A' else 'A'}."
            ),
            "source": f"local_600_balanced_seed{seed}.json",
            "source_seed": seed,
            "subsample_seed": seed,
            "subset": label,
            "parent_indices": indices,
            "split": {
                "n_legal": 150,
                "n_subtle": 50,
                "n_medium": 50,
                "n_obvious": 50,
                "total": 300,
            },
            "illegal_ratio": 0.5,
            "categories": orig_meta.get("categories", []),
            "violations_per_plan": orig_meta.get("violations_per_plan", {}),
            "legal_pool_curation": orig_meta.get("legal_pool_curation", {}),
            "illegal_pool_curation": orig_meta.get("illegal_pool_curation", {}),
        }

    subset_a = {"metadata": make_meta("A", a_indices), "plans": a_plans}
    subset_b = {"metadata": make_meta("B", b_indices), "plans": b_plans}

    # Index map: for each subset, map new_index -> original_600_index
    index_map = {
        "seed": seed,
        "source": f"local_600_balanced_seed{seed}.json",
        "subset_a": {
            "file": f"local_300a_balanced_seed{seed}.json",
            "count": len(a_indices),
            "distribution": dict(Counter(plans[i]["split"] for i in a_indices)),
            "new_to_original": {str(new_i): orig_i for new_i, orig_i in enumerate(a_indices)},
            "original_indices": a_indices,
        },
        "subset_b": {
            "file": f"local_300b_balanced_seed{seed}.json",
            "count": len(b_indices),
            "distribution": dict(Counter(plans[i]["split"] for i in b_indices)),
            "new_to_original": {str(new_i): orig_i for new_i, orig_i in enumerate(b_indices)},
            "original_indices": b_indices,
        },
    }

    return subset_a, subset_b, index_map


def main():
    parser = argparse.ArgumentParser(
        description="Split 600-plan datasets into two balanced 300-plan halves"
    )
    parser.add_argument(
        "--dataset-dir", default="datasets/",
        help="Directory containing local_600_balanced_seed*.json files",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 0, 1],
        help="Which seeds to split (default: 42 0 1)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would be created without writing files",
    )
    args = parser.parse_args()

    ds_dir = Path(args.dataset_dir)

    for seed in args.seeds:
        src_path = ds_dir / f"local_600_balanced_seed{seed}.json"
        if not src_path.exists():
            print(f"SKIP: {src_path} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Splitting seed {seed}: {src_path}")
        print(f"{'='*60}")

        data = load_dataset(src_path)
        subset_a, subset_b, index_map = split_600_to_300s(data, seed)

        # Print summary
        for label, subset in [("A", subset_a), ("B", subset_b)]:
            dist = Counter(p["split"] for p in subset["plans"])
            print(f"  Subset {label}: {dict(dist)} = {len(subset['plans'])} plans")

        # Verify non-overlapping
        a_orig = set(index_map["subset_a"]["original_indices"])
        b_orig = set(index_map["subset_b"]["original_indices"])
        overlap = a_orig & b_orig
        assert len(overlap) == 0, f"OVERLAP DETECTED: {len(overlap)} plans"
        assert len(a_orig | b_orig) == 600, "Subsets don't cover all 600 plans"
        print(f"  Overlap check: PASS (0 overlap, {len(a_orig | b_orig)} total coverage)")

        if args.dry_run:
            print("  (dry run — no files written)")
            continue

        # Write files
        out_a = ds_dir / f"local_300a_balanced_seed{seed}.json"
        out_b = ds_dir / f"local_300b_balanced_seed{seed}.json"
        out_map = ds_dir / f"index_map_seed{seed}.json"

        with open(out_a, "w", encoding="utf-8") as f:
            json.dump(subset_a, f, indent=2)
        print(f"  Wrote: {out_a}")

        with open(out_b, "w", encoding="utf-8") as f:
            json.dump(subset_b, f, indent=2)
        print(f"  Wrote: {out_b}")

        with open(out_map, "w", encoding="utf-8") as f:
            json.dump(index_map, f, indent=2)
        print(f"  Wrote: {out_map}")

    print(f"\nDone.")


if __name__ == "__main__":
    main()
