"""
Generation specs — the *inputs* to a floor plan generation call.

A Spec defines what the LLM is asked to produce:
  - plot dimensions (width × depth, metres)
  - unit type (1BHK, 2BHK, 3BHK, studio)
  - required rooms (list of room types with counts)

A small deterministic Spec set is defined for reproducibility so every run
uses the same inputs unless overridden.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────
# Unit-type → room requirements
# ─────────────────────────────────────────────────────────────────────

# Standard Indian residential unit types and their room composition.
# All counts are *minimums* — plans may add stairs/balconies/storage.
UNIT_TYPES: Dict[str, Dict[str, int]] = {
    "studio": {
        "living": 1, "kitchen": 1, "bathroom": 1,
    },
    "1BHK": {
        "living": 1, "bedroom": 1, "kitchen": 1, "bathroom": 1,
    },
    "2BHK": {
        "living": 1, "bedroom": 2, "kitchen": 1, "bathroom": 2,
    },
    "3BHK": {
        "living": 1, "bedroom": 3, "kitchen": 1, "bathroom": 2,
    },
}

# Realistic plot size ranges (metres) for Indian residential
# single-family plots. (width × depth)
PLOT_PRESETS: List[tuple] = [
    (6.0, 9.0),   # ~54 m² (600 sq ft — small urban)
    (7.5, 10.0),  # ~75 m²
    (9.0, 12.0),  # ~108 m²
    (10.0, 15.0), # ~150 m²
    (12.0, 15.0), # ~180 m²
    (12.0, 18.0), # ~216 m²
    (15.0, 20.0), # ~300 m²  (standard DDA plot)
]


# ─────────────────────────────────────────────────────────────────────
# Spec dataclass
# ─────────────────────────────────────────────────────────────────────

@dataclass
class Spec:
    """A single generation request."""
    spec_id: str
    plot_width_m: float
    plot_depth_m: float
    unit_type: str
    room_requirements: Dict[str, int]
    notes: str = ""

    @property
    def plot_area_sqm(self) -> float:
        return round(self.plot_width_m * self.plot_depth_m, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["plot_area_sqm"] = self.plot_area_sqm
        return d

    def room_requirements_str(self) -> str:
        """Human-readable room list for prompts: '1 living, 2 bedrooms, ...'"""
        parts = []
        for rtype, count in self.room_requirements.items():
            label = rtype if count == 1 else f"{rtype}s"
            parts.append(f"{count} {label}")
        return ", ".join(parts)


# ─────────────────────────────────────────────────────────────────────
# Spec-set construction
# ─────────────────────────────────────────────────────────────────────

def build_spec_set(
    n: int = 40,
    unit_types: Optional[List[str]] = None,
    seed: int = 42,
) -> List[Spec]:
    """
    Build a reproducible spec set.

    Samples uniformly across unit types and plot sizes so the spec set
    is balanced. Identical inputs → identical outputs (seeded RNG).
    """
    if unit_types is None:
        unit_types = ["1BHK", "2BHK", "3BHK"]  # studios are a small edge case

    rng = random.Random(seed)
    specs: List[Spec] = []
    for i in range(n):
        ut = unit_types[i % len(unit_types)]
        plot_w, plot_d = rng.choice(PLOT_PRESETS)
        specs.append(Spec(
            spec_id=f"spec_{i:03d}_{ut}",
            plot_width_m=plot_w,
            plot_depth_m=plot_d,
            unit_type=ut,
            room_requirements=dict(UNIT_TYPES[ut]),
        ))
    return specs


# A small default spec set (10 specs) for quick smoke-tests.
DEFAULT_SPEC_SET: List[Spec] = build_spec_set(n=10, seed=42)
