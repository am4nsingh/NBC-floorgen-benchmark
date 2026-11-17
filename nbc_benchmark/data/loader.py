"""
ResPlan dataset loader.

Loads the ResPlan.pkl file and converts raw Shapely geometries
into structured JSON descriptions suitable for LLM consumption.
"""

import pickle
import random
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from shapely.geometry import (
    Polygon, MultiPolygon, LineString, MultiLineString,
    Point, GeometryCollection,
)
from shapely.ops import unary_union


# ── Helpers ──────────────────────────────────────────────────────────

def _safe_geom_list(geom: Any) -> list:
    """Extract individual geometries from single/multi/collection objects."""
    if geom is None:
        return []
    if isinstance(geom, (Polygon, LineString, Point)):
        return [] if geom.is_empty else [geom]
    if isinstance(geom, (MultiPolygon, MultiLineString, GeometryCollection)):
        return [g for g in geom.geoms if g is not None and not g.is_empty]
    return []


def _polygon_dims(poly: Polygon) -> Dict[str, float]:
    """Compute area, bounding-box width/height, and min dimension of a polygon."""
    if poly.is_empty:
        return {"area_sqm": 0.0, "width_m": 0.0, "height_m": 0.0, "min_dim_m": 0.0}
    x0, y0, x1, y1 = poly.bounds
    w = abs(x1 - x0)
    h = abs(y1 - y0)
    return {
        "area_sqm": round(poly.area, 2),
        "width_m": round(w, 2),
        "height_m": round(h, 2),
        "min_dim_m": round(min(w, h), 2),
    }


def _line_length(geom: Any) -> float:
    """Total length of a LineString / MultiLineString."""
    parts = _safe_geom_list(geom)
    return sum(g.length for g in parts if isinstance(g, LineString))


def _total_area(geom: Any) -> float:
    """Total area of Polygon(s)."""
    parts = _safe_geom_list(geom)
    return sum(g.area for g in parts if isinstance(g, Polygon))


# ── Room extraction ──────────────────────────────────────────────────

ROOM_CATEGORIES = [
    "living", "bedroom", "bathroom", "kitchen",
    "balcony", "veranda", "storage", "stair",
]

OPENING_CATEGORIES = ["door", "window", "front_door"]


def _extract_rooms(plan: dict) -> List[Dict[str, Any]]:
    """Return a list of room dicts with type, area, width, height."""
    rooms = []
    for cat in ROOM_CATEGORIES:
        geom = plan.get(cat)
        parts = _safe_geom_list(geom)
        for idx, part in enumerate(parts):
            if isinstance(part, Polygon) and not part.is_empty:
                dims = _polygon_dims(part)
                rooms.append({
                    "room_type": cat,
                    "room_index": idx,
                    **dims,
                })
    return rooms


def _extract_openings(plan: dict) -> List[Dict[str, Any]]:
    """Return a list of door/window entries with length and which rooms they touch."""
    openings = []
    for cat in OPENING_CATEGORIES:
        geom = plan.get(cat)
        parts = _safe_geom_list(geom)
        for idx, part in enumerate(parts):
            entry: Dict[str, Any] = {
                "type": cat,
                "index": idx,
            }
            if isinstance(part, Polygon):
                entry["area_sqm"] = round(part.area, 2)
                entry["width_m"] = round(abs(part.bounds[2] - part.bounds[0]), 2)
            elif isinstance(part, LineString):
                entry["length_m"] = round(part.length, 2)
            openings.append(entry)
    return openings


# Buffer (in metres) used to attach a window polygon to a room. Set to
# the typical wall half-thickness so a window embedded in a wall is
# captured by exactly the room it serves. The previous value was 1.0 m,
# which routinely picked up windows on the OPPOSITE side of a shared
# wall and double-counted them across rooms — inflating ventilation
# ratios system-wide.
#
# 0.30 m corresponds to half a 600 mm-thick brick wall (a deliberately
# generous upper bound). Empirically this eliminates the cross-room
# double counting on ResPlan-derived plans without losing windows that
# legitimately serve only one room.
_WINDOW_ATTACH_BUFFER_M = 0.30


def _compute_ventilation_ratios(plan: dict, rooms: List[dict]) -> List[Dict[str, Any]]:
    """
    For each habitable room (living/bedroom/kitchen) compute the
    aggregate area of window openings that fall on its boundary, then
    return ratio = window_area / room_floor_area.

    Window-to-room association: we buffer the room polygon by
    _WINDOW_ATTACH_BUFFER_M (≈ half a wall thickness) and intersect
    with each window. Windows that lie further away than that — i.e.
    on the other side of an interior wall serving a different room —
    are excluded. This is an approximation: real plans should carry
    explicit window→room associations. ResPlan does not, so this is
    the best we can do without re-tagging the source dataset.
    """
    window_geom = plan.get("window")
    window_parts = _safe_geom_list(window_geom)
    ratios = []

    habitable = ["living", "bedroom", "kitchen"]
    for room in rooms:
        if room["room_type"] not in habitable:
            continue
        if room["area_sqm"] < 0.01:
            continue

        # Rebuild room polygon from plan to do intersection
        room_polys = _safe_geom_list(plan.get(room["room_type"]))
        if room["room_index"] >= len(room_polys):
            continue
        room_poly = room_polys[room["room_index"]]
        attach_zone = room_poly.buffer(_WINDOW_ATTACH_BUFFER_M)

        window_opening_area = 0.0
        for wp in window_parts:
            try:
                inter = attach_zone.intersection(wp)
                if isinstance(inter, (Polygon, MultiPolygon)):
                    window_opening_area += inter.area
                elif isinstance(inter, LineString):
                    # Approximate window opening as length * assumed thickness
                    window_opening_area += inter.length * 0.6  # ~0.6 m window depth
            except Exception:
                continue

        ratio = window_opening_area / room["area_sqm"] if room["area_sqm"] > 0 else 0.0
        ratios.append({
            "room_type": room["room_type"],
            "room_index": room["room_index"],
            "room_area_sqm": room["area_sqm"],
            "window_opening_area_sqm": round(window_opening_area, 3),
            "ventilation_ratio": round(ratio, 4),
        })
    return ratios


def _compute_egress_info(plan: dict) -> Dict[str, Any]:
    """Extract door widths and front-door info relevant to fire egress."""
    door_parts = _safe_geom_list(plan.get("door"))
    front_door_parts = _safe_geom_list(plan.get("front_door"))
    stair_parts = _safe_geom_list(plan.get("stair"))

    door_widths = []
    for part in door_parts:
        if isinstance(part, Polygon):
            x0, y0, x1, y1 = part.bounds
            w = min(abs(x1 - x0), abs(y1 - y0))
            door_widths.append(round(w, 2))
        elif isinstance(part, LineString):
            door_widths.append(round(part.length, 2))

    front_door_widths = []
    for part in front_door_parts:
        if isinstance(part, Polygon):
            x0, y0, x1, y1 = part.bounds
            w = min(abs(x1 - x0), abs(y1 - y0))
            front_door_widths.append(round(w, 2))
        elif isinstance(part, LineString):
            front_door_widths.append(round(part.length, 2))

    stair_info = []
    for idx, part in enumerate(stair_parts):
        if isinstance(part, Polygon):
            dims = _polygon_dims(part)
            stair_info.append({"index": idx, **dims})

    return {
        "door_count": len(door_widths),
        "door_widths_m": door_widths,
        "front_door_count": len(front_door_widths),
        "front_door_widths_m": front_door_widths,
        "staircase_count": len(stair_info),
        "staircases": stair_info,
    }


def _compute_coverage_far(plan: dict) -> Dict[str, Any]:
    """Compute ground coverage and a proxy FAR from plan geometry."""
    inner = plan.get("inner")  # building footprint polygon
    land = plan.get("land")    # plot boundary polygon

    inner_area = _total_area(inner)
    land_area = _total_area(land)

    coverage = inner_area / land_area if land_area > 0 else None
    # Single-floor FAR proxy (dataset doesn't encode # of floors)
    far = inner_area / land_area if land_area > 0 else None

    return {
        "building_footprint_sqm": round(inner_area, 2),
        "plot_area_sqm": round(land_area, 2),
        "ground_coverage_ratio": round(coverage, 4) if coverage is not None else None,
        "far_proxy_single_floor": round(far, 4) if far is not None else None,
    }


# ── Main extraction ──────────────────────────────────────────────────

def plan_to_structured(plan: dict) -> Dict[str, Any]:
    """
    Convert a single ResPlan plan dict (with Shapely geometries)
    into a structured JSON-serialisable description for LLM input.
    """
    # Normalise keys
    if "balacony" in plan and "balcony" not in plan:
        plan["balcony"] = plan.pop("balacony")

    rooms = _extract_rooms(plan)
    openings = _extract_openings(plan)
    ventilation = _compute_ventilation_ratios(plan, rooms)
    egress = _compute_egress_info(plan)
    coverage_far = _compute_coverage_far(plan)

    total_carpet_area = sum(r["area_sqm"] for r in rooms)

    return {
        "plan_id": plan.get("id"),
        "unit_type": plan.get("unitType", "Unknown"),
        "reported_area_sqm": round(plan.get("area", 0.0), 2),
        "net_area_sqm": round(plan.get("net_area", 0.0), 2),
        "wall_depth_m": round(plan.get("wall_depth", 0.0), 2),
        "total_carpet_area_sqm": round(total_carpet_area, 2),
        "rooms": rooms,
        "openings": openings,
        "ventilation": ventilation,
        "egress": egress,
        "coverage_and_far": coverage_far,
        "room_summary": {
            "bedroom_count": sum(1 for r in rooms if r["room_type"] == "bedroom"),
            "bathroom_count": sum(1 for r in rooms if r["room_type"] == "bathroom"),
            "kitchen_count": sum(1 for r in rooms if r["room_type"] == "kitchen"),
            "living_count": sum(1 for r in rooms if r["room_type"] == "living"),
            "balcony_count": sum(1 for r in rooms if r["room_type"] == "balcony"),
        },
    }


# ── Dataset loading ──────────────────────────────────────────────────

def load_resplan(pkl_path: str) -> list:
    """Load the full ResPlan dataset from a pickle file."""
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def sample_plans(
    dataset: list,
    n: int = 100,
    seed: int = 42,
    unit_types: Optional[List[str]] = None,
) -> list:
    """
    Sample n plans from the dataset, optionally filtering by unit type.
    Returns raw plan dicts (still contain Shapely geometries).
    """
    if unit_types:
        dataset = [p for p in dataset if p.get("unitType") in unit_types]
    rng = random.Random(seed)
    n = min(n, len(dataset))
    return rng.sample(dataset, n)


def prepare_benchmark_data(
    pkl_path: str,
    n: int = 100,
    seed: int = 42,
    unit_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    End-to-end: load ResPlan → sample → convert to structured JSON.
    Returns a list of JSON-serialisable plan descriptions.
    """
    dataset = load_resplan(pkl_path)
    sampled = sample_plans(dataset, n=n, seed=seed, unit_types=unit_types)
    return [plan_to_structured(p) for p in sampled]
