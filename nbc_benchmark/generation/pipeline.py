"""
Generation pipeline — orchestrates batch generation across
(specs × models × prompt styles), with or without iterative correction.

Outputs mirror the existing benchmark layout:
    results/<run_tag>/
        generation_results.json    — full per-spec, per-model records
        generation_metrics.csv     — aggregate table (one row per model)
        generation_report.txt      — human-readable summary
        iterative_rounds.json      — round-by-round detail (iterative only)
"""

from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from nbc_benchmark.config import LLM_CONFIGS, RESULTS_DIR
from nbc_benchmark.llm_clients.base import create_client
from nbc_benchmark.generation.generator import FloorPlanGenerator
from nbc_benchmark.generation.feedback import iterative_generate
from nbc_benchmark.generation.specs import Spec, build_spec_set
from nbc_benchmark.generation.validator import validate_generated_plan
from nbc_benchmark.generation.preflight import (
    effective_concurrency,
    run_preflight_if_needed,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Config for a generation run
# ─────────────────────────────────────────────────────────────────────

@dataclass
class GenerationRunConfig:
    run_tag: str = "gen_run_001"
    llm_names: List[str] = field(default_factory=lambda: ["gpt4o"])
    style: str = "zero_shot"                # zero_shot | rule_grounded | few_shot |
                                            # chain_of_thought | code_gen | rooms_only
    sample_size: int = 10                   # number of specs
    seed: int = 42
    iterative: bool = False
    max_rounds: int = 5
    concurrency: int = 4                    # parallel LLM calls per model
    categories: Optional[List[str]] = None  # NBC categories; None = all

    # ─── experiment knobs added for publishable-paper sweep ───────────
    two_stage: bool = False                 # rooms-only LLM + deterministic fill
    best_of_n: int = 1                      # generate N plans per spec, keep best
    derive_fields: bool = False             # add raw vs. derived-compliance column
    preflight: bool = True                  # run Ollama reachability + warmup checks


# ─────────────────────────────────────────────────────────────────────
# Main entry
# ─────────────────────────────────────────────────────────────────────

def run_generation(config: GenerationRunConfig) -> Dict[str, Any]:
    """
    Run batch generation according to `config`.

    Writes outputs to RESULTS_DIR / config.run_tag / ... and also returns
    the aggregated results structure for in-process consumption.
    """
    run_dir = Path(RESULTS_DIR) / config.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    specs = build_spec_set(n=config.sample_size, seed=config.seed)
    logger.info("Built %d specs (seed=%d)", len(specs), config.seed)

    all_results: Dict[str, Dict[str, Any]] = {}
    for llm_name in config.llm_names:
        logger.info("=" * 60)
        logger.info("Generating with model: %s  (style=%s, iterative=%s)",
                    llm_name, config.style, config.iterative)
        logger.info("=" * 60)
        try:
            cfg = LLM_CONFIGS[llm_name]
        except KeyError:
            logger.error("Unknown LLM name: %s (available: %s)",
                         llm_name, list(LLM_CONFIGS))
            continue

        # Preflight (Ollama only): ping server, confirm model, warm up.
        preflight_diag = run_preflight_if_needed(cfg, enabled=config.preflight)

        # Reduce concurrency automatically for local models.
        local_concurrency = effective_concurrency(cfg, config.concurrency)
        effective_cfg = config
        if local_concurrency != config.concurrency:
            # Shallow clone so we don't mutate caller's config.
            from dataclasses import replace as _replace
            effective_cfg = _replace(config, concurrency=local_concurrency)

        try:
            client = create_client(cfg)
        except Exception as e:
            logger.error("Failed to init client for %s: %s", llm_name, e)
            all_results[llm_name] = {
                "error": str(e), "records": [],
                "preflight": preflight_diag,
            }
            continue

        generator = FloorPlanGenerator(
            client, style=effective_cfg.style, two_stage=effective_cfg.two_stage,
        )

        if effective_cfg.iterative:
            records = _run_iterative_for_model(generator, specs, effective_cfg)
        else:
            records = _run_single_shot_for_model(generator, specs, effective_cfg)

        all_results[llm_name] = {
            "model": cfg.model,
            "provider": cfg.provider,
            "records": records,
            "aggregate": _aggregate_records(records, iterative=effective_cfg.iterative),
            "preflight": preflight_diag,
            "effective_concurrency": local_concurrency,
        }

    # ── Write outputs ─────────────────────────────────────────────
    _save_json(run_dir / "generation_results.json", {
        "run_tag": config.run_tag,
        "style": config.style,
        "iterative": config.iterative,
        "max_rounds": config.max_rounds if config.iterative else None,
        "sample_size": config.sample_size,
        "seed": config.seed,
        "llm_names": config.llm_names,
        "specs": [s.to_dict() for s in specs],
        "results": all_results,
    })

    _write_metrics_csv(run_dir / "generation_metrics.csv", all_results,
                       iterative=config.iterative)
    _write_text_report(run_dir / "generation_report.txt", all_results, config)

    if config.iterative:
        _save_json(run_dir / "iterative_rounds.json", {
            llm: {
                "rounds_summary": _iterative_rounds_summary(data["records"]),
            }
            for llm, data in all_results.items()
        })

    logger.info("Results written to: %s", run_dir)
    return {"run_dir": str(run_dir), "results": all_results, "specs": specs}


# ─────────────────────────────────────────────────────────────────────
# Per-model execution
# ─────────────────────────────────────────────────────────────────────

def _run_single_shot_for_model(
    generator: FloorPlanGenerator,
    specs: List[Spec],
    config: GenerationRunConfig,
) -> List[Dict[str, Any]]:
    """One LLM call per spec (or N, when best_of_n > 1)."""
    n_samples = max(1, int(config.best_of_n))

    def _gen_and_validate(spec: Spec) -> Dict[str, Any]:
        gen = generator.generate(spec)
        val = validate_generated_plan(
            gen.get("parsed"),
            categories=config.categories,
            derive_fields_flag=config.derive_fields,
        )
        return {
            "parsed": gen.get("parsed"),
            "parse_error": gen.get("parse_error"),
            "llm_error": gen.get("llm_error"),
            "schema": val.get("schema"),
            "summary": val.get("summary"),
            "checks": val.get("checks"),
            "derived_summary": val.get("derived_summary"),
            "derived_checks": val.get("derived_checks"),
            "derived_fields": val.get("derived_fields"),
            "arithmetic_diff": val.get("arithmetic_diff"),
            "raw": gen.get("raw", ""),
            "stage2_filled": gen.get("stage2_filled"),
        }

    def _one(spec: Spec) -> Dict[str, Any]:
        if n_samples == 1:
            best = _gen_and_validate(spec)
            return {
                "spec_id": spec.spec_id,
                "spec": spec.to_dict(),
                "n_candidates": 1,
                **best,
            }

        # Best-of-N: generate N candidates, pick the one with the highest
        # compliance rate (tie-break: fewer failed checks, then parse
        # success, then arbitrary).
        candidates = [_gen_and_validate(spec) for _ in range(n_samples)]

        def _score(c: Dict[str, Any]) -> tuple:
            s = c.get("summary") or {}
            cr = s.get("compliance_rate")
            failed = s.get("failed")
            parsed_ok = 1 if c.get("parsed") is not None else 0
            # Sort descending: higher compliance > fewer failures > parsed
            return (
                cr if cr is not None else -1.0,
                -(failed if failed is not None else 1_000_000),
                parsed_ok,
            )

        best_idx = max(range(n_samples), key=lambda i: _score(candidates[i]))
        best = candidates[best_idx]
        # Lean per-candidate record for diagnostics (no raw text, no checks).
        candidate_summary = [
            {
                "idx": i,
                "parsed_ok": c.get("parsed") is not None,
                "compliance_rate": (c.get("summary") or {}).get("compliance_rate"),
                "failed": (c.get("summary") or {}).get("failed"),
            }
            for i, c in enumerate(candidates)
        ]
        return {
            "spec_id": spec.spec_id,
            "spec": spec.to_dict(),
            "n_candidates": n_samples,
            "best_candidate_idx": best_idx,
            "candidates": candidate_summary,
            **best,
        }

    return _parallel_map(_one, specs, concurrency=config.concurrency)


def _run_iterative_for_model(
    generator: FloorPlanGenerator,
    specs: List[Spec],
    config: GenerationRunConfig,
) -> List[Dict[str, Any]]:
    """Verifier-in-the-loop: up to max_rounds correction calls per spec."""
    def _one(spec: Spec) -> Dict[str, Any]:
        result = iterative_generate(
            generator, spec,
            max_rounds=config.max_rounds,
            categories=config.categories,
        )
        result["spec"] = spec.to_dict()
        return result

    return _parallel_map(_one, specs, concurrency=config.concurrency)


def _parallel_map(fn, items, concurrency: int = 4) -> list:
    """Run fn(item) concurrently. Preserves input ordering."""
    if concurrency <= 1 or len(items) <= 1:
        return [fn(x) for x in items]

    results: Dict[int, Any] = {}
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(fn, item): i for i, item in enumerate(items)}
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                logger.error("Worker failed on item %d: %s", i, e)
                results[i] = {"error": str(e)}
    return [results[i] for i in range(len(items))]


# ─────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────

def _aggregate_records(records: List[dict], iterative: bool) -> Dict[str, Any]:
    """Compute aggregate metrics for one model's records."""
    n = len(records)
    if n == 0:
        return {}

    def _llm_err(r): return bool(r.get("llm_error") or r.get("error"))
    def _parsed(r):
        if iterative:
            return r.get("rounds") and r["rounds"][0].get("parsed") is not None
        return r.get("parsed") is not None
    def _summary(r):
        if iterative:
            return r.get("final_summary")
        return r.get("summary")

    llm_errors = sum(1 for r in records if _llm_err(r))
    parse_ok = sum(1 for r in records if _parsed(r))
    schema_ok = sum(
        1 for r in records
        if (r.get("rounds")[0].get("schema", {}).get("valid") if iterative and r.get("rounds")
            else (r.get("schema") or {}).get("valid", False))
    )

    compliance_rates = []
    fully_compliant = 0
    derived_rates: List[float] = []
    derived_fully_compliant = 0
    arithmetic_lifts: List[float] = []
    for r in records:
        s = _summary(r)
        if s is not None:
            cr = s.get("compliance_rate")
            if cr is not None:
                compliance_rates.append(cr)
            if s.get("failed") == 0:
                fully_compliant += 1
        ds = r.get("derived_summary") if not iterative else None
        if ds is not None:
            dcr = ds.get("compliance_rate")
            if dcr is not None:
                derived_rates.append(dcr)
            if ds.get("failed") == 0:
                derived_fully_compliant += 1
        diff = r.get("arithmetic_diff") if not iterative else None
        if isinstance(diff, dict):
            lift = diff.get("arithmetic_lift")
            if isinstance(lift, (int, float)):
                arithmetic_lifts.append(float(lift))

    avg_compliance = (
        round(sum(compliance_rates) / len(compliance_rates), 4)
        if compliance_rates else None
    )
    avg_derived_compliance = (
        round(sum(derived_rates) / len(derived_rates), 4)
        if derived_rates else None
    )
    avg_arithmetic_lift = (
        round(sum(arithmetic_lifts) / len(arithmetic_lifts), 4)
        if arithmetic_lifts else None
    )

    # Per-category compliance, averaged across records
    per_cat_totals: Dict[str, List[float]] = {}
    for r in records:
        s = _summary(r)
        if not s:
            continue
        for cat, counts in (s.get("by_category") or {}).items():
            tot = counts.get("total", 0)
            if tot > 0:
                per_cat_totals.setdefault(cat, []).append(counts["passed"] / tot)

    per_category = {
        cat: round(sum(xs) / len(xs), 4) for cat, xs in per_cat_totals.items()
    }

    agg = {
        "n_specs": n,
        "llm_errors": llm_errors,
        "parse_success_rate": round(parse_ok / n, 4),
        "schema_valid_rate": round(schema_ok / n, 4),
        "avg_compliance_rate": avg_compliance,
        "fully_compliant_count": fully_compliant,
        "fully_compliant_rate": round(fully_compliant / n, 4),
        "per_category_compliance": per_category,
    }

    # Derived-field (arithmetic-corrected) companion metrics.
    if avg_derived_compliance is not None:
        agg["avg_derived_compliance_rate"] = avg_derived_compliance
        agg["derived_fully_compliant_count"] = derived_fully_compliant
        agg["derived_fully_compliant_rate"] = round(derived_fully_compliant / n, 4)
    if avg_arithmetic_lift is not None:
        agg["avg_arithmetic_lift"] = avg_arithmetic_lift

    if iterative:
        rounds_needed = [r.get("final_round") for r in records if r.get("final_round") is not None]
        converged = sum(1 for r in records if r.get("converged"))
        agg.update({
            "converged_count": converged,
            "converged_rate": round(converged / n, 4),
            "avg_rounds_used": round(sum(rounds_needed) / n, 2) if rounds_needed else None,
        })
        agg["per_round"] = _per_round_summary(records)

    return agg


def _per_round_summary(records: List[dict]) -> List[Dict[str, Any]]:
    """For iterative mode: compliance stats broken out by round index."""
    by_round: Dict[int, List[float]] = {}
    fix_rates: Dict[int, List[float]] = {}
    reg_rates: Dict[int, List[float]] = {}
    for r in records:
        for rd in r.get("rounds", []):
            idx = rd["round"]
            s = rd.get("summary") or {}
            cr = s.get("compliance_rate")
            if cr is not None:
                by_round.setdefault(idx, []).append(cr)
            dlt = rd.get("delta") or {}
            if dlt.get("fix_rate") is not None:
                fix_rates.setdefault(idx, []).append(dlt["fix_rate"])
            if dlt.get("regression_rate") is not None:
                reg_rates.setdefault(idx, []).append(dlt["regression_rate"])

    out = []
    for idx in sorted(by_round.keys()):
        vals = by_round[idx]
        out.append({
            "round": idx,
            "avg_compliance_rate": round(sum(vals) / len(vals), 4),
            "avg_fix_rate": (round(sum(fix_rates[idx]) / len(fix_rates[idx]), 4)
                             if fix_rates.get(idx) else None),
            "avg_regression_rate": (round(sum(reg_rates[idx]) / len(reg_rates[idx]), 4)
                                    if reg_rates.get(idx) else None),
            "n": len(vals),
        })
    return out


def _iterative_rounds_summary(records: List[dict]) -> List[Dict[str, Any]]:
    """Trim the detailed rounds for the iterative_rounds.json export."""
    summary = []
    for r in records:
        summary.append({
            "spec_id": r.get("spec_id"),
            "converged": r.get("converged"),
            "final_round": r.get("final_round"),
            "rounds": [
                {
                    "round": rd["round"],
                    "compliance_rate": (rd.get("summary") or {}).get("compliance_rate"),
                    "failed": (rd.get("summary") or {}).get("failed"),
                    "delta": rd.get("delta"),
                }
                for rd in r.get("rounds", [])
            ],
        })
    return summary


# ─────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────

def _save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def _write_metrics_csv(path: Path, all_results: Dict[str, Any], iterative: bool) -> None:
    import csv

    # Detect whether any model reported derived-field metrics; if so, add
    # the dual columns to the output.
    has_derived = any(
        "avg_derived_compliance_rate" in (data.get("aggregate") or {})
        for data in all_results.values()
    )

    headers = [
        "model", "n_specs", "parse_success_rate", "schema_valid_rate",
        "avg_compliance_rate", "fully_compliant_rate", "llm_errors",
    ]
    if has_derived:
        headers += [
            "avg_derived_compliance_rate",
            "derived_fully_compliant_rate",
            "avg_arithmetic_lift",
        ]
    if iterative:
        headers += ["converged_rate", "avg_rounds_used"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for llm_name, data in all_results.items():
            agg = data.get("aggregate", {})
            row = [
                llm_name,
                agg.get("n_specs"),
                agg.get("parse_success_rate"),
                agg.get("schema_valid_rate"),
                agg.get("avg_compliance_rate"),
                agg.get("fully_compliant_rate"),
                agg.get("llm_errors"),
            ]
            if has_derived:
                row += [
                    agg.get("avg_derived_compliance_rate"),
                    agg.get("derived_fully_compliant_rate"),
                    agg.get("avg_arithmetic_lift"),
                ]
            if iterative:
                row += [agg.get("converged_rate"), agg.get("avg_rounds_used")]
            writer.writerow(row)


def _write_text_report(path: Path, all_results: Dict[str, Any], config: GenerationRunConfig) -> None:
    lines = []
    bar = "=" * 78
    lines.append(bar)
    lines.append("NBC FLOOR PLAN GENERATION REPORT")
    lines.append(bar)
    lines.append(f"Run tag       : {config.run_tag}")
    lines.append(f"Style         : {config.style}")
    lines.append(f"Iterative     : {config.iterative}  (max_rounds={config.max_rounds})"
                 if config.iterative else f"Iterative     : False")
    lines.append(f"Two-stage     : {config.two_stage}")
    lines.append(f"Best-of-N     : {config.best_of_n}")
    lines.append(f"Derive fields : {config.derive_fields}")
    lines.append(f"Sample size   : {config.sample_size}  (seed={config.seed})")
    lines.append(f"LLMs          : {', '.join(config.llm_names)}")
    lines.append("")

    # Dual-column output when any model has derived metrics.
    has_derived = any(
        "avg_derived_compliance_rate" in (data.get("aggregate") or {})
        for data in all_results.values()
    )

    # Aggregate table
    if has_derived:
        header = (f"{'Model':<14}{'Parse':>9}{'Schema':>9}"
                  f"{'Compl(raw)':>12}{'Compl(der)':>12}"
                  f"{'Fully(raw)':>12}{'Fully(der)':>12}"
                  f"{'ArithLift':>11}{'LLMerr':>9}")
    else:
        header = (f"{'Model':<14}{'Parse':>10}{'Schema':>10}"
                  f"{'Compliance':>14}{'Fully':>10}{'LLMerr':>10}")
    if config.iterative:
        header += f"{'Converged':>12}{'Rounds':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for llm_name, data in all_results.items():
        agg = data.get("aggregate", {})
        def _pct(x): return f"{100*x:.2f}%" if isinstance(x, (int, float)) else "—"
        def _signed(x):
            if not isinstance(x, (int, float)):
                return "—"
            return f"{'+' if x >= 0 else ''}{100*x:.2f}pp"
        if has_derived:
            row = (f"{llm_name:<14}"
                   f"{_pct(agg.get('parse_success_rate')):>9}"
                   f"{_pct(agg.get('schema_valid_rate')):>9}"
                   f"{_pct(agg.get('avg_compliance_rate')):>12}"
                   f"{_pct(agg.get('avg_derived_compliance_rate')):>12}"
                   f"{_pct(agg.get('fully_compliant_rate')):>12}"
                   f"{_pct(agg.get('derived_fully_compliant_rate')):>12}"
                   f"{_signed(agg.get('avg_arithmetic_lift')):>11}"
                   f"{str(agg.get('llm_errors', 0)):>9}")
        else:
            row = (f"{llm_name:<14}"
                   f"{_pct(agg.get('parse_success_rate')):>10}"
                   f"{_pct(agg.get('schema_valid_rate')):>10}"
                   f"{_pct(agg.get('avg_compliance_rate')):>14}"
                   f"{_pct(agg.get('fully_compliant_rate')):>10}"
                   f"{str(agg.get('llm_errors', 0)):>10}")
        if config.iterative:
            row += (f"{_pct(agg.get('converged_rate')):>12}"
                    f"{str(agg.get('avg_rounds_used', '—')):>10}")
        lines.append(row)
    lines.append("")

    if has_derived:
        lines.append(
            "Note: 'der' columns recompute ratios (ventilation, ground "
            "coverage, FAR) from their components before scoring. The "
            "ArithLift column is how many percentage points were gained "
            "purely by fixing the LLM's arithmetic."
        )
        lines.append("")

    # Per-category breakdown
    lines.append("Per-category compliance (averaged across specs)")
    lines.append("-" * 78)
    for llm_name, data in all_results.items():
        agg = data.get("aggregate", {})
        cats = agg.get("per_category_compliance", {})
        if not cats:
            continue
        lines.append(f"  {llm_name}:")
        for cat, rate in cats.items():
            lines.append(f"    {cat:<22}  {100*rate:6.2f}%")
    lines.append("")

    # Iterative learning curve
    if config.iterative:
        lines.append("Iterative learning curve (compliance by round)")
        lines.append("-" * 78)
        for llm_name, data in all_results.items():
            pr = data.get("aggregate", {}).get("per_round", [])
            if not pr:
                continue
            lines.append(f"  {llm_name}:")
            lines.append(f"    {'round':>6}{'compliance':>14}{'fix_rate':>12}{'regression':>14}{'n':>6}")
            for r in pr:
                lines.append(
                    f"    {r['round']:>6}"
                    f"{('%.2f%%' % (100*r['avg_compliance_rate'])):>14}"
                    f"{('%.2f%%' % (100*r['avg_fix_rate'])) if r.get('avg_fix_rate') is not None else '—':>12}"
                    f"{('%.2f%%' % (100*r['avg_regression_rate'])) if r.get('avg_regression_rate') is not None else '—':>14}"
                    f"{r['n']:>6}"
                )
        lines.append("")

    report = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info("Text report: %s", path)
    print("\n" + report)
