"""
Benchmark execution pipeline.

Orchestrates the full flow:
  1. Load & sample plans from ResPlan
  2. (Optional) Mutate plans to inject NBC violations
  3. Convert to structured JSON / generate ground truth
  4. Send prompts to each LLM
  5. Score responses
  6. Save results

Supports two modes:
  - Standard mode: evaluate LLMs on as-is plans
  - Violation-detection mode: mix legal + illegal plans, test if LLMs
    can identify which plans have NBC violations
"""

import hashlib
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from nbc_benchmark.config import (
    BenchmarkConfig, LLM_CONFIGS, RESULTS_DIR, DEFAULT_BENCHMARK,
)
from nbc_benchmark.data.loader import prepare_benchmark_data
from nbc_benchmark.data.mutator import (
    create_mixed_dataset, create_difficulty_sweep,
    create_paper_dataset, get_paper_dataset_stats,
)
from nbc_benchmark.nbc_rules.rules import evaluate_plan, summarise_results
from nbc_benchmark.prompts.templates import (
    SYSTEM_PROMPT,
    build_violation_detection_prompt,
    build_decomposed_violation_prompt, DECOMPOSED_PROMPTS,
    build_fewshot_decomposed_prompt, FEWSHOT_DECOMPOSED_PROMPTS,
    build_intermediate_decomposed_prompt, INTERMEDIATE_PROMPTS,
)
# The "standard mode" prompts (build_prompt / build_combined_prompt) and
# the per-category templates were removed 2026-05-02. The violation-
# detection pipeline only uses the two prompts imported above.
#
# New strategies added for A1/A3 experimental expansions:
#   - "fewshot_decomposed": 4-call with 3-shot examples (1 legal + 2 illegal)
#   - "intermediate": 2-call decomposition (RD+VL, FS+SF)
from nbc_benchmark.llm_clients.base import create_client, BaseLLMClient
from nbc_benchmark.evaluation.scorer import (
    score_plan, aggregate_scores,
    score_violation_detection, aggregate_violation_detection,
)

logger = logging.getLogger(__name__)


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _dataset_fingerprint(mixed_dataset: List[Dict]) -> str:
    """
    Stable SHA-256 fingerprint of a mixed_dataset.

    Captures plan identity, label, mutation content, and ORDER. Two runs
    that produce the same plan sequence (same subsample, same seed, same
    mutations) will produce the same fingerprint; any drift (different
    subsample, regenerated mutations, reshuffled order) will not.

    Used to validate resume checkpoints: a checkpoint is only safe to
    resume against the exact same dataset that produced it.

    Falls back to a hash of the plan dict itself when original_plan_id
    is None (defensive — should not happen with well-formed datasets).
    """
    h = hashlib.sha256()
    for entry in mixed_dataset:
        plan_id = entry.get("original_plan_id")
        if plan_id is None:
            # Fallback: hash plan content so we still get a stable id
            plan_blob = json.dumps(entry.get("plan", {}), sort_keys=True, default=str)
            plan_id = "anon:" + hashlib.sha1(plan_blob.encode("utf-8")).hexdigest()[:12]

        # Sort mutation rule_ids for stability across runs that emit
        # them in arbitrary order (the rules themselves are what matter,
        # not the listing order within a single plan).
        mut_rules = sorted(
            (m.get("rule_id", "") or "") for m in entry.get("mutations_applied", [])
        )

        sig = "|".join([
            str(plan_id),
            "1" if entry.get("is_illegal") else "0",
            str(entry.get("difficulty") or ""),
            str(entry.get("n_violations_injected", 0)),
            ",".join(mut_rules),
        ])
        h.update(sig.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _init_clients(config: BenchmarkConfig) -> Dict[str, BaseLLMClient]:
    """Initialise LLM clients from config."""
    # OpenRouter supports a paste-in-code key in config.py, so the env
    # var being unset does not mean the provider is unusable.
    try:
        from nbc_benchmark.config import OPENROUTER_API_KEY as _OR_PASTED
    except ImportError:
        _OR_PASTED = ""

    clients: Dict[str, BaseLLMClient] = {}
    for name in config.llm_names:
        llm_cfg = LLM_CONFIGS.get(name)
        if llm_cfg is None:
            logger.warning("No config for LLM '%s' — skipping.", name)
            continue

        # Determine whether a key is reachable for this provider
        needs_key = llm_cfg.provider != "ollama"
        has_key = llm_cfg.api_key is not None
        if llm_cfg.provider == "openrouter" and not has_key:
            # Fallback 1: pasted-in-code constant in config.py
            # Fallback 2: generic OPENROUTER_API_KEY env var
            if _OR_PASTED or os.environ.get("OPENROUTER_API_KEY"):
                has_key = True

        if needs_key and not has_key:
            hint = llm_cfg.api_key_env
            if llm_cfg.provider == "openrouter":
                hint += " (or paste key into OPENROUTER_API_KEY in nbc_benchmark/config.py)"
            logger.warning(
                "API key not set for %s (env: %s) — skipping.",
                name, hint,
            )
            continue

        try:
            clients[name] = create_client(llm_cfg)
            logger.info("Initialised client: %s (%s)", name, llm_cfg.model)
        except Exception as e:
            logger.error("Failed to init %s: %s", name, e)

    if not clients:
        raise RuntimeError(
            "No LLM clients available. Set at least one API key "
            "(OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, "
            "OPENROUTER_API_KEY), paste your OpenRouter key into "
            "nbc_benchmark/config.py, or use a local Ollama model "
            "(--llms llama3)."
        )
    return clients


# =====================================================================
# Decomposed violation-detection helper
# =====================================================================

def _evaluate_decomposed(
    client: BaseLLMClient,
    plan: Dict[str, Any],
    categories: List[str],
) -> Dict[str, Any]:
    """
    Run one LLM call per NBC category (with category-specific few-shot)
    and merge the per-category violations_found into a single response
    shaped identically to the all-at-once violation-detection format.

    The merged response has:
      parsed.overall_compliant = AND of per-category overall_compliant
                                 (i.e. false if ANY category reported a
                                 violation)
      parsed.violations_found  = concatenation of per-category lists
      parsed.per_category      = per-category raw responses (debug)

    Parse errors in one category do NOT poison the others — we still
    report whatever categories parsed cleanly and flag parse_success
    only if every category parsed.
    """
    per_cat_responses: Dict[str, Any] = {}
    merged_violations: List[Dict[str, Any]] = []
    any_non_compliant = False
    all_parsed_ok = True
    total_elapsed = 0.0
    raw_chunks: List[str] = []
    first_error: Optional[str] = None

    for cat in categories:
        if cat not in DECOMPOSED_PROMPTS:
            continue
        prompt = build_decomposed_violation_prompt(plan, cat)
        t0 = time.time()
        resp = client.evaluate(SYSTEM_PROMPT, prompt)
        total_elapsed += time.time() - t0

        parsed = resp.get("parsed")
        raw_chunks.append(f"[{cat}]\n{resp.get('raw', '')}")
        per_cat_responses[cat] = resp

        if parsed is None:
            all_parsed_ok = False
            if first_error is None:
                first_error = f"{cat}: {resp.get('error', 'no parsed output')}"
            continue

        cat_violations = parsed.get("violations_found", []) or []
        # Fallback: accept "checks" key with compliant=false entries
        if not cat_violations and "checks" in parsed:
            cat_violations = [
                c for c in parsed["checks"] if not c.get("compliant", True)
            ]
        merged_violations.extend(cat_violations)

        cat_compliant = parsed.get("overall_compliant")
        if cat_compliant is None:
            cat_compliant = len(cat_violations) == 0
        if not cat_compliant:
            any_non_compliant = True

    overall_compliant = not any_non_compliant if all_parsed_ok or merged_violations else None
    # If nothing parsed at all, keep parsed=None so scorer records a parse failure
    if not all_parsed_ok and not merged_violations and not any([
        per_cat_responses[c].get("parsed") for c in per_cat_responses
    ]):
        merged_parsed = None
    else:
        merged_parsed = {
            "overall_compliant": bool(overall_compliant) if overall_compliant is not None else False,
            "violations_found": merged_violations,
            "per_category": {
                c: per_cat_responses[c].get("parsed") for c in per_cat_responses
            },
        }

    return {
        "raw": "\n\n".join(raw_chunks),
        "parsed": merged_parsed,
        "error": first_error,
        "latency_s": round(total_elapsed, 2),
        "decomposed": True,
        "per_category_raw": per_cat_responses,
    }


# =====================================================================
# Few-shot decomposed helper (A3)
# =====================================================================

def _evaluate_fewshot_decomposed(
    client: BaseLLMClient,
    plan: Dict[str, Any],
    categories: List[str],
) -> Dict[str, Any]:
    """
    Same structure as _evaluate_decomposed but uses 3-shot prompts
    (1 legal + 2 illegal examples per category) to improve specificity.
    """
    per_cat_responses: Dict[str, Any] = {}
    merged_violations: List[Dict[str, Any]] = []
    any_non_compliant = False
    all_parsed_ok = True
    total_elapsed = 0.0
    raw_chunks: List[str] = []
    first_error: Optional[str] = None

    for cat in categories:
        if cat not in FEWSHOT_DECOMPOSED_PROMPTS:
            continue
        prompt = build_fewshot_decomposed_prompt(plan, cat)
        t0 = time.time()
        resp = client.evaluate(SYSTEM_PROMPT, prompt)
        total_elapsed += time.time() - t0

        parsed = resp.get("parsed")
        raw_chunks.append(f"[{cat}]\n{resp.get('raw', '')}")
        per_cat_responses[cat] = resp

        if parsed is None:
            all_parsed_ok = False
            if first_error is None:
                first_error = f"{cat}: {resp.get('error', 'no parsed output')}"
            continue

        cat_violations = parsed.get("violations_found", []) or []
        if not cat_violations and "checks" in parsed:
            cat_violations = [
                c for c in parsed["checks"] if not c.get("compliant", True)
            ]
        merged_violations.extend(cat_violations)

        cat_compliant = parsed.get("overall_compliant")
        if cat_compliant is None:
            cat_compliant = len(cat_violations) == 0
        if not cat_compliant:
            any_non_compliant = True

    overall_compliant = not any_non_compliant if all_parsed_ok or merged_violations else None
    if not all_parsed_ok and not merged_violations and not any([
        per_cat_responses[c].get("parsed") for c in per_cat_responses
    ]):
        merged_parsed = None
    else:
        merged_parsed = {
            "overall_compliant": bool(overall_compliant) if overall_compliant is not None else False,
            "violations_found": merged_violations,
            "per_category": {
                c: per_cat_responses[c].get("parsed") for c in per_cat_responses
            },
        }

    return {
        "raw": "\n\n".join(raw_chunks),
        "parsed": merged_parsed,
        "error": first_error,
        "latency_s": round(total_elapsed, 2),
        "decomposed": True,
        "strategy": "fewshot_decomposed",
        "per_category_raw": per_cat_responses,
    }


# =====================================================================
# Intermediate 2-call decomposition helper (A1)
# =====================================================================

def _evaluate_intermediate(
    client: BaseLLMClient,
    plan: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run two LLM calls: one for RD+VL rules, one for FS+SF rules.
    Merge violations identically to _evaluate_decomposed.
    """
    per_group_responses: Dict[str, Any] = {}
    merged_violations: List[Dict[str, Any]] = []
    any_non_compliant = False
    all_parsed_ok = True
    total_elapsed = 0.0
    raw_chunks: List[str] = []
    first_error: Optional[str] = None

    for group in INTERMEDIATE_PROMPTS:
        prompt = build_intermediate_decomposed_prompt(plan, group)
        t0 = time.time()
        resp = client.evaluate(SYSTEM_PROMPT, prompt)
        total_elapsed += time.time() - t0

        parsed = resp.get("parsed")
        raw_chunks.append(f"[{group}]\n{resp.get('raw', '')}")
        per_group_responses[group] = resp

        if parsed is None:
            all_parsed_ok = False
            if first_error is None:
                first_error = f"{group}: {resp.get('error', 'no parsed output')}"
            continue

        grp_violations = parsed.get("violations_found", []) or []
        if not grp_violations and "checks" in parsed:
            grp_violations = [
                c for c in parsed["checks"] if not c.get("compliant", True)
            ]
        merged_violations.extend(grp_violations)

        grp_compliant = parsed.get("overall_compliant")
        if grp_compliant is None:
            grp_compliant = len(grp_violations) == 0
        if not grp_compliant:
            any_non_compliant = True

    overall_compliant = not any_non_compliant if all_parsed_ok or merged_violations else None
    if not all_parsed_ok and not merged_violations and not any([
        per_group_responses[g].get("parsed") for g in per_group_responses
    ]):
        merged_parsed = None
    else:
        merged_parsed = {
            "overall_compliant": bool(overall_compliant) if overall_compliant is not None else False,
            "violations_found": merged_violations,
            "per_group": {
                g: per_group_responses[g].get("parsed") for g in per_group_responses
            },
        }

    return {
        "raw": "\n\n".join(raw_chunks),
        "parsed": merged_parsed,
        "error": first_error,
        "latency_s": round(total_elapsed, 2),
        "decomposed": True,
        "strategy": "intermediate",
        "per_group_raw": per_group_responses,
    }


# =====================================================================
# Dataset loading (for pre-generated datasets)
# =====================================================================

def load_dataset(dataset_path: str) -> Tuple[List[Dict], List[List[Dict]], Dict]:
    """
    Load a pre-generated dataset JSON file (created by generate_dataset.py).

    Returns:
        mixed_dataset: list of plan entries (plan, is_illegal, mutations, etc.)
        ground_truths: list of ground-truth check lists (one per plan)
        metadata: dict with dataset metadata (split sizes, seed, stats, etc.)
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")

    logger.info("Loading pre-generated dataset from %s...", dataset_path)
    with open(path, "r") as f:
        dataset_file = json.load(f)

    metadata = dataset_file.get("metadata", {})
    plans_data = dataset_file.get("plans", [])

    if not plans_data:
        raise ValueError(f"Dataset file is empty or has no 'plans' key: {dataset_path}")

    mixed_dataset = []
    ground_truths = []

    for entry in plans_data:
        mixed_dataset.append({
            "plan": entry["plan"],
            "is_illegal": entry["is_illegal"],
            "mutations_applied": entry.get("mutations_applied", []),
            "original_plan_id": entry.get("original_plan_id"),
            "difficulty": entry.get("difficulty"),
            "n_violations_injected": entry.get("n_violations_injected", 0),
            "split": entry.get("split"),
        })

        # Load ground truth if present; otherwise will be recomputed
        gt = entry.get("ground_truth", {}).get("checks")
        ground_truths.append(gt)

    n_illegal = sum(1 for d in mixed_dataset if d["is_illegal"])
    n_legal = len(mixed_dataset) - n_illegal
    logger.info(
        "Loaded %d plans from dataset: %d legal + %d illegal",
        len(mixed_dataset), n_legal, n_illegal,
    )

    return mixed_dataset, ground_truths, metadata


# =====================================================================
# Standard benchmark (original mode)
# =====================================================================

def run_benchmark(
    config: Optional[BenchmarkConfig] = None,
    resplan_path: Optional[str] = None,
    use_combined_prompt: bool = False,  # kept for backward-compat; ignored
    dataset_path: Optional[str] = None,
    decomposed: bool = False,
    strategy: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Top-level benchmark entry point.

    As of 2026-05-02 this benchmark is violation-detection-only. Four
    prompting strategies are supported:

        strategy="baseline"              →  single all-at-once prompt (1 call)
        strategy="decomposed"            →  per-category 1-shot prompts (4 calls)
        strategy="fewshot_decomposed"    →  per-category 3-shot prompts (4 calls)
        strategy="intermediate"          →  2-group prompts RD+VL, FS+SF (2 calls)

    Legacy: decomposed=True maps to strategy="decomposed" for backward compat.
    """
    config = config or DEFAULT_BENCHMARK
    if use_combined_prompt:
        logger.warning(
            "use_combined_prompt is ignored — pipeline is violation-only. "
            "Pass strategy='decomposed' for the decomposed prompting arm."
        )
    pkl_path = resplan_path or os.environ.get("RESPLAN_PKL_PATH", "")
    return run_violation_detection_benchmark(
        config=config,
        resplan_path=pkl_path,
        dataset_path=dataset_path,
        decomposed=decomposed,
        strategy=strategy,
    )


# =====================================================================
# Violation-detection benchmark (new mode with mutations)
# =====================================================================

def run_violation_detection_benchmark(
    config: Optional[BenchmarkConfig] = None,
    resplan_path: Optional[str] = None,
    dataset_path: Optional[str] = None,
    decomposed: bool = False,
    strategy: Optional[str] = None,
    gated_rules: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Execute the violation-detection benchmark:
      1. Load plans (from pre-saved dataset OR generate from ResPlan.pkl)
      2. (If generating) Mutate a portion to inject NBC violations
      3. Ask each LLM to classify legal vs. illegal and find violations
      4. Score using binary classification + per-violation metrics

    Args:
        config: Benchmark configuration
        resplan_path: Path to ResPlan.pkl (ignored when dataset_path is set)
        dataset_path: Path to a pre-generated dataset JSON file.
                      When provided, skips plan loading and mutation entirely.
        decomposed: If True, run one LLM call per NBC category per plan
                    (with category-specific 1-shot). Backward-compatible.
        strategy: Explicit strategy name. Overrides `decomposed` if set.
                  Values: "baseline", "decomposed", "fewshot_decomposed",
                          "intermediate". Default: inferred from `decomposed`.
    """
    # Resolve strategy from either the new `strategy` param or legacy `decomposed`
    if strategy is None:
        strategy = "decomposed" if decomposed else "baseline"
    valid_strategies = {"baseline", "decomposed", "fewshot_decomposed", "intermediate"}
    if strategy not in valid_strategies:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {valid_strategies}")
    config = config or DEFAULT_BENCHMARK

    # ── 1-2. Load or generate dataset ────────────────────────────────
    if dataset_path:
        # LOAD pre-generated dataset (skip ResPlan + mutation)
        mixed_dataset, ground_truths, ds_metadata = load_dataset(dataset_path)

        # Recompute ground truth if not stored in the file
        if ground_truths and ground_truths[0] is None:
            logger.info("Ground truth not in dataset file — recomputing...")
            ground_truths = []
            for entry in mixed_dataset:
                gt = evaluate_plan(entry["plan"], categories=config.categories)
                ground_truths.append(gt)

    else:
        # GENERATE from ResPlan.pkl (original flow)
        pkl_path = resplan_path or os.environ.get("RESPLAN_PKL_PATH", "")

        if not pkl_path or not Path(pkl_path).exists():
            raise FileNotFoundError(
                f"ResPlan pickle not found at '{pkl_path}'. "
                "Set RESPLAN_PKL_PATH or pass resplan_path argument."
            )

        # ── 1. Prepare data ──────────────────────────────────────────
        logger.info("Loading and sampling %d plans from ResPlan...", config.sample_size)
        plans = prepare_benchmark_data(
            pkl_path=pkl_path,
            n=config.sample_size,
            seed=config.seed,
        )
        logger.info("Prepared %d structured plans.", len(plans))

        # ── 2. Create mixed legal/illegal dataset ────────────────────
        if config.mutation_difficulty == "paper":
            logger.info(
                "Creating paper-ready dataset: %d legal + %d subtle + "
                "%d medium + %d obvious...",
                config.n_legal, config.n_subtle, config.n_medium, config.n_obvious,
            )
            mixed_dataset = create_paper_dataset(
                plans,
                n_legal=config.n_legal,
                n_subtle=config.n_subtle,
                n_medium=config.n_medium,
                n_obvious=config.n_obvious,
                min_violations=config.min_violations,
                max_violations=config.max_violations,
                seed=config.seed,
            )
        elif config.mutation_difficulty == "sweep":
            logger.info("Creating difficulty-sweep dataset...")
            mixed_dataset = create_difficulty_sweep(plans, seed=config.seed)
        else:
            logger.info(
                "Creating mixed dataset: %.0f%% illegal, difficulty=%s...",
                config.illegal_ratio * 100, config.mutation_difficulty,
            )
            mixed_dataset = create_mixed_dataset(
                plans,
                illegal_ratio=config.illegal_ratio,
                difficulty=config.mutation_difficulty,
                seed=config.seed,
                min_violations=config.min_violations,
                max_violations=config.max_violations,
            )

        ds_metadata = None

        # ── 3. Ground truth on the (mutated) plans ───────────────────
        logger.info("Computing ground-truth NBC checks on mutated plans...")
        ground_truths = []
        for entry in mixed_dataset:
            gt = evaluate_plan(entry["plan"], categories=config.categories)
            ground_truths.append(gt)

    # ── Subsample from the loaded dataset if sample_size < total ────
    # sample_size == 0 means "use ALL plans in the dataset" — skip subsample.
    if (
        dataset_path
        and config.sample_size > 0
        and len(mixed_dataset) > config.sample_size
    ):
        import random as _random
        rng_sub = _random.Random(config.seed)
        indices = rng_sub.sample(range(len(mixed_dataset)), config.sample_size)
        mixed_dataset = [mixed_dataset[i] for i in indices]
        ground_truths = [ground_truths[i] for i in indices]
        logger.info(
            "Subsampled %d plans from dataset (seed=%d).",
            config.sample_size, config.seed,
        )
    elif dataset_path:
        logger.info(
            "Using all %d plans from dataset (no subsampling).",
            len(mixed_dataset),
        )

    n_illegal = sum(1 for d in mixed_dataset if d["is_illegal"])
    n_legal = len(mixed_dataset) - n_illegal
    total_mutations = sum(d["n_violations_injected"] for d in mixed_dataset)
    logger.info(
        "Mixed dataset: %d legal + %d illegal plans (%d total mutations injected)",
        n_legal, n_illegal, total_mutations,
    )

    # ── 4. Initialise LLM clients ────────────────────────────────────
    clients = _init_clients(config)

    # Resolve the gated-rule set for this run (used by scorer)
    from nbc_benchmark.evaluation.scorer import DEFAULT_GATED_RULES
    if gated_rules is None:
        effective_gated = sorted(DEFAULT_GATED_RULES)
    else:
        effective_gated = sorted({r.strip().upper() for r in gated_rules if r.strip()})
    logger.info(
        "Mutation-only scoring: gated rules = %s",
        effective_gated if effective_gated else "(none — no gating)",
    )

    # ── 5. Evaluate ──────────────────────────────────────────────────
    all_results: Dict[str, Any] = {
        "run_tag": config.run_tag,
        "mode": "violation_detection",
        "timestamp": datetime.utcnow().isoformat(),
        "config": {
            "sample_size": config.sample_size,
            "seed": config.seed,
            "categories": config.categories,
            "llm_names": list(clients.keys()),
            "enable_mutations": True,
            "illegal_ratio": config.illegal_ratio,
            "mutation_difficulty": config.mutation_difficulty,
            "min_violations": config.min_violations,
            "max_violations": config.max_violations,
            "decomposed": strategy in ("decomposed", "fewshot_decomposed", "intermediate"),
            "strategy": strategy,
            "gated_rules": effective_gated,
            "n_legal": config.n_legal if config.mutation_difficulty == "paper" else None,
            "n_subtle": config.n_subtle if config.mutation_difficulty == "paper" else None,
            "n_medium": config.n_medium if config.mutation_difficulty == "paper" else None,
            "n_obvious": config.n_obvious if config.mutation_difficulty == "paper" else None,
        },
        "dataset_stats": (
            # Use metadata from pre-generated dataset if available
            ds_metadata.get("statistics", get_paper_dataset_stats(mixed_dataset))
            if dataset_path and ds_metadata
            else get_paper_dataset_stats(mixed_dataset)
            if config.mutation_difficulty == "paper"
            else {
                "total_plans": len(mixed_dataset),
                "legal_plans": n_legal,
                "illegal_plans": n_illegal,
                "total_mutations_injected": total_mutations,
            }
        ),
        "per_llm": {},
    }

    # Compute once per run — used for resume validation and saved into
    # every checkpoint so future runs can verify they match this dataset.
    current_fingerprint = _dataset_fingerprint(mixed_dataset)

    for llm_name, client in clients.items():
        logger.info("-- Evaluating with %s (violation detection) --", llm_name)

        # ── Checkpoint: resume from previous run if available ────────
        run_dir = RESULTS_DIR / config.run_tag
        _ensure_dir(run_dir)
        checkpoint_path = run_dir / f"checkpoint_{llm_name}.json"

        detection_scores = []
        standard_scores = []
        raw_responses = []
        start_idx = 0

        if checkpoint_path.exists():
            try:
                with open(checkpoint_path, "r") as f:
                    ckpt = json.load(f)
                ckpt_total = ckpt.get("total", 0)
                ckpt_next = ckpt.get("next_idx", 0)
                ckpt_fp = ckpt.get("dataset_fingerprint")

                # Resume guard: size must match AND content fingerprint
                # must match. The size-only check used to allow stale
                # checkpoints from a different subsample to corrupt the
                # run (different plans scored as if they were the same
                # ones). Missing fingerprint means the checkpoint was
                # written by a pre-patch version — treat as unsafe.
                size_ok = (
                    ckpt_total == len(mixed_dataset)
                    and ckpt_next <= len(mixed_dataset)
                )
                fp_ok = (ckpt_fp == current_fingerprint)

                if size_ok and fp_ok:
                    raw_responses = ckpt.get("raw_responses", [])
                    detection_scores = ckpt.get("detection_scores", [])
                    standard_scores = ckpt.get("standard_scores", [])
                    start_idx = ckpt_next
                    logger.info(
                        "  Resuming %s from plan %d/%d (checkpoint fingerprint matches).",
                        llm_name, start_idx, len(mixed_dataset),
                    )
                elif not size_ok:
                    logger.warning(
                        "  Stale checkpoint for %s (checkpoint has %d plans, "
                        "current run has %d) — starting fresh.",
                        llm_name, ckpt_total, len(mixed_dataset),
                    )
                    start_idx = 0
                elif ckpt_fp is None:
                    logger.warning(
                        "  Checkpoint for %s has no dataset fingerprint "
                        "(written by pre-patch version) — cannot verify it "
                        "matches the current dataset, so starting fresh to "
                        "avoid corruption. Delete %s if you want to silence "
                        "this on future runs.",
                        llm_name, checkpoint_path,
                    )
                    start_idx = 0
                else:
                    logger.warning(
                        "  Checkpoint for %s was written against a different "
                        "dataset (fingerprint mismatch: ckpt=%s..., current=%s...) "
                        "— starting fresh to avoid mixing results across "
                        "different plan samples.",
                        llm_name, ckpt_fp[:12], current_fingerprint[:12],
                    )
                    start_idx = 0
            except Exception as e:
                logger.warning("Could not load checkpoint for %s: %s — starting fresh.", llm_name, e)
                start_idx = 0

        for idx, (entry, gt) in enumerate(zip(mixed_dataset, ground_truths)):
            # Skip already-completed plans
            if idx < start_idx:
                continue

            plan = entry["plan"]
            plan_id = entry.get("original_plan_id", idx)
            is_illegal = entry["is_illegal"]

            logger.info(
                "  Plan %d/%d (id=%s, %s, %d mutations)",
                idx + 1, len(mixed_dataset), plan_id,
                "ILLEGAL" if is_illegal else "LEGAL",
                entry["n_violations_injected"],
            )

            # Send violation-detection prompt(s) based on strategy
            if strategy == "decomposed":
                response = _evaluate_decomposed(client, plan, config.categories)
            elif strategy == "fewshot_decomposed":
                response = _evaluate_fewshot_decomposed(client, plan, config.categories)
            elif strategy == "intermediate":
                response = _evaluate_intermediate(client, plan)
            else:  # "baseline"
                prompt = build_violation_detection_prompt(plan)
                t0 = time.time()
                response = client.evaluate(SYSTEM_PROMPT, prompt)
                elapsed = time.time() - t0
                response["latency_s"] = round(elapsed, 2)

            # Score: violation detection (binary + per-mutation)
            vd_score = score_violation_detection(
                entry, response, gt, gated_rules=gated_rules,
            )
            detection_scores.append(vd_score)

            # Also score standard check accuracy
            # Merge violations_found + compliant_checks into a unified checks list
            if response.get("parsed"):
                all_checks = (
                    response["parsed"].get("violations_found", [])
                    + response["parsed"].get("compliant_checks", [])
                )
                # Also try the generic "checks" key
                if not all_checks:
                    all_checks = response["parsed"].get("checks", [])
                std_response = {
                    "raw": response["raw"],
                    "parsed": {"checks": all_checks},
                    "error": response.get("error"),
                }
            else:
                std_response = response

            std_score = score_plan(gt, std_response)
            standard_scores.append(std_score)

            raw_responses.append({
                "plan_id": plan_id,
                "is_illegal": is_illegal,
                "difficulty": entry.get("difficulty"),
                "n_mutations": entry["n_violations_injected"],
                "mutations": entry["mutations_applied"],
                "response": response,
                "detection_score": vd_score,
                "standard_score": std_score,
            })

            # ── Save checkpoint after every plan ────────────────────
            try:
                with open(checkpoint_path, "w") as f:
                    json.dump({
                        "llm_name": llm_name,
                        "next_idx": idx + 1,
                        "total": len(mixed_dataset),
                        "dataset_fingerprint": current_fingerprint,
                        "raw_responses": raw_responses,
                        "detection_scores": detection_scores,
                        "standard_scores": standard_scores,
                    }, f, default=str)
            except Exception as e:
                logger.warning("Could not save checkpoint: %s", e)

        # Aggregate both types of scores
        vd_agg = aggregate_violation_detection(detection_scores)
        std_agg = aggregate_scores(standard_scores)

        all_results["per_llm"][llm_name] = {
            "violation_detection": vd_agg,
            "standard_accuracy": std_agg,
            "plans": raw_responses,
        }

        mo = vd_agg.get("mutation_only", {})
        logger.info(
            "  %s — [legacy] Binary acc: %.2f%%, F1: %.4f, "
            "MutDet: %.2f%%, FPR: %.2f%%",
            llm_name,
            vd_agg["binary_accuracy"] * 100,
            vd_agg["f1_score"],
            vd_agg["mutation_detection_rate"] * 100,
            vd_agg["false_positive_rate"] * 100,
        )
        if mo:
            logger.info(
                "  %s — [mutation-only, gated=%s] Binary acc: %.2f%%, "
                "F1: %.4f, MutDet: %.2f%%, FPR: %.2f%%",
                llm_name,
                ",".join(effective_gated) or "-",
                mo.get("binary_accuracy", 0.0) * 100,
                mo.get("f1_score", 0.0),
                mo.get("mutation_detection_rate", 0.0) * 100,
                mo.get("false_positive_rate", 0.0) * 100,
            )

        # ── Append completed run to history, then delete checkpoint ────
        history_path = run_dir / "run_history.json"
        history_entry = {
            "run_tag": config.run_tag,
            "llm_name": llm_name,
            "completed_at": datetime.utcnow().isoformat(),
            "n_plans": len(raw_responses),
            "violation_detection": vd_agg,
            "standard_accuracy": std_agg,
            "raw_responses": raw_responses,
            "detection_scores": detection_scores,
            "standard_scores": standard_scores,
        }
        try:
            if history_path.exists():
                with open(history_path, "r") as f:
                    history = json.load(f)
            else:
                history = []
            history.append(history_entry)
            with open(history_path, "w") as f:
                json.dump(history, f, indent=2, default=str)
            logger.info(
                "  Run appended to history (%d total runs) -> %s",
                len(history), history_path,
            )
        except Exception as e:
            logger.warning("Could not save run history: %s", e)

        if checkpoint_path.exists():
            checkpoint_path.unlink()
            logger.info("  Checkpoint deleted for %s (run complete).", llm_name)

    # ── 6. Save results ──────────────────────────────────────────────
    run_dir = RESULTS_DIR / config.run_tag
    _ensure_dir(run_dir)

    results_path = run_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info("Results saved to %s", results_path)

    # Save the mixed dataset manifest
    manifest_path = run_dir / "dataset_manifest.json"
    manifest = []
    for entry in mixed_dataset:
        manifest.append({
            "original_plan_id": entry["original_plan_id"],
            "is_illegal": entry["is_illegal"],
            "difficulty": entry.get("difficulty"),
            "n_violations": entry["n_violations_injected"],
            "mutations": entry["mutations_applied"],
        })
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    logger.info("Dataset manifest saved to %s", manifest_path)

    # Save ground truth
    gt_path = run_dir / "ground_truth.json"
    gt_export = []
    for entry, gt in zip(mixed_dataset, ground_truths):
        gt_export.append({
            "plan_id": entry["original_plan_id"],
            "is_illegal": entry["is_illegal"],
            "checks": gt,
            "summary": summarise_results(gt),
        })
    with open(gt_path, "w") as f:
        json.dump(gt_export, f, indent=2, default=str)

    # Save the full mutated dataset (plans + labels + mutations)
    dataset_path = run_dir / "dataset.json"
    dataset_export = []
    for entry in mixed_dataset:
        dataset_export.append({
            "plan": entry["plan"],
            "is_illegal": entry["is_illegal"],
            "mutations_applied": entry["mutations_applied"],
            "original_plan_id": entry["original_plan_id"],
            "difficulty": entry.get("difficulty"),
            "n_violations_injected": entry["n_violations_injected"],
            "split": entry.get("split"),
        })
    with open(dataset_path, "w") as f:
        json.dump(dataset_export, f, indent=2, default=str)
    logger.info("Full dataset saved to %s (%d plans)", dataset_path, len(dataset_export))

    # Save dataset statistics
    if config.mutation_difficulty == "paper":
        stats = get_paper_dataset_stats(mixed_dataset)
        stats_path = run_dir / "dataset_statistics.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)
        logger.info("Dataset statistics saved to %s", stats_path)

    return all_results


# Note: the legacy `_save_results` helper used by the deprecated standard-
# mode benchmark was removed 2026-05-02. The violation-detection pipeline
# writes its own outputs (results.json, dataset_manifest.json,
# ground_truth.json, dataset.json, dataset_statistics.json) inline above.
