#!/usr/bin/env python3
"""
run_generation.py — CLI entry point for NBC floor plan *generation*.

Mirrors the style of run_benchmark.py. Generates floor plans (as JSON matching
the nbc_rules schema) using one or more LLMs, verifies each with the existing
compliance engine, and writes results to results/<run_tag>/.

Usage:

    # Zero-shot JSON generation with Claude, 10 specs
    python run_generation.py --llms claude --sample 10 --tag gen_smoketest

    # Rule-grounded generation across GPT-4o, Claude, Gemini
    python run_generation.py --llms gpt4o claude gemini \
        --style rule_grounded --sample 40 --tag gen_rg_v1

    # Code-gen style (LLM emits a Python function)
    python run_generation.py --llms gpt4o --style code_gen --sample 10 --tag gen_code

    # Verifier-in-the-loop (iterative correction, up to 5 rounds)
    python run_generation.py --llms claude --style zero_shot \
        --iterative --max-rounds 5 --sample 20 --tag gen_iter_v1

    # Best-of-N: sample 5 plans per spec, keep the best by compliance.
    python run_generation.py --llms claude --best-of 5 --sample 20 --tag gen_bo5

    # Two-stage: LLM emits rooms only, code fills the rest.
    python run_generation.py --llms claude --two-stage --sample 20 --tag gen_2stage

    # Report raw vs. derived compliance (isolates arithmetic error).
    python run_generation.py --llms claude --derive-fields --sample 20 --tag gen_derive

    # Local Ollama model
    python run_generation.py --llms llama3.1 --sample 5 --tag gen_llama_test

Environment variables:
    OPENAI_API_KEY      — for GPT-4o
    ANTHROPIC_API_KEY   — for Claude
    GOOGLE_API_KEY      — for Gemini
    OLLAMA_BASE_URL     — (optional) Ollama endpoint
"""

import argparse
import logging
import os
import sys

# Ensure project root is on path when run directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nbc_benchmark.generation.pipeline import GenerationRunConfig, run_generation
from nbc_benchmark.generation.prompts import PROMPT_STYLES
from nbc_benchmark.utils.helpers import setup_logging


def main():
    parser = argparse.ArgumentParser(
        description="NBC Floor Plan Generation — produce & verify plans with LLMs"
    )
    parser.add_argument(
        "--llms", nargs="+", default=["claude"],
        help="LLMs to use (default: claude). "
             "Available: gpt4o, claude, gemini, llama3, llama3.1, qwen2.5, "
             "mistral, phi3, gemma2",
    )
    parser.add_argument(
        "--style", default="zero_shot", choices=list(PROMPT_STYLES),
        help="Prompt style (default: zero_shot).",
    )
    parser.add_argument(
        "--sample", type=int, default=10,
        help="Number of specs to generate against (default: 10).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for spec sampling (default: 42).",
    )
    parser.add_argument(
        "--tag", default="gen_run_001",
        help="Run tag — output dir name under results/ (default: gen_run_001).",
    )
    parser.add_argument(
        "--iterative", action="store_true",
        help="Enable verifier-in-the-loop iterative correction.",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=5,
        help="Max correction rounds when --iterative is set (default: 5).",
    )
    parser.add_argument(
        "--concurrency", type=int, default=4,
        help="Parallel LLM calls per model (default: 4).",
    )
    parser.add_argument(
        "--categories", nargs="+", default=None,
        help="NBC check categories (default: all four). "
             "Choices: room_dimensions, ventilation_light, fire_safety_egress, setbacks_far.",
    )
    parser.add_argument(
        "--best-of", type=int, default=1,
        help="Best-of-N sampling: generate N plans per spec, keep the one "
             "with the highest compliance rate (default: 1).",
    )
    parser.add_argument(
        "--two-stage", action="store_true",
        help="Two-stage generation: LLM emits rooms only; ventilation / "
             "egress / coverage / openings are filled deterministically. "
             "Isolates design error from arithmetic error.",
    )
    parser.add_argument(
        "--derive-fields", action="store_true",
        help="Additionally report derived-field compliance: recompute "
             "ratios (ventilation, ground coverage, FAR) from components "
             "and score both 'raw' and 'derived' side by side.",
    )
    parser.add_argument(
        "--no-preflight", action="store_true",
        help="Skip Ollama preflight checks (server ping + model presence + "
             "warmup). Useful on machines without a local Ollama server.",
    )
    parser.add_argument(
        "--ollama-timeout", type=float, default=None,
        help="Per-request timeout in seconds for Ollama calls (default 900). "
             "Overrides OLLAMA_TIMEOUT_S env var.",
    )
    parser.add_argument(
        "--ollama-retries", type=int, default=None,
        help="Retries on Ollama timeout/connection error (default 2). "
             "Overrides OLLAMA_MAX_RETRIES env var.",
    )
    parser.add_argument(
        "--ollama-num-ctx", type=int, default=None,
        help="Context window (tokens) for Ollama calls (default 8192). "
             "Overrides OLLAMA_NUM_CTX env var.",
    )
    parser.add_argument(
        "--ollama-keep-alive", default=None,
        help="Ollama keep_alive duration, e.g. '30m', '1h', '-1' (forever). "
             "Overrides OLLAMA_KEEP_ALIVE env var.",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Decode temperature override applied to every LLM used in this "
             "run (mutates LLMConfig.temperature for the run). Set to 0.0 "
             "for reproducible paper runs. Defaults to each provider's "
             "config value.",
    )
    parser.add_argument(
        "--llm-seed", type=int, default=None,
        help="Deterministic decoding seed. Currently only forwarded to "
             "Ollama (as the `seed` option). Combine with --temperature 0 "
             "for byte-stable local-model output.",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()
    setup_logging(level=args.log_level)
    logger = logging.getLogger("run_generation")

    # Propagate Ollama tuning knobs to env so OllamaClient picks them up.
    if args.ollama_timeout is not None:
        os.environ["OLLAMA_TIMEOUT_S"] = str(args.ollama_timeout)
    if args.ollama_retries is not None:
        os.environ["OLLAMA_MAX_RETRIES"] = str(args.ollama_retries)
    if args.ollama_num_ctx is not None:
        os.environ["OLLAMA_NUM_CTX"] = str(args.ollama_num_ctx)
    if args.ollama_keep_alive is not None:
        os.environ["OLLAMA_KEEP_ALIVE"] = str(args.ollama_keep_alive)
    if args.temperature is not None:
        # Temperature is applied to every provider. For Ollama we also
        # expose it via env so the client log line reflects the override.
        os.environ["OLLAMA_TEMPERATURE"] = str(args.temperature)
    if args.llm_seed is not None:
        os.environ["OLLAMA_SEED"] = str(args.llm_seed)

    # Apply temperature override to every LLM config so non-Ollama providers
    # (OpenAI, Anthropic, Google, OpenRouter) also see it. We do this BEFORE
    # create_client() is called inside run_generation().
    if args.temperature is not None:
        from nbc_benchmark.config import LLM_CONFIGS
        for _name, _cfg in LLM_CONFIGS.items():
            _cfg.temperature = float(args.temperature)
        logger.info(
            "Override: temperature=%.2f applied to all LLM configs.",
            args.temperature,
        )
    if args.llm_seed is not None:
        logger.info(
            "Override: seed=%d (Ollama only; non-local providers ignore).",
            args.llm_seed,
        )

    cfg = GenerationRunConfig(
        run_tag=args.tag,
        llm_names=args.llms,
        style=args.style,
        sample_size=args.sample,
        seed=args.seed,
        iterative=args.iterative,
        max_rounds=args.max_rounds,
        concurrency=args.concurrency,
        categories=args.categories,
        two_stage=args.two_stage,
        best_of_n=args.best_of,
        derive_fields=args.derive_fields,
        preflight=not args.no_preflight,
    )

    logger.info(
        "Starting generation run: tag=%s llms=%s style=%s n=%d "
        "iterative=%s best_of=%d two_stage=%s derive_fields=%s preflight=%s",
        cfg.run_tag, cfg.llm_names, cfg.style, cfg.sample_size,
        cfg.iterative, cfg.best_of_n, cfg.two_stage, cfg.derive_fields,
        cfg.preflight,
    )

    try:
        run_generation(cfg)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user.")
        sys.exit(130)
    except Exception as e:
        logger.exception("Generation run failed: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()