"""
Central configuration for the NBC Floor Plan Benchmark.

All paths, API keys, model names, and tunable parameters live here.
Set API keys via environment variables or a .env file.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
PROMPTS_DIR = PROJECT_ROOT / "nbc_benchmark" / "prompts"

# Path to the ResPlan pickle — update if your copy lives elsewhere
RESPLAN_PKL_PATH = os.environ.get(
    "RESPLAN_PKL_PATH",
    str(Path.home() / "ResPlan" / "ResPlan.pkl"),
)

# ---------------------------------------------------------------------------
# API keys — env-only
# ---------------------------------------------------------------------------
# Keys MUST be supplied via environment variables (or a local .env file
# that's git-ignored). Hard-coded fallbacks were removed 2026-05-02 after
# the in-tree keys leaked into git history. Do NOT paste keys here again.
#
#   export OPENROUTER_API_KEY=...   (or set in .env)
#   export GOOGLE_API_KEY=...
#   export OPENAI_API_KEY=...
#   export ANTHROPIC_API_KEY=...
#
# The constants below remain for backward compatibility with code that
# imports them directly, but they default to empty.
OPENROUTER_API_KEY: str = os.environ.get("OPENROUTER_API_KEY", "")
GOOGLE_API_KEY: str = os.environ.get("GOOGLE_API_KEY", "")


# ---------------------------------------------------------------------------
# LLM provider configuration
# ---------------------------------------------------------------------------

@dataclass
class LLMConfig:
    """Configuration for a single LLM provider."""
    provider: str          # "openai" | "anthropic" | "google" | "ollama"
    model: str             # e.g. "gpt-4o", "claude-sonnet-4-20250514", "llama3"
    api_key_env: str       # name of the env-var holding the API key (ignored for ollama)
    max_tokens: int = 4096
    temperature: float = 0.0
    requests_per_minute: int = 30  # rate-limit guard
    base_url: Optional[str] = None  # custom endpoint (e.g. "http://localhost:11434" for Ollama)

    @property
    def api_key(self) -> Optional[str]:
        return os.environ.get(self.api_key_env)


def _openrouter(model: str, *, rpm: int = 60) -> LLMConfig:
    """Build an OpenRouter entry routed through openrouter.ai.

    The actual key is resolved inside OpenRouterClient in this order:
    env var OPENROUTER_API_KEY → OPENROUTER_API_KEY constant above. The
    api_key_env here exists only so the LLMConfig contract is preserved.
    """
    return LLMConfig(
        provider="openrouter",
        model=model,
        api_key_env="OPENROUTER_API_KEY",
        max_tokens=4096,
        temperature=0.0,
        requests_per_minute=rpm,
        base_url=os.environ.get(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1",
        ),
    )


def _ollama(model: str) -> LLMConfig:
    """Build an Ollama entry with our standard defaults.

    Default temperature is 0.0 for reproducibility. Combined with the
    OLLAMA_SEED env var (forwarded to Ollama's `seed` option), this makes
    local-model runs byte-stable across invocations with the same prompt.
    Override per-run via --temperature on run_generation.py.
    """
    return LLMConfig(
        provider="ollama",
        model=model,
        api_key_env="__OLLAMA_UNUSED__",  # Ollama doesn't need a key
        max_tokens=4096,
        temperature=0.0,
        requests_per_minute=120,  # local = fast, no external rate limit
        base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


# The models to benchmark. Model strings are updated to reflect current
# frontier snapshots (April 2026). Override any of these via env vars:
#   CLAUDE_MODEL, GPT4O_MODEL, GEMINI_MODEL
LLM_CONFIGS: Dict[str, LLMConfig] = {
    # ── Cloud providers ──
    "gpt4o": LLMConfig(
        provider="openai",
        model=os.environ.get("GPT4O_MODEL", "gpt-4o"),
        api_key_env="OPENAI_API_KEY",
    ),
    "gpt4o-mini": LLMConfig(
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
    ),
    "claude": LLMConfig(
        provider="anthropic",
        model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-6"),
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "claude-opus": LLMConfig(
        provider="anthropic",
        model="claude-opus-4-6",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "claude-haiku": LLMConfig(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        api_key_env="ANTHROPIC_API_KEY",
    ),
    "gemini": LLMConfig(
        provider="google",
        model=os.environ.get("GEMINI_MODEL", "gemini-2.5-pro"),
        api_key_env="GOOGLE_API_KEY",
    ),
    "gemini-flash": LLMConfig(
        provider="google",
        model="gemini-2.5-flash",
        api_key_env="GOOGLE_API_KEY",
    ),

    # ── Frontier models via OpenRouter (single key, one endpoint) ──
    # Use these names to benchmark via OpenRouter: --llms or_gpt4o or_claude or_gemini
    "or_gpt4o":        _openrouter("openai/gpt-4o"),
    "or_gpt4o_mini":   _openrouter("openai/gpt-4o-mini"),
    "or_gpt5":         _openrouter("openai/gpt-5"),
    "or_claude":       _openrouter("anthropic/claude-sonnet-4.5"),
    "or_claude_opus":  _openrouter("anthropic/claude-opus-4.5"),
    "or_claude_haiku": _openrouter("anthropic/claude-haiku-4.5"),
    "or_gemini":       _openrouter("google/gemini-2.5-pro"),
    "or_gemini_flash": _openrouter("google/gemini-2.5-flash"),
    "or_llama_70b":    _openrouter("meta-llama/llama-3.3-70b-instruct"),
    "or_llama_405b":   _openrouter("meta-llama/llama-3.1-405b-instruct"),
    "or_deepseek":     _openrouter("deepseek/deepseek-chat"),
    "or_deepseek_r1":  _openrouter("deepseek/deepseek-r1"),
    "or_qwen_72b":     _openrouter("qwen/qwen-2.5-72b-instruct"),
    # ── Gemma 4 via OpenRouter (free tier — no cost) ──
    "or_gemma4_free":  _openrouter("google/gemma-4-26b-a4b-it:free", rpm=10),
    "or_gemma4_31b":   _openrouter("google/gemma-4-31b-it:free",     rpm=10),
    # ── Gemma 4 via OpenRouter (paid — faster, higher rate limits) ──
    "or_gemma4":       _openrouter("google/gemma-4-26b-a4b-it",      rpm=60),

    # ── Local models via Ollama (default small-to-mid-size) ──
    "llama3":    _ollama("llama3"),
    "llama3.1":  _ollama("llama3.1"),
    "qwen2.5":   _ollama("qwen2.5"),
    "qwen3.5":     _ollama("qwen3.5:latest"),
    "qwen3.5:7b":  _ollama("qwen3.5:7b"),
    "mistral":     _ollama("mistral"),
    "phi3":        _ollama("phi3"),
    "gemma2":      _ollama("gemma2"),
    "gemma3:4b":   _ollama("gemma3:4b"),
    "gemma4":      _ollama("gemma4:latest"),
    "gemma4:2b":   _ollama("gemma4:2b"),
    "gemma4:4b":   _ollama("gemma4:4b"),
    "gemma4:9b":   _ollama("gemma4:9b"),

    # ── Local models via Ollama (large variants, if user has the VRAM) ──
    "llama3.1:70b": _ollama("llama3.1:70b"),
    "qwen2.5:72b":  _ollama("qwen2.5:72b"),
    "mixtral":      _ollama("mixtral"),
    "deepseek":     _ollama("deepseek-r1:70b"),
}

# ---------------------------------------------------------------------------
# Benchmark parameters
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkConfig:
    """Top-level knobs for a benchmark run."""
    # How many plans to sample from the 17 000 in ResPlan
    sample_size: int = 100
    # Random seed for reproducibility
    seed: int = 42
    # Which NBC check categories to run
    categories: List[str] = field(default_factory=lambda: [
        "room_dimensions",
        "ventilation_light",
        "fire_safety_egress",
        "setbacks_far",
    ])
    # Which LLMs to evaluate
    llm_names: List[str] = field(default_factory=lambda: [
        "gpt4o", "claude", "gemini",
    ])
    # Number of concurrent API calls (per provider)
    concurrency: int = 5
    # Output directory tag (results go into RESULTS_DIR / run_tag)
    run_tag: str = "run_001"

    # ── Mutation / illegal-plan settings ──
    # Enable mixed legal/illegal evaluation mode
    enable_mutations: bool = False
    # Fraction of plans to make illegal (0.0 = all legal, 1.0 = all illegal)
    illegal_ratio: float = 0.5
    # Difficulty of injected violations: "subtle", "medium", "obvious", "sweep", or "paper"
    mutation_difficulty: str = "medium"
    # Range of violations to inject per illegal plan
    min_violations: int = 1
    max_violations: int = 3

    # ── Paper-ready split (used when mutation_difficulty == "paper") ──
    # Explicit control over the number of plans in each split
    n_legal: int = 300
    n_subtle: int = 100
    n_medium: int = 100
    n_obvious: int = 100


# Singleton default config — importable everywhere
DEFAULT_BENCHMARK = BenchmarkConfig()

# Pre-built paper config: 300 legal + 100 subtle + 100 medium + 100 obvious
PAPER_BENCHMARK = BenchmarkConfig(
    sample_size=600,
    seed=42,
    run_tag="paper_run",
    enable_mutations=True,
    mutation_difficulty="paper",
    min_violations=1,
    max_violations=3,
    n_legal=300,
    n_subtle=100,
    n_medium=100,
    n_obvious=100,
)
