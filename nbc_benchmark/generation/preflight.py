"""
Preflight checks for local LLM (Ollama) runs.

Local models behave very differently from frontier APIs:
  - The first request loads the weights into RAM/VRAM (minutes for 8B-70B).
  - Concurrent requests during a cold load cause all of them to time out.
  - Missing models silently 404 and only surface as empty responses later.

This module:
  1. Pings Ollama's /api/tags to confirm the server is reachable.
  2. Confirms the requested model is installed (lists similar ones otherwise).
  3. Issues a tiny warmup call so the first real generation doesn't pay the
     cold-start cost.
  4. Recommends a safe concurrency for local models (1 = serial).

Frontier providers (OpenAI, Anthropic, Google) are no-ops — nothing to check.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from nbc_benchmark.config import LLMConfig
from nbc_benchmark.llm_clients.base import BaseLLMClient

logger = logging.getLogger(__name__)


# Concurrency cap for local models. Frontier providers handle their own
# rate-limiting; local models can only really do 1 forward pass at a time
# unless the user has a massive multi-GPU box.
LOCAL_SAFE_CONCURRENCY = 1


def _ollama_base_url(cfg: LLMConfig) -> str:
    return cfg.base_url or "http://localhost:11434"


def _list_installed_models(base_url: str) -> Optional[List[str]]:
    """Call /api/tags and return installed model names, or None if unreachable."""
    try:
        import requests as _requests
    except ImportError:
        return None
    try:
        resp = _requests.get(f"{base_url}/api/tags", timeout=5)
    except Exception as e:
        logger.warning("Ollama preflight: cannot reach %s (%s)", base_url, e)
        return None
    if not resp.ok:
        logger.warning("Ollama preflight: /api/tags returned %s", resp.status_code)
        return None
    try:
        data = resp.json()
    except Exception:
        return None
    models = data.get("models") or []
    return [m.get("name") or m.get("model") for m in models if isinstance(m, dict)]


def _looks_like_same_model(requested: str, installed: str) -> bool:
    """Match llama3.1 against llama3.1:latest, etc."""
    if not requested or not installed:
        return False
    r = requested.lower()
    i = installed.lower()
    if r == i:
        return True
    # `llama3.1` vs `llama3.1:latest`
    if i.split(":")[0] == r.split(":")[0]:
        return True
    return False


def preflight_ollama(cfg: LLMConfig, warmup: bool = True) -> Dict[str, Any]:
    """
    Run preflight checks for one Ollama config.

    Returns a diagnostic dict:
        {
            "ok":            bool,             # server reachable?
            "model_present": bool | None,      # requested model installed?
            "installed":     [str, ...] | None,
            "warmup_ok":     bool | None,      # warmup call completed?
            "warmup_error":  str  | None,
            "notes":         [str, ...],
        }

    Non-fatal: the caller should log the notes and carry on regardless; the
    pipeline can still *try* to generate even if preflight flags issues.
    """
    notes: List[str] = []
    base_url = _ollama_base_url(cfg)

    installed = _list_installed_models(base_url)
    if installed is None:
        notes.append(
            f"Ollama server at {base_url} is not reachable. "
            f"Start it with `ollama serve` before running."
        )
        return {"ok": False, "model_present": None, "installed": None,
                "warmup_ok": None, "warmup_error": None, "notes": notes}

    model_present = any(_looks_like_same_model(cfg.model, m) for m in installed)
    if not model_present:
        notes.append(
            f"Model '{cfg.model}' is NOT in the installed list. "
            f"Pull it with: `ollama pull {cfg.model}`. "
            f"Installed models: {installed}"
        )

    if not warmup or not model_present:
        return {"ok": True, "model_present": model_present,
                "installed": installed, "warmup_ok": None,
                "warmup_error": None, "notes": notes}

    # Warmup call — small, cheap, loads the model into memory.
    warmup_ok = False
    warmup_err: Optional[str] = None
    try:
        from nbc_benchmark.llm_clients.base import create_client
        client: BaseLLMClient = create_client(cfg)
        client.call("You are a helpful assistant.", "Reply with the single word: READY")
        warmup_ok = True
    except Exception as e:
        warmup_err = str(e)
        notes.append(f"Warmup call failed: {warmup_err}")

    return {"ok": True, "model_present": model_present,
            "installed": installed, "warmup_ok": warmup_ok,
            "warmup_error": warmup_err, "notes": notes}


def effective_concurrency(cfg: LLMConfig, requested: int) -> int:
    """
    For local models, cap concurrency at LOCAL_SAFE_CONCURRENCY.
    For frontier providers, pass through.
    """
    if cfg.provider == "ollama" and requested > LOCAL_SAFE_CONCURRENCY:
        logger.info(
            "Local model '%s': reducing concurrency from %d to %d "
            "(use --no-preflight to override).",
            cfg.model, requested, LOCAL_SAFE_CONCURRENCY,
        )
        return LOCAL_SAFE_CONCURRENCY
    return requested


def run_preflight_if_needed(
    cfg: LLMConfig,
    enabled: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Convenience entry used by the pipeline. Returns preflight diagnostics
    for Ollama configs or None for frontier providers / when disabled.
    """
    if not enabled or cfg.provider != "ollama":
        return None
    diag = preflight_ollama(cfg, warmup=True)
    for n in diag.get("notes", []):
        logger.warning("[preflight] %s", n)
    return diag
