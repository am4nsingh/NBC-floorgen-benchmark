"""
Base LLM client interface and provider implementations.

Supports OpenAI (GPT-4o), Anthropic (Claude), Google (Gemini),
and Ollama (local models like llama3, mistral, phi3, etc.).

Each client wraps its provider's SDK and exposes a unified `evaluate()`
method that sends a prompt and returns the raw text response.
"""

import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from nbc_benchmark.config import LLMConfig

logger = logging.getLogger(__name__)


def _close_open_brackets(s: str) -> str:
    """Append matching closers for any unmatched { or [ in `s`,
    skipping characters inside strings."""
    stack: list = []
    in_str = False
    escape = False
    for c in s:
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c in "{[":
            stack.append(c)
        elif c in "}]":
            if stack:
                stack.pop()
    closer = {"{": "}", "[": "]"}
    return s + "".join(closer[c] for c in reversed(stack))


def _last_answer_object(text: str) -> Optional[Dict[str, Any]]:
    """Return the last complete answer object in `text`, or None.

    Models sometimes print an answer, notice a mistake, and print a corrected
    one. The last object is the model's final answer. Falls back to the first
    complete object if none has a `violations_found` or `checks` key.
    """
    decoder = json.JSONDecoder()
    first, last, pos = None, None, 0
    while True:
        pos = text.find("{", pos)
        if pos < 0:
            return last if last is not None else first
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos += 1
            continue
        if first is None:
            first = obj
        if "violations_found" in obj or "checks" in obj:
            last = obj
        pos = end


def _repair_truncated_json(text: str) -> "tuple[Optional[str], str]":
    """Best-effort repair for JSON cut off mid-token by an LLM.

    Small Ollama models often run out of `num_predict` mid-string and
    return text like:

        {"violations_found":[{"rule_id":"FS-DOORWIDTH","reasoning":"door

    To salvage the violations the model emitted before truncation:

      1. Walk forward, track open brackets and the position of the last
         unterminated string (if any).
      2. Cut at the last unterminated string's opening quote.
      3. From that cut, walk BACKWARD dropping incomplete trailing
         tokens — `:` (dangling value), then the preceding key string,
         then any trailing `,`. Repeat once to also clear a complete
         dangling key with no `:value` (e.g. `"reasoning"` at end).
      4. Close every still-open `[` and `{` in LIFO order.
      5. Try parsing. If parse fails, walk back to the last `,` or
         opening bracket and try again, up to `MAX_BACKOFF` times.

    Returns (repaired_string|None, note).
    """
    import json as _json

    if not text or not isinstance(text, str):
        return None, "empty"

    # Pass 1: find truncation state
    in_str = False
    escape = False
    last_open_quote = -1
    open_count = 0
    for i, c in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_str = False
                last_open_quote = -1
            continue
        if c == '"':
            in_str = True
            last_open_quote = i
        elif c in "{[":
            open_count += 1
        elif c in "}]":
            if open_count:
                open_count -= 1

    if not in_str and open_count == 0:
        return None, "balanced"

    cut_at = last_open_quote if in_str else len(text)
    head = text[:cut_at].rstrip()

    def _strip_dangling(s: str) -> str:
        """Drop trailing comma, dangling colon+key, and unattached
        complete key strings."""
        s = s.rstrip()
        if not s:
            return s
        # Drop trailing comma
        if s.endswith(","):
            return s[:-1].rstrip()
        # Dangling colon: there's a key followed by `:` with no value.
        # Drop the colon, then the preceding string (the key), then any
        # comma before that.
        if s.endswith(":"):
            s = s[:-1].rstrip()
            # Drop the preceding string literal
            if s.endswith('"'):
                # walk back to the matching opening quote (skipping escapes)
                j = len(s) - 2
                while j >= 0:
                    if s[j] == '"' and (j == 0 or s[j - 1] != "\\"):
                        s = s[:j].rstrip()
                        break
                    j -= 1
            if s.endswith(","):
                s = s[:-1].rstrip()
            return s
        # Dangling complete-key string with no `:value` — e.g. ends with
        # `"reasoning"`. Treat the same way: drop the string + leading comma.
        if s.endswith('"'):
            j = len(s) - 2
            while j >= 0:
                if s[j] == '"' and (j == 0 or s[j - 1] != "\\"):
                    # Need to check this is at a key position (after comma
                    # or opening brace, NOT after `:`). If after `:`, it's
                    # already a value — don't drop.
                    look = s[:j].rstrip()
                    if look.endswith(":"):
                        return s  # legit value, leave it
                    s = s[:j].rstrip()
                    break
                j -= 1
            if s.endswith(","):
                s = s[:-1].rstrip()
        return s

    head = _strip_dangling(head)
    head = _strip_dangling(head)  # second pass for `,"key":` edge case

    # Try to parse with brackets closed
    candidate = _close_open_brackets(head)
    try:
        _json.loads(candidate)
        return candidate, f"cut at char {cut_at}, brackets closed"
    except _json.JSONDecodeError:
        pass

    # Backoff: drop the last partial object/array element and retry.
    MAX_BACKOFF = 6
    for attempt in range(MAX_BACKOFF):
        # Walk back to the last `,` outside any string — that's the
        # boundary of the previous complete sibling.
        cut = -1
        in_s = False
        esc = False
        for i, c in enumerate(head):
            if in_s:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_s = False
                continue
            if c == '"':
                in_s = True
            elif c == ",":
                cut = i
        if cut < 0:
            break
        head = head[:cut].rstrip()
        candidate = _close_open_brackets(head)
        try:
            _json.loads(candidate)
            return candidate, (f"cut at char {cut_at}, "
                               f"backoff {attempt + 1} commas dropped")
        except _json.JSONDecodeError:
            continue

    return None, "repair exhausted"


class BaseLLMClient(ABC):
    """Abstract base for all LLM provider clients."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = config.model
        self._last_call_time = 0.0
        self._min_interval = 60.0 / config.requests_per_minute

    def _rate_limit(self):
        """Simple synchronous rate limiter."""
        elapsed = time.time() - self._last_call_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_call_time = time.time()

    @abstractmethod
    def call(self, system_prompt: str, user_prompt: str) -> str:
        """Send a prompt and return the raw text response."""
        ...

    def evaluate(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Call the LLM and attempt to parse the response as JSON.

        On a JSON parse error (commonly: small Ollama models truncating
        mid-string when num_predict is exhausted) we try a best-effort
        repair (_repair_truncated_json) before giving up. The repair
        drops everything from the last unterminated string onward, then
        closes any still-open brackets/braces. This recovers the
        violations the model emitted before truncation, which is much
        better than scoring the whole plan as a parse failure.

        Returns {"raw": <text>, "parsed": <dict|None>, "error": <str|None>}.
        """
        self._rate_limit()
        try:
            raw = self.call(system_prompt, user_prompt)
        except Exception as e:
            logger.error("LLM call failed (%s): %s", self.config.provider, e)
            return {"raw": "", "parsed": None, "error": str(e)}

        # Try to extract JSON from the response
        parsed = None
        error = None
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            text = "\n".join(lines)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            # ── "Extra data": valid JSON followed by commentary and
            # sometimes a corrected answer. Keep the final answer.
            if "Extra data" in str(e):
                parsed = _last_answer_object(text)
                if parsed is not None:
                    logger.info("Recovered final JSON answer from a response "
                                "with extra trailing data.")

            if parsed is None:
                # Truncation repair
                repaired, note = _repair_truncated_json(text)
                if repaired is not None:
                    try:
                        parsed = json.loads(repaired)
                        logger.info(
                            "Recovered truncated JSON via repair (%s); "
                            "scoring partial response.", note,
                        )
                    except json.JSONDecodeError as e2:
                        error = (f"JSON parse error: {e} "
                                 f"(repair also failed: {e2})")
                        logger.warning("Could not parse LLM response as JSON: %s", error)
                else:
                    error = f"JSON parse error: {e}"
                    logger.warning("Could not parse LLM response as JSON: %s", error)

        return {"raw": raw, "parsed": parsed, "error": error}


# ─────────────────────────────────────────────────────────────────────
# OpenAI (GPT-4o)
# ─────────────────────────────────────────────────────────────────────

class OpenAIClient(BaseLLMClient):
    """Client for OpenAI's GPT models."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=config.api_key)
        except ImportError:
            raise ImportError("Install openai: pip install openai")

    def call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content


# ─────────────────────────────────────────────────────────────────────
# Anthropic (Claude)
# ─────────────────────────────────────────────────────────────────────

class AnthropicClient(BaseLLMClient):
    """Client for Anthropic's Claude models."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            import anthropic
            self.client = anthropic.Anthropic(api_key=config.api_key)
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic")

    def call(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.content[0].text


# ─────────────────────────────────────────────────────────────────────
# Google (Gemini)
# ─────────────────────────────────────────────────────────────────────

class GeminiClient(BaseLLMClient):
    """Client for Google's Gemini models."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            import google.generativeai as genai
            from nbc_benchmark.config import GOOGLE_API_KEY as _PASTED_KEY
            api_key = config.api_key or _PASTED_KEY
            if not api_key:
                raise RuntimeError(
                    "No Google API key found. Set GOOGLE_API_KEY env var "
                    "or paste it into GOOGLE_API_KEY in nbc_benchmark/config.py."
                )
            genai.configure(api_key=api_key)
            self.model_obj = genai.GenerativeModel(
                model_name=self.model,
                system_instruction=None,  # set per call
            )
        except ImportError:
            raise ImportError(
                "Install google-generativeai: pip install google-generativeai"
            )

    def call(self, system_prompt: str, user_prompt: str) -> str:
        import google.generativeai as genai

        model = genai.GenerativeModel(
            model_name=self.model,
            system_instruction=system_prompt,
            generation_config=genai.types.GenerationConfig(
                max_output_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                response_mime_type="application/json",
            ),
        )
        response = model.generate_content(user_prompt)
        return response.text


# ─────────────────────────────────────────────────────────────────────
# OpenRouter (unified proxy for GPT-4o, Claude, Gemini, Llama, etc.)
# ─────────────────────────────────────────────────────────────────────

class OpenRouterClient(BaseLLMClient):
    """Client for OpenRouter (openrouter.ai).

    OpenRouter exposes an OpenAI-compatible endpoint, so we reuse the
    OpenAI SDK with a custom base_url. One API key gets you access to
    GPT-4o, Claude, Gemini, Llama, etc. via model IDs like
    ``openai/gpt-4o`` or ``anthropic/claude-3.5-sonnet``.

    The API key is resolved in this order:
        1. config.api_key  (from LLMConfig.api_key_env env var)
        2. OPENROUTER_API_KEY env var
        3. OPENROUTER_API_KEY constant defined in nbc_benchmark/config.py
           (edit that file to paste your key directly in code)
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Install openai: pip install openai")

        # Resolve key: env first, then pasted-in-code constant
        from nbc_benchmark.config import OPENROUTER_API_KEY as _PASTED_KEY
        api_key = (
            config.api_key
            or os.environ.get("OPENROUTER_API_KEY")
            or _PASTED_KEY
        )
        if not api_key:
            raise RuntimeError(
                "No OpenRouter API key found. Either set OPENROUTER_API_KEY "
                "as an env var, or paste it into the OPENROUTER_API_KEY "
                "constant in nbc_benchmark/config.py."
            )

        base_url = config.base_url or "https://openrouter.ai/api/v1"
        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # Optional attribution headers (OpenRouter displays these on the
        # dashboard and can unlock some free-tier limits).
        self._extra_headers = {
            "HTTP-Referer": os.environ.get(
                "OPENROUTER_REFERER", "https://github.com/nbc-floorgen"
            ),
            "X-Title": os.environ.get(
                "OPENROUTER_APP_TITLE", "NBC-FloorGen Benchmark"
            ),
        }

    def call(self, system_prompt: str, user_prompt: str) -> str:
        # Reasoning models (Gemini 2.5 Pro, DeepSeek R1, o1) spend output
        # tokens on hidden reasoning that count against max_tokens. Cap
        # reasoning so there's enough budget left for the actual JSON.
        extra_body = {}
        model_lower = self.model.lower()
        is_reasoning = any(tag in model_lower for tag in [
            "gemini-2.5-pro", "o1", "deepseek-r1", "reasoning",
        ])
        if is_reasoning:
            extra_body["reasoning"] = {"max_tokens": 1024}

        # Bump effective output budget for reasoning models so both the
        # hidden reasoning AND the visible JSON fit.
        effective_max = self.config.max_tokens
        if is_reasoning:
            effective_max = max(effective_max, 8192)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=effective_max,
            temperature=self.config.temperature,
            response_format={"type": "json_object"},
            extra_headers=self._extra_headers,
            extra_body=extra_body,
        )
        # Some OpenRouter-proxied models return None content on refusal or
        # when the response_format is unsupported; fall back to plain text.
        content = response.choices[0].message.content
        if content is None:
            # Retry once without response_format for models that don't
            # support JSON mode (a few Gemini / Llama variants).
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                extra_headers=self._extra_headers,
            )
            content = response.choices[0].message.content or ""
        return content


# ─────────────────────────────────────────────────────────────────────
# Ollama (local LLMs — llama3, mistral, phi3, gemma2, etc.)
# ─────────────────────────────────────────────────────────────────────

class OllamaClient(BaseLLMClient):
    """
    Client for locally-hosted models via Ollama.

    Uses Ollama's native /api/chat endpoint as the primary path — it
    supports `keep_alive` (so the model stays loaded between calls) and
    explicit `num_ctx` / `num_predict` tuning, both of which the
    OpenAI-compatible /v1/chat/completions endpoint does not expose
    cleanly. The OpenAI-compat path is kept only as a last-resort
    fallback for compatibility.

    Tunable via env vars (sensible defaults for 7B-13B CPU/GPU models):
        OLLAMA_TIMEOUT_S      — per-attempt HTTP timeout     (default 900)
        OLLAMA_MAX_RETRIES    — retries on timeout/conn err  (default 2)
        OLLAMA_NUM_CTX        — context window in tokens     (default 8192)
        OLLAMA_KEEP_ALIVE     — keep loaded between calls    (default 30m)
        OLLAMA_NUM_PREDICT    — max output tokens            (default max_tokens)
        OLLAMA_TEMPERATURE    — decode temperature override  (default config.temperature)
        OLLAMA_SEED           — deterministic decoding seed  (default unset)

    Setting OLLAMA_TEMPERATURE=0 and OLLAMA_SEED=<any int> together makes
    Ollama output byte-reproducible for the same prompt — essential for
    paper-grade runs where the same spec must produce the same plan.

    No API key is needed — Ollama runs entirely on your machine.
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        self._base_url = config.base_url or "http://localhost:11434"
        self._openai_base = f"{self._base_url}/v1"

        # Tunables (env-overridable so a user can bump timeouts without
        # editing source).
        self._timeout_s = float(os.environ.get("OLLAMA_TIMEOUT_S", "900"))
        self._max_retries = int(os.environ.get("OLLAMA_MAX_RETRIES", "2"))
        self._num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "8192"))
        self._keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")
        self._num_predict = int(
            os.environ.get("OLLAMA_NUM_PREDICT", str(self.config.max_tokens))
        )

        # Temperature: env override > config value. Default path uses
        # config.temperature so existing flows are unchanged.
        _env_temp = os.environ.get("OLLAMA_TEMPERATURE")
        self._temperature = (
            float(_env_temp) if _env_temp is not None
            else self.config.temperature
        )

        # Seed: None = let Ollama pick (non-deterministic). Any int gives
        # byte-stable output when combined with temperature=0.
        _env_seed = os.environ.get("OLLAMA_SEED")
        self._seed: Optional[int] = (
            int(_env_seed) if _env_seed is not None and _env_seed != ""
            else None
        )

        # SDK fallback — only used if native HTTP fails repeatedly.
        self._sdk_client = None
        try:
            from openai import OpenAI
            self._sdk_client = OpenAI(
                base_url=self._openai_base,
                api_key="ollama",
                timeout=self._timeout_s,
                max_retries=0,
            )
        except ImportError:
            pass

        logger.info(
            "OllamaClient: %s (timeout=%.0fs, retries=%d, num_ctx=%d, "
            "keep_alive=%s, num_predict=%d, temperature=%.2f, seed=%s)",
            self._base_url, self._timeout_s, self._max_retries,
            self._num_ctx, self._keep_alive, self._num_predict,
            self._temperature,
            "unset" if self._seed is None else str(self._seed),
        )

    def _call_via_http(self, system_prompt: str, user_prompt: str) -> str:
        """Call Ollama's native /api/chat endpoint with raw requests.

        Retries on timeout/connection error; each retry gets the same
        full timeout budget. Ollama's keep_alive keeps the model hot.
        """
        import requests as _requests

        options: Dict[str, Any] = {
            "temperature": self._temperature,
            "num_ctx": self._num_ctx,
            "num_predict": self._num_predict,
            "num_gpu": 99,  # force maximum GPU layer offload
            "think": False,  # disable gemma4 thinking/reasoning mode
        }
        if self._seed is not None:
            options["seed"] = self._seed

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "keep_alive": self._keep_alive,
            "options": options,
        }

        last_err = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = _requests.post(
                    f"{self._base_url}/api/chat",
                    json=payload,
                    timeout=self._timeout_s,
                )
                if not resp.ok:
                    logger.error(
                        "Ollama /api/chat returned %s: %s",
                        resp.status_code, resp.text[:500],
                    )
                    resp.raise_for_status()
                data = resp.json()
                content = data.get("message", {}).get("content", "") or ""
                if not content:
                    # Empty response — treat as retryable.
                    last_err = RuntimeError(
                        f"Empty response from Ollama (done_reason="
                        f"{data.get('done_reason')})"
                    )
                    logger.warning(
                        "Model %s: empty response on attempt %d/%d",
                        self.model, attempt + 1, self._max_retries + 1,
                    )
                    continue
                return content
            except (_requests.Timeout, _requests.ConnectionError) as e:
                last_err = e
                logger.warning(
                    "Model %s: %s on attempt %d/%d — retrying.",
                    self.model, type(e).__name__,
                    attempt + 1, self._max_retries + 1,
                )
                # Short pause so the server can settle if the socket was
                # half-closed or the model is reloading.
                time.sleep(min(5.0 * (attempt + 1), 30.0))
                continue
            except Exception as e:
                # Non-retryable (4xx, bad JSON, etc.) — try the SDK path
                # once as a last resort, then give up.
                logger.warning(
                    "Model %s: non-retryable HTTP error (%s) — "
                    "trying SDK fallback once.", self.model, e,
                )
                try:
                    return self._call_via_sdk_fallback(
                        system_prompt, user_prompt,
                    )
                except Exception as e2:
                    raise RuntimeError(
                        f"Ollama call failed: http={e} sdk={e2}"
                    ) from e

        raise RuntimeError(
            f"Ollama call to {self.model} failed after "
            f"{self._max_retries + 1} attempts: {last_err}"
        )

    def _call_via_sdk_fallback(
        self, system_prompt: str, user_prompt: str,
    ) -> str:
        """Last-resort OpenAI-compat call when the native HTTP path fails.

        Passes Ollama-specific options via extra_body (the openai SDK
        forwards unknown fields verbatim) so we still get keep_alive and
        num_ctx on this path.
        """
        if self._sdk_client is None:
            raise RuntimeError("openai SDK not installed; no fallback path")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        sdk_options: Dict[str, Any] = {
            "num_ctx": self._num_ctx,
            "num_predict": self._num_predict,
        }
        if self._seed is not None:
            sdk_options["seed"] = self._seed
        extra = {
            "options": sdk_options,
            "keep_alive": self._keep_alive,
        }
        try:
            response = self._sdk_client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.config.max_tokens,
                temperature=self._temperature,
                response_format={"type": "json_object"},
                extra_body=extra,
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            err_str = str(e).lower()
            if "500" in err_str or "internal server error" in err_str:
                response = self._sdk_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.config.max_tokens,
                    temperature=self._temperature,
                    extra_body=extra,
                )
                return response.choices[0].message.content or ""
            raise

    def call(self, system_prompt: str, user_prompt: str) -> str:
        return self._call_via_http(system_prompt, user_prompt)


# ─────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────

PROVIDER_MAP = {
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "google": GeminiClient,
    "ollama": OllamaClient,
    "openrouter": OpenRouterClient,
}


def create_client(config: LLMConfig) -> BaseLLMClient:
    """Instantiate the right client based on provider name."""
    cls = PROVIDER_MAP.get(config.provider)
    if cls is None:
        raise ValueError(
            f"Unknown provider '{config.provider}'. "
            f"Supported: {list(PROVIDER_MAP.keys())}"
        )
    return cls(config)
