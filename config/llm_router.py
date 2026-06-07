"""
config/llm_router.py

LiteLLM-based unified router with:

  - Kimi K2.6 Free (primary agentic lane)
      * Story generation
      * Scene planning
      * Director decisions
      * Prompt engineering
      * Long-horizon reasoning
      * 262K context window

  - Multi-key Gemini 2.5 Flash (long-context lane)
      * Large story bibles
      * Character memory
      * Massive context aggregation
      * Provider failover
      * Multi-key rotation

  - Groq Llama 3.3 70B (speed lane)
      * Structured JSON generation
      * Classification
      * Validation
      * Routing decisions
      * High RPD / low latency

  - OpenRouter DeepSeek (fallback lane)
      * Emergency failover
      * Quality fallback
      * Cost-efficient backup

Features:
  - Automatic retries
  - Provider failover chains
  - Multi-key rotation
  - Health-based routing
  - Token / cost tracking
  - Async-first design
"""

from __future__ import annotations
from typing import Dict, Any
from functools import lru_cache
import litellm
from litellm.router import Router
from config.settings import Settings,get_settings

litellm.suppress_debug_info = True
litellm.set_verbose = False

def _build_model_list(settings)->list[dict]:
    """
    Build LiteLLM model_list dynamically from available keys.

    Naming convention used across the codebase:
    "agentic"      → Kimi K2.6 :free (story planning, orchestration, reasoning)
    "long_context" → Gemini 2.5 Flash (large-context tasks)
    "json"         → Groq Llama-3.3-70B (structured output, validation)
    "fallback"     → OpenRouter google/gemma-4-31b-it:free(circuit-breaker)
    "fallback_q"   → OpenRouter Llama-3.3-70B :free (volume fallback)
    """
    model_list : list[dict] = []
    # Gemini multi-key rotation for long-context lane
    for i, key in enumerate(settings.gemini_keys, 1):
        model_list.append({
            "model_name": "long_context",
            "litellm_params": {
                "model": "gemini/gemini-2.5-flash",
                "api_key": key,
                "temperature": 0.7,
                "max_tokens": 8192,
                # Gemini supports up to 1M input context
            },
            "model_info": {
                "id": f"gemini-flash-key-{i}",
                "context_window": 1_000_000,
                "provider": "google",
            },
        })
    # OpenRouter Agentic lane 
    if settings.has_openrouter:
        model_list.append({
            "model_name": "agentic",
            "litellm_params": {
                "model": "openrouter/moonshotai/kimi-k2.6:free",
                "api_key": settings.openrouter_api_key,
                "temperature": 0.7,
                "max_tokens": 500,
            },
            "model_info": {
                "id": "kimi-k2.6-free",
                "context_window": 262_144,
                "provider": "openrouter",
            },
        })
        model_list.append({
            "model_name": "fallback",
            "litellm_params": {
                "model": "openrouter/google/gemma-4-31b-it:free",
                "api_key": settings.openrouter_api_key,
                "temperature": 0.7,
                "max_tokens": 8192,
            },
            "model_info": {
                "id": "gemma-4-31b-it-free",
                "context_window": 131_072,
                "provider": "openrouter",
            },
        })
        model_list.append({
            "model_name": "fallback_q",
            "litellm_params": {
                "model": "openrouter/meta-llama/llama-3.3-70b-instruct:free",
                "api_key": settings.openrouter_api_key,
                "temperature": 0.0,
                "max_tokens": 4096,
            },
            "model_info": {
                "id": "llama-3.3-70b",
                "context_window": 4096,
                "provider": "openrouter",
            },
        })
    # Groq JSON lane
    if settings.has_groq:
        model_list.append({
            "model_name": "json",
            "litellm_params": {
                "model": "groq/llama-3.3-70b:free",
                "api_key": settings.groq_api_key,
                "temperature": 0.0,
                "max_tokens": 4096,
            },
            "model_info": {
                "id": "llama-3.3-70b",
                "context_window": 4096,
                "provider": "groq",
            },
        })
    return model_list

@lru_cache(maxsize=1)
def get_router() -> Router:
    settings = get_settings()
    model_list = _build_model_list(settings)
    if not model_list:
        raise RuntimeError(
            "No LLM providers configured. "
            "Set at least GEMINI_API_KEY_1 in your .env file."
        )
    router = Router(
        model_list=model_list,
        
        fallbacks=[
    {"agentic": ["long_context", "fallback"]},
    {"json": ["agentic", "fallback"]},
    {"long_context": ["agentic", "fallback"]},
],
        num_retries=5,
        retry_after=15,  # seconds
        allowed_fails=4,  # fail threshold before marking provider unhealthy
        cooldown_time=100,  # seconds to wait before retrying an unhealthy provider
        # key rotation
        routing_strategy="least-busy",
        # track usage per key
        set_verbose=False,
    )
    return router

# Convenience call wrappers
async def llm_call(
    model: str,
    messages: list[dict],
    response_format: dict | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> str:
    """
    Unified async LLM call. Returns response text.
    model: "primary" | "fast" | "reasoning" | "fallback" | "fallback_q"
    """
    router = get_router()
    call_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        **kwargs,
    }
    if response_format:
        call_kwargs["response_format"] = response_format
    if temperature is not None:
        call_kwargs["temperature"] = temperature
    response = await router.acompletion(**call_kwargs)
    return response.choices[0].message.content

async def llm_json(
    model: str,
    messages: list[dict],
    max_tokens: int = 4096,
    **kwargs: Any,
) -> str:
    """Force JSON response format."""
    return await llm_call(
        model=model,
        messages=messages,
        response_format={"type": "json_object"},
        max_tokens=max_tokens,
        **kwargs,
    )