"""Provider model facts: context length and reasoning-effort levels.

One best-effort probe per (base_url, model_id), cached for the process's
lifetime (:func:`peek` reads it synchronously); failures are swallowed and
callers fall back to the config defaults. ``GET {base}/models`` gives vLLM's
``max_model_len``, LM Studio's ``loaded_context_length``, OpenRouter/Groq's
``context_length`` and OpenRouter's ``reasoning.supported_efforts``;
``GET {root}/props`` (llama.cpp, ``root`` = base minus ``/v1``) gives the
*loaded* window (which beats the trained ceiling) and may veto the effort
parameter via ``chat_template_caps.supports_reasoning_effort``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from .config import DEFAULT_CONTEXT, ProviderProfile

LOG = logging.getLogger(__name__)
_TIMEOUT = httpx.Timeout(5.0)


@dataclass
class ModelFacts:
    context_length: int | None = None
    # None = not advertised (a specific level is never sent); [] = the
    # endpoint takes no effort parameter at all.
    efforts: list[str] | None = None


_FACTS: dict[tuple[str, str], ModelFacts] = {}  # process-wide; peek() reads it


def peek(profile: ProviderProfile) -> ModelFacts | None:
    """The cached facts for a profile, or None (never probes)."""
    return _FACTS.get((profile.base_url, profile.model_id))


def resolve_max_context(profile: ProviderProfile, facts: ModelFacts | None) -> int:
    """The config number, or the probed one for ``max_context: "auto"``."""
    if isinstance(profile.max_context, int):
        return profile.max_context
    return (facts.context_length if facts else None) or DEFAULT_CONTEXT


def _first_int(*values: object) -> int | None:
    """The first value that is a positive int."""
    return next((v for v in values if isinstance(v, int) and v > 0), None)


def _merge_models(facts: ModelFacts, data: object, model_id: str) -> None:
    entries = data.get("data", []) if isinstance(data, dict) else data
    entries = [e for e in entries if isinstance(e, dict)]
    short = model_id.rsplit("/", 1)[-1]
    entry = next((e for e in entries if e.get("id") in (model_id, short)), None)
    if entry is None and len(entries) == 1:
        entry = entries[0]  # single-model server (llama.cpp, vLLM)
    if entry is None:
        return
    facts.context_length = _first_int(
        entry.get("max_model_len"),          # vLLM
        entry.get("loaded_context_length"),  # LM Studio
        entry.get("context_length"),         # OpenRouter, Groq
        (entry.get("top_provider") or {}).get("context_length"),
    )
    reasoning = entry.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("supported_efforts"), list):
        facts.efforts = [str(level) for level in reasoning["supported_efforts"]]


def _merge_props(facts: ModelFacts, data: object) -> None:
    if not isinstance(data, dict):
        return
    facts.context_length = _first_int(
        (data.get("default_generation_settings") or {}).get("n_ctx"),
        data.get("n_ctx"),
    ) or facts.context_length
    caps = data.get("chat_template_caps")
    if isinstance(caps, dict) and caps.get("supports_reasoning_effort") is False:
        facts.efforts = []


async def probe_profile(
    profile: ProviderProfile, api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None, refresh: bool = False,
) -> ModelFacts:
    """Probe (or recall) the facts for one profile; never raises.

    ``refresh`` re-fetches instead of trusting the cache: a model re-selected
    mid-session may have been reloaded at a different window."""
    key = (profile.base_url, profile.model_id)
    if key in _FACTS and not refresh:
        return _FACTS[key]
    facts = ModelFacts()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    base = profile.base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT, transport=transport) as http:
            models = await http.get(f"{base}/models", headers=headers)
            if models.status_code == 200:
                _merge_models(facts, models.json(), profile.model_id)
            props = await http.get(f"{base.removesuffix('/v1')}/props", headers=headers)
            if props.status_code == 200:
                _merge_props(facts, props.json())
    except (httpx.HTTPError, OSError, ValueError) as exc:
        LOG.debug("model probe failed for %s: %s", profile.model_id, exc)
    _FACTS[key] = facts
    return facts
