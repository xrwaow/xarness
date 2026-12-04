"""Tests for provider fact probing: /models fields, llama.cpp /props and the
resolve helper. No network (mock transport)."""

import asyncio

import httpx

from xarness import probe
from xarness.config import DEFAULT_CONTEXT, CotStrength, ProviderProfile
from xarness.probe import ModelFacts, peek, probe_profile, resolve_max_context


def _profile(base_url="https://api.example.test/v1", model_id="vendor/model-x"):
    return ProviderProfile(base_url=base_url, api_key_env=None, model_id=model_id)


def _probe(profile, responses: dict[str, object]) -> ModelFacts:
    """Probe ``profile`` against canned bodies: a URL suffix → a JSON payload
    (or a bare status int); anything else 404s. Clears the cache first, so
    every case is isolated."""
    probe._FACTS.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        for path, payload in responses.items():
            if str(request.url).endswith(path):
                if isinstance(payload, int):
                    return httpx.Response(payload)
                return httpx.Response(200, json=payload)
        return httpx.Response(404)

    return asyncio.run(
        probe_profile(profile, transport=httpx.MockTransport(handler)),
    )


def test_vllm_style_models_field() -> None:
    facts = _probe(_profile(model_id="m"), {
        "/models": {"data": [{"id": "m", "max_model_len": 65536}]},
    })
    assert facts.context_length == 65536
    assert peek(_profile(model_id="m")).context_length == 65536


def test_openrouter_reasoning_block() -> None:
    facts = _probe(_profile(base_url="https://openrouter.ai/api/v1"), {
        "/models": {"data": [{
            "id": "vendor/model-x",
            "context_length": 400_000,
            "supported_parameters": ["reasoning_effort"],
            "reasoning": {"supported_efforts": ["high", "medium", "low"]},
        }]},
    })
    assert facts.context_length == 400_000
    assert facts.efforts == ["high", "medium", "low"]


def test_llamacpp_props_loaded_window_wins() -> None:
    """The loaded window (props) beats the trained ceiling (/models meta)."""
    facts = _probe(_profile(model_id="qwen"), {
        "/models": {"data": [{"id": "qwen", "meta": {"n_ctx_train": 262144}}]},
        "/props": {"default_generation_settings": {"n_ctx": 32768}},
    })
    assert facts.context_length == 32768


def test_props_effort_unsupported_means_no_efforts() -> None:
    facts = _probe(_profile(model_id="qwen"), {
        "/models": {"data": [{"id": "qwen", "max_model_len": 4096}]},
        "/props": {
            "default_generation_settings": {"n_ctx": 4096},
            "chat_template_caps": {"supports_reasoning_effort": False},
        },
    })
    assert facts.efforts == []


def test_probe_failure_yields_no_facts() -> None:
    facts = _probe(_profile(), {})
    assert facts.context_length is None
    assert facts.efforts is None


def test_refresh_refetches_instead_of_recalling() -> None:
    """A model switch re-fetches: only a plain probe trusts the cache."""
    window = [4096]
    probe._FACTS.clear()
    transport = httpx.MockTransport(lambda request: httpx.Response(
        200, json={"data": [{"id": "m", "max_model_len": window[0]}]},
    ))
    lengths = []
    for refresh in (False, False, True):
        if refresh:
            window[0] = 8192
        lengths.append(asyncio.run(
            probe_profile(_profile(model_id="m"), transport=transport, refresh=refresh),
        ).context_length)
    assert lengths == [4096, 4096, 8192]


def test_resolve_max_context() -> None:
    explicit = _profile().model_copy(update={"max_context": 32_000})
    assert resolve_max_context(explicit, ModelFacts(context_length=999)) == 32_000
    auto = _profile().model_copy(update={"max_context": "auto"})
    assert resolve_max_context(auto, ModelFacts(context_length=65536)) == 65536
    assert resolve_max_context(auto, None) == DEFAULT_CONTEXT
    assert resolve_max_context(auto, ModelFacts()) == DEFAULT_CONTEXT


def test_auto_profile_sends_no_effort() -> None:
    """An auto-effort profile puts no reasoning_effort in the payload; an
    explicit level still goes out."""
    from xarness.client import ChatClient

    profile = _profile().model_copy(update={"cot_strength": CotStrength.AUTO})
    assert "reasoning_effort" not in ChatClient(profile, None).build_payload([])
    profile = _profile().model_copy(update={"cot_strength": CotStrength.HIGH})
    assert ChatClient(profile, None).build_payload([])["reasoning_effort"] == "high"
