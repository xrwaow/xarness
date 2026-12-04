"""Tests for the ChatClient stream: transient connection failures are
retried before any tokens arrive; server responses and mid-stream drops are
not. Uses a custom httpx transport — no network."""

import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from xarness.client import ChatClient
from xarness.config import CotStrength, ProviderProfile
from xarness.protocol import (
    ContentDelta,
    ProcessingStarted,
    RoundComplete,
    StreamError,
    Usage,
)

PROFILE = ProviderProfile(
    base_url="https://api.example.test/v1", api_key_env=None,
    model_id="test-model",
    max_context=1000,
    cot_strength=CotStrength.MEDIUM,
)

SSE_BODY = (
    b'data: {"choices": [{"delta": {"content": "hello"}}]}\n\n'
    b'data: {"usage": {"prompt_tokens": 3, "completion_tokens": 2}}\n\n'
    b"data: [DONE]\n\n"
)


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    import xarness.client as client_module

    monkeypatch.setattr(client_module, "_RETRY_BACKOFF", 0.0)


class FlakyTransport(httpx.AsyncBaseTransport):
    """Drops the first ``failures`` connection attempts, then answers with a
    normal SSE stream."""

    def __init__(self, failures: int = 1) -> None:
        self.failures = failures
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= self.failures:
            raise httpx.ConnectError("connection reset by peer", request=request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=SSE_BODY
        )


class MidStreamDropTransport(httpx.AsyncBaseTransport):
    """Streams one delta, then the connection dies mid-response."""

    def __init__(self) -> None:
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1

        async def body() -> AsyncIterator[bytes]:
            yield b'data: {"choices": [{"delta": {"content": "partial"}}]}\n\n'
            raise httpx.ReadError("connection dropped mid-stream", request=request)

        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=body()
        )


class StatusTransport(httpx.AsyncBaseTransport):
    """Always answers with a real HTTP error status."""

    def __init__(self, status: int = 500) -> None:
        self.status = status
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return httpx.Response(self.status, text="server exploded")


def _client(transport: httpx.AsyncBaseTransport) -> ChatClient:
    return ChatClient(PROFILE, "key", transport=transport)


async def _drain(stream) -> list:
    return [event async for event in stream]


def test_transient_connect_error_is_retried() -> None:
    transport = FlakyTransport(failures=1)
    events = asyncio.run(_drain(_client(transport).stream([{"role": "user", "content": "hi"}])))

    assert transport.calls == 2  # one drop, one retry
    assert isinstance(events[0], ProcessingStarted)
    assert isinstance(events[-1], RoundComplete)
    assert events[-1].usage == Usage(input_tokens=3, output_tokens=2)
    assert any(isinstance(e, ContentDelta) and e.text == "hello" for e in events)


def test_persistent_failures_end_in_stream_error() -> None:
    transport = FlakyTransport(failures=99)
    events = asyncio.run(_drain(_client(transport).stream([{"role": "user", "content": "hi"}])))

    assert transport.calls == 3  # the configured attempt count, then give up
    assert isinstance(events[-1], StreamError)
    assert "connection reset" in events[-1].message


def test_http_error_response_is_not_retried() -> None:
    transport = StatusTransport(500)
    events = asyncio.run(_drain(_client(transport).stream([{"role": "user", "content": "hi"}])))

    assert transport.calls == 1  # a real server response is never retried
    assert isinstance(events[-1], StreamError)
    assert "HTTP 500" in events[-1].message


def test_client_error_response_is_not_retried() -> None:
    transport = StatusTransport(401)
    events = asyncio.run(_drain(_client(transport).stream([{"role": "user", "content": "hi"}])))

    assert transport.calls == 1
    assert isinstance(events[-1], StreamError)
    assert "HTTP 401" in events[-1].message


def test_midstream_drop_is_not_retried() -> None:
    transport = MidStreamDropTransport()
    events = asyncio.run(_drain(_client(transport).stream([{"role": "user", "content": "hi"}])))

    assert transport.calls == 1  # a partial answer can never be replayed
    assert isinstance(events[-1], StreamError)
    assert any(isinstance(e, ContentDelta) for e in events)  # tokens did arrive


def test_quit_verdict_never_respawns_the_host() -> None:
    """Quitting must not bring a dead host back just to ask whether it is
    ok to leave: no respawn, no retry, and a short timeout."""
    from xarness import clientlib
    from xarness.protocol import QuitVerdict

    calls: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200, json=QuitVerdict(ask=True, state="running").model_dump(),
        )

    spawned: list[int] = []

    async def fake_ensure_host(timeout: float = 5.0) -> None:
        spawned.append(1)

    async def go():
        client = clientlib.XarnessClient(httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler),
        ))
        original = clientlib.ensure_host
        clientlib.ensure_host = fake_ensure_host
        try:
            verdict = await client.quit_verdict("s1")
        finally:
            clientlib.ensure_host = original
        await client.aclose()
        return verdict

    verdict = asyncio.run(go())
    assert verdict.ask is True and verdict.state == "running"
    assert len(calls) == 1
    assert calls[0].url.path == "/v1/sessions/s1/quit"
    assert spawned == []


def test_subagent_session_names_are_quoted_in_urls() -> None:
    """A child is ``<parent-uuid>/agent-N``; the slash must stay inside the
    route parameter (``{name:path}``) instead of splitting the path."""
    from xarness import clientlib
    from xarness.protocol import SessionSummary

    calls: list[httpx.Request] = []
    parent = "550e8400e29b41d4a716446655440000"
    child = f"{parent}/agent-1"

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200, json=SessionSummary(name=child).model_dump(),
        )

    async def go():
        client = clientlib.XarnessClient(httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler),
        ))
        try:
            await client.load_session(child)
        finally:
            await client.aclose()

    asyncio.run(go())
    assert calls[0].url.raw_path == (
        f"/v1/sessions/{parent}%2Fagent-1/load".encode()
    )


def test_quit_verdict_transport_error_is_a_client_error() -> None:
    """A dead socket surfaces as ClientError (the TUI treats it as "no
    verdict" and quits), never as a raw httpx error or a respawn."""
    from xarness import clientlib

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no socket", request=request)

    spawned: list[int] = []

    async def fake_ensure_host(timeout: float = 5.0) -> None:
        spawned.append(1)

    async def go():
        client = clientlib.XarnessClient(httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler),
        ))
        original = clientlib.ensure_host
        clientlib.ensure_host = fake_ensure_host
        try:
            with pytest.raises(clientlib.ClientError):
                await client.quit_verdict("s1")
        finally:
            clientlib.ensure_host = original
        await client.aclose()

    asyncio.run(go())
    assert spawned == []


def test_connect_error_respawns_host_and_retries() -> None:
    """A request hitting a dead socket respawns the host and retries once
    (a client idle on the draft screen outlives the host's grace exit) —
    no raw httpx.ConnectError reaches the caller."""
    import httpx

    from xarness import clientlib

    attempts: list[int] = []
    spawned: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("[Errno 2] No such file or directory")
        return httpx.Response(200, json=[])

    async def fake_ensure_host(timeout: float = 5.0) -> None:
        spawned.append(1)

    async def go():
        client = clientlib.XarnessClient(
            httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler))
        )
        original = clientlib.ensure_host
        clientlib.ensure_host = fake_ensure_host
        try:
            sessions = await client.sessions()
        finally:
            clientlib.ensure_host = original
        await client.aclose()
        return sessions, attempts, spawned

    sessions, attempts, spawned = asyncio.run(go())
    assert sessions == []
    assert len(attempts) == 2
    assert spawned == [1]


def test_validation_error_is_reported_as_readable_fields() -> None:
    """A 422 from an out-of-date host must say which field is wrong, not
    dump FastAPI's list of dicts into the modal."""
    from xarness import clientlib

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json={"detail": [
            {"type": "string_type", "loc": ["body", "add_mcp_server", "command"],
             "msg": "Input should be a valid string", "input": None},
            {"type": "extra_forbidden", "loc": ["body", "add_mcp_server", "url"],
             "msg": "Extra inputs are not permitted",
             "input": "https://mcp.exa.ai/mcp"},
        ]})

    async def go():
        client = clientlib.XarnessClient(httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler),
        ))
        try:
            await client.sessions()
        except clientlib.ClientError as exc:
            return exc
        finally:
            await client.aclose()
        raise AssertionError("no error raised")

    error = asyncio.run(go())
    text = str(error)
    assert error.status == 422
    assert "body.add_mcp_server.command: Input should be a valid string" in text
    assert "body.add_mcp_server.url: Extra inputs are not permitted" in text
    assert "[{" not in text


def test_auto_effort_is_omitted() -> None:
    for strength in (CotStrength.AUTO, CotStrength.OFF):
        profile = PROFILE.model_copy(update={"cot_strength": strength})
        payload = ChatClient(profile, "key", transport=FlakyTransport(0)).build_payload([])
        assert "reasoning_effort" not in payload


def test_allow_fallbacks_rides_on_provider_routing() -> None:
    build = ChatClient(PROFILE, "key", transport=FlakyTransport(0)).build_payload
    assert "provider" not in build([])  # no routing configured: nothing sent
    profile = PROFILE.model_copy(update={
        "provider": {"order": ["alpha"]}, "allow_fallbacks": True,
    })
    payload = ChatClient(profile, "key", transport=FlakyTransport(0)).build_payload([])
    assert payload["provider"] == {"allow_fallbacks": True, "order": ["alpha"]}
    # The config's own allow_fallbacks wins over the field default.
    profile = profile.model_copy(update={"provider": {"allow_fallbacks": False}})
    payload = ChatClient(profile, "key", transport=FlakyTransport(0)).build_payload([])
    assert payload["provider"] == {"allow_fallbacks": False}
