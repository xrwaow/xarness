"""Typed async Python client for the xarness host API.

One method per endpoint, httpx over the host's unix socket, an SSE reader
with reconnect support, and the protocol models as the only wire shapes.
The TUI is a pure client of this package; it is also the reference for the
later web client.

Typical use::

    client = await XarnessClient.connect_unix()      # auto-starts the host
    async for item in client.attach("my-session"):   # Snapshot, then Events
        ...
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import httpx
from pydantic import ValidationError

from . import protocol
from .protocol import (
    Command,
    CommandResult,
    Event,
    ServerInfo,
    ServerStats,
    SessionSummary,
    Snapshot,
)

# The quit check is the one request that must resolve fast and never retry:
# a wedged or dead host may delay a disconnect by at most this much.
QUIT_TIMEOUT = 1.0


def _session_path(name: str) -> str:
    """Quote a session name for a URL path.

    A subagent is ``<parent>/agent-N``; the slash must stay inside the
    ``{name:path}`` route parameter instead of splitting the path."""
    return quote(name, safe="")


async def ensure_host(timeout: float = 5.0) -> None:
    """Make sure a host process is running (spawning one if needed).

    Used by ``_request`` after a ConnectError: the host may have exited
    while nobody was attached."""
    from .host import connect_or_spawn
    await asyncio.to_thread(connect_or_spawn, timeout=timeout)


class ClientError(Exception):
    """The API returned an error (bad request, unknown session, …).

    Transport failures (``httpx.HTTPError``) are wrapped into this too, so
    callers catch one exception type; the SSE reader's reconnect loop is the
    one place that still needs the raw httpx error and reads it directly."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        # The HTTP status when the error came from a response (None for
        # transport failures); :attr:`permanent` is what callers test.
        self.status = status

    @property
    def permanent(self) -> bool:
        """Whether retrying is pointless: a 4xx that is not "busy, wait"."""
        return (
            self.status is not None
            and 400 <= self.status < 500
            and self.status != 429
        )


class XarnessClient:
    """Typed client for one host."""

    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def _send(
        self, request: httpx.Request, *, stream: bool,
    ) -> httpx.Response:
        """Send one built request, folding transport errors into ClientError.

        ``stream`` skips the wrap: the SSE reader owns its reconnect loop
        and needs the raw httpx error."""
        try:
            return await self._http.send(request, stream=stream)
        except httpx.HTTPError as exc:
            if stream:
                raise
            raise ClientError(str(exc) or type(exc).__name__) from exc

    async def _request(
        self, method: str, path: str, *, stream: bool = False, **kwargs: Any,
    ) -> httpx.Response:
        """Send one request; on a dead/unreachable socket, respawn the host
        and retry once.

        The host exits when nothing is active (grace) — a client sitting on
        a draft screen can outlive it, and the next request must
        transparently bring the host back instead of surfacing a raw
        ConnectError. ``stream=True`` connects here (unlike httpx.stream(),
        whose request only goes out at __aenter__), so the retry covers SSE
        too."""
        request = self._http.build_request(method, path, **kwargs)
        try:
            return await self._http.send(request, stream=stream)
        except httpx.ConnectError:
            await ensure_host()
            return await self._send(request, stream=stream)
        except httpx.HTTPError as exc:
            if stream:
                raise
            raise ClientError(str(exc) or type(exc).__name__) from exc

    @classmethod
    async def connect_unix(
        cls, socket_path: Path | None = None, *, spawn: bool = True,
        check_version: bool = True, spawn_cwd: Path | None = None,
    ) -> XarnessClient:
        """Connect over the host's unix socket, auto-starting the host.

        The protocol version is checked against /health; on a mismatch with
        no active sessions the stale host is shut down and respawned.
        ``check_version=False`` skips that guard — used by ``--kill``, which
        must reach a too-old host precisely to clear its sessions.
        ``spawn_cwd`` is where a newly spawned host runs (see
        :func:`xarness.host.connect_or_spawn`)."""
        from .host import SOCKET_PATH, connect_or_spawn
        if spawn:
            # connect_or_spawn forks/waits on subprocesses — blocking work
            # that must not stall the event loop this coroutine serves.
            await asyncio.to_thread(connect_or_spawn, cwd=spawn_cwd)
        path = socket_path or SOCKET_PATH
        http = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=str(path)),
            base_url="http://localhost",
            timeout=httpx.Timeout(10.0, read=None),
        )
        client = cls(http)
        info = await client.health()
        if check_version and info.protocol_version != protocol.PROTOCOL_VERSION:
            # An old host is still running from a previous build. With no
            # active sessions it is safe to replace it; otherwise tell the
            # user rather than killing their work.
            active = []
            try:
                active = await client.sessions(active=True)
            except ClientError:
                pass
            await http.aclose()
            if active:
                raise ClientError(
                    f"host speaks v{info.protocol_version}, this client speaks "
                    f"v{protocol.PROTOCOL_VERSION}; finish its {len(active)} active "
                    "session(s) and restart the host, or run `xarness --kill` "
                    "to close them"
                )
            from .host import stop_host
            await asyncio.to_thread(stop_host, info.pid, path)
            return await cls.connect_unix(socket_path, spawn=spawn)
        return client

    async def aclose(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------
    # meta

    async def health(self) -> ServerInfo:
        return await self._get("/v1/health", model=ServerInfo)

    async def stats(self) -> ServerStats:
        """The host's live stats — what a dashboard it does not run paints."""
        return await self._get("/v1/server/stats", model=ServerStats)

    async def enable_web(
        self, *, bind: str, port: int, token: str | None = None,
        replace: bool = False,
    ) -> protocol.WebInfo:
        """Add the browser listener to the running host, or retune it.

        Unix socket only: over TCP the token would be the gate handing out
        its own key."""
        return await self._put("/v1/server/web", {
            "bind": bind, "port": port, "token": token, "replace": replace,
        }, model=protocol.WebInfo)

    async def stop_host(self) -> protocol.StopResult:
        """Ask the host to shut down; every session stays saved on disk."""
        return await self._post(
            "/v1/server/stop", {}, model=protocol.StopResult,
        )

    async def config(self) -> protocol.ConfigInfo:
        return await self._get("/v1/config", model=protocol.ConfigInfo)

    async def set_default_profile(self, name: str) -> protocol.ConfigInfo:
        """Ask the host to persist the default model for future sessions."""
        return await self._put(
            "/v1/config/defaults", {"default_profile": name},
            model=protocol.ConfigInfo,
        )

    async def search_files(self, workspace: str, q: str) -> list[str]:
        return list(await self._get(
            "/v1/workspaces/files", params={"workspace": workspace, "q": q},
        ))

    async def workspace_refs(self, workspace: str) -> list[protocol.RefInfo]:
        return await self._get(
            "/v1/workspaces/refs", params={"workspace": workspace},
            model=protocol.RefInfo, many=True,
        )

    async def update_workspace_refs(
        self, workspace: str, path: str, add: bool,
    ) -> list[protocol.RefInfo]:
        return await self._post("/v1/workspaces/refs", {
            "workspace": workspace, "path": path, "add": add,
        }, model=protocol.RefInfo, many=True)

    @staticmethod
    def _diff_params(path: str | None, author: str | None) -> dict[str, str]:
        """The row-selecting query both /diff endpoints share (httpx would
        send an unset one as an empty string, not omit it)."""
        return {
            key: value for key, value in (("path", path), ("author", author))
            if value
        }

    async def workspace_diff(
        self, workspace: str, path: str | None = None,
        author: str | None = None, scope: protocol.DiffScope = "all",
    ) -> protocol.DiffInfo:
        """A workspace's pending changes with no session attached (a draft
        chat's /diff): tracking is per repo root."""
        return await self._get(
            "/v1/workspaces/diff",
            params={
                "workspace": workspace, "scope": scope,
                **self._diff_params(path, author),
            },
            model=protocol.DiffInfo,
        )

    async def _workspace_rebaseline(
        self, workspace: str, accept: bool,
    ) -> protocol.WorkspaceRebaselineResult:
        """A draft chat's /accept or /reject, with no session to attach to:
        tracking is per repo root."""
        return await self._post(
            "/v1/workspaces/accept" if accept else "/v1/workspaces/reject",
            {"workspace": workspace}, model=protocol.WorkspaceRebaselineResult,
        )

    async def workspace_accept(
        self, workspace: str,
    ) -> protocol.WorkspaceRebaselineResult:
        """Lock in the workspace's pending changes without creating a session."""
        return await self._workspace_rebaseline(workspace, accept=True)

    async def workspace_reject(
        self, workspace: str,
    ) -> protocol.WorkspaceRebaselineResult:
        """Discard the workspace's pending changes without creating a session."""
        return await self._workspace_rebaseline(workspace, accept=False)

    # ------------------------------------------------------------------
    # sessions

    async def sessions(
        self, *, active: bool | None = None, workspace: str | None = None,
        window: str | None = None,
    ) -> list[SessionSummary]:
        params: dict[str, Any] = {}
        if active is not None:
            params["active"] = str(active).lower()
        if workspace is not None:
            params["workspace"] = workspace
        if window is not None:
            params["range"] = window
        return await self._get(
            "/v1/sessions", params=params, model=SessionSummary, many=True,
        )

    async def session_summary(self, name: str) -> SessionSummary:
        """One session's listing row, with its own pending totals.

        Read-only: unlike :meth:`snapshot` it does not host a saved session,
        so a client can peek at a row (a hover, a status fetch) without
        turning it into an idle hosted one."""
        return await self._get(
            f"/v1/sessions/{_session_path(name)}/summary",
            model=SessionSummary,
        )

    async def create_session(
        self, request: protocol.CreateSessionRequest,
    ) -> SessionSummary:
        return await self._post(
            "/v1/sessions", request.model_dump(exclude_none=True),
            model=SessionSummary,
        )

    async def load_session(self, name: str) -> SessionSummary:
        return await self._post(
            f"/v1/sessions/{_session_path(name)}/load", {}, model=SessionSummary,
        )

    async def tools(self, name: str) -> protocol.ToolsInfo:
        return await self._get(
            f"/v1/sessions/{_session_path(name)}/tools",
            model=protocol.ToolsInfo,
        )

    async def message_page(
        self, name: str, *, window: str | None = None, slim: bool = False,
    ) -> protocol.MessagePage:
        """One page of history: ``window`` is a Python-style slice, e.g.
        ``[-40:]`` for the newest page (the default when omitted). Walk back
        by asking for ``[start-N:start]`` while ``has_more``. ``slim`` leaves
        the bodies for :meth:`message_body`."""
        params: dict[str, Any] = {"slim": str(slim).lower()}
        if window is not None:
            params["range"] = window
        return await self._get(
            f"/v1/sessions/{_session_path(name)}/messages", params=params,
            model=protocol.MessagePage,
        )

    async def message_body(
        self, name: str, index: int, *, content: bool = True,
    ) -> protocol.MessageBody:
        """One round's full text (see :meth:`Session.message_body`)."""
        return await self._get(
            f"/v1/sessions/{_session_path(name)}/messages/{index}",
            params={"content": str(content).lower()},
            model=protocol.MessageBody,
        )

    async def diff(
        self, name: str, path: str | None = None, author: str | None = None,
    ) -> protocol.DiffInfo:
        return await self._get(
            f"/v1/sessions/{_session_path(name)}/diff",
            params=self._diff_params(path, author) or None,
            model=protocol.DiffInfo,
        )

    async def upload_image(self, name: str, data: bytes, image_id: str) -> None:
        """Upload one image blob; the bare 201 has no body, and errors come
        back through the standard ``_json`` status check."""
        await self._request_json(
            "PUT",
            f"/v1/sessions/{_session_path(name)}/images/{image_id}",
            content=data,
            headers={"Content-Type": "application/octet-stream"},
        )

    async def delete_session(self, name: str) -> protocol.DeleteResult:
        return await self._request_json(
            "DELETE", f"/v1/sessions/{_session_path(name)}",
            model=protocol.DeleteResult,
        )

    async def unload_session(self, name: str) -> bool:
        """Stop hosting a session; its saved file is kept."""
        result = await self._post(
            f"/v1/sessions/{_session_path(name)}/unload", {}, model=protocol.DeleteResult,
        )
        return result.deleted

    async def quit_verdict(self, name: str) -> protocol.QuitVerdict:
        """Ask the host whether closing this client must offer the
        continue-headless choice.

        Deliberately not :meth:`_request`: that respawns a dead host on
        ConnectError, and quitting must never bring the host back just to ask
        whether it is fine to leave. The short timeout is for the same reason
        — a quit may not hang on a wedged host."""
        try:
            response = await self._http.get(
                f"/v1/sessions/{_session_path(name)}/quit", timeout=QUIT_TIMEOUT,
            )
        except httpx.HTTPError as exc:
            raise ClientError(str(exc) or type(exc).__name__) from exc
        return protocol.QuitVerdict.model_validate(self._json(response))

    # ------------------------------------------------------------------
    # commands

    async def command(self, name: str, command: Command) -> CommandResult:
        """Send one command; the reply goes only to this client."""
        return await self._post(
            f"/v1/sessions/{_session_path(name)}/commands",
            command.model_dump(),
            model=CommandResult,
        )

    # ------------------------------------------------------------------
    # attach: SSE with reconnect

    @asynccontextmanager
    async def _stream(self, path: str) -> AsyncIterator[httpx.Response]:
        """One SSE response, closed on every exit path."""
        response = await self._request(
            "GET", path, headers={"Accept": "text/event-stream"}, stream=True,
        )
        try:
            yield response
        finally:
            await response.aclose()

    async def _sse_items(
        self, path: str, snapshot_model: type[Any], event_adapter: Any, *,
        label: str, frame: str,
    ) -> AsyncIterator[Any]:
        """The snapshot frame, then the event frames of one SSE stream.

        Both host streams (a session's and the session list's) share this
        shape; only the models and the error wording differ. Unknown frame
        kinds are ignored (forward compatibility)."""
        async with self._stream(path) as response:
            if response.status_code != 200:
                raise ClientError(
                    f"{label} failed: HTTP {response.status_code}: "
                    f"{self._error_detail(response)}",
                    status=response.status_code,
                )
            async for kind, data in _read_sse(response):
                if kind == "snapshot":
                    yield snapshot_model.model_validate(data)
                elif kind == "event":
                    try:
                        yield event_adapter.validate_python(data)
                    except ValidationError as exc:
                        raise ClientError(
                            f"invalid {frame} frame: {exc}",
                        ) from None

    async def attach(
        self, name: str, *, window: str | None = None, slim: bool = False,
    ) -> AsyncIterator[Snapshot | Event]:
        """Yield a Snapshot, then live Events from one stream connection.

        Every attach starts from a fresh Snapshot; ``window`` selects its
        history slice (a Python-style range, e.g. ``[-40:]``). Omitted, the
        whole transcript is sent (the TUI's attach). ``slim`` drops tool
        bodies and truncates reasoning (rows hydrate on demand).
        Transport and API errors propagate: the caller owns reconnection."""
        path = f"/v1/sessions/{_session_path(name)}/events"
        params: dict[str, str] = {}
        if window is not None:
            params["range"] = window
        if slim:
            params["slim"] = "true"
        if params:
            path = f"{path}?{urlencode(params)}"
        async for item in self._sse_items(
            path, Snapshot, protocol.EVENT_ADAPTER,
            label="attach", frame="event",
        ):
            yield item

    async def watch_sessions(
        self,
    ) -> AsyncIterator[protocol.SessionsSnapshot | protocol.SessionsEvent]:
        """Yield the session list snapshot, then its deltas.

        The host-wide counterpart of :meth:`attach` for the home screen and
        the /sessions picker. Transport and API errors propagate: the caller
        owns reconnection (a reconnect always gets a fresh snapshot)."""
        async for item in self._sse_items(
            "/v1/events", protocol.SessionsSnapshot,
            protocol.SESSIONS_EVENT_ADAPTER,
            label="session stream", frame="session event",
        ):
            yield item

    # ------------------------------------------------------------------
    # plumbing

    async def _get(
        self, path: str, params: dict[str, Any] | None = None, *,
        model: type[Any] | None = None, many: bool = False,
    ) -> Any:
        return await self._request_json(
            "GET", path, params=params, model=model, many=many,
        )

    async def _post(
        self, path: str, body: dict[str, Any], *,
        model: type[Any] | None = None, many: bool = False,
    ) -> Any:
        return await self._request_json(
            "POST", path, json=body, model=model, many=many,
        )

    async def _put(
        self, path: str, body: dict[str, Any], *,
        model: type[Any] | None = None, many: bool = False,
    ) -> Any:
        return await self._request_json(
            "PUT", path, json=body, model=model, many=many,
        )

    async def _request_json(
        self, method: str, path: str, *,
        model: type[Any] | None = None, many: bool = False, **kwargs: Any,
    ) -> Any:
        """One typed request: send, check the status, optionally validate."""
        data = self._json(await self._request(method, path, **kwargs))
        if model is None:
            return data
        return [model.model_validate(item) for item in data] if many \
            else model.model_validate(data)

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        """The API's ``detail`` for an error response, else the raw body.

        A 422 carries FastAPI's validation list, which stringifies into one
        unreadable blob; fold it into the offending field paths and their
        messages instead — that is what tells a stale host from a real bug."""
        try:
            detail = response.json().get("detail", response.text)
        except Exception:  # noqa: BLE001 - non-JSON body falls back to raw text
            return response.text
        if isinstance(detail, list):
            parts = []
            for item in detail:
                if not isinstance(item, dict):
                    parts.append(str(item))
                    continue
                location = ".".join(str(part) for part in item.get("loc") or ())
                message = str(item.get("msg") or item)
                parts.append(f"{location}: {message}" if location else message)
            return "; ".join(parts) or response.text
        return str(detail)

    @classmethod
    def _json(cls, response: httpx.Response) -> Any:
        if response.status_code >= 400:
            raise ClientError(
                f"HTTP {response.status_code}: {cls._error_detail(response)}",
                status=response.status_code,
            )
        # A success response may have no body at all (the image upload's
        # bare 201); that is not JSON, so return None rather than parsing.
        if not response.content:
            return None
        return response.json()


async def _read_sse(response: httpx.Response) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Minimal SSE parser: yields (event_kind, json_data) pairs."""
    event_kind = "event"
    data_lines: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data_lines:
                yield event_kind, json.loads("\n".join(data_lines))
                event_kind = "event"
                data_lines = []
            continue
        if line.startswith("event:"):
            event_kind = line[len("event:"):].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
