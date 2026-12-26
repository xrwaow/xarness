"""The host service: owns sessions and serves the FastAPI app.

One host owns many :class:`~xarness.session.Session` objects. It serves the
API on a unix socket under the xarness data dir (mode 0600 in a 0700
directory), and ``--web`` adds a TCP listener for the browser UI.

**Lifecycle.** The host auto-starts (detached, survives the TUI) when the
first client needs it. It exits once no session is running, compacting, or
waiting on an ask — attached clients do not count — after a short grace
period. ``xarness --server`` runs it in the foreground in persistent mode
(never exits on its own); with a terminal it opens the live dashboard, and
piped it prints the stats.

The process side of that — spawning, attaching, the dashboard and the
``python -m xarness.host`` entrypoint — lives at the bottom of this module.
"""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__, protocol, session_store
from .config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    CotStrength,
    PresetSettings,
    SandboxSettings,
    SectionedConfig,
    ensure_config,
    load_sectioned,
    resolve_api_key,
    save_preferences,
)
from .errors import SessionError, SessionNotFound
from .gitwork import ChildTurn, GitWorktreeError
from .probe import peek, probe_profile, resolve_max_context
from .protocol import ServerInfo, ServerStats, SessionSummary
from .sandbox import SandboxConfig, SandboxRuntime, ref_infos
from .session import Session, SessionParts
from .tools import report_tool_usage
from .util import Coalescer, parse_range, same_path, utcnow_iso as _utcnow
from .workspace import (
    WorkspaceState,
    change_workspace_ref,
    has_workspace_state,
    load_workspace_defaults,
    load_workspace_refs,
    open_workspace,
)

LOG = logging.getLogger(__name__)

HOST_DIR = Path("~/.local/share/xarness").expanduser()
SOCKET_PATH = HOST_DIR / "host.sock"
LOCK_PATH = HOST_DIR / "host.lock"

# How long the host lingers with no active session before exiting
# (auto-started hosts only; a foreground --server host is persistent).
GRACE_SECONDS = 5.0
# How long a fully idle session stays hosted before eviction. Evicting on
# every idle makes the next turn pay a full load (state read + tracking
# rebind + sandbox build) and kills the persistent shell; a short TTL keeps
# warm sessions cheap while still releasing resources. Override with
# XARNESS_IDLE_TTL_SECONDS (0 evicts immediately, as tests expect).
IDLE_TTL_SECONDS = 120.0


def _idle_ttl() -> float:
    return float(os.environ.get("XARNESS_IDLE_TTL_SECONDS", IDLE_TTL_SECONDS))

# How often the reaper wakes to evict inactive sessions and check for
# shutdown. Small enough that an idle session leaves promptly, cheap enough
# that the scan (one dict of sessions) never shows up in a profile.
REAP_INTERVAL_SECONDS = 0.25
# How often the attached dashboard re-reads a host it does not run: the
# stats cross the unix socket, so it polls instead of reading objects.
DASHBOARD_POLL_SECONDS = 0.5
# Trailing debounce for the cached session-list diff totals: a turn can run
# several mutating tools in a row, and one workspace snapshot/diff answers
# for every session in that repo.
STATS_DEBOUNCE_SECONDS = 0.4
# How long one pending diff answers for a saved session's own total. The
# listing never computes these; a hover fetches one session's row, and this
# cache keeps sweeping across several saved rows of one repo (or re-hovering)
# from running one worktree snapshot each time.
SAVED_STATS_TTL_SECONDS = 5.0

# Seconds a client waits for a freshly spawned host's socket to appear.
SPAWN_TIMEOUT = 15.0
# How often those waits re-check. A socket appears as soon as uvicorn
# binds (milliseconds), so a coarse sleep only adds latency to every
# client's first command; the check itself is one connect() to a path
# that usually does not exist yet.
SOCKET_POLL_SECONDS = 0.01

# Defaults for the browser-facing listener (``xarness --web``). Loopback by
# default: reaching the agent's shell from the network is a deliberate choice.
DEFAULT_WEB_HOST = "127.0.0.1"
DEFAULT_WEB_PORT = 8765


# Sentinel pushed onto SSE queues on shutdown so streaming responses return.
STREAM_CLOSE = object()


@dataclass(frozen=True)
class WebListen:
    """The TCP listener ``xarness --web`` adds beside the unix socket.

    ``token`` gates the ``/v1`` routes of that listener only; the unix-socket
    app the TUI uses never checks one."""

    bind: str = DEFAULT_WEB_HOST
    port: int = DEFAULT_WEB_PORT
    token: str | None = None

    @property
    def loopback(self) -> bool:
        return self.bind in ("127.0.0.1", "localhost", "::1")


class Host:
    """Owns sessions and the unix-socket listener."""

    # The dashboard's cue that this object is not this process's own host
    # (see :class:`AttachedHost`).
    attached = False

    def __init__(
        self,
        *,
        persistent: bool = False,
        config_path: Path = DEFAULT_CONFIG_PATH,
        unix_socket: Path = SOCKET_PATH,
    ) -> None:
        self.persistent = persistent
        self.config_path = config_path
        # Reads open the database read-only (they neither create nor migrate
        # it), so bring an existing one up to date before the first listing
        # queries the new columns.
        session_store.migrate()
        # A directly spawned host or --server must not fail on first run.
        try:
            ensure_config(config_path)
        except ConfigError:
            pass
        self.unix_socket = unix_socket
        self.sessions: dict[str, Session] = {}
        # One tracked state per repo root, shared by every session in it.
        self._workspace_states: dict[Path, WorkspaceState] = {}
        # One lock per session name: concurrent loads of the same saved
        # session (e.g. GET snapshot + GET events) must yield one Session.
        self._load_locks: dict[str, asyncio.Lock] = {}
        # Per-parent subagent counter, seeded from the stored names when the
        # parent first spawns in this host (so numbering survives replays).
        self._sub_counts: dict[str, int] = {}
        # Serializes the workspace map (opening a workspace takes awaits).
        self._workspace_lock = asyncio.Lock()
        self._started_at = time.monotonic()
        self._started_at_wall = _utcnow()
        self._shutdown_event = asyncio.Event()
        # The uvicorn servers this host owns, keyed by name, and the tasks
        # this host is itself stopping (a listener exiting unbidden sets
        # _shutdown_event instead).
        self._listeners: dict[str, tuple[Any, asyncio.Task[None]]] = {}
        self._stopping: set[asyncio.Task[None]] = set()
        self._listener_lock = asyncio.Lock()
        # The browser listener, when one is up: host state rather than a
        # `serve` argument, because `--web` can add it to a running host.
        self.web: WebListen | None = None
        # The one background loop that evicts inactive sessions and decides
        # when a non-persistent host may exit (see _reap).
        self._reaper: asyncio.Task[None] | None = None
        # The once-only background probe of "auto" config profiles.
        self._config_probe_task: asyncio.Task[None] | None = None
        # GET /v1/events subscribers: one queue per connected client. The
        # session list is pushed, not polled, so another session's state
        # reaches the UI as it changes.
        self._watchers: list[asyncio.Queue[Any]] = []
        # One trailing debouncer per workspace state (see _schedule_stats).
        self._stats_coalescers: dict[int, Coalescer] = {}
        # Repo root -> (monotonic time, diff) for the per-session summaries of
        # saved (unhosted) sessions. Short-lived on purpose: see
        # SAVED_STATS_TTL_SECONDS.
        self._saved_stats: dict[str, tuple[float, protocol.DiffInfo]] = {}

    # ------------------------------------------------------------------
    # session construction (config + workspace + sandbox)

    async def open_workspace(
        self, workspace: Path, *, allow_init: bool = True,
        persist: bool = True,
    ) -> WorkspaceState | None:
        """The tracked state of ``workspace``'s repo root, opened once and
        shared by every agent in it. None when it cannot be tracked."""
        root = workspace.resolve()
        async with self._workspace_lock:
            existing = self._workspace_states.get(root)
            if existing is None:
                opened = await open_workspace(
                    root, allow_init=allow_init, persist=persist,
                )
                if opened is None:
                    return None
                existing = self._workspace_states.setdefault(opened.root, opened)
                # A session opened on a repo subdirectory resolves to the repo
                # root's state: alias the key so it is not opened a second time
                # (a second open would re-read the row and redo the snapshot).
                self._workspace_states[root] = existing
            if persist:
                existing.enable_persistence()
            return existing

    def _workspace_last_used(self, workspace: Path) -> tuple[str | None, str | None]:
        """The most recently used (model, sandbox) among the saved sessions
        of this directory — the workspace's last choice. Reads only the
        small meta block, never the full conversation."""
        best = None
        for meta in session_store.load_metas().values():
            if not same_path(meta.workspace, workspace):
                continue
            if best is None or (meta.updated_at or "") > (best.updated_at or ""):
                best = meta
        return (best.model, best.sandbox) if best else (None, None)

    def _resolve_profile(
        self, request: protocol.CreateSessionRequest, sectioned: SectionedConfig,
        ws: Path, *,
        defaults: protocol.SessionDefaults | None = None,
    ) -> tuple[PresetSettings | None, str, ProviderProfile, str, SandboxSettings]:
        """The model/sandbox a session starts on.

        Precedence: explicit request (or explicitly named preset) > the
        workspace defaults (the last active session's settings) > preset >
        the legacy most-recently-saved meta fallback. ``defaults`` is None
        when resuming a saved session, which keeps its own recorded settings."""
        preset = sectioned.presets.get(request.preset or sectioned.default_preset)
        stored = defaults
        last_model, last_sandbox = self._workspace_last_used(ws)

        def choose(required, remembered, fallback, last, resolve):
            if required:
                return required
            if remembered:
                try:
                    resolve(remembered)
                    return remembered
                except ConfigError:
                    LOG.warning(
                        "ignoring workspace default %r: not in the config",
                        remembered,
                    )
            return fallback or last

        explicit = request.preset is not None
        model_name = choose(
            request.model or (preset.model if explicit and preset else None),
            stored.model if stored else None,
            preset.model if preset else None, last_model,
            sectioned.resolve_model,
        )
        sandbox_name = choose(
            request.sandbox or (preset.sandbox if explicit and preset else None),
            stored.sandbox if stored else None,
            preset.sandbox if preset else None, last_sandbox,
            sectioned.resolve_sandbox,
        )
        try:
            profile_name, profile = sectioned.resolve_model(model_name)
            sandbox_key, settings = sectioned.resolve_sandbox(sandbox_name)
        except ConfigError as exc:
            raise SessionError(str(exc)) from exc
        # Effort and container mode ride along only when the record came with
        # the model/sandbox this session actually resolved to.
        effort = request.cot_strength or (
            stored.cot_strength if stored and request.model is None
            and (stored.model is None or model_name == stored.model) else None
        )
        if effort:
            try:
                profile = profile.model_copy(
                    update={"cot_strength": CotStrength(effort)})
            except ValueError:
                raise SessionError(
                    f"unknown reasoning effort: {effort!r}"
                ) from None
        if (
            stored and stored.use_sandbox is not None
            and request.use_sandbox is None and request.sandbox is None
            and request.preset is None
            and (stored.sandbox is None or sandbox_key == stored.sandbox)
        ):
            settings = settings.model_copy(
                update={"use_sandbox": stored.use_sandbox},
            )
        return preset, profile_name, profile, sandbox_key, settings

    @staticmethod
    def _subagent_model(
        preset_settings: PresetSettings | None, profile_name: str,
    ) -> str:
        """Which model this session's subagents run. "same" borrows the
        spawning agent's model (an override may have picked another one);
        unset falls back to the preset's own model, which is usually what
        the parent resolved to anyway."""
        subagent_model = preset_settings.subagent_model if preset_settings else None
        if subagent_model == "same":
            return profile_name
        if subagent_model is None:
            return (
                preset_settings.model if preset_settings and preset_settings.model
                else profile_name
            )
        return subagent_model

    async def _open_tracking(
        self, ws: Path, settings: SandboxSettings,
        request: protocol.CreateSessionRequest,
    ) -> WorkspaceState | None:
        """The workspace's tracked state, or None when tracking is off or
        the workspace cannot be snapshotted (best-effort: the chat still
        works without /diff and /undo)."""
        if not settings.enable_tracking:
            return None
        try:
            return await self.open_workspace(
                ws, allow_init=not request.no_init_repo,
                # A draft is a chat in the same workspace: its /diff, /accept
                # and /reject act on the workspace's real tracked state, so it
                # opens (and may write) the saved row like any other session.
                # Only --no-session stays memory-only.
                persist=not request.no_session,
            )
        except (GitWorktreeError, OSError) as exc:
            LOG.warning("change tracking off for %s: %s", ws, exc)
            return None

    async def _build_parts(
        self,
        request: protocol.CreateSessionRequest,
        *,
        saved_sandbox_name: str | None = None,
        saved_sandbox_settings: SandboxSettings | None = None,
        inherit_defaults: bool = True,
    ) -> SessionParts:
        """Everything Session needs, from the sectioned config."""
        try:
            sectioned = load_sectioned(self.config_path)
        except ConfigError as exc:
            raise SessionError(str(exc)) from exc
        ws = Path(request.workspace).expanduser().resolve() \
            if request.workspace else Path.cwd()
        if not ws.exists():
            # A new workspace is a fine thing to start a session on: create
            # it (mkdir -p) instead of refusing — a failed mkdir surfaces as
            # the session-start error, so permission problems still show.
            try:
                ws.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise SessionError(
                    f"workspace does not exist and could not be created "
                    f"({exc}): {ws}"
                ) from None

        preset_settings, profile_name, profile, sandbox_key, settings = (
            self._resolve_profile(
                request, sectioned, ws,
                defaults=load_workspace_defaults(ws) if inherit_defaults else None,
            ))
        # An existing session keeps the sandbox state it was saved with
        # (its /sandbox and /filter choices), not a fresh resolution.
        # Workspace refs are NEVER baked into the settings: they are per
        # workspace, passed separately, and merged when the sandbox config
        # is built (Session owns the merge).
        workspace_refs = load_workspace_refs(ws)
        if saved_sandbox_settings is not None:
            settings = SandboxSettings.model_validate(saved_sandbox_settings)
            sandbox_key = saved_sandbox_name or sandbox_key
        # Tri-state CLI overrides (--sandbox true/false, --network, --gpu,
        # --enable_tracking): a given flag wins over the sandbox profile.
        overrides = {
            "allow_network": request.network,
            "gpu_access": request.gpu,
            "use_sandbox": request.use_sandbox,
            "enable_tracking": request.enable_tracking,
        }
        overrides = {k: v for k, v in overrides.items() if v is not None}
        if overrides:
            settings = settings.model_copy(update=overrides)
        try:
            api_key = resolve_api_key(profile)
        except ConfigError as exc:
            if not request.draft:
                raise SessionError(str(exc)) from exc
            api_key = None
        workspace_state = await self._open_tracking(ws, settings, request)
        sandbox = SandboxRuntime.open(
            ws, settings, workspace_state, name=sandbox_key,
            extra_refs=workspace_refs,
        )
        return SessionParts(
            workspace=ws,
            profile=profile,
            profile_name=profile_name,
            api_key=api_key,
            config_path=self.config_path,
            sandbox=sandbox,
            workspace_state=workspace_state,
            tool_output_limit=sectioned.tool_output_limit,
            subagent_model=self._subagent_model(preset_settings, profile_name),
            # Copy: a session toggles its own servers in memory, and the
            # sectioned config object is cached/shared across sessions.
            mcp=sectioned.mcp.model_copy(deep=True),
            workspace_refs=workspace_refs,
            notify_workspace=(
                (lambda: self.notify_workspace(workspace_state))
                if workspace_state is not None else None
            ),
            notify_state=self._session_state_changed,
            on_promote=self._promote_session,
            spawn_subagent=self.spawn_subagent,
        )

    # ------------------------------------------------------------------
    # session management

    def _register_session(self, session: Session, *, persist: bool = False) -> None:
        """Host a constructed session, kick off background MCP/facts probes,
        and broadcast it to session-list watchers.

        Draft sessions stay unlisted and unpersisted (and defer MCP startup
        until /tools or their first message) until :meth:`_promote_session`
        promotes them."""
        self.sessions[session.name] = session
        if session.draft:
            session.ensure_facts()
            return
        self._publish(session, persist=persist)

    async def _promote_session(self, session: Session) -> None:
        """Promote a draft session on its first user message: enable
        persistence, start MCP, and publish it to session-list watchers."""
        if session.workspace_state is not None and not session.no_save:
            session.workspace_state.enable_persistence()
        self._publish(session, persist=not session.no_save)

    def _publish(self, session: Session, *, persist: bool) -> None:
        """Warm a listed session's probes and announce it to the watchers."""
        session.ensure_facts()
        session.ensure_mcp()
        if persist:
            session._persist()
        self._broadcast_session(session)
        self._schedule_stats(session.workspace_state)

    async def create_session(
        self, request: protocol.CreateSessionRequest,
    ) -> Session:
        name = session_store.new_session_name()
        # Plan/write mode is tracked per session, never inherited from the
        # workspace: an omitted mode starts in "write".
        mode = request.mode
        parts = await self._build_parts(request)
        session = parts.build(
            name, mode=mode, no_save=request.no_session,
            draft=request.draft, view=request.view,
        )
        self._register_session(
            session, persist=not request.no_session and not request.draft,
        )
        if request.first_message:
            try:
                await session.execute(
                    protocol.SendMessage(text=request.first_message),
                )
            except BaseException:
                # The send was refused: do not leave the session (and its
                # sandbox) hosted for a request that failed, nor the row the
                # registration wrote — the listing would keep an empty session
                # nobody ever got to use. Evicting first flushes the pending
                # persist (which would otherwise re-create the row after the
                # delete), then the row goes and the removal is broadcast.
                await self._evict(session)
                if session_store.delete_session(name):
                    self._broadcast_removed([name])
                raise
        return session

    def _next_agent_name(self, parent_name: str) -> str:
        """The next ``<parent>/agent-N`` name for a child of ``parent_name``.

        Numbering is per parent, so the ``agent-N`` short name the UI shows
        can repeat under different parents. The first spawn in this host
        scans the hosted and saved names so a restarted host continues the
        parent's sequence instead of overwriting ``agent-1``."""
        prefix = f"{parent_name}/agent-"
        count = self._sub_counts.get(parent_name)
        if count is None:
            known = set(self.sessions) | set(session_store.load_metas())
            count = max(
                (int(name[len(prefix):]) for name in known
                 if name.startswith(prefix)
                 and name[len(prefix):].isdigit()),
                default=0,
            )
        count += 1
        self._sub_counts[parent_name] = count
        return f"{prefix}{count}"

    async def spawn_subagent(
        self, parent: Session, prompt: str, mode: str,
    ) -> str:
        """Run one subagent turn and return its final message.

        The child is an ordinary session — its events are recorded like any
        other agent's and it shows up in /sessions under ``parent`` — but it
        has no subagent tool and no ask_user, and nobody streams it live.
        It shares the parent's workspace, container mounts and no-session
        flag. The caller's tool call awaits this; cancelling that call
        cancels and closes the child."""
        name = self._next_agent_name(parent.name)
        profile_name, profile, api_key = \
            parent.profile_name, parent.profile, parent.api_key
        if parent.subagent_model and parent.subagent_model != parent.profile_name:
            try:
                sectioned = load_sectioned(self.config_path)
                profile_name, profile = sectioned.resolve_model(parent.subagent_model)
                api_key = resolve_api_key(profile)
            except ConfigError as exc:
                raise SessionError(str(exc)) from exc
        state = parent.workspace_state
        sandbox = SandboxRuntime.open(
            parent.workspace, parent.sandbox.settings, state,
            name=parent.sandbox.name, extra_refs=parent.workspace_refs,
        )
        child = Session(
            name=name,
            workspace=parent.workspace,
            profile=profile,
            profile_name=profile_name,
            api_key=api_key,
            config_path=self.config_path,
            sandbox=sandbox,
            workspace_state=state,
            mode=mode,
            tool_output_limit=parent.tool_registry.max_output_chars,
            no_save=parent.no_save,
            parent_id=parent.name,
            workspace_refs=list(parent.workspace_refs),
            mcp_manager=parent.mcp,
            notify_workspace=(
                (lambda: self.notify_workspace(state))
                if state is not None else None
            ),
            notify_state=self._session_state_changed,
            report_usage=report_tool_usage,
        )
        self._register_session(child, persist=not parent.no_save)
        try:
            await child.execute(protocol.SendMessage(text=prompt))
            await child.wait_idle()
            return next(
                (m.content for m in reversed(child.conversation.messages)
                 if m.role == "assistant" and m.content.strip()),
                "",
            )
        finally:
            # A cancelled tool call must not leave the child running: stop()
            # cancels its turn, flushes the save and closes its shell.
            self.sessions.pop(name, None)
            # Read the parent's open turn before the await: the parent's turn
            # can finish while the child unwinds, and its checkpoint must
            # still get the child's turns.
            open_turn = parent.conversation.open_turn
            await child.shutdown()
            # The child's turn ran inside the parent's, so its edits are the
            # parent turn's work too: keep its checkpoint on the parent turn so
            # /undo of the parent reverses them as well.
            if open_turn is not None:
                open_turn.children += [
                    ChildTurn(session=child.name, turn_id=turn_id,
                              before_tree=t.before_tree, after_tree=t.after_tree)
                    for turn_id, t in child.conversation.turns.items()
                ]
            # Still on disk: the row falls back to its saved meta.
            self._broadcast_released(name)

    async def load_session(self, name: str) -> Session:
        """Host a saved session (idempotent, safe under concurrent loads)."""
        existing = self.sessions.get(name)
        if existing is not None:
            return existing
        async with self._load_locks.setdefault(name, asyncio.Lock()):
            # Re-check: another coroutine may have finished loading while
            # this one waited on the lock.
            existing = self.sessions.get(name)
            if existing is not None:
                return existing
            return await self._load_session_locked(name)

    async def _load_session_locked(self, name: str) -> Session:
        if session_store.load_meta(name) is None:
            raise SessionNotFound(f"no saved session named {name!r}")
        try:
            state = await asyncio.to_thread(session_store.load_state, name)
        except (OSError, ValueError, KeyError) as exc:
            raise SessionError(f"could not read the saved session: {exc}") from exc
        if not state.workspace:
            raise SessionError(
                f"saved session {name!r} has no workspace recorded; cannot "
                "rebuild its sandbox and tracking"
            )
        # The baseline comes from the workspace row, not from the session:
        # every agent in a repo shares one tracked state, and it must be the
        # tree they measured against (a fresh snapshot at load would call
        # everything saved "drift" and cost a full scan on every resume).
        parts = await self._build_parts(
            protocol.CreateSessionRequest(
                workspace=state.workspace, model=state.profile,
                cot_strength=state.cot_strength,
            ),
            saved_sandbox_name=state.sandbox_name,
            saved_sandbox_settings=state.sandbox_settings,
            inherit_defaults=False,
        )
        session = await Session.load(name, parts=parts, state=state)
        self._register_session(session)
        return session

    async def delete_session(self, name: str) -> protocol.DeleteResult:
        session = self.sessions.get(name)
        if session is not None:
            if session.state != "idle":
                raise SessionError("wait for the current turn to finish before deleting")
            await self._evict(session)
        try:
            deleted = session_store.delete_session(name)
        except ValueError as exc:
            raise SessionError(str(exc)) from exc
        if deleted:
            # Gone for good: the eviction above pushed the saved row, this
            # takes the row away entirely (saved-only sessions get this too).
            self._broadcast_removed([name])
        return protocol.DeleteResult(deleted=deleted)

    async def unload_session(self, name: str) -> bool:
        """Stop hosting a session ("stop and quit"): the turn is cancelled,
        the session leaves the host's list, and its subscribers are released.
        The saved session file is kept — /sessions reopens it."""
        session = self.sessions.get(name)
        if session is None:
            return False
        await self._evict(
            session,
            notice="session closed — it stays saved on disk; /sessions to reopen",
        )
        return True

    async def _evict(self, session: Session, notice: str | None = None) -> None:
        """Drop a session from the host: cancel its turn, release its
        subscribers, close it down. The saved file is kept."""
        if self.sessions.get(session.name) is not session:
            return
        self.sessions.pop(session.name, None)
        await session.shutdown(notice=notice)
        if not session.draft:
            # The session is still saved, so its row does not leave the list: it
            # becomes the saved meta row (state ``saved``, ``hosted`` false).
            self._broadcast_released(session.name)

    def notify_workspace(self, workspace: WorkspaceState) -> None:
        """Nudge a workspace's one debounced refresh (session list + /diff).

        The workspace (and its event log) is shared, so a change recorded
        by one agent is visible to all of them. One refresh per burst does
        the snapshot, the pending-diff rows for the listing and the
        per-viewer DiffChanged frames for every attached session."""
        self._schedule_stats(workspace)

    async def list_sessions(
        self, *, active: bool | None = None, workspace: str | None = None,
        window: str | None = None,
    ) -> list[SessionSummary]:
        """One listing of hosted and saved sessions. Never runs git.

        The totals ride along on every summary: they are cached on the
        session by the host's workspace refresh (see :meth:`_refresh_stats`),
        never computed here: a listing request must not block on a worktree
        snapshot.

        Saved (not hosted) sessions get no totals: their workspace is
        usually not open, and guessing what is pending there would cost a
        full snapshot. ``window`` is a Python-style range over the
        recency-sorted list (see :func:`xarness.util.parse_range`)."""
        summaries: list[SessionSummary] = []
        for session in self.sessions.values():
            if session.draft or not same_path(session.workspace, workspace):
                continue
            summaries.append(session.summary())
        if active is not True:
            hosted_names = {
                name for name, s in self.sessions.items() if not s.draft
            }
            for name, meta in session_store.load_metas().items():
                if name in hosted_names:
                    continue
                if not same_path(meta.workspace, workspace):
                    continue
                summaries.append(meta)
        if active is not None:
            summaries = [s for s in summaries if s.active == active]
        summaries.sort(key=lambda s: s.last_user_message_at or s.name, reverse=True)
        if window is not None:
            start, stop = parse_range(window, len(summaries))
            summaries = summaries[start:stop]
        return summaries

    async def session_summary(
        self, name: str,
    ) -> protocol.SessionSummary | None:
        """One listing row, with that session's own pending totals.

        A hosted session answers from memory: its totals are cached and kept
        current by :meth:`_refresh_stats`. A saved one is *not* hosted to
        answer — asking for a row (a hover, a status fetch) must never turn a
        saved session into an idle hosted one. Its workspace's saved baseline
        is opened instead and one diff is computed for this session's own
        subtree, subagents included, and cached for a few seconds so sweeping
        across several rows of one repo costs one snapshot."""
        session = self.sessions.get(name)
        if session is not None:
            return session.summary()
        meta = session_store.load_meta(name)
        if meta is None:
            return None
        info = await self._saved_workspace_diff(meta.workspace)
        if info is None:
            # Never tracked here: no baseline, nothing pending to report.
            return meta
        additions, deletions = self._subtree_totals(
            info, self._subtree(name, self._children_by_parent(include_saved=True)),
        )
        return meta.model_copy(update={
            "tracking": info.tracking,
            "additions": additions,
            "deletions": deletions,
        })

    # ------------------------------------------------------------------
    # pushed session list (GET /v1/events)

    def watch_sessions(self) -> asyncio.Queue[Any]:
        """Register one session-list subscriber (the API calls this).

        The caller sends the initial snapshot itself (``list_sessions``) and
        then drains this queue. Registering first and snapshotting second
        means an update cannot fall in the gap; the client may see one
        duplicate summary, which is an idempotent upsert."""
        queue: asyncio.Queue[Any] = asyncio.Queue()
        self._watchers.append(queue)
        # Seed the cached totals for every hosted workspace now that someone
        # is looking at the list (the first frame may carry zeros; the
        # refresh pushes the real numbers a moment later).
        for state in self._hosted_workspace_states():
            self._schedule_stats(state)
        return queue

    def unwatch_sessions(self, queue: asyncio.Queue[Any]) -> None:
        if queue in self._watchers:
            self._watchers.remove(queue)

    def _broadcast(self, event: Any) -> None:
        """Fan one host-level event out to every list subscriber."""
        for queue in list(self._watchers):
            queue.put_nowait(event)

    def _broadcast_session(self, session: Session) -> None:
        if self._watchers:
            self._broadcast(protocol.SessionSummaryChanged(
                summary=session.summary(),
            ))

    def _broadcast_removed(self, names: list[str]) -> None:
        if self._watchers and names:
            self._broadcast(protocol.SessionsRemoved(names=list(names)))

    def _broadcast_released(self, name: str) -> None:
        """Push the row a session falls back to when the host stops holding it.

        Eviction and unload keep the session file, so the listing still has
        it — as a saved meta row. A session that was never saved (a
        ``--no-session`` one) has no row left, so it is removed instead."""
        if not self._watchers:
            return
        meta = session_store.load_meta(name)
        if meta is None:
            self._broadcast_removed([name])
        else:
            self._broadcast(protocol.SessionSummaryChanged(summary=meta))

    def _session_state_changed(self, session: Session) -> None:
        """Session callback: push its listing row.

        Mutating tools already call :meth:`notify_workspace`, which schedules
        the diff-total refresh, so a state change only needs the push. A
        session the host has already dropped (it emits while shutting down)
        or an unlisted draft is skipped."""
        if not session.draft and self.sessions.get(session.name) is session:
            self._broadcast_session(session)

    # ------------------------------------------------------------------
    # cached pending-diff totals

    def _schedule_stats(self, state: WorkspaceState | None) -> None:
        """Coalesce one workspace refresh: snapshot, listing totals and the
        pending-diff frame for every attached session."""
        if state is None:
            return
        if not self._watchers and not any(
            session.workspace_state is state and session.clients_attached
            for session in self.sessions.values()
        ):
            return
        key = id(state)
        coalescer = self._stats_coalescers.get(key)
        if coalescer is None:
            coalescer = Coalescer(
                lambda: self._refresh_stats(state),
                delay=STATS_DEBOUNCE_SECONDS,
            )
            self._stats_coalescers[key] = coalescer
        coalescer.trigger()

    def _hosted_workspace_states(self) -> list[WorkspaceState]:
        """Every hosted workspace once (sessions in one repo share a state)."""
        return list({
            id(session.workspace_state): session.workspace_state
            for session in self.sessions.values()
            if session.workspace_state is not None
        }.values())

    async def refresh_stats(self) -> None:
        """Recompute the cached listing totals for every hosted workspace.

        Public for tests and for an explicit "refresh now"; the normal path
        is :meth:`_schedule_stats` from a workspace event. This is the only
        code that runs a worktree snapshot/diff for the session list."""
        for state in self._hosted_workspace_states():
            await self._refresh_stats(state)

    async def _refresh_stats(self, state: WorkspaceState) -> None:
        """One snapshot and diff per workspace burst, fanned out to it.

        The same snapshot answers the listing (``scope="mine"`` produces a
        row per author) and every attached client's ``DiffChanged`` (built
        for its viewer from the same tree), so a mutating call costs one
        ``observe()`` and one tree diff, not one per session. Best-effort: a
        failing snapshot leaves the last cached values in place."""
        sessions = [
            session for session in self.sessions.values()
            if session.workspace_state is state
        ]
        if not sessions:
            return
        children = self._children_by_parent()
        try:
            current = await state.observe()
            info = await state.diff(None, current=current, scope="mine")
        except Exception as exc:  # noqa: BLE001 - a git failure must not break the session list
            LOG.warning("session stats refresh failed for %s: %s", state.root, exc)
            return
        # The same diff answers a saved session's hover in this repo.
        self._saved_stats[str(state.root)] = (time.monotonic(), info)
        for session in sessions:
            if not session.draft:
                additions, deletions = self._subtree_totals(
                    info, self._subtree(session.name, children),
                )
                if (additions, deletions) != (
                    session.pending_additions, session.pending_deletions,
                ):
                    session.pending_additions = additions
                    session.pending_deletions = deletions
                    self._broadcast_session(session)
            if not session.clients_attached:
                continue
            # Per-session labels (mine vs agent) and the saved scope come
            # from the same snapshot tree; the tree diff is memoized.
            try:
                summary = await state.diff(
                    None if session.draft else session.name, current=current,
                    scope=session.view.diff_scope,
                )
            except Exception as exc:  # noqa: BLE001 - a diff failure must not break the broadcast loop
                LOG.warning(
                    "diff broadcast failed for %s: %s", session.name, exc,
                )
                continue
            summary.tracking = True
            session._emit(protocol.DiffChanged(summary=summary))

    async def _saved_workspace_diff(
        self, workspace: str | None,
    ) -> protocol.DiffInfo | None:
        """A pending diff for a saved session's workspace, or None.

        Read-only about the *session*: the workspace's saved tracking state is
        opened, nothing is hosted. A workspace that was never tracked has no
        baseline, so it reports nothing rather than creating tracking as a
        side effect of a hover. The diff is cached for
        ``SAVED_STATS_TTL_SECONDS`` — it answers for every session in that
        repo, so a sweep across rows pays for one snapshot."""
        if not workspace:
            return None
        key = str(Path(workspace).expanduser().resolve())
        now = time.monotonic()
        cached = self._saved_stats.get(key)
        if cached is not None and now - cached[0] < SAVED_STATS_TTL_SECONDS:
            return cached[1]
        if not Path(key).is_dir() or not has_workspace_state(key):
            return None
        try:
            state = await self.open_workspace(Path(key))
            if state is None:
                return None
            info = await state.diff(None, current=await state.observe(), scope="mine")
        except Exception as exc:  # noqa: BLE001 - a git failure must not break a hover
            LOG.warning("saved-session stats failed for %s: %s", key, exc)
            return None
        self._saved_stats[key] = (now, info)
        return info

    @staticmethod
    def _subtree_totals(
        info: protocol.DiffInfo, subtree: set[str],
    ) -> tuple[int, int]:
        """Sum the rows authored by ``subtree`` (``scope="mine"`` yields one
        row per author, so a file two agents wrote is never double-counted)."""
        additions = deletions = 0
        for row in info.files:
            authors = (row.author,) if row.author else row.authors
            if any(author in subtree for author in authors):
                additions += row.additions
                deletions += row.deletions
        return additions, deletions

    def _children_by_parent(
        self, *, include_saved: bool = False,
    ) -> dict[str, list[str]]:
        """Parent -> children links across hosted (and optionally saved) sessions."""
        children: dict[str, list[str]] = {}
        for session in self.sessions.values():
            if session.parent_id:
                children.setdefault(session.parent_id, []).append(session.name)
        if include_saved:
            for name, meta in session_store.load_metas().items():
                if meta.parent_id and name not in self.sessions:
                    children.setdefault(meta.parent_id, []).append(name)
        return children

    @staticmethod
    def _subtree(name: str, children: dict[str, list[str]]) -> set[str]:
        """``name`` plus every hosted descendant (a subagent's work)."""
        subtree = {name}
        pending = [name]
        while pending:
            for child in children.get(pending.pop(), ()):
                if child not in subtree:
                    subtree.add(child)
                    pending.append(child)
        return subtree

    def workspace_defaults(self, workspace: str) -> protocol.SessionDefaults:
        """The defaults a new session in ``workspace`` starts with: the
        folder's last active session's settings over the config preset."""
        ws = Path(workspace).expanduser().resolve()
        stored = load_workspace_defaults(ws)
        try:
            _, profile_name, profile, sandbox_key, settings = self._resolve_profile(
                protocol.CreateSessionRequest(workspace=str(ws)),
                load_sectioned(self.config_path), ws, defaults=stored,
            )
        except (ConfigError, SessionError):
            return stored or protocol.SessionDefaults()
        return protocol.SessionDefaults(
            model=profile_name,
            cot_strength=profile.cot_strength.value,
            sandbox=sandbox_key,
            use_sandbox=settings.use_sandbox,
        )

    def workspace_refs(self, workspace: str) -> list[protocol.RefInfo]:
        """Canonical workspace refs, without hosting a session."""
        ws = Path(workspace).expanduser().resolve()
        return ref_infos(SandboxConfig.resolve_auto_refs(ws, load_workspace_refs(ws)))

    async def update_workspace_refs(
        self, update: protocol.WorkspaceRefUpdate,
    ) -> list[protocol.RefInfo]:
        """Add/remove one workspace ref and push the canonical list to every
        hosted session in that workspace. The add/remove logic is the
        workspace store's (:func:`change_workspace_ref`), shared with the
        session's /ref command."""
        ws = Path(update.workspace).expanduser().resolve()
        try:
            specs, _host = change_workspace_ref(ws, update.path, update.add)
        except OSError as exc:
            raise SessionError(f"could not save references: {exc}") from exc
        for session in self.sessions.values():
            if session.workspace.resolve() == ws:
                if session.state != "idle":
                    # Rebinding the sandbox mid-turn can close the shell
                    # under a running command; the session picks the new
                    # list up from the workspace store on its next reload,
                    # and the user can run /ref to rebind live.
                    session._emit_notice(
                        "references changed for this workspace while a turn "
                        "is running — run /refs to rebind them live",
                        "warn",
                    )
                    continue
                await session.apply_ref_specs(specs)
        return ref_infos(SandboxConfig.resolve_auto_refs(ws, specs))

    def server_info(self) -> ServerInfo:
        return ServerInfo(
            version=__version__,
            protocol_version=protocol.PROTOCOL_VERSION,
            pid=os.getpid(),
            uptime_seconds=time.monotonic() - self._started_at,
            persistent=self.persistent,
            unix_socket=str(self.unix_socket),
        )

    def stats(self) -> ServerStats:
        sessions = [s.summary() for s in self.sessions.values() if not s.draft]
        return ServerStats(
            host=self.server_info(),
            started_at=self._started_at_wall,
            clients_attached=sum(s.clients_attached for s in sessions),
            total_input_tokens=sum(s.input_tokens for s in sessions),
            total_output_tokens=sum(s.output_tokens for s in sessions),
            sessions=sessions,
        )

    def set_default_profile(self, name: str | None) -> None:
        """Write the default model choice to the host-owned config file."""
        if name is None:
            return
        save_preferences(self.config_path, default_profile=name)

    def start_config_probes(self) -> None:
        """Probe every "auto" config profile once, in the background, so the
        pickers and the draft footer show resolved numbers before any session
        exists (probe_profile caches process-wide)."""

        async def probe_all() -> None:
            try:
                models = load_sectioned(self.config_path).models.values()
            except ConfigError:
                return
            for profile in models:
                if "auto" in (profile.max_context, profile.cot_strength.value):
                    try:
                        await probe_profile(profile, resolve_api_key(profile))
                    except Exception as exc:  # noqa: BLE001 - probes are best-effort
                        LOG.warning("model probe failed for %s: %s", profile.model_id, exc)

        if self._config_probe_task is None:
            self._config_probe_task = asyncio.get_running_loop().create_task(probe_all())

    def config_info(self) -> protocol.ConfigInfo:
        """Names and non-secret fields for the client's pickers (never API
        keys). A broken config falls back to an empty (default) config."""
        try:
            sectioned = load_sectioned(self.config_path)
        except ConfigError:
            sectioned = SectionedConfig()
        models = [
            protocol.ModelInfo(
                name=name,
                model_id=p.model_id,
                cot_strength=p.cot_strength.value,
                max_context=resolve_max_context(p, peek(p)),
                supports_vision=p.supports_vision,
                auto_compact=p.auto_compact,
                auto_compact_threshold=p.auto_compact_threshold,
                keep_reasoning=p.keep_reasoning,
            )
            for name, p in sectioned.models.items()
        ]
        sandboxes = [
            protocol.SandboxInfo(
                name=name, use_sandbox=sectioned.resolve_sandbox(name)[1].use_sandbox)
            for name in sectioned.sandboxes
        ]
        default_model = sectioned.default_preset_model()
        return protocol.ConfigInfo(
            models=models, sandboxes=sandboxes,
            default_model=default_model,
            default_sandbox=sectioned.default_preset_sandbox(),
        )

    def workspaces(self) -> list[protocol.WorkspaceInfo]:
        counts: dict[str, int] = {}
        active: dict[str, int] = {}
        for session in self.sessions.values():
            if session.draft:
                continue
            path = str(session.workspace)
            counts[path] = counts.get(path, 0) + 1
            if session.is_active:
                active[path] = active.get(path, 0) + 1
        hosted_names = {
            name for name, s in self.sessions.items() if not s.draft
        }
        for name, meta in session_store.load_metas().items():
            # Hosted sessions are persisted at creation; skip them so they
            # aren't double-counted (as list_sessions already does).
            if name in hosted_names:
                continue
            if meta.workspace:
                ws = meta.workspace
                counts[ws] = counts.get(ws, 0) + 1
        return [
            protocol.WorkspaceInfo(
                path=path, session_count=count, active_sessions=active.get(path, 0),
            )
            for path, count in sorted(counts.items())
        ]

    # ------------------------------------------------------------------
    # listeners

    def web_info(self) -> protocol.WebInfo:
        """The browser listener as it is right now, token included (the
        unix-socket app only: over TCP that token is the gate's own key)."""
        web = self.web
        if web is None:
            return protocol.WebInfo()
        return protocol.WebInfo(
            active=True, bind=web.bind, port=web.port,
            urls=_web_urls(web), token=web.token,
        )

    async def enable_web(
        self, web: WebListen, *, replace: bool = False,
    ) -> protocol.WebInfo:
        """Bind the browser listener, or retune the one that is up.

        The same address only takes a new token (``None`` keeps the current
        one, so a bare ``--web`` cannot unarm it); a different address needs
        ``replace``. A moving listener validates its new address first (on an
        ephemeral port, since the old one still holds the real one), so a bad
        address leaves the host serving."""
        async with self._listener_lock:
            current = self.web
            if current is not None and (web.bind, web.port) == (
                current.bind, current.port
            ):
                self.web = WebListen(
                    web.bind, web.port,
                    current.token if web.token is None else web.token,
                )
            else:
                if current is not None and not replace:
                    raise RuntimeError(
                        f"the browser UI is already on "
                        f"{current.bind}:{current.port} — pass --replace to "
                        "move it",
                    )
                # The token policy for a listener added at runtime: off
                # loopback, an unauthenticated listener is made to demand one.
                web = web_listen(bind=web.bind, port=web.port, token=web.token)
                # A move shares the port with the listener it replaces, so
                # validate the address itself on an ephemeral port; a fresh
                # listener probes the exact address it is about to take.
                _probe_bind(web.bind, 0 if current is not None else web.port)
                if current is not None:
                    await self._stop_listener(self._listeners.pop("web"))
                # Set first: the app's token gate reads it on the very first
                # request, and a failed start clears it again below.
                self.web = web
                try:
                    server, task = await _start_web_server(self)
                except BaseException:
                    self.web = None
                    raise
                self._record("web", server, task)
        return self.web_info()

    def _record(self, name: str, server: Any, task: asyncio.Task[None]) -> None:
        """Own a bound listener; one that exits unbidden ends the host."""
        self._listeners[name] = (server, task)
        task.add_done_callback(
            lambda task: task in self._stopping or self._shutdown_event.set(),
        )

    async def _stop_listener(
        self, listener: tuple[Any, asyncio.Task[None]],
    ) -> None:
        server, task = listener
        self._stopping.add(task)
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except (TimeoutError, asyncio.CancelledError):
            task.cancel()

    # ------------------------------------------------------------------
    # lifecycle

    async def serve(
        self, stats_interval: float | None = None, *,
        web: WebListen | None = None,
        on_ready=None,
    ) -> None:
        """Run until shutdown: bind the unix socket, arm the grace timer,
        run until the shutdown event (or print stats every
        ``stats_interval`` seconds in foreground mode), then tear everything
        down.

        ``web`` adds the browser-facing TCP listener (``xarness --web``);
        the unix socket is always bound, so a TUI can attach to the same
        host and its sessions. ``on_ready`` runs once both listeners are
        actually up — printing a URL before that would advertise something
        a failed bind never served."""
        HOST_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
        loop = asyncio.get_running_loop()
        sigs = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._shutdown_event.set)
                sigs.append(sig)
            except (NotImplementedError, RuntimeError, ValueError):
                pass
        server, server_task = await _start_unix_server(self)
        self._record("unix", server, server_task)
        try:
            if web is not None:
                await self.enable_web(web)
            self._reaper = loop.create_task(self._reap())
            self._reaper.add_done_callback(self._record_reaper)
            if on_ready is not None:
                on_ready()
            while True:
                if stats_interval is not None:
                    stats = self.stats()
                    print(
                        f"[{datetime.now(UTC).strftime('%H:%M:%S')}] "
                        f"{_format_stats(stats)}",
                        flush=True,
                    )
                if await self._wait_for_stop(stats_interval):
                    break
        finally:
            for sig in sigs:
                loop.remove_signal_handler(sig)
            if self._reaper is not None:
                self._reaper.cancel()
                self._reaper = None
            # A pending stats refresh must not outlive the host (and must
            # not touch a workspace whose session is stopping below).
            for coalescer in list(self._stats_coalescers.values()):
                await coalescer.cancel()
            self._stats_coalescers.clear()
            for q in list(self._watchers):
                q.put_nowait(STREAM_CLOSE)
            for s in list(self.sessions.values()):
                for q in list(s._subscribers):
                    q.put_nowait(STREAM_CLOSE)
            await asyncio.gather(
                *(self._stop_listener(l) for l in list(self._listeners.values())),
                return_exceptions=True,
            )
            self._listeners.clear()
            self.web = None
            for session in list(self.sessions.values()):
                await session.stop()
            if self.unix_socket.exists():
                self.unix_socket.unlink()

    async def _wait_for_stop(self, timeout: float | None) -> bool:
        """Whether the host should tear down: shutdown was requested, or a
        listener exited on its own.

        uvicorn turns SIGINT/SIGTERM into a clean exit of *its* server, and
        with two listeners the other one would keep the process alive (a
        Ctrl-C that closes the port but never returns). The done callback
        that _record installs turns that exit into _shutdown_event, whether
        the listener was bound at startup or added later by ``--web``."""
        try:
            await asyncio.wait_for(self._shutdown_event.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def _reap(self) -> None:
        """The host's one lifecycle loop: evict inactive sessions and, for a
        non-persistent host, exit after GRACE_SECONDS with nothing to keep it
        alive.

        Polling instead of per-session timers keeps the whole policy in one
        place: there is no idle callback for a session to fire, no handle to
        re-arm, and an eviction can never cancel the task that scheduled it.

        A session is evicted once it has been inactive (no turn, no ask, no
        client) for ``_idle_ttl()`` seconds. A warm idle session is why the
        host lingers: the next turn pays no state reload, no sandbox rebuild,
        and keeps the persistent shell's cwd."""
        inactive: dict[str, float] = {}
        quiet_since: float | None = None
        while not self._shutdown_event.is_set():
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(), timeout=REAP_INTERVAL_SECONDS,
                )
                return
            except TimeoutError:
                pass
            try:
                quiet_since = await self._reap_once(inactive, quiet_since)
            except Exception:  # noqa: BLE001 - the lifecycle loop must survive
                LOG.exception("the session reaper failed")

    async def _reap_once(
        self, inactive: dict[str, float], quiet_since: float | None,
    ) -> float | None:
        """One reaper tick (see :meth:`_reap`); returns the new quiet clock."""
        now = time.monotonic()
        ttl = _idle_ttl()
        warm = False
        for session in list(self.sessions.values()):
            if session.is_active:
                inactive.pop(session.name, None)
                continue
            since = inactive.setdefault(session.name, now)
            if now - since < ttl:
                warm = True
                continue
            inactive.pop(session.name, None)
            session._persist()
            await self._evict(session)
        # Sessions that left the host by another path (unload, delete)
        # must not keep their clock around.
        for name in [n for n in inactive if n not in self.sessions]:
            del inactive[name]
        if warm or any(s.is_active for s in self.sessions.values()):
            return None
        if self.persistent or self.web is not None:
            # A browser listener is a reason to stay: it outlives the
            # sessions, and a UI pointed at a dead port is worse than an
            # idle process. `--kill` still ends it.
            return None
        if quiet_since is None:
            return now
        if now - quiet_since >= GRACE_SECONDS:
            self._shutdown_event.set()
        return quiet_since

    def _record_reaper(self, task: asyncio.Task[None]) -> None:
        """Report a reaper that died: without it sessions are never evicted
        and a non-persistent host never exits on its own."""
        if not task.cancelled() and task.exception() is not None:
            LOG.error("the session reaper stopped", exc_info=task.exception())

    async def request_shutdown(self, delay: float = 0) -> None:
        """Stop the host; a delay lets a caller's HTTP response go out first
        (``POST /v1/server/stop`` would otherwise close the connection the
        answer is written to)."""
        if delay:
            asyncio.get_running_loop().call_later(
                delay, self._shutdown_event.set,
            )
        else:
            self._shutdown_event.set()


def _socket_alive_at(path: Path) -> bool:
    """Whether something is listening at ``path``."""
    if not path.exists():
        return False
    try:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(1.0)
        sock.connect(str(path))
        sock.close()
        return True
    except (TimeoutError, OSError):
        return False


def _lan_address() -> str | None:
    """The machine's primary LAN address, for the printed URL (best effort:
    a UDP connect sends no packet, but an offline host has no route)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("192.0.2.1", 9))  # TEST-NET-1: never actually reached
        address = sock.getsockname()[0]
        return None if address.startswith("127.") else address
    except OSError:
        return None
    finally:
        sock.close()


def _web_urls(web: WebListen) -> list[str]:
    """The URLs to print: the bind address, plus the LAN address when the
    listener is reachable from other machines."""
    if web.bind in ("0.0.0.0", "::"):
        urls = [f"http://127.0.0.1:{web.port}/"]
        lan = _lan_address()
        if lan:
            urls.append(f"http://{lan}:{web.port}/")
        return urls
    return [f"http://{web.bind}:{web.port}/"]


def _format_stats(stats: ServerStats) -> str:
    """The one-line session/client/token summary shared by the foreground
    stats printer and the periodic live-stats loop."""
    states = ", ".join(
        f"{state}={count}" for state, count in sorted(stats.by_state().items())
    ) or "none"
    return (
        f"sessions: {len(stats.sessions)} ({states}), "
        f"clients: {stats.clients_attached}, "
        f"tokens: {stats.total_input_tokens} in / "
        f"{stats.total_output_tokens} out"
    )


def web_listen(
    *,
    bind: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    token: str | None = None,
) -> WebListen:
    """The browser-facing listener, with a token when it is not loopback.

    The API can run shell commands in the workspace, so an address reachable
    from the LAN never goes unauthenticated."""
    web = WebListen(bind=bind, port=port, token=token or None)
    if not web.loopback and not web.token:
        web = WebListen(
            bind=web.bind, port=web.port, token=secrets.token_urlsafe(18),
        )
    return web


# ---------------------------------------------------------------------------
# uvicorn server


async def _start_unix_server(host: Host):
    from .api import create_app

    # Facts for "auto" config profiles (draft footer, pickers): probed
    # once per host, in the background.
    host.start_config_probes()
    if host.unix_socket.exists():
        if _socket_alive_at(host.unix_socket):
            raise RuntimeError(
                f"a live host is already listening on {host.unix_socket} "
                "— never unbinding a live socket"
            )
        host.unix_socket.unlink()  # stale socket from a dead host
    return await _serve_app(
        create_app(host), uds=str(host.unix_socket),
        wait_for=lambda: host.unix_socket,
    )


async def _start_web_server(host: Host):
    """Second listener: the same app (API + the web UI's static files) on
    TCP, so a browser can reach it.

    The bearer token is read from ``host.web`` on every request, which is
    what lets ``enable_web`` retune it without rebinding. It gates ``/v1/*``
    when set (one is always set off loopback — see :func:`web_listen`).
    """
    from .api import create_app

    web = host.web
    assert web is not None
    app = create_app(
        host, admin=False,
        auth=lambda: host.web.token if host.web is not None else None,
    )
    try:
        return await _serve_app(
            app, host=web.bind, port=web.port, wait_for=lambda: None,
        )
    except (OSError, SystemExit) as exc:
        # A bind that went wrong after the probe (another process took the
        # port in between): uvicorn answers with a raw ``sys.exit`` from
        # inside its task, so say it in one line instead of a traceback.
        raise RuntimeError(
            f"cannot listen on {web.bind}:{web.port} ({_bind_reason(exc)}) — "
            "check --host/--port, or that the port is free",
        ) from None


async def _serve_app(app, *, wait_for, **config_kwargs):
    """One uvicorn listener serving ``app`` (see :func:`_serve_uvicorn`)."""
    import uvicorn

    config = uvicorn.Config(app, log_level="warning", **config_kwargs)
    return await _serve_uvicorn(config, wait_for=wait_for)


def _probe_bind(bind: str, port: int) -> None:
    """Bind and release the address before uvicorn does.

    uvicorn turns a failing bind into ``sys.exit(3)`` from inside its server
    task: the process dies with a traceback from the event loop, before the
    URLs above it were ever true. A wrong ``--host`` (an address this
    machine no longer has, say after DHCP moved it) is an easy mistake, so
    it gets one clear line instead."""
    try:
        infos = socket.getaddrinfo(
            bind or None, port, type=socket.SOCK_STREAM,
            flags=socket.AI_PASSIVE,
        )
    except socket.gaierror as exc:
        raise RuntimeError(
            f"cannot listen on {bind}:{port} ({exc.strerror or exc}) — check "
            "--host",
        ) from None
    reason = "no usable address"
    for family, kind, proto, _canon, address in infos:
        probe = socket.socket(family, kind, proto)
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(address)
            return
        except OSError as exc:
            reason = exc.strerror or str(exc)
        finally:
            probe.close()
    raise RuntimeError(
        f"cannot listen on {bind}:{port} ({reason}) — check --host/--port, "
        "or whether the port is already taken",
    )


def _bind_reason(exc: BaseException) -> str:
    """The short human reason a bind failed."""
    if isinstance(exc, OSError) and exc.strerror:
        return exc.strerror
    return "address unavailable or port in use"


async def _serve_uvicorn(config, *, wait_for):
    """Start one uvicorn server on the running loop and wait until it is up.

    ``wait_for`` returns a socket path to chmod 0600 once bound (the unix
    listener), or None for TCP. Uses ``_serve`` so uvicorn does not overwrite
    the host's own signal handlers."""
    import uvicorn

    config.timeout_graceful_shutdown = 1
    server = uvicorn.Server(config)
    task = asyncio.get_running_loop().create_task(server._serve())
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 10.0
    while not server.started:
        if task.done():
            task.result()
            raise RuntimeError("the host server exited before it started")
        if server.should_exit:
            raise RuntimeError("the host server was asked to exit before it started")
        if loop.time() >= deadline:
            task.cancel()
            raise RuntimeError("timed out waiting for the host server to start")
        await asyncio.sleep(0.05)
    path = wait_for()
    if path is not None and path.exists():
        os.chmod(path, 0o600)
    return server, task


# ---------------------------------------------------------------------------
# client-side helpers: auto-start and connect


def connect_or_spawn(
    *, timeout: float = SPAWN_TIMEOUT, cwd: Path | None = None,
) -> Path:
    """Make sure a host is running; return the socket path.

    Connection refused on a stale socket counts as "no host": the stale
    file is removed and a host is spawned. An exclusive startup lock keeps
    racing clients from spawning two hosts — the loser retries connecting.
    ``cwd`` is the directory a spawned host starts in (sessions the web UI
    creates land there; nothing to change when a host is already up)."""
    HOST_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    if _socket_alive():
        return SOCKET_PATH
    # Intentionally kept open for the process lifetime so the lock survives.
    lock_handle = open(LOCK_PATH, "a")  # noqa: SIM115 - held for process lifetime
    try:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            # Another process is spawning right now: wait for its socket.
            _wait_for_socket(timeout)
            return SOCKET_PATH
        if _socket_alive():
            return SOCKET_PATH
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()  # stale
        # Spawned detached: it survives this client. Its output goes to the
        # system journal-style devnull — debugging happens in the foreground
        # (--server) mode.
        subprocess.Popen(
            [sys.executable, "-m", "xarness.host"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True, cwd="/" if cwd is None else str(cwd),
        )
        _wait_for_socket(timeout)
        return SOCKET_PATH
    finally:
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()


def _socket_alive() -> bool:
    """Whether a live host is on the default socket; a stale socket file
    (nothing listening behind it) is unlinked."""
    if not SOCKET_PATH.exists():
        return False
    if _socket_alive_at(SOCKET_PATH):
        return True
    # Refused / stale: no host behind the file.
    try:
        SOCKET_PATH.unlink()
    except OSError:
        pass
    return False


def _wait_for_socket(timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if _socket_alive_at(SOCKET_PATH):
            return
        time.sleep(SOCKET_POLL_SECONDS)
    raise TimeoutError(f"host socket did not appear within {timeout}s: {SOCKET_PATH}")


def stop_host(
    pid: int, socket_path: Path = SOCKET_PATH, timeout: float = SPAWN_TIMEOUT,
) -> None:
    """Terminate a stale host and make sure its socket is gone.

    Used when a client finds a host speaking an older protocol: with no active
    sessions, the old process is replaced so the next connect gets the current
    command set. Graceful teardown (cancelled turns, closed sandboxes) can hang,
    so the wait is bounded twice: most of ``timeout`` for SIGTERM, then SIGKILL,
    and the socket file is removed either way (a SIGKILLed host cannot unlink it
    itself)."""
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + max(timeout - 5.0, 5.0)
    while time.monotonic() < deadline and _socket_alive_at(socket_path):
        time.sleep(SOCKET_POLL_SECONDS)
    if _socket_alive_at(socket_path):
        # Graceful teardown did not finish in time: force it. TERM or KILL,
        # the caller's invariant is the same: no socket, no host.
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # SIGKILL is not instant: wait for the pid to be gone, so the caller
        # (``--kill``) does not return while the host is still dying.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)  # a live pid answers signal 0
            except ProcessLookupError:
                break
            time.sleep(SOCKET_POLL_SECONDS)
    socket_path.unlink(missing_ok=True)


def run_host(
    web: WebListen | None = None, *, replace: bool = False,
    headless: bool = False, workspace: Path | None = None,
) -> None:
    """``xarness --server`` / ``--web``: attach to a live host, or run one.

    ``headless`` (or asking for a listener while a host is up) hands the
    listener to that host over its unix socket; ``workspace`` is where
    sessions created through the web UI land."""
    if web is not None and (headless or _socket_alive()):
        attach_web(web, replace=replace, headless=headless, workspace=workspace)
        return
    if web is not None and workspace is not None:
        # The web UI creates sessions in the host's cwd; chdir so
        # --workspace means the same thing it does for the TUI.
        workspace.mkdir(parents=True, exist_ok=True)
        os.chdir(workspace)
    run_foreground(web=web)


def run_foreground(*, web: WebListen | None = None) -> None:
    """Run the persistent host in the foreground (a bare ``--server``).

    With a terminal attached the dashboard is the display; piped or under a
    service manager the host prints one stats line per interval instead —
    escape sequences in a log file are worse than lines. ``web`` is the
    browser listener the dashboard hands to :meth:`Host.serve`."""
    HOST_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    if _socket_alive():
        _print_live_stats()
        return
    # Intentionally kept open for the process lifetime so the lock survives.
    lock_handle = open(LOCK_PATH, "a")  # noqa: SIM115 - held for process lifetime
    try:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(
                "error: another host is starting up; retry in a moment",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        host = Host(persistent=True, unix_socket=SOCKET_PATH, config_path=DEFAULT_CONFIG_PATH)
        if _interactive():
            _run_dashboard(host, web=web)
            return
        try:
            # Piped: lines, not a screen. The web listener still gets its
            # banner, once it is really up.
            info = host.server_info()
            print(
                f"xarness host: pid {info.pid}, protocol v{info.protocol_version}\n"
                f"  socket: {info.unix_socket}\n"
                "  docs:   (unix socket) GET /v1/health, /v1/server/stats, /docs",
                flush=True,
            )
            asyncio.run(host.serve(
                stats_interval=1.0 if web is None else 10.0,
                web=web,
                on_ready=(
                    lambda: _web_banner(host.web_info(), Path.cwd())
                ) if web is not None else None,
            ))
        except KeyboardInterrupt:
            pass
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            raise SystemExit(2) from None
    finally:
        fcntl.flock(lock_handle, fcntl.LOCK_UN)
        lock_handle.close()


def _interactive() -> bool:
    """Whether the dashboard can be drawn and driven (both ends are a
    terminal): a redirected stdin would make the app exit immediately and
    take the host down with it."""
    try:
        return sys.stdout.isatty() and sys.stdin.isatty()
    except (AttributeError, ValueError):  # replaced or closed streams
        return False


class AttachedHost:
    """A host already running in another process, seen through its socket.

    This is the dashboard's host view for ``--web`` against a live host: it
    enables the listener, then polls stats and sends shutdown over the wire
    instead of touching local objects."""

    attached = True

    def __init__(self, web: WebListen, *, replace: bool = False) -> None:
        self.web = web
        self.replace = replace
        self.info: protocol.WebInfo | None = None
        self._stats: ServerStats | None = None
        self._client: Any = None

    def web_info(self) -> protocol.WebInfo:
        return self.info or protocol.WebInfo()

    def stats(self) -> ServerStats:
        """The last polled frame; there is no host object to read."""
        if self._stats is None:
            raise RuntimeError("connecting to the host…")
        return self._stats

    async def serve(self, *, web=None, on_ready=None) -> None:
        from .clientlib import XarnessClient

        client = self._client = await XarnessClient.connect_unix(spawn=False)
        try:
            self.info = await client.enable_web(
                bind=self.web.bind, port=self.web.port,
                token=self.web.token, replace=self.replace,
            )
            if on_ready is not None:
                on_ready()
            while True:
                self._stats = await client.stats()
                await asyncio.sleep(DASHBOARD_POLL_SECONDS)
        finally:
            await client.aclose()

    async def request_shutdown(self) -> None:
        if self._client is not None:
            await self._client.stop_host()


def attach_web(
    web: WebListen, *, replace: bool = False, headless: bool = False,
    workspace: Path | None = None,
) -> None:
    """``--web`` against a host that is already running.

    Nothing is stopped: the listener is added to the live host, so its
    sessions keep going. On a terminal the dashboard attaches; piped (or
    ``--headless``) the URLs and token are printed and the shell comes back.
    ``web.token is None`` keeps the token of a listener on that address, or
    lets the host generate one off loopback."""
    if _interactive() and not headless:
        _run_dashboard(AttachedHost(web, replace=replace))
        return
    from .clientlib import ClientError, XarnessClient

    async def _enable() -> protocol.WebInfo:
        # Spawns a host when none is running: --headless on a quiet machine
        # is how a browser gets one at all.
        client = await XarnessClient.connect_unix(spawn_cwd=workspace)
        try:
            return await client.enable_web(
                bind=web.bind, port=web.port, token=web.token, replace=replace,
            )
        finally:
            await client.aclose()

    try:
        info = asyncio.run(_enable())
    except ClientError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    _web_banner(info)


def _run_dashboard(
    host: Any, *, web: WebListen | None = None,
) -> None:
    """Run the host (or a view of one) inside the dashboard, then report its
    exit.

    The app starts ``host.serve`` on its own event loop; a startup failure
    (a live socket, a bad bind) surfaces through ``error`` instead of a
    traceback from a task."""
    from .tui.server_view import ServerDashboard

    view = ServerDashboard(host, web=web)
    try:
        view.run()
    except KeyboardInterrupt:
        # A signal (not the ctrl+c key, which is a binding) already unwound
        # the app; the host's teardown ran with it.
        return
    if view.error is not None:
        reason = (
            f"exited with status {view.error.code}"
            if isinstance(view.error, SystemExit) else str(view.error)
        )
        print(f"error: {reason}", file=sys.stderr)
        raise SystemExit(2)
    if view.stats is not None:
        left = "host stopped" if view.stopped else "host left running"
        print(f"{left} · {_format_stats(view.stats)}", flush=True)


def _print_live_stats() -> None:
    """Print the stats of the host already listening on the socket."""
    try:
        import httpx

        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(SOCKET_PATH)),
            base_url="http://localhost", timeout=5.0,
        ) as http:
            stats = ServerStats.model_validate(http.get("/v1/server/stats").json())
    except Exception as exc:  # noqa: BLE001 - any failure reaching the live host exits with a message
        print(f"error: could not read the live host's stats: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    print(
        f"xarness host already running (pid {stats.host.pid}):\n"
        f"  socket: {stats.host.unix_socket}\n"
        f"  {_format_stats(stats)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# web UI (``xarness --web``)


def _web_banner(info: protocol.WebInfo, workspace: Path | None = None) -> None:
    """Print where the UI is, once it is really there.

    ``workspace`` is the directory sessions get created in — printed for a
    host this command started, where it is this shell's cwd."""
    print("xarness web UI:", flush=True)
    for url in info.urls:
        print(f"  {url}", flush=True)
    if workspace is not None:
        print(f"  workspace: {workspace}", flush=True)
    if info.token:
        print(
            f"  token:     {info.token}\n"
            "  (enter it once in the UI; it is not stored on the host)",
            flush=True,
        )
    else:
        print(
            "  (loopback only, no token — a phone needs `--host 0.0.0.0`)",
            flush=True,
        )


def main(argv: list[str] | None = None) -> None:
    """Host process entrypoint: ``python -m xarness.host`` (auto-start mode)."""
    host = Host(persistent=False)
    try:
        asyncio.run(host.serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    # `-m xarness.host` (the spawn command): run the canonical module's
    # entrypoint, so the `__main__` copy never owns a second Host class.
    from xarness.host import main

    main()
