"""Headless chat session: all conversation state and logic, no UI.

One :class:`Session` owns the conversation, the provider client, the tool
registry, the sandbox, git tracking, the steering queue and the run state.
It runs in a host process and outlives every client: a turn keeps going
after the TUI that started it closes, and any number of clients attach to
the same event stream.

**One round, one home.** :meth:`_stream_round` streams exactly one model
response and folds it into the history; :meth:`_run_turn` is the loop
around it (execute the tool calls, inject steering, compact, repeat). Both
live here rather than in a separate controller object, so the profile, the
tools and the live-round state have exactly one owner.

**Single writer.** All mutation flows through one per-session command lock:
HTTP handlers ``await session.execute(...)`` — the asyncio.Lock (FIFO)
serializes commands, and the result goes only to the issuer. Pure
read-only queries (snapshots, diffs) bypass the lock; they are safe
because only the session mutates that state.

**Fan-out.** :meth:`_emit` pushes every event to every subscriber queue. A
client attaches through :meth:`subscribe`, which builds the snapshot
synchronously (no await between building it and registering the subscriber,
so no event can slip between the two) and then replays the live stream.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, fields as _dataclass_fields
from itertools import groupby
from pathlib import Path
from typing import Any

from . import compaction, protocol, session_store
from .client import ChatClient, StreamClient
from .compaction import CHARS_PER_TOKEN
from .config import (
    EFFORT_LEVELS,
    ConfigError,
    CotStrength,
    McpServerSettings,
    McpSettings,
    ProviderProfile,
    SandboxSettings,
    load_sectioned,
    resolve_api_key,
    save_mcp_settings,
    validate_filter_path,
)
from .conversation import (
    AssistantMessage,
    Conversation,
    Message,
    RollbackPlan,
    Timing,
    ToolCall,
    ToolMessage,
    TurnStats,
    Usage,
    is_summary,
    user_message,
)
from .errors import SessionError
from .gitwork import (
    GitWorktreeError,
    RevertConflict,
    TurnCheckpoint,
    missing_objects,
)
from .images import ImageRef
from .mcp import McpError, McpManager
from .probe import ModelFacts, peek, probe_profile, resolve_max_context
from .prompts import system_prompt
from .protocol import (
    Command,
    CommandResult,
    ContentDelta,
    Event,
    HistoryOutcome,
    MessageBody,
    MessagePage,
    Mode,
    PartialRound,
    ReasoningDelta,
    RoundComplete,
    SessionSummary,
    Snapshot,
    State,
    StreamEvent,
    ToolCallStarted,
)
from .sandbox import (
    SandboxConfig,
    SandboxRuntime,
    SandboxSession,
    SandboxUnavailable,
    ref_infos,
)
from .session_store import StoredSession
from .tools import DEFAULT_TIMEOUT, ToolRegistry, build_registry
from .util import Coalescer, parse_range, utcnow_iso as _utcnow
from .workspace import (
    UndoResult,
    WorkspaceState,
    load_workspace_mcp_servers,
    rebaseline,
    save_workspace_defaults,
    save_workspace_mcp_servers,
)

# Tools that can change the workspace; only these trigger a DiffChanged
# event (read_file/search tools cannot).
MUTATING_TOOLS = frozenset({"write_file", "edit_file", "run_bash"})

# Trailing debounce for DiffChanged after a mutating tool (one in flight).
DIFF_DEBOUNCE_SECONDS = 0.25

# Commands that rewrite conversation/workspace state — or change a setting
# (mode, effort, model, sandbox) the running turn is already using — are
# rejected while a turn or compaction is running.
IDLE_ONLY = (
    protocol.Rollback, protocol.Compact, protocol.SwitchModel,
    protocol.SetMode, protocol.SetEffort,
    protocol.SetSandbox, protocol.Filter,
    protocol.SetMcpServerScope, protocol.SetMcpToolEnabled,
    protocol.AddMcpServer,
)

# Commands that only touch a flag or a future: they skip the command lock, so
# a slow /accept (up to seconds of git) never delays a cancel or an answer.
# SetViewState lands here too: it only stores a view choice and schedules the
# debounced persist, so nothing may queue behind /accept.
LOCK_FREE = (protocol.Cancel, protocol.AnswerAsk, protocol.SetViewState)


@dataclass(slots=True)
class _QueuedSteer:
    """One steering message waiting for a round boundary."""

    text: str
    images: list[ImageRef] | None
    send_time: str


def _merge_steer(items: list[_QueuedSteer]) -> tuple[str, list[ImageRef] | None, str]:
    """Fold several steering messages into one user message: texts joined by a
    blank line (image tokens keep pointing at their attachment), images
    concatenated in send order, and the oldest send time."""
    text = "\n\n".join(item.text for item in items if item.text)
    images = [ref for item in items for ref in (item.images or [])]
    return text, images or None, items[0].send_time


LOG = logging.getLogger(__name__)

# One page of history when the client doesn't ask for a window: a screenful,
# small enough that a long chat opens as fast as a short one.
HISTORY_PAGE = 40
# The window GET …/messages defaults to: the newest page.
DEFAULT_HISTORY_WINDOW = f"[-{HISTORY_PAGE}:]"


def history_page(
    messages: list[Message], *, window: str = DEFAULT_HISTORY_WINDOW,
) -> tuple[int, int]:
    """The ``[start, end)`` slice ``window`` selects, aligned to whole turns.

    ``window`` is a Python-style range (see :func:`xarness.util.parse_range`),
    e.g. ``[-40:]`` or ``[10:20]``; ``"[:]"`` is the whole history. A window
    that would start mid-turn starts at that turn's user message instead, so
    a tool call is never separated from its result and a turn's footer stays
    with it: a window therefore ships *at least* what it asked for. The end
    is taken literally (clients walk back with the ``start`` a page
    returned, which is a turn boundary already).
    """
    start, end = parse_range(window, len(messages))
    if 0 < start < end:
        start = max(
            (index for index in range(start, 0, -1)
             if messages[index].role == "user"),
            default=0,
        )
    return start, end


# Characters of reasoning a slim page keeps: enough for a row's snippet and
# to know the thought existed; the block fetch fills the rest.
SLIM_REASONING = 160


def slim_message(message: Message) -> Message:
    """One history message without its bulk: tool arguments/output, and all
    but the head of the reasoning (the client needs that much to draw the
    thought's shape and row). :meth:`Session.message_body` fills the rest."""
    if message.role == "assistant":
        return message.model_copy(update={
            "reasoning": (message.reasoning or "")[:SLIM_REASONING],
            "tool_calls": [
                call.model_copy(update={"arguments_json": ""})
                for call in message.tool_calls or []
            ],
        })
    if message.role == "tool":
        return message.model_copy(update={"content": ""})
    return message


def _alive(task: asyncio.Task[None] | None) -> bool:
    """Whether a session still has a task doing the work it reports."""
    return task is not None and not task.done()


def _few_paths(paths: list[str], limit: int = 3) -> str:
    """A notice-sized list of paths: the first few plus a count of the rest."""
    shown = ", ".join(paths[:limit])
    return shown if len(paths) <= limit else f"{shown} (+{len(paths) - limit} more)"


REBASELINE_NOTICE = (
    "change tracking re-baselined: the snapshot store changed (git init, or "
    ".git removed) or its objects were pruned — /diff now measures from the "
    "files as they are"
)


@dataclass(slots=True)
class SessionParts:
    """Everything :class:`Session` needs, resolved by the host.

    Typed instead of a ``**``-splatted dict, so a mismatch with the
    ``Session`` constructor is a runtime error, not a silent extra kwarg. The
    field names match Session's keyword parameters; :meth:`build` constructs
    it, and the test suite keeps the two sets in step."""

    workspace: Path
    profile: ProviderProfile
    profile_name: str
    api_key: str | None
    config_path: Path | None
    sandbox: SandboxRuntime
    workspace_state: WorkspaceState | None
    tool_output_limit: int | None
    # The model a subagent of this session runs (a model key), resolved from
    # the preset's `subagent_model`.
    subagent_model: str | None = None
    # MCP servers this session may expose (from the config's `mcp` section).
    mcp: McpSettings = field(default_factory=McpSettings)
    # Workspace reference paths (shared per workspace, managed with /ref).
    workspace_refs: list[str] = field(default_factory=list)
    # Called after a workspace event so every agent in the repo refreshes
    # its diff; injected by the host (None outside it).
    notify_workspace: Callable[[], None] | None = None
    # Called whenever this session's listing row could have changed; the
    # host fans it out on the session-list stream (None outside it).
    notify_state: Callable[[Session], None] | None = None
    # Starts one subagent session for this one and returns its final message;
    # injected by the host, and None for a subagent itself (no nesting).
    spawn_subagent: Callable[[Session, str, str], Awaitable[str]] | None = None
    # Receives a child session's cumulative usage after each round, so the
    # parent's tool row can show it live.
    report_usage: Callable[[Usage], None] | None = None

    # Called when a draft session receives its first SendMessage and is
    # promoted to a real, listed, persisted session (None outside the host).
    on_promote: Callable[[Session], Awaitable[None]] | None = None

    def build(self, name: str, **overrides: Any) -> Session:
        """The :class:`Session` these parts describe. ``overrides`` are the
        constructor arguments decided per call (mode, draft, loaded state).

        The dataclass fields are forwarded under their own names, so adding a
        field needs no second list here; a field that stops matching
        ``Session`` raises ``TypeError`` at construction (the test suite pins
        both halves)."""
        fields = {f.name: getattr(self, f.name) for f in _dataclass_fields(self)}
        return Session(name=name, **fields, **overrides)


class Session:
    """One chat session: state, turn loop, tools, git tracking, fan-out."""

    def __init__(
        self,
        *,
        name: str,
        workspace: Path,
        profile: ProviderProfile,
        profile_name: str | None,
        api_key: str | None,
        conversation: Conversation | None = None,
        sandbox: SandboxRuntime | None = None,
        workspace_state: WorkspaceState | None = None,
        mode: Mode = "write",
        tool_output_limit: int | None = None,
        client: StreamClient | None = None,
        config_path: Path | None = None,
        no_save: bool = False,
        draft: bool = False,
        parent_id: str | None = None,
        workspace_refs: list[str] | None = None,
        notify_workspace: Callable[[], None] | None = None,
        notify_state: Callable[[Session], None] | None = None,
        on_promote: Callable[[Session], Awaitable[None]] | None = None,
        subagent_model: str | None = None,
        spawn_subagent: Callable[[Session, str, str], Awaitable[str]] | None = None,
        report_usage: Callable[[Usage], None] | None = None,
        view: protocol.ViewState | None = None,
        mcp: McpSettings | None = None,
        mcp_manager: McpManager | None = None,
    ) -> None:
        self.name = name
        # Set only for a subagent's session: the session that spawned it.
        self.parent_id = parent_id
        # The listing's display title, generated once from the first user
        # input (see session_store.session_title); None until then.
        self.title: str | None = None
        self.workspace = workspace
        self.profile = profile
        self.profile_name = profile_name
        self.api_key = api_key
        self.config_path = config_path
        self.sandbox = sandbox or SandboxRuntime()
        self.sandbox.set_mode(mode)
        self.workspace_state = workspace_state
        self.mode: Mode = mode
        # The clients' saved view choices for this session (the /diff panel's
        # scope chip); a saved session restores them on load.
        self.view = view or protocol.ViewState()
        # The model a subagent of this session runs (see Host.spawn_subagent).
        self.subagent_model = subagent_model
        # Bound here, not in the host, which builds the parts before this
        # session exists. A subagent has nobody to ask and cannot nest, so it
        # gets neither capability — enforced on this one invariant, because a
        # reloaded child's parts DO carry the host's spawn callable.
        self._spawn_subagent = (
            None if spawn_subagent is None or parent_id is not None
            else lambda prompt, mode_arg: spawn_subagent(self, prompt, mode_arg)
        )
        self._ask_callback = None if parent_id is not None else self._ask_user
        self._report_usage = report_usage
        # MCP servers are host-side subprocesses. A subagent shares its
        # parent's manager (and therefore its already-running processes);
        # only the owner closes them.
        self._owns_mcp = mcp_manager is None
        # The owner reads this workspace's server overrides; a subagent
        # shares the parent's manager and therefore its already-loaded ones.
        self.mcp = mcp_manager or McpManager(
            mcp or McpSettings(), workspace,
            workspace_servers=load_workspace_mcp_servers(workspace),
        )
        self.tool_registry = self._build_registry()
        if tool_output_limit is not None:
            self.tool_registry.max_output_chars = tool_output_limit

        # The conversation, its provider client and the live-round state are
        # the session's own: one owner, no second copy to keep in step.
        self.conversation = conversation or Conversation()
        self._client = client or ChatClient(profile, api_key)
        # Cumulative session spend, folded together from every round's usage
        # — including compaction's own summarization round and everything an
        # /undo later removes. Monotonic: it counts everything ever spent.
        self.usage_total = Usage(input_tokens=0, output_tokens=0)
        # Usage of the most recent round, kept for the status payload
        # (instead of re-scanning the message list on every status emit).
        self.last_usage = Usage(input_tokens=0, output_tokens=0)
        # The live round currently streaming — ONE accumulator for its
        # reasoning, answer text and tool calls, read by the snapshot, the
        # cancel path and the persist path.
        self.partial_round = PartialRound()
        # The system prompt is derived at request time (never persisted).
        self.system_prompt: str | None = None
        self._refresh_system_prompt()

        # Run state. Nothing stores "running"/"idle": the tasks below are
        # the state (see the property), so a task that dies without running
        # its teardown can never leave a session claiming work it stopped.
        self._compacting = False
        self._turn_task: asyncio.Task[None] | None = None
        self._compact_task: asyncio.Task[None] | None = None
        # The turn task currently inside its end-of-turn teardown. It is
        # NOT cancellable any more: a CancelledError delivered in the
        # teardown would skip the state flip to idle and strand the
        # session reporting a turn that no longer exists.
        self._finishing_turn: asyncio.Task[None] | None = None
        # Steering queue — send_time is when the client sent it, not when it
        # is injected.
        self._queued: list[_QueuedSteer] = []
        # Pending ask-tool prompt. Any client may answer; first answer wins.
        self._pending_ask: protocol.PendingAsk | None = None
        self._pending_ask_future: asyncio.Future[str | None] | None = None
        # Workspace reference paths (kept separate from the sandbox profile's
        # own auto_include_refs; the effective list is computed when the
        # sandbox is built).
        self.workspace_refs: list[str] = list(workspace_refs or [])
        # no_session: the client asked for an unsaved conversation — _persist
        # becomes a no-op and nothing is ever written to the session store.
        self.no_save = no_save
        # Draft session: hosted so every pre-session slash command uses the
        # exact same session endpoints, but unlisted and unpersisted until
        # its first SendMessage promotes it.
        self.draft = draft
        self._notify_workspace_cb = notify_workspace
        # Told whenever the listing row could have changed (state, pending
        # ask, attached clients). The host fans it out to GET /v1/events
        # subscribers; None outside the host (tests, direct use).
        self._notify_state_cb = notify_state
        self._on_promote = on_promote
        # Cached pending-diff totals for the /sessions +/- columns. The host
        # maintains these from workspace events (one git diff per workspace,
        # fanned out to every session in it); the listing itself never runs
        # git. See Host.refresh_stats.
        self.pending_additions = 0
        self.pending_deletions = 0
        # Content-addressed image blobs for this session's messages.
        self.images = session_store.SessionImageStore(
            self.name, persist=not no_save and not draft,
        )

        # Coalesced background persistence and standalone diff refresh.
        self._persister = Coalescer(self._write_once)
        self._differ = Coalescer(
            self._emit_diff_changed, delay=DIFF_DEBOUNCE_SECONDS,
        )
        # One shared MCP-startup task (see ensure_mcp): attaching and
        # loading must never wait on a server handshake.
        self._mcp_task: asyncio.Task[None] | None = None
        # Provider facts (context length, effort levels), probed in the
        # background when the profile says "auto"; see ensure_facts.
        self._facts: ModelFacts | None = None
        self._facts_task: asyncio.Task[None] | None = None
        # The tool call currently executing (if any). A session whose model
        # has handed off to a tool is waiting on it, not generating: /sessions
        # shows that as "waiting" (a subagent call can run for minutes).
        # ``_executing_calls`` counts parallel subagents so the first one to
        # finish does not clear the status while its sibling still runs.
        self._executing_tool: str | None = None
        self._executing_calls = 0

        # Fan-out.
        self._subscribers: list[asyncio.Queue[Event]] = []
        # Said once to a client when it attaches (an event emitted now would
        # reach nobody): the workspace re-baselined because the store its
        # baseline lived in no longer holds it — git init, or a prune.
        self._attach_notice: protocol.Notice | None = None
        if workspace_state is not None and workspace_state.reset_reason:
            workspace_state.reset_reason = None
            self._attach_notice = protocol.Notice(text=REBASELINE_NOTICE)

        # Command serialization (FIFO).
        self._cmd_lock = asyncio.Lock()
        self._closed = False

    # ------------------------------------------------------------------
    # construction

    @classmethod
    async def load(
        cls,
        name: str,
        *,
        parts: SessionParts,
        state: StoredSession,
    ) -> Session:
        """Host a saved session: load its conversation and rebind tracking.

        ``state`` is the already-loaded StoredSession (the host loads it in a
        worker thread, off the event loop)."""
        session = parts.build(
            name, conversation=state.conversation,
            mode=state.mode or "write", parent_id=state.parent_id,
            view=state.view,
        )
        session.title = state.title
        # Restore the persisted token counters so the client's footer shows
        # real in/out/ctx immediately instead of 0 until the next round.
        session.usage_total = state.usage_total
        session.last_usage = state.last_usage
        # A loaded session can never have a running turn: a crash (or a
        # kill) left any open ones behind. Close them all — a turn left
        # "open" forever makes open_turn() return stale results. A tracked
        # crashed turn's after state is the workspace as it is now, so the
        # edits it managed to make before the crash stay revertible.
        repaired = session.conversation.close_crashed_turns()
        if repaired and session.workspace_state is not None:
            try:
                current = await session.workspace_state.observe()
            except GitWorktreeError:
                current = None
            for turn in repaired:
                turn.after_tree = current or turn.after_tree
        # The loaded history is on disk by definition: the first write must
        # not rewrite it.
        session.conversation.mark_clean()
        # A session saved mid-turn can carry tool calls with no result; give
        # them synthetic answers so the next request is valid.
        session._repair_tool_calls()
        # A checkpoint's trees are store-local like the baseline: a turn
        # whose trees the store no longer holds is untracked (never a
        # /undo against a dead object).
        await session._drop_dead_checkpoints()
        return session

    async def _drop_dead_checkpoints(self) -> None:
        """Untrack turns whose checkpoint trees the store no longer holds —
        the state a turn without tracking already has, so /undo skips them
        instead of reading git objects that are gone."""
        ws = self.workspace_state
        turns = [t for t in self.conversation.turns.values() if t.before_tree]
        if ws is None or not turns:
            return
        missing = await missing_objects(ws.root, ws.git_env(), (
            tree for t in turns
            for tree in (t.before_tree, t.after_tree,
                         *(c.before_tree for c in t.children),
                         *(c.after_tree for c in t.children)) if tree
        ))
        for turn in turns:
            if missing & {turn.before_tree, turn.after_tree}:
                turn.before_tree, turn.after_tree, turn.baseline_tree = None, "", ""
                turn.children = []
            # A child turn whose trees are gone goes with them; a parent whose
            # trees are gone drops all of them (its own checkpoint is dead).
            turn.children = [
                c for c in turn.children
                if not (missing & {c.before_tree, c.after_tree})
            ]

    # ------------------------------------------------------------------
    # MCP

    def _mcp_pending(self) -> bool:
        """True when MCP still needs a startup (not started, not closed, and
        at least one enabled server)."""
        return (
            not self.mcp.started and not self._closed
            and self.mcp.has_enabled_servers
        )

    async def prepare_mcp(self) -> None:
        """Connect the configured MCP servers once, then rebuild the tools.

        Never call this on the attach path: a broken server can take its
        whole ``startup_timeout`` to fail, and the snapshot/status payload
        does not need a started server. Use :meth:`ensure_mcp` (a shared
        background task) and await it where a tool schema is actually
        needed — a turn, or ``/tools``."""
        # Nothing to connect: leave the registry alone. Rebuilding it would
        # only reproduce the current tool set, and a caller that replaced
        # ``tool_registry`` (tests, a custom host) would lose its tools.
        if not self._mcp_pending():
            return
        await self.mcp.start()
        self._rebuild_tools()

    def ensure_mcp(self) -> asyncio.Task[None] | None:
        """Start MCP in the background exactly once; returns the shared task.

        ``None`` means there is nothing to wait for — no server is enabled,
        MCP is already up, or the session is closed. Callers await the
        returned task where a tool schema is needed (a turn, ``/tools``);
        the host fires it off right after a session is loaded or created so
        the servers are usually up by then, and attaching never awaits it.

        Returning ``None`` rather than a finished task matters: awaiting a
        finished task still yields to the loop, and turn startup is
        synchronous on purpose (see ``_start_turn``)."""
        if not self._mcp_pending():
            return None
        task = self._mcp_task
        if task is not None and not task.done():
            return task
        task = asyncio.get_running_loop().create_task(self._start_mcp())
        self._mcp_task = task
        return task

    def ensure_facts(self, refresh: bool = False) -> None:
        """Probe the provider for context/effort facts in the background.

        Fired at create/load and on every model switch (``refresh`` re-fetches
        rather than trusting probe's process cache); never awaited. When it
        lands the status is re-emitted, so the footers show real numbers."""
        if refresh and _alive(self._facts_task):
            self._facts_task.cancel()  # a probe for the previous model
        if refresh or not _alive(self._facts_task):
            self._facts_task = asyncio.get_running_loop().create_task(
                self._probe_facts(refresh),
            )

    async def _probe_facts(self, refresh: bool = False) -> None:
        try:
            self._facts = await probe_profile(self.profile, self.api_key, refresh=refresh)
        except Exception as exc:  # noqa: BLE001 - a probe must never kill the session
            LOG.warning("model facts probe failed: %s", exc)
        self._check_effort()
        self._emit_status()

    def _efforts(self) -> list[str] | None:
        """The provider's advertised effort levels, minus the ones this
        client cannot send (None = the provider is silent)."""
        efforts = self._facts.efforts if self._facts is not None else None
        return None if efforts is None else [e for e in efforts if e in EFFORT_LEVELS]

    def _check_effort(self, notice: bool = True) -> None:
        """A level is kept only if the probe confirmed it; anything else
        falls back to "auto" (the parameter is not sent, so the provider's
        default applies)."""
        strength, efforts = self.profile.cot_strength, self._efforts()
        if strength in (CotStrength.OFF, CotStrength.AUTO) or (
            efforts is not None and strength.value in efforts
        ):
            return
        LOG.info(
            "effort %r not offered by %s (%s); using provider default",
            strength.value, self.profile.model_id, efforts,
        )
        self._apply_effort(CotStrength.AUTO)
        if notice:
            self._emit_notice(
                f"reasoning effort '{strength.value}' is not offered by "
                f"{self.profile.model_id} "
                f"({', '.join(efforts) if efforts else 'none advertised'}); "
                "using the provider's default",
            )

    def _apply_effort(self, strength: CotStrength) -> None:
        """Swap the profile for one with ``strength`` (session-local)."""
        profile = self.profile.model_copy(update={"cot_strength": strength})
        if switch := getattr(self._client, "switch_profile", None):
            switch(profile, self.api_key)
        self.profile = profile

    @property
    def max_context(self) -> int:
        """The resolved context window ("auto" = the probed provider value)."""
        return resolve_max_context(self.profile, self._facts)

    async def _start_mcp(self) -> None:
        """Run :meth:`prepare_mcp` in the background, swallowing failures.

        No status event: ``Status`` carries no tool information, the tool
        list is fetched by whoever opens /tools, and the first turn awaits
        this task before it builds its request."""
        try:
            await self.prepare_mcp()
        except Exception as exc:  # noqa: BLE001 - never kill the session over a server failure
            LOG.warning("MCP startup failed for %s: %s", self.name, exc)

    async def tools_info(self) -> protocol.ToolsInfo:
        """The effective tools (built-ins plus enabled MCP tools) and every
        configured MCP server, failed and disabled ones included.

        Server processes are started lazily here too, so opening /tools is
        enough to make a newly configured server available."""
        if (task := self.ensure_mcp()) is not None:
            await task
        return protocol.ToolsInfo(
            tools=[
                protocol.ToolInfo(
                    name=tool.name, source=tool.source,
                    description=tool.description,
                )
                for tool in self.tool_registry.tools()
            ],
            servers=self.mcp.statuses(),
        )

    def _mcp_state(self, name: str) -> str:
        """One server's status word ("connected", "unavailable", …, or
        "configured" for a name the manager does not know)."""
        return next(
            (server.status for server in self.mcp.statuses()
             if server.name == name),
            "configured",
        )

    def _save_mcp_choice(self, *, workspace_only: bool = False) -> None:
        """Persist MCP config or per-workspace overrides; non-fatal on error."""
        try:
            if workspace_only:
                save_workspace_mcp_servers(self.workspace, self.mcp.workspace_servers)
            elif self.config_path is not None:
                save_mcp_settings(self.config_path, self.mcp.settings)
        except (ConfigError, OSError, sqlite3.Error) as exc:
            what = "mcp workspace scope" if workspace_only else "mcp settings"
            self._emit_notice(f"{what} changed for this session only: {exc}", "warn")

    async def _apply_mcp(
        self, change: Callable[[], Awaitable[None]], *, save_workspace: bool = False,
    ) -> None:
        """Run one MCP change: persist it, rebuild the tools, push status."""
        try:
            await change()
        except McpError as exc:
            raise SessionError(str(exc)) from None
        self._save_mcp_choice()
        if save_workspace:
            self._save_mcp_choice(workspace_only=True)
        self._rebuild_tools()
        self._emit_status()

    async def _cmd_set_mcp_server_scope(
        self, command: protocol.SetMcpServerScope,
    ) -> CommandResult:
        await self._apply_mcp(
            lambda: self.mcp.set_server_scope(command.name, command.scope),
            save_workspace=True,
        )
        self._emit_notice(f"mcp {command.name}: {self._mcp_state(command.name)}")
        return CommandResult()

    async def _cmd_set_mcp_tool_enabled(
        self, command: protocol.SetMcpToolEnabled,
    ) -> CommandResult:
        await self._apply_mcp(lambda: self.mcp.set_tool_enabled(
            command.server, command.tool, command.enabled,
        ))
        return CommandResult()

    async def _cmd_add_mcp_server(
        self, command: protocol.AddMcpServer,
    ) -> CommandResult:
        settings = McpServerSettings.from_spec(command)
        await self._apply_mcp(lambda: self.mcp.add_server(command.name, settings))
        state = self._mcp_state(command.name)
        self._emit_notice(
            f"mcp {command.name}: {state}" if state == "connected" else
            f"mcp {command.name}: configured ({state})"
        )
        return CommandResult()

    # ------------------------------------------------------------------
    # lifecycle

    async def stop(self) -> None:
        """Cancel a running turn or compaction and flush pending writes."""
        self._closed = True
        await self._cancel_and_wait(self._turn_task)
        await self._cancel_and_wait(self._compact_task)
        self._compact_task = None
        self._compacting = False
        await self._differ.cancel()
        # A background MCP handshake must not outlive the session (and the
        # owner closes the servers right below).
        await self._cancel_and_wait(self._mcp_task)
        self._mcp_task = None
        await self._flush_persist()
        # Close the sandbox shell here (not only on host eviction) so every
        # path — explicit unload, delete, eviction, shutdown — releases it.
        await self.sandbox.close()
        # Only the owner closes MCP processes; a subagent shares its
        # parent's manager and must leave it running.
        if self._owns_mcp:
            await self.mcp.close()
        # Release the provider connection pool.
        client = self._client
        if client is not None and hasattr(client, "aclose"):
            await client.aclose()

    @property
    def is_active(self) -> bool:
        """True while running, compacting, waiting on an ask, or holding an
        open event stream. Attached clients alone do not keep the host up."""
        return (
            self.state != "idle"
            or self._pending_ask is not None
            or bool(self._subscribers)
        )

    async def shutdown(self, notice: str | None = None) -> None:
        """Close the session for good: cancel a running turn, stop the loops
        and sandbox shell, emit the closing notices, and release every
        subscriber. Used by the host's delete/unload paths."""
        # stop() already flushed the pending persist.
        await self.stop()
        if notice:
            self._emit(protocol.Notice(text=notice, level="info"))
        self._emit(protocol.SessionDeleted(name=self.name))
        for queue in list(self._subscribers):
            self.unsubscribe(queue)

    @property
    def state(self) -> State:
        """The activity state, derived from the work that causes it: a
        session can never claim a turn nobody is running."""
        if self._compacting:
            return "compacting"
        return "running" if _alive(self._turn_task) else "idle"

    @property
    def pending_ask(self) -> protocol.PendingAsk | None:
        return self._pending_ask

    def summary(self) -> SessionSummary:
        """The list row for this hosted session."""
        state = self.state
        # A pending ask (the user owes it an answer) and a tool call in
        # flight both block the turn itself, so they read as their own
        # state in every activity state: "ask" for the first, "waiting"
        # for the second (a subagent call can run for minutes).
        if self.pending_ask is not None:
            state = "ask"
        elif self._executing_tool is not None:
            state = "waiting"
        # Active derives from the same predicate the grace loop uses. This
        # object is a live Session, so it is hosted by definition — a fully
        # idle warm session reads ``idle``, not ``saved``; only the meta row
        # of a released session says saved.
        active = self.is_active
        return SessionSummary(
            name=self.name, workspace=str(self.workspace),
            state=state, hosted=True,
            active=active, clients_attached=self.clients_attached,
            title=self.title,
            model=self.profile_name, mode=self.mode, sandbox=self.sandbox.name,
            last_user_message_at=self.last_user_message_at(),
            # O(1): no copy of the visible slice. Called on every state
            # broadcast now.
            message_count=self.conversation.visible_count(),
            input_tokens=self.usage_total.input_tokens,
            output_tokens=self.usage_total.output_tokens,
            parent_id=self.parent_id,
            tracking=self.workspace_state is not None,
            additions=self.pending_additions,
            deletions=self.pending_deletions,
        )

    # ------------------------------------------------------------------
    # fan-out

    def _emit(self, event: Event) -> Event:
        """Fold live tool-exec state into the snapshot and push the event."""
        if event.type in ("tool_output_delta", "tool_finished"):
            self.partial_round.apply(event)
        for queue in self._subscribers:
            queue.put_nowait(event)
        return event

    def _reset_partial(self) -> None:
        """Drop the live round state (turn start, turn end, round boundary)."""
        self.partial_round = PartialRound()

    def subscribe(
        self, *, window: str | None = None, slim: bool = False,
    ) -> tuple[Snapshot, asyncio.Queue[Event]]:
        """Build the attach snapshot and register a subscriber.

        Synchronous on purpose: no await between building the snapshot and
        registering the queue, so the stream cannot move in between (no
        gap, no duplicate). ``window``/``slim`` window the history exactly
        as :meth:`snapshot` does."""
        snapshot = self.snapshot(window=window, slim=slim)
        queue: asyncio.Queue[Event] = asyncio.Queue()
        self._subscribers.append(queue)
        if self._attach_notice is not None:
            queue.put_nowait(self._attach_notice)
            # Said once: a client attaching later did not just watch the
            # workspace re-baseline.
            self._attach_notice = None
        # Attaching changes ``clients_attached`` and can make a warm idle
        # session active; the listing gets that without waiting for a poll.
        self._notify_state()
        return snapshot, queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)
            self._notify_state()


    @property
    def clients_attached(self) -> int:
        return len(self._subscribers)

    # ------------------------------------------------------------------
    # snapshots and status

    def status(self) -> protocol.Status:
        """The whole client-facing state: activity plus config."""
        return protocol.Status(
            session_name=self.name,
            workspace=str(self.workspace),
            mode=self.mode,
            model_name=self.profile_name or "",
            model_id=self.profile.model_id,
            cot_strength=self.profile.cot_strength.value,
            max_context=self.max_context,
            effort_options=self._efforts(),
            auto_compact=self.profile.auto_compact,
            auto_compact_threshold=self.profile.auto_compact_threshold,
            keep_reasoning=self.profile.keep_reasoning,
            sandbox_name=self.sandbox.name,
            filter_list=(
                list(self.sandbox.settings.filter_list)
                if self.sandbox.settings is not None else []
            ),
            refs=self._ref_infos(),
            use_sandbox=self.sandbox.use_sandbox,
            enable_tracking=self.workspace_state is not None,
            supports_vision=self.profile.supports_vision,
            state=self.state,
            usage_total=self.usage_total,
            last_usage=self.last_usage,
            queued=[
                protocol.QueuedMessage(text=item.text, images=item.images)
                for item in self._queued
            ],
            pending_ask=self.pending_ask,
            clients_attached=self.clients_attached,
            view=self.view,
        )

    def quit_verdict(self) -> protocol.QuitVerdict:
        """What a client about to disconnect must do (the quit menu's input).

        Asking is only meaningful when the closing client is the last one
        watching work that is still in flight: otherwise the turn keeps
        streaming to someone else and quitting is just one viewer leaving.
        The requester is assumed to hold one of the attached streams, so one
        is subtracted from the count."""
        others = max(0, self.clients_attached - 1)
        return protocol.QuitVerdict(
            ask=(self.state in ("running", "compacting")
                 or self._pending_ask is not None) and others == 0,
            state=self.state,
            pending_ask=self._pending_ask is not None,
            other_clients=others,
        )

    def snapshot(
        self, *, window: str | None = None, slim: bool = False,
    ) -> Snapshot:
        """Client-facing state (synchronous; see :meth:`subscribe`).

        ``window`` selects the ``messages`` slice (a Python-style range, see
        :func:`history_page`) and says where it starts; ``None`` keeps the
        whole history (the TUI's attach). ``slim`` strips the tool bodies
        and truncates reasoning, so a first frame is headers + prose and a
        row hydrates on demand."""
        page = self.message_page(window=window or "[:]", slim=slim)
        return Snapshot(
            status=self.status(),
            partial_round=self.partial_round or None,
            page=page,
        )

    def message_page(
        self, *, window: str | None = None, slim: bool = False,
    ) -> MessagePage:
        """One page of history (see :func:`history_page`); a missing
        ``window`` is the newest page. ``slim`` drops the bodies (see
        :func:`slim_message`)."""
        messages = self.conversation.messages
        start, end = history_page(
            messages, window=window or DEFAULT_HISTORY_WINDOW,
        )
        page = messages[start:end]
        return MessagePage(
            messages=[slim_message(m) for m in page] if slim else page,
            start=start,
            total=len(messages),
            has_more=start > 0,
            slim=slim,
        )

    def message_body(self, index: int, *, content: bool = True) -> MessageBody:
        """The full text of one round: message ``index``, plus the tool
        results that answered its calls. ``content=False`` leaves those
        results' text out, so a block can fetch only its row headers."""
        messages = self.conversation.messages
        if not 0 <= index < len(messages):
            raise SessionError(f"no message at index {index}")
        end = index + 1
        while end < len(messages) and messages[end].role == "tool":
            end += 1
        body = messages[index:end]
        if not content:
            body = [
                m.model_copy(update={"content": ""}) if m.role == "tool" else m
                for m in body
            ]
        return MessageBody(index=index, messages=body)

    def last_user_message_at(self) -> str | None:
        """Latest user send_time (see Conversation.last_user_message_at)."""
        return self.conversation.last_user_message_at()

    # ------------------------------------------------------------------
    # commands: serialized by the per-session lock

    async def execute(self, command: Command) -> CommandResult:
        """Run one command under the session lock and return its result.

        A rejected command raises :class:`SessionError` (the API's 400); the
        client only retries on a transport error, where the request was never
        delivered, so there is nothing to dedupe."""
        if isinstance(command, LOCK_FREE):
            # Only touches a flag or a future: no lock, so a slow /accept
            # (seconds of git) can never delay a cancel or an answer.
            return await self._dispatch(command)
        async with self._cmd_lock:
            return await self._dispatch(command)

    async def _dispatch(self, command: Command) -> CommandResult:
        if isinstance(command, IDLE_ONLY) and self.state != "idle":
            raise SessionError(
                "wait for the current turn or compaction to finish first"
            )
        handler = _COMMAND_HANDLERS.get(type(command))
        if handler is None:
            raise SessionError(f"unsupported command: {type(command).__name__}")
        result = handler(self, command)
        return await result if asyncio.iscoroutine(result) else result

    # ------------------------------------------------------------------
    # state

    def _set_compacting(self, compacting: bool) -> None:
        """Enter/leave the compacting state (a flag: the tasks are the rest
        of the state) and push the new status."""
        if self._compacting == compacting:
            return
        self._compacting = compacting
        self._emit_status()

    async def wait_idle(self) -> None:
        """Wait for the running turn and compaction (if any) to finish,
        including their teardown and the queued message it starts."""
        while alive := {
            task for task in (self._turn_task, self._compact_task)
            if _alive(task)
        }:
            await asyncio.wait(alive)

    def _emit_status(self) -> None:
        """Push the current status to every client, and to the host's
        session-list watchers (the summary carries the state word)."""
        self._emit(protocol.StatusChanged(status=self.status()))
        self._notify_state()

    def _notify_state(self) -> None:
        """Tell the host the listing row may have changed.

        Sync and cheap on purpose: it is called from state transitions that
        happen inside the loop (and from subscribe/unsubscribe). The host
        turns each call into a summary frame for the session list."""
        if self._notify_state_cb is not None:
            self._notify_state_cb(self)

    def _emit_notice(self, text: str, level: protocol.Level = "info") -> None:
        self._emit(protocol.Notice(text=text, level=level))

    def _commit_history(self, outcome: HistoryOutcome) -> None:
        """Persist and broadcast the rewritten history in one step."""
        self._persist()
        # The newest page, not the whole history: a rewrite of a long chat
        # would otherwise ship every message to every client.
        self._emit(protocol.HistoryReplaced(
            snapshot=self.snapshot(window=DEFAULT_HISTORY_WINDOW),
            outcome=outcome,
        ))

    async def _emit_diff_changed(self) -> None:
        """Push the pending-changes summary to attached clients.

        Only when someone is attached (the computation snapshots the
        workspace) and git tracking exists. Mutating tools and turn end call
        this; clients no longer poll after every tool result."""
        if self.workspace_state is None or not self._subscribers:
            return
        try:
            summary = await self.diff_info(None)
        except SessionError:
            return
        self._emit(protocol.DiffChanged(summary=summary))

    # ------------------------------------------------------------------
    # commands

    async def _cmd_send(self, command: protocol.SendMessage) -> CommandResult:
        # Resolve the API key before promoting or starting a turn: a draft
        # session may have been opened before the key was configured (so
        # /tools, /diff, /model still worked without one).
        if self.profile.api_key_env and not self.api_key:
            try:
                api_key = resolve_api_key(self.profile)
            except ConfigError as exc:
                raise SessionError(str(exc)) from exc
            self.api_key = api_key
            if switch := getattr(self._client, "switch_profile", None):
                switch(self.profile, api_key)
        # Images must exist in the store before send: a missing blob would
        # degrade to a text token on the wire, silently losing the image.
        for ref in command.images or []:
            if self.images.load(ref.id) is None:
                raise SessionError(
                    f"image {ref.id[:12]}… ({ref.name!r}) was never uploaded "
                    "— PUT it to /sessions/{name}/images/{id} first"
                )
        if self.draft:
            # First real message promotes this draft to a listed, persisted
            # session (and flushes any in-memory uploaded images to disk).
            self.draft = False
            if not self.no_save:
                self.images.enable_persistence()
            if self._on_promote is not None:
                await self._on_promote(self)
        if self.state != "idle":
            # Steering: queued until the next round boundary (or turn end).
            self._queued.append(_QueuedSteer(
                command.text, command.images or None, _utcnow(),
            ))
            self._emit_status()
            return CommandResult()
        await self._start_turn(command.text, command.images or None)
        return CommandResult()

    async def _start_turn(self, text: str, images: list[ImageRef] | None) -> None:
        self._remember_defaults()
        task = asyncio.get_running_loop().create_task(
            self._run_turn(text, images)
        )
        # Set synchronously, BEFORE the task can run: the lock can dispatch
        # the next queued command before the turn task gets its first slot,
        # and an idle state would let a back-to-back send start a second turn
        # instead of steering the first.
        self._turn_task = task
        task.add_done_callback(self._on_turn_done)
        self._emit_status()
        # Yield once so the turn task actually starts: a task cancelled
        # before its first step never runs its cleanup.
        await asyncio.sleep(0)

    def _cancellable(self, task: asyncio.Task[None] | None) -> bool:
        """Whether cancelling ``task`` is safe.

        Not while it is already unwinding (a second ``CancelledError`` lands
        in its cleanup and aborts the state flip), nor while it is in
        ``_close_out_turn`` — which runs after a *normal* turn end and so has
        no pending cancellation to detect."""
        return (
            _alive(task)
            and task is not self._finishing_turn
            and not task.cancelling()
        )

    async def _cancel_and_wait(self, task: asyncio.Task[None] | None) -> None:
        """Cancel a task if it is cancellable, then let it finish unwinding."""
        if self._cancellable(task):
            task.cancel()
        if _alive(task):
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: S110,BLE001 - cancellation must not escape
                pass

    def _cancel_work(self) -> None:
        """Cancel the running turn and/or compaction (if any).

        Their cleanup is what starts the next queued message (or leaves the
        session idle), so both cancel paths are just this."""
        for task in (self._turn_task, self._compact_task):
            if self._cancellable(task):
                task.cancel()

    def _on_turn_done(self, task: asyncio.Task[None]) -> None:
        """Report a turn whose task died inside its own teardown (an
        exception, or a cancel before its first step): nothing else would
        announce an end the clients are still waiting for."""
        if self._turn_task is not task:
            return  # the normal teardown already ended the turn
        self._turn_task = None
        self._reset_partial()
        self._emit_status()
        self._emit(protocol.TurnEnded(outcome="failed"))
        self._emit_notice(
            "the turn ended unexpectedly and was reset to idle", "error",
        )

    def _on_compact_done(self, task: asyncio.Task[None]) -> None:
        """Clear the compacting flag a task that died before its first step
        never cleared — a stuck session is never idle again."""
        if self._compact_task is task:
            self._compact_task = None
            self._set_compacting(False)

    def _cmd_cancel(self) -> CommandResult:
        self._cancel_work()
        return CommandResult()

    def _cmd_answer_ask(self, command: protocol.AnswerAsk) -> CommandResult:
        pending = self._pending_ask
        future = self._pending_ask_future
        if pending is None or future is None or pending.ask_id != command.ask_id:
            raise SessionError("no ask is pending with that id")
        if future.done():
            # First answer wins; later ones are rejected.
            raise SessionError("the ask was already answered")
        future.set_result(command.answers)
        self._emit(protocol.AskResolved(
            ask_id=command.ask_id, answers=command.answers,
        ))
        return CommandResult()

    def _cmd_flush_queued(self) -> CommandResult:
        """Send the queued messages now: cancel the running turn or
        compaction; the cleanup starts them immediately, merged into one."""
        if self.state == "idle" or not self._queued:
            return CommandResult()
        self._cancel_work()
        return CommandResult()

    def _cmd_discard_queued(self) -> CommandResult:
        """Drop every steering message waiting for a round boundary."""
        if self._queued:
            self._queued.clear()
            self._emit_status()
        return CommandResult()

    async def _cmd_rollback(self, command: protocol.Rollback) -> CommandResult:
        """/undo (drop the last turn, put its user message back in the
        input), /retry (drop it and resend it), or click-to-undo to an
        earlier message."""
        label = "retry" if command.resend else "undo"
        if command.message_id is not None:
            message = self.conversation.message_by_id(command.message_id)
            if message is None:
                raise SessionError("no user message with that id in this session")
            plan = self.conversation.rollback_plan_to(message)
            scope = "messages from here on"
        else:
            plan = self.conversation.rollback_plan()
            scope = "last turn"
        if plan is None:
            self._emit_notice(f"nothing to {label}")
            return CommandResult()
        if plan.widened:
            self._emit_notice(
                "that message was sent mid-turn: undone from the start of "
                "the turn it landed in",
            )
        return await self._apply_rollback(plan, resend=command.resend, scope=scope)

    async def _apply_rollback(
        self, plan: RollbackPlan, resend: bool, scope: str = "last turn",
    ) -> protocol.CommandResult:
        """Carry out a rollback plan: rewrite the history, revert the files,
        broadcast HistoryReplaced, and report what happened."""
        if not plan.compaction:
            label = "retry" if resend else "undo"
            accepted = any(
                (turn := self.conversation.turns.get(turn_id)) is not None
                and self.workspace_state is not None
                and turn.baseline_tree != self.workspace_state.baseline_tree
                for turn_id in plan.revert_turns
            )
            try:
                result = await self._revert_changes(plan.revert_turns)
            except RevertConflict as exc:
                raise SessionError(
                    f"/{label} conflict: the turn's files changed since it "
                    f"ended — nothing was changed\n{exc}"
                ) from exc
            reverted = result.turns
            # Only turns whose edits were really reversed stay in the plan:
            # one with no recorded paths must not read as "file edits
            # reverted" when not a byte moved.
            plan.revert_turns = reverted
            if accepted and not reverted:
                # The files did change — /accept already locked them in, so say
                # that instead of "no file edits to revert".
                self._emit_notice(
                    f"/{label}: those edits were already accepted — nothing to revert",
                )
            if result.skipped:
                # Ignored, binary and oversized paths never enter a snapshot,
                # so their content is not kept to restore: say they stayed.
                self._emit_notice(
                    f"/{label}: ignored or untracked paths left as they are: "
                    f"{_few_paths(result.skipped)}",
                )
            # A rollback moves the files too: re-account the workspace before
            # persisting, or the reverted state would look like external drift
            # on the next resume.
            if self.workspace_state is not None:
                try:
                    await self.workspace_state.refresh()
                except GitWorktreeError:
                    pass
                # The reverted files move the pending diff for every agent in
                # this workspace: nudge the host's refresh (session totals +
                # per-viewer DiffChanged) as /accept and /reject do, or the
                # counters keep the numbers from before the undo.
                self._workspace_changed()
        self.conversation.apply_rollback(plan)
        # The truncation invalidated rows on disk from the cut onward; the
        # conversation lowered its persist watermark itself.
        if plan.compaction:
            note = "compaction_undo"
        elif self.workspace_state is None:
            note = "no_tracking"
        elif not plan.revert_turns:
            note = "no_edits"
        else:
            note = "reverted"
        self._commit_history(protocol.RollbackOutcome(
            scope=scope, reverted=len(plan.revert_turns),
            resend=resend, note=note,
        ))
        if resend and not plan.compaction:
            # A compaction undo has no user message to resend: starting a
            # turn with empty text would send a blank message to the model.
            await self._start_turn(plan.user_text, plan.images)
            return CommandResult()
        return CommandResult(user_text=plan.user_text or None, images=plan.images)

    async def _cmd_compact(self) -> CommandResult:
        """Start a manual compaction as a task: commands stay free (cancel
        works, commands keep flowing); the task drains the steering queue
        when it finishes."""
        self._set_compacting(True)
        task = asyncio.get_running_loop().create_task(self._run_compact())
        self._compact_task = task
        task.add_done_callback(self._on_compact_done)
        return CommandResult()

    async def _run_compact(self) -> None:
        try:
            result = await self.compact()
        except Exception as exc:  # noqa: BLE001 - compaction failure is reported, not fatal
            self._emit_notice(f"compaction failed: {exc}", "error")
        else:
            if result is None:
                self._persist()
                self._emit_notice("nothing to compact yet")
            else:
                self._commit_history(protocol.CompactionOutcome(
                    automatic=False,
                    before_tokens=result.before_tokens,
                    after_tokens=result.after_tokens,
                ))
        finally:
            self._set_compacting(False)
            await self._start_queued()

    async def _start_queued(self) -> bool:
        """Start every queued message as one turn unless the session is closed."""
        if not self._queued or self._closed:
            return False
        items = self._queued
        self._queued = []
        self._emit_status()
        text, images, _ = _merge_steer(items)
        await self._start_turn(text, images)
        return True

    async def _cmd_rebaseline(
        self, command: protocol.Accept | protocol.Reject, accept: bool,
    ) -> CommandResult:
        """Lock in (accept) or discard (reject) every pending change, drift
        included (allowed mid-turn)."""
        ws = self.workspace_state
        if ws is None:
            raise SessionError(
                f"/{command.type}: no change tracking for this session (the workspace "
                "isn't a git repo, or tracking setup failed)"
            )
        mid_turn = self.state != "idle"
        try:
            # A draft has written nothing and has no turns to undo: it labels
            # every pending row for an anonymous viewer (as its /diff does).
            result = await rebaseline(
                ws, accept=accept, viewer=None if self.draft else self.name,
            )
        except (GitWorktreeError, OSError) as exc:
            raise SessionError(f"/{command.type} failed: {exc}") from exc
        self._workspace_changed()
        if mid_turn:
            word = "accepted" if accept else "reverted"
            self._emit_notice(
                "note: the current turn is still generating — it may keep "
                f"editing files on top of the {word} state", "warn",
            )
        self._emit_notice(result.notice, result.level)
        return CommandResult()

    def _cmd_set_mode(self, command: protocol.SetMode) -> CommandResult:
        """Switch plan/write mode for this session only: the choice is saved
        with the session, never as a workspace default."""
        self.mode = command.mode
        self._rebuild_tools()
        self._persist()
        self._emit_status()
        return CommandResult()

    def _cmd_set_view_state(self, command: protocol.SetViewState) -> CommandResult:
        """Remember the client's view choices with the session.

        View state, so it is allowed mid-turn and takes no command lock; it is
        persisted like any other session field so a reattach (or a later run)
        shows the same thing."""
        self.view = command.view
        self._persist()
        self._emit_status()
        return CommandResult(view=self.view)

    async def _cmd_switch_model(self, command: protocol.SwitchModel) -> CommandResult:
        if self.config_path is None:
            raise SessionError("/model unavailable: no config path known")
        try:
            _, profile = load_sectioned(self.config_path).resolve_model(command.name)
        except ConfigError as exc:
            raise SessionError(f"/model failed: {exc}") from exc
        try:
            api_key = resolve_api_key(profile)
        except ConfigError as exc:
            if not self.draft:
                raise SessionError(f"/model failed: {exc}") from exc
            api_key = None
        # Only the endpoint/key change; the conversation carries over.
        if switch := getattr(self._client, "switch_profile", None):
            switch(profile, api_key)
        self.profile = profile
        self.api_key = api_key
        self.profile_name = command.name
        self._facts = peek(profile)
        self._persist()
        self._remember_defaults()
        self._emit_status()
        self.ensure_facts(refresh=True)  # the new model's own levels
        return CommandResult()

    def _cmd_set_effort(self, command: protocol.SetEffort) -> CommandResult:
        """Set the reasoning effort for this session (a profile copy: the
        config file itself is never touched)."""
        try:
            strength = CotStrength(command.effort)
        except ValueError:
            raise SessionError(
                f"unknown reasoning effort: {command.effort!r} "
                f'(use one of: {", ".join(s.value for s in CotStrength)})'
            ) from None
        self._apply_effort(strength)
        self._check_effort(notice=False)  # same rule as the probe
        self._persist()
        self._remember_defaults()
        self._emit_status()
        return CommandResult()

    async def _cmd_set_sandbox(self, command: protocol.SetSandbox) -> CommandResult:
        """Switch the sandbox profile and/or container mode (idle only)."""
        if command.name is None and command.use_sandbox is None:
            raise SessionError("set_sandbox needs a profile name or use_sandbox")
        if command.name is None:
            name, settings = self.sandbox.name, self.sandbox.settings
            if settings is None:
                raise SessionError("this session has no sandbox settings")
        else:
            if self.config_path is None:
                raise SessionError("no config path known — cannot resolve sandbox profiles")
            try:
                name, settings = load_sectioned(self.config_path).resolve_sandbox(command.name)
            except ConfigError as exc:
                raise SessionError(str(exc)) from exc
        if command.use_sandbox is not None:
            settings = settings.model_copy(update={"use_sandbox": command.use_sandbox})
        await self._apply_sandbox_settings(name, settings)
        self._remember_defaults()
        state = f"switched to {name!r}" if settings.use_sandbox else "turned off"
        self._emit_notice(f"sandbox {state} — the persistent shell restarted")
        return CommandResult()

    async def _cmd_filter(self, path: str, add: bool) -> CommandResult:
        """Add/remove a mount exclusion (idle only). Saved in the session
        file; the shell restarts so the new mounts take effect."""
        try:
            rel = validate_filter_path(path).strip("/")
        except ValueError as exc:
            raise SessionError(str(exc)) from exc
        if self.workspace_state is not None and (rel == ".git" or rel.startswith(".git/")):
            raise SessionError(
                ".git cannot be filtered while change tracking is on — the "
                "tracking dir must stay mounted"
            )
        if add and not (self.workspace / rel).exists():
            raise SessionError(f"no such path in the workspace: {rel!r}")
        settings = self.sandbox.settings
        if settings is None:
            raise SessionError("this session has no sandbox settings to filter")
        filters = list(settings.filter_list)
        if add:
            if rel not in filters:
                filters.append(rel)
        elif rel in filters:
            filters.remove(rel)
        settings = settings.model_copy(update={"filter_list": filters})
        await self._apply_sandbox_settings(self.sandbox.name, settings)
        verb = "added to" if add else "removed from"
        self._emit_notice(
            f"{rel} {verb} the sandbox mount exclusions — the persistent "
            "shell restarted"
        )
        return CommandResult()

    # ------------------------------------------------------------------
    # External references

    def _ref_infos(self) -> list[protocol.RefInfo]:
        """The refs currently bound, for the client's status payload: the
        profile's own refs plus this workspace's."""
        if self.sandbox.config is not None:
            return ref_infos(self.sandbox.config.external_refs)
        settings = self.sandbox.settings
        specs = [
            *(settings.auto_include_refs if settings is not None else ()),
            *self.workspace_refs,
        ]
        return ref_infos(
            SandboxConfig.resolve_auto_refs(self.workspace, specs)
        )

    async def apply_ref_specs(self, specs: list[str]) -> None:
        """Apply a workspace's canonical ref list to this live session.

        Settings stay profile-only: the workspace refs ride into the config
        via ``extra_refs``, so removing one here actually unbinds it — the
        previous merge-into-settings approach baked refs into
        ``auto_include_refs`` and could never take one back (and re-merged
        on top of the polluted list on every call)."""
        specs = list(specs)
        if self.workspace_refs == specs:
            return
        self.workspace_refs = specs
        settings = self.sandbox.settings
        if settings is None:
            return
        # Same profile settings; the rebuilt config picks up the new
        # extra_refs (and the shell restarts itself on the mount change).
        await self._apply_sandbox_settings(self.sandbox.name, settings, save=False)

    async def _apply_sandbox_settings(
        self, name: str | None, settings: SandboxSettings, save: bool = True,
    ) -> None:
        """Apply new sandbox settings (idle only). The persistent shell is
        adopted in place: it restarts itself on the next command when its
        argv changed, so only an unsandboxed<->container switch (or a failed
        build) needs a new SandboxSession.

        ``save=False`` for a workspace-refs-only change: the profile's own
        settings stay what the session was saved with, and the workspace refs
        are persisted per workspace, not in the session's sandbox settings."""
        old = self.sandbox
        try:
            config = SandboxConfig.from_settings(
                self.workspace, settings, self.workspace_state,
                extra_refs=self.workspace_refs,
            )
        except SandboxUnavailable as exc:
            config = None
            self._emit_notice(f"warning: filesystem/bash tools disabled: {exc}", "warn")
        if config is not None and old.shell is not None:
            # Same container mode: the persistent shell adopts the new config
            # and restarts itself on the next command if its argv changed.
            old.shell.adopt(config, default_timeout=settings.default_timeout)
            shell = old.shell
        else:
            # Entering or leaving container mode (or a failed build): the old
            # shell cannot follow the config, so start over without one.
            await old.close()
            shell = None if config is None else SandboxSession(
                config, default_timeout=settings.default_timeout,
            )
        self.sandbox = SandboxRuntime(
            config=config, shell=shell, name=name, settings=settings,
        )
        self._rebuild_tools()
        if save:
            self._persist()
        self._emit_status()

    # ------------------------------------------------------------------
    # turn loop

    def _emit_user_message(self, message: Message) -> None:
        """A user message landed in the history. This is the only way any
        client learns about it (no local echo)."""
        if message.timing.send is None:
            message.timing.send = _utcnow()
        # On disk before the turn does any work: a host killed mid-turn (a
        # crash, a stop, an eviction while the turn ran) would otherwise save
        # a session with no trace of what the user asked for, and reopening
        # it shows an empty transcript instead of the interrupted turn.
        self._persist()
        self._emit(protocol.MessageAdded(message=message))
        # ``last_user_message_at`` is the listing's recency key.
        self._notify_state()

    def _begin_turn(
        self, text: str, images: list[ImageRef] | None, before_tree: str | None,
    ) -> None:
        """Add the user message and open the turn's checkpoint.

        The checkpoint is ALWAYS attached — with ``before_tree=None`` when
        there is no tracking or the snapshot failed — so every turn has an
        entry and a rollback never guesses its scope."""
        message = user_message(text, images, self.images)
        # The title is the first user input, generated once (never re-cut
        # when the first turn is later rolled back away).
        if self.title is None:
            self.title = session_store.session_title(text, self.name)
        self.conversation.add(message)
        self.conversation.begin_turn(
            message, before_tree,
            self.workspace_state.baseline_tree if self.workspace_state else "",
        )
        self._emit_user_message(message)

    async def _stream_round(self) -> AsyncIterator[StreamEvent]:
        """Stream one round — one full model response — into the history.

        If the round made tool calls (``RoundComplete.has_tool_calls``),
        :meth:`_run_turn` executes them, records the results and calls this
        again; the loop lives there."""
        partial = self.partial_round = PartialRound()
        first_reasoning_at: float | None = None
        # The cot block ends where the answer or the first tool call starts —
        # tool-argument streaming counts as call time, not thinking time.
        first_answer_at: float | None = None

        async for event in self._client.stream(
            self.conversation.to_wire(
                keep_reasoning=self.profile.keep_reasoning,
                system=self.system_prompt,
                image_loader=self.images.data_url,
            ),
            tools=self.tool_registry.schema(),
        ):
            if isinstance(event, RoundComplete):
                reasoning = partial.reasoning or None
                content = partial.content
                # The message is in the history now: only the tool calls
                # still executing remain live.
                partial.reasoning = ""
                partial.content = ""
                done_calls = [
                    ToolCall(
                        call_id=c.call_id, name=c.name,
                        arguments_json=c.arguments,
                    )
                    for c in partial.tool_calls
                ]
                reasoning_seconds = (
                    (first_answer_at or time.monotonic()) - first_reasoning_at
                    if first_reasoning_at is not None else None
                )
                usage = event.usage or self._estimate_usage(content)
                self._fold_usage(usage)
                self.conversation.add(AssistantMessage(
                    content=content,
                    reasoning=reasoning,
                    tool_calls=done_calls or None,
                    usage=usage,
                    timing=Timing(reasoning_seconds=reasoning_seconds),
                ))
                event = RoundComplete(
                    usage=usage,
                    has_tool_calls=bool(done_calls),
                )
            else:
                if isinstance(event, ReasoningDelta) and first_reasoning_at is None:
                    first_reasoning_at = time.monotonic()
                elif isinstance(event, (ContentDelta, ToolCallStarted)) \
                        and first_answer_at is None:
                    first_answer_at = time.monotonic()
                partial.apply(event)
            yield event

    def record_tool_result(
        self, call_id: str, result: Any, usage: Usage | None = None,
    ) -> None:
        """Append a ``tool`` message with the outcome of one call.

        ``content`` is stored as-is — a failing call keeps its real output,
        so failing test output reaches the model. ``usage`` is the token
        spend of a tool that ran its own rounds (a subagent); it stays
        local and is never sent to the provider."""
        self.conversation.add(ToolMessage(
            tool_call_id=call_id, content=result.content,
            status=result.status, usage=usage,
        ))

    def _save_interrupted_round(self) -> bool:
        """Persist the partial round a turn was streaming when it ended early.

        Called both when the user interrupts a turn (cancel, or a forced
        steer that cancels it) and when a round ends without completing (a
        provider or transport error). Keeps the assistant text and the
        partial chain of thought that had arrived — including a
        reasoning-only segment. Returns True when a message was added; a round
        with neither text nor reasoning leaves the history untouched.

        Only the model-stream half is consumed: the tool calls stay live so
        the session can fold the tool-execution events into them, and an
        attach during those tools renders them."""
        partial = self.partial_round
        content = partial.content
        reasoning = partial.reasoning or None
        partial.content = ""
        partial.reasoning = ""
        if not content and not reasoning:
            return False
        self.conversation.add(AssistantMessage(
            content=content, reasoning=reasoning, interrupted=True,
        ))
        return True

    def _fold_usage(self, usage: Usage) -> None:
        """Add one round's usage to the cumulative session total. Copies, so
        already-emitted status payloads keep their point-in-time values."""
        self.usage_total = self.usage_total + usage
        self.last_usage = usage.model_copy()
        if self._report_usage is not None:
            # A subagent's report carries its own +LOC/-LOC so the parent's
            # tool row can show the diff next to the token spend.
            self._report_usage(self.usage_total.model_copy(update={
                "additions": self.pending_additions,
                "deletions": self.pending_deletions,
            }))

    def _estimate_usage(self, content: str) -> Usage:
        prompt_chars = sum(
            len(message.content or "")
            for message in self.conversation.visible_messages()
        )
        return Usage(
            input_tokens=prompt_chars // CHARS_PER_TOKEN,
            output_tokens=len(content) // CHARS_PER_TOKEN,
            approximate=True,
        )

    async def compact(self) -> compaction.CompactionResult | None:
        """Summarize the conversation and shrink the visible slice to the
        summary message (old messages stay in the append-only list and come
        back if the summary is popped). Returns the
        :class:`~xarness.compaction.CompactionResult`, or None when there was
        nothing to do."""
        result = await compaction.compact(
            self.conversation, self._client,
            system=self.system_prompt,
            keep_reasoning=self.profile.keep_reasoning,
            image_loader=self.images.data_url,
        )
        if result is None:
            return None
        if result.usage is not None:
            self._fold_usage(result.usage)
        return result

    async def _run_turn(self, text: str, images: list[ImageRef] | None) -> None:
        """Drive the full exchange: rounds of (thinking → answer → tools).

        Runs as its own task, started by the send_message handler — so the
        command path stays free to dispatch accept/reject/answer_ask while
        the turn streams. The state was already set to running by
        _start_turn, synchronously before the task existed."""
        self._reset_partial()
        turn_start = time.monotonic()
        # The tool schema must be final before the first request. MCP startup
        # runs in the background from load time (see ensure_mcp), so this is
        # normally already done; attaching never waits on it. No await at all
        # when there is nothing to start, so a turn begins in this first step.
        if (mcp := self.ensure_mcp()) is not None:
            await mcp
        # Time the model spent producing its rounds, measured as it happens
        # (see _close_out_turn). Everything else — tools, compaction,
        # queueing, teardown — is waiting, i.e. idle.
        busy = 0.0
        outcome = "finished"
        try:
            # Start-of-turn auto-compaction: the threshold may have been
            # crossed right at the previous turn's end, where compacting
            # would only produce a handoff the model answers redundantly.
            await self._maybe_auto_compact()
            self._begin_turn(text, images, await self._take_checkpoint())
            stream = self._stream_round()
            saw_stream_error = False
            while True:
                round_start = time.monotonic()
                async for event in stream:
                    if isinstance(event, protocol.StreamError):
                        saw_stream_error = True
                    self._emit(event)
                # A round is busy from its request to its last event (the
                # same span the old per-message stamps covered): that is the
                # model generating the reply. Tool execution is the client
                # waiting on work, so it is not busy (see below).
                busy += time.monotonic() - round_start
                # A round that ended without finishing — a provider or
                # transport error, say — still streamed something: keep the
                # partial answer (see _save_interrupted_round).
                if self._save_interrupted_round():
                    self._persist()
                # The round folded its usage into the totals: push a fresh
                # status so clients update in/out/ctx per round while the
                # turn keeps streaming.
                self._emit_status()
                # The provider stamped this round's tool calls onto the
                # assistant message at RoundComplete; read them from there
                # instead of accumulating a second list.
                last = self.conversation.messages[-1] if self.conversation.messages else None
                done_calls = (
                    list(last.tool_calls or [])
                    if last is not None and last.role == "assistant" else []
                )
                if not done_calls:
                    # Final round — no tool calls means the work is done.
                    # Compacting here would hand the model a summary to
                    # answer redundantly; the next turn compacts at its
                    # start instead (see the top of this method).
                    break
                # Execute the calls this round requested, in stream order.
                # Parallel subagents are the one exception (see _execute_calls):
                # a round that spawns several children runs them together. The
                # model is not generating while a tool runs, so none of this
                # is busy: it lands in the turn's idle time.
                await self._execute_calls(done_calls)
                self._persist()
                # Steering: anything queued while this round streamed is
                # injected here — after the tool answers, before the next
                # LLM call.
                self._inject_queued()
                # Round boundary: everything so far is in the history (the
                # assistant message was stamped, tool results recorded), so
                # the live-round state resets — a client attaching between
                # rounds renders the history only.
                self._reset_partial()
                # Per-round auto-compact: the threshold is checked at every
                # round boundary (tool results recorded, assistant stamped),
                # not only when the whole turn ends — a long tool loop must
                # not overshoot the context window.
                await self._maybe_auto_compact()
                stream = self._stream_round()
            # A provider error ended the last stream: the round produced no
            # final answer, so the turn did not finish.
            if saw_stream_error:
                outcome = "failed"
                self._emit_notice("the provider stream failed", "error")
            # The turn's content is in the history now; clear the live-round
            # state before the turn-end events so an attach during unwinding
            # renders the history once.
            self._reset_partial()
        except asyncio.CancelledError:
            outcome = "cancelled"
            # Keep whatever the model had produced before the interruption.
            if self._save_interrupted_round():
                self._persist()
            self._repair_tool_calls()
            self._emit_notice("interrupted", "error")
        except Exception as exc:  # noqa: BLE001 - turn failure is reported, never crashes the app
            outcome = "failed"
            if self._save_interrupted_round():
                self._persist()
            self._repair_tool_calls()
            self._emit_notice(f"turn failed: {type(exc).__name__}: {exc}", "error")
        finally:
            # Teardown must not be interrupted: the footer still says
            # "running" until the state flip, so a Cancel can land here
            # while the after-tree snapshot persists a big repo, and a
            # CancelledError would skip the flip and strand "running"
            # (see _cancellable).
            self._finishing_turn = asyncio.current_task()
            try:
                await self._close_out_turn(
                    outcome, time.monotonic() - turn_start, busy,
                )
            finally:
                self._finishing_turn = None

    async def _close_out_turn(
        self, outcome: str, total: float, busy: float,
    ) -> None:
        """End-of-turn teardown: snapshot the workspace, persist, flip to
        idle, announce.

        The snapshot and the disk write are best-effort — a failure there
        must not lose the turn. The state flip is not: a session left
        "running" with no task is rendered as a live turn by every later
        attach and is never evicted."""
        stats: TurnStats | None = None
        try:
            # Record where the turn left the workspace so /undo //retry can
            # reverse exactly this turn's diff later (interruptions
            # included).
            await self._finish_turn()
            # The turn's numbers are the host's to record (see
            # Conversation.stamp_turn_end): stamped onto the turn's last
            # answer before the write, so a reload and a live client read the
            # same figures. A turn cut short reports how long it ran but no
            # busy/idle split — its rounds were not measured to an end.
            stats = self.conversation.stamp_turn_end(
                total, busy if outcome == "finished" else None,
            )
            self._persist()
            await self._flush_persist()
        except asyncio.CancelledError:
            pass  # a cancel slipped past the guards; cleanup still wins
        except Exception:
            LOG.exception(
                "could not close out the turn for session %s", self.name,
            )
        finally:
            # The turn just ended is the latest activity in its workspace,
            # so its settings are what the next session inherits.
            self._remember_defaults()
            self._reset_partial()
            # Clearing the task IS the flip to idle (see the state property):
            # the status goes out before TurnEnded, which describes the end
            # and must not be buffered as a live turn event for the next
            # attach. The numbers are the ones just stamped on the turn's
            # last answer, so a live footer and a replayed one are identical.
            self._turn_task = None
            self._emit_status()
            self._emit(protocol.TurnEnded(outcome=outcome, stats=stats))
        # The turn's edits can change the pending diff: one workspace refresh
        # (host) or the standalone fallback pushes the new summary.
        self._workspace_changed()
        # A queued message sent at the exact end of the turn (or a
        # "send queued now" cancel) starts immediately.
        await self._start_queued()

    async def _execute_calls(self, calls: list[ToolCall]) -> None:
        """Run the round's calls in stream order, except that consecutive
        ``subagent`` calls run concurrently (independent children, no shared
        shell). Other tools mutate one workspace and stay ordered."""
        for parallel, group in groupby(calls, lambda c: c.name == "subagent"):
            batch = list(group)
            if not parallel:
                for call in batch:
                    await self._execute_call(call)
                continue
            async with asyncio.TaskGroup() as tasks:
                for call in batch:
                    tasks.create_task(self._execute_call(call))

    async def _execute_call(self, call: ToolCall) -> None:
        """Run one tool call, streaming its output as ToolOutputDelta."""
        self._emit(protocol.ToolExecStarted(call_id=call.call_id))
        call_id = call.call_id
        remaining = self.tool_registry.max_output_chars
        # The last token report a subagent made, stamped onto the finished
        # row so even an instant child shows its spend.
        last_usage: Usage | None = None

        def usage_sink(usage: Usage) -> None:
            nonlocal last_usage
            last_usage = usage
            self._emit(protocol.ToolUsageChanged(
                call_id=call_id, usage=usage,
            ))

        def sink(text: str) -> None:
            nonlocal remaining
            if remaining <= 0:
                return
            chunk = text[:remaining]
            remaining -= len(chunk)
            self._emit(protocol.ToolOutputDelta(call_id=call_id, text=chunk))
            if not remaining:
                self._emit(protocol.ToolOutputDelta(
                    call_id=call_id, text="\n[live output truncated]\n",
                ))

        # ToolRegistry.call already converts any tool exception into a
        # failed ToolResult, so no try/except is needed here.
        ws = self.workspace_state
        record = None if ws is None else await ws.observe_tool_call(
            session=self.name,
            turn=self.conversation.open_turn_id,
            tool=call.name,
            arguments_json=call.arguments_json,
            workspace=self.workspace,
            sandbox=self.sandbox.config,
        )
        self._executing_tool = call.name or call_id
        self._executing_calls += 1
        self._notify_state()
        try:
            result = await self.tool_registry.call(
                call.name, call.arguments_json, output_sink=sink,
                usage_sink=usage_sink,
            )
        except asyncio.CancelledError:
            # The call was interrupted after it may already have written: log
            # what it left on disk, or the change has no event — /diff reads
            # it as drift and /undo reverses none of it.
            if record is not None:
                try:
                    await record()
                except Exception:
                    LOG.exception("could not record an interrupted call")
            raise
        finally:
            self._executing_calls = max(0, self._executing_calls - 1)
            if self._executing_calls == 0:
                self._executing_tool = None
                self._notify_state()
        # A command's change is measured from its before/after snapshots, so
        # it is recorded whatever the exit status: a failing command still
        # leaves its writes on disk. Explicit writes keep the success gate.
        if record is not None and (
            result.status == "ok"
            or (call.name == "run_bash" and result.status != "parse_error")
        ):
            await record()
        self._emit(protocol.ToolFinished(
            call_id=call_id, status=result.status, content=result.content,
        ))
        if call.name in MUTATING_TOOLS:
            # Coalesced: a burst of run_bash calls must not trigger a git
            # snapshot each; one trailing debounce covers them all.
            self._workspace_changed()
        self.record_tool_result(call_id, result, usage=last_usage)

    def _inject_queued(self) -> None:
        """Inject the steering queue at a round boundary: the messages land in
        the history as ONE user message (with the oldest send_time) so the next
        LLM call sees them. No checkpoint of their own: they belong to the turn
        that is already running."""
        if not self._queued:
            return
        items = self._queued
        self._queued = []
        text, images, send_time = _merge_steer(items)
        message = user_message(
            text, images, self.images,
            timing=Timing(send=send_time),
        )
        self.conversation.add(message)
        self._emit_user_message(message)
        self._emit_status()

    def _repair_tool_calls(self) -> None:
        """Answer orphaned tool calls so the next API request is valid;
        persist when anything changed."""
        if self.conversation.repair_orphaned_tool_calls(now=_utcnow()):
            self._persist()

    # ------------------------------------------------------------------
    # ask tool

    async def _ask_user(self, questions: list[protocol.AskQuestion]) -> list[str] | None:
        """Callback for the ask tool: surface pending_ask and wait for an
        ``answer_ask`` command from any attached client. If nobody is
        attached it waits indefinitely — the session is headless and the
        turn keeps its state."""
        ask = protocol.PendingAsk(ask_id=uuid.uuid4().hex, questions=questions)
        future: asyncio.Future[str | None] = (
            asyncio.get_running_loop().create_future()
        )
        self._pending_ask = ask
        self._pending_ask_future = future
        self._emit_status()
        try:
            return await future
        finally:
            self._pending_ask = None
            self._pending_ask_future = None
            self._emit_status()

    # ------------------------------------------------------------------
    # git tracking

    def _workspace_changed(self) -> None:
        """A tool changed the workspace (or its events): refresh the diff in
        every agent sharing it, not only this one."""
        if self._notify_workspace_cb is not None:
            self._notify_workspace_cb()
            return
        self._differ.trigger()

    async def _take_checkpoint(self) -> str | None:
        """Snapshot the workspace's current state as a tree and return the
        sha. None when there is no change tracking or the checkpoint failed."""
        if self.workspace_state is None:
            return None
        try:
            return await self.workspace_state.refresh()
        except GitWorktreeError as exc:
            # No before-snapshot means this turn can never be undone: say so
            # now instead of reporting "no file edits to revert" later.
            self._emit_notice(
                f"could not snapshot the workspace for this turn ({exc}) — "
                "its edits will not be undoable", "warn",
            )
            return None

    async def _finish_turn(self) -> None:
        """Record the workspace state after the turn's edits as the open
        turn's after tree, so /undo can reverse exactly this turn's diff
        later, and finish the turn (``after_tree`` is None only while it is
        open). A failed snapshot finishes it without trees: its edits just
        become unrevertable, like untracked turns'."""
        turn = self.conversation.open_turn
        if turn is None:
            return
        after = ""
        if self.workspace_state is not None and turn.before_tree:
            try:
                after = await self.workspace_state.refresh()
            except GitWorktreeError:
                pass
        turn.after_tree = after

    def turn_checkpoints(self) -> list[TurnCheckpoint]:
        """The reversible turns against the workspace's current baseline,
        oldest first. A turn that spans an accept is deliberately excluded:
        its before tree no longer describes the baseline."""
        if self.workspace_state is None:
            return []
        return self.conversation.turn_checkpoints(
            self.workspace_state.baseline_tree)

    async def _revert_changes(self, turn_ids: list[str]) -> UndoResult:
        """Reverse the given turns' file edits (newest first); returns what
        :meth:`WorkspaceState.undo` did: the turns that actually had edits to
        reverse and the untracked paths it left alone.

        A turn that spawned subagents also reverses *their* turns: their edits
        happened inside this turn and its snapshots cover them, so they are
        this turn's work too. Raises :class:`RevertConflict` when any of a
        turn's files changed since it ended (the workspace is then left
        untouched). No tracking, an empty list, or turns from before an accept
        (stale baseline) is a clean no-op."""
        ws = self.workspace_state
        if ws is None:
            return UndoResult()
        turns = [
            (turn_id, turn) for turn_id in turn_ids
            if (turn := self.conversation.turns.get(turn_id)) is not None
            and turn.baseline_tree == ws.baseline_tree
        ]
        if not turns:
            return UndoResult()
        children = {
            turn_id: [
                (c.session, c.turn_id, TurnCheckpoint(
                    before_tree=c.before_tree, after_tree=c.after_tree,
                ))
                for c in turn.children
            ]
            for turn_id, turn in turns
        }
        result = await ws.undo(self.name, turns, children=children)
        if result.conflicts:
            raise RevertConflict(", ".join(result.conflicts))
        return result

    # ------------------------------------------------------------------
    # misc

    def _refresh_system_prompt(self) -> None:
        """Derive the mode-aware system prompt for the next request. It is
        never persisted in the conversation."""
        self.system_prompt = system_prompt(
            self.sandbox.config, self.mode,
            tracked=self.workspace_state is not None,
            # The prompt's git fact follows the shim that enforces it (only
            # installed when tracking is on): without tracking the shell can
            # write git, so say so.
            git_write=not (self.sandbox.config is not None
                           and self.sandbox.config.git_shim),
            default_timeout=self._tool_timeout(),
            mcp_servers=self.mcp.connected_server_names(),
        )

    def _tool_timeout(self) -> float:
        """The profile's tool timeout (the one-shot tools default to it; a
        per-command override in the profile still wins for bash)."""
        settings = self.sandbox.settings
        return settings.default_timeout if settings is not None else DEFAULT_TIMEOUT

    def _build_registry(self) -> ToolRegistry:
        """The tool registry for the current mode and sandbox."""
        return build_registry(
            self.sandbox.config, self.sandbox.shell, mode=self.mode,
            ask_callback=self._ask_callback,
            default_timeout=self._tool_timeout(),
            spawn_subagent=self._spawn_subagent,
            mcp=self.mcp,
        )

    def _rebuild_tools(self, output_limit: int | None = None) -> None:
        """Rebuild tools for the current mode/sandbox, preserving the output cap."""
        self.sandbox.set_mode(self.mode)
        limit = output_limit if output_limit is not None else self.tool_registry.max_output_chars
        self.tool_registry = self._build_registry()
        self.tool_registry.max_output_chars = limit
        self._refresh_system_prompt()

    def _persist(self) -> None:
        """Persist the session (profile key, not model_id; atomic write).

        The write itself is coalesced and run in a worker thread so a burst
        of tool results never serializes the whole (image-laden) history on
        the event loop and stalls streaming for every client. ``await
        _flush_persist()`` wherever the file must already be on disk (turn
        end, compaction, shutdown)."""
        if not self.no_save and not self.draft:
            self._persister.trigger()

    def defaults(self) -> protocol.SessionDefaults:
        """This session's settings, as the folder's defaults for the next one.

        Mode is not one of them: plan/write belongs to the session."""
        return protocol.SessionDefaults(
            model=self.profile_name or None,
            cot_strength=self.profile.cot_strength.value,
            sandbox=self.sandbox.name,
            use_sandbox=self.sandbox.use_sandbox,
        )

    def _remember_defaults(self) -> None:
        """Record this session as the folder's last active one. Only a saved,
        top-level session does: drafts, subagents and ``--no-session`` runs
        keep their state to themselves."""
        if self.draft or self.no_save or self.parent_id is not None:
            return
        try:
            save_workspace_defaults(self.workspace, self.defaults())
        except Exception as exc:  # noqa: BLE001 - never break a turn over this
            LOG.warning(
                "could not save workspace defaults for %s: %s",
                self.workspace, exc,
            )

    def _persist_state(self) -> tuple[Any, dict[str, Any]]:
        """Serialize into write instructions; runs on the event loop (pydantic
        dumps copy, so the writer thread only ever touches plain data).

        The conversation owns the watermark (the first message index not yet
        safely on disk). Messages are immutable, so a normal persist only
        sends the tail; a rollback or a tool-call repair lowers it.

        ``take_dirty_from`` resets it OPTIMISTICALLY here, at serialize time:
        this is fully synchronous (no awaits), so the captured ``from_seq``
        and the reset describe the same list state. If the write fails, the
        loop restores the watermark to ``from_seq`` so the next persist
        rewrites from there."""
        stored = StoredSession(
            conversation=self.conversation,
            mode=self.mode,
            profile=self.profile_name,
            cot_strength=self.profile.cot_strength.value,
            title=self.title,
            workspace=str(self.workspace),
            parent_id=self.parent_id,
            sandbox_name=self.sandbox.name,
            sandbox_settings=self.sandbox.settings,
            usage_total=self.usage_total,
            last_usage=self.last_usage,
            view=self.view,
        )
        from_seq = self.conversation.take_dirty_from()
        return session_store.serialize_state(stored, from_seq)

    async def _write_once(self) -> None:
        payload, meta = self._persist_state()
        try:
            await asyncio.to_thread(
                session_store.write_state, self.name, payload, meta,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            # A failed write must not leave the watermark ahead of disk:
            # reset to the serialize-time point so the next _persist()
            # rewrites from there.
            LOG.exception("persist failed for session %s", self.name)
            self.conversation._mark_dirty(payload["from_seq"])

    async def _flush_persist(self) -> None:
        """Await completion of any pending background write."""
        await self._persister.flush()

    async def _maybe_auto_compact(self) -> None:
        """Compact when the context nears the window.

        Called at the turn's start and at each round boundary that leads to
        another round (never on the final round: the model would answer the
        handoff redundantly), so a long multi-round turn cannot overshoot
        ``max_context``."""
        if not self.profile.auto_compact:
            return
        visible = self.conversation.visible_messages()
        # A compaction's summary carries no usage (the summarization round's
        # usage is folded into the totals instead), so the estimate after one
        # is the summary's own character count. Compacting the summary alone
        # would only rewrite it, so that is the loop guard.
        if len(visible) == 1 and is_summary(visible[0]):
            return
        used = compaction.context_tokens(visible, self.profile.keep_reasoning)
        if used < self.profile.auto_compact_threshold * self.max_context:
            return
        # A send arriving during the compaction (or the teardown unwind) is
        # queued, never started mid-teardown.
        self._set_compacting(True)
        try:
            result = await self.compact()
        except RuntimeError as exc:
            self._emit_notice(f"auto-compact failed: {exc}", "warn")
            return
        finally:
            # Mid-turn compaction goes back to streaming; the turn's teardown
            # still owns the transition to idle.
            self._set_compacting(False)
        if result is None:
            # Nothing to compact (e.g. the threshold was crossed between the
            # estimate and the run, or the summarizer refused).
            return
        self._commit_history(protocol.CompactionOutcome(
            automatic=True,
            before_tokens=result.before_tokens,
            after_tokens=result.after_tokens,
        ))
        await self._flush_persist()

    # ------------------------------------------------------------------
    # stats row

    async def diff_info(
        self, path: str | None, author: str | None = None,
    ) -> protocol.DiffInfo:
        """The /diff payload: per-file stat rows (+ the unified diff text for
        a row click-through; the summary poll stays cheap).

        Rows follow the session's saved scope, so a shared file is one
        combined row or one row per author; ``author`` asks for the exact
        patch one of those rows counted."""
        ws = self.workspace_state
        if ws is None:
            return protocol.DiffInfo(tracking=False)
        try:
            return await ws.diff_info(
                None if self.draft else self.name, path=path, author=author,
                scope=self.view.diff_scope,
            )
        except GitWorktreeError as exc:
            # Git failures raise instead of reporting tracking=False: a
            # transient index.lock (concurrent snapshots) must not make
            # clients believe tracking disappeared.
            raise SessionError(f"diff failed: {exc}") from exc


_COMMAND_HANDLERS: dict[type[Command], Callable[[Session, Any], Any]] = {
    protocol.SendMessage: Session._cmd_send,
    protocol.Cancel: lambda s, _: s._cmd_cancel(),
    protocol.AnswerAsk: Session._cmd_answer_ask,
    protocol.DiscardQueued: lambda s, _: s._cmd_discard_queued(),
    protocol.FlushQueued: lambda s, _: s._cmd_flush_queued(),
    protocol.Rollback: Session._cmd_rollback,
    protocol.Compact: lambda s, _: s._cmd_compact(),
    protocol.Accept: lambda s, c: s._cmd_rebaseline(c, accept=True),
    protocol.Reject: lambda s, c: s._cmd_rebaseline(c, accept=False),
    protocol.SetMode: Session._cmd_set_mode,
    protocol.SetViewState: Session._cmd_set_view_state,
    protocol.SwitchModel: Session._cmd_switch_model,
    protocol.SetEffort: Session._cmd_set_effort,
    protocol.SetSandbox: Session._cmd_set_sandbox,
    protocol.Filter: lambda s, c: s._cmd_filter(c.path, c.add),
    protocol.SetMcpServerScope: Session._cmd_set_mcp_server_scope,
    protocol.SetMcpToolEnabled: Session._cmd_set_mcp_tool_enabled,
    protocol.AddMcpServer: Session._cmd_add_mcp_server,
}
