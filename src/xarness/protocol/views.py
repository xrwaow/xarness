"""Read models: snapshots, status, listings, config and diffs.

Pure views over session state — nothing here mutates anything. They import
the conversation models directly (Usage, Message, ToolCall), so a message
is persisted, converted to a provider request and shown to a client as one
object, with no mirrored copy to keep in sync.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from ..conversation import (
    AskQuestion,
    Message,
    ToolStatus,
    Usage,
)
from ..images import ImageRef

State = Literal["idle", "running", "compacting"]
Mode = Literal["plan", "write"]


def model_label(model_id: str, cot_strength: str = "") -> str:
    """The name a client shows for a model: the tail of its id, plus the
    reasoning effort. ``deepseek/deepseek-v4.1-flash-1017`` at medium effort
    reads ``deepseek-v4.1-flash-1017:medium``."""
    short = (model_id or "").rsplit("/", 1)[-1]
    return f"{short}:{cot_strength}" if short and cot_strength else short


def _context_limit(max_context: int, auto_compact: bool, threshold: float) -> int:
    """The context size a turn can reach before compaction kicks in."""
    return max(1, int(max_context * threshold)) if auto_compact else max_context


# Who a pending diff row came from (see the README's attribution table).
# ``mine`` displays as ``agent`` with the accent color; it is kept separate
# so the client can tell its own writes from another agent's.
DiffKind = Literal["mine", "agent", "auto", "drift"]
# Which sessions the /diff panel reports, and how a shared file is split:
# every session one row per path, or this session's own delta with the rest
# in the agent section. Named in the panel's scope chip.
DiffScope = Literal["all", "mine"]


class ViewState(BaseModel):
    """A client's view choices for one session, saved with it so a reattach
    (or a later run) shows the same thing.

    One bag on purpose: a new per-session view setting is a field here and an
    assignment in the widget, not a new field on Status, StoredSession,
    CreateSessionRequest and a command of its own."""

    # The /diff panel's scope chip.
    diff_scope: DiffScope = "all"


class QueuedMessage(BaseModel):
    """A steering message waiting to be injected at a round boundary."""

    text: str
    images: list[ImageRef] | None = None


class PendingAsk(BaseModel):
    """A live ask-tool prompt (session state, answerable by any client).

    An empty ``options`` is the free-text fallback. With choices the answer is
    still text — the picked option's label, or whatever the user typed — so a
    pick list never refuses a write-in."""

    ask_id: str
    questions: list[AskQuestion]


class RefInfo(BaseModel):
    """One external reference bound into the sandbox: the host ``path`` and
    the canonical container ``mount`` the model addresses it by (normally
    ``/tmp/refs/<alias>``; nothing is created there in the worktree)."""

    path: str
    mount: str


class WorkspaceRefUpdate(BaseModel):
    """POST /v1/workspaces/refs: add/remove one workspace reference."""

    workspace: str
    path: str
    add: bool


class WorkspaceRebaselineRequest(BaseModel):
    """POST /v1/workspaces/accept|reject: the repo whose pending changes
    to lock in or discard."""

    workspace: str


class WorkspaceRebaselineResult(BaseModel):
    """Reply to a draft's /accept or /reject: the notice to show (a draft
    has no session stream to carry one)."""

    notice: str = ""
    level: Literal["info", "warn", "error"] = "info"


class Status(BaseModel):
    """Everything a client renders about a session: what it is doing right
    now, and how it is configured.

    One flat model on purpose: splitting it into a fast "activity" and a
    slow "config" half cost two event types and a passthrough property per
    field, to save a few hundred bytes per round on a local socket."""

    # What it is doing: changes per round, per tool, per queued message.
    state: State = "idle"
    usage_total: Usage = Field(default_factory=Usage)
    last_usage: Usage = Field(default_factory=Usage)
    queued: list[QueuedMessage] = Field(default_factory=list)
    pending_ask: PendingAsk | None = None
    clients_attached: int = 0

    # How it is configured: changes on /model, /sandbox, /filter, /ref.
    session_name: str | None = None
    workspace: str | None = None
    mode: Mode = "write"
    model_name: str = ""
    model_id: str = ""
    cot_strength: str = "medium"
    max_context: int = 128_000
    # Auto-compaction fires at ``auto_compact_threshold`` of ``max_context``,
    # so the window a turn can actually fill is smaller than the model's.
    auto_compact: bool = False
    auto_compact_threshold: float = 0.9
    supports_vision: bool = False
    sandbox_name: str | None = None
    use_sandbox: bool = True
    # Default False: a payload that doesn't know (e.g. the TUI's draft
    # status, which has no session yet) must not claim tracking exists.
    enable_tracking: bool = False
    filter_list: list[str] = Field(default_factory=list)
    # External reference paths currently bound into the sandbox.
    refs: list[RefInfo] = Field(default_factory=list)
    # Tool names exposed to the model (for the /tools command).
    tools: list[str] = Field(default_factory=list)
    # This session's saved view choices (see ViewState).
    view: ViewState = Field(default_factory=ViewState)

    @computed_field
    @property
    def context_limit(self) -> int:
        return _context_limit(
            self.max_context, self.auto_compact, self.auto_compact_threshold,
        )


class QuitVerdict(BaseModel):
    """GET /sessions/{name}/quit: what a client about to disconnect must do.

    The host decides, not the client: it is the only side that knows whether
    a turn is really in flight and whether anyone else is still streaming
    the session, so every client gets the same rule from one place.

    ``other_clients`` counts the event streams attached besides the one
    asking (the querier is assumed to be streaming — only an attached client
    has anything to detach from)."""

    # True: closing now would leave the work with nobody watching, so the
    # client must let the user choose (continue headless / stop and quit).
    ask: bool
    state: State = "idle"
    pending_ask: bool = False
    other_clients: int = 0


class PartialToolCall(BaseModel):
    """One tool call in the round currently being generated/executed."""

    call_id: str
    name: str
    arguments: str = ""
    content: str = ""
    status: ToolStatus | None = None


class PartialRound(BaseModel):
    """The live round an attaching client must render on top of the
    snapshot messages: reasoning/content not yet persisted, plus any tool
    calls whose results are not in the history yet.

    ONE accumulator: the session feeds it the model-stream events as they
    arrive and folds in the tool-execution events it emits itself."""

    reasoning: str = ""
    content: str = ""
    tool_calls: list[PartialToolCall] = Field(default_factory=list)

    def find_call(self, call_id: str) -> PartialToolCall | None:
        return next(
            (call for call in self.tool_calls if call.call_id == call_id), None,
        )

    def apply(self, event: Any) -> None:
        """Fold one live event into the round (the single reducer).

        Matches on the wire ``type`` discriminator, so the events module can
        keep importing these views without a cycle."""
        kind = event.type
        if kind == "reasoning_delta":
            self.reasoning += event.text
        elif kind == "content_delta":
            self.content += event.text
        elif kind == "tool_call_started":
            self.tool_calls.append(PartialToolCall(
                call_id=event.call_id, name=event.name,
            ))
        elif kind == "tool_call_arguments_delta":
            if (call := self.find_call(event.call_id)) is not None:
                call.arguments += event.text
        elif kind == "tool_call_arguments_done":
            if (call := self.find_call(event.call_id)) is not None:
                call.arguments = event.arguments_json
        elif kind == "tool_output_delta":
            if (call := self.find_call(event.call_id)) is not None:
                call.content += event.text
        elif kind == "tool_finished":
            if (call := self.find_call(event.call_id)) is not None:
                call.status = event.status
                call.content = event.content

    def __bool__(self) -> bool:
        return bool(self.reasoning or self.content or self.tool_calls)


class Snapshot(BaseModel):
    """The state a client receives when it attaches (SSE first event).

    ``messages`` is usually a *window* onto the end of the history, sized by
    the fields below; :class:`MessagePage` fetches the rest. Untrimmed it is
    the whole append-only history (compacted-away prefix included), which is
    what the TUI expects."""

    # A slice of the history (the whole list when untrimmed); every summary
    # renders as a handoff divider.
    messages: list[Message] = Field(default_factory=list)
    status: Status = Field(default_factory=Status)
    # Live round state; None when no round is streaming.
    partial_round: PartialRound | None = None
    # Index of ``messages[0]`` in the whole history, its length, and whether
    # older messages exist to page in.
    message_offset: int = 0
    message_total: int = 0
    has_more: bool = False
    # The bodies were stripped (see ``slim_message``): tool output, tool
    # arguments and all but the head of the reasoning. A client that opens a
    # row hydrates it from GET …/messages/{index}.
    slim: bool = False


class MessagePage(BaseModel):
    """One page of older history (GET /sessions/{name}/messages): whole turns
    (see ``session.history_page``), so a round keeps its results. ``slim``
    stripped the bodies; :class:`MessageBody` fills them per round."""

    messages: list[Message] = Field(default_factory=list)
    # Index of ``messages[0]``; pass it back as ``before`` for the next page.
    start: int = 0
    total: int = 0
    has_more: bool = False
    slim: bool = False


class MessageBody(BaseModel):
    """GET /sessions/{name}/messages/{index}: one round's text.

    ``messages[0]`` is the message at ``index``, followed by the tool results
    that answered it, so one request fills a whole block's rows.
    ``content=False`` leaves those results' text out (headers only)."""

    index: int = 0
    messages: list[Message] = Field(default_factory=list)


class ServerInfo(BaseModel):
    """GET /health response."""

    version: str
    # No default (it would drift from PROTOCOL_VERSION); the host passes it.
    protocol_version: int
    pid: int
    uptime_seconds: float
    persistent: bool = False
    unix_socket: str | None = None


class WebInfo(BaseModel):
    """GET /v1/server/web: the browser listener, when one is up.

    Served on the unix socket only: ``token`` is that listener's own gate,
    so a client reaching it over TCP can never read or rotate it."""

    active: bool = False
    bind: str | None = None
    port: int | None = None
    urls: list[str] = Field(default_factory=list)
    token: str | None = None


class WebUpdate(BaseModel):
    """PUT /v1/server/web: bind a browser listener, or retune the one up.

    ``replace`` is what moves a listener already bound elsewhere; without it
    a different address is refused, so a phone holding the printed URL does
    not lose it to a stray ``--port``. ``token`` None keeps the current one
    (or lets the host generate one when the address is not loopback)."""

    bind: str | None = None
    port: int | None = None
    token: str | None = None
    replace: bool = False


class StopResult(BaseModel):
    """POST /v1/server/stop: the host is on its way down (sessions saved)."""

    stopping: bool = True


class SessionSummary(BaseModel):
    """One row of GET /sessions (active or saved)."""

    name: str
    workspace: str | None = None
    # "ask", "waiting" and "saved" are host-level states, not conversation
    # states: "ask" means the turn is blocked on the ask tool (the user owes
    # it an answer), "waiting" that it is blocked on a tool call.
    state: Literal[
        "idle", "running", "compacting", "ask", "waiting", "saved",
    ] = "saved"
    # True while the host holds the Session in memory. A hosted session that
    # is not running reads ``idle``; only a saved-on-disk one reads ``saved``.
    # Clients use this to tell "warm but idle" from "not loaded".
    hosted: bool = False
    # A turn is in flight, blocked on a tool/ask, or a client is attached.
    # This is the listing's "live" grouping; it is deliberately not
    # "hosted" (the reaper releases warm idle sessions, hosted or not).
    active: bool = False
    clients_attached: int = 0
    model: str | None = None
    sandbox: str | None = None
    last_user_message_at: str | None = None
    # Last write to disk: the listing's idea of "recently used".
    updated_at: str | None = None
    message_count: int = 0
    # What the session has spent so far: the dashboard's in/out columns (and
    # the reason they work against a host the dashboard does not run).
    input_tokens: int = 0
    output_tokens: int = 0
    parent_id: str | None = None
    tracking: bool = False
    # The session's own pending (unaccepted) ``mine`` totals: only paths
    # this session wrote explicitly, not the whole workspace's changes.
    additions: int = 0
    deletions: int = 0


class ServerStats(BaseModel):
    """GET /server/stats: the dashboard's data."""

    host: ServerInfo
    started_at: str
    clients_attached: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    sessions: list[SessionSummary] = Field(default_factory=list)

    def by_state(self) -> dict[str, int]:
        """How many sessions are in each state, for a one-line summary."""
        counts: dict[str, int] = {}
        for summary in self.sessions:
            counts[summary.state] = counts.get(summary.state, 0) + 1
        return counts


class ModelInfo(BaseModel):
    """One configured model profile (names and non-secret fields only)."""

    name: str
    model_id: str = ""
    cot_strength: str
    max_context: int
    supports_vision: bool
    auto_compact: bool
    auto_compact_threshold: float = 0.9

    @computed_field
    @property
    def context_limit(self) -> int:
        return _context_limit(
            self.max_context, self.auto_compact, self.auto_compact_threshold,
        )


class SandboxInfo(BaseModel):
    """One configured sandbox profile."""

    name: str


class ToolInfo(BaseModel):
    """One tool in the effective set, or one server tool in a listing."""

    name: str
    # "builtin" or the MCP server's name.
    source: str = "builtin"
    description: str = ""
    # Built-in tools are always on; an MCP tool can be switched off.
    enabled: bool = True


McpServerState = Literal["disabled", "starting", "connected", "unavailable"]
# Where a server's on/off choice lives: off everywhere, on in every
# workspace (the config default), or on only in the current workspace.
McpScope = Literal["off", "global", "workspace"]


class McpServerInfo(BaseModel):
    """One configured MCP server and the tools it advertises."""

    name: str
    command: str = ""
    args: list[str] = Field(default_factory=list)
    # Remote servers are addressed by URL; stdio servers leave this empty.
    url: str = ""
    # Effective on-ness here; ``scope`` says where the choice is kept.
    enabled: bool = True
    scope: McpScope = "global"
    status: McpServerState = "disabled"
    error: str | None = None
    tools: list[ToolInfo] = Field(default_factory=list)

    @property
    def target(self) -> str:
        """What the server is: its URL, or its command line."""
        return self.url or " ".join([self.command, *self.args]).strip()

    @property
    def available(self) -> bool:
        """Derived from ``status``: one source of truth, not a second flag
        that can disagree with it."""
        return self.status == "connected"


class ToolsInfo(BaseModel):
    """GET /sessions/{name}/tools: what the model has, and the MCP sources.

    ``tools`` is the effective registry (built-ins plus the enabled tools
    of connected servers). ``servers`` always lists every configured server,
    including disabled and failed ones, so the manager can show and toggle
    them."""

    tools: list[ToolInfo] = Field(default_factory=list)
    servers: list[McpServerInfo] = Field(default_factory=list)


class ConfigInfo(BaseModel):
    """GET /config: names and non-secret fields for the client's pickers."""

    models: list[ModelInfo] = Field(default_factory=list)
    sandboxes: list[SandboxInfo] = Field(default_factory=list)
    presets: list[str] = Field(default_factory=list)
    # What a fresh session starts on (from the default preset), so the
    # client's draft status bar shows real values before any session exists.
    default_model: str | None = None
    default_sandbox: str | None = None


class ConfigDefaults(BaseModel):
    """PUT /config/defaults: the host owns the config file."""

    default_profile: str


class WorkspaceInfo(BaseModel):
    """One known workspace directory."""

    path: str
    session_count: int = 0
    active_sessions: int = 0


class DiffFileInfo(BaseModel):
    path: str
    additions: int = 0
    deletions: int = 0
    is_new: bool = False
    # Derived per viewer; the default must never be agent.
    kind: DiffKind = "drift"
    # The session whose own delta this row counts; None for a row covering
    # the path's whole pending change (a combined row, or no recorded author).
    author: str | None = None
    # The sessions that wrote this path explicitly, in event order (empty for
    # bash-only or drift rows). More than one means the file is shared.
    authors: tuple[str, ...] = ()


class DiffGroup(BaseModel):
    """One directory of ignored paths, reported instead of per-file rows."""

    prefix: str
    files: int = 0
    kind: DiffKind = "drift"


class DiffInfo(BaseModel):
    files: list[DiffFileInfo] = Field(default_factory=list)
    groups: list[DiffGroup] = Field(default_factory=list)
    additions: int = 0
    deletions: int = 0
    # Total number of files behind ``groups``.
    ignored_files: int = 0
    tracking: bool = False
    text: str = ""


Snapshot.model_rebuild()
