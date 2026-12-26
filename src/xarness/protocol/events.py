"""SSE stream events: transient deltas and authoritative history updates.

``StreamEvent`` are the frames a round streams directly from the provider;
``HostEvent`` the ones the session itself emits (history, status, prompts,
turn lifecycle). ``Event`` is the discriminated union of both — the only
frame type a client's ``/events`` stream carries after the snapshot.
"""

from __future__ import annotations

import time
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..conversation import Message, ToolDerived, ToolStatus, TurnStats, Usage
from .views import DiffInfo, SessionSummary, Snapshot, Status

# Bumped whenever a wire model changes shape incompatibly. The client's
# connect-time check shuts down a stale host rather than sending it a
# command its older command union would reject with a 422.
PROTOCOL_VERSION = 28

# Error convention: every route fails with HTTP 4xx (400 bad request, 404
# missing session/path), commands included — a rejected command raises
# SessionError and the API maps it to one 400 with the message.


Level = Literal["info", "warn", "error"]

class EventBase(BaseModel):
    """Base for wire events.

    Unknown fields are ignored, not rejected: the host and client can be
    different builds across a restart, and a newer host may add event
    fields a client doesn't know yet."""

    model_config = ConfigDict(extra="ignore")

    # Server-side emission time. Clients use differences between these
    # values (never the absolute value — it is a monotonic clock reading,
    # not a wall stamp) to order events and to time block durations.
    t: float = Field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# stream events (what a model round streams)

class ProcessingStarted(EventBase):
    """Emitted once per round, right after the request is sent."""

    type: Literal["processing_started"] = "processing_started"


class ReasoningDelta(EventBase):
    """A chunk of reasoning/thinking-channel text."""

    type: Literal["reasoning_delta"] = "reasoning_delta"
    text: str


class ContentDelta(EventBase):
    """A chunk of the final answer."""

    type: Literal["content_delta"] = "content_delta"
    text: str


class ToolCallStarted(EventBase):
    """First sight of a tool call: id + name known, arguments may still stream."""

    type: Literal["tool_call_started"] = "tool_call_started"
    call_id: str
    name: str


class ToolCallArgumentsDelta(EventBase):
    """A raw JSON argument fragment for a call already announced via ToolCallStarted."""

    type: Literal["tool_call_arguments_delta"] = "tool_call_arguments_delta"
    call_id: str
    text: str


class ToolCallArgumentsDone(ToolDerived, EventBase):
    """Arguments fully received for one call — safe to parse and execute.

    Carries the same derived ``detail``/``additions``/``deletions`` a stored
    :class:`~xarness.conversation.ToolCall` does, so a client's live row shows
    the host's numbers instead of counting the edit itself."""

    type: Literal["tool_call_arguments_done"] = "tool_call_arguments_done"
    call_id: str


class RoundComplete(EventBase):
    """End of one model round, with usage if the provider reported it.

    A "round" is one full model response (reasoning + content + possibly tool
    calls). ``has_tool_calls`` tells the consumer whether another round
    follows — tool results must be appended and the model called again — or
    whether this round is the final answer.
    """

    type: Literal["round_complete"] = "round_complete"
    usage: Usage | None = None
    has_tool_calls: bool = False


class StreamError(EventBase):
    """A request-level failure (connection error, non-200, in-stream error)."""

    type: Literal["stream_error"] = "stream_error"
    message: str


StreamEvent = (
    ProcessingStarted
    | ReasoningDelta
    | ContentDelta
    | ToolCallStarted
    | ToolCallArgumentsDelta
    | ToolCallArgumentsDone
    | RoundComplete
    | StreamError
)


# ---------------------------------------------------------------------------
# host events

class ToolExecStarted(EventBase):
    type: Literal["tool_exec_started"] = "tool_exec_started"
    call_id: str


class ToolOutputDelta(EventBase):
    type: Literal["tool_output_delta"] = "tool_output_delta"
    call_id: str
    text: str


class ToolUsageChanged(EventBase):
    """Live token spend for a tool with its own model rounds (subagent)."""

    type: Literal["tool_usage_changed"] = "tool_usage_changed"
    call_id: str
    usage: Usage = Field(default_factory=Usage)


class ToolFinished(EventBase):
    type: Literal["tool_finished"] = "tool_finished"
    call_id: str
    status: ToolStatus
    content: str = ""


class MessageAdded(EventBase):
    """A user message landed in the history: the only way it reaches any
    client (there is no local echo, so the sender renders it exactly like
    everyone else). Assistant/tool messages are built from the stream
    deltas and the next snapshot, not from this event."""

    type: Literal["message_added"] = "message_added"
    message: Message


class StatusChanged(EventBase):
    """The session's status changed (state, usage, queue, prompts, and —
    on settings changes — model/sandbox/mode/refs/tools)."""

    type: Literal["status_changed"] = "status_changed"
    status: Status = Field(default_factory=Status)


class Notice(EventBase):
    type: Literal["notice"] = "notice"
    text: str
    level: Level = "info"


class CompactionOutcome(EventBase):
    """A compaction's outcome: token counts around the rewrite and whether
    it fired automatically. ``before_tokens == 0`` marks "nothing to
    compact yet"."""

    kind: Literal["compaction"] = "compaction"
    automatic: bool = False
    before_tokens: int = 0
    after_tokens: int = 0


class RollbackOutcome(EventBase):
    """A rollback's outcome: the scope that was dropped, how many turns had
    file edits reversed, whether the user text is being resent, and what
    happened to the files."""

    kind: Literal["rollback"] = "rollback"
    scope: str = "last turn"
    reverted: int = 0
    resend: bool = False
    # ``compaction_undo`` restores the pre-compaction history (no files
    # were reverted, no turn was dropped).
    note: Literal[
        "reverted", "no_edits", "no_tracking", "compaction_undo",
    ] = "reverted"


HistoryOutcome = Annotated[
    CompactionOutcome | RollbackOutcome, Field(discriminator="kind"),
]


class HistoryReplaced(EventBase):
    """The conversation was rewritten (a compaction or a rollback); clients
    re-render from the attached snapshot.

    The snapshot carries the newest history *page*, not the whole
    transcript: a client that renders in one shot (the TUI) fetches the
    full history itself, one that pages (the webui) loads older turns on
    demand.

    Carries the structured outcome of the rewrite so clients render it
    without parsing prose."""

    type: Literal["history_replaced"] = "history_replaced"
    snapshot: Snapshot
    outcome: HistoryOutcome


class AskResolved(EventBase):
    type: Literal["ask_resolved"] = "ask_resolved"
    ask_id: str
    answers: list[str] | None = None


class DiffChanged(EventBase):
    """The pending-changes summary changed (a mutating tool ran, or the turn
    ended). Clients render this instead of polling ``GET /diff`` after every
    tool result — including read-only ones."""

    type: Literal["diff_changed"] = "diff_changed"
    summary: DiffInfo = Field(default_factory=DiffInfo)


class TurnEnded(EventBase):
    """The turn is fully unwound (history persisted, state back to idle).

    Emitted on every path — finished, cancelled, failed — so clients never
    have to infer "the turn is over" from a StatusChanged transition.

    ``stats`` are the figures the host just stamped on the turn's last answer
    (``Timing.stats``); they are exactly what a reload renders, so a live
    footer and a replayed one agree. None when there was nothing to stamp (a
    turn that streamed no answer, or a host talking an older protocol)."""

    type: Literal["turn_ended"] = "turn_ended"
    outcome: Literal["finished", "cancelled", "failed"] = "finished"
    stats: TurnStats | None = None


class SessionDeleted(EventBase):
    type: Literal["session_deleted"] = "session_deleted"
    name: str = ""


HostEvent = (
    ToolExecStarted
    | ToolOutputDelta
    | ToolUsageChanged
    | ToolFinished
    | MessageAdded
    | StatusChanged
    | Notice
    | HistoryReplaced
    | AskResolved
    | DiffChanged
    | TurnEnded
    | SessionDeleted
)

Event = Annotated[
    StreamEvent | HostEvent,  # type: ignore[misc]
    Field(discriminator="type"),
]

# ---------------------------------------------------------------------------
# host-wide events (GET /v1/events)
#
# The per-session /events stream only knows about the one session a client is
# attached to. The session list (home, sidebar, TUI /sessions) also needs every
# *other* session's state, and polling the whole listing to discover it made
# state updates lag by the poll interval. These frames are a separate union on
# purpose: adding them to ``Event`` would make every session stream's
# discriminator accept events it can never receive.


class SessionsSnapshot(BaseModel):
    """First frame of GET /v1/events: every session the host lists."""

    model_config = ConfigDict(extra="ignore")

    sessions: list[SessionSummary] = Field(default_factory=list)


class SessionSummaryChanged(EventBase):
    """One session's listing row changed (state, usage, totals, …).

    Carries the whole summary rather than a patch: it is small, it is always
    computed from the live session anyway, and an upsert needs no versioning.
    """

    type: Literal["session_changed"] = "session_changed"
    summary: SessionSummary


class SessionsRemoved(EventBase):
    """These rows left the listing entirely: the saved session is gone.

    An unload or an eviction is not a removal — the session file stays, so
    the host pushes its saved summary instead (``state`` back to ``saved``,
    ``hosted`` false). Only a delete (or a session that was never saved)
    removes the row."""

    type: Literal["sessions_removed"] = "sessions_removed"
    names: list[str] = Field(default_factory=list)


SessionsEvent = Annotated[
    SessionSummaryChanged | SessionsRemoved,
    Field(discriminator="type"),
]
SESSIONS_EVENT_ADAPTER = TypeAdapter(SessionsEvent)

Snapshot.model_rebuild()
EVENT_ADAPTER = TypeAdapter(Event)
