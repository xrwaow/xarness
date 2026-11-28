"""Pure transcript reducer: items + the live/replay event fold.

No Textual / Rich dependency. Both a fresh snapshot (``load``) and the live
event stream (``apply``) build the same item types here, so a mid-turn attach
and a live turn cannot drift apart. Callers own presentation: they map each
item to a widget entry and re-render the items ``apply`` reports as changed.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum

from ..conversation import SUMMARY_PREFIX, Usage
from ..protocol import (
    ContentDelta,
    Level,
    MessageAdded,
    ProcessingStarted,
    ReasoningDelta,
    RoundComplete,
    StreamError,
    ToolCallArgumentsDelta,
    ToolCallArgumentsDone,
    ToolCallStarted,
    ToolFinished,
    ToolOutputDelta,
    ToolUsageChanged,
    TurnEnded,
    image_refs,
)
from ..protocol import (
    Message as ConversationMessage,
)
from ..util import format_elapsed, format_tokens

_FENCE_RE = re.compile(r"```.*?```", re.DOTALL)

# Live tool output is capped so a runaway command cannot pin megabytes in the
# transcript; the full output is still persisted on the result message.
MAX_LIVE_TOOL_OUTPUT = 65_536

# The click-to-undo affordance drawn under a clicked user message.
UNDO_LABEL = "↩ undo to here"


def split_settled(text: str) -> tuple[str, str]:
    """Split at the end of the last complete fenced block: (settled, tail)."""
    last_end = 0
    for match in _FENCE_RE.finditer(text):
        last_end = match.end()
    return text[:last_end], text[last_end:]


class ToolStatus(Enum):
    """Lifecycle of one tool call, driving the status-dot color in the UI."""

    MAKING_CALL = "making_call"  # yellow — arguments streaming / call in flight
    PARSING_ERROR = "parsing_error"  # red — model produced invalid arguments JSON
    CALL_SUCCEEDED = "call_succeeded"  # green
    CALL_FAILED = "call_failed"  # red — tool ran but errored


# ---------------------------------------------------------------------------
# items


class TranscriptItem:
    """Behaviour shared by every transcript row (data stays in dataclasses)."""

    full_width = False

    def streaming(self) -> bool:
        return False

    def leading_blanks(self, prev: "TranscriptItem | None") -> int:
        return 0

    def handle_click(self, app, target: str | None = None) -> bool:
        """React to a click on this row; return True when the row changed.

        ``target`` says what the click actually hit, for rows that draw more
        than one control (the user message's undo affordance); rows that are
        a single click target ignore it."""
        return False


@dataclass
class UserItem(TranscriptItem):
    """A submitted user message (no local echo: created on MessageAdded)."""

    full_width = True

    text: str
    images: list = field(default_factory=list)
    undo_armed: bool = False
    message_id: str | None = None
    is_notice: bool = False

    @classmethod
    def from_message(cls, message: ConversationMessage) -> "UserItem":
        return cls(
            text=message.content,
            images=image_refs(message),
            message_id=message.id or None,
            is_notice=bool(getattr(message, "is_notice", False)),
        )

    def handle_click(self, app, target: str | None = None) -> bool:
        """Click-to-undo, hit-tested by the presenter: a click on the
        message's own text toggles the ``↩ undo to here`` line under it, and
        only that line fires the undo — a click anywhere else on the row just
        closes it.

        A harness-authored notice (``[python-state]``) is not a turn opener,
        so it offers no undo — the web UI hides the same button."""
        if not self.message_id or self.is_notice:
            return False
        if target == "undo":
            self.undo_armed = False
            app.call_later(app._run_undo_to, self.message_id)
            return True
        armed = target == "text" and not self.undo_armed
        if armed == self.undo_armed:
            return False
        self.undo_armed = armed
        return True

    def leading_blanks(self, prev) -> int:
        return 0 if prev is None or isinstance(
            prev, (LineItem, TurnSummaryItem),
        ) else 1


@dataclass
class AssistantItem(TranscriptItem):
    """One model answer: settled chunks (closed fences settled once) + live tail."""

    chunks: list[str] = field(default_factory=list)
    live: str = ""
    finalized: bool = False

    def append_delta(self, text: str) -> None:
        """Fold a delta into the live tail, settling any closed fence."""
        self.live += text
        settled, remainder = split_settled(self.live)
        if settled:
            self.chunks.append(settled)
            self.live = remainder

    def finalize(self) -> None:
        """Settle the tail; idempotent (also called after errors/interrupts)."""
        if self.finalized:
            return
        self.finalized = True
        tail = self.live
        if tail.strip():
            self.chunks.append(tail)
            self.live = ""
        elif not self.chunks:
            self.chunks.append("(no output)")

    def leading_blanks(self, prev) -> int:
        return 0 if isinstance(prev, ThinkingItem) else 1


@dataclass
class ThinkingItem(TranscriptItem):
    """Reasoning channel. Click toggles the text; the pill shows the time."""

    parts: list[str] = field(default_factory=list)
    done: bool = False
    duration: float | None = None
    expanded: bool = True
    # The round's reasoning-token spend, stamped once ``RoundComplete``
    # carries it (the deltas themselves report no counts). None until then,
    # and when the provider reports none.
    tokens: int | None = None
    # Client monotonic stamp of the first reasoning delta: drives the live
    # "Thinking 4s" pill. Never used for the settled duration, which stays
    # the host's measurement.
    started: float | None = None

    @property
    def reasoning(self) -> str:
        return "".join(self.parts)

    def finish(self, duration: float | None) -> None:
        """Collapse to a summary. The first duration (stamped when the block
        ends) wins; a later one only fills an unknown ("…") duration."""
        if self.done:
            if duration is not None and self.duration is None:
                self.duration = duration
            return
        self.done = True
        self.duration = duration
        self.expanded = False  # auto-collapse once the round moves on

    def running_time(self, now: float | None = None) -> str:
        """The live elapsed text, empty once settled or without a start
        stamp. Kept separate from :meth:`summary_text` so the presenter can
        draw it outside the shimmer sweep."""
        if self.done or self.started is None or now is None:
            return ""
        return format_elapsed(max(0.0, now - self.started))

    def summary_text(self, now: float | None = None) -> str:
        """The pill: live running time while streaming, then the host's
        duration plus the round's reasoning tokens once settled.

        ``now`` is the caller's monotonic clock reading; None keeps the live
        pill text static (tests, and any caller that does not tick)."""
        if not self.done:
            elapsed = self.running_time(now)
            return f"Thinking {elapsed}" if elapsed else "Thinking"
        text = (
            f"Thought for {format_elapsed(self.duration)}"
            if self.duration is not None else "Thought for …"
        )
        return f"{text} · {format_tokens(self.tokens)} tokens" if self.tokens else text

    def streaming(self) -> bool:
        return not self.done

    def handle_click(self, app) -> bool:
        """Toggleable at any time — mid-stream too (the user can collapse
        the live CoT and reopen it; finish() re-collapses at round end)."""
        self.expanded = not self.expanded
        return True

    def leading_blanks(self, prev) -> int:
        return 1


@dataclass
class ToolItem(TranscriptItem):
    """One tool call: status dot + summary; click expands args/output."""

    call_id: str
    name: str
    args: str = ""
    output: str = ""
    status: ToolStatus = ToolStatus.MAKING_CALL
    expanded: bool = False
    usage: Usage | None = None  # subagent spend (live, then final)

    STATUS_COLOR_KEY = {
        ToolStatus.MAKING_CALL: "warning",
        ToolStatus.PARSING_ERROR: "error",
        ToolStatus.CALL_SUCCEEDED: "success",
        ToolStatus.CALL_FAILED: "error",
    }
    STATUS_VERB = {
        ToolStatus.MAKING_CALL: "Running",
        ToolStatus.PARSING_ERROR: "Failed",
        ToolStatus.CALL_SUCCEEDED: "",
        ToolStatus.CALL_FAILED: "Failed",
    }

    def streaming(self) -> bool:
        return self.status is ToolStatus.MAKING_CALL

    def handle_click(self, app) -> bool:
        self.expanded = not self.expanded
        return True

    def leading_blanks(self, prev) -> int:
        return int(isinstance(prev, UserItem))


@dataclass
class PendingItem(TranscriptItem):
    """The ephemeral "Processing · esc to interrupt" strip."""

    label: str = "Processing"
    hint: str = "esc to interrupt"
    # Client monotonic stamp of when the strip went up: the live running
    # time starts here and resets with each new strip.
    started: float = field(default_factory=time.monotonic)

    def streaming(self) -> bool:
        return True

    def leading_blanks(self, prev) -> int:
        return int(isinstance(prev, UserItem))


@dataclass
class LineItem(TranscriptItem):
    """A one-line status message (info / warn / error / success / hint)."""

    text: str
    kind: Level = "info"

    def leading_blanks(self, prev) -> int:
        return 1


@dataclass
class TurnSummaryItem(TranscriptItem):
    """The per-turn footer under the final answer.

    Every number on it is the host's. An ended turn carries them in
    ``Timing.stats`` on its last answer (what a replay renders); a live turn
    gets the same figures on ``TurnEnded``. A finished turn also carries the
    ``busy``/``idle`` split (the breakdown under the total: generation vs
    waiting); a turn cut short reports only how long it ran. ``usage`` is the
    turn's whole spend, None when the provider reported none. One item type
    for both paths, and only the host decides a turn is over, so a mid-turn
    attach and a live turn can never disagree about whether a footer exists."""

    total: float
    busy: float | None = None
    idle: float | None = None
    usage: Usage | None = None

    def leading_blanks(self, prev) -> int:
        return 1


@dataclass
class DividerItem(TranscriptItem):
    """A divider line (the compaction handoff marker)."""

    text: str


def turn_summary(messages) -> TurnSummaryItem | None:
    """The footer an ended turn carries, or None while it is still running.

    The numbers are the host's: it stamps an ended turn's
    total/busy/idle/spend onto the turn's last answer (see
    :meth:`xarness.conversation.Conversation.stamp_turn_end`), whichever way
    the turn ended. A turn still in flight carries none, so a resumed
    transcript cannot claim an end the turn does not have."""
    last = next((m for m in reversed(messages) if m.role == "assistant"), None)
    stats = last.timing.stats if last is not None else None
    if stats is None:
        return None
    return TurnSummaryItem(
        total=stats.total, busy=stats.busy, idle=stats.idle, usage=stats.usage,
    )


def turn_summaries(messages) -> dict[int, TurnSummaryItem]:
    """Map each ended turn's final assistant message (by object identity) to
    its footer stats. A turn counts as ended iff the host stamped its stats
    there: one still running has none."""
    starts = [
        i for i, m in enumerate(messages)
        if m.role == "user" and not m.is_summary
    ]
    summaries: dict[int, TurnSummaryItem] = {}
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(messages)
        turn = messages[start:end]
        last = next((m for m in reversed(turn) if m.role == "assistant"), None)
        if last is None:
            continue
        summary = turn_summary(turn)
        if summary is not None:
            summaries[id(last)] = summary
    return summaries


# ---------------------------------------------------------------------------
# reducer


class Transcript:
    """Fold persisted messages and live events into a flat item list.

    ``live`` indexes only the current round's thinking/answer/tool items;
    messages from ``load`` are settled history and never touch them.
    """

    def __init__(self) -> None:
        self.items: list = []
        self.thinking: ThinkingItem | None = None
        self.assistant: AssistantItem | None = None
        self.tool_blocks: dict[str, ToolItem] = {}
        self.cancelled = False
        # Emission time of the first reasoning delta in this round. The cot
        # block ends at the first answer/tool token, so that event's stamp
        # minus this one is the block's own duration (never the round's).
        self._reasoning_t: float | None = None

    # -- replay -----------------------------------------------------------

    def load(self, snap) -> list:
        self.items = []
        self.start_round()
        # ``messages`` is the whole append-only history: the client renders
        # the compacted-away prefix too, so a resumed session shows
        # everything before the handoff.
        messages = list(snap.messages)
        results = {
            m.tool_call_id: m for m in messages
            if m.role == "tool" and m.tool_call_id
        }
        summaries = turn_summaries(messages)
        # A call with no result in a turn that is still running is the call
        # executing now, not a failed one.
        live = snap.status.state == "running"
        for message in messages:
            self._add_message(
                message, results, summaries.get(id(message)), live=live,
            )
        self._load_partial(getattr(snap, "partial_round", None))
        return self.items

    def _add_message(
        self, message, results: dict, summary: TurnSummaryItem | None = None, *,
        live: bool = False,
    ) -> None:
        if message.role == "user":
            if message.is_summary:
                self.items.append(DividerItem(
                    message.content.removeprefix(SUMMARY_PREFIX).strip(),
                ))
            else:
                self.items.append(UserItem.from_message(message))
        elif message.role == "assistant":
            if message.reasoning:
                self.items.append(ThinkingItem(
                    parts=[message.reasoning], done=True,
                    duration=message.timing.reasoning_seconds, expanded=False,
                    tokens=(
                        message.usage.reasoning_tokens
                        if message.usage is not None else None
                    ),
                ))
            if message.content or (not message.tool_calls and not message.reasoning):
                item = AssistantItem(finalized=True)
                item.chunks = [message.content] if message.content else ["(no output)"]
                self.items.append(item)
            for call in message.tool_calls or []:
                item = ToolItem(
                    call_id=call.call_id, name=call.name,
                    args=call.arguments_json,
                )
                result = results.get(call.call_id)
                if result is not None:
                    item.status = (
                        ToolStatus.CALL_SUCCEEDED if result.status == "ok"
                        else ToolStatus.PARSING_ERROR if result.status == "parse_error"
                        else ToolStatus.CALL_FAILED
                    )
                    item.output = result.content
                    # Local-only spend of a tool that ran its own rounds.
                    item.usage = getattr(result, "usage", None)
                elif live:
                    # The snapshot says the turn is running, so an unanswered
                    # call is the one in flight. Claiming "interrupted" here
                    # is what made a reattach mid-tool look like a dead turn.
                    item.status = ToolStatus.MAKING_CALL
                else:
                    item.status = ToolStatus.CALL_FAILED
                    item.output = "interrupted"
                self.tool_blocks[call.call_id] = item
                self.items.append(item)
            if summary is not None:
                self.items.append(summary)

    def _load_partial(self, partial) -> None:
        """Render the snapshot's live round on top of the persisted history.

        Partial tool calls whose assistant message is already in the history
        are matched by ``call_id`` and updated in place, never duplicated."""
        if partial is None:
            return
        if partial.reasoning:
            # The snapshot carries no start stamp: count from attach rather
            # than freeze the pill. The settled duration stays unknown (…).
            self.thinking = ThinkingItem(
                parts=[partial.reasoning], started=time.monotonic(),
            )
            self.items.append(self.thinking)
        if partial.content:
            self.assistant = AssistantItem()
            self.assistant.append_delta(partial.content)
            self.items.append(self.assistant)
        for call in partial.tool_calls:
            item = self.tool_blocks.get(call.call_id)
            if item is None:
                item = ToolItem(call_id=call.call_id, name=call.name)
                self.tool_blocks[call.call_id] = item
                self.items.append(item)
            item.name = call.name or item.name
            item.args = call.arguments
            item.output = call.content
            if call.status is None:
                item.status = ToolStatus.MAKING_CALL
            elif call.status == "parse_error":
                item.status = ToolStatus.PARSING_ERROR
            elif call.status == "ok":
                item.status = ToolStatus.CALL_SUCCEEDED
            else:
                item.status = ToolStatus.CALL_FAILED
        if self.thinking is not None and (partial.content or partial.tool_calls):
            # Reasoning precedes the answer/tool phase; settle it without a
            # duration. The stamp that would have ended the block is not part
            # of the snapshot, and inventing one here would be a client-side
            # estimate of a number the host owns.
            self.thinking.finish(None)

    # -- live -------------------------------------------------------------

    def start_round(self) -> None:
        """Begin a fresh round (also used to reset after cancel/attach)."""
        self.thinking = None
        self.assistant = None
        self.tool_blocks = {}
        self.cancelled = False
        self._reasoning_t = None

    def _add(self, item):
        self.items.append(item)
        return item

    def _settle_thinking(self, at: float | None) -> ThinkingItem | None:
        """Close the live cot block at event stamp ``at`` and return it.

        ``at`` is the emission time of the first event *after* the reasoning
        channel (first answer token or first tool call), which is exactly where
        the host ends its ``reasoning_seconds`` measurement — so the live pill
        matches what a replayed/resumed transcript shows. ``None`` settles the
        block with an unknown duration instead of inventing a number.
        """
        item = self.thinking
        if item is None:
            return None
        duration = (
            at - self._reasoning_t
            if at is not None and self._reasoning_t is not None
            else None
        )
        before = (item.done, item.duration)
        item.finish(duration)
        # Already closed and unchanged (settle() is idempotent): report
        # nothing rather than making the caller repaint a settled block.
        return None if (item.done, item.duration) == before else item

    def apply(self, event) -> list:
        """Fold one live event; return the items created or mutated."""
        if isinstance(event, MessageAdded):
            message = event.message
            if message.role != "user" or message.is_summary:
                # Assistant/tool messages were already rendered from their
                # stream events (or arrive with the next snapshot).
                return []
            return [self._add(UserItem.from_message(message))]
        if isinstance(event, ProcessingStarted):
            self.start_round()
            return []
        if isinstance(event, TurnEnded):
            # The turn is over: settle whatever is still live and append the
            # footer the host stamped. The numbers ride on the event, so a
            # live turn and a reload agree exactly — including a turn that was
            # cancelled or failed, which reports how long it ran.
            if self.cancelled:
                return []
            changed = self.cancel()
            if event.stats is not None:
                stats = event.stats
                changed.append(self._add(TurnSummaryItem(
                    total=stats.total, busy=stats.busy, idle=stats.idle,
                    usage=stats.usage,
                )))
            return changed
        if self.cancelled:
            return []
        if isinstance(event, ReasoningDelta):
            if self.thinking is None:
                self.thinking = self._add(
                    ThinkingItem(started=time.monotonic()),
                )
                self._reasoning_t = event.t
            self.thinking.parts.append(event.text)
            return [self.thinking]
        if isinstance(event, ContentDelta):
            changed = []
            if self.assistant is None:
                # The first answer token ends the cot block: stamp its own
                # duration now (and repaint the pill, or it would keep the
                # shimmer text until some later event happened to update it).
                settled = self._settle_thinking(event.t)
                if settled is not None:
                    changed.append(settled)
                self.assistant = self._add(AssistantItem())
            self.assistant.append_delta(event.text)
            changed.append(self.assistant)
            return changed
        if isinstance(event, ToolCallStarted):
            # The first tool call ends the cot block too — tool-argument
            # streaming is call time, not thinking time.
            settled = self._settle_thinking(event.t)
            item = self._add(ToolItem(call_id=event.call_id, name=event.name))
            self.tool_blocks[event.call_id] = item
            return [item, settled] if settled is not None else [item]
        if isinstance(event, ToolCallArgumentsDelta):
            item = self.tool_blocks.get(event.call_id)
            if item is None:
                return []
            item.args += event.text
            return [item]
        if isinstance(event, ToolCallArgumentsDone):
            item = self.tool_blocks.get(event.call_id)
            if item is None:
                return []
            # Some providers only send the function name on a later fragment
            # than the first; the authoritative name rides on Done.
            if event.name:
                item.name = event.name
            item.args = event.arguments_json
            return [item]
        if isinstance(event, ToolOutputDelta):
            item = self.tool_blocks.get(event.call_id)
            if item is None or len(item.output) >= MAX_LIVE_TOOL_OUTPUT:
                return []
            room = MAX_LIVE_TOOL_OUTPUT - len(item.output)
            item.output += event.text[:room]
            return [item]
        if isinstance(event, (ToolUsageChanged, ToolFinished)):
            item = self.tool_blocks.get(event.call_id)
            if item is None:
                return []
            if isinstance(event, ToolUsageChanged):
                item.usage = event.usage
            else:
                item.status = (
                    ToolStatus.PARSING_ERROR if event.status == "parse_error"
                    else ToolStatus.CALL_SUCCEEDED if event.status == "ok"
                    else ToolStatus.CALL_FAILED
                )
                item.output = event.content
            return [item]
        if isinstance(event, RoundComplete):
            # The round's usage needs no client-side bookkeeping: the host
            # sums the turn's spend onto the stamped stats the footer reads.
            # The cot block is the one round-scoped number the client shows,
            # so stamp its reasoning tokens here and repaint the pill.
            changed = self.settle(event.t)
            tokens = event.usage.reasoning_tokens if event.usage else 0
            thinking = self.thinking
            if thinking is not None and tokens and tokens != thinking.tokens:
                thinking.tokens = tokens
                if thinking not in changed:
                    changed.append(thinking)
            return changed
        if isinstance(event, StreamError):
            return self.settle(None)
        return []

    def settle(self, at: float | None) -> list:
        """Settle the live round, ending any still-open cot block at ``at``.

        Normally the block was already closed by the first answer/tool event;
        this only stamps the duration for a round that never produced one
        (e.g. reasoning-only), and leaves it unknown for errors/cancels.
        """
        changed = []
        settled = self._settle_thinking(at)
        if settled is not None:
            changed.append(settled)
        if self.assistant is not None:
            self.assistant.finalize()
            changed.append(self.assistant)
        return changed

    def cancel(self) -> list:
        """Settle the round for an interrupted turn; ignore later events."""
        self.cancelled = True
        changed = self.settle(None)
        # A call still in flight when the turn was killed has no ToolFinished
        # coming: settle it as failed here, or its "Running" shimmer (and its
        # repaint timer) outlives the interrupt. Mirrors the "interrupted"
        # result the host persists, so a reload shows the same state.
        for item in self.tool_blocks.values():
            if item.status is ToolStatus.MAKING_CALL:
                item.status = ToolStatus.CALL_FAILED
                item.output = item.output or "interrupted"
                changed.append(item)
        return changed
