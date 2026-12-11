"""Transcript: items, the live/replay reducer, and the FlowView presenter.

The item types and :class:`Transcript` are pure data — no Textual, no Rich —
so a fresh snapshot (``load``) and the live event stream (``apply``) build
the same items and a mid-turn attach cannot drift from a live turn.

:class:`Presenter` turns those items into strips for the chat log, a
``textual_flowview.FlowView`` that paints only the visible rows
(O(viewport) — one widget regardless of transcript length), so a 1k+ message
session scrolls as smoothly as a fresh one. Interactions map onto FlowView's
model:

* click-to-expand tool calls / thinking blocks — ``AgentApp.on_flow_view_clicked``
  flips the item's ``expanded`` flag and calls ``entry.update()``;
* streaming — deltas mutate the item and bump the entry; the presenter keeps
  per-item strip caches so a flush re-renders only the live tail;
* the shimmer ("Thinking", "Running <tool>", "Processing") — pure style:
  the sweep phase is derived from the shared wall-time clock at render time
  (``shimmer_now``); ``FlowView.animate_entry`` ticks only drive repaints
  (and only while the entry is on screen).
"""

from __future__ import annotations

import io
import re
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from functools import singledispatch
from pathlib import Path
from typing import ClassVar

from markdown_it import MarkdownIt
from rich import box
from rich.cells import cell_len
from rich.console import Console
from rich.markdown import (
    Heading as RichHeading,
    ListItem as RichListItem,
    Markdown as RichMarkdown,
    TableElement as RichTableElement,
)
from rich.padding import Padding
from rich.segment import Segment
from rich.style import Style
from rich.table import Table
from rich.text import Text
from textual.strip import Strip
from textual_flowview import Presentation

from .. import images, theme
from ..conversation import SUMMARY_PREFIX, TurnStats, Usage, is_summary
from ..images import token_text
from ..protocol import (
    ContentDelta,
    Level,
    Message as ConversationMessage,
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
from ..theme import blend_hex as _lerp_hex
from ..util import format_duration, format_elapsed, format_tokens, format_usage
from .tool_view import (
    HEADER_MAX,
    ToolCallView,
    body_renderable,
    display_name,
    live_parts as _stream_parts,
    summary_text as _tool_summary_text,
)
from .widgets import highlight_code

_MD_PARSER = MarkdownIt().enable("strikethrough").enable("table")

# Live tool output is capped so a runaway command cannot pin megabytes in the
# transcript; the full output is still persisted on the result message.
MAX_LIVE_TOOL_OUTPUT = 65_536

# The click-to-undo affordance drawn under a clicked user message.
UNDO_LABEL = "↩ undo to here"


def split_settled(text: str) -> tuple[str, str]:
    """Split completed top-level markdown blocks from the streaming tail.

    Only inspects complete lines (up to the last newline) so partial lines keep
    accumulating in ``live``. A heading, horizontal rule, or closed fence
    settles immediately; any other block (paragraph, list, quote, table)
    settles once followed by another block or a blank line.
    """
    if "\n" not in text:
        return "", text
    lines = text.splitlines(keepends=True)
    if text.endswith("\n"):
        complete_lines, trailing = lines, ""
    else:
        complete_lines, trailing = lines[:-1], lines[-1]
    if not complete_lines:
        return "", text
    complete = "".join(complete_lines)
    top = [
        t for t in _MD_PARSER.parse(complete)
        if t.level == 0 and t.nesting >= 0 and t.map
    ]
    if not top:
        return "", text
    last = top[-1]
    if last.type == "fence":
        end_line = complete_lines[last.map[1] - 1].lstrip()
        closed = (
            last.map[1] - last.map[0] >= 2
            and end_line.startswith(last.markup)
            and end_line.strip().strip(last.markup[0]) == ""
        )
        settle_to = last.map[1] if closed else last.map[0]
    elif last.type in ("heading_open", "hr"):
        settle_to = last.map[1]
    elif not complete_lines[-1].strip():
        settle_to = len(complete_lines)
    else:
        settle_to = last.map[0]
    if settle_to <= 0:
        return "", text
    return "".join(complete_lines[:settle_to]), "".join(complete_lines[settle_to:]) + trailing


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

    def leading_blanks(self, prev: TranscriptItem | None) -> int:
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

    @classmethod
    def from_message(cls, message: ConversationMessage) -> UserItem:
        return cls(
            text=message.content,
            images=image_refs(message),
            message_id=message.id or None,
        )

    def handle_click(self, app, target: str | None = None) -> bool:
        """Click-to-undo, hit-tested by the presenter: a click on the
        message's own text toggles the ``↩ undo to here`` line under it, and
        only that line fires the undo — a click anywhere else on the row just
        closes it."""
        if not self.message_id:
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
        """Fold a delta into the live tail, settling completed markdown blocks
        as soon as a newline arrives."""
        self.live += text
        if "\n" not in text:
            return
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

    STATUS_COLOR_KEY: ClassVar = {
        ToolStatus.MAKING_CALL: "warning",
        ToolStatus.PARSING_ERROR: "error",
        ToolStatus.CALL_SUCCEEDED: "success",
        ToolStatus.CALL_FAILED: "error",
    }
    STATUS_VERB: ClassVar = {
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

    @classmethod
    def from_stats(cls, stats: TurnStats) -> TurnSummaryItem:
        return cls(
            total=stats.total, busy=stats.busy, idle=stats.idle,
            usage=stats.usage,
        )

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
    return TurnSummaryItem.from_stats(stats)


def turn_summaries(messages) -> dict[int, TurnSummaryItem]:
    """Map each ended turn's final assistant message (by object identity) to
    its footer stats. A turn counts as ended iff the host stamped its stats
    there: one still running has none."""
    starts = [
        i for i, m in enumerate(messages)
        if m.role == "user" and not is_summary(m)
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
        # The ephemeral "Processing / Compacting" strip: created and removed
        # here, so it is an ordinary transcript item like everything else.
        self.pending: PendingItem | None = None
        # Items removed since the last sync (the app drops their entries).
        self.removed: list = []
        self.thinking: ThinkingItem | None = None
        self.assistant: AssistantItem | None = None
        self.tool_blocks: dict[str, ToolItem] = {}
        self.cancelled = False
        # Emission time of the first reasoning delta in this round. The cot
        # block ends at the first answer/tool token, so that event's stamp
        # minus this one is the block's own duration (never the round's).
        self._reasoning_t: float | None = None

    def take_removed(self) -> list:
        """The items dropped since the last call (their entries can go)."""
        removed, self.removed = self.removed, []
        return removed

    def _drop_pending(self) -> None:
        """Remove the ephemeral strip, if one is up."""
        item = self.pending
        if item is None:
            return
        self.pending = None
        self.removed.append(item)
        try:
            self.items.remove(item)
        except ValueError:
            pass

    def _show_pending(self, label: str = "Processing") -> list:
        """Put the strip up (a no-op when it already says the same thing)."""
        if self.pending is not None and self.pending.label == label:
            return []
        self._drop_pending()
        item = PendingItem(label=label)
        self.pending = item
        self.items.append(item)
        return [item]

    def sync_compacting(self, state: str) -> list:
        """Mirror the session's compacting flag into the strip.

        The summarizer emits no ProcessingStarted, so status is the only
        signal; any other state drops a compacting strip (the next round's
        own event puts up a Processing one)."""
        if state == "compacting":
            return self._show_pending("Compacting")
        if self.pending is not None and self.pending.label == "Compacting":
            self._drop_pending()
        return []

    # -- replay -----------------------------------------------------------

    def load(self, snap) -> list:
        self.items = []
        self.pending = None
        self.removed = []
        self.start_round()
        # ``messages`` is the whole append-only history: the client renders
        # the compacted-away prefix too, so a resumed session shows
        # everything before the handoff.
        messages = list(snap.page.messages)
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
        self._sync_attach_pending(snap)
        return self.items

    def _sync_attach_pending(self, snap) -> None:
        """A snapshot can be mid-work with no live event left to arrive.

        Compaction is status-only, and a round waiting on the provider has
        an empty ``partial_round``: an attaching client must still see the
        strip it would have seen had it been there for ProcessingStarted."""
        state = snap.status.state
        if state == "compacting":
            self._show_pending("Compacting")
        elif state == "running" and not getattr(snap, "partial_round", None):
            self._show_pending()

    def _add_message(
        self, message, results: dict, summary: TurnSummaryItem | None = None, *,
        live: bool = False,
    ) -> None:
        if message.role == "user":
            if is_summary(message):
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
            if message.role != "user" or is_summary(message):
                # Assistant/tool messages were already rendered from their
                # stream events (or arrive with the next snapshot).
                return []
            return [self._add(UserItem.from_message(message))]
        if isinstance(event, ProcessingStarted):
            self.start_round()
            return self._show_pending()
        if isinstance(event, (ReasoningDelta, ContentDelta, ToolCallStarted)):
            # The provider answered (or the model started calling a tool):
            # the waiting strip's job is done.
            self._drop_pending()
        if isinstance(event, TurnEnded):
            # The turn is over: settle whatever is still live and append the
            # footer the host stamped. The numbers ride on the event, so a
            # live turn and a reload agree exactly — including a turn that was
            # cancelled or failed, which reports how long it ran.
            self._drop_pending()
            if self.cancelled:
                return []
            changed = self.cancel()
            if event.stats is not None:
                changed.append(self._add(
                    TurnSummaryItem.from_stats(event.stats)))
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
            self._drop_pending()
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
            self._drop_pending()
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


# ---------------------------------------------------------------------------
# strip rendering

_console = Console(file=io.StringIO(), legacy_windows=False, color_system="truecolor")
_theme_pushed = False


def push_rich_theme() -> None:
    """Re-point rich.markdown's style names at the current palette (pop the
    previous theme so repeated /theme switches don't grow the stack)."""
    global _theme_pushed
    if _theme_pushed:
        _console.pop_theme()
    _console.push_theme(theme.rich_markdown_theme())
    _theme_pushed = True


push_rich_theme()


def render_strips(renderable, width: int) -> list[Strip]:
    """Render a Rich renderable into body strips of exactly ``width`` cells."""
    if width <= 0:
        return []
    options = _console.options.update(width=width, min_width=width, max_width=width)
    lines = _console.render_lines(renderable, options, pad=True)
    return [Strip(line, width) for line in lines]


# A width no terminal reaches: a part rendered here is its logical text —
# the same part at the real width can only soft-wrap those rows.
_LOGICAL_WIDTH = 4096


@dataclass(frozen=True)
class RowCopy:
    """How one rendered strip row behaves when copied.

    * ``starts``: ``True`` when the row opens a logical line, ``False`` when
      it is a soft-wrap continuation of the row above.
    * ``chrome``: leading layout cells to drop when the selection covers them
      (the presenter's 1-cell gutter, or the 2-cell ``› `` / hanging indent on
      a user message).
    * ``skip``: pure layout padding (user box top/bottom): never copied.
    * ``source``: ``(block_id, markdown)`` for blocks whose on-screen form
      diverges from the LLM's markdown (blockquotes, tables). Selecting the
      block copies the original markdown once instead of box-drawing or ``▌``.
    """

    starts: bool = True
    chrome: int = 0
    skip: bool = False
    source: tuple[int, str] | None = None

    def shift(self, chrome: int) -> RowCopy:
        return RowCopy(self.starts, self.chrome + chrome, self.skip, self.source)


def _align_rows(visual: list[str], logical: list[str]) -> list[bool]:
    """Map visual rows onto logical rows: ``True`` where a visual row starts
    a new logical line, ``False`` where it is a soft-wrap continuation.

    ``logical`` is the same content rendered once at :data:`_LOGICAL_WIDTH`,
    where nothing wraps; greedy prefix matching decides each row, and blank
    rows are structural (they never consume a logical row). Any mismatch — a
    layout that genuinely differs between the two widths — falls back to
    "every row its own line": the old copy behavior, always safe.
    """
    starts = [True] * len(visual)
    logical = [row for row in logical if row]
    j = 0
    rem = ""  # unconsumed tail of the logical row the previous row opened
    for i, row in enumerate(visual):
        v = row.rstrip()
        if not v:
            continue
        if not rem:  # this row opens the next logical row
            if j >= len(logical) or not logical[j].startswith(v):
                return [True] * len(visual)
            rem, j = logical[j][len(v):].lstrip(), j + 1
            continue
        # Continuation: strip the block indent rich re-applies to wrapped
        # rows (e.g. a list item's hanging indent).
        piece = v.lstrip()
        if not rem.startswith(piece):
            return [True] * len(visual)
        rem = rem[len(piece):].lstrip()
        starts[i] = False
    return starts


def render_tagged(renderable, width: int) -> tuple[list[Strip], list[RowCopy]]:
    """``render_strips`` plus per-row :class:`RowCopy` metadata so copying can
    undo soft wraps and recover markdown sources."""
    if isinstance(renderable, Text):
        strips: list[Strip] = []
        tags: list[RowCopy] = []
        for piece in renderable.split():
            rows = render_strips(piece, width)
            strips += rows
            tags += [RowCopy(True)] + [RowCopy(False)] * (len(rows) - 1)
        return strips, tags
    strips = render_strips(renderable, width)
    if isinstance(renderable, RichMarkdown):
        logical = render_strips(renderable, _LOGICAL_WIDTH)
        flags = _align_rows(
            [s.text.rstrip() for s in strips],
            [s.text.rstrip() for s in logical],
        )
        return strips, [RowCopy(f) for f in flags]
    return strips, [RowCopy()] * len(strips)


@dataclass(frozen=True)
class TaggedPresentation(Presentation):
    """A :class:`~textual_flowview.Presentation` that also carries per-row
    :class:`RowCopy` metadata. ``present`` tags rows as it renders and the
    view's copy path reads them back off the cached presentation."""

    copy: tuple[RowCopy, ...] = ()


_RENDER_LOG = Path("~/.local/state/xarness/tui-render.log").expanduser()


def _log_render_traceback(item, exc: BaseException) -> None:
    """Append the traceback of a failed item render to a log file.

    FlowView's error panel keeps only `{type}: {exc}`; without this the
    traceback is lost and render bugs can't be diagnosed from a crash
    report. Never raises."""
    try:
        _RENDER_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(_RENDER_LOG, "a", encoding="utf-8") as f:
            f.write(f"--- render failed for {type(item).__name__} ---\n")
            f.write(traceback.format_exc(limit=50))
    except BaseException:  # noqa: S110,BLE001 - crash report must never raise
        pass


def shimmer_now(span: float) -> float:
    """Shared shimmer clock — phase derived from wall time, so the sweep is
    pure presentation: no per-item state to advance, reset, or leak."""
    return (time.monotonic() * theme.SHIMMER_SPEED) % span


def shimmer_text(
    label: str, base_color: str, peak_color: str, phase: float,
) -> Text:
    """One frame of the shimmer sweep (the former ShimmerText widget)."""
    text = Text()
    peak = phase - theme.SHIMMER_BAND_WIDTH
    half_band = max(theme.SHIMMER_BAND_WIDTH / 2, 1e-6)
    for i, ch in enumerate(label):
        dist = abs(i - peak)
        intensity = max(0.0, 1.0 - dist / half_band)
        # ``blend_hex(fg, bg, alpha)`` weights its first argument, so pass
        # the peak first to get the base at intensity 0 and peak at 1.
        color = _lerp_hex(peak_color, base_color, intensity)
        text.append(ch, style=Style(color=color, bold=intensity > 0.6))
    return text


_GLYPHS = {"error": "✗ ", "warn": "! ", "success": "✓ "}


# ---------------------------------------------------------------------------
# presenter


class Presenter:
    """FlowPresenter for the transcript items. Cheap by construction: each
    item caches its rendered strips and a flush re-renders only what changed
    (the live tail), so ``entry.update()`` at streaming rate stays bounded."""

    def __init__(self) -> None:
        self.epoch = 0  # bumped on /theme; part of every cache key
        # Per-entry strip caches live here, not on the (pure-data) items:
        # entry.id -> (key, strips), and a per-entry chunk cache for the
        # settled assistant blocks.
        self._cache: dict[int, tuple] = {}
        self._chunks: dict[int, dict] = {}
        # (len(args), live label parts) — streaming args are re-parsed only
        # when the text grows, not on every shimmer frame.
        self._args_cache: dict[int, tuple] = {}
        # entry.id -> (leading blanks, (undo row, its ink width) | None) of
        # the last presented user message; clicks are hit-tested against it.
        self._hits: dict[int, tuple] = {}

    def invalidate(self) -> None:
        self.epoch += 1
        self._cache.clear()
        self._chunks.clear()
        self._args_cache.clear()
        self._hits.clear()
        push_rich_theme()

    def reset(self) -> None:
        """Forget all cached strips (the transcript was rebuilt)."""
        self._cache.clear()
        self._chunks.clear()
        self._args_cache.clear()
        self._hits.clear()
        self._index_cache = None

    def forget(self, entry) -> None:
        """Drop every cached render for one removed entry."""
        self._cache.pop(entry.id, None)
        self._chunks.pop(entry.id, None)
        self._args_cache.pop(entry.id, None)
        self._hits.pop(entry.id, None)
        self._index_cache = None

    def _prune(self, entries) -> None:
        """Drop caches for entries no longer in the model.

        Entries are keyed by their stable model id; a removed one would
        otherwise keep its strips (and could be confused with a later entry
        reusing nothing but memory). Called only when the caches outgrow the
        live model, so presenting stays O(1) per item."""
        if len(self._cache) <= max(64, 4 * len(entries)):
            return
        live = {entry.id for entry in entries}
        for cache in (self._cache, self._chunks, self._args_cache, self._hits):
            for key in [key for key in cache if key not in live]:
                del cache[key]
        self._index_cache = None

    async def present(self, entry, width: int) -> Presentation:
        entries = getattr(getattr(entry, "_model", None), "entries", None)
        if entries is not None:
            self._prune(entries)
        item = entry.item
        # Reserve room for the left inset *before* rendering: non-user rows
        # get one cell prepended below, so they must wrap to `width - 1`.
        # Rendering them at `width` and then cropping the joined row back to
        # `width` slices the last glyph off any line that reaches the edge
        # (visible as words losing their final letter).
        item_width = width if item.full_width else max(1, width - 1)
        try:
            strips, copy = render_item(item, self, entry, item_width)
        except Exception as exc:
            # FlowView only surfaces `{type}: {exc}` — without the traceback
            # a render bug is undebuggable. Log the full trace (re-raise so
            # the entry still shows the error panel; this is NOT a fallback).
            _log_render_traceback(item, exc)
            raise
        # Every non-user row carries the old `padding: 0 1` left inset.
        # User rows are the full-width surface box and skip it (a transparent
        # gutter column would punch a hole in the box's background).
        # Cells MUST carry an explicit bg: FlowView's strip path does not
        # route transparent cells through the widget CSS, so bg-less cells
        # fall through to the TERMINAL's default colors (dark bg / light fg
        # on most terminals) — indistinguishable from the dark palettes by
        # luck, glaringly wrong on light ones.
        base_style = Style(color=theme.PALETTE["text"], bgcolor=theme.PALETTE["bg"])
        if not item.full_width:
            inset = Strip.blank(1, base_style)
            strips = [
                Strip.join([inset, s]).adjust_cell_length(width) for s in strips
            ]
            copy = [c.shift(1) for c in copy]
        # Vertical rhythm (the old widget CSS is ignored here — the presenter
        # paints raw strips, so it owns the spacing):
        if item.full_width:
            # Old UserMessage CSS: `padding: 1 0` (surface-coloured blank row
            # inside the box, above and below the text).
            pad = Strip.blank(width, Style(bgcolor=theme.PALETTE["surface"]))
            pad_copy = RowCopy(skip=isinstance(item, UserItem))
            strips = [pad, *strips, pad]
            copy = [pad_copy, *copy, pad_copy]
        leading = item.leading_blanks(self._previous_item(entry))
        if leading:
            # Styled: unstyled filler cells make the selection highlighter
            # crash (None + Style) when a drag spans the blank row.
            strips = [
                Strip.blank(width, base_style) for _ in range(leading)
            ] + strips
            copy = [RowCopy()] * leading + copy
        # Give every cell an explicit palette base (fg AND bg). Cell styles
        # win, so user pads, diff tints and syntax colors are kept. The
        # drag-selection highlight is unaffected: ChatFlowView.render_line
        # re-applies the selection span with cell styles overridden.
        strips = [s.apply_style(base_style) for s in strips]
        if isinstance(item, UserItem):
            # The whole box is one click target (the message, its padding,
            # the rows above/below it) except the undo line, which only
            # reacts on its own text. ``leading`` blanks sit between
            # messages, outside the box.
            self._hits[entry.id] = (leading, _undo_span(strips))
        return TaggedPresentation(
            height=len(strips), strips=strips, copy=tuple(copy),
        )

    def _previous_item(self, entry) -> object | None:
        """The item immediately above ``entry`` (O(1) per entry via index cache)."""
        try:
            flat = entry._model.entries
        except AttributeError:
            return None
        cache = getattr(self, "_index_cache", None)
        if cache is None or cache[0] is not flat:
            cache = (flat, {e.id: i for i, e in enumerate(flat)})
            self._index_cache = cache
        i = cache[1].get(entry.id, 0)
        return flat[i - 1].item if i else None

    # -- user ---------------------------------------------------------------

    def _user(self, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
        item: UserItem = entry.item
        key = (self.epoch, width, item.text, item.undo_armed, len(item.images))

        def build():
            p = theme.PALETTE
            body = Text(item.text, style=p["text"])
            token_style = Style(bgcolor=p["border"], color=p["muted"])
            for match in images.IMAGE_TOKEN_RE.finditer(item.text):
                body.stylize(token_style, match.start(), match.end())
            rows: list = [body]
            for image in item.images:
                if token_text(image) in item.text:
                    continue  # the token itself already shows the attachment
                rows.append(Text(token_text(image), style=p["muted"]))
            if item.undo_armed and item.message_id:
                rows.append(Text(UNDO_LABEL, style=f"italic {p['accent']}"))
            # First row carries the "›" marker; wrapped lines hang-indent under
            # it. Every row gets the surface background (the old UserMessage
            # CSS: `background: $c-surface`), padded to the full view width.
            bg = Style(bgcolor=p["surface"])
            strips: list[Strip] = []
            copy: list[RowCopy] = []
            for i, r in enumerate(rows):
                block, flags = _prefix_strips(*render_tagged(r, width - 2), width)
                if i == 0:
                    block[0] = Strip.join([
                        Strip([_seg("› ", p["muted"])], 2),
                        block[0].crop(2, width),
                    ])
                strips.extend(s.apply_style(bg) for s in block)
                copy.extend(c.shift(2) for c in flags)
            return strips, copy

        return _cached(self, entry, key, build)

    def user_click_target(self, entry, x: int, y: int) -> str | None:
        """What a click at ``(x, y)`` hit in a presented user message:
        ``"undo"`` for the ``↩ undo to here`` line's own text, ``"text"``
        for the rest of the message box, ``None`` for the gap outside it."""
        hit = self._hits.get(entry.id)
        if hit is None or x < 0:
            return None
        leading, undo = hit
        if y < leading:
            return None  # the spacer between messages, not the box
        if undo is not None and y == undo[0]:
            return "undo" if undo[1] <= x < undo[2] else None
        return "text"

    # -- assistant ------------------------------------------------------------

    def _assistant(self, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
        item: AssistantItem = entry.item
        p = theme.PALETTE
        body: list[Strip] = []
        copy: list[RowCopy] = []
        chunks = self._chunks.setdefault(entry.id, {})
        if len(chunks) > 2_000:
            chunks.clear()
        for i, chunk in enumerate(item.chunks):
            # A heading on the very first line of the answer gets no blank
            # line above it; a heading that opens a later chunk does.
            pad_leading = bool(body)
            key = (i, self.epoch, width, pad_leading)
            cached = chunks.get(key)
            if cached is None:
                cached = _settled_tagged(chunk, width, pad_leading=pad_leading)
                chunks[key] = cached
            body.extend(cached[0])
            copy.extend(cached[1])
        tail = item.live.rstrip()
        if tail:
            tail_strips, tail_copy = render_tagged(
                Text(tail, style=p["text"]), width,
            )
            body.extend(tail_strips)
            copy.extend(tail_copy)
        # No marker, no indent: markdown and plan text start flush at the
        # left edge (tool and CoT rows keep their dot).
        return body, copy

    # -- thinking ---------------------------------------------------------

    def _thinking(self, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
        item: ThinkingItem = entry.item
        p = theme.PALETTE
        now = time.monotonic()
        # The live running time is drawn dimmed, like a settled block's
        # detail: only the label sweeps.
        label = item.summary_text()
        elapsed = item.running_time(now)
        # Shimmer phase derives at render time; settled items keep a stable
        # cache key (phase None).
        phase = None if item.done else shimmer_now(
            len(label) + 2 * theme.SHIMMER_BAND_WIDTH
        )
        key = (self.epoch, width, item.expanded, len(item.reasoning),
               item.done, item.duration, item.tokens, phase)

        def build():
            if item.done:
                pill = Text(
                    item.summary_text(),
                    style=f"italic {p['muted']}",
                )
            else:
                pill = shimmer_text(
                    label, *theme.SHIMMER_THINKING, phase=phase,
                )
                if elapsed:
                    pill.append(f" {elapsed}", style=p["muted"])
            strips, starts = render_tagged(pill, width)
            if item.expanded:
                body, body_starts = _prefix_strips(
                    *render_tagged(
                        Text(item.reasoning, style=f"italic {p['reasoning']}"),
                        width - 2,
                    ),
                    width,
                )
                strips.extend(body)
                starts.extend(body_starts)
            return strips, starts

        return _cached(self, entry, key, build)

    # -- tool call ----------------------------------------------------------

    def _tool(self, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
        item: ToolItem = entry.item
        p = theme.PALETTE
        label = item.name
        phase = (
            shimmer_now(len(label) + 2 * theme.SHIMMER_BAND_WIDTH)
            if item.status is ToolStatus.MAKING_CALL else None
        )
        key = (self.epoch, width, item.expanded, item.status, len(item.args),
               len(item.output), phase,
               None if item.usage is None else (
                   item.usage.input_tokens, item.usage.output_tokens,
                   item.usage.approximate, item.usage.additions,
                   item.usage.deletions,
               ))
        view = ToolCallView(
            name=item.name, args=item.args, output=item.output,
            status=item.status, expanded=item.expanded,
        )
        if item.status is ToolStatus.MAKING_CALL:
            cached = self._args_cache.get(entry.id)
            if cached is None or cached[0] != len(item.args):
                cached = (len(item.args), _stream_parts(item.name, item.args))
                self._args_cache[entry.id] = cached
            live_name, live_detail = cached[1]

        def build():
            if item.status is ToolStatus.MAKING_CALL:
                name, detail = live_name, live_detail
                dot = Text("•", style=p["warning"])
                # The name sits at the body's text color, brightening
                # through the sweep; the args stay dimmed.
                head = shimmer_text(
                    name, p["text"], theme.SHIMMER_THINKING[1], phase=phase,
                )
                if detail:
                    head.append(" " + detail, style=p["muted"])
            else:
                dot = Text("•", style=p[item.STATUS_COLOR_KEY[item.status]])
                head = _tool_head(item, view)
            if item.usage is not None:
                head.append(" " + format_usage(item.usage), style=p["muted"])
            # The header never wraps: it is cropped to the same max size for
            # every tool (and to the available width on narrow terminals).
            head.truncate(max(0, min(width, HEADER_MAX) - 2), overflow="ellipsis")
            strips, starts = render_tagged(Text.assemble(dot, " ", head), width)
            if item.expanded:
                body, body_starts = _prefix_strips(
                    *render_tagged(body_renderable(view), width - 2),
                    width,
                    _seg("│ ", p["border"]),
                )
                strips.extend(body)
                starts.extend(body_starts)
            return strips, starts

        return _cached(self, entry, key, build)

    # -- the pending strip ---------------------------------------------------

    def _shimmering(self, item: PendingItem, width: int) -> tuple[list[Strip], list[RowCopy]]:
        p = theme.PALETTE
        # The running time is drawn dimmed, like a settled block's detail:
        # only the label sweeps.
        head = shimmer_text(
            item.label, *theme.SHIMMER_PROCESSING,
            phase=shimmer_now(len(item.label) + 2 * theme.SHIMMER_BAND_WIDTH),
        )
        head.append(
            f" {format_elapsed(time.monotonic() - item.started)}",
            style=p["muted"],
        )
        if item.hint:
            head.append(f"  ({item.hint})", style=p["muted"])
        return render_tagged(head, width)

    # -- one-liners -----------------------------------------------------------

    def _line(self, item: LineItem, width: int) -> tuple[list[Strip], list[RowCopy]]:
        p = theme.PALETTE
        color_key = {
            "error": "error", "warn": "warning", "success": "success",
            "info": "muted", "hint": "muted",
        }.get(item.kind, "muted")
        glyph = _GLYPHS.get(item.kind, "")
        text = Text(f"{glyph}{item.text}", style=p[color_key])
        return render_tagged(text, width)

    def _footer(self, item: TurnSummaryItem, width: int) -> tuple[list[Strip], list[RowCopy]]:
        """The per-turn footer: wall time and ``↑in ↓out`` token spend."""
        text = f"Worked for {format_duration(item.total)}"
        if item.busy is not None and item.idle is not None:
            text += (f" ({format_duration(item.busy)} | "
                     f"{format_duration(item.idle)})")
        if item.usage is not None:
            text += f" · {format_usage(item.usage)}"
        return render_tagged(Text(text, style=theme.PALETTE["muted"]), width)


class _BorderedTableElement(RichTableElement):
    """Rich's markdown table, drawn as a real boxed table.

    rich.markdown defaults to ``box.SIMPLE`` (no outer or column borders),
    which reads as loose text in the transcript. Render through rich's
    ``Table`` with a rounded border instead, keeping the palette's
    ``markdown.table.border``/``markdown.table.header`` styles and the
    cell wrapping a narrow transcript needs."""

    def __rich_console__(self, console, options):
        table = Table(
            box=box.ROUNDED,
            style="markdown.table.border",
            show_edge=True,
            show_lines=True,
            collapse_padding=False,
        )

        if self.header is not None and self.header.row is not None:
            for column in self.header.row.cells:
                heading = column.content.copy()
                heading.stylize("markdown.table.header")
                # overflow="fold" wraps cell text instead of ellipsizing it.
                table.add_column(heading, justify="left", overflow="fold")

        if self.body is not None:
            for row in self.body.rows:
                table.add_row(*[cell.content for cell in row.cells])

        # Leave the last cell of the line blank: a table that reaches the
        # terminal's final column sits in the pending-wrap state, and some
        # terminals drop/overwrite that last glyph (usually a right border).
        yield Padding(table, (0, 1, 0, 0))


class _Heading(RichHeading):
    """Left-aligned headings.

    rich's Heading implementation differs between versions (14.1 renders h1
    as a centered Panel; later versions center it via LEVEL_ALIGN), so
    implement the small TextElement contract directly instead of relying on
    either.
    """

    @classmethod
    def create(cls, markdown, token):
        return cls(token.tag)

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.style_name = f"markdown.{tag}"

    def on_enter(self, context) -> None:
        self.text = Text()
        context.enter_style(self.style_name)

    def on_leave(self, context) -> None:
        context.leave_style()

    def __rich_console__(self, console, options):
        text = self.text.copy()
        text.justify = "left"
        yield text


class _ListItem(RichListItem):
    """rich's list item with markdown markers: ``"- "`` and ``"1. "``
    instead of rich's ``" • "`` / ``" 1 "``. Wrapped lines hang under the
    item text, not the marker."""

    def _render(self, console, options, marker, style_name):
        options = options.update(width=options.max_width - len(marker))
        lines = console.render_lines(self.elements, options, style=self.style)
        style = console.get_style(style_name, default="none")
        padding = Segment(" " * len(marker), style)
        for i, line in enumerate(lines):
            yield Segment(marker, style) if i == 0 else padding
            yield from line
            yield Segment("\n")

    def render_bullet(self, console, options):
        yield from self._render(console, options, "- ", "markdown.item.bullet")

    def render_number(self, console, options, number, last_number):
        yield from self._render(
            console, options, f"{number}. ", "markdown.item.number",
        )


class _Markdown(RichMarkdown):
    """rich.markdown with boxed tables, left-aligned headings, and markdown
    list markers."""

    elements: ClassVar[dict[str, type]] = dict(
        RichMarkdown.elements,
        heading_open=_Heading,
        table_open=_BorderedTableElement,
        list_item_open=_ListItem,
    )


# Blocks whose rendered form diverges from the LLM's markdown (box-drawing
# tables, '▌' quotes) carry their verbatim markdown source for copy.
_RAW_COPY_TOKENS = frozenset({"blockquote_open", "table_open"})
_block_seq = 0


def _settled_tagged(
    text: str, width: int, *, pad_leading: bool = False,
) -> tuple[list[Strip], list[RowCopy]]:
    """Render a settled assistant chunk: markdown blocks plus code fences.

    Parsed into top-level markdown-it blocks so headings get a blank line
    above, code fences get one above and below (with bare fences left
    uncolored), and blockquotes/tables carry their verbatim markdown source
    on their :class:`RowCopy` metadata for copy. ``pad_leading`` controls
    whether a block on the chunk's first line gets top padding (False for an
    answer's first line).
    """
    global _block_seq
    lines = text.splitlines()
    tokens = _MD_PARSER.parse(text)
    strips: list[Strip] = []
    copy: list[RowCopy] = []
    seen_content = pad_leading

    for idx, token in enumerate(tokens):
        if token.level != 0 or token.nesting < 0 or not token.map:
            continue
        raw = "\n".join(lines[token.map[0]:token.map[1]]).strip("\n")
        is_fence = token.type == "fence"
        if is_fence:
            language = token.info.strip()
            part = (
                highlight_code(token.content, language=language)
                if language else Text(token.content)
            )
            source = None
            pad_top = seen_content
        else:
            if not raw.strip():
                continue
            # rich.markdown collapses single newlines into spaces; make them
            # hard breaks so "line1\nline2" renders as two lines.
            part = _Markdown(re.sub(r"(?<!\n)\n(?!\n)", "  \n", raw))
            has_raw_child = token.type in _RAW_COPY_TOKENS
            if not has_raw_child and token.nesting == 1:
                for child in tokens[idx + 1:]:
                    if child.level == 0:
                        break
                    if child.type in _RAW_COPY_TOKENS:
                        has_raw_child = True
                        break
            if has_raw_child:
                _block_seq += 1
                source = (_block_seq, raw)
            else:
                source = None
            pad_top = token.type == "heading_open" and seen_content

        rendered, flags = render_tagged(part, width)
        if is_fence:  # code keeps its inner layout, minus the outer blank rows
            keep = [i for i, s in enumerate(rendered) if s.text.strip()]
            pairs = list(zip(rendered, flags))[keep[0]:keep[-1] + 1] if keep else []
        else:
            # Drop rich.markdown's inter-block blank strips so prose stays
            # contiguous.
            pairs = [(s, f) for s, f in zip(rendered, flags) if s.text.strip()]
        if not pairs:
            continue
        seen_content = True
        # Never stack two gap rows (e.g. code bottom padding + heading top).
        if pad_top and (not strips or strips[-1].text.strip()):
            strips.append(Strip.blank(width))
            copy.append(RowCopy())
        strips.extend(s for s, _ in pairs)
        copy.extend(
            RowCopy(f.starts, f.chrome, f.skip, source) if source is not None else f
            for _, f in pairs
        )
        if is_fence:
            strips.append(Strip.blank(width))
            copy.append(RowCopy())
    return strips, copy


def _tool_head(item: ToolItem, view: ToolCallView) -> Text:
    """The settled tool line: verb + displayed name, plus a one-line detail
    when the summary adds more than the bare name."""
    verb = item.STATUS_VERB[item.status]
    name = display_name(item.name)
    head = Text(f"{verb} {name}" if verb else name)
    if item.status is ToolStatus.CALL_SUCCEEDED and not (
        item.expanded and item.name == "run_bash"
    ):
        # The summary is ``displayed name + detail``; append just the detail
        # so a bespoke name (MCP: ``server · tool``) is not duplicated.
        head.append_text(_tool_summary_text(view)[len(name):])
    return head


@singledispatch
def render_item(item, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return render_tagged(Text(repr(item)), width)


@render_item.register
def _(item: UserItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._user(entry, width)


@render_item.register
def _(item: AssistantItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._assistant(entry, width)


@render_item.register
def _(item: ThinkingItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._thinking(entry, width)


@render_item.register
def _(item: ToolItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._tool(entry, width)


@render_item.register
def _(item: PendingItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._shimmering(item, width)


@render_item.register
def _(item: LineItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._line(item, width)


@render_item.register
def _(item: TurnSummaryItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return presenter._footer(item, width)


@render_item.register
def _(item: DividerItem, presenter, entry, width: int) -> tuple[list[Strip], list[RowCopy]]:
    return render_tagged(Text(item.text, style=theme.PALETTE["accent"]), width)


def _undo_span(strips: list[Strip]) -> tuple[int, int, int] | None:
    """``(row, first column, end column)`` of the ``↩ undo to here`` line."""
    for i, strip in enumerate(strips):
        if UNDO_LABEL in strip.text:
            text = strip.text
            start = cell_len(text) - cell_len(text.lstrip())
            return i, start, cell_len(text.rstrip())
    return None


def _cached(presenter, entry, key, build):
    """Per-entry strip cache: return the strips cached under ``key``, or
    build (and cache) them. A change of width/epoch/content misses."""
    cached = presenter._cache.get(entry.id)
    if cached is not None and cached[0] == key:
        return cached[1]
    value = build()
    presenter._cache[entry.id] = (key, value)
    return value


def _prefix_strips(
    strips: list[Strip], tags: list[RowCopy], width: int,
    prefix_seg: Segment | None = None,
) -> tuple[list[Strip], list[RowCopy]]:
    """Prefix already-rendered body strips (rendered at ``width - 2``) with a
    two-cell column to ``width``: a blank indent when ``prefix_seg`` is None
    (the hanging indent under a marker row), otherwise the given two-cell
    segment — e.g. the '│ ' expand bar of an expanded tool body. Row for
    row, so the copy metadata carries over unchanged."""
    prefix = Strip.blank(2) if prefix_seg is None else Strip([prefix_seg], 2)
    return (
        [Strip.join([prefix, s]).adjust_cell_length(width) for s in strips],
        tags,
    )


def _seg(text: str, style) -> Segment:
    return Segment(text, Style.parse(style) if isinstance(style, str) else style)
