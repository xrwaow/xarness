"""The xarness chat application — a thin client of the host API.

Owns the widget tree and renders the event stream of one headless
:class:`~xarness.session.Session` running in the host process. All state
and logic — the turn loop, tool execution, steering, undo/retry,
accept/reject, compaction, persistence — live in the session; this process
only renders events and sends commands. It never imports the session, tools, gitwork or
sandbox modules.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import httpx
from rich.cells import cell_len
from rich.segment import Segment
from rich.style import Style
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.css.query import NoMatches
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import OptionList, Static, TextArea
from textual.worker import Worker
from textual_flowview import Anchor, FlowModel, FlowView

from .. import theme
from ..clientlib import ClientError, XarnessClient
from ..config import DEFAULT_CONFIG_PATH, save_preferences
from ..images import ImageAttachment, ImageRef
from ..protocol import (
    Accept,
    AnswerAsk,
    AskQuestion,
    AskResolved,
    Cancel,
    Command,
    CommandResult,
    CompactionOutcome,
    CreateSessionRequest,
    DiffChanged,
    DiffScope,
    DiscardQueued,
    Event,
    Filter,
    FlushQueued,
    HistoryReplaced,
    MessageAdded,
    Notice,
    ProcessingStarted,
    QuitVerdict,
    Reject,
    Rollback,
    RoundComplete,
    SendMessage,
    SessionDefaults,
    SessionDeleted,
    SessionSummary,
    SetEffort,
    SetMode,
    SetSandbox,
    SetViewState,
    Snapshot,
    Status,
    StatusChanged,
    StreamError,
    SwitchModel,
    TurnEnded,
    ViewState,
)
from . import transcript as tflow
from .confirm_screen import ConfirmScreen
from .list_picker import (
    SANDBOX_NONE,
    ListPicker,
    merge_session_event,
    name_options,
    sandbox_options,
    session_options,
    theme_options,
)
from .refs_screen import RefsScreen
from .tools_screen import ToolsScreen
from .transcript import DividerItem, LineItem, Transcript, UserItem
from .widgets import (
    AskBar,
    ChatInput,
    DiffSummary,
    EffortMenu,
    GeneratingSpinner,
    InputStack,
    NotificationBar,
    StatusBar,
    SteerQueueBar,
    SuggestionPopup,
)

# Reconnect backoff for the one recovery loop (seconds).
RECONNECT_MIN = 0.25
RECONNECT_MAX = 4.0

INPUT_PLACEHOLDER = (
    "Send a message…  (Enter: send · Shift+Enter: newline · Tab: mode)"
)
ASK_PLACEHOLDER = "Type your answer…  (Enter: send · Esc: skip)"


# Shown while a session has no messages yet (notices such as /new's hint do
# not count). Kept as lines so the view can centre it on either axis.
WELCOME_ART = (
    "... ...  ....   ... ..  .. ...     ....   ....   ....",
    " '|..'  '' .||   ||' ''  ||  ||  .|...|| ||. '  ||. '",
    "  .|.   .|' ||   ||      ||  ||  ||      . '|.. . '|..",
    ".|  ||. '|..'|' .||.    .||. ||.  '|...' |'..|' |'..|'",
)


# How long a first Esc stays "armed" waiting for the confirming second one.
INTERRUPT_ARM_SECONDS = 2.5

# How long an open /sessions picker waits before retrying its list stream.
# Only used after a drop or a host restart: the rows themselves are pushed.
SESSIONS_RECONNECT_SECONDS = 1.5

# How long to wait for a cancel command to unwind before exiting anyway.
CANCEL_TIMEOUT = 2.0

COMMANDS: dict[str, SlashCommand] = {}


@dataclass(frozen=True)
class SlashCommand:
    """One slash command: the popup, dispatcher and usage errors share it."""

    name: str
    description: str
    handler: Callable[[AgentApp, str], None]
    # Takes an argument: the popup completes the word and lets the user type
    # it instead of executing immediately (Enter on "filter" used to run the
    # command with an empty arg).
    takes_arg: bool = False


def _command(name: str, description: str, handler, takes_arg: bool = False):
    COMMANDS[name] = SlashCommand(name, description, handler, takes_arg)


_command("tools", "browse tools and manage MCP servers",
         lambda s, a: s.call_later(s._open_tools))
_command("model", "choose what model and reasoning effort to use (idle only)",
         lambda s, a: s._pick_model())
_command("sessions", "resume a previous session",
         lambda s, a: s.call_later(s._open_sessions_async))
_command("mode", "switch between plan (read-only) and write mode (idle only)",
         lambda s, a: s._switch_mode())
_command("sandbox", "choose the sandbox profile or none (idle only; also before the first message)",
         lambda s, a: s._pick_sandbox())
_command("filter", "add/remove/list paths excluded from the sandbox mounts",
         lambda s, a: s._handle_filter_command(a), takes_arg=True)
_command("refs", "add/remove this workspace's external reference paths",
         lambda s, a: s._handle_refs_command(a), takes_arg=True)
_command("theme", "choose a color theme",
         lambda s, a: s._handle_theme_command(a) if a else s._pick_theme(),
         takes_arg=True)
_command("new", "leave this session and start a fresh chat",
         lambda s, a: s._start_new_session())
_command("delete",
         "delete the current session and start a new one (your files are left exactly as they are)",
         lambda s, a: s.call_later(s._delete_async))
_command("diff", "show pending changes (optionally: /diff <path>)",
         lambda s, a: s._show_diff_command(a), takes_arg=True)
_command("accept",
         "lock in the changes made so far (they stop showing in /diff and can no longer be undone)",
         lambda s, a: s._accept())
_command("reject", "discard all changes made since the last /accept",
         lambda s, a: s._reject_with_confirm())
_command("undo", "drop the last turn and revert its file edits",
         lambda s, a: s.call_later(s._run_undo))
_command("retry", "revert the last turn's file edits and resend your message",
         lambda s, a: s._post_command(Rollback(resend=True)))


# Transcript virtualization: the chat log is a textual_flowview.FlowView —
# it paints only the visible rows, so the whole history lives in the model
# and no windowing/pagination is needed at any transcript length.


class ChatFlowView(FlowView):
    """FlowView with re-entrant presentation defused.

    ``present`` runs on the event loop via a Textual worker, and Textual's
    eager task factory starts ``create_task`` coroutines *synchronously on
    the current stack*. So a present kicked off from layout/scroll/compositor
    paint re-enters the paint/present cycle on the same stack, ~30 frames
    deeper per hop — in the wild that marched to the recursion limit
    mid-render and permanently pinned entries to stale presentations.

    Always deferring to a fresh event-loop turn breaks every such cycle; the
    extra frame of latency is invisible. ``_pending_present`` dedupes on
    entry id so an entry never queues twice. (Long-term fix: in
    textual_flowview itself.)"""

    can_focus = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._pending_present: set[int] = set()
        # (entry id, its height before the shrink) — see hold_entry_in_view.
        self._held: tuple[int, int] | None = None

    def _present_entry(self, entry) -> None:  # type: ignore[override]
        if entry.id in self._pending_present:
            return
        self._pending_present.add(entry.id)
        self.call_after_refresh(self._do_present_entry, entry)

    def _do_present_entry(self, entry) -> None:
        self._pending_present.discard(entry.id)
        super()._present_entry(entry)

    def hold_entry_in_view(self, entry) -> None:
        """Keep ``entry`` on screen across its next shrink: closing the
        compaction panel shrinks it in place, and the reflow's anchor would
        otherwise leave the viewport below it."""
        self._held = (entry.id, self._viewport.height_of(entry))

    def _refresh_layout(self, anchor_state, *, dirty_entry=None) -> None:  # type: ignore[override]
        super()._refresh_layout(anchor_state, dirty_entry=dirty_entry)
        viewport, held = self._viewport, self._held
        if (held is None or dirty_entry is None or dirty_entry.id != held[0]
                or viewport.height_of(dirty_entry) == held[1]):
            return  # not the reflow that lands the shrink
        self._held = None
        offset = viewport.offset_of(dirty_entry)
        target = self.max_scroll_y if self.following else viewport.scroll_y
        if offset is not None and offset < target:
            # The shrink pushed the entry above the viewport top: scroll back
            # to it (queued after the anchor's own scroll, so it wins).
            self.scroll_to(y=offset, animate=False)

    def _welcome_visible(self) -> bool:
        """A new session's only rows are notices (/new's hint, startup
        warnings); the wordmark sits over them until the first real
        transcript item arrives."""
        model = getattr(self, "_model", None)
        if model is None:
            return False
        return not any(
            entry.alive and not isinstance(entry.item, LineItem)
            for entry in model.entries
        )

    def _welcome_row(self, y: int, width: int) -> Strip | None:
        """The centred wordmark row at ``y``, or ``None`` outside its rows."""
        height = self.content_region.height
        if width <= 0 or height <= 0:
            return None
        lines = WELCOME_ART
        block_width = max(len(line) for line in lines)
        if len(lines) > height:
            # Too short for the whole mark: crop it vertically as well.
            crop = (len(lines) - height) // 2
            lines = lines[crop:crop + height]
            top = 0
        else:
            top = (height - len(lines)) // 2
        row = y - top
        if not 0 <= row < len(lines):
            return None
        line = lines[row]
        if block_width > width:
            # Narrow terminal: crop the block symmetrically instead of
            # wrapping it (wrapping destroys the letter shapes).
            crop = (block_width - width) // 2
            line = line[crop:crop + width]
            left = 0
        else:
            left = (width - block_width) // 2
        palette = theme.PALETTE
        bg = Style(bgcolor=palette["bg"])
        ink = Style(color=palette["text"], bgcolor=palette["bg"])
        parts = [Strip.blank(left, bg)]
        if line:
            parts.append(Strip([Segment(line, ink)], cell_len(line)))
        right = width - left - cell_len(line)
        if right > 0:
            parts.append(Strip.blank(right, bg))
        return Strip.join(parts).adjust_cell_length(width)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        # Empty/unstyled cells (blank rows of an empty or partially-filled
        # log) carry no bg and fall through to the TERMINAL's default colors
        # — the widget CSS background does not reach raw strip cells. Fill
        # them with the palette so e.g. a fresh draft chat doesn't show the
        # terminal's (dark) background after a /theme switch. Cell styles
        # win, so presenter-painted rows are untouched.
        if any(seg.style is None or seg.style.bgcolor is None for seg in strip):
            strip = strip.apply_style(Style(bgcolor=theme.PALETTE["bg"]))
        if self._welcome_visible():
            welcome = self._welcome_row(y, strip.cell_length)
            if welcome is not None:
                return welcome
        # The lib's _decorate_line applies the selection highlight with
        # Strip.apply_style, and rich's style merge lets each cell's own
        # bgcolor win — so rows whose cells carry an explicit background
        # (the user-message box's surface) highlight nothing when selected.
        # Re-apply the selection span here with the cell styles overridden.
        selection = self.text_selection
        if selection is None:
            return strip
        span = selection.get_span(y + int(self.scroll_offset.y))
        if span is None:
            return strip
        width = strip.cell_length
        if width <= 0:
            return strip
        body_start = min(self._left_gutter_w(), width)
        body_end = max(body_start, width - self._right_gutter_w())
        body_text = strip.crop(body_start, body_end).text
        n = len(body_text)
        # The span is in *character* offsets into the body (end == -1 means
        # "to end of line"); convert to cells, or CJK / emoji rows highlight
        # the wrong columns. Same conversion the lib's _decorate_line does.
        end_c = n if span[1] == -1 else span[1]
        start_c = max(0, min(span[0], n))
        end_c = max(start_c, min(end_c, n))
        start_cell = body_start + cell_len(body_text[:start_c])
        end_cell = body_start + cell_len(body_text[:end_c])
        if end_cell <= start_cell:
            return strip
        sel_style = self.selection_style
        out = []
        x = 0
        for segment in strip:
            if start_cell <= x < end_cell:
                # ``+`` lets the right operand win: selection colors override
                # any cell bg/fg, while meta (content offsets) is kept. Blank
                # filler cells can carry style=None — use the selection style
                # alone there (None + Style raises TypeError).
                base = segment.style
                out.append(Segment(
                    segment.text,
                    base + sel_style if base is not None else sel_style,
                ))
            else:
                out.append(segment)
            x += segment.cell_length
        return Strip(out, width)

    def _row_copy(self, y: int) -> tflow.RowCopy:
        """Per-row :class:`RowCopy` metadata for row ``y``."""
        located = self._viewport.locate(y)
        if located is None:
            return tflow.RowCopy()
        entry = self._viewport.entries[located[0]]
        local_y = located[1]
        copy = getattr(self._layout.get(entry, self._body_width()), "copy", ())
        return copy[local_y] if local_y < len(copy) else tflow.RowCopy()

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Extract the selection using each row's :class:`RowCopy` metadata:
        skips layout padding, strips leading chrome (gutter / user marker),
        rejoins soft-wrapped continuations, and substitutes the LLM's verbatim
        markdown for blocks (blockquotes, tables) whose on-screen form differs."""
        picked = super().get_selection(selection)
        if picked is None:
            return None
        pieces = iter(picked[0].split("\n"))
        last = self._viewport.total_height - 1
        start = 0 if selection.start is None else max(0, selection.start.y)
        end = last if selection.end is None else min(selection.end.y, last)
        lines: list[str] = []
        emitted_sources: set[int] = set()
        prev_y: int | None = None
        for y in range(start, end + 1):
            span = selection.get_span(y)
            if span is None:
                continue
            piece = next(pieces)
            info = self._row_copy(y)
            if info.skip:
                prev_y = y
                continue
            if info.source is not None:
                # Single-row partial drag inside a quote/table copies the
                # selected slice; multi-row or full-row copies the markdown.
                block_id, md = info.source
                if span[1] == -1 or start != end:
                    if block_id not in emitted_sources:
                        emitted_sources.add(block_id)
                        lines.append(md)
                    prev_y = y
                    continue
            piece = piece[max(0, info.chrome - span[0]):]
            if lines and y == prev_y + 1 and not info.starts:
                if piece:
                    if lines[-1] and not lines[-1].endswith((" ", "\t")):
                        lines[-1] += " "
                    lines[-1] += piece.lstrip()
            else:
                lines.append(piece)
            prev_y = y
        return "\n".join(lines), "\n"

    def on_click(self, event: events.Click) -> None:
        """Close an open undo affordance when the click lands on empty log
        space (no entry under it). Clicks that do hit an entry are classified
        by the ``Clicked`` message, which only fires the affordance on its
        own text.

        No ``super()`` call: Textual dispatches the base ``FlowView``'s own
        ``on_click`` (the one that posts ``Clicked``) as a separate MRO
        handler, so calling it here would post every click twice."""
        offset = event.get_content_offset(self)
        if offset is None or self._entry_at_screen(offset.x, offset.y) is None:
            self.app.close_undo_affordances()


class AgentApp(App[None]):
    CSS_PATH = "styles.tcss"
    TITLE = "xarness"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+c", "copy_or_quit", "Copy / Quit", priority=True),
        Binding("ctrl+shift+c", "copy_selection", "Copy", priority=True),
        Binding("escape", "interrupt", "Interrupt", priority=True),
        Binding("ctrl+shift+backspace", "steer_discard", "Discard queued", priority=True),
    ]

    def __init__(
        self,
        client: XarnessClient | None,
        workspace: Path | None = None,
        session_name: str | None = None,
        config_path: Path | None = DEFAULT_CONFIG_PATH,
        draft_request: CreateSessionRequest | None = None,
        startup_notices: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.client = client
        self.workspace = workspace
        self.session_name = session_name
        self.config_path = config_path
        # Everything the draft will pass to create_session: the CLI's model/
        # sandbox/network/... choices live in one request, updated in place
        # by the draft pickers and replaced once the session is attached.
        self.draft_request = draft_request or CreateSessionRequest(
            workspace=str(workspace) if workspace else None,
        )
        self.startup_notices = startup_notices or []
        # Draft session: hosted on the server with draft=True (unlisted,
        # unpersisted until the first message promotes it). None until the
        # first draft command or message creates it.
        self._is_draft = False
        # Latest status from the session (drives the bars); a draft has
        # none until its draft session attaches.
        self._status: Status | None = None
        # The workspace's defaults (last active session's settings), filled
        # from the host for the draft's status bar and pickers.
        self._workspace_defaults: SessionDefaults | None = None
        # The pure reducer owns the transcript data; the FlowModel holds one
        # widget entry per item. _entries maps id(item) -> entry so live
        # mutations repaint the right row without a second copy of state.
        self._transcript = Transcript()
        self._flow_model: FlowModel = FlowModel()
        self._entries: dict[int, object] = {}
        self._anim: dict[int, object] = {}
        self._presenter = tflow.Presenter()
        # Transient hint lines ("press esc again …"), removed when the
        # assistant's message settles.
        self._hint_entries: list = []
        self._pump_worker: Worker | None = None
        # The /sessions picker's list stream (GET /v1/events), alive while the
        # modal is open; None when no picker is up.
        self._sessions_worker: Worker | None = None
        self._ask_future: asyncio.Future[str | None] | None = None
        self._ask_id: str | None = None
        self._ask_worker: Worker | None = None
        # Double-Esc interrupt: the first Esc arms it (and shows a prompt),
        # the second one within INTERRUPT_ARM_SECONDS actually cancels.
        self._interrupt_armed = False
        self._interrupt_timer = None
        self._at_search_timer = None
        # Commands go through one ordered queue worker: the server lock is
        # FIFO by arrival, so concurrent HTTP sends could reorder commands.
        self._command_queue: asyncio.Queue[Command] = asyncio.Queue()
        self._command_worker: Worker | None = None
        self._config_cache = None
        # Last rendered diff: anchors the reject confirmation.
        self._last_diff = None
        # The diff failure already reported (see refresh_diff_summary), so a
        # persistently broken workspace says it once instead of on every
        # refresh.
        self._diff_error: str | None = None
        # Pending draft creation task so concurrent draft commands share one.
        self._ensuring_session: asyncio.Task[bool] | None = None

    @property
    def model(self) -> str | None:
        """The current model choice (session status or pending draft request)."""
        if self._status is not None and self._status.model_name:
            return self._status.model_name
        return self.draft_request.model

    # -- live strip (owned by the transcript reducer) --------------------

    def _sync_compacting(self, state: str) -> None:
        """Mirror the session's compacting flag into the transcript strip
        (the summarizer emits no ProcessingStarted; status is the only
        signal)."""
        self._sync_entries(self._transcript.sync_compacting(state))

    # ------------------------------------------------------------------
    # layout

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **theme.CSS_VARIABLES}

    def compose(self) -> ComposeResult:
        yield ChatFlowView(
            model=self._flow_model,
            presenter=self._presenter,
            id="chat-log",
            anchor=Anchor.STICKY_BOTTOM,
            spacing=0,
            overscan=8,
            estimated_height=2,
        )
        yield NotificationBar(id="notification-bar")
        with InputStack(id="input-wrap"):
            yield DiffSummary(id="diff-summary")
            yield AskBar(id="ask-bar")
            yield SuggestionPopup(id="suggestion-popup")
            yield SteerQueueBar(id="steer-queue-bar")
            with Horizontal(id="input-row"):
                yield Static("›", id="input-prompt")
                yield ChatInput(
                    id="chat-input",
                    placeholder=INPUT_PLACEHOLDER,
                )
                yield GeneratingSpinner(id="generating-spinner")
        yield StatusBar(id="status-bar")
        # The effort menu: a persistent overlay shown/hidden per open.
        yield EffortMenu()

    async def on_mount(self) -> None:
        if self.client is None:
            # Connect inside the app's event loop: a client created under
            # another asyncio.run() would carry a closed loop and break on
            # first use under Textual.
            try:
                self.client = await XarnessClient.connect_unix()
            except ClientError as exc:
                # Nothing in the app can work without a host, and every
                # command would fail on a None client: report it and leave.
                self._error(f"could not connect to the host: {exc}")
                self.exit()
                return
        self.query_one("#chat-input", ChatInput).focus()
        self._refresh_bars()
        self._set_default_title()
        # Follow new output only while the user is parked at the bottom:
        # FlowView's STICKY_BOTTOM anchor does exactly that (released on a
        # scroll-up gesture, re-armed at the tail).
        self._load_draft_defaults()
        for notice in self.startup_notices:
            self._notice(notice)
        if self.session_name is not None:
            await self._attach(self.session_name)

    async def on_unmount(self) -> None:
        if self._command_worker is not None:
            self._command_worker.cancel()
            self._command_worker = None
        if self._sessions_worker is not None:
            self._sessions_worker.cancel()
            self._sessions_worker = None
        if self.client is not None:
            await self.client.aclose()

    # ------------------------------------------------------------------
    # Attach + event pump

    async def _attach(self, name: str) -> None:
        """Attach to a hosted session; the stream's first frame is its
        snapshot, so there is no separate GET to race with it."""
        if self._pump_worker is not None:
            self._pump_worker.cancel()
            self._pump_worker = None
        self.session_name = name
        # Drop the previous session's status before the new snapshot lands:
        # it would otherwise keep that session's spinner on until the first
        # frame arrives.
        self._status = None
        self._refresh_generating()
        self._pump_worker = self._pump_events(name)

    @work(group="stream", exit_on_error=False)
    async def _pump_events(self, name: str) -> None:
        """Consume the session's event stream, reconnecting with backoff.

        Every reconnect delivers a fresh Snapshot (full re-render); the
        client respawns a dead host on the next request. A 4xx from the
        stream endpoint (unknown session, unsupported schema) can never
        heal, so it is reported once instead of retried forever."""
        backoff = RECONNECT_MIN
        while self.session_name == name:
            try:
                async for item in self.client.attach(name):
                    if isinstance(item, Snapshot):
                        # The stream is alive: a later drop starts over.
                        backoff = RECONNECT_MIN
                        self._status = item.status
                        self._set_vision(item.status.supports_vision)
                        self._set_default_title()
                        await self._render_history(item)
                        self._refresh_bars()
                        self._sync_compacting(item.status.state)
                        await self.refresh_diff_summary()
                        self._sync_ask()
                    else:
                        await self._handle_event(item)
                # A clean end of stream is still the end (host restart,
                # eviction): reconnect like any other drop. A session that
                # went away cleared session_name and leaves the loop.
                if self.session_name == name:
                    self._error("connection closed — reconnecting")
            except asyncio.CancelledError:
                raise
            except (ClientError, httpx.HTTPError) as exc:
                if isinstance(exc, ClientError) and exc.permanent:
                    self._error(f"cannot open {name}: {exc}")
                    if self.session_name == name:
                        # Nothing was attached: don't leave the previous
                        # transcript showing under the new name.
                        self._pump_worker = None
                        self._detach()
                    return
                self._error(f"connection lost: {exc} — reconnecting")
            except Exception as exc:  # noqa: BLE001 - unexpected stream errors are reported, then the loop exits
                self._error(f"stream failed: {exc}")
                return
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, RECONNECT_MAX)

    async def _handle_event(self, event: Event) -> None:
        """Route one live event to the widgets."""
        if isinstance(event, StatusChanged):
            self._status = event.status
            self._set_vision(event.status.supports_vision)
            self._refresh_bars()
            self._sync_compacting(event.status.state)
            self._sync_refs_screen()
            self._sync_ask()
            return
        if isinstance(event, Notice):
            if event.level == "error":
                self._error(event.text)
            elif event.level == "warn":
                self._notify(event.text, kind="warn")
            else:
                self._notice(event.text)
            return
        if isinstance(event, MessageAdded):
            self._sync_entries(self._transcript.apply(event))
            return
        if isinstance(event, HistoryReplaced):
            await self._on_history_replaced(event)
            return
        if isinstance(event, AskResolved):
            self._on_ask_resolved(event)
            return
        if isinstance(event, DiffChanged):
            await self._show_diff_summary(event.summary)
            return
        if isinstance(event, TurnEnded):
            # The turn is fully unwound: the reducer settles anything still
            # live, drops the waiting strip, appends the footer for a finished
            # turn and stops the shimmer/status without inferring it from a
            # status change. The spinner is tied to that same end, so it can
            # never outlive the turn if a status frame was missed.
            self._sync_entries(self._transcript.apply(event))
            self._clear_hint_lines()
            if event.outcome == "finished":
                self._set_title_state("finished")
            else:
                self._set_default_title()
            if self._status is not None and self._status.state in (
                "running", "compacting",
            ):
                self._status = self._status.model_copy(update={"state": "idle"})
            self._refresh_generating()
            return
        if isinstance(event, SessionDeleted):
            # The session went away (deleted, or released by the host).
            self._detach()
            return
        if isinstance(event, ProcessingStarted):
            # A round opened and is waiting on the provider: the reducer puts
            # the strip up (this is the start of a turn AND every post-tools
            # round).
            self._sync_entries(self._transcript.apply(event))
            # Clear a stale "finished" suffix as soon as the next turn starts.
            self._set_default_title()
            return
        # Everything else is a streaming-round event: the reducer folds it
        # (dropping the waiting strip once content arrives) and reports the
        # items it created or mutated.
        self._sync_entries(self._transcript.apply(event))
        if isinstance(event, RoundComplete):
            self._complete_round(event)
        elif isinstance(event, StreamError):
            self._error(event.message)
            self._clear_hint_lines()

    @staticmethod
    def _history_text(event: HistoryReplaced) -> str:
        """Render a history rewrite's outcome (compaction or rollback)."""
        outcome = event.outcome
        if isinstance(outcome, CompactionOutcome):
            prefix = "auto-compacted" if outcome.automatic else "compacted"
            if not outcome.before_tokens:
                return f"{prefix}: nothing to compact yet"
            counts = (
                f"{outcome.before_tokens:,} → {outcome.after_tokens:,} tokens "
                f"(freed {max(0, outcome.before_tokens - outcome.after_tokens):,})"
            )
            # The handoff text itself is already rendered as a divider in the
            # rebuilt transcript; don't repeat it in a transient notice line.
            return f"{prefix}: {counts}"
        if outcome.note == "compaction_undo":
            return "compaction undone: pre-compaction history restored"
        note = {
            "reverted": "file edits reverted",
            "no_edits": "no file edits to revert",
            "no_tracking": (
                "no change tracking for this workspace — file edits could not "
                "be reverted"
            ),
        }[outcome.note]
        if outcome.resend:
            return f"retrying: {outcome.scope} rolled back ({note})"
        return f"undone: {outcome.scope} removed ({note})"

    # ------------------------------------------------------------------
    # Commands

    @contextmanager
    def _reporting(self, prefix: str = ""):
        """Turn a ClientError raised inside the block into a notification
        (prefixed)."""
        try:
            yield
        except ClientError as exc:
            self._error(f"{prefix}{exc}")

    async def _send_command(self, command: Command) -> CommandResult | None:
        """Send one command to the session; returns its result.

        Errors (busy rejection, unknown target, git failure) surface as an
        error line — the session broadcast the effects to everyone anyway."""
        if self.session_name is None:
            return None
        try:
            return await self.client.command(self.session_name, command)
        except ClientError as exc:
            self._error(str(exc))
            return None

    def _post_command(
        self, command: Command, *, ensure_draft: bool = False,
    ) -> None:
        """Queue a fire-and-forget command: results are ignored (the effects
        arrive as events / StatusChanged anyway). One worker drains the queue
        in order, so commands cannot overtake each other at the server.

        ``ensure_draft=True`` creates a draft session first when none is
        attached yet, so pre-session slash commands use the exact same
        command path as a started chat."""
        self._command_queue.put_nowait((command, ensure_draft))
        if self._command_worker is None or self._command_worker.is_finished:
            self._command_worker = self.run_worker(
                self._drain_commands(), group="command-queue", exclusive=True,
            )

    async def _drain_commands(self) -> None:
        while True:
            command, ensure_draft = await self._command_queue.get()
            try:
                if ensure_draft and self.session_name is None:
                    if not await self._ensure_session(draft=True):
                        continue
                await self._send_command(command)
            finally:
                self._command_queue.task_done()

    # ------------------------------------------------------------------
    # Terminal title

    def _set_terminal_title(self, title: str) -> None:
        """Write an OSC 0 sequence so the terminal tab/window shows `title`."""
        driver = self._driver
        if driver is None:
            return
        driver.write(f"\x1b]0;{title}\x07")
        driver.flush()

    def _title_for(self, path: str) -> str:
        """The workspace's own directory name for the terminal title.

        The status bar can afford a cropped path; a tab title cannot, and
        two workspaces named ``xarness`` under different parents must read
        the same (``xarness xarness``, not ``xarness projects/xarness``)."""
        name = Path(path.rstrip("/")).name
        return name or path

    def _base_title(self) -> str:
        """`xarness <workdir>` for the attached session, or the local draft."""
        workspace = self.view_status.workspace if self.session_name is not None else None
        path = workspace or str(self.workspace or Path.cwd())
        return f"xarness {self._title_for(path)}"

    def _set_default_title(self) -> None:
        """Default title: `xarness <workdir>` (no activity suffix)."""
        self._set_terminal_title(self._base_title())

    def _set_title_state(self, state: str) -> None:
        """`xarness <workdir> - <state>` (finished / ask), always derived from
        the current base so states never stack up."""
        self._set_terminal_title(f"{self._base_title()} - {state}")

    # ------------------------------------------------------------------
    # Status bar / bars

    def _refresh_bars(self) -> None:
        """Refresh everything driven by the status halves: the status bar, the
        input row's spinner and the steer queue."""
        self._refresh_status()
        self._refresh_steer_bar()
        self._refresh_generating()
        self._sync_diff_scope()

    def _sync_diff_scope(self) -> None:
        """Push the session's saved view state into the panel.

        The choice is session state (the chip posts SetViewState and the host
        saves it), so it survives a restart too: a reattached client shows
        what the user last selected. A draft chat has no session to ask, so
        the widget's own selection stands until one exists."""
        if self._status is None:
            return
        try:
            widget = self.query_one("#diff-summary", DiffSummary)
        except NoMatches:
            return  # app shutting down
        saved = self._status.view.diff_scope
        if widget.scope != saved:
            self.call_later(widget.set_scope, saved)

    def _refresh_status(self) -> None:
        status = self.view_status
        if self._status is None:
            self._set_vision(status.supports_vision)
        self.query_one("#status-bar", StatusBar).update_status(
            model_label=status.model_label,
            mode=status.mode,
            sandbox_name=status.sandbox_name,
            use_sandbox=status.use_sandbox,
            total_in=status.usage_total.input_tokens,
            total_out=status.usage_total.output_tokens,
            context_used=status.last_usage.context_tokens(
                status.keep_reasoning),
            context_limit=status.context_limit,
            workspace=status.workspace,
        )

    @property
    def view_status(self) -> Status:
        """The attached session's status, or — before any session exists — the
        draft's resolved status (workspace defaults over the config draft).
        Never ``None``."""
        return self._status if self._status is not None else self._draft_status_now()

    def _draft_status_now(self) -> Status:
        """The draft's status: the config's draft row, the folder's defaults
        (its last active session's settings) and the local pre-session picks
        — explicit pick > workspace default > config draft (mode is per
        session, so only an explicit pick changes it). A remembered
        model/sandbox the config no longer has is ignored, as the host does."""
        config, req = self._config_cache, self.draft_request
        base = config.draft if config else Status()
        ws = self._workspace_defaults or SessionDefaults()
        models = {m.name: m for m in config.models} if config else None
        sands = {s.name: s for s in config.sandboxes} if config else None
        ws_model = ws.model if models is None or ws.model in models else None
        ws_sandbox = ws.sandbox if sands is None or ws.sandbox in sands else None
        name = req.model or ws_model or base.model_name
        model = models.get(name) if models else None
        if model is not None:
            base = base.model_copy(update={
                **{k: getattr(model, k) for k in (
                    "max_context", "auto_compact", "auto_compact_threshold",
                    "supports_vision", "keep_reasoning")},
                "model_id": model.model_id or model.name,
            })
        effort = req.cot_strength or (
            ws.cot_strength if req.model is None and (
                ws.model is None or name == ws.model) else None
        ) or (model.cot_strength if model else None) or base.cot_strength
        sandbox = req.sandbox or ws_sandbox or base.sandbox_name
        profile = (sands or {}).get(sandbox)
        use_sandbox = (
            req.use_sandbox if req.use_sandbox is not None else
            ws.use_sandbox if (req.sandbox is None and req.preset is None
                               and ws.use_sandbox is not None
                               and (ws.sandbox is None
                                    or ws.sandbox == ws_sandbox)) else
            profile.use_sandbox if profile else base.use_sandbox
        )
        return base.model_copy(update={
            "model_name": name,
            "cot_strength": effort or "auto",
            "mode": req.mode if "mode" in req.model_fields_set else base.mode,
            "sandbox_name": sandbox,
            "use_sandbox": use_sandbox,
            "workspace": str(self.workspace) if self.workspace else None,
        })

    @work(group="draft-status", exit_on_error=False)
    async def _load_draft_defaults(self) -> None:
        """Draft chat: fetch /config and the folder's defaults for the status
        bar and pickers (harmless once a session is attached)."""
        if self.session_name is not None:
            return
        if self._config_cache is None:
            try:
                self._config_cache = await self.client.config()
            except ClientError:
                return
        defaults = None
        if self.workspace is not None:
            try:
                defaults = await self.client.workspace_defaults(str(self.workspace))
            except (ClientError, AttributeError):
                pass
        if self.session_name is None:
            self._workspace_defaults = defaults
            self._refresh_status()

    def _set_vision(self, supported: bool) -> None:
        try:
            self.query_one("#chat-input", ChatInput).supports_vision = supported
        except NoMatches:
            pass

    def on_chat_input_image_refused(
        self, event: ChatInput.ImageRefused,
    ) -> None:
        self._notify(
            f"{event.name}: the active model does not support image input "
            "(supports_vision is false in the config)",
            kind="warn",
        )

    def _refresh_generating(self) -> None:
        """Spin the input row's spinner exactly while a turn is streaming.

        A draft chat has no session to stream, so it never spins even if a
        stale status from a previous session is still around."""
        try:
            spinner = self.query_one("#generating-spinner", GeneratingSpinner)
        except NoMatches:
            return
        spinner.set_generating(
            self.session_name is not None
            and self.view_status.state in ("running", "compacting")
        )

    def _refresh_steer_bar(self) -> None:
        """Mirror the session's queued steer messages into the bar above the
        input. The queue is session state (StatusChanged.queued), so every
        client's bar shows it."""
        try:
            bar = self.query_one("#steer-queue-bar", SteerQueueBar)
        except NoMatches:
            return  # app shutting down
        queued = self.view_status.queued
        bar.update_items([q.text for q in queued])

    async def refresh_diff_summary(self, *, force: bool = False) -> None:
        """Recompute the pending-changes bar (hidden when empty or gitless).
        Live updates normally arrive as ``DiffChanged``; this is the attach/
        history-replaced path. A draft chat has no session stream: its panel
        is off until ``/diff`` asks for the workspace's set (``force``), so
        there is nothing to refresh while it is hidden."""
        try:
            shown = self.query_one("#diff-summary", DiffSummary).has_class("visible")
        except NoMatches:
            return  # app shutting down; DOM already pruned
        if (self.session_name is None or self._is_draft) and not (shown or force):
            return
        try:
            info = await self._load_diff()
        except ClientError as exc:
            # A failed diff is not "no changes": clearing the bar in silence
            # made a dead snapshot store (git init, a prune) look like a
            # clean workspace. Report it, once per distinct failure.
            info = None
            message = f"diff failed: {exc}"
            if message != self._diff_error:
                self._diff_error = message
                self._error(message)
        else:
            self._diff_error = None
        await self._show_diff_summary(info)
        # The open pane's text belongs to the file, which an undo (or another
        # agent) rewrote under it: refetch it, or the reader keeps the old
        # hunks beside the new numbers.
        widget = self.query_one("#diff-summary", DiffSummary)
        if (key := widget.active_diff_key) is not None:
            try:
                fresh = await self._load_diff(*key)
            except ClientError as exc:
                message = f"diff failed: {exc}"
                if message != self._diff_error:
                    self._diff_error = message
                    self._error(message)
            else:
                if fresh is not None and (fresh.text or "").strip():
                    widget.refresh_diff_text(fresh.text)
                elif info is not None and not (
                    any(row.path == key[0] for row in info.files)
                    or any(group.prefix.rstrip("/") == key[0].rstrip("/")
                           for group in info.groups)
                ):
                    # The row left the pending set (an undo, an accept): no
                    # stale hunks beside new numbers.
                    widget.hide_diff()

    async def _show_diff_summary(self, info) -> None:
        """Render one DiffInfo (or clear when empty/None)."""
        try:
            widget = self.query_one("#diff-summary", DiffSummary)
        except NoMatches:
            return  # app shutting down; DOM already pruned
        if info is None or (not info.files and not info.groups):
            self._last_diff = None
            await widget.clear()
        else:
            self._last_diff = info
            await widget.set_summary(info)

    # ------------------------------------------------------------------
    # Submission / ask flow

    def on_chat_input_chat_submitted(self, event: ChatInput.ChatSubmitted) -> None:
        # While the ask tool waits for an answer, every submission is the
        # answer — never a chat message or slash command. Empty text is
        # ignored so the "send now" Enter can't submit a blank answer.
        if self._ask_future is not None and not self._ask_future.done():
            answer = event.text.strip()
            if answer:
                self._ask_future.set_result(event.text)
            elif (choice := self.query_one("#ask-bar", AskBar).selected()) is not None:
                # Enter on an empty input takes the highlighted choice.
                self._ask_future.set_result(choice)
            return
        text = event.text.strip()
        if not text:
            # Empty input + Enter while messages are queued: send now.
            self._flush_queued_now()
            return
        # The user is acting: follow the output their submission produces
        # (their own message, or /tools-style command output landing at the
        # bottom). Without this, a log scrolled up to read stays parked even
        # though the sticky anchor re-arms only at the bottom.
        self._flow_view().scroll_to_bottom(animate=False)
        # Only a known slash command is a command: anything else that
        # merely starts with "/" (e.g. a path or prose) is plain chat text.
        if text.startswith("/") and self._handle_slash_command(text):
            return
        self._submit(text, event.images)

    def _submit(self, text: str, images: list[ImageAttachment | ImageRef] | None = None) -> None:
        """Send a message. No local echo: the message lands in the transcript
        when MessageAdded arrives, identically for every client."""
        self.call_later(self._submit_async, text, images)

    async def _ensure_session(self, *, draft: bool = False) -> bool:
        """Create the session if none is attached yet.

        ``draft=True`` hosts a draft session (unlisted, unpersisted until
        the first message promotes it), so pre-session slash commands run
        against a real Session without polluting the listing."""
        if self.session_name is not None:
            return True
        if self._ensuring_session is not None and not self._ensuring_session.done():
            return await self._ensuring_session
        task = asyncio.create_task(self._create_and_attach(draft=draft))
        self._ensuring_session = task
        try:
            return await task
        finally:
            if self._ensuring_session is task:
                self._ensuring_session = None

    async def _create_and_attach(self, *, draft: bool) -> bool:
        request = self.draft_request.model_copy(update={
            "workspace": str(self.workspace) if self.workspace else None,
            "view": ViewState(diff_scope=self._selected_diff_scope()),
            "draft": draft,
        })
        try:
            summary = await self.client.create_session(request)
        except ClientError as exc:
            self._error(f"could not start a session: {exc}")
            return False
        # The draft request is spent: a later /new must not reuse one-shot
        # CLI overrides.
        self.draft_request = CreateSessionRequest(
            workspace=request.workspace,
        )
        self._is_draft = draft
        await self._attach(summary.name)
        return True

    async def _submit_async(
        self, text: str, images: list[ImageAttachment | ImageRef] | None,
    ) -> None:
        # Draft chat: the session comes into existence on the server with
        # the first message (or promotes an existing draft session on send).
        # A draft stays unlisted and unpersisted until the host promotes it
        # on this first message, so an abandoned chat leaves no row behind.
        if self.session_name is None and not await self._ensure_session(draft=True):
            self._restore_unsent(text, images)
            return
        self._is_draft = False
        # Images travel as content-addressed references: the bytes are
        # uploaded once (PUT /images/{sha}), the command carries only the
        # refs. An attachment that is already a ref (an undone message put
        # back in the input) is already stored.
        refs: list[ImageRef] = []
        for image in images or ():
            # Check the subclass first: ImageAttachment IS an ImageRef, so
            # testing for a ref would skip the upload and send a hash the
            # host never received. Only a plain ref (an undone message put
            # back in the input) is already stored.
            if not isinstance(image, ImageAttachment):
                refs.append(image)
                continue
            data = image.data()
            try:
                await self.client.upload_image(self.session_name, data, image.id)
            except ClientError as exc:
                self._error(f"could not upload {image.name}: {exc}")
                continue
            # Send the ref shape only: the bytes are on the host now.
            refs.append(ImageRef(
                id=image.id, name=image.name, mime=image.mime,
                width=image.width, height=image.height,
            ))
        result = await self._send_command(SendMessage(text=text, images=refs or None))
        if result is None:
            # The command never landed (transport failure, rejected send):
            # the message is not in the conversation, so give it back.
            self._restore_unsent(text, images)

    def _restore_unsent(
        self,
        text: str,
        images: list[ImageAttachment | ImageRef] | None = None,
    ) -> None:
        """Put an unsent message back in the input after a failed send.

        The input was cleared on submit, so a failed round trip would
        otherwise lose what the user wrote. Anything typed since is left
        untouched: a draft is never clobbered."""
        try:
            chat_input = self.query_one("#chat-input", ChatInput)
        except NoMatches:
            return  # app shutting down; DOM already pruned
        if chat_input.text.strip():
            return
        self._show_in_input(text, images)

    def _show_in_input(
        self,
        text: str,
        images: list[ImageAttachment | ImageRef] | None = None,
    ) -> None:
        """Put a message (text and attachments) back in the input box."""
        chat_input = self.query_one("#chat-input", ChatInput)
        chat_input.restore(text, list(images or ()))
        chat_input.focus()

    # ------------------------------------------------------------------
    # Ask tool (event-driven)

    @work(group="ask", exclusive=True)
    async def _ask_flow(self, ask_id: str, questions: list[AskQuestion]) -> None:
        """Show the questions one at a time in the AskBar; the user answers
        through the normal chat input (Enter submits, Esc skips all). A
        question with choices takes its bare number or any other answer as a
        write-in — the ask tool resolves the number into the choice. The
        collected answers go back as one ``answer_ask`` command — any client
        may answer; first answer wins."""
        self._set_title_state("ask")
        ask_bar = self.query_one("#ask-bar", AskBar)
        chat_input = self.query_one("#chat-input", ChatInput)
        answers: list[str] = []
        try:
            for index, question in enumerate(questions):
                ask_bar.show_question(index + 1, len(questions), question)
                chat_input.picker_active = bool(question.options)
                chat_input.placeholder = ASK_PLACEHOLDER
                chat_input.focus()
                future: asyncio.Future[str | None] = (
                    asyncio.get_running_loop().create_future()
                )
                self._ask_future = future
                answer = await future
                if answer is None:  # esc: skip the remaining questions
                    await self._send_command(AnswerAsk(ask_id=ask_id, answers=None))
                    return
                answers.append(answer)
            await self._send_command(AnswerAsk(ask_id=ask_id, answers=answers))
        finally:
            # A newer ask (or _close_ask) owns the bar now: only the worker
            # that still matches _ask_id may tear it down.
            if self._ask_id == ask_id:
                self._ask_id = None
                self._ask_future = None
                self._hide_ask()

    def on_chat_input_picker_nav(self, event: ChatInput.PickerNav) -> None:
        """Up/down while choices are on screen move the highlight, not the
        caret — the input keeps focus for a write-in."""
        self.query_one("#ask-bar", AskBar).move_selection(event.direction)

    def _on_ask_resolved(self, event: AskResolved) -> None:
        """Another client answered first: close this client's prompt.
        Cancelling the worker unwinds the awaited future into its finally
        block, which hides the ask bar and restores the input."""
        if self._ask_id is not None and self._ask_id == event.ask_id:
            self._close_ask()

    def _close_ask(self) -> None:
        if self._ask_id is None:
            return
        self._ask_id = None
        if self._ask_worker is not None:
            self._ask_worker.cancel()
            self._ask_worker = None
        self._hide_ask()

    def _hide_ask(self) -> None:
        """Take the ask bar down and put the chat input back to normal."""
        try:
            self.query_one("#ask-bar", AskBar).hide()
            chat_input = self.query_one("#chat-input", ChatInput)
        except NoMatches:
            return  # app shutting down; DOM already pruned
        chat_input.picker_active = False
        chat_input.placeholder = INPUT_PLACEHOLDER
        self._set_default_title()

    def _sync_ask(self) -> None:
        """Reconcile the local ask prompt with the session's ``pending_ask``
        state: open it on attach (or when a status update reveals it) and
        close it when the session no longer has one. This keeps
        ``AskResolved`` from being the only way a stale prompt closes."""
        pending = self.view_status.pending_ask
        if pending is None:
            self._close_ask()
            return
        if self._ask_id == pending.ask_id:
            return
        # Set synchronously: the worker's own cleanup keys on it, and a
        # second _sync_ask must see the ask it already started.
        self._ask_id = pending.ask_id
        self._ask_worker = self._ask_flow(pending.ask_id, pending.questions)

    # ------------------------------------------------------------------
    # Slash commands

    def _accept(self) -> None:
        """Accept the pending changes directly, without a confirmation.

        Accepting locks in everything pending, drift included, so there is
        nothing to warn about: the host's notice reports how much of it
        wasn't this agent's work."""
        self._post_command(Accept(), ensure_draft=True)

    @work(group="confirm", exclusive=True)
    async def _reject_with_confirm(self) -> None:
        """Reject, first warning when drift (the user's own edits) would be
        reverted too."""
        if self.session_name is None and not await self._ensure_session(draft=True):
            return
        if not await self._confirm_drift(self._last_diff):
            return
        self._post_command(Reject())

    async def _confirm_drift(self, info) -> bool:
        """Ask before a reject would also throw away drift; True = go on.

        The rows come from the last rendered /diff when there is one, so the
        modal costs no request; only a session whose panel never opened has
        to fetch them."""
        if info is None and self.session_name is not None:
            try:
                info = await self.client.diff(self.session_name)
            except ClientError as exc:
                self._error(f"/reject failed: {exc}")
                return False
        drift = [f for f in (info.files if info else []) if f.kind == "drift"]
        if not drift:
            return True
        return bool(await self.push_screen_wait(ConfirmScreen(
            f"This will also revert {len(drift)} drift file(s) you "
            "changed yourself.",
            confirm_label="Reject all",
        )))

    def _handle_slash_command(self, text: str) -> bool:
        """Run a registered slash command. Returns False (handling nothing)
        when the name is unknown, so the caller can send it as a message."""
        parts = text[1:].split(maxsplit=1)
        cmd = parts[0] if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        entry = COMMANDS.get(cmd)
        if entry is None:
            return False
        entry.handler(self, arg)
        return True

    def _refuse_while_busy(self) -> bool:
        """True (with the host's own wording) while the session is generating.
        Settings are idle-only there — the server rejects them too — so the
        TUI says so instead of opening a picker that cannot be applied. A
        draft chat has no turn, so it is never refused."""
        if self.session_name is not None and self.view_status.state != "idle":
            self._notify(
                "wait for the current turn or compaction to finish first",
                kind="warn",
            )
            return True
        return False

    def _switch_mode(self) -> None:
        """Toggle plan/write mode; shared by /mode and the Tab shortcut."""
        if self._refuse_while_busy():
            return
        new_mode = "plan" if self.view_status.mode == "write" else "write"
        if self.session_name is None:
            self.draft_request.mode = new_mode
            self._refresh_status()
        self._post_command(SetMode(mode=new_mode), ensure_draft=True)

    async def _run_undo_to(self, message_id: str) -> None:
        """Click-to-undo: drop the clicked user message and everything after
        it (file edits reverted), putting that message back in the input."""
        payload = await self._send_command(Rollback(message_id=message_id))
        self._put_back_user_text(payload)

    async def _run_undo(self) -> None:
        if self.session_name is None:
            # A draft chat has no turn to undo: say so instead of matching
            # nothing at all.
            self._notice("nothing to undo")
            return
        self._put_back_user_text(await self._send_command(Rollback()))

    def _put_back_user_text(self, result: CommandResult | None) -> None:
        """Restore an undone message's text and images to the input box."""
        if result is not None and result.user_text:
            self._show_in_input(result.user_text, result.images)

    def on_flow_view_clicked(self, event: FlowView.Clicked) -> None:
        """In-transcript clicks: expand/collapse tool calls and thinking
        blocks, and drive the user message's click-to-undo affordance."""
        entry, item = event.entry, event.entry.item
        if isinstance(item, UserItem):
            target = self._presenter.user_click_target(entry, event.x, event.y)
            if target == "text" and not item.undo_armed:
                self.close_undo_affordances()  # one open at a time
            if item.handle_click(self, target):
                entry.update()
            return
        self.close_undo_affordances()  # any other click closes the affordance
        if item.handle_click(self):
            if isinstance(item, DividerItem) and not item.expanded:
                self._flow_view().hold_entry_in_view(entry)
            entry.update()

    def close_undo_affordances(self) -> None:
        """Close every open ``↩ undo to here`` affordance: clicking
        anywhere other than the affordance's own text dismisses it."""
        for entry in self._flow_model.entries:
            item = entry.item
            if isinstance(item, UserItem) and item.undo_armed:
                item.undo_armed = False
                entry.update()

    def on_click(self, event: events.Click) -> None:
        """A click outside the chat log dismisses an open undo affordance.
        Clicks inside the log are classified by its ``Clicked`` message, so
        the click that lands on the affordance itself still fires it."""
        if not isinstance(event.widget, ChatFlowView):
            self.close_undo_affordances()
        # Clicking anywhere but the menu itself (or the chip that opens it)
        # dismisses the effort menu.
        if not isinstance(event.widget, (EffortMenu, StatusBar)):
            self._close_effort_picker()

    def _start_new_session(self) -> None:
        """Slash /new: detach to a draft chat in this session's folder, whose
        settings come from that folder's defaults (the last active session's),
        not from this (possibly merely loaded) session."""
        workspace = self.view_status.workspace
        if workspace:
            self.workspace = Path(workspace)
        self.draft_request = CreateSessionRequest(
            workspace=str(self.workspace) if self.workspace else None)
        self._workspace_defaults = None
        self._detach()
        self._load_draft_defaults()
        self._notice(
            "started a fresh chat — the previous session keeps running in "
            "the background (/sessions to go back)")

    def _detach(self) -> None:
        """Return to a draft chat: no session attached, empty log."""
        if self._pump_worker is not None:
            self._pump_worker.cancel()
            self._pump_worker = None
        # A pending ask belongs to the session being left; its worker must
        # not stay awaiting a future no client will answer.
        self._close_ask()
        self.session_name = None
        self._is_draft = False
        self._status = None
        self._set_default_title()
        self._flow_model.clear()
        # The reducer outlives the view: reset it too, so a new draft starts
        # from an empty conversation rather than the old session's state.
        self._transcript = Transcript()
        self._entries = {}
        self._hint_entries = []
        self._refresh_bars()
        # A fresh draft starts with no pending-changes panel: the one a
        # session was showing belonged to that session's /diff.
        self._diff_error = None
        self.call_later(self._show_diff_summary, None)

    async def _delete_async(self) -> None:
        name = None if self._is_draft else self.session_name
        self._detach()
        if name is None:
            self._notice("no session to delete")
            return
        with self._reporting("/delete failed: "):
            await self.client.delete_session(name)
        self._notice(
            "deleted: saved session removed — started a fresh session; "
            "your files are untouched"
        )

    async def _open_sessions_async(self) -> None:
        entries = []
        workspace = str(self.workspace) if self.workspace else None
        with self._reporting("/sessions failed: "):
            # One whole listing: the picker is no longer paged, so a window
            # would only hide the tail until the stream's snapshot replaces
            # it. The +/- columns are the host's cached totals; this read
            # never runs git.
            entries = await self.client.sessions(workspace=workspace)
        if not entries:
            return
        # The picker lists a subagent only under the family of the session
        # it was opened from, so a draft chat shows top-level sessions alone.
        current = self.session_name
        screen = ListPicker(
            session_options(entries, workspace, current),
            title="Open session", filterable=True, current=current,
        )

        async def closed(name: str | None) -> None:
            # Picked, cancelled or replaced: either way the modal is gone and
            # its stream must not outlive it.
            self._stop_sessions_tail()
            await self._on_session_selected(name)

        self.push_screen(screen, closed)
        self._sessions_worker = self._tail_sessions(
            screen, workspace, current, entries,
        )

    def _stop_sessions_tail(self) -> None:
        """Cancel the picker's list stream (closing the SSE response)."""
        if self._sessions_worker is not None:
            self._sessions_worker.cancel()
            self._sessions_worker = None

    @work(group="sessions-tail", exclusive=True, exit_on_error=False)
    async def _tail_sessions(
        self, screen: ListPicker, workspace: str | None,
        current: str | None, entries: list[SessionSummary],
    ) -> None:
        """Keep an open /sessions picker in step with the host's pushed list.

        ``GET /v1/events`` sends one snapshot and then the rows that change,
        so a session going running → idle (or a subagent appearing, or one
        being released) lands as it happens instead of at the next poll.
        Every reconnect re-snapshots; ``update_options`` keeps the filter and
        the highlighted row, so a refresh never fights the user."""
        while screen in self.screen_stack:
            try:
                async for item in self.client.watch_sessions():
                    if screen not in self.screen_stack:
                        return
                    entries = merge_session_event(entries, item)
                    screen.update_options(
                        session_options(entries, workspace, current)
                    )
            except ClientError as exc:
                if exc.permanent:  # unknown route/schema: retrying cannot help
                    return
            except httpx.HTTPError:
                pass
            if screen not in self.screen_stack:
                return
            # A stream that ended (host restart) is retried like a dropped one.
            await asyncio.sleep(SESSIONS_RECONNECT_SECONDS)

    async def _on_session_selected(self, name: str | None) -> None:
        if not name:
            return
        if name == self.session_name:
            return
        # No explicit load: the stream endpoint hosts a saved session on
        # demand, and the first frame is its snapshot.
        with self._reporting(f"could not open {name}: "):
            await self._attach(name)

    async def _pick(
        self, names: list[str], *, current: str | None, title: str,
        options: Callable[[list[str], str | None], list] = name_options,
    ) -> str | None:
        """Show a picker screen and wait for the choice (None = dismissed).

        Awaited only from within a worker: push_screen_wait requires an
        active worker context. ``options`` builds the rows, letting a
        picker decorate its names (the /theme swatches)."""
        return await self.push_screen_wait(
            ListPicker(options(names, current), title=title)
        )

    async def _load_config(self, prefix: str) -> bool:
        """Re-read /config into the cache; False when the host refused (the
        old cache, if any, is never used as a fallback)."""
        with self._reporting(prefix):
            config = await self.client.config()
        if config is None:
            return False
        self._config_cache = config
        return True

    @work(group="picker", exclusive=True)
    async def _pick_model(self) -> None:
        if self._refuse_while_busy():
            return
        if not await self._load_config("/model failed: "):
            return
        name = await self._pick(
            [m.name for m in self._config_cache.models],
            current=self.view_status.model_name or None,
            title="Switch model",
        )
        if not name:
            return
        if self.session_name is None:
            self.draft_request.model = name
            self._refresh_status()
        self._post_command(SwitchModel(name=name), ensure_draft=True)
        # The host owns the config file; one PUT for draft and live sessions
        # alike answers with the config it just wrote.
        try:
            updated = await self.client.set_default_profile(name)
        except ClientError as exc:
            self._error(f"could not save default model: {exc}")
        else:
            # A response with no models cannot describe a picker, so the
            # cache we already have stands.
            if updated is not None and updated.models:
                self._config_cache = updated
        self._refresh_status()

    # Natural order for the effort menu; unknown levels sort last.
    _EFFORT_RANK: ClassVar[dict[str, int]] = {
        "minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4,
    }

    def _effort_menu(self) -> list[str]:
        """The rows of the effort menu: "off", the provider's levels (its
        advertised list when known, the standard one otherwise) and "auto"
        (omit the parameter — the provider's own default)."""
        known = self.view_status.effort_options
        levels = known if known is not None else ["low", "medium", "high"]
        levels = sorted(set(levels), key=lambda e: (self._EFFORT_RANK.get(e, 9), e))
        return ["off", *levels, "auto"]

    def _pick_effort(self) -> None:
        """Open the inline effort menu above the footer's effort chip."""
        if self._refuse_while_busy():
            return
        bar = self.query_one("#status-bar", StatusBar)
        self.query_one(EffortMenu).open_menu(
            self._effort_menu(), self.view_status.cot_strength, anchor_x=bar.effort_col,
        )

    def _close_effort_picker(self) -> bool:
        """Hide the menu if it is open; True when it was."""
        menu = self.query_one(EffortMenu)
        was_open = menu.menu_open
        if was_open:
            menu.display = False
            self.query_one("#chat-input", ChatInput).focus()
        return was_open

    def _set_effort(self, effort: str) -> None:
        """Apply a picked effort to the current (or draft) session."""
        if self.session_name is None:
            self.draft_request.cot_strength = effort
            self._refresh_status()
        self._post_command(SetEffort(effort=effort), ensure_draft=True)

    @work(group="picker", exclusive=True)
    async def _pick_sandbox(self) -> None:
        if self._refuse_while_busy():
            return
        if not await self._load_config("/sandbox failed: "):
            return
        status = self.view_status
        choice = await self._pick(
            [s.name for s in self._config_cache.sandboxes],
            current=status.sandbox_name if status.use_sandbox else SANDBOX_NONE,
            title="Sandbox (idle only)" if (self.session_name and not self._is_draft) else "Sandbox for the new session",
            options=lambda names, current: sandbox_options(
                names, current, use_sandbox=status.use_sandbox),
        )
        if not choice:
            return
        if self.session_name is None:
            if choice == SANDBOX_NONE:
                self.draft_request.use_sandbox = False
            else:
                self.draft_request.sandbox, self.draft_request.use_sandbox = choice, None
            self._refresh_status()
        self._post_command(
            SetSandbox(use_sandbox=False) if choice == SANDBOX_NONE
            else SetSandbox(name=choice),
            ensure_draft=True,
        )

    def _handle_filter_command(self, arg: str) -> None:
        sub = arg.split(maxsplit=1)
        action = sub[0] if sub else "list"
        path = sub[1].strip() if len(sub) > 1 else ""
        if action == "add" and path:
            self._post_command(Filter(path=path, add=True), ensure_draft=True)
        elif action == "remove" and path:
            self._post_command(Filter(path=path, add=False), ensure_draft=True)
        elif action == "list":
            filters = self.view_status.filter_list
            if filters:
                self._notice(
                    "filtered out of the sandbox mounts: " + ", ".join(filters)
                )
            else:
                self._notice("no paths filtered out")
        else:
            self._error("usage: /filter add <path> | /filter remove <path> | /filter list")

    # ------------------------------------------------------------------
    # External references (per workspace)

    def _handle_refs_command(self, arg: str) -> None:
        if arg:
            self._error("usage: /refs")
        else:
            self._open_refs()

    @work(group="refs", exit_on_error=False)
    async def _open_refs(self) -> None:
        """Open the manager from the workspace, without creating a session."""
        workspace = self._workspace_path()
        try:
            refs = await self.client.workspace_refs(workspace)
        except ClientError as exc:
            self._error(str(exc))
            return
        self.push_screen(RefsScreen(refs))

    def on_refs_screen_add_ref(self, event: RefsScreen.AddRef) -> None:
        self._ref_update(True, event.path)

    def on_refs_screen_remove_ref(self, event: RefsScreen.RemoveRef) -> None:
        self._ref_update(False, event.path)

    def _sync_refs_screen(self) -> None:
        """Keep an open RefsScreen in step with the session's status."""
        if isinstance(self.screen, RefsScreen):
            self.screen.post_message(
                RefsScreen.RefsChanged(list(self.view_status.refs))
            )

    # ------------------------------------------------------------------
    # Tools / MCP servers

    @work(group="tools-open", exit_on_error=False)
    async def _open_tools(self) -> None:
        """Open the tool manager for the attached (or newly hosted draft) session."""
        if self.session_name is None and not await self._ensure_session(draft=True):
            return
        try:
            info = await self.client.tools(self.session_name)
        except ClientError as exc:
            self._error(f"/tools failed: {exc}")
            return
        self.push_screen(ToolsScreen(info))

    def on_tools_screen_change(self, event: ToolsScreen.Change) -> None:
        self._tools_command(event.command)

    @work(group="tools-command", exit_on_error=False)
    async def _tools_command(self, command: Command) -> None:
        """Send a toggle/add and refresh the modal from the host's answer.

        The command result is the only place availability changes are
        immediate; a broadcast StatusChanged would arrive behind the modal
        with no data about the per-server error."""
        if self.session_name is None:
            return
        screen = self.screen if isinstance(self.screen, ToolsScreen) else None
        if screen is not None:
            screen.show("applying…")
        try:
            await self.client.command(self.session_name, command)
            info = await self.client.tools(self.session_name)
        except ClientError as exc:
            self._error(str(exc))
            if screen is not None:
                screen.show(str(exc), error=True)
            return
        if isinstance(self.screen, ToolsScreen):
            self.screen.update_info(info)
            self.screen.show("")

    @work(group="refs", exit_on_error=False)
    async def _ref_update(self, add: bool, path: str) -> None:
        workspace = self._workspace_path()
        try:
            refs = await self.client.update_workspace_refs(workspace, path, add)
        except ClientError as exc:
            self._error(str(exc))
            return
        if self._status is not None:
            self._status.refs = refs
            self._refresh_bars()
        if isinstance(self.screen, RefsScreen):
            self.screen.post_message(RefsScreen.RefsChanged(refs))

    # ------------------------------------------------------------------
    # Theme (client-side preference)

    @work(group="picker", exclusive=True)
    async def _pick_theme(self) -> None:
        name = await self._pick(
            list(theme.THEMES), current=theme.CURRENT_THEME, title="Color theme",
            options=theme_options,
        )
        if name:
            self._handle_theme_command(name)

    def _handle_theme_command(self, arg: str) -> None:
        """Apply an explicitly named theme, or report the available ones."""
        if arg not in theme.THEMES:
            self._error(f"unknown theme '{arg}'; available: {', '.join(theme.THEMES)}")
            return
        self._apply_theme(arg)
        self._save_preference(default_theme=arg)

    def _save_preference(self, *, default_theme: str) -> None:
        """Write the client-side theme choice to the config file.
        Failures are reported, never fatal."""
        if self.config_path is None:
            return
        try:
            save_preferences(
                self.config_path, default_theme=default_theme,
            )
        except Exception as exc:  # noqa: BLE001 - preference saving is best-effort
            self._notice(f"note: could not save preference: {exc}")

    def _apply_theme(self, name: str) -> None:
        """Switch palette live: CSS variables, input caret, shimmers, dots,
        summaries, status bar — anything that baked palette colors at render
        time must be re-rendered here, or the switched theme drifts from the
        same theme set at startup.

        The transcript recolors in place: ``_presenter.invalidate()`` busts
        the per-item strip caches (every cache key carries the presenter
        epoch), and bumping each entry's revision makes FlowView re-present
        it — on screen now, or lazily when scrolled back into view. This is
        deliberately NOT a rebuild from the last snapshot: a snapshot only
        covers what was persisted at attach, so a rebuild would wipe every
        entry that arrived via live events (the current turn's user message,
        cot, tool and answer blocks). Working in place also means the switch
        needs no idle gate — it is safe mid-turn."""
        theme.set_theme(name)
        self.refresh_css()
        self.query_one("#chat-input", ChatInput).apply_input_theme()
        self._presenter.invalidate()
        self._refresh_status()
        self.query_one("#diff-summary", DiffSummary).recolor()
        self.query_one("#ask-bar", AskBar).recolor()
        # Recolor every live entry in place. Chunked: each update() can kick
        # off present/layout/scroll work, and hundreds of them back-to-back
        # in one handler stack is how the paint/present recursion blew the
        # recursion limit (which is what pinned entries to stale strips).
        entries = [e for e in self._flow_model.entries if e.alive]
        if entries:
            self._recolor_chunk(entries)

    def _recolor_chunk(self, entries: list) -> None:
        """Bump a batch of entries' revisions, then defer the rest."""
        for entry in entries[:16]:
            entry.update()
        rest = entries[16:]
        if rest:
            self.call_after_refresh(self._recolor_chunk, rest)

    # ------------------------------------------------------------------
    # Transcript (the FlowView model)

    def _flow_view(self) -> FlowView:
        return self.query_one("#chat-log", FlowView)

    def _append_item(self, item):
        """Append one transcript item to the FlowModel, registering shimmer
        repaints for the items that have one."""
        entry = self._flow_model.append(item)
        if item.streaming():
            self._start_anim(entry, item)
        return entry

    def _register_item(self, item):
        entry = self._append_item(item)
        self._entries[id(item)] = entry
        return entry

    def _register_items(self, items) -> None:
        """Register a whole rendered history in one FlowModel operation.

        Appending one item at a time makes FlowView rebuild its entry index
        on every insert — O(n²) on a long session. ``extend`` sends a single
        insert-many notification, so loading a large transcript stays O(n)."""
        items = list(items)
        if not items:
            return
        entries = self._flow_model.extend(items)
        for item, entry in zip(items, entries):
            self._entries[id(item)] = entry
            if item.streaming():
                self._start_anim(entry, item)

    def _sync_entries(self, items) -> None:
        """Create entries for new items, repaint the rest (and stop their
        shimmer once they settle); drop the entries of items the reducer
        removed (the waiting strip)."""
        for item in self._transcript.take_removed():
            entry = self._entries.get(id(item))
            if entry is not None:
                self._remove_entry(entry)
        for item in items:
            entry = self._entries.get(id(item))
            if entry is None:
                self._register_item(item)
            else:
                if not item.streaming():
                    self._stop_anim(entry)
                entry.update()

    def _remove_entry(self, entry) -> None:
        self._stop_anim(entry)
        self._presenter.forget(entry)
        self._entries.pop(id(entry.item), None)
        if entry.alive:
            entry.remove()

    def _start_anim(self, entry, item) -> None:
        """Repaint the shimmering entry while on screen (FlowView pauses the
        timer offscreen). Phase comes from the shared clock at render time
        (``transcript.shimmer_now``), so the tick only invalidates."""
        try:
            view = self._flow_view()
        except NoMatches:
            return  # app shutting down / not mounted yet

        def tick(e) -> None:
            if not item.streaming():
                # Completed (or settled by some path that missed its stop):
                # kill the animation here, like the interrupt path does — a
                # leaked tick must never keep a finished cot/tool shimmering.
                self._stop_anim(entry)
                e.update()
                return
            e.update()

        self._anim[entry.id] = view.animate_entry(entry, 0.08, tick)

    def _stop_anim(self, entry) -> None:
        handle = self._anim.pop(entry.id, None)
        if handle is not None:
            handle.stop()

    def _line(self, text: str, kind: str = "info", hint: bool = False) -> None:
        """Append a one-line message to the transcript.

        Used for coaching hints that belong to the turn's scrollback (e.g.
        "press esc again to interrupt"); notices, warnings and errors go to
        the transient notification bar above the input instead.
        Whether the line is in view is FlowView's business: it follows the
        tail only if the user is already at the bottom."""
        self._flow_view()  # raises NoMatches when the app is shutting down
        entry = self._flow_model.append(LineItem(text=text, kind=kind))
        if hint:
            self._hint_entries.append(entry)

    def _notify(self, text: str, kind: str = "info") -> None:
        """Show a transient notification above the input, not in the
        transcript. It disappears on its own; a newer one replaces it."""
        try:
            bar = self.query_one("#notification-bar", NotificationBar)
        except NoMatches:
            return  # app shutting down / not mounted yet
        bar.show(text, kind)

    def _error(self, text: str) -> None:
        self._notify(text, kind="error")

    def _workspace_path(self) -> str:
        """The folder workspace-scoped commands act on: the attached
        session's, or the one the draft would start in."""
        return self.view_status.workspace or str(Path.cwd())

    def _notice(self, text: str) -> None:
        self._notify(text)

    def _clear_hint_lines(self) -> None:
        """Remove transient hint lines (e.g. 'press esc again to interrupt')
        from the transcript. Called when the assistant's message settles, so
        keypress coaching doesn't linger in the scrollback."""
        for entry in self._hint_entries:
            self._remove_entry(entry)
        self._hint_entries = []

    def _complete_round(self, event: RoundComplete) -> None:
        self._clear_hint_lines()
        if (self._transcript.assistant is None
                and self._transcript.thinking is None
                and not event.has_tool_calls):
            self._error("empty response from model")
        # The round is over: the reducer already dropped the waiting strip
        # (it means "waiting on the provider", not "the turn is busy"). The
        # next round's ProcessingStarted puts it back up after the tools.
        self._refresh_status()

    async def _on_history_replaced(self, event: HistoryReplaced) -> None:
        """The conversation was rewritten (undo, retry, compaction): re-render
        from the new snapshot. A data-only rebuild
        is cheap under FlowView, so there is no incremental trim path."""
        # The snapshot also carries the fresh status (e.g. a cleared
        # pending_ask); adopt it so local prompts/bars don't keep showing
        # state the host already moved past.
        self._status = event.snapshot.status
        self._set_vision(event.snapshot.status.supports_vision)
        self._refresh_bars()
        await self._render_history(await self._full_history(event.snapshot))
        self._sync_compacting(event.snapshot.status.state)
        self._sync_ask()
        self._sync_refs_screen()
        self._notice(self._history_text(event))
        self._refresh_status()
        self.call_later(self.refresh_diff_summary)

    async def _full_history(self, snap: Snapshot) -> Snapshot:
        """Expand a windowed snapshot: the TUI renders in one shot, so it
        cannot page the older turns in later."""
        if not snap.page.has_more or self.session_name is None:
            return snap
        try:
            page = await self.client.message_page(self.session_name, window="[:]")
        except ClientError:
            return snap  # keep the newest page rather than no rebuild at all
        return snap.model_copy(update={"page": page})

    async def _render_history(self, snap: Snapshot) -> None:
        """Rebuild the transcript from a snapshot via the pure reducer.

        Tool-call status is rebuilt from the persisted ``ok`` flag on each
        tool result, so a reload shows the same success/failure state. A
        compacted conversation keeps the pre-compaction messages, then a
        divider, then the summary — mirroring what the model sees. The
        snapshot's ``partial_round`` renders the in-flight round, so a
        mid-turn attach needs no event replay."""
        self._flow_model.clear()
        self._hint_entries = []
        self._entries = {}
        self._anim = {}
        self._presenter.reset()
        # The snapshot is the transcript now: any ephemeral strip went with
        # the old model; the reducer re-derives it from the snapshot status.
        self._register_items(self._transcript.load(snap))
        try:
            self._flow_view().scroll_to_bottom(animate=False)
        except NoMatches:
            pass

    # ------------------------------------------------------------------
    # Popups (@ search runs server-side against the session's workspace)

    def on_chat_input_mode_toggle(self, event: ChatInput.ModeToggle) -> None:
        self._switch_mode()

    def on_chat_input_slash_query(self, event: ChatInput.SlashQuery) -> None:
        q = event.query.lower()
        # Table-style rows: commands padded to a shared column, descriptions
        # dimmed — same layout language as the session list.
        width = max(len(name) for name in COMMANDS)
        matches = [
            (
                name,
                f"/{name:<{width}}  [dim]{COMMANDS[name].description}[/]",
            )
            for name in COMMANDS
            if name.startswith(q)
        ]
        # Exact match first (stable sort keeps declaration order otherwise), so
        # typing "/mode" highlights /mode rather than /model.
        matches.sort(key=lambda m: m[0] != q)
        self._show_popup(matches)

    def on_chat_input_at_query(self, event: ChatInput.AtQuery) -> None:
        self._cancel_at_search()
        self._at_search_timer = self.set_timer(0.15, lambda: self._run_at_search(event.query))

    def _cancel_at_search(self) -> None:
        if self._at_search_timer is not None:
            self._at_search_timer.stop()
            self._at_search_timer = None

    @work(exclusive=True, group="at-search")
    async def _run_at_search(self, query: str) -> None:
        chat_input = self.query_one("#chat-input", ChatInput)
        if chat_input.popup_active != "at":
            return  # dismissed (e.g. escape) while the search was pending
        root = self._workspace_path()
        try:
            results = await self.client.search_files(root, query)
        except ClientError:
            results = []
        self._show_popup([(r, r) for r in results])

    def on_chat_input_popup_dismiss(self, event: ChatInput.PopupDismiss) -> None:
        self._cancel_at_search()
        self._hide_popup()

    def on_chat_input_popup_nav(self, event: ChatInput.PopupNav) -> None:
        self.query_one("#suggestion-popup", SuggestionPopup).move_highlight(event.direction)

    def on_chat_input_popup_confirm(self, event: ChatInput.PopupConfirm) -> None:
        popup = self.query_one("#suggestion-popup", SuggestionPopup)
        chat_input = self.query_one("#chat-input", ChatInput)
        was_slash = chat_input.popup_active == "slash"
        self._accept_popup_value(popup.selected_value, was_slash)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Mouse click on a popup option: insert it immediately, keep focus on input."""
        event.stop()
        chat_input = self.query_one("#chat-input", ChatInput)
        was_slash = chat_input.popup_active == "slash"
        self._accept_popup_value(event.option.id, was_slash)

    def _accept_popup_value(self, value: str | None, was_slash: bool) -> None:
        """Complete the confirmed/clicked popup value: slash commands take no
        arguments, so they complete and run in one Enter; @-mentions are
        inserted at the cursor."""
        chat_input = self.query_one("#chat-input", ChatInput)
        chat_input.popup_active = None
        self._hide_popup()
        chat_input.focus()
        if value is None:
            return
        if was_slash:
            command = COMMANDS.get(value)
            if command is not None and command.takes_arg:
                # If the user typed this command (any prefix of it) and hit
                # Enter, run it right away — its empty-arg behavior is the
                # picker/list view, never a destructive default. Only when
                # the highlighted command is NOT what was typed (arrow
                # navigation to a different command) do we just complete the
                # word and let the user type the argument.
                typed = chat_input.text.strip()
                if typed.startswith("/") and f"/{value}".startswith(typed):
                    chat_input.load_text("")
                    self._handle_slash_command(f"/{value}")
                    return
                chat_input.load_text(f"/{value} ")
                return
            chat_input.load_text("")
            self._handle_slash_command(f"/{value}")
        else:
            chat_input.insert_mention(value, root=Path(self._workspace_path()))

    def _show_popup(self, items: list[tuple[str, str]]) -> None:
        popup = self.query_one("#suggestion-popup", SuggestionPopup)
        popup.set_items(items)
        if items:
            popup.add_class("visible")
        else:
            popup.remove_class("visible")

    def _hide_popup(self) -> None:
        self.query_one("#suggestion-popup", SuggestionPopup).remove_class("visible")

    # ------------------------------------------------------------------
    # Steer queue commands

    def action_steer_discard(self) -> None:
        """ctrl+shift+backspace: discard the oldest queued steer message."""
        if not self.view_status.queued:
            return
        self._post_command(DiscardQueued())

    def _flush_queued_now(self) -> None:
        """Enter on an empty input while messages are queued: send now.

        Cancels the running turn; the session starts the queued message
        immediately instead of waiting for the next round boundary."""
        status = self.view_status
        if status.queued and status.state == "running":
            self._post_command(FlushQueued())

    # ------------------------------------------------------------------
    # Copy / quit / interrupt

    def _copy_selection(self) -> bool:
        """Copy the active selection (TextArea or screen); True if copied."""
        focused = self.focused
        if isinstance(focused, TextArea) and focused.selected_text:
            self.copy_to_clipboard(focused.selected_text)
            return True
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_to_clipboard(selected)
            return True
        return False

    async def _quit_verdict(self) -> QuitVerdict | None:
        """Ask the host whether closing now needs the continue-headless
        choice; None when it cannot answer (host gone, timed out, older host
        without the route). Never an error line: the app is leaving anyway."""
        if self.session_name is None:
            return None
        try:
            return await self.client.quit_verdict(self.session_name)
        except (ClientError, httpx.HTTPError):
            return None

    @work(group="quit", exclusive=True)
    async def action_copy_or_quit(self) -> None:
        """ctrl+c: copy the active selection if there is one, quit otherwise.

        The host decides whether quitting needs a choice: it is the only
        side that knows if work is really in flight and whether another
        client is still streaming the session. A turn lives in the host and
        never depends on a client watching it, so quitting is only a
        disconnect: "Continue headless" drops the stream (a later attach
        replays the turn, exactly like a second client), and "Stop and
        quit" sends one interrupt first. (A worker: push_screen_wait
        requires one.)"""
        if self._copy_selection():
            return
        self._disarm_interrupt()
        if self.session_name is not None:
            verdict = await self._quit_verdict()
            # No verdict (host gone, timed out, older host without the
            # route) quits like an idle session: the turn is the host's, so
            # an unanswered question costs nothing but a headless run.
            if verdict is None or not verdict.ask:
                self.exit()
                return
            question = (
                "The agent is waiting for your answer. Continue it in the "
                "background?" if verdict.pending_ask else
                "A request is still running. Continue it in the background?"
            )
            choice = await self.push_screen_wait(ConfirmScreen(
                question,
                confirm_label="Continue headless",
                cancel_label="Stop and quit",
            ))
            if choice is None:
                return  # esc: stay in the app
            if not choice:
                # Stop and quit: interrupt, wait for it to unwind (so the
                # saved session is idle), then leave. Nothing unloads the
                # session — the host owns its lifetime.
                try:
                    await asyncio.wait_for(
                        self._send_command(Cancel()), timeout=CANCEL_TIMEOUT,
                    )
                except (TimeoutError, ClientError):
                    pass
        self.exit()

    def action_copy_selection(self) -> None:
        """ctrl+shift+c: copy the active selection, if any (never quits)."""
        self._copy_selection()

    def action_interrupt(self) -> None:
        # The priority escape binding shadows the menu's own dismiss
        # binding, so close the effort menu here first.
        if self._close_effort_picker():
            return
        # The priority escape binding shadows the modals' own cancel bindings,
        # so cancel the open modal here rather than interrupting the turn.
        if isinstance(self.screen, ModalScreen):
            self.screen.dismiss(None)
            return
        chat_input = self.query_one("#chat-input", ChatInput)
        popup = self.query_one("#suggestion-popup", SuggestionPopup)
        if chat_input.popup_active is not None or popup.has_class("visible"):
            chat_input.popup_active = None
            self._cancel_at_search()
            self._hide_popup()
            return
        if self._ask_future is not None and not self._ask_future.done():
            # Esc while a question is pending: skip the questions, keep the
            # turn running (the ask tool reports the skip to the model).
            self._ask_future.set_result(None)
            return
        diff_summary = self.query_one("#diff-summary", DiffSummary)
        if diff_summary.diff_shown:
            # First esc: minimize the open diff, keeping the file list up and
            # its last-viewed row highlighted for arrow-key navigation.
            diff_summary.minimize_diff()
            return
        if self.focused is diff_summary and diff_summary.has_class("expanded"):
            # Second esc: close the file list too; only the summary remains.
            diff_summary.collapse()
            return
        if (
            self._status is not None
            and self._status.state in ("running", "compacting")
        ):
            if self._interrupt_armed:
                # Second esc within the window: actually stop the turn.
                self._disarm_interrupt()
                self._post_command(Cancel())
            else:
                # First esc only arms the interrupt, so a stray keypress can't
                # kill a turn mid-flight.
                self._interrupt_armed = True
                self._line("press esc again to interrupt", kind="warn", hint=True)
                self._interrupt_timer = self.set_timer(
                    INTERRUPT_ARM_SECONDS, self._disarm_interrupt
                )

    def _disarm_interrupt(self) -> None:
        self._interrupt_armed = False
        if self._interrupt_timer is not None:
            self._interrupt_timer.stop()
            self._interrupt_timer = None

    # ------------------------------------------------------------------
    # /diff

    @work(group="diff-view", exclusive=True)
    async def _show_diff_command(self, arg: str) -> None:
        """Slash /diff: toggle the pending-changes panel — anything showing
        (the per-file list, or an open diff) is hidden, otherwise the panel
        is shown. A draft chat (``/new``) has no session, but tracking lives
        with the workspace, so its pending changes show here too. With an
        argument, /diff <path> shows that one file's unified diff."""
        widget = self.query_one("#diff-summary", DiffSummary)
        if not arg:
            # Toggle: fully shown file list (no diff open) → hide the panel.
            if widget.has_class("visible") and (
                widget.diff_shown or widget.has_class("expanded")
            ):
                await widget.clear()
                return
            await self.refresh_diff_summary(force=True)
            if not widget.has_class("visible"):
                self._notice("no pending changes to diff")
                return
            widget.add_class("expanded")
            return
        # Rebuild the row list first when a previous /diff toggle cleared it,
        # so a typed path can resolve to the row it names rather than to the
        # whole file: the pane always shows the row's patch.
        await self._open_diff(arg, None, reload_rows=True, prefix="/diff")

    async def _load_diff(self, path: str | None = None, author: str | None = None):
        """One DiffInfo from the attached (or newly hosted draft) session."""
        if self.session_name is None and not await self._ensure_session(draft=True):
            return None
        return await self.client.diff(
            self.session_name, path=path, author=author,
        )

    async def _open_diff(
        self, path: str, author: str | None, *,
        reload_rows: bool = False, prefix: str = "diff",
    ) -> None:
        """Fetch and show one row's patch; ``path`` may name a file alone."""
        widget = self.query_one("#diff-summary", DiffSummary)
        if reload_rows:
            await self.refresh_diff_summary(force=True)
        key = widget.resolve_key((path, author))
        try:
            info = await self._load_diff(key[0], key[1])
            text = (info.text or "") if info is not None else ""
        except ClientError as exc:
            widget.hide_diff()
            self._error(f"{prefix} failed: {exc}")
            return
        if not text.strip():
            self._notice(f"no pending changes for {path}")
            return
        widget.show_diff(key, text)

    async def on_diff_summary_scope_changed(
        self, event: DiffSummary.ScopeChanged,
    ) -> None:
        """The chip flipped: save the scope on the session and refetch.

        The host builds the rows in the chosen granularity, so the panel is
        reloaded from the saved choice rather than re-partitioning rows it
        already has. A draft chat has no session to save it on: it goes out
        with the create request instead, and the workspace endpoint builds
        its rows now."""
        if self.session_name is None and not await self._ensure_session(draft=True):
            return
        result = await self._send_command(
            SetViewState(view=ViewState(diff_scope=event.scope)),
        )
        if result is None or result.view is None:
            # The host never took the choice: put the chip back where the
            # session's saved scope says it belongs, or the list and the chip
            # would disagree until the next reattach.
            await self.query_one("#diff-summary", DiffSummary).set_scope(
                self.view_status.view.diff_scope,
            )
            return
        await self.query_one("#diff-summary", DiffSummary).set_scope(
            result.view.diff_scope,
        )
        await self.refresh_diff_summary()

    def _selected_diff_scope(self) -> DiffScope:
        """The scope the panel shows, for a session this app is creating."""
        try:
            return self.query_one("#diff-summary", DiffSummary).scope
        except NoMatches:
            return "all"

    async def on_diff_summary_diff_requested(self, event: DiffSummary.DiffRequested) -> None:
        widget = self.query_one("#diff-summary", DiffSummary)
        if widget.active_diff_key == (event.path, event.author):
            # Same affordance again: close the diff pane only — the file
            # list stays up with the row still highlighted (same state as
            # esc-minimize), so keyboard navigation keeps its context.
            widget.minimize_diff()
            return
        await self._open_diff(event.path, event.author)

    # ------------------------------------------------------------------
