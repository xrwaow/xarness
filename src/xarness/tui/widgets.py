"""Widgets for the xarness chat TUI.

Widgets are dumb views: they render what the app feeds them from stream
events and hold no conversation state of their own (the transcript items are
rebuilt from the session's snapshot; the authoritative copy lives in
``Session.conversation``).
"""

from __future__ import annotations

import asyncio
import re
from typing import ClassVar, cast

from rich.console import RenderableType
from rich.style import Style
from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.highlight import highlight
from textual.layout import Layout
from textual.message import Message
from textual.widget import Widget
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option
from textual.widgets.text_area import Location, Selection, TextAreaTheme

from .. import images, theme
from ..images import ImageAttachment, ImageError, ImageRef, token_text
from ..protocol import AskQuestion, DiffInfo, DiffScope
from ..theme import blend_hex
from ..util import format_tokens as _fmt_tokens


def _content_to_rich_text(content: Content) -> Text:
    """Convert a highlighted Content into rich Text with concrete colors.

    Content span styles are Textual markup ("$c-accent", "80%" alpha,
    "ansi_red", …) that only resolve when Textual renders the Content
    through the app's CSS variables. The flow transcript renders through
    rich instead, where they would fall back to black — so resolve them
    against the palette here: variables to hex, a trailing percentage to a
    blend toward the background, ansi_* names to rich color names."""
    p = theme.PALETTE

    def resolve(style: str) -> str:
        out: list[str] = []
        last_color: str | None = None
        for token in style.split():
            if token.endswith("%") and last_color is not None:
                out[-1] = blend_hex(last_color, p["bg"], float(token[:-1]) / 100)
                continue
            if token.startswith("$c-"):
                last_color = p.get(token[3:], p["text"])
                out.append(last_color)
            elif token == "$text":
                last_color = p["text"]
                out.append(last_color)
            elif token.startswith("ansi_"):
                out.append(token[5:])
            else:
                out.append(token)
        return " ".join(out)

    text = Text(content.plain)
    for span in content.spans:
        try:
            text.stylize(Style.parse(resolve(span.style)), span.start, span.end)
        except Exception:  # noqa: BLE001,S110 - an unresolvable style is skipped per-span
            pass
    return text


def highlight_code(code: str, path: str | None = None, language: str = "") -> Text:
    """Highlight a code block the same way assistant-message fences do.

    Tool-call bodies (read_file/write_file) must match the LLM message
    fences exactly, including the ANSI-mode branch: on terminals without
    truecolor, the palette-driven CodeHighlightTheme quantizes its hex
    colors down to the 16-color ANSI palette and tokens collapse to
    black-on-dark. Reading the flags off the active app keeps the two
    paths in lockstep. Returns resolved rich Text (not Content) because
    the flow transcript renders through rich, where Content's $c-*
    variable styles never resolve.
    """
    from textual.app import active_app
    from textual.highlight import ANSIDarkHighlightTheme, ANSILightHighlightTheme

    app = active_app.get()
    if app.native_ansi_color:
        code_theme = (
            ANSIDarkHighlightTheme if app.current_theme.dark
            else ANSILightHighlightTheme
        )
    else:
        code_theme = theme.CodeHighlightTheme
    content = highlight(
        code, language=language or None, path=path, theme=code_theme,
    )
    return _content_to_rich_text(content)


class SuggestionPopup(OptionList):
    """Floating suggestion list for slash commands and @-file mentions. It
    is an overlay (see InputStack), so showing it never moves the chat."""

    can_focus = False

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self.clear_options()
        for value, label in items:
            self.add_option(Option(label, id=value))
        if items:
            self.highlighted = 0

    def overlay_height(self) -> int:
        """Rows the list overlays (zero while closed), capped by the style."""
        if not self.display or not self.option_count:
            return 0
        size, viewport = self.parent.size, self.screen.size
        height = self.get_content_height(
            size, viewport, size.width or viewport.width)
        cap = self.styles.max_height
        return min(height, int(cap.resolve(size, viewport))) if cap else height

    @property
    def selected_value(self) -> str | None:
        if self.highlighted is None:
            return None
        option = self.get_option_at_index(self.highlighted)
        return option.id if option else None

    def move_highlight(self, delta: int) -> None:
        if self.option_count == 0:
            return
        current = self.highlighted or 0
        self.highlighted = (current + delta) % self.option_count


NOTIFICATION_SECONDS = 5.0

# One glyph per notice kind, shared by the notification bar and the
# transcript's one-line entries so both mark the same kind the same way.
NOTICE_GLYPHS = {"error": "✗ ", "warn": "! ", "success": "✓ "}


class NotificationBar(Static):
    """Transient notice above the input; colors follow the old line kinds."""

    def __init__(self, **kwargs) -> None:
        super().__init__(markup=False, **kwargs)
        self._timer = None

    def show(self, text: str, kind: str = "info") -> None:
        if not self.is_mounted:
            return
        self.update(f"{NOTICE_GLYPHS.get(kind, '')}{text}")
        self.classes = {"visible", f"kind-{kind}"}
        if self._timer is not None:
            self._timer.stop()
        self._timer = self.set_timer(NOTIFICATION_SECONDS, self.dismiss)

    def dismiss(self) -> None:
        self.classes = set()
        self.update("")
        self._timer = None


class InputStack(Container):
    """The bars above the chat input: summary, ask bar, suggestions, queue.

    All stay in flow except the suggestion popup: it is an overlay, so
    ``pre_layout`` lifts it to grow upward from the input row instead of
    pushing the transcript up. ``popup_rows`` is its height for the summary
    bar above it."""

    popup_rows = 0  # rows the suggestion list overlays; set each layout pass

    def pre_layout(self, layout: Layout) -> None:
        if not self.is_mounted:
            return
        popup = self.query_one("#suggestion-popup", SuggestionPopup)
        rows = popup.overlay_height()
        popup.styles.offset = (0, -rows)  # bottom on the input row
        if rows != self.popup_rows:
            self.popup_rows = rows
            # Re-place the summary bar in this pass, not a frame later.
            self.query_one("#diff-summary", DiffSummary)._clear_arrangement_cache()


class SteerQueueBar(Vertical):
    """Queued steer messages, pinned above the chat input.

    While a turn is busy, submitted messages wait here instead of landing
    in the chat log; each becomes a UserMessage in the log only when it is
    actually sent (at a round boundary or turn end), so the transcript
    reads in send order. Colors come from CSS, so /theme switches apply."""

    def compose(self):
        # The list scrolls; the shortcut hint stays pinned below it.
        yield Vertical(id="steer-items")
        yield Static(
            "↵ enter to send now   ctrl+shift+backspace to discard",
            classes="steer-hint",
            markup=False,
        )

    def update_items(self, texts: list[str]) -> None:
        items = self.query_one("#steer-items", Vertical)
        for old in items.query(".steer-item"):
            old.remove()
        for text in texts:
            items.mount(Static(f"› {text}", classes="steer-item", markup=False))
        self.set_class(bool(texts), "visible")



_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT_RE = re.compile(r"^diff --git ", re.MULTILINE)


_SHOWING_LINES_RE = re.compile(
    r"^\[showing lines \d+-\d+ of \d+(?:;[^\]]*)?\]", re.MULTILINE
)


def _render_read_file(path: str, output: str) -> RenderableType:
    """read_file result as a syntax-highlighted code block (the path lives
    in the summary row). The bracketed ``[showing lines …]`` truncation
    notes are lifted out so they don't get lexed as code; large-file
    outlines stay plain prose."""
    if "# File outline for" in output:
        return Text(output.rstrip("\n"))
    notes = _SHOWING_LINES_RE.findall(output)
    if notes:
        output = _SHOWING_LINES_RE.sub("", output).strip("\n")
        body = highlight_code(output, path=path)
        body.append("\n" + "\n".join(notes), style=theme.PALETTE["muted"])
        return body
    return highlight_code(output, path=path)


def _split_tool_diff(text: str) -> tuple[str, str] | None:
    """Split tool output into ``(prose, unified diff)`` at its first
    ``diff --git`` line; ``None`` when the output isn't a diff."""
    match = _DIFF_GIT_RE.search(text)
    if match is None:
        return None
    return text[: match.start()], text[match.start() :]


def _render_diff(text: str, show_headers: bool = True) -> Text:
    """Unified diff as GitHub-style rich text.

    Each file collapses to one `── path` header with new/deleted/renamed
    badges (the index/mode/---/+++ prologue is parsed and dropped, binary
    changes become a short notice); +/- lines get a full-line background
    tint from the theme's diff colors, with old/new line numbers in a
    muted gutter. ``show_headers=False`` drops the per-file header line —
    used for edit_file, whose path is already in the summary row. Plain
    stateful parse — no external diff library."""
    p = theme.PALETTE
    out = Text()
    header_path: str | None = None
    header_badges: list[str] = []
    header_renamed = False

    def flush_header() -> None:
        nonlocal header_path, header_renamed
        if header_path is None:
            return
        if show_headers:
            if out:
                out.append("\n")  # blank separator between files
            out.append("── ", style=p["border"])
            out.append(header_path, style=f"bold {p['text']}")
            if "new" in header_badges:
                out.append("  new", style=f"italic {p['accent']}")
            if "deleted" in header_badges:
                out.append("  deleted", style=f"italic {p['error']}")
            if header_renamed:
                out.append("  renamed", style=f"italic {p['accent2']}")
            out.append("\n")
        header_path = None
        header_badges.clear()
        header_renamed = False

    def row(old: str, new: str, marker: str, body: str, fg: str, bg: str | None) -> None:
        tint = f" on {bg}" if bg else ""
        out.append(f"{old:>4} ", style=p["diff_meta"] + tint)
        out.append(f"{new:>4} ", style=p["diff_meta"] + tint)
        out.append(f"{marker} ", style=fg + tint)
        out.append(body, style=fg + tint)
        out.append("\n", style=tint)

    old_no = new_no = 0
    in_header = False
    for line in text.splitlines():
        if line.startswith("diff --git"):
            flush_header()
            header_path = line.split(" b/", 1)[1] if " b/" in line else line[11:].strip()
            in_header = True
            continue
        if in_header and line.startswith(("@@", "Binary")):
            in_header = False  # prologue ended
        elif in_header:
            if line.startswith("new file mode"):
                header_badges.append("new")
            elif line.startswith("deleted file mode"):
                header_badges.append("deleted")
            elif line.startswith("rename "):
                header_renamed = True
            # index/mode/similarity/---/+++ lines: parsed above, not shown
            continue

        if line.startswith("@@"):
            flush_header()
            m = _HUNK_RE.match(line)
            if m:
                old_no, new_no = int(m.group(1)), int(m.group(3))
            out.append(line, style=p["diff_hunk"])
            out.append("\n")
        elif line.startswith("Binary"):
            flush_header()
            out.append("binary file differs", style=f"italic {p['diff_meta']}")
            out.append("\n")
        elif line.startswith("+"):
            row("", str(new_no), "+", line[1:], p["diff_add"], p["diff_add_bg"])
            new_no += 1
        elif line.startswith("-"):
            row(str(old_no), "", "-", line[1:], p["diff_del"], p["diff_del_bg"])
            old_no += 1
        elif line.startswith("\\"):
            out.append("      ⋯ no newline at end of file\n", style=f"italic {p['diff_meta']}")
        elif line.startswith("…"):
            # A truncation notice (a long list of added files), not a hunk.
            flush_header()
            out.append(line + "\n", style=f"italic {p['diff_meta']}")
        else:
            flush_header()
            row(str(old_no), str(new_no), " ", line[1:] if line else "", p["text"], None)
            old_no += 1
            new_no += 1
    flush_header()
    return out


class GeneratingSpinner(Static):
    """Braille spinner at the right of the input row, on the input's own
    background and level with its text line: one frame per tick while the
    agent runs, and an empty cell when the turn is over, so the input never
    moves. The frames are East Asian *narrow* — one cell in every terminal."""

    FRAMES = "⣾⣽⣻⢿⡿⣟⣯⣷"
    INTERVAL = 0.08  # seconds per frame

    def __init__(self, **kwargs) -> None:
        super().__init__(markup=False, **kwargs)
        self._frame = 0

    def on_mount(self) -> None:
        self.set_interval(self.INTERVAL, self._tick)
        self._paint()

    def color(self) -> str:
        """The hex the spinner is drawn in: the input's surface when idle."""
        return theme.PALETTE["text" if self.has_class("generating") else "surface"]

    def set_generating(self, generating: bool) -> None:
        """Start or stop the spinner."""
        self.set_class(generating, "generating")
        self._paint()

    def _paint(self) -> None:
        """Draw the current frame while generating; nothing otherwise.

        An empty cell (rather than a surface-colored glyph) is what makes
        "off" mean off: no glyph can leak through a mismatched cell or
        selection background."""
        if self.has_class("generating"):
            self.update(Text(self.FRAMES[self._frame], style=self.color()))
        else:
            self.update("")

    def _tick(self) -> None:
        if self.is_mounted and self.has_class("generating"):
            self._frame = (self._frame + 1) % len(self.FRAMES)
            self._paint()


class AskBar(Static):
    """The ask tool's current question, shown above the input while pending.

    Hidden until a question is active. A question with choices is a picker:
    up/down move the highlight and enter takes it, while the chat input stays
    focused so typing is the write-in (enter with text sends that instead).
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._question: AskQuestion | None = None
        self._header = ""
        self._selected = 0

    def show_question(self, position: int, total: int, question: AskQuestion) -> None:
        """Show one question, its numbered choices, and how to answer."""
        self._question = question
        self._header = f"Question {position}/{total}: "
        self._selected = 0
        self._paint()
        self.add_class("visible")

    def move_selection(self, direction: int) -> None:
        """Move the highlight by ±1, wrapping — the arrows never dead-end."""
        if len(self._options) > 1:
            self._selected = (self._selected + direction) % len(self._options)
            self._paint()

    def selected(self) -> str | None:
        """The highlighted choice, or None for free text: Enter's answer."""
        return self._options[self._selected] if self._options else None

    @property
    def _options(self) -> list[str]:
        return self._question.options if self._question else []

    def _paint(self) -> None:
        question = self._question
        if question is None:
            return
        muted, accent = theme.PALETTE.get("muted", ""), theme.PALETTE.get("accent", "")
        text = Text(self._header + question.question.strip())
        for number, option in enumerate(question.options, 1):
            chosen = number - 1 == self._selected
            text.append(f"\n  {'❯' if chosen else ' '} {number}) {option}",
                        style=f"bold {accent}" if chosen else muted)
        if question.options:
            text.append("\n  · ↑/↓ choose · enter picks · or type your own answer",
                        style=muted)
        self.update(text)

    def hide(self) -> None:
        """Hide the question and forget it, so ``selected`` can never answer
        from a dismissed prompt."""
        self._question = None
        self._selected = 0
        self.remove_class("visible")

    def recolor(self) -> None:
        """Repaint the palette colors baked into the current question."""
        self._paint()


def crop_path(path: str, max_len: int = 16) -> str:
    """Shorten a path from the left on ``/`` boundaries to fit ``max_len``.

    Whole components are dropped until the remainder fits, keeping complete
    directory names (never a partial one). Returns ``""`` when even the
    innermost directory name does not fit."""
    if max_len <= 0:
        return ""
    if len(path) <= max_len:
        return path
    parts = [part for part in path.rstrip("/").split("/") if part]
    if not parts:
        return path if len(path) <= max_len else ""
    while len(parts) > 1 and len(".../" + "/".join(parts)) > max_len:
        parts.pop(0)
    if len(parts) > 1:
        return ".../" + "/".join(parts)
    leaf = parts[0]
    if len(".../" + leaf) <= max_len:
        return ".../" + leaf
    return leaf if len(leaf) <= max_len else ""


class StatusBar(Static):
    """Persistent footer; the model, effort, mode and sandbox chips are clickable."""

    effort_col = 0
    mode_col = 0
    sandbox_col = 0

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._last_args: dict | None = None

    def update_status(
        self,
        *,
        model_label: str,
        mode: str,
        sandbox_name: str | None = None,
        use_sandbox: bool = True,
        total_in: int,
        total_out: int,
        context_used: int,
        context_limit: int,
        workspace: str | None = None,
    ) -> None:
        self._last_args = {
            "model_label": model_label,
            "mode": mode,
            "sandbox_name": sandbox_name,
            "use_sandbox": use_sandbox,
            "total_in": total_in,
            "total_out": total_out,
            "context_used": context_used,
            "context_limit": context_limit,
            "workspace": workspace,
        }
        self._render_status()

    def on_resize(self, _event: events.Resize) -> None:
        if self._last_args is not None:
            self._render_status()

    def _render_status(self) -> None:
        assert self._last_args is not None
        args = self._last_args
        model_label: str = args["model_label"]
        mode: str = args["mode"]
        sandbox_name: str | None = args["sandbox_name"]
        use_sandbox: bool = args["use_sandbox"]
        total_in: int = args["total_in"]
        total_out: int = args["total_out"]
        context_used: int = args["context_used"]
        context_limit: int = args["context_limit"]
        workspace: str | None = args["workspace"]

        palette = theme.PALETTE
        line = Text()

        def segment(text: str, color: str, target: str) -> None:
            """Append ``text``; ``target`` marks the clickable area."""
            line.append(text, style=Style(
                color=color, meta={"xclick": target},
            ))

        # model_label is "<id>:<effort>" (no effort → no colon part).
        short, _, effort = model_label.partition(":")
        segment(short or "—", palette["highlight"], "model" if short else "")
        self.effort_col = line.cell_len
        if effort:
            segment(f":{effort}", palette["muted"], "effort")

        line.append(" ", style=palette["border"])
        self.mode_col = line.cell_len
        dot_color = palette["accent2"] if mode == "write" else palette["status"]
        segment("• ", dot_color, "mode")
        segment(mode, palette["text"] if mode == "write" else palette["status"], "mode")

        line.append(" · ", style=palette["border"])
        self.sandbox_col = line.cell_len
        if not use_sandbox:
            segment("sandbox none", palette["warning"], "sandbox")
        else:
            segment("sandbox ", palette["muted"], "sandbox")
            segment(sandbox_name or "default", palette["text"], "sandbox")

        line.append("  │  ", style=palette["border"])
        line.append("ctx ", style=palette["muted"])
        line.append(f"{_fmt_tokens(context_used)}/{_fmt_tokens(context_limit)}", style=palette["text"])
        line.append(" · ", style=palette["border"])
        line.append("↑", style=palette["muted"])
        line.append(_fmt_tokens(total_in), style=palette["text"])
        line.append(" ↓", style=palette["muted"])
        line.append(_fmt_tokens(total_out), style=palette["text"])
        if workspace:
            sep = "  │  "
            avail = self.size.width or (self.screen.size.width if self.is_mounted else 0)
            max_ws = min(20, avail - line.cell_len - len(sep)) if avail else 20
            shown = crop_path(workspace, max_ws)
            if shown:
                line.append(sep, style=palette["border"])
                line.append(shown, style=palette["muted"])
        self.update(line)

    def on_click(self, event: events.Click) -> None:
        target = (getattr(event.style, "meta", None) or {}).get("xclick")
        if target == "model":
            self.app._pick_model()
        elif target == "effort":
            self.app._pick_effort()
        elif target == "mode":
            self.app._switch_mode()
        elif target == "sandbox":
            self.app._pick_sandbox()


class EffortMenu(Vertical):
    """The reasoning-effort menu: a small overlay row-list anchored right
    above the status bar's effort chip — a menu, not the full-screen picker.
    One persistent instance, shown/hidden per open (mouse or ↑↓ + enter)."""

    can_focus = True

    def __init__(self) -> None:
        super().__init__(id="effort-menu")
        self.display = False

    @property
    def menu_open(self) -> bool:
        return self.display

    def open_menu(self, efforts: list[str], current: str, anchor_x: int) -> None:
        """(Re)build the rows and show the menu above the chip."""
        for row in self.children:
            row.remove()
        for effort in efforts:
            row = Static(
                ("✓ " if effort == current else "  ") + effort,
                classes="selected" if effort == current else "", markup=False,
            )
            row.effort = effort
            self.mount(row)
        # Explicit geometry (one row per effort, width fits the longest row,
        # so nothing ever scrolls or clips): right above the status bar, at
        # the chip's column (clamped on screen for long model ids).
        width = max(map(len, efforts), default=4) + 4
        self.styles.width, self.styles.height = width, len(efforts)
        bar = self.app.query_one("#status-bar", StatusBar)
        self.styles.offset = (
            max(0, min(anchor_x, self.app.screen.size.width - width)),
            max(0, bar.region.y - len(efforts)),
        )
        self.display = True
        self.focus()

    def _selected(self) -> Static:
        rows = list(self.children)
        return next((r for r in rows if r.has_class("selected")), rows[0])

    def _on_key(self, event: events.Key) -> None:
        """↑↓ move, enter selects (the chat input's priority "enter" binding
        would otherwise swallow keys even with the menu focused)."""
        if event.key not in ("up", "down", "enter") or not self.children:
            return
        event.stop()
        if event.key == "enter":
            self._choose(self._selected().effort)
            return
        rows = list(self.children)
        step = -1 if event.key == "up" else 1
        index = min(max(rows.index(self._selected()) + step, 0), len(rows) - 1)
        for row in rows:
            row.set_class(row is rows[index], "selected")

    def on_click(self, event: events.Click) -> None:
        if effort := getattr(event.widget, "effort", None):
            self._choose(effort)

    def _choose(self, effort: str) -> None:
        # Hide + refocus the input first, then apply the pick.
        self.app._close_effort_picker()
        self.app._set_effort(effort)

    def on_blur(self) -> None:
        # Focus went elsewhere (a click outside, tab): the menu follows.
        self.display = False


# ---------------------------------------------------------------------------
# chat input

_SLASH_RE = re.compile(r"^/(\w*)$")
_AT_RE = re.compile(r"(?:^|\s)@(\S*)$")


class ChatInput(TextArea):
    """Persistent multi-line input bar: Enter submits, Shift+Enter newlines."""

    class ChatSubmitted(Message):
        def __init__(self, text: str, images: list[ImageAttachment] | None = None) -> None:
            self.text = text
            # Attached images in the order their tokens appear in the text.
            self.images = images or []
            super().__init__()

    class SlashQuery(Message):
        def __init__(self, query: str) -> None:
            self.query = query
            super().__init__()

    class AtQuery(Message):
        def __init__(self, query: str) -> None:
            self.query = query
            super().__init__()

    class PopupNav(Message):
        def __init__(self, direction: int) -> None:
            self.direction = direction
            super().__init__()

    class PopupConfirm(Message):
        pass

    class PopupDismiss(Message):
        pass

    class ModeToggle(Message):
        """Tab pressed with no popup active — toggle plan/write mode."""

    class PickerNav(Message):
        """Up/down while choices are on screen: move the highlight, not the
        caret."""

        def __init__(self, direction: int) -> None:
            self.direction = direction
            super().__init__()

    class ImageRefused(Message):
        """The active model does not accept image input."""

        def __init__(self, name: str) -> None:
            self.name = name
            super().__init__()

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("enter", "submit", "Send", priority=True),
        Binding("shift+enter", "newline", "Newline", priority=True, show=False),
        Binding("alt+enter", "newline", "Newline", priority=True, show=False),
        # priority beats Widget's inherited tab→focus_next; _on_key still
        # claims tab first while a popup is open (popup confirm).
        Binding("tab", "toggle_mode", "Mode", priority=True, show=False),
    ]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.popup_active: str | None = None
        # The ask tool's choices are live: up/down drive its highlight while
        # the box is empty (typing is the write-in).
        self.picker_active = False
        self.supports_vision = True
        # Attached images, kept in token order (the editor's image segments).
        # Synced against the document on every edit: deleting a token drops
        # its attachment.
        self.attachments: list[ImageAttachment] = []

    def on_mount(self) -> None:
        self.apply_input_theme()
        self._refresh_token_highlights()

    def _refresh_token_highlights(self) -> None:
        """Paint image tokens with the ``image-token`` style.

        TextArea draws per-range highlights from its internal map (normally
        fed by tree-sitter); with no language set we own that map. Ranges
        are byte offsets into the line (the renderer maps them back to
        codepoints), which matters because 🖼 is multi-byte. Tokens never
        span lines, so per-line scanning is enough.

        A token inside the selection gets ``image-token-selected`` instead:
        highlights are painted over the selection, so the chip must change
        color itself to show that it is selected."""
        selection = self.selection
        selecting = selection.start != selection.end
        top, bottom = sorted(selection)
        self._highlights.clear()
        for row in range(self.document.line_count):
            line = self.document.get_line(row)
            if selecting and top[0] <= row <= bottom[0]:
                # This row's selection span in codepoint columns, the same
                # conversion the renderer applies before painting highlights.
                sel_start = top[1] if row == top[0] else 0
                sel_end = bottom[1] if row == bottom[0] else len(line)
            else:
                sel_start = sel_end = -1
            for match in images.IMAGE_TOKEN_RE.finditer(line):
                selected = sel_start <= match.start() and match.end() <= sel_end
                self._highlights[row].append(
                    (
                        len(line[: match.start()].encode("utf-8")),
                        len(line[: match.end()].encode("utf-8")),
                        "image-token-selected" if selected else "image-token",
                    )
                )

    def apply_input_theme(self) -> None:
        """(Re)build the TextArea theme from the current palette.

        Called on mount and again when /theme switches palettes live; the
        cursor and selection colors come from the theme config.
        """
        base = TextAreaTheme.get_builtin_theme("css")
        no_line_highlight = TextAreaTheme(
            name="xarness-input",
            base_style=base.base_style,
            gutter_style=base.gutter_style,
            cursor_style=Style(bgcolor=theme.PALETTE["cursor"], color=theme.PALETTE["bg"]),
            cursor_line_style=Style(),
            cursor_line_gutter_style=base.cursor_line_gutter_style,
            bracket_matching_style=base.bracket_matching_style,
            selection_style=Style(bgcolor=theme.PALETTE["highlight"], color=theme.PALETTE["bg"]),
            syntax_styles={
                **base.syntax_styles,
                # Image attachment tokens ([🖼 name W×H]) get a dimmed chip
                # look, matching the image-token style the transcript paints
                # (see Presenter._user in transcript.py).
                "image-token": Style(bgcolor=theme.PALETTE["border"], color=theme.PALETTE["muted"]),
                # Same chip over a selection: Textual paints highlights after
                # the selection style, so the chip would hide that its text is
                # selected — swap to the selection's background instead.
                "image-token-selected": Style(
                    bgcolor=theme.PALETTE["highlight"], color=theme.PALETTE["muted"],
                ),
            },
        )
        self.register_theme(no_line_highlight)
        # Assigning the same name wouldn't re-run the theme watcher, so bounce
        # through the builtin to force the new colors to be applied.
        self.theme = "css"
        self.theme = "xarness-input"

    def _watch_selection(
        self, previous_selection: Selection, selection: Selection,
    ) -> None:
        super()._watch_selection(previous_selection, selection)
        # Highlights sit on top of the selection, so they must be re-picked
        # whenever the selection moves across a token.
        self._refresh_token_highlights()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self._check_triggers()
        self._sync_attachments()
        self._refresh_token_highlights()

    def _check_triggers(self) -> None:
        text = self.text
        slash_match = _SLASH_RE.match(text) if "\n" not in text else None
        if slash_match:
            self.popup_active = "slash"
            self.post_message(self.SlashQuery(slash_match.group(1)))
            return

        row, col = self.cursor_location
        line = self.document.get_line(row)
        prefix = line[:col]
        at_match = _AT_RE.search(prefix)
        if at_match:
            self.popup_active = "at"
            self.post_message(self.AtQuery(at_match.group(1)))
            return

        if self.popup_active is not None:
            self.popup_active = None
            self.post_message(self.PopupDismiss())

    def _on_key(self, event: events.Key) -> None:
        if self.picker_active and not self.text.strip() and event.key in ("up", "down"):
            event.prevent_default()
            event.stop()
            self.post_message(self.PickerNav(-1 if event.key == "up" else 1))
            return
        if self.popup_active is not None and event.key in ("up", "down", "enter", "tab", "escape"):
            event.prevent_default()
            event.stop()
            if event.key == "up":
                self.post_message(self.PopupNav(-1))
            elif event.key == "down":
                self.post_message(self.PopupNav(1))
            elif event.key in ("enter", "tab"):
                self.post_message(self.PopupConfirm())
            elif event.key == "escape":
                self.popup_active = None
                self.post_message(self.PopupDismiss())
            return
        # NOTE: no super()._on_key() here — Textual already dispatches
        # TextArea._on_key via the MRO; calling it manually creates an
        # un-awaited coroutine (RuntimeWarning) with no extra effect.

    def action_newline(self) -> None:
        self.insert("\n")

    def action_toggle_mode(self) -> None:
        self.post_message(self.ModeToggle())

    def _on_paste(self, event: events.Paste) -> None:
        """A pasted path or ``file://`` URI naming an image attaches it.

        Terminals (kitty, iTerm2, ...) paste a clipboard image as a file
        URI or path; the image becomes a ``[🖼 name W×H]`` token in the text
        (deletable as one unit). Raw image bytes cannot cross a plain
        terminal, so there is nothing to intercept when the paste event
        never fires.
        """
        if "\n" in event.text:
            return
        if not event.text.strip():
            self.action_paste()
            event.stop()
            return
        path = images.parse_image_path(event.text)
        if path is None or not images.is_image_path(path) or not path.is_file():
            return
        try:
            attachment = images.load_image(path)
        except ImageError:
            return  # not a decodable image: paste the text as-is
        event.prevent_default()
        event.stop()
        self.insert_image(attachment)

    def action_paste(self) -> None:
        """Ctrl+V: image → attach, text → insert, from the system clipboard.

        Image bytes and OSC 52 both die at the terminal, so Textual's own
        paste is the last resort only."""
        image = images.clipboard_image()
        if image:
            self.insert_image(image)
            return
        text = images.clipboard_text()
        if text:
            self.insert(text)
        else:
            super().action_paste()

    def insert_image(self, attachment: ImageAttachment) -> bool:
        """Attach an image; false (with a notice) when vision is unsupported."""
        if not self.supports_vision:
            self.post_message(self.ImageRefused(attachment.name))
            return False
        if attachment not in self.attachments:
            self.attachments.append(attachment)
        self.insert(token_text(attachment))
        return True

    def restore(self, text: str, images: list[ImageRef] | None = None) -> None:
        """Put an undone or unsent message (text and attachments) back in
        the input. Attachments may be plain refs: their bytes are already on
        the host."""
        self.load_text(text)
        self.attachments = list(images or [])
        self._refresh_token_highlights()

    def _sync_attachments(self) -> None:
        """Drop attachments whose token is no longer in the document."""
        text = self.text
        self.attachments = [
            attachment for attachment in self.attachments
            if token_text(attachment) in text
        ]

    def _ordered_attachments(self) -> list[ImageAttachment]:
        """Attachments in the order their tokens appear in the text."""
        by_token: dict[str, ImageAttachment] = {}
        for attachment in self.attachments:
            by_token.setdefault(token_text(attachment), attachment)
        return [
            by_token[token] for token in images.IMAGE_TOKEN_RE.findall(self.text)
            if token in by_token
        ]

    # -- atomic image tokens -------------------------------------------

    def _token_span(self, direction: int) -> tuple[int, int] | None:
        """The image token a one-step move in ``direction`` crosses, as its
        character span, else None.

        A token behaves as one character: stepping left from anywhere at or
        inside its right side lands on its start; stepping right from
        anywhere at or inside its left side lands past its end."""
        offset = self.document.get_index_from_location(self.cursor_location)
        for match in images.IMAGE_TOKEN_RE.finditer(self.text):
            start, end = match.span()
            if (start < offset <= end if direction < 0 else start <= offset < end):
                return start, end
        return None

    def _token_edge(self, direction: int) -> Location | None:
        """Where the cursor should land when a step crosses an image token."""
        span = self._token_span(direction)
        if span is None:
            return None
        return self.document.get_location_from_index(span[0 if direction < 0 else 1])

    def action_cursor_left(self, select: bool = False) -> None:
        if not self._has_cursor:
            self.scroll_left()
            return
        target = (
            self.get_cursor_left_location()
            if select or self.selection.is_empty
            else min(*self.selection)
        )
        self.move_cursor(self._token_edge(-1) or target, select=select)

    def action_cursor_right(self, select: bool = False) -> None:
        if not self._has_cursor:
            self.scroll_right()
            return
        if self.suggestion:
            self.insert(self.suggestion)
            return
        target = (
            self.get_cursor_right_location()
            if select or self.selection.is_empty
            else max(*self.selection)
        )
        self.move_cursor(self._token_edge(1) or target, select=select)

    def _delete_token_at_cursor(self, direction: int) -> bool:
        """Backspace/Delete at an image token's edge: remove the whole token
        (and its attachment) as if it were one character."""
        if self.selected_text:
            return False
        span = self._token_span(direction)
        if span is None:
            return False
        start_loc = self.document.get_location_from_index(span[0])
        end_loc = self.document.get_location_from_index(span[1])
        self.delete(start_loc, end_loc, maintain_selection_offset=False)
        self.selection = Selection(start_loc, start_loc)
        self._sync_attachments()
        return True

    def action_delete_left(self) -> None:
        if self._delete_token_at_cursor(-1):
            return
        super().action_delete_left()

    def action_delete_right(self) -> None:
        if self._delete_token_at_cursor(1):
            return
        super().action_delete_right()

    def action_submit(self) -> None:
        if self.popup_active is not None:
            self.post_message(self.PopupConfirm())
            return
        text = self.text.strip()
        if not text:
            # Empty Enter is still an event: the app uses it to "send now"
            # a message that is queued behind a running turn.
            self.post_message(self.ChatSubmitted(""))
            return
        images_out = self._ordered_attachments()
        self.load_text("")
        self.attachments = []
        self.post_message(self.ChatSubmitted(text, images_out))

    def insert_mention(self, value: str, *, root: Path | None = None) -> None:
        """Complete an @-mention. Image files are attached instead: their
        token replaces the typed ``@query``; a relative path resolves
        against ``root`` (the session's workspace)."""
        attachment = self._try_load_mention_image(value, root or Path.cwd())
        if attachment is not None:
            self.popup_active = None
            self.insert_image(attachment)
            return
        row, col = self.cursor_location
        line = self.document.get_line(row)
        prefix = line[:col]
        at_col = prefix.rfind("@")
        if at_col == -1:
            return
        self.replace(f"@{value} ", (row, at_col), (row, col))
        self.popup_active = None

    def _try_load_mention_image(
        self, value: str, root: Path,
    ) -> ImageAttachment | None:
        path = images.parse_image_path(value)
        if path is None:
            return None
        if not path.is_absolute():
            path = root / path
        if not images.is_image_path(path) or not path.is_file():
            return None
        try:
            attachment = images.load_image(path)
        except ImageError:
            return None
        if attachment in self.attachments:
            return None  # already attached: let the plain @-mention go out
        return attachment


# ---------------------------------------------------------------------------
# pending-changes summary + diff pane

# Expandable sections, in display order. Only ``agent`` can also lead the
# list (see DiffSummary._inline); the other two never do.
_SECTIONS = ("agent", "auto", "drift")


def _sections(scope: DiffScope) -> tuple[str, ...]:
    """The sections that get a header in ``scope``: ``agent`` only folds
    other sessions' rows, so it is left out when they lead the list."""
    return _SECTIONS if scope == "mine" else _SECTIONS[1:]
# Fold arrows for the section headers.
TRIANGLE_CLOSED = "▸"
TRIANGLE_OPEN = "▾"

# One row cell: its classes, then its text. The first class keys the cell, so
# a refresh updates it in place instead of remounting the whole row.
Cell = tuple[str, str]

# A row's identity: its path (a group's prefix) plus the author it counts.
Key = tuple[str, str | None]


def _chip_text(all_sessions: bool) -> Text:
    """The chip always reads ``agent``: the ``nt`` tail dims while other
    sessions are included. Palette colors are baked in, so ``recolor``
    repaints it."""
    accent = theme.PALETTE.get("accent", "")
    muted = theme.PALETTE.get("muted", "")
    text = Text()
    if all_sessions:
        text.append("age", style=accent)
        text.append("nt", style=muted)
    else:
        text.append("agent", style=accent)
    return text


# The file list shows this many rows at a time before scrolling (mirrors the
# max-height on #diff-files in styles.tcss). DiffSummary only mounts the rows
# in that window plus a small overscan, so a 300-file pending set mounts
# ~16 rows instead of 300.
DIFF_LIST_ROWS = 16
DIFF_WINDOW_OVERSCAN = 2


class DiffFileList(Vertical):
    """The scrolling file list.

    DiffSummary mounts only the rows near the visible window (see
    ``_refresh_window``), so this widget reports every scroll or size change
    that could move that window."""

    def _summary(self) -> DiffSummary | None:
        node = self.parent
        while node is not None and not isinstance(node, DiffSummary):
            node = node.parent
        return node  # type: ignore[return-value]

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        summary = self._summary()
        if summary is not None:
            summary._on_list_moved()

    def on_resize(self, event: events.Resize) -> None:
        summary = self._summary()
        if summary is not None:
            summary._on_list_moved()


class DiffText(VerticalScroll):
    """Capped, focusable diff pane. Up/down page by the pane's full height and
    stop at its top/bottom — they never switch files; left/right step to the
    previous/next row's diff."""

    can_focus = True

    def _summary(self) -> DiffSummary | None:
        node = self.parent
        while node is not None and not isinstance(node, DiffSummary):
            node = node.parent
        return node  # type: ignore[return-value]

    def _step_file(self, delta: int) -> bool:
        summary = self._summary()
        if summary is None:
            return False
        key = summary._active_key
        if key is None:
            return False
        return summary._request_neighbour(key, delta)

    def action_scroll_up(self) -> None:
        self.scroll_page_up(animate=False)

    def action_scroll_down(self) -> None:
        self.scroll_page_down(animate=False)

    def key_left(self) -> None:
        self._step_file(-1)

    def key_right(self) -> None:
        self._step_file(1)


class DiffSummary(Vertical):
    """Live "Edited N files +A -D" bar above the chat input."""

    can_focus = True  # arrow-key navigation over the file list once minimized

    class DiffRequested(Message):
        """A row was clicked: open the patch it counts."""

        def __init__(self, path: str, author: str | None) -> None:
            self.path = path
            self.author = author
            super().__init__()

    class ScopeChanged(Message):
        """The chip was clicked; the app saves the scope on the session."""

        def __init__(self, scope: DiffScope) -> None:
            self.scope = scope
            super().__init__()

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._stat: DiffInfo | None = None
        self._active_key: Key | None = None
        self._active_text = ""
        # Which sessions lead the list: "all" of them, or "mine" alone (every
        # other session's row then folds into the agent section).
        self._scope: DiffScope = "all"
        # Sections whose rows are unfolded; every section starts folded, so
        # the default view is the agent's diffs alone.
        self._expanded: set[str] = set()
        # The diff row currently under the pointer (all of its text is
        # underlined while hovered; see on_mouse_move).
        self._hover_row: Widget | None = None
        # The row carrying the keyboard highlight (arrows move it before
        # anything is opened; see _mark_active_row).
        self._highlight_key: Key | None = None
        # Every row in display order, built from the stat rather than the
        # DOM: rows outside the mounted window are still navigable (arrows,
        # left/right stepping) without a widget of their own.
        self._entries: list[tuple[Key, str, list[Cell]]] = []
        # The slice of ``_entries`` the mounted row pool shows, the row
        # widgets themselves (rebound in place as the list scrolls), and the
        # top/bottom spacers standing in for the rows outside it (so the
        # list keeps the full scroll height of every row).
        self._window = (0, 0)
        self._rows: list[Horizontal] = []
        self._spacers: list[Static | None] = [None, None]
        # Coalesce the window refreshes requested by scroll/resize events.
        self._window_lock = asyncio.Lock()
        self._window_dirty = False
        self._window_pending = False

    @property
    def scope(self) -> DiffScope:
        return self._scope

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Underline the whole row under the pointer.

        CSS ``:hover`` only reaches the deepest widget (one cell), and CSS
        cannot style a parent from a child's hover, so track the row here and
        toggle a class instead. The summary line counts as a row too, so its
        label, chip and totals underline together."""
        row = next((
            node for node in event.widget.ancestors_with_self
            if node is self or node.id == "diff-summary-row"
            or node.has_class("diff-row")
            or node.has_class("diff-section-row")
        ), None)
        row = None if row is self else row
        if row is not self._hover_row:
            if self._hover_row is not None:
                self._hover_row.remove_class("hovered")
            self._hover_row = row
            if row is not None:
                row.add_class("hovered")

    def on_leave(self, event: events.Leave) -> None:
        """The pointer left the summary: drop the hover underline (unless the
        pointer is still inside, e.g. it just crossed a cell gap)."""
        if self._hover_row is not None and not self.region.contains_point(
            self.app.mouse_position,
        ):
            self._hover_row.remove_class("hovered")
            self._hover_row = None

    async def set_scope(self, scope: DiffScope) -> None:
        """Apply a saved scope; a no-op when nothing changes, so a busy status
        stream does not re-render the list."""
        if scope == self._scope:
            return
        self._scope = scope
        if self.is_mounted:
            await self._apply_scope()

    def _unfold_active(self) -> None:
        """Keep an open diff on screen when its row lives in a folded
        section: narrowing the scope moves another session's row there."""
        if self._active_key is None:
            return
        section = self._section_for(self._active_key)
        if section is not None and section not in self._expanded:
            self._expanded.add(section)

    async def _apply_scope(self) -> None:
        """Re-render after the scope changed: the rows were fetched for it
        (the host computes them), so only the list layout is redone."""
        self._refresh_chip()
        self._refresh_header()
        self._unfold_active()
        await self._refresh_rows()

    async def toggle_scope(self) -> None:
        """The chip's click: flip the scope and tell the app, which saves it
        on the session and refetches the rows in the new granularity."""
        self._scope = "mine" if self._scope == "all" else "all"
        self._refresh_chip()
        self.post_message(self.ScopeChanged(self._scope))

    def _request_neighbour(self, key: Key, delta: int) -> bool:
        """Post a DiffRequested for the row adjacent to ``key`` (delta
        -1/+1); True if a request was posted."""
        if self._stat is None:
            return False
        keys = self._visible_keys()
        try:
            index = keys.index(key)
        except ValueError:
            return False
        neighbor = index + delta
        if not 0 <= neighbor < len(keys):
            return False
        self.post_message(self.DiffRequested(*keys[neighbor]))
        return True

    def compose(self):
        with Vertical(id="diff-panel"):
            with Horizontal(id="diff-summary-row"):
                yield Static("", id="diff-summary-text", markup=False)
                yield Static("", id="diff-filter", classes="diff-filter", markup=False)
                yield Static("", id="diff-summary-add", markup=False)
                yield Static("", id="diff-summary-del", markup=False)
            with Vertical(id="diff-body"):
                yield DiffFileList(id="diff-files")
                # Focusable scroll container: click it (or tab to it) and the
                # diff scrolls with the keyboard; the wheel scrolls on hover.
                with DiffText(id="diff-content"):
                    yield Static("", id="diff-text", markup=False)

    @property
    def active_diff_key(self) -> Key | None:
        return self._active_key

    @property
    def diff_shown(self) -> bool:
        return self._active_key is not None

    def toggle(self) -> None:
        if self.has_class("expanded"):
            self.remove_class("expanded")
        else:
            self.add_class("expanded")

    def pre_layout(self, layout: Layout) -> None:
        """Pin the panel's bottom edge to the summary line: it is an overlay,
        so it grows upward over the chat instead of shrinking it (and is
        placed in the same frame its content changes)."""
        height = 1 + getattr(self.parent, "popup_rows", 0)  # summary + popup
        if self.has_class("expanded"):
            # No width before the first layout; the screen's is the same here.
            width = self.content_size.width or self.screen.size.width
            body = self.query_one("#diff-body", Vertical)
            height += body.get_content_height(self.size, self.screen.size, width)
        self.query_one("#diff-panel", Vertical).styles.offset = (0, 1 - height)

    def _reset_diff(self) -> None:
        """Drop the open diff pane: forget the key/text and hide it."""
        self._active_key = None
        self._active_text = ""
        if self.is_mounted:
            self.query_one("#diff-text", Static).update("")
            self.query_one("#diff-content", DiffText).remove_class("show")

    def minimize_diff(self) -> None:
        """Hide the open diff pane but keep the list up with its row still
        highlighted, and take focus so arrows + enter can open another."""
        self._reset_diff()
        self.focus()

    def collapse(self) -> None:
        """Close the expanded file list; only the summary line remains."""
        self.remove_class("expanded")
        self.app.query_one("#chat-input", ChatInput).focus()

    async def on_click(self, event: events.Click) -> None:
        # The chip flips the scope, headers fold their rows, rows request
        # their diff; anything else toggles the list — except inside the open
        # diff pane, which only minimizes it (as esc does).
        node = event.widget
        while node is not None and node is not self:
            if node.id == "diff-filter":
                event.stop()
                await self.toggle_scope()
                return
            diff_section = getattr(node, "diff_section", None)
            if diff_section is not None:
                event.stop()
                await self.toggle_section(cast("str", diff_section))
                return
            diff_key = getattr(node, "diff_key", None)
            if diff_key is not None:
                event.stop()
                self.post_message(self.DiffRequested(*cast(Key, diff_key)))
                return
            if node.id == "diff-content":
                event.stop()
                if self.diff_shown:
                    self.minimize_diff()
                return
            node = node.parent
        self.toggle()
        event.stop()

    def on_key(self, event: events.Key) -> None:
        """List navigation while focused with no diff open: up/down move the
        highlight, enter opens it. With a diff open the keys belong to the
        pane (scroll/page), so stay out of the way."""
        if self.diff_shown or not self.has_class("expanded") or self._stat is None:
            return
        if event.key in ("up", "down", "enter"):
            event.prevent_default()
            event.stop()
            if event.key == "enter":
                self._open_highlighted()
            else:
                self._move_highlight(-1 if event.key == "up" else 1)

    def _active_row_index(self) -> int | None:
        """Where the highlighted row sits among the ones that open a diff."""
        if self._highlight_key is None:
            return None
        try:
            return self._visible_keys().index(self._highlight_key)
        except ValueError:
            return None

    def _move_highlight(self, delta: int) -> None:
        keys = self._visible_keys()
        if not keys:
            return
        current = self._active_row_index()
        index = 0 if current is None else max(0, min(len(keys) - 1, current + delta))
        self._mark_active_row(keys[index])

    def _open_highlighted(self) -> None:
        keys = self._visible_keys()
        index = self._active_row_index()
        if index is None or index >= len(keys):
            return
        self.post_message(self.DiffRequested(*keys[index]))

    async def set_summary(self, stat: DiffInfo) -> None:
        """Update the summary + rows in place; becomes visible.

        The panel refreshes on every tool finish, so reconcile instead of
        rebuilding: gone rows are removed, new ones mounted, survivors updated
        in place. A teardown/mount flickers and loses the scroll position and
        highlight when only one row changed."""
        self._stat = stat
        await self._apply_scope()
        self.add_class("visible")

    def _refresh_chip(self) -> None:
        """Repaint the scope chip: every session, or this session alone."""
        if self.is_mounted:
            self.query_one("#diff-filter", Static).update(
                _chip_text(self._scope == "all"))

    def _refresh_header(self) -> None:
        """Paint the label and the +A/-D totals: both follow the scope."""
        stat = self._stat
        if stat is None:
            return
        shown = [f for f in stat.files if self._inline(f)]
        count = len(shown)
        label = f"Edited {count} file{'s' if count != 1 else ''}"
        if stat.groups:
            label += f" · {sum(g.files for g in stat.groups)} ignored"
        add_w, del_w = self._widths()
        self.query_one("#diff-summary-text", Static).update(Text(label))
        self.query_one("#diff-summary-add", Static).update(
            Text(f"+{sum(f.additions for f in shown)}".rjust(add_w))
        )
        self.query_one("#diff-summary-del", Static).update(
            Text(f"-{sum(f.deletions for f in shown)}".rjust(del_w))
        )
        self.add_class("visible")

    def _widths(self) -> tuple[int, int]:
        """Uniform widths for the +A/-D columns, so the numbers line up."""
        stat = self._stat
        if stat is None:
            return 1, 1
        totals = [[f for f in stat.files if self._inline(f)]]
        totals += [
            self._section_entries(section)[0]
            for section in _sections(self._scope)
        ]
        return (
            max([len(f"+{f.additions}") for f in stat.files]
                + [len(f"+{sum(f.additions for f in g)}") for g in totals]),
            max([len(f"-{f.deletions}") for f in stat.files]
                + [len(f"-{sum(f.deletions for f in g)}") for g in totals]),
        )

    def _inline(self, item) -> bool:
        """Whether a row leads the list: this session's work, plus other
        sessions' while the scope includes them."""
        return item.kind == "mine" or (item.kind == "agent" and self._scope == "all")

    def _section_entries(self, section: str) -> tuple[list, list]:
        """The (files, groups) a section holds."""
        stat = self._stat
        if stat is None:
            return [], []
        return (
            [
                f for f in stat.files
                if f.section == section and not self._inline(f)
            ],
            [
                g for g in stat.groups
                if g.section == section and not self._inline(g)
            ],
        )

    def _visible_keys(self) -> list[Key]:
        """Row keys in display order (folded sections are absent)."""
        return [row_key for key, _, _ in self._entries
                if (row_key := _row_key_for(key)) is not None]

    def _row_index_of(self, key: Key | None) -> int | None:
        """Where the row for ``key`` sits in ``_entries``, if listed."""
        if key is None:
            return None
        for index, (entry_key, _, _) in enumerate(self._entries):
            if _row_key_for(entry_key) == key:
                return index
        return None

    async def _refresh_rows(self) -> None:
        """Reconcile the list against the current stat: own files, then the
        rule and one section per kind (header always present, rows only while
        unfolded), and re-window the mounted rows around the scroll offset."""
        stat = self._stat
        if stat is None:
            return
        add_w, del_w = self._widths()
        # (key, row classes, cells) in display order. The key's kind keeps a
        # shared file's rows distinct from a group's.
        Entry = tuple[tuple[str, str, str | None], str, list[Cell]]

        def entries(file_rows, group_rows) -> list[Entry]:
            return [
                (("file", f.path, f.author), "diff-file-row diff-row",
                 self._file_cells(f, add_w, del_w))
                for f in file_rows
            ] + [
                (("group", g.prefix, None), "diff-group-row diff-row",
                 self._group_cells(g))
                for g in group_rows
            ]

        wanted = entries(
            [f for f in stat.files if self._inline(f)],
            [g for g in stat.groups if self._inline(g)],
        )
        wanted.append((("divider", "", None), "diff-divider", []))
        for section in _sections(self._scope):
            expanded = section in self._expanded
            held = self._section_entries(section)
            state = (" expanded" if expanded else "") + (
                "" if any(held) else " empty")
            wanted.append((
                ("section", section, None), f"diff-section-row {section}{state}",
                self._section_cells(section, held, expanded, add_w, del_w),
            ))
            if expanded:
                wanted += entries(*held)

        self._entries = wanted
        if not self.is_mounted:
            return
        async with self._window_lock:
            await self._sync_window(force=True)

            if self.diff_shown:
                active = self._active_key
                if self._row_index_of(active) is None:
                    # The row folded away (its section closed or its scope
                    # dropped): close the pane instead of floating it orphaned,
                    # and keep the keyboard on the list for arrow navigation —
                    # unless the user had moved it elsewhere (e.g. the input).
                    self._reset_diff()
                    self._mark_active_row(None)
                    focused = self.screen.focused
                    if focused is not None and self in focused.ancestors_with_self:
                        self.focus()
                else:
                    self._mark_active_row(active)
            elif self._row_index_of(self._highlight_key) is None:
                # A highlight on a row that is gone (folded or removed) goes
                # with it instead of reappearing on whatever takes its place.
                self._mark_active_row(None)

    # ------------------------------------------------------------------
    # Windowed row mounting: only ~16 rows (+ overscan) are live widgets.

    @staticmethod
    def _viewport_rows(files: DiffFileList) -> int:
        """How many rows the list shows at once (its CSS cap until laid
        out)."""
        return files.region.height or DIFF_LIST_ROWS

    def _on_list_moved(self) -> None:
        """The list scrolled or resized: schedule the row pool to catch up
        (one coalescing worker while the events keep coming)."""
        if not self.is_mounted:
            return
        self._window_dirty = True
        if not self._window_pending:
            self._window_pending = True
            self.run_worker(self._drain_window(), group="diff-window")

    async def _drain_window(self) -> None:
        try:
            while self._window_dirty and self.is_mounted:
                self._window_dirty = False
                async with self._window_lock:
                    await self._sync_window()
        finally:
            self._window_pending = False

    async def _set_spacer(
        self, files: DiffFileList, side: int, rows: int,
    ) -> None:
        """Keep the spacer on ``side`` (0 top, 1 bottom) at ``rows`` rows,
        mounting or dropping it as needed so the list's scroll height
        always counts every row."""
        spacer = self._spacers[side]
        if not rows:
            if spacer is not None:
                self._spacers[side] = None
                await spacer.remove()
            return
        if spacer is None:
            spacer = Static("", classes="diff-spacer", markup=False)
            spacer.styles.height = rows
            self._spacers[side] = spacer
            await files.mount(spacer, before=0 if side == 0 else None)
        else:
            spacer.styles.height = rows

    async def _sync_window(self, *, force: bool = False) -> None:
        """Rebind the row widgets to the slice of ``_entries`` around the
        list's scroll position (the visible window plus a small overscan);
        two spacers stand in for the rows above and below it. Caller holds
        ``_window_lock``.

        The rows are a fixed pool bound by position, so scrolling mounts and
        removes nothing; a data refresh reuses the same widgets too, keeping
        scroll offset and highlight."""
        files = self.query_one("#diff-files", DiffFileList)
        total = len(self._entries)
        height = self._viewport_rows(files)
        top = min(int(files.scroll_offset.y), max(0, total - height))
        start = max(0, top - DIFF_WINDOW_OVERSCAN)
        end = min(total, top + height + DIFF_WINDOW_OVERSCAN)
        if (start, end) == self._window and not force:
            return
        self._window = (start, end)
        window = self._entries[start:end]

        for row in self._rows[len(window):]:
            await row.remove()
        del self._rows[len(window):]
        fresh = [Horizontal() for _ in range(len(window) - len(self._rows))]
        self._rows += fresh
        if fresh:
            await files.mount_all(fresh)
        for row, (key, classes, cells) in zip(self._rows, window):
            row.set_classes(classes)
            if row is self._hover_row:  # set_classes drops it
                row.add_class("hovered")
            row.diff_row_key = key  # type: ignore[attr-defined]
            row.diff_key = _row_key_for(key)  # type: ignore[attr-defined]
            row.diff_section = (  # type: ignore[attr-defined]
                key[1] if key[0] == "section" else None)
            await _sync_cells(row, cells)

        await self._set_spacer(files, 0, start)
        await self._set_spacer(files, 1, total - end)
        order = [w for w in (self._spacers[0], *self._rows, self._spacers[1]) if w]
        for position, child in enumerate(order):
            if files.children[position] is not child:
                files.move_child(child, before=position)

        self._paint_highlight()
        if self._hover_row is not None and not self._hover_row.is_mounted:
            self._hover_row = None

    def _paint_highlight(self) -> None:
        """Give the mounted row carrying the highlight its active class."""
        for row in self._rows:
            row.set_class(_row_key(row) == self._highlight_key, "active")

    def _scroll_row_into_view(self, key: Key) -> None:
        """Scroll the capped list so the row for ``key`` is really on
        screen (the row pool follows the scroll offset)."""
        index = self._row_index_of(key)
        if index is None or not self.is_mounted:
            return
        files = self.query_one("#diff-files", DiffFileList)
        height = self._viewport_rows(files)
        top = int(files.scroll_offset.y)
        if not top <= index < top + height:
            target = index if index < top else index - height + 1
            files.scroll_to(y=max(0, target), animate=False)

    def _file_cells(self, f, add_w: int, del_w: int) -> list[Cell]:
        """One per-file row: name, badges, kind, then the counts in their own
        right-hand columns."""
        cells = [("diff-file-name", f.path)]
        if f.is_new:
            cells.append(("diff-file-new", "new"))
        if f.shared:
            # A combined row: the count says whose edits its totals add up.
            cells.append(("diff-file-shared", str(f.shared)))
        cells.append((f"diff-file-source {f.kind}", f.section))
        cells.append(("diff-file-add", f"+{f.additions}".rjust(add_w)))
        cells.append(("diff-file-del", f"-{f.deletions}".rjust(del_w)))
        return cells

    @staticmethod
    def _group_cells(group) -> list[Cell]:
        """One ignored-path group row: its prefix and its file count."""
        return [
            ("diff-file-name", group.prefix),
            (f"diff-file-source {group.kind}", group.section),
            ("diff-group-count", f"{group.files} files"),
        ]

    @staticmethod
    def _section_cells(
        section: str, entries: tuple[list, list], expanded: bool,
        add_w: int, del_w: int,
    ) -> list[Cell]:
        """One section header: label, fold arrow, ignored count, totals."""
        section_files, section_groups = entries
        ignored = sum(g.files for g in section_groups)
        adds = sum(f.additions for f in section_files)
        dels = sum(f.deletions for f in section_files)
        return [
            ("diff-section-name", section),
            ("diff-section-toggle", TRIANGLE_OPEN if expanded else TRIANGLE_CLOSED),
            ("diff-section-spacer", ""),
            ("diff-section-count", f"{ignored} files" if ignored else ""),
            ("diff-file-add", f"+{adds}".rjust(add_w)),
            ("diff-file-del", f"-{dels}".rjust(del_w)),
        ]

    async def toggle_section(self, section: str) -> None:
        """Fold/unfold one section's rows."""
        if section in self._expanded:
            self._expanded.discard(section)
        else:
            self._expanded.add(section)
        await self._refresh_rows()

    async def clear(self) -> None:
        """Hide entirely — no pending changes (or no worktree)."""
        self._stat = None
        self._reset_diff()
        self._expanded.clear()  # a fresh pending set starts folded
        self.remove_class("expanded")
        self.remove_class("visible")
        self._entries = []
        self._window = (0, 0)
        self._highlight_key = None
        if self.is_mounted:
            files = self.query_one("#diff-files", DiffFileList)
            async with self._window_lock:
                for widget in (*self._rows, *filter(None, self._spacers)):
                    await widget.remove()
                self._rows, self._spacers = [], [None, None]
                self._hover_row = None
                files.scroll_home(animate=False)  # a new set starts at the top

    def show_diff(self, key: Key, text: str) -> None:
        """Display one row's unified diff inline.

        A section-held row unfolds its section first, so the highlighted row
        is really on screen — even for ``/diff <path>`` typed directly, whose
        bare path resolves to the first row listed for it."""
        key = self.resolve_key(key)
        self._active_key = key
        self._active_text = text
        self.add_class("visible")
        self.add_class("expanded")
        section = self._section_for(key)
        if section is not None and section not in self._expanded:
            self._expanded.add(section)
            if self.is_mounted:
                self.run_worker(self._refresh_rows())
        content = self.query_one("#diff-content", DiffText)
        self.query_one("#diff-text", Static).update(_render_diff(text))
        content.add_class("show")
        content.focus()  # arrow keys page / step files right away
        # Defer until the container is laid out, or scrolling is a no-op.
        content.call_after_refresh(content.scroll_home, animate=False)
        self._mark_active_row(key)

    def resolve_key(self, key: Key) -> Key:
        """``key`` as listed: a bare path resolves to the first row for it."""
        stat = self._stat
        if stat is None or key[1] is not None:
            return key
        for f in stat.files:
            if f.path == key[0]:
                return (f.path, f.author)
        return key

    def _section_for(self, key: Key) -> str | None:
        """The folded section a row belongs to, if any."""
        stat = self._stat
        if stat is None:
            return None
        sections = _sections(self._scope)
        for item in (*stat.files, *stat.groups):
            if _item_key(item) == key and not self._inline(item):
                section = item.section
                return section if section in sections else None
        return None

    def refresh_diff_text(self, text: str) -> None:
        """Swap the open patch's text in place (the file was rewritten under
        the pane); focus and scroll stay where the reader put them."""
        self._active_text = text
        if self.is_mounted:
            self.query_one("#diff-text", Static).update(_render_diff(text))

    def hide_diff(self) -> None:
        self._reset_diff()
        if self.is_mounted:
            self._mark_active_row(None)
            # The diff pane may have held focus; hand it back to the input.
            self.app.query_one("#chat-input", ChatInput).focus()

    def _mark_active_row(self, key: Key | None) -> None:
        """Highlight the row whose diff is currently displayed, scrolling the
        capped list so that row is really on screen."""
        self._highlight_key = key
        self._paint_highlight()
        if key is not None:
            # Past its cap the list scrolls; the defer catches a row that
            # was only just mounted and has no laid-out region yet.
            self._scroll_row_into_view(key)
            self.call_after_refresh(self._scroll_row_into_view, key)

    def recolor(self) -> None:
        """Re-render with the current palette (/theme): CSS variables recolor
        the rows live, the chip and diff text bake palette colors in."""
        if not self.is_mounted:
            return
        self._refresh_chip()
        if self._active_key is not None:
            self.query_one("#diff-text", Static).update(_render_diff(self._active_text))


def _item_key(item) -> Key:
    """The key a row (a file or an ignored group) opens."""
    return (getattr(item, "path", None) or item.prefix,
            getattr(item, "author", None))


def _row_key(row) -> Key | None:
    """The key a row opens (a file's path plus its author, a group's
    prefix), or None for a section header."""
    return getattr(row, "diff_key", None)


def _row_key_for(entry_key: Key) -> Key | None:
    """The diff-opening key of an entry (files and ignored groups only)."""
    return (entry_key[1], entry_key[2]) if entry_key[0] in ("file", "group") else None


async def _sync_cells(row, cells: list[Cell]) -> None:
    """Bring one row's cells in line with ``cells``: same shape updates the
    cells in place, a different shape remounts them in one batch."""
    names = [classes.split()[0] for classes, _ in cells]
    if [getattr(cell, "diff_cell", None) for cell in row.children] != names:
        await row.remove_children()
        fresh = []
        for name, (classes, text) in zip(names, cells):
            cell = Static(Text(text), classes=classes, markup=False)
            cell.diff_cell = name  # type: ignore[attr-defined]
            fresh.append(cell)
        if fresh:
            await row.mount_all(fresh)
        return
    for cell, (classes, text) in zip(row.children, cells):
        cell.set_classes(classes)
        cell.update(Text(text))
