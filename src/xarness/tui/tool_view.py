"""Per-tool presentation: live label, settled detail and body.

Each tool name needing special display is described once in ``TOOL_VIEWS``;
the transcript item and the live labels look the result up instead of
branching on the tool name in several places.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from rich.console import RenderableType
from rich.text import Text

from .. import theme
from .widgets import (
    _render_diff,
    _render_read_file,
    _split_tool_diff,
    highlight_code,
)


def _shorten(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def json_tool_args(args_text: str) -> dict:
    """Best-effort parse of a tool call's streamed arguments JSON."""
    try:
        parsed = json.loads(args_text)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _partial_strings(args_text: str, key: str, unescape: bool = False) -> list[str]:
    """Best-effort extraction of every still-streaming ``key`` string value.

    Used for the live edit summary: a partially streamed ``edits`` array is
    not valid JSON yet, but its old/new strings can already be counted."""
    values: list[str] = []
    for match in re.finditer(rf'"{re.escape(key)}"\s*:\s*"', args_text):
        rest, i = args_text[match.end():], 0
        while i < len(rest):
            if rest[i] == "\\":
                i += 2
                continue
            if rest[i] == '"':
                rest = rest[:i]
                break
            i += 1
        rest = rest.rstrip("\\")
        if unescape:
            rest = rest.replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
        values.append(rest)
    return values


def _partial_string(args_text: str, key: str, unescape: bool = False) -> str | None:
    """Best-effort extraction of a still-streaming string argument."""
    values = _partial_strings(args_text, key, unescape=unescape)
    return values[0] if values else None


def _lines(text: str) -> int:
    return text.count("\n") + (0 if text.endswith("\n") else 1) if text else 0


def _path(args_text: str) -> str:
    value = json_tool_args(args_text).get("path")
    if isinstance(value, str):
        return value
    return _partial_string(args_text, "path") or ""


def _command(args_text: str, unescape: bool = True) -> str:
    args = json_tool_args(args_text)
    value = args.get("command")
    if isinstance(value, str):
        return value
    return _partial_string(args_text, "command", unescape=unescape) or ""


def _muted(value: str) -> Text:
    return Text(value, style=theme.PALETTE["muted"])


def _counts_detail(
    adds: int, dels: int | None, path: str,
) -> Text:
    """The settled '+N [-M] path' detail, styled like the live label."""
    detail = Text(" ")
    detail.append(f"+{adds}", style=theme.PALETTE["diff_add"])
    if dels is not None:
        detail.append(" ")
        detail.append(f"-{dels}", style=theme.PALETTE["diff_del"])
    if path:
        detail.append(" ")
        detail.append(path, style=theme.PALETTE["muted"])
    return detail


def _write_loc(args_text: str) -> int | None:
    content = json_tool_args(args_text).get("content")
    if isinstance(content, str):
        return _lines(content)
    raw = _partial_string(args_text, "content")
    return None if raw is None else _lines(raw.replace("\\\\", "").replace("\\n", "\n"))


def _edit_totals(args_text: str) -> tuple[int, int] | None:
    args = json_tool_args(args_text)
    edits = args.get("edits")
    if not isinstance(edits, list):
        old, new = args.get("old_string"), args.get("new_string")
        if not isinstance(old, str) or not old:
            # Still streaming: JSON.parse can't see the array yet. Salvage
            # every old/new string so the live label counts as it grows.
            olds = _partial_strings(args_text, "old_string", unescape=True)
            if not olds:
                return None
            news = _partial_strings(args_text, "new_string", unescape=True)
            edits = [
                {"old_string": old, "new_string": news[i] if i < len(news) else ""}
                for i, old in enumerate(olds)
            ]
        else:
            edits = [{
                "old_string": old,
                "new_string": new if isinstance(new, str) else "",
            }]
    adds = dels = 0
    for edit in edits:
        if not isinstance(edit, dict) or not isinstance(edit.get("old_string"), str):
            continue
        old, new = edit["old_string"], edit.get("new_string", "")
        if not old:
            continue
        diff = list(difflib.unified_diff(
            old.splitlines(), new.splitlines() if isinstance(new, str) else [],
            n=0, lineterm="",
        ))
        adds += sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
        dels += sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
    return adds, dels


def _edit_counts(args_text: str) -> str | None:
    totals = _edit_totals(args_text)
    if totals is None:
        return None
    adds, dels = totals
    return f"+{adds} -{dels}" if adds or dels else None


@dataclass(frozen=True)
class ToolCallView:
    """The data one tool presentation needs (no widget/entry state)."""

    name: str
    args: str
    output: str = ""
    status: object = None
    expanded: bool = False


# live(args) -> (tool name, static detail); settled(args) -> dimmed detail
# Text; body(call) -> expanded renderable.
ToolView = tuple[
    Callable[[str], tuple[str, str]],
    Callable[[str], Text | None],
    Callable[[ToolCallView], RenderableType],
]


# -- shared pieces ---------------------------------------------------------


def _path_settled(args_text: str) -> Text | None:
    path = _path(args_text)
    return None if not path else _muted(" " + _shorten(path))


def _with_output(body: str, output: str) -> RenderableType:
    if output:
        body = f"{body}\n{output}" if body else output
    split = _split_tool_diff(body)
    if split is None:
        return Text(body)
    prose, diff = split
    rendered = Text(prose.rstrip("\n"))
    if rendered:
        rendered.append("\n")
    rendered.append_text(_render_diff(diff))
    return rendered


# -- per-tool views --------------------------------------------------------

def _write_live(args_text: str) -> tuple[str, str]:
    loc = _write_loc(args_text)
    return "write_file", " ".join(
        p for p in (f"+{loc}" if loc is not None else "", _path(args_text)) if p
    )


def _edit_live(args_text: str) -> tuple[str, str]:
    return "edit_file", " ".join(
        p for p in (_edit_counts(args_text) or "", _path(args_text)) if p
    )


def _read_live(args_text: str) -> tuple[str, str]:
    return "read_file", _path(args_text)


def _read_settled(args_text: str) -> Text | None:
    path = _path(args_text)
    if not path:
        return None
    args, detail = json_tool_args(args_text), Text(" ")
    detail.append(_shorten(path), style=theme.PALETTE["muted"])
    ranges = [
        f"{key}={args[key]}" for key in ("start_line", "end_line")
        if args.get(key) is not None
    ]
    if ranges:
        detail.append(f" [{', '.join(ranges)}]", style=theme.PALETTE["muted"])
    return detail


def _read_body(call: ToolCallView) -> RenderableType:
    path = _path(call.args)
    if path and getattr(call.status, "name", "") == "CALL_SUCCEEDED":
        return _render_read_file(path, call.output)
    return _plain_body(call)


def _write_body(call: ToolCallView) -> RenderableType:
    args = json_tool_args(call.args)
    path, content = args.get("path"), args.get("content")
    if isinstance(path, str) and path and isinstance(content, str):
        body = highlight_code(content, path=path)
        if call.output:
            body.append("\n" + call.output)
        return body
    return _plain_body(call)


def _edit_body(call: ToolCallView) -> RenderableType:
    split = _split_tool_diff(call.output)
    return _render_diff(split[1], show_headers=False) if split else Text(call.output)


def _bash_body(call: ToolCallView) -> RenderableType:
    return _with_output(_command(call.args, unescape=False), call.output)


# -- repl: a cell of Python -------------------------------------------------

def _python_code(args_text: str) -> str:
    """The cell's source, from complete or still-streaming arguments."""
    code = json_tool_args(args_text).get("code")
    if isinstance(code, str):
        return code
    return _partial_string(args_text, "code", unescape=True) or ""


def _repl_line(args_text: str) -> str:
    """The first non-empty line of the cell: a cell whose first line is a
    blank or a comment should not read as a bare "Running repl"."""
    first = next(
        (line.strip() for line in _python_code(args_text).splitlines()
         if line.strip()),
        "",
    )
    return _shorten(first, 80)


def _repl_live(args_text: str) -> tuple[str, str]:
    return "repl", _repl_line(args_text)


def _repl_settled(args_text: str) -> Text | None:
    code = _python_code(args_text)
    lines = [line for line in code.splitlines() if line.strip()]
    if not lines:
        return None
    detail = Text(" ")
    detail.append(
        f"· {len(lines)} line{'s' if len(lines) != 1 else ''}",
        style=theme.PALETTE["muted"],
    )
    return detail


def _repl_body(call: ToolCallView) -> RenderableType:
    code = _python_code(call.args)
    body = highlight_code(code, language="python") if code else Text(call.args)
    if call.output:
        body.append("\n" + call.output)
    return body


def _plain_body(call: ToolCallView) -> RenderableType:
    body = _command(call.args) if call.name == "run_bash" else call.args
    return _with_output(body, call.output)


def _bash_line(args_text: str) -> str:
    """The command as one line, shared by the live and settled labels.

    Not ``splitlines()[0]``: a command that opens with a blank line or spans
    several lines would otherwise render as a bare "Running run_bash" while
    it executes, only naming the command after it settled."""
    return _shorten(_command(args_text), 80)


def _bash_settled(args_text: str) -> Text | None:
    command = _bash_line(args_text)
    return _muted(" " + command) if command else None


def _bash_live(args_text: str) -> tuple[str, str]:
    return "run_bash", _bash_line(args_text)


# -- MCP tools -------------------------------------------------------------
#
# A server's tools are namespaced ``mcp__<server>__<tool>`` for the provider,
# which reads as noise in a transcript row; the display is ``server · tool``.

MCP_PREFIX = "mcp__"


def mcp_parts(tool_name: str) -> tuple[str, str] | None:
    """``mcp__<server>__<tool>`` -> (server, tool), or None for a built-in.

    Names are sanitized for the provider (dots/spaces become ``_``), so the
    display is the sanitized spelling rather than the server's original
    identifier; the server and tool are still legible, and the expanded body
    carries the exact call."""
    if not tool_name.startswith(MCP_PREFIX):
        return None
    server, _, tool = tool_name[len(MCP_PREFIX):].partition("__")
    return server, tool


def display_name(tool_name: str) -> str:
    """The name a tool row shows (an MCP tool reads ``server · tool``)."""
    parts = mcp_parts(tool_name)
    if parts is None:
        return tool_name or "tool"
    server, tool = parts
    return f"{server} · {tool}" if tool else server


def _mcp_detail(args_text: str) -> str:
    """A short, human argument for the one-line row.

    Common MCP tools name a file/query/url first; otherwise fall back to the
    compact JSON. Still-streaming JSON is salvaged for those same keys so the
    live row fills in as the model types."""
    args = json_tool_args(args_text)
    for key in (
        "path", "file_path", "filename", "query", "url", "pattern",
        "command", "name", "prompt", "message",
    ):
        value = args.get(key) or _partial_string(args_text, key, unescape=True)
        if isinstance(value, str) and value:
            return _shorten(value, 72)
    try:
        return _shorten(json.dumps(args, ensure_ascii=False), 72) if args else ""
    except (TypeError, ValueError):
        return ""


def _mcp_settled(args_text: str) -> Text | None:
    """The dimmed argument of a settled MCP row."""
    detail = _mcp_detail(args_text)
    return _muted(" " + detail) if detail else None


def _mcp_body(call: ToolCallView) -> RenderableType:
    """The expanded MCP call: its arguments, then its result."""
    args = json_tool_args(call.args)
    text = (
        json.dumps(args, indent=2, ensure_ascii=False)
        if args else call.args.strip()
    )
    return _with_output(text, call.output)


def _write_settled(args_text: str) -> Text | None:
    loc, path = _write_loc(args_text), _path(args_text)
    if loc is None:
        return _path_settled(args_text)
    return _counts_detail(loc, None, path)


def _edit_settled(args_text: str) -> Text | None:
    totals = _edit_totals(args_text)
    if totals is None:
        return _path_settled(args_text)
    adds, dels = totals
    return _counts_detail(adds, dels, _path(args_text))


_DEFAULT: ToolView = (lambda a: ("tool", ""), lambda a: None, _plain_body)
TOOL_VIEWS: dict[str, ToolView] = {
    "write_file": (_write_live, _write_settled, _write_body),
    "edit_file": (_edit_live, _edit_settled, _edit_body),
    "read_file": (_read_live, _read_settled, _read_body),
    "run_bash": (_bash_live, _bash_settled, _bash_body),
    "repl": (_repl_live, _repl_settled, _repl_body),
}


def live_parts(tool_name: str, args_text: str) -> tuple[str, str]:
    """The shimmering tool name and the static argument-derived detail.

    Truncated at the same width as the settled detail, so the command a
    running call shows does not shrink when it finishes. A tool without a
    bespoke view (subagent, ask_user, …) names itself, not the anonymous
    "tool"."""
    view = TOOL_VIEWS.get(tool_name)
    if view is None:
        detail = _mcp_detail(args_text) if mcp_parts(tool_name) else ""
        return display_name(tool_name), _shorten(detail, 80)
    name, detail = view[0](args_text)
    return name, _shorten(detail, 80) if detail else detail


def summary_text(call: ToolCallView) -> Text:
    """Settled one-line summary after the status verb."""
    if getattr(call.status, "name", "") != "CALL_SUCCEEDED":
        return Text(call.name)
    text = Text(display_name(call.name))
    detail = (
        _mcp_settled(call.args) if mcp_parts(call.name)
        else TOOL_VIEWS.get(call.name, _DEFAULT)[1](call.args)
    )
    if detail is not None:
        text.append_text(detail)
    return text


def body_renderable(call: ToolCallView) -> RenderableType:
    if mcp_parts(call.name):
        return _mcp_body(call)
    return TOOL_VIEWS.get(call.name, _DEFAULT)[2](call)
