"""Per-tool presentation: live label, settled detail and body.

Each tool name needing a special body is described once in ``TOOL_VIEWS``;
the transcript item and the live labels look the result up instead of
branching on the tool name in several places. The plain-text half (parsing
the arguments, counting an edit) lives in :mod:`xarness.tool_text`, which has
no Rich/Textual dependency so the protocol can carry the same numbers; this
module only styles them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from rich.console import RenderableType
from rich.text import Text

from .. import theme
from ..tool_text import (
    Derived,
    command_arg as _command,
    derived,
    display_name,
    json_tool_args,
    mcp_parts,
    path_arg as _path,
    shorten as _shorten,
)
from .widgets import (
    _render_diff,
    _render_read_file,
    _split_tool_diff,
    highlight_code,
)

# The settled/live tool header line is capped at this many cells (dot + space
# + verb + name + detail), so every tool's header has the same max size no
# matter how long its name or argument is.
HEADER_MAX = 100


def _muted(value: str) -> Text:
    return Text(value, style=theme.PALETTE["muted"])


def _counts_detail(adds: int, dels: int | None, path: str) -> Text:
    """The '+N [-M] path' detail, styled like the live label."""
    detail = Text()
    detail.append(f"+{adds}", style=theme.PALETTE["diff_add"])
    if dels is not None:
        detail.append(" ")
        detail.append(f"-{dels}", style=theme.PALETTE["diff_del"])
    if path:
        detail.append(" ")
        detail.append(path, style=theme.PALETTE["muted"])
    return detail


class ToolPhase(Enum):
    """Where a tool call is in its lifecycle, driving the status-dot color.

    Distinct from :data:`xarness.conversation.ToolStatus` (the persisted
    result status a tool message carries): a call that is still streaming
    its arguments has a phase but no result yet."""

    MAKING_CALL = "making_call"  # yellow — arguments streaming / call in flight
    PARSING_ERROR = "parsing_error"  # red — model produced invalid arguments JSON
    CALL_SUCCEEDED = "call_succeeded"  # green
    CALL_FAILED = "call_failed"  # red — tool ran but errored


@dataclass(frozen=True)
class ToolCallView:
    """The data one tool presentation needs (no widget/entry state)."""

    name: str
    args: str
    output: str = ""
    status: ToolPhase | None = None
    expanded: bool = False


# -- shared pieces ---------------------------------------------------------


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


# -- per-tool bodies -------------------------------------------------------

def _read_body(call: ToolCallView) -> RenderableType:
    path = _path(call.args)
    if path and call.status is ToolPhase.CALL_SUCCEEDED:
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


def _plain_body(call: ToolCallView) -> RenderableType:
    body = _command(call.args) if call.name == "run_bash" else call.args
    return _with_output(body, call.output)


def _mcp_body(call: ToolCallView) -> RenderableType:
    """The expanded MCP call: its arguments, then its result."""
    args = json_tool_args(call.args)
    text = (
        json.dumps(args, indent=2, ensure_ascii=False)
        if args else call.args.strip()
    )
    return _with_output(text, call.output)


TOOL_VIEWS: dict[str, Callable[[ToolCallView], RenderableType]] = {
    "write_file": _write_body,
    "edit_file": _edit_body,
    "read_file": _read_body,
    "run_bash": _bash_body,
}


# -- the two labels --------------------------------------------------------


def _has_view(tool_name: str) -> bool:
    """Whether this tool has a bespoke row; the others (subagent, ask_user…)
    named themselves and showed no argument."""
    return tool_name in TOOL_VIEWS or mcp_parts(tool_name) is not None


def live_parts(tool_name: str, args_text: str) -> tuple[str, str]:
    """The shimmering tool name and the static argument-derived detail.

    The detail is budgeted so the whole header (dot + space + verb + name +
    detail) never exceeds ``HEADER_MAX`` cells, so every tool's header has the
    same max size and the live label does not shrink when the call finishes.
    A tool without a bespoke view names itself, not the anonymous "tool".

    Streaming arguments are read by the same :func:`tool_text.derived` the
    settled row uses, which salvages the still-partial JSON, so the count
    grows as the model types and then stops moving."""
    name = display_name(tool_name)
    detail = ""
    if _has_view(tool_name):
        reads = derived(tool_name, args_text)
        # A read names only its file while streaming: its window is not
        # final until the call settles.
        detail = reads.path if tool_name == "read_file" else reads.detail
    budget = HEADER_MAX - len(name) - 1
    if budget < 1:
        return name, ""
    return name, _shorten(detail, budget) if detail else detail


def _settled_detail(tool_name: str, reads: Derived) -> Text | None:
    """The dimmed detail: a write or an edit shows its counts in the diff
    colours, everything else is muted."""
    if not reads.detail:
        return None
    if tool_name in ("write_file", "edit_file") and reads.path \
            and reads.detail != reads.path:
        return _counts_detail(
            reads.additions,
            None if tool_name == "write_file" else reads.deletions,
            reads.path,
        )
    return _muted(reads.detail)


def summary_text(call: ToolCallView) -> Text:
    """Settled one-line summary after the status verb."""
    if call.status is not ToolPhase.CALL_SUCCEEDED:
        return Text(call.name)
    text = Text(display_name(call.name))
    detail = (
        _settled_detail(call.name, derived(call.name, call.args))
        if _has_view(call.name) else None
    )
    if detail is not None:
        budget = HEADER_MAX - len(text.plain) - 1
        if budget < 1:
            return text
        detail = detail.copy()
        detail.truncate(budget, overflow="ellipsis")
        text.append(" ")
        text.append_text(detail)
    return text


def body_renderable(call: ToolCallView) -> RenderableType:
    if mcp_parts(call.name):
        return _mcp_body(call)
    return TOOL_VIEWS.get(call.name, _plain_body)(call)
