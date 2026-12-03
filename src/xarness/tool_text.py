"""Plain-text tool-call presentation: the one implementation of "what a
tool call looks like on one line".

Dependency-free (no Rich, no Textual), so ``conversation.ToolCall`` and the
protocol views can carry the derived fields and a client renders them instead
of re-implementing the counting. Everything here also tolerates *partial*
arguments JSON: while a call's arguments stream in, ``json.loads`` fails but
the strings can already be salvaged, which is what the TUI's live label needs.
"""

from __future__ import annotations

import difflib
import json
import re
from typing import NamedTuple


def shorten(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def json_tool_args(args_text: str) -> dict:
    """Best-effort parse of a tool call's streamed arguments JSON."""
    try:
        parsed = json.loads(args_text)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def partial_strings(args_text: str, key: str, unescape: bool = False) -> list[str]:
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


def partial_string(args_text: str, key: str, unescape: bool = False) -> str | None:
    """Best-effort extraction of a still-streaming string argument."""
    values = partial_strings(args_text, key, unescape=unescape)
    return values[0] if values else None


def line_count(text: str) -> int:
    return text.count("\n") + (0 if text.endswith("\n") else 1) if text else 0


def path_arg(args_text: str) -> str:
    value = json_tool_args(args_text).get("path")
    if isinstance(value, str):
        return value
    return partial_string(args_text, "path") or ""


def command_arg(args_text: str, unescape: bool = True) -> str:
    args = json_tool_args(args_text)
    value = args.get("command")
    if isinstance(value, str):
        return value
    return partial_string(args_text, "command", unescape=unescape) or ""


def write_loc(args_text: str) -> int | None:
    content = json_tool_args(args_text).get("content")
    if isinstance(content, str):
        return line_count(content)
    raw = partial_string(args_text, "content")
    return None if raw is None else line_count(raw.replace("\\\\", "").replace("\\n", "\n"))


def edit_totals(args_text: str) -> tuple[int, int] | None:
    """The ``+adds -dels`` one call's edits make, or None when nothing is
    countable yet. The same ``difflib`` count git and the TUI use, so a row
    cannot show two different numbers."""
    args = json_tool_args(args_text)
    edits = args.get("edits")
    if not isinstance(edits, list):
        old, new = args.get("old_string"), args.get("new_string")
        if not isinstance(old, str) or not old:
            # Still streaming: JSON.parse can't see the array yet. Salvage
            # every old/new string so the live label counts as it grows.
            olds = partial_strings(args_text, "old_string", unescape=True)
            if not olds:
                return None
            news = partial_strings(args_text, "new_string", unescape=True)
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


def arg_detail(args_text: str) -> str:
    """A short, human argument for the one-line row.

    Common MCP tools name a file/query/url first; otherwise fall back to the
    compact JSON. Still-streaming JSON is salvaged for those same keys so the
    live row fills in as the model types."""
    args = json_tool_args(args_text)
    for key in (
        "path", "file_path", "filename", "query", "url", "pattern",
        "command", "name", "prompt", "message",
    ):
        value = args.get(key) or partial_string(args_text, key, unescape=True)
        if isinstance(value, str) and value:
            return " ".join(value.split())
    try:
        return json.dumps(args, ensure_ascii=False) if args else ""
    except (TypeError, ValueError):
        return ""


def bash_line(args_text: str) -> str:
    """The command as one line, shared by the live and settled labels.

    Not ``splitlines()[0]``: a command that opens with a blank line or spans
    several lines would otherwise render as a bare "Running run_bash" while
    it executes, only naming the command after it settled."""
    return " ".join(command_arg(args_text).split())


# -- the derived reads a client renders ------------------------------------


class Derived(NamedTuple):
    """One tool call's row reads, from one parse and one diff count.

    ``path`` is the file a counted row (a write or an edit) names, kept
    apart from ``detail`` so a client can style the counts and the path
    differently without re-parsing the arguments."""

    detail: str
    additions: int
    deletions: int
    path: str = ""


def derived(tool_name: str, args_text: str) -> Derived:
    """The one-line detail and +/− counts a row shows, parsed once.

    ``+N path`` for a write, ``+A -D path`` for an edit, the command for
    bash, the path (and window) for a read, and the first meaningful
    argument otherwise (an MCP tool, a subagent prompt)."""
    if tool_name == "write_file":
        path, loc = path_arg(args_text), write_loc(args_text)
        detail = " ".join(
            p for p in (f"+{loc}" if loc is not None else "", path) if p)
        return Derived(detail, loc or 0, 0, path)
    if tool_name == "edit_file":
        path = path_arg(args_text)
        adds, dels = edit_totals(args_text) or (0, 0)
        counts = f"+{adds} -{dels}" if adds or dels else ""
        return Derived(" ".join(p for p in (counts, path) if p), adds, dels,
                       path)
    if tool_name == "read_file":
        path, args = path_arg(args_text), json_tool_args(args_text)
        ranges = [
            f"{key}={args[key]}" for key in ("start_line", "end_line")
            if args.get(key) is not None
        ]
        detail = f"{path} [{', '.join(ranges)}]" if ranges else path
        return Derived(detail.strip(), 0, 0, path)
    if tool_name == "run_bash":
        return Derived(bash_line(args_text), 0, 0)
    return Derived(arg_detail(args_text), 0, 0)
