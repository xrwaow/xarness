"""Tool registry and the built-in tools.

read_file/write_file/edit_file/run_bash execute inside a bwrap sandbox (see
sandbox.py) scoped to one workspace directory. run_bash uses a persistent
SandboxSession so shell state survives across calls within one chat.

Plan mode exposes read_file plus run_bash against a read-only workspace
mount; write mode exposes read_file plus the editing tools (write_file,
edit_file). When plan mode runs on the host (no container) there is no
read-only mount to enforce a shell with, so run_bash is absent and the
read-only search tools (grep, glob) take its place. ask_user is available in
both modes, and subagent in both modes when the caller can start one.

A tool whose text names the machine it runs on is described by the factory
that builds it, which is handed the sandbox the tool will run against — so
the model is never told about a container that is not there, or the other way
around (see :func:`_make_run_bash_tool`).

Every tool declares a pydantic args model: the JSON schema for the provider
is generated from it, and :meth:`ToolRegistry.call` validates the call's
arguments with it in one place — so handlers read ``args.x`` (typed, with
defaults applied) instead of re-checking types.
"""

from __future__ import annotations

import copy
import difflib
import json
import re
import stat
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .conversation import AskQuestion, ToolResult, Usage
from .file_search import (
    MAX_GLOB_RESULTS,
    MAX_GREP_MATCHES,
    glob_files,
    grep_files,
)
from .gitwork import TEXT_PROBE_BYTES, UTF16_BOMS, looks_binary
from .mcp import McpManager, McpToolMeta
from .mcp_schema import (
    McpSchema,
    build as build_mcp_schema,
    render_validation,
)
from .repl import ReplSession, SkillError, SkillHandler
from .sandbox import (
    DEFAULT_TIMEOUT,
    SandboxConfig,
    SandboxSession,
    run_in_sandbox,
)
from .surface import REPL, clamp_interface, is_native


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    args_model: "type[BaseModel]"
    handler: "Callable[[BaseModel], Awaitable[ToolResult]]"
    # The provider-facing JSON schema, computed once at construction (it is
    # immutable; regenerating it per tool per round was pure waste).
    schema: dict[str, Any] = field(default_factory=dict)
    # Where the tool came from: "builtin" for the harness's own tools, or
    # the MCP server's name. The UI groups by it; the model never sees it.
    source: str = "builtin"
    # The kernel function name when it differs from the provider tool name
    # (``run_bash`` is ``bash()`` in a cell). Defaults to ``name``.
    kernel_name: str = ""
    # A non-ok result raises in the kernel (a refusal the cell must see).
    # ``run_bash`` is the exception: a non-zero exit is ordinary output.
    raises_in_kernel: bool = True
    # MCP only: the derived args/schema object, so validation errors can be
    # rewritten into parameter/type language (see mcp_schema.render_validation).
    error_schema: McpSchema | None = None

    def __post_init__(self) -> None:
        """Derive the provider schema from the args model.

        Here (not in the registry) so every Tool has one — the decorator and
        a hand-built Tool produce the same shape."""
        if not self.schema:
            self.schema = ToolRegistry._schema_of(self)


def tool(name: str, description: str, args_model: "type[BaseModel]") -> Callable:
    """Decorator: pair an async handler with its pydantic args model.

    The provider-facing JSON schema is generated from the model, and the
    registry validates each call's arguments with it, so the handler
    receives typed, defaulted fields instead of a raw dict."""

    def deco(handler):
        return Tool(
            name=name, description=description,
            args_model=args_model, handler=handler,
        )

    return deco


# Per-tool cap on the text sent back to the model (config key
# "tool_output_limit"). Applies to every tool via ToolRegistry.call.
DEFAULT_OUTPUT_LIMIT = 32768


def _truncate_output(text: str, limit: int) -> str:
    """Head + tail with the middle elided: for a failing test run the tail
    is the interesting part, for a big listing the head is."""
    if len(text) <= limit:
        return text
    marker = (
        f"\n[... {len(text) - limit} chars elided (limit {limit}); narrow the "
        "command or read a range ...]\n"
    )
    if len(marker) >= limit:
        return marker[:limit]
    keep = limit - len(marker)
    head = keep * 2 // 3
    return text[:head] + marker + text[-keep + head:]


def _ok(content: str) -> ToolResult:
    return ToolResult(status="ok", content=content)


def _bad(error: str) -> ToolResult:
    """An argument error: the model should retry with valid arguments."""
    return ToolResult(status="parse_error", content=error)


def _denied(error: str) -> ToolResult:
    """A refusal: the arguments were well formed, the path or the file is
    something this tool will not do (``_bad`` is for arguments that did not
    validate)."""
    return ToolResult(status="error", content=error)


# What any text-only tool offers instead, whatever it was asked for: reads
# and writes both go through run_bash.
_RUN_BASH_INSTEAD = (
    " Use run_bash instead (e.g. `xxd <file> | head` or `base64 <file>` to "
    "read; `printf`, `base64 -d` or `xxd -r -p` to write)."
)


def _refuse_unrepresentable(
    sandbox: SandboxConfig, path: str, target: str, consequence: str,
) -> ToolResult | None:
    """Refuse a text-only tool a target it cannot carry: a directory or a
    file whose bytes are not UTF-8 text. ``consequence`` finishes the
    sentence for the tool that asked.

    The file is classified from the host, one open and one read: binary as
    :func:`gitwork.looks_binary` decides it (the same test that keeps the
    file out of /diff), or a UTF-16 BOM, which that probe exempts so git
    tracks such files as text but a text tool still cannot edit, or bytes
    that do not decode within the window ``read_file`` can show.

    None when the target is fine, missing (write_file creates it), or
    invisible from the host (the container mounts something this process
    cannot map): the tool then behaves as if this check did not exist."""
    host = sandbox.host_path(target)
    if host is None:
        return None
    try:
        info = host.stat()
    except OSError:
        return None
    shown = path or "."
    if stat.S_ISDIR(info.st_mode):
        return _denied(f"{shown} is a directory, not a file")
    if not stat.S_ISREG(info.st_mode):
        return None  # fifo, device: the shell reports what it is
    try:
        with open(host, "rb") as fh:
            head = fh.read(TEXT_PROBE_BYTES)
            reason = None
            if head.startswith(UTF16_BOMS):
                reason = "is UTF-16 — binary as far as these tools are concerned"
            elif looks_binary(head):
                reason = "is a binary file"
            else:
                try:
                    (head + fh.read(READ_CAP - len(head))).decode()
                except UnicodeDecodeError:
                    reason = "is not valid UTF-8 — some bytes cannot be shown as text"
    except OSError:
        return None
    if reason is None:
        return None
    size = info.st_size
    for unit, scale in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if size >= scale:
            note = (f"{size // scale} {unit}" if size % scale == 0
                    else f"{size / scale:.1f} {unit}")
            break
    else:
        note = f"{size} bytes"
    return _denied(
        f"{shown} {reason} ({note}): {consequence}{_RUN_BASH_INSTEAD}"
    )


# ----------------------------------------------------------------------
# per-tool argument models (schema + validation in one place)


class _ToolArgs(BaseModel):
    """Base for tool arguments: unknown keys are IGNORED (a model emitting a
    stray key must not fail the call — the schema does not advertise
    ``additionalProperties: false`` either), and models emitting digit
    strings for integers are handled by pydantic's lax coercion."""

    model_config = ConfigDict(extra="ignore")


class ReadFileArgs(_ToolArgs):
    path: str
    start_line: int | None = Field(
        default=None,
        description="1-based first line to read (omit to start at line 1)")
    end_line: int | None = Field(
        default=None,
        description="1-based last line to read, inclusive (omit to read to EOF)")


class WriteFileArgs(_ToolArgs):
    path: str
    content: str = Field(description="the full new file contents")


class EditSpec(_ToolArgs):
    old_string: str = Field(description="the exact text to replace")
    new_string: str = Field(description="the replacement text")
    replace_all: bool = Field(
        default=False,
        description="replace every occurrence (default: the old_string must be unique)")


class EditFileArgs(_ToolArgs):
    path: str
    edits: list[EditSpec] = Field(
        description="replacements to apply, in order (all or nothing)")


class RunBashArgs(_ToolArgs):
    command: str
    timeout_seconds: int | None = Field(
        default=None, ge=1,
        description="kill the command after this many seconds; on timeout the "
                    "shell is restarted and the output so far is returned")


class ReplArgs(_ToolArgs):
    """One Python cell for the persistent kernel."""

    code: str = Field(
        description="Python source to execute in the session's persistent "
                    "kernel")
    timeout_seconds: int | None = Field(
        default=None, ge=1,
        description="kill and restart the kernel after this many seconds; the "
                    "output so far is returned and variables are lost")


class GlobArgs(_ToolArgs):
    pattern: str = Field(
        description="glob to match, e.g. '*.py' (a bare name matches at any "
                    "depth) or 'pkg/**/*.py' ('**' crosses directories)")
    path: str = Field(
        default=".",
        description="directory to search, workspace-relative (default: the root)")


class GrepArgs(_ToolArgs):
    pattern: str = Field(
        description="Python regular expression matched against each line")
    path: str = Field(
        default=".",
        description="file or directory to search, workspace-relative (default: the root)")
    glob: str | None = Field(
        default=None,
        description="only search files matching this glob, e.g. '*.py'")
    case_sensitive: bool = Field(
        default=True, description="match case (default: true)")
    max_results: int = Field(
        default=MAX_GREP_MATCHES, ge=1, le=1000,
        description="stop after this many matching lines")


class AskUserArgs(_ToolArgs):
    questions: list[AskQuestion] = Field(description="the questions to ask")


class SubagentArgs(_ToolArgs):
    prompt: str = Field(
        description="the whole task, as one self-contained message; the subagent "
                    "has no access to this conversation")
    mode: Literal["plan", "write"] = Field(
        default="write",
        description="'plan' explores read-only, 'write' may edit files in the "
                    "shared workspace")


class PlanSubagentArgs(SubagentArgs):
    """A plan-mode agent's variant: defaulting to a plan child, since it can
    never start a write one (the handler refuses, see _make_subagent_tool)."""

    mode: Literal["plan", "write"] = Field(
        default="plan", description="'plan' explores read-only")


# Output sink for the call in flight: registry.call sets it around the
# handler await, run_bash forwards streamed shell lines to it so the TUI can
# show live output while the command runs.
_output_sink: ContextVar[Callable[[str], None] | None] = ContextVar(
    "tool_output_sink", default=None
)

# The registry's output cap during the call in flight. read_file sizes its
# line window to it, so a long range is not later spliced head/tail by
# _truncate_output (which would contradict its own "[showing lines …]" footer).
_output_limit: ContextVar[int | None] = ContextVar(
    "tool_output_limit", default=None
)

# Usage sink for the call in flight (a subagent reports its child's spend).
_usage_sink: ContextVar[Callable[[Usage], None] | None] = ContextVar(
    "tool_usage_sink", default=None
)


def report_tool_usage(usage: Usage) -> None:
    """Report spend for the tool call running in this context (a no-op outside)."""
    if (sink := _usage_sink.get()) is not None:
        sink(usage)


def _exec_error(result, fallback: str) -> ToolResult:
    return _denied(result.stderr.strip() or fallback)


# ----------------------------------------------------------------------
# argument validation


@dataclass(slots=True)
class ToolRegistry:
    """Named tool set exposed to the model.

    ``max_output_chars`` caps the text of every tool result before it goes
    on the wire (see _truncate_output); set from the config's
    "tool_output_limit". It is also published to the running handler as
    ``_output_limit`` so a tool that returns structured line ranges
    (read_file) can size itself to the cap instead of being cut mid-way.
    """

    max_output_chars: int = DEFAULT_OUTPUT_LIMIT
    _tools: dict[str, Tool] = field(default_factory=dict)

    @staticmethod
    def _flatten_schema(node: Any, defs: dict[str, Any]) -> Any:
        """Make a JSON schema palatable to small local servers.

        llama.cpp and older vLLM reject ``anyOf: [..., null]``, ``$defs``
        and ``$ref``. Optional fields become their plain type (null is
        optional, not a type), and ``$ref``s are inlined — tool argument
        models are tiny, so duplication is harmless. ``title``s are dropped
        at every level: noise for the model, and otherwise two identical
        nested shapes differ by the pydantic class name."""
        if isinstance(node, list):
            return [ToolRegistry._flatten_schema(item, defs) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            ref = node.pop("$ref")
            target = defs.get(ref.rsplit("/", 1)[-1], {})
            merged = {
                k: ToolRegistry._flatten_schema(v, defs)
                for k, v in {**target, **node}.items()
            }
            merged.pop("title", None)
            return merged
        if "anyOf" in node and len(node["anyOf"]) > 1:
            variants = [v for v in node["anyOf"] if v.get("type") != "null"]
            rest = {k: v for k, v in node.items() if k != "anyOf"}
            if len(variants) == 1:
                # Optional single type: flatten to that type, keeping the
                # other keys (default, description, …).
                return ToolRegistry._flatten_schema({**variants[0], **rest}, defs)
            return ToolRegistry._flatten_schema({**node, "anyOf": variants}, defs)
        return {
            k: ToolRegistry._flatten_schema(v, defs)
            for k, v in node.items() if k not in ("$defs", "title")
        }

    @staticmethod
    def _schema_of(tool: Tool) -> dict[str, Any]:
        """The provider-facing ``parameters`` object for one tool.

        Generated from the args model and flattened for local servers (see
        :meth:`_flatten_schema`, which also drops every ``title``)."""
        schema = tool.args_model.model_json_schema()
        defs = schema.pop("$defs", {})
        return ToolRegistry._flatten_schema(schema, defs)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def tools(self) -> list[Tool]:
        """The registered tools, in registration order."""
        return list(self._tools.values())

    def schema(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.schema,
                },
            }
            for tool in self._tools.values()
        ]

    async def call(
        self,
        name: str,
        arguments_json: str,
        output_sink: Callable[[str], None] | None = None,
        usage_sink: Callable[[Usage], None] | None = None,
    ) -> ToolResult:
        """Execute one call. ``output_sink`` streams live output (run_bash);
        ``usage_sink`` gets spend reports from a self-running tool (subagent)."""
        tool = self._tools.get(name)
        if tool is None:
            return _denied(f"unknown tool '{name}'")
        try:
            args = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError as exc:
            return ToolResult(status="parse_error", content=f"invalid arguments JSON: {exc}")
        if not isinstance(args, dict):
            return _bad(
                f"invalid arguments JSON: expected an object, got {type(args).__name__}"
            )
        try:
            args = tool.args_model.model_validate(args)
        except ValidationError as exc:
            if tool.error_schema is not None:
                return _bad(render_validation(exc, tool.error_schema))
            return _bad("; ".join(_validation_error(e) for e in exc.errors()))
        try:
            token = _output_sink.set(output_sink)
            limit_token = _output_limit.set(self.max_output_chars)
            usage_token = _usage_sink.set(usage_sink)
            try:
                result = await tool.handler(args)
            finally:
                _usage_sink.reset(usage_token)
                _output_limit.reset(limit_token)
                _output_sink.reset(token)
        except Exception as exc:
            result = _denied(f"{type(exc).__name__}: {exc}")
        result = result._replace(
            content=_truncate_output(result.content, self.max_output_chars),
        )
        return result


def _validation_error(error: dict[str, Any]) -> str:
    """One pydantic ValidationError entry as a short, model-readable line:
    ``path.start_line: Input should be a valid integer``."""
    loc = ".".join(str(part) for part in error.get("loc", ()))
    message = error.get("msg", "invalid value")
    return f"{loc}: {message}" if loc else message


# ----------------------------------------------------------------------
# read_file

# Files larger than this return a structural outline instead of contents
# (unless the call passes explicit line numbers).
OUTLINE_THRESHOLD = 500
# Upper bound on lines returned by one ranged read.
MAX_READ_LINES = 2000
# Upper bound on bytes fetched for a non-ranged read (outline / whole file).
# Well above any real source file; a larger one is read by range instead.
READ_CAP = 4 * 1024 * 1024
# Lines of a large, non-Python file shown when no range is given.
PREVIEW_LINES = 200


def _python_outline(source: str) -> str | None:
    """One line per class/def with its 1-based line range, methods indented.

    Returns None for non-Python (or symbol-less) files, so the caller can
    fall back to a plain truncated preview.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    lines: list[str] = []

    def walk(node: ast.AST, depth: int) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                lines.append(f"{' ' * depth}class {child.name} [L{child.lineno}-{child.end_lineno}]")
                walk(child, depth + 1)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                keyword = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                lines.append(
                    f"{' ' * depth}{keyword} {child.name} [L{child.lineno}-{child.end_lineno}]"
                )
                walk(child, depth + 1)

    walk(tree, 0)
    return "\n".join(lines) if lines else None


def _line_window(
    lines: list[str], start: int, end: int, total: int, limit: int | None,
) -> str:
    """Join a file's ``lines`` (its ``start..end`` slice, 1-based), keeping
    the longest whole-line prefix that fits ``limit`` — contiguously, so
    read_file never hands back a head/tail splice with a hole in it — and
    say in the footer where to resume."""
    def render(kept: int) -> str:
        last = start + kept - 1
        if not kept or last >= total:  # nothing left over: plain contents
            return "".join(lines[:kept])
        note = "" if last >= end else f"; output limit reached — continue from line {last + 1}"
        return "".join(lines[:kept]) + f"\n[showing lines {start}-{last} of {total}{note}]"

    text = render(len(lines))
    if limit is None or len(text) <= limit:
        return text
    # The longest whole-line prefix of the contents that fits the budget:
    # cut at the last newline inside it (never mid-line), then count the
    # lines kept.
    contents = "".join(lines)
    kept = contents[:contents.rfind("\n", 0, limit) + 1].count("\n")
    if kept <= 0:
        # A lone line longer than the whole budget: let _truncate_output cut it.
        return render(1)
    # The footer the cut introduces must fit too.
    while kept > 1 and len(render(kept)) > limit:
        kept -= 1
    return render(kept)


def _make_read_tool(sandbox: SandboxConfig, default_timeout: float) -> Tool:
    # What the workspace root is, and what an absolute path can reach, differ
    # per environment; the rest of the description holds either way.
    root, reach = (
        (" (/workspace)", "e.g. /cache/...") if sandbox.use_sandbox
        else (", which is your project directory", "e.g. the user's home directory")
    )

    @tool(
        "read_file",
        "Read a file's contents. Paths are relative to the workspace root"
        f"{root}. Absolute paths are accepted for reads outside it ({reach}). "
        f"With no range, files over {OUTLINE_THRESHOLD} lines return an outline "
        "(class/def signatures with line ranges for Python, the first "
        f"{PREVIEW_LINES} lines otherwise) instead of the full contents; pass "
        "start_line and/or end_line to read a section of any file, however "
        "large.",
        ReadFileArgs,
    )
    async def read_file(args: ReadFileArgs) -> ToolResult:
        path, error = sandbox.normalize_tool_path(args.path)
        if error is not None:
            return _denied(error)
        target = sandbox.tool_path(path)

        if refusal := _refuse_unrepresentable(
            sandbox, path, target,
            "read_file returns text, so it cannot show these bytes.",
        ):
            return refusal

        start = args.start_line
        end = args.end_line
        ranged = start is not None or end is not None
        start = start or 1
        if start < 1:
            return _bad("start_line is 1-based")

        if ranged:
            # One shell: total line count (awk counts a last line without a
            # trailing newline) followed by the slice.
            command = [
                "sh", "-c",
                'n=$(awk \'END{print NR}\' "$1"); printf "%d\\n" "$n"; '
                'sed -n "${2},${3}p" -- "$1"',
                "read", target, str(start), str(end if end is not None else 10**9),
            ]
        else:
            command = ["head", "-c", str(READ_CAP), "--", target]
        result = await run_in_sandbox(sandbox, command, timeout=default_timeout)
        if result.exit_code != 0:
            return _exec_error(result, "read failed")
        if ranged:
            first_nl = result.stdout.find("\n")
            try:
                total_lines = int(result.stdout[:first_nl].strip())
            except ValueError:
                return _denied(f"could not count lines in {path}")
            contents = result.stdout[first_nl + 1:]
            if end is None or end > total_lines:
                end = total_lines
            if start > total_lines:
                return _bad(f"start_line {start} is past the end of the file ({total_lines} lines)")
            if end < start:
                return _bad(f"end_line ({end}) is before start_line ({start})")
            if end - start + 1 > MAX_READ_LINES:
                end = start + MAX_READ_LINES - 1
            # keepends: preserve the exact trailing-newline behavior of sed.
            return _ok(_line_window(
                contents.splitlines(keepends=True)[: end - start + 1],
                start, end, total_lines, _output_limit.get(),
            ))

        contents = result.stdout
        truncated = len(contents.encode(errors="replace")) >= READ_CAP
        total_lines = contents.count("\n") + (0 if not contents or contents.endswith("\n") else 1)
        if not truncated and total_lines <= OUTLINE_THRESHOLD:
            # A full read is just the 1..total_lines range: under the output
            # cap it must still come back contiguous, not spliced.
            return _ok(_line_window(
                contents.splitlines(keepends=True),
                1, total_lines, total_lines, _output_limit.get(),
            ))
        return _outline_result(path, total_lines, contents, truncated)

    return read_file


def _outline_result(path: str, total_lines: int, contents: str, truncated: bool) -> ToolResult:
    """Outline (Python) or preview (anything else) of a large file."""
    if truncated:
        return _ok((
            f"[this file is larger than {READ_CAP // (1024 * 1024)} MiB, so only "
            "its first part was read; pass start_line/end_line to read specific "
            "sections]\n"
            f"{_preview(contents)}"
        ))
    outline = _python_outline(contents) if path.lower().endswith(".py") else None
    if outline is None:
        return _ok((
            f"[showing lines 1-{min(PREVIEW_LINES, total_lines)} of {total_lines}; this "
            "file is too large to read all at once and has no outline — pass "
            "start_line/end_line to read specific sections]\n"
            f"{_preview(contents)}"
        ))
    return _ok((
        "File outline retrieved. This file is too large to read all at once, so "
        "the outline below shows the file's structure with line numbers.\n"
        "\n"
        "IMPORTANT: Do NOT retry this call without line numbers - you will get "
        "the same outline.\n"
        "Instead, use the line numbers below to read specific sections by calling "
        "this tool again with start_line and end_line parameters.\n"
        "\n"
        f"# File outline for {path}\n"
        "\n"
        f"{outline}\n"
        "\n"
        "NEXT STEPS: To read a specific symbol's implementation, call read_file "
        "with the same path plus start_line and end_line from the outline above.\n"
        "For example, to read a function shown as [L100-150], use start_line: 100 "
        "and end_line: 150."
    ))


def _preview(contents: str) -> str:
    lines = contents.splitlines()[:PREVIEW_LINES]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------
# write_file


def _make_write_tool(sandbox: SandboxConfig, default_timeout: float) -> Tool:
    @tool(
        "write_file",
        "Create a new file or overwrite an existing one with completely new "
        "contents (parent directories are created as needed). Prefer "
        "edit_file for changing part of an existing file. Paths are relative "
        "to the workspace root; an absolute path inside the workspace is "
        "accepted too.",
        WriteFileArgs,
    )
    async def write_file(args: WriteFileArgs) -> ToolResult:
        content = args.content
        path, error = sandbox.normalize_tool_path(args.path, write=True)
        if error is not None:
            return _denied(error)

        target = sandbox.tool_path(path)
        if refusal := _refuse_unrepresentable(
            sandbox, path, target,
            "write_file writes text and would replace these bytes.",
        ):
            return refusal
        # One bwrap spawn, not two: report whether the file existed before
        # ("created" vs "overwrote") and write it in the same shell. The
        # content travels on stdin (tee), so no quoting issues.
        result = await run_in_sandbox(
            sandbox,
            ["sh", "-c",
             'mkdir -p -- "$(dirname -- "$1")" && '
             '{ if [ -e "$1" ]; then echo existing; else echo new; fi; '
             'tee -- "$1" >/dev/null; }',
             "write_file", target],
            timeout=default_timeout,
            input_bytes=content.encode(),
        )
        if result.exit_code != 0:
            return _exec_error(result, "write failed")
        verb = "overwrote" if result.stdout.startswith("existing") else "created"
        return _ok(f"{verb} {path} ({len(content.encode())} bytes)")

    return write_file


# ----------------------------------------------------------------------
# edit_file

# Upper bound on the diff lines echoed back by edit_file.
_MAX_EDIT_DIFF_LINES = 400


class _EditError(Exception):
    """One edit in a batch did not match; nothing was written."""


def _apply_edits(current: str, edits: "list[EditSpec]") -> str:
    """Apply every edit in order, or raise: the batch is all-or-nothing.

    Each edit is matched against the text the previous ones produced (so a
    later edit can target an earlier edit's result), and must match exactly
    once unless ``replace_all`` is set.
    """
    updated = current
    for index, edit in enumerate(edits, 1):
        where = f"edit {index}" if len(edits) > 1 else "old_string"
        occurrences = updated.count(edit.old_string)
        if occurrences == 0:
            raise _EditError(f"{where}: old_string not found in file")
        if occurrences > 1 and not edit.replace_all:
            # Say *where* the flag goes: `extra="ignore"` silently swallows
            # a replace_all passed at the top level, and the old wording sent
            # the model looking for an option the schema did not have.
            raise _EditError(
                f"{where}: old_string is not unique ({occurrences} matches); "
                "include more surrounding context, or set \"replace_all\": "
                "true on that edit"
            )
        updated = updated.replace(
            edit.old_string, edit.new_string,
            occurrences if edit.replace_all else 1,
        )
    return updated


def _format_edit_diff(path: str, before: str, after: str) -> str:
    """Git-style unified diff of one edit call's changes.

    Returned as the tool's output so both the model (to verify what it
    actually changed) and the TUI (expanding the tool block) can see the
    changed lines rather than just an "applied" acknowledgement.
    """
    # keepends distinguishes "x" from "x\n" (newline-only edits).
    lines = list(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
            lineterm="",
        )
    )
    if not lines:
        return "(no textual change)"
    if len(lines) > _MAX_EDIT_DIFF_LINES:
        lines = lines[:_MAX_EDIT_DIFF_LINES] + [
            f"\n[... diff truncated at {_MAX_EDIT_DIFF_LINES} lines]"
        ]
    # ``lineterm=""`` keeps content line endings intact, but leaves the
    # ``---``/``+++``/``@@`` headers without one. Normalise every element to
    # its own line, or the parser cannot see the hunk at all (and renders
    # an empty body for edit_file).
    diff = "\n".join(line.rstrip("\n") for line in lines)
    return f"diff --git a/{path} b/{path}\n" + diff.rstrip("\n") + "\n"


def _make_edit_tool(sandbox: SandboxConfig, default_timeout: float) -> Tool:
    @tool(
        "edit_file",
        "Edit an existing file by replacing exact strings with new text. Pass "
        "'edits': a list of {old_string, new_string, replace_all?} "
        "replacements, applied in "
        "order — batch every change you want to make to the same file into one "
        "call. Each old_string must appear exactly once (set \"replace_all\": "
        "true in that edit to replace every occurrence, e.g. for a rename), "
        "and must match "
        "the file exactly: include a few surrounding lines to disambiguate. "
        "The batch is all-or-nothing — if any edit fails, nothing is written "
        "and the error identifies the offending edit (e.g. `edit 2: old_string "
        "not found in file`). The result includes a diff of what "
        "changed. Use write_file to create a file or replace its whole "
        "contents; use run_bash on non-UTF-8 files. Paths are relative to "
        "the workspace root; an absolute path inside the workspace is "
        "accepted too.",
        EditFileArgs,
    )
    async def edit_file(args: EditFileArgs) -> ToolResult:
        path, error = sandbox.normalize_tool_path(args.path, write=True)
        if error is not None:
            return _denied(error)

        edits = args.edits
        if not edits:
            return _bad("'edits' must be a non-empty list")
        for index, edit in enumerate(edits, 1):
            if not edit.old_string:
                return _bad(f"edit {index} needs a non-empty 'old_string'")

        target = sandbox.tool_path(path)
        if refusal := _refuse_unrepresentable(
            sandbox, path, target,
            "edit_file replaces text and cannot edit these bytes.",
        ):
            return refusal

        read_result = await run_in_sandbox(
            sandbox, ["cat", "--", target], timeout=default_timeout)
        if read_result.exit_code != 0:
            return _exec_error(read_result, "read failed")
        current = read_result.stdout
        if "\ufffd" in current:
            # Backstop: run_in_sandbox decodes with errors="replace" and
            # writing that back would bake U+FFFD into the user's file. The
            # probe above already refused a non-UTF-8 file; this catches one
            # that changed between the probe and this read.
            return _denied(
                f"{path} is not valid UTF-8; edit it with run_bash instead")

        try:
            updated = _apply_edits(current, edits)
        except _EditError as exc:
            return _denied(str(exc))

        write_result = await run_in_sandbox(
            sandbox,
            ["sh", "-c", 'tee -- "$1" >/dev/null', "edit_file", target],
            input_bytes=updated.encode(), timeout=default_timeout,
        )
        if write_result.exit_code != 0:
            return _exec_error(write_result, "write failed")
        plural = "edit" if len(edits) == 1 else f"{len(edits)} edits"
        return _ok(f"applied {plural} to {path}\n{_format_edit_diff(path, current, updated)}")

    return edit_file


# ----------------------------------------------------------------------
# run_bash


def _make_run_bash_tool(session: SandboxSession) -> Tool:
    # Which machine the command lands on is the one thing the model must not
    # get wrong; the rest of the description holds in both environments.
    where = (
        "inside the sandboxed workspace, as /bin/sh. "
        if session.config.use_sandbox
        else "on the host, as /bin/sh: it runs directly in the user's project, "
        "on the user's machine, with the user's own permissions. "
    )

    # Where the shell comes up, and that it stays there across calls: an
    # agent cannot see its cwd, so it `cd`s to the root before every command
    # unless the description says it is already there.
    root = session.config.tool_root

    @tool(
        "run_bash",
        "Run a shell command " + where +
        f"The shell starts in {root} and keeps its cwd between calls — a "
        "timeout, a mode switch, or a command that ends the shell itself "
        "(`exit`, `kill $$`) restarts it, and the result says so when cwd "
        "or exported variables were lost that way. Exported variables stick "
        "the same way. "
        f"Commands are killed after {int(session.default_timeout)}s unless "
        "timeout_seconds says otherwise. "
        "The command's stdin is /dev/null, so interactive commands read EOF "
        "instead of hanging. The command runs as one shell string, so the exit "
        "code is the last stage's alone — a `grep` with no match or a `test "
        "-f` on a missing file fails despite earlier steps succeeding, and "
        "piping into `tail` or `head` reports 0 even when the command before "
        "it failed. Every result ends with an `[exit N]` status line.",
        RunBashArgs,
    )
    async def run_bash(args: RunBashArgs) -> ToolResult:
        return await _run_shell(
            session, args.command, on_output=_output_sink.get(),
            timeout=args.timeout_seconds)

    # ``bash()`` in a cell, ``run_bash`` as a provider tool. A non-zero exit
    # is ordinary output (the model reads the [exit N] line), so it does not
    # raise the way a refused file edit does.
    run_bash.kernel_name = "bash"
    run_bash.raises_in_kernel = False
    return run_bash


async def _run_shell(
    session: SandboxSession,
    command: str,
    *,
    on_output: Callable[[str], None] | None = None,
    timeout: float | None = None,
) -> ToolResult:
    """Run one command in the persistent shell and shape the result.

    Shared by the ``run_bash`` tool and the repl interface's ``bash()``
    skill, so both speak the same `[exit N]`/timeout language and one
    behaviour change covers both surfaces."""
    if not command.strip():
        # Whitespace-only would make the persistent-shell group below an
        # empty `{ }`, a syntax error that kills the shell.
        return _bad("'command' is required")
    result = await session.run(command, on_output=on_output, timeout=timeout)
    if result.timed_out:
        label = f" after {timeout}s" if timeout is not None else ""
        return ToolResult(
            status="error",
            content=(
                f"{result.stdout}\n[command timed out{label} (shell "
                "restarted: cwd, exported variables and background jobs are "
                "gone); the rest of the command did not run; the output "
                "above is what it printed before the timeout]"
            ),
        )
    # Status line on every result: empty output plus a non-zero exit is
    # otherwise indistinguishable from success with no output. A failing
    # call keeps its output — the model must see what the command printed.
    output = result.stdout
    if output and not output.endswith("\n"):
        output += "\n"
    if result.restarted:
        # A silent restart is how a model ends up believing it is still in
        # the directory (or holding the exports) of an earlier command.
        output = (
            "[the shell was restarted for this command (it had exited, or the "
            "mounts changed): cwd, exported variables and background jobs "
            "from before are gone]\n" + output
        )
    status_line = f"[exit {result.exit_code}]"
    if result.shell_exited:
        status_line += (
            " [the shell exited here: the command ended it, or a syntax "
            "error aborted it. A new shell starts on the next call, so cwd, "
            "exported variables and background jobs are gone]"
        )
    return ToolResult(
        status="ok" if result.exit_code == 0 else "error",
        content=f"{output}{status_line}",
    )


# ----------------------------------------------------------------------
# repl: three native tools, one persistent Python kernel


def _make_repl_tool(
    repl: ReplSession, sandbox: SandboxConfig | None,
) -> Tool:
    """The one tool the model calls to act.

    Function only: how state persists, what reaches the context and how long
    a cell may run are session facts, so the system prompt owns them (see
    prompts._repl_lines) — a tool description that repeats them drifts."""
    root = sandbox.tool_root if sandbox is not None else "the workspace"
    where = (
        "It runs inside the session's sandbox, next to the workspace."
        if sandbox is not None and sandbox.use_sandbox
        else "It runs directly on the user's machine, in the project directory."
    )

    @tool(
        "repl",
        "Run Python source in this session's persistent kernel. The cwd is "
        f"{root}. {where} Top-level `await` works. The kernel functions "
        "documented in the system prompt are already in the namespace.",
        ReplArgs,
    )
    async def run_repl(args: ReplArgs) -> ToolResult:
        if not args.code.strip():
            return _bad("'code' is required")
        result = await repl.execute(
            args.code, on_output=_output_sink.get(),
            timeout=args.timeout_seconds)
        text = result.text
        if result.restarted and result.status == "ok":
            text = (
                "[the kernel was restarted for this call (a mount change or an "
                "interruption that would not yield): variables and imports "
                "from before are gone]\n" + text
            )
        return ToolResult(
            status="ok" if result.status == "ok" else "error", content=text)

    return run_repl


def _skill_from_tool(tool: Tool) -> SkillHandler:
    """Expose one capability record as a kernel function.

    Validation and the handler are the tool's own — only the transport
    differs (the value goes back to Python instead of the model). Output is
    deliberately not truncated here: a skill's result lives in a variable
    until the cell prints it, and the *printed* text is what the registry
    caps."""

    async def handler(**kwargs: Any) -> str:
        try:
            args = tool.args_model.model_validate(kwargs)
        except ValidationError as exc:
            if tool.error_schema is not None:
                raise SkillError(render_validation(exc, tool.error_schema)) from exc
            raise SkillError(
                "; ".join(_validation_error(e) for e in exc.errors())) from exc
        result = await tool.handler(args)
        if result.status != "ok" and tool.raises_in_kernel:
            raise SkillError(result.content)
        return result.content

    return handler


def build_repl_skills(capabilities: list[Tool]) -> dict[str, SkillHandler]:
    """The host side of the kernel's API: every capability but ``repl``.

    Native tools (``subagent``/``ask_user``) are callable inside a cell too,
    so they are in this table as well. A capability the session may not
    perform is simply absent, and the kernel reports the refusal as an
    ordinary Python exception."""
    return {
        cap.kernel_name or cap.name: _skill_from_tool(cap)
        for cap in capabilities
        if cap.name != "repl"
    }


# ----------------------------------------------------------------------
# grep / glob: the bounded, read-only search a container-free plan mode gets
# instead of run_bash (see file_search.py for the scan itself).


def _make_search_tools(sandbox: SandboxConfig) -> list[Tool]:
    """glob + grep, confined to the workspace: with no mount namespace there
    is nothing else bounding them, and a mistaken ``/`` would walk the user's
    whole home directory. Symlinked parents resolve as for writes (see
    :meth:`SandboxConfig.normalize_tool_path`)."""

    def locate(path: str) -> tuple[str | None, str | None]:
        """(workspace-relative base, error)."""
        norm, error = sandbox.normalize_tool_path(path)
        if error is not None:
            return None, error
        host = sandbox.host_path(norm)
        if host is None:
            return None, f"'{path or '.'}' is not reachable from the workspace"
        try:
            rel = host.resolve().relative_to(sandbox.workspace)
        except ValueError:
            return None, (
                f"'{path}' is outside the workspace ({sandbox.tool_root}); "
                "search stays inside it"
            )
        if not (sandbox.workspace / rel).exists():
            return None, f"no such file or directory: {path}"
        return rel.as_posix() or ".", None

    @tool(
        "glob",
        "Find files by glob pattern. Patterns are matched against paths "
        "relative to `path` (the workspace root by default): a pattern "
        "without '/' matches a file's name at any depth ('*.py'), one with "
        "'/' matches the whole relative path, where '**' crosses directories "
        "('pkg/**/*.py'). Gitignored files are skipped. Returns up to "
        f"{MAX_GLOB_RESULTS} workspace-relative paths, one per line, ready to "
        "pass to read_file.",
        GlobArgs,
    )
    async def glob(args: GlobArgs) -> ToolResult:
        if not args.pattern.strip():
            return _bad("'pattern' is required")
        base, error = locate(args.path)
        if error is not None:
            return _denied(error)
        if not (sandbox.workspace / base).is_dir():
            return _denied(f"{args.path} is not a directory")
        matches, total = await glob_files(sandbox.workspace, base, args.pattern)
        if not matches:
            return _ok(f"no files matched {args.pattern!r} under {args.path}")
        body = "\n".join(matches)
        if total > len(matches):
            body += (
                f"\n[{total} matches; showing the first {len(matches)} — "
                "narrow the pattern or path]"
            )
        return _ok(body)

    @tool(
        "grep",
        "Search file contents with a regular expression. Searches text files "
        "at or under `path` (a file or a directory; the workspace root by "
        "default), skipping gitignored files, binaries and files over 2 MiB. "
        "Returns matching lines as 'workspace-relative-path:line: text'. "
        "Narrow with `glob` (e.g. '*.py') and cap the output with "
        "`max_results`.",
        GrepArgs,
    )
    async def grep(args: GrepArgs) -> ToolResult:
        if not args.pattern:
            return _bad("'pattern' is required")
        base, error = locate(args.path)
        if error is not None:
            return _denied(error)
        try:
            matches, truncated = await grep_files(
                sandbox.workspace, base, args.pattern,
                args.glob, args.case_sensitive, args.max_results,
            )
        except re.error as exc:
            return _bad(f"invalid regular expression: {exc}")
        if not matches:
            return _ok(f"no matches for {args.pattern!r} under {args.path}")
        body = "\n".join(matches)
        if truncated:
            body += (
                f"\n[stopped after {len(matches)} matches — narrow the "
                "pattern, path or glob, or raise max_results]"
            )
        return _ok(body)

    return [glob, grep]


# ----------------------------------------------------------------------
# ask_user


def _answer_text(question: AskQuestion, answers: list[str], index: int) -> str:
    """One answer as text: a number picks the choice it names (a client sends
    the key the user typed, and people type ``4)`` and ``4.`` as readily as
    ``4``), and a missing answer reads as unanswered rather than vanishing
    from the pairing."""
    answer = answers[index].strip() if index < len(answers) else ""
    key = answer.rstrip(").:-").strip()  # a trailing separator is still a pick
    if key.isdigit() and 1 <= int(key) <= len(question.options):
        return question.options[int(key) - 1]
    return answer or "(no answer given)"


def _make_ask_user_tool(
    ask_callback: Callable[[list[AskQuestion]], Awaitable[list[str] | None]],
) -> Tool:
    """ask_user: hand questions to the user and return their answers as the result."""

    @tool(
        "ask_user",
        "Ask the user questions and wait for their answers. Use when you "
        "need a decision, a missing detail, or confirmation. Each item in "
        "'questions' is one self-contained question. Put its choices in that "
        "question's 'options' field, not as separate items; omit 'options' "
        "for an open question. The user may always write their own answer "
        "instead of picking one.",
        AskUserArgs,
    )
    async def ask_user(args: AskUserArgs) -> ToolResult:
        questions = [q for q in args.questions if q.question.strip()]
        if not questions:
            return _bad("'questions' must be a non-empty list")
        answers = await ask_callback(questions)
        if answers is None:
            return _ok("(user skipped the questions — no answers given)")
        pairs = [
            f"Q: {question.question.strip()}\n"
            f"A: {_answer_text(question, answers, index)}"
            for index, question in enumerate(questions)
        ]
        return _ok("\n\n".join(pairs))

    return ask_user


# ----------------------------------------------------------------------
# subagent


def _make_subagent_tool(
    mode: str, spawn: Callable[[str, str], Awaitable[str]],
) -> Tool:
    """subagent: run one fresh agent in the shared workspace, return its answer.

    ``mode`` is the spawning agent's mode: a plan-mode agent is read-only
    itself, so its args model defaults to plan and a write child is refused."""
    description = (
        "Run a fresh agent on one self-contained task in the same workspace "
        "and return its final answer. It does not see this conversation and "
        "cannot ask the user, so put everything it needs in the prompt. Use "
        "it for a bounded side task (a search, a review, a refactor of one "
        "area) whose back and forth should stay out of this conversation."
    )
    if mode != "plan":
        description += (
            " mode='plan' explores with read-only tools; mode='write' may edit "
            "files in the workspace."
        )

    @tool(
        "subagent", description,
        SubagentArgs if mode != "plan" else PlanSubagentArgs,
    )
    async def subagent(args: SubagentArgs) -> ToolResult:
        prompt = args.prompt.strip()
        if not prompt:
            return _bad("'prompt' must be a non-empty string")
        if mode == "plan" and args.mode != "plan":
            return _bad(
                "a plan-mode agent is read-only: it can only spawn plan "
                "subagents (mode='plan')"
            )
        reply = await spawn(prompt, args.mode)
        if not reply:
            return ToolResult(
                status="error", content="the subagent finished without a reply",
            )
        return _ok(reply)

    return subagent


def build_capabilities(
    sandbox: SandboxConfig | None,
    session: SandboxSession | None,
    mode: str = "write",
    ask_callback: Callable[[list[AskQuestion]], Awaitable[list[str] | None]] | None = None,
    default_timeout: float = DEFAULT_TIMEOUT,
    spawn_subagent: Callable[[str, str], Awaitable[str]] | None = None,
    mcp: McpManager | None = None,
    interface: str = "tools",
    repl: ReplSession | None = None,
) -> list[Tool]:
    """Every capability this session may perform, for the given surface.

    This is the one registry: a :class:`Tool` is the capability record
    (name, description, args model, handler), and the surface table decides
    which of them the provider sees natively. The repl's kernel functions
    are the same records routed through :func:`build_repl_skills`.

    Plan mode is read-only: read_file plus run_bash against a read-only
    workspace mount. Without a container there is no mount to enforce that
    with, so run_bash is omitted and the bounded read-only search tools
    (glob, grep) are registered instead. Write mode adds the editing tools:
    write_file, edit_file. ``ask_user`` is available in both modes when
    ``ask_callback`` is given, and ``subagent`` when the caller can start one
    (``spawn_subagent``; a subagent itself gets neither). The read-only-git
    policy is enforced by the PATH shim (gitwork.git_shim_script), not here.

    ``mcp`` adds one tool per method in the tools surface, and one generic
    ``mcp(server, tool, **kwargs)`` capability in the repl surface (where the
    kernel's static ``mcp`` namespace calls it). MCP servers run on the host,
    outside the sandbox, so they are available in plan mode too.

    Does NOT touch ``sandbox.read_only`` — the caller owns the sandbox's mode
    (set it to ``mode != "write"`` before calling).
    """
    surface = clamp_interface(interface, sandbox)
    capabilities: list[Tool] = []

    if surface == REPL:
        if repl is not None:
            capabilities.append(_make_repl_tool(repl, sandbox))
        if spawn_subagent is not None:
            capabilities.append(_make_subagent_tool(mode, spawn_subagent))
        if ask_callback is not None:
            capabilities.append(_make_ask_user_tool(ask_callback))
        if sandbox is not None:
            capabilities.append(_make_read_tool(sandbox, default_timeout))
            # A kernel cell is never run through the tools-surface plan rule:
            # a non-sandboxed repl is clamped to write, so a plan kernel here
            # is always under a read-only mount.
            if session is not None:
                capabilities.append(_make_run_bash_tool(session))
            capabilities.extend(_make_search_tools(sandbox))
            if mode == "write":
                capabilities.append(_make_write_tool(sandbox, default_timeout))
                capabilities.append(_make_edit_tool(sandbox, default_timeout))
        if mcp is not None and mcp.tool_specs():
            capabilities.append(_make_mcp_call_tool(mcp))
        return capabilities

    if ask_callback is not None:
        capabilities.append(_make_ask_user_tool(ask_callback))
    if spawn_subagent is not None:
        capabilities.append(_make_subagent_tool(mode, spawn_subagent))
    if sandbox is not None:
        capabilities.append(_make_read_tool(sandbox, default_timeout))
        # Plan mode is fully read-only: the workspace is mounted read-only
        # (sandbox.read_only) and the persistent shell restarts under those
        # mounts, so run_bash cannot change files. Write mode drops the
        # read-only mount and adds the editing tools.
        #
        # EXCEPT when the sandbox is unsandboxed (use_sandbox=False):
        # there is no read-only mount to enforce plan mode with — commands
        # would run unsandboxed on the host — so run_bash is NOT available
        # in plan mode at all. The read-only search tools (grep, glob) take
        # its place instead, so the model can still find files and lines
        # without a shell. filter_list, allow_network and gpu_access are
        # likewise ignored in that mode (see SandboxConfig.use_sandbox).
        if session is not None and (sandbox.use_sandbox or mode != "plan"):
            capabilities.append(_make_run_bash_tool(session))
        elif mode == "plan" and not sandbox.use_sandbox:
            capabilities.extend(_make_search_tools(sandbox))
        if mode == "write":
            capabilities.append(_make_write_tool(sandbox, default_timeout))
            capabilities.append(_make_edit_tool(sandbox, default_timeout))
    if mcp is not None:
        capabilities.extend(mcp_tools(mcp))
    return capabilities


def build_registry(
    sandbox: SandboxConfig | None,
    session: SandboxSession | None,
    mode: str = "write",
    ask_callback: Callable[[list[AskQuestion]], Awaitable[list[str] | None]] | None = None,
    default_timeout: float = DEFAULT_TIMEOUT,
    spawn_subagent: Callable[[str, str], Awaitable[str]] | None = None,
    mcp: McpManager | None = None,
    interface: str = "tools",
    repl: ReplSession | None = None,
    capabilities: list[Tool] | None = None,
) -> ToolRegistry:
    """Register the capabilities that are native on this surface.

    The tools surface renders every available capability as a provider tool;
    the repl surface renders exactly ``repl``, ``subagent`` and ``ask_user``
    (see :data:`xarness.surface.SURFACES`). Everything else is reached from
    inside a cell."""
    surface = clamp_interface(interface, sandbox)
    capabilities = capabilities if capabilities is not None else build_capabilities(
        sandbox, session, mode, ask_callback, default_timeout,
        spawn_subagent, mcp, interface, repl,
    )
    registry = ToolRegistry()
    for capability in capabilities:
        if is_native(surface, capability.name):
            registry.register(capability)
    return registry


class McpCallArgs(_ToolArgs):
    """The generic ``mcp(server, tool, **kwargs)`` capability.

    Extra keys are the tool's own arguments, so they must survive into the
    call (the per-tool schema validates them when one exists)."""

    model_config = ConfigDict(extra="allow")

    server: str = Field(description="the MCP server name")
    tool: str = Field(description="the tool name on that server")


def _make_mcp_call_tool(manager: McpManager) -> Tool:
    """The kernel's ``mcp(server, tool, **kwargs)`` fallback.

    The namespace (``mcp.<server>.<tool>``) sends the same host request; this
    single handler is what gives both forms identical text and validation.
    Unknown names are answered here, with candidates, because the model has
    no server-side schema in front of it."""

    @tool(
        "mcp",
        "Call one tool of a connected MCP server. Keyword arguments are the "
        "tool's own arguments; the kernel's mcp.<server>.<tool>(...) "
        "namespace reaches the same handler.",
        McpCallArgs,
    )
    async def mcp_call(args: McpCallArgs) -> ToolResult:
        arguments = args.model_dump(exclude={"server", "tool"}, exclude_none=True)
        servers = {
            spec.server for spec in manager.tool_specs()
        } | set(manager.connected_server_names())
        if args.server not in servers:
            close = difflib.get_close_matches(args.server, sorted(servers), n=3)
            hint = f"; did you mean: {', '.join(close)}" if close else ""
            return _denied(
                f"no MCP server '{args.server}'{hint} (connected: "
                f"{', '.join(sorted(servers)) or 'none'})")
        names = manager.server_tool_names(args.server)
        if args.tool not in names:
            close = difflib.get_close_matches(args.tool, names, n=3)
            hint = f"; did you mean: {', '.join(close)}" if close else ""
            return _denied(f"no tool '{args.tool}' on {args.server}{hint}")
        return await manager.call(args.server, args.tool, arguments)

    return mcp_call


def mcp_tools(manager: McpManager) -> list[Tool]:
    """Wrap every enabled tool of every connected MCP server as a Tool."""
    def tool_for(meta: McpToolMeta) -> Tool:
        derived = build_mcp_schema(meta.input_schema, meta.name)

        async def handler(args: BaseModel) -> ToolResult:
            return await manager.call(
                meta.server, meta.name,
                args.model_dump(exclude_none=True),
            )

        description = meta.description.strip() or meta.name
        return Tool(
            name=meta.exposed_name,
            description=(
                description if description.lower().startswith("mcp")
                else f"MCP ({meta.server}): {description}"
            ),
            args_model=derived.model,
            handler=handler,
            # The provider still gets the server's own schema: the derived
            # model is for validation and the kernel signature.
            schema=_mcp_schema(meta.input_schema),
            source=meta.server,
            error_schema=derived,
        )

    return [tool_for(meta) for meta in manager.tool_specs()]


def _mcp_schema(input_schema: dict[str, Any]) -> dict[str, Any]:
    """Make a server's input schema palatable to the provider's tool API.

    The registry's flattener already exists for pydantic schemas (local
    servers reject ``$ref``/``$defs``), so reuse it rather than writing a
    second dialect. Anything that is not a usable JSON object schema falls
    back to an empty object schema (the server still validates the call).
    """
    empty: dict[str, Any] = {"type": "object", "properties": {}}
    if not isinstance(input_schema, dict) or not input_schema:
        return empty
    schema = copy.deepcopy(input_schema)
    defs = schema.pop("$defs", {}) or schema.pop("definitions", {})
    try:
        flat = ToolRegistry._flatten_schema(schema, defs)
    except Exception:
        return empty
    if not isinstance(flat, dict):
        return empty
    return {"type": "object", "properties": {}, **flat}
