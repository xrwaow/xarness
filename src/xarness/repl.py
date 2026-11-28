"""The repl interface: one persistent Python process per session.

Prime-Agent-style "everything is programmatic": instead of a bag of tools,
the model gets a ``repl`` tool whose argument is Python source. The source
runs in one kernel that lives for the whole session, so variables, imports
and background tasks persist between calls and big values stay out of the
context until the model prints them.

Two halves, mirrors of :mod:`sandbox`'s split:

* :data:`KERNEL_SOURCE` — the kernel itself, shipped as a ``-c`` script
  (the harness package is not importable inside the container). It speaks
  newline-delimited JSON over stdio: ``execute`` / ``host_reply`` /
  ``mcp_manifest`` / ``prune`` in; ``started`` / ``stream`` / ``host_request``
  / ``pruned`` / ``done`` out. The protocol channel is a private dup of fd 1
  and the user fds 1/2 are piped through a pump thread, so a cell writing to
  fd 1 from C (or a subprocess) cannot corrupt the framing. Cells run on one
  persistent event loop with ``PyCF_ALLOW_TOP_LEVEL_AWAIT``, so ``await``
  works at the top level and background tasks keep running between cells.

* :class:`ReplSession` — the host side, shaped exactly like
  :class:`~xarness.sandbox.SandboxSession` (lock, restart-on-argv-change,
  interrupt-then-escalate) so both persistent processes behave the same way.
  The kernel is started through ``SandboxConfig.build_argv``, so it runs
  under the same bwrap mounts as the shell: same workspace, same read-only
  mode, same network/GPU/refs policy.

Host capabilities reach the kernel as *kernel functions* (see
:data:`KERNEL_API`): plain Python functions the kernel already has in its
namespace, each of which forwards to a handler the host registered. The
kernel source and the prompt block are both generated from
:data:`KERNEL_API`, so neither can drift from the other. Which handlers
exist is the host's call, per mode — a read-only session simply does not
register the writing ones, and the kernel reports the refusal as an ordinary
Python exception. The ``mcp`` namespace is one static object: servers are
data in a manifest, never code installed per tool, so a kernel restart needs
no replay and a reconnect needs no namespace surgery.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pickle
import signal
import sys
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sandbox import (
    DEFAULT_TIMEOUT,
    SandboxConfig,
    session_env,
)


class SkillError(Exception):
    """A host capability refused the call: the message is the cell's error.

    Raised inside the cell by the kernel when a skill replies ``ok: false``,
    so a refusal reads as a plain Python exception with the harness's own
    wording — no internal exception names, no harness traceback frames."""


# A skill handler: called with the keyword arguments the kernel sent, returns
# the text the cell sees (or raises; the message becomes the Python error).
SkillHandler = Callable[..., Awaitable[str]]


@dataclass(frozen=True, slots=True)
class KernelFunction:
    """One function the kernel's namespace gets.

    The tuple of these is the single source of truth for the kernel source,
    the model-facing prompt block and the pairing test.
    """

    name: str
    params: tuple[str, ...]
    purpose: str
    # ``mcp`` is an object with __call__ rather than a generated def, so it
    # can own the ``mcp.<server>.<tool>`` namespace too.
    renders: bool = True
    # Keyword names forwarded verbatim; only meaningful for renders=False.
    passthrough: bool = False

    @property
    def signature(self) -> str:
        extra = ", **kwargs" if self.name == "mcp" else ""
        return f"await {self.name}({', '.join(self.params)}{extra}) -> str"


# The model-facing Python API. Every name must also be a registered
# capability; tests/test_repl.py asserts the pairing.
KERNEL_API: tuple[KernelFunction, ...] = (
    KernelFunction(
        "bash", ("command", "timeout_seconds=None"),
        "run a shell command in this session's persistent shell (cwd and "
        "exported variables survive across calls; the result ends with "
        "[exit N]; a command that ends the shell itself restarts it, and the "
        "result says so)"),
    KernelFunction(
        "read_file", ("path", "start_line=None", "end_line=None"),
        "read a file (large files return a structural outline without a range)"),
    KernelFunction(
        "write_file", ("path", "content"),
        "create or overwrite a file"),
    KernelFunction(
        "edit_file", ("path", "edits"),
        "replace unique strings: edits is a list of {old_string, new_string, "
        "replace_all?}; every old_string must match exactly once unless that "
        "edit sets replace_all"),
    KernelFunction(
        "glob", ("pattern", "path='.'"),
        "find files by glob pattern, workspace-relative ('*.py'), '**' "
        "crosses directories"),
    KernelFunction(
        "grep", ("pattern", "path='.'", "glob=None", "case_sensitive=True",
                 "max_results=100"),
        "search file contents with a regular expression; returns "
        "'path:line: text'"),
    KernelFunction(
        "ask_user", ("questions",),
        "ask the user; each question is {question, options?}"),
    KernelFunction(
        "subagent", ("prompt", "mode=None"),
        "run a fresh agent on one self-contained task and return its answer; "
        "asyncio.gather() runs several at once"),
    KernelFunction(
        "mcp", ("server", "tool"),
        "call one tool of a connected MCP server (also available as "
        "mcp.<server>.<tool>(...))", renders=False, passthrough=True),
)

_KERNEL_FUNCTION_NAMES = tuple(fn.name for fn in KERNEL_API)


def _render_kernel_functions() -> str:
    """The generated wrapper functions + the namespace publish."""
    lines: list[str] = []
    for fn in KERNEL_API:
        if not fn.renders:
            continue
        doc = fn.purpose.replace('"""', "'''")
        lines.append(f"async def {fn.name}({', '.join(fn.params)}):")
        lines.append(f'    """{doc}"""')
        forwarded = ", ".join(
            f"{param.split('=')[0].strip()}={param.split('=')[0].strip()}"
            for param in fn.params
        )
        lines.append(f'    return await _host("{fn.name}", {forwarded})')
        lines.append("")
        lines.append("")
    names = ", ".join(f'"{name}"' for name in _KERNEL_FUNCTION_NAMES)
    lines.append(f"_KERNEL_API_NAMES = frozenset({{{names}}})")
    published = ", ".join(f'"{name}": {name}' for name in _KERNEL_FUNCTION_NAMES)
    lines.append(f"_namespace.update({{{published}}})")
    return "\n".join(lines)


_KERNEL_HEADER = r'''
import ast, asyncio, base64, inspect, json, linecache, os, select, signal, sys, threading, time, traceback
from collections import deque


class SkillError(Exception):
    """A host capability refused the call; the message says why. Its own
    class so a refusal is distinguishable from a bug in the harness."""

# Framing channel: a private dup of fd 1. The user fds are then piped through
# a pump thread, so anything a cell (or a C extension) writes to fd 1 reaches
# the host as a stream event and can never corrupt the JSON framing.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
_plock = threading.Lock()
_rfd, _wfd = os.pipe()
os.dup2(_wfd, 1)
os.dup2(_wfd, 2)
os.close(_wfd)


def _send(**frame):
    line = json.dumps(frame) + "\n"
    with _plock:
        _proto.write(line)
        _proto.flush()


def _pump():
    while True:
        chunk = os.read(_rfd, 65536)
        if not chunk:
            return
        _send(event="stream", text=chunk.decode(errors="replace"))


threading.Thread(target=_pump, daemon=True).start()

_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)
_namespace = {"__name__": "__main__", "__builtins__": __builtins__}
_pending = {}
_seq = [0]
# The cell task currently running, and whether the host asked us to stop it.
_cell_task = None
_interrupted = False

# MCP servers as data: {"server": {"tools": {name: {description, summary,
# params: [[name, required, label, default_repr]]}}}}. Nothing is installed
# per server or per tool here, so a restart only needs this manifest resent.
_mcp_servers = {}


class _McpTool:
    """One mcp.<server>.<tool> callable, bound to the manifest entry."""

    def __init__(self, server, name):
        self._server = server
        self._name = name
        meta = _mcp_servers.get(server, {}).get("tools", {}).get(name) or {}
        self.__doc__ = meta.get("description") or f"Call {server}/{name}."
        params = []
        for item in meta.get("params") or []:
            pname, required, label, default = item
            default = inspect.Parameter.empty if required else default
            params.append(inspect.Parameter(
                pname, inspect.Parameter.KEYWORD_ONLY, default=default,
                annotation=label))
        self.__signature__ = inspect.Signature(params)

    async def __call__(self, **kwargs):
        return await mcp(self._server, self._name, **kwargs)

    def __repr__(self):
        meta = _mcp_servers.get(self._server, {}).get("tools", {}).get(
            self._name) or {}
        return meta.get("summary") or f"mcp.{self._server}.{self._name}"


class _McpNamespace:
    """mcp.<server>: attribute access is local; only a call touches the host."""

    def __init__(self, server):
        self._server = server

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _McpTool(self._server, name)

    def __dir__(self):
        return sorted(
            (_mcp_servers.get(self._server) or {}).get("tools", {}))

    def __repr__(self):
        tools = (_mcp_servers.get(self._server) or {}).get("tools", {})
        if not tools:
            return f"mcp.{self._server} (no tools listed; call mcp(server, tool, ...))"
        return "\n".join(
            tools[name].get("summary") or name for name in sorted(tools))


class _Mcp:
    """The static mcp object: namespace, listing and generic fallback call."""

    def __getattr__(self, server):
        if server.startswith("_"):
            raise AttributeError(server)
        return _McpNamespace(server)

    def __dir__(self):
        return sorted(_mcp_servers)

    def __repr__(self):
        if not _mcp_servers:
            return "mcp (no servers connected)"
        return "\n".join(
            f"{name} ({len((_mcp_servers[name] or {}).get('tools', {}))} tools)"
            for name in sorted(_mcp_servers))

    async def __call__(self, server, tool, **kwargs):
        return await _host("mcp", server=server, tool=tool, **kwargs)


mcp = _Mcp()


async def _host(name, **kwargs):
    """Call one host capability (a kernel function the host has registered)."""
    _seq[0] += 1
    ident = _seq[0]
    fut = _loop.create_future()
    _pending[ident] = fut
    _send(event="host_request", id=ident, name=name, args=kwargs)
    return await fut


'''

_KERNEL_FOOTER = r'''


def _clean_traceback(exc):
    """CPython's traceback with the kernel's own frames stripped.

    Frames from the ``-c`` script (``<string>``) are the harness talking: the
    ``_host`` await, the task wrapper. They only push the interesting part —
    the cell line that called the skill — down the screen, so they go. A real
    frame (the cell, a module the cell imported) stays."""
    frames = [
        frame for frame in traceback.extract_tb(exc.__traceback__)
        if frame.filename != "<string>"
    ]
    body = "".join(traceback.format_list(frames))
    return ("Traceback (most recent call last):\n" + body).rstrip() + "\n" + "".join(
        traceback.format_exception_only(type(exc), exc)
    ).rstrip()


async def _run(code):
    tree = ast.parse(code, "<cell>")
    linecache.cache["<cell>"] = (
        len(code), None, code.splitlines(True), "<cell>")
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
    if tree.body:
        # eval(), not exec(): a body containing top-level `await` compiles to
        # a coroutine that exec() drops on the floor (the whole body would
        # silently never run) while eval() hands it back to us.
        module = compile(
            tree, "<cell>", "exec",
            flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True)
        maybe = eval(module, _namespace)
        if inspect.iscoroutine(maybe):
            await maybe
    if last is None:
        return ""
    value = eval(
        compile(ast.Expression(last.value), "<cell>", "eval",
                flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT, dont_inherit=True),
        _namespace)
    # A coroutine of our own (a body/expression containing top-level `await`),
    # or a coroutine the cell produced without awaiting: run it, like IPython.
    # But not every awaitable: a Task or Future the cell *created* must be
    # shown, not waited on, or a background task would block the cell.
    if inspect.iscoroutine(value):
        value = await value
    return "" if value is None else repr(value)


@@API@@


def _flush_streams():
    # Wait for the pump to have drained fd 1/2 (bounded), or the `done` frame
    # can overtake the cell's own last line and land on the next cell.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        try:
            readable, _, _ = select.select([_rfd], [], [], 0)
        except (OSError, ValueError):
            return
        if not readable:
            return
        time.sleep(0.001)


def _on_sigint(signum, frame):
    """SIGINT cancels only the running cell; the loop and background tasks
    keep going. Raising KeyboardInterrupt as well is what stops a cell that
    is spinning in synchronous code (a task cancel would never be seen)."""
    global _interrupted
    _interrupted = True
    task = _cell_task
    if task is not None and not task.done():
        task.cancel()
    raise KeyboardInterrupt


signal.signal(signal.SIGINT, _on_sigint)


async def _run_cell(code):
    """Run one cell, keeping BaseException out of the task machinery.

    A SystemExit raised by the cell would otherwise be re-raised by
    asyncio's Task and stop this loop; KeyboardInterrupt is the SIGINT the
    stdin handler just delivered, and is the cell yielding."""
    try:
        return "ok", await _run(code)
    except asyncio.CancelledError:
        raise
    except KeyboardInterrupt:
        return "aborted", ""
    except BaseException as exc:  # a cell may raise anything, SystemExit included
        return "error", _clean_traceback(exc)


async def _handle(request):
    global _cell_task, _interrupted
    op = request.get("op")
    if op == "host_reply":
        fut = _pending.pop(request.get("id"), None)
        if fut is not None and not fut.done():
            if request.get("ok"):
                fut.set_result(request.get("result", ""))
            else:
                fut.set_exception(
                    SkillError(request.get("error", "the call failed")))
        return
    if op == "mcp_manifest":
        global _mcp_servers
        _mcp_servers = request.get("servers") or {}
        return
    if op == "prune":
        _send(
            event="pruned", id=request.get("id"),
            **_prune(int(request.get("limit") or 16 * 1024 * 1024)),
        )
        return
    if op == "snapshot":
        # The caps travel with the request, so the host decides how much a
        # namespace may weigh (a resume snapshot and the pre-prune generation
        # have different budgets). A missing dill is reported, never fatal.
        try:
            manifest = _snapshot(
                int(request.get("max_var") or 0),
                int(request.get("max_total") or 0))
        except Exception as exc:
            _send(event="snapshot_failed", id=request.get("id"),
                  error=f"{type(exc).__name__}: {exc}")
            return
        _send(event="snapshot_done", id=request.get("id"), **manifest)
        return
    if op == "restore_part":
        name = request.get("name")
        if isinstance(name, str):
            _restore_parts.setdefault(name, []).append(
                base64.b64decode(request.get("data") or ""))
        return
    if op == "restore_end":
        _send(event="restored", id=request.get("id"), **_restore())
        return
    if op != "execute":
        return
    ident = request.get("id")
    _interrupted = False
    _send(event="started", id=ident)
    _cell_task = _loop.create_task(_run_cell(request.get("code", "")))
    try:
        status, payload = await _cell_task
    except (asyncio.CancelledError, KeyboardInterrupt):
        if not _interrupted:
            raise
        status, payload = "aborted", ""
    finally:
        _cell_task = None
    _flush_streams()
    if status == "error":
        _send(event="done", id=ident, status=status, error=payload)
    elif status == "aborted":
        _send(event="done", id=ident, status=status)
    else:
        _send(event="done", id=ident, status="ok", result=payload)


def _dill():
    """The pickler, imported lazily: no dill is "no snapshots", not a
    kernel that refuses to start (a session must work without it)."""
    try:
        import dill
    except ImportError as exc:
        raise RuntimeError(
            "kernel snapshots need the 'dill' package (pip install dill)"
        ) from exc
    return dill


def _names_in_scope():
    """The names a snapshot carries: the model's own, not the harness's."""
    return [
        name for name in list(_namespace)
        if not name.startswith("__") and name not in _KERNEL_API_NAMES
    ]


def _snapshot(max_var, max_total):
    """Pickle the namespace under two caps, streaming each blob to the host.

    ``max_var`` is applied per variable and ``max_total`` to the sum, so a
    single huge object is skipped and a namespace full of medium ones stops
    at the budget. Blobs travel in fixed-size base64 chunks: the protocol is
    one JSON object per line, and a 16 MB variable must not become one.
    """
    dill = _dill()
    saved, skipped, pruned = [], [], []
    total = 0
    for name in _names_in_scope():
        try:
            blob = dill.dumps(_namespace[name], recurse=True)
        except Exception:
            # A file handle, a socket, a generator: not restorable, and not
            # worth a failed snapshot for the whole namespace.
            skipped.append(name)
            continue
        if max_var and len(blob) > max_var:
            skipped.append(name)
            continue
        if max_total and total + len(blob) > max_total:
            pruned.append(name)
            continue
        total += len(blob)
        for seq, start in enumerate(range(0, len(blob), _SNAPSHOT_CHUNK)):
            _send(
                event="snapshot_part", name=name, seq=seq,
                data=base64.b64encode(
                    blob[start:start + _SNAPSHOT_CHUNK]).decode("ascii"),
            )
        saved.append(name)
    return {
        "saved": sorted(saved),
        "skipped": sorted(skipped),
        "pruned": sorted(pruned),
    }


def _restore():
    """Install the values the host streamed, or none of them.

    Every blob is loaded into a scratch dict first: a single bad value (a
    class whose module is gone, a truncated chunk) leaves the namespace
    exactly as it was, so a resume is never *half* restored.
    """
    parts = {name: list(chunks) for name, chunks in _restore_parts.items()}
    _restore_parts.clear()
    values = {}
    try:
        dill = _dill()
        for name, chunks in parts.items():
            if name.startswith("__") or name in _KERNEL_API_NAMES:
                continue
            values[name] = dill.loads(b"".join(chunks))
    except BaseException as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    _namespace.update(values)
    return {"ok": True, "names": sorted(values)}


_SNAPSHOT_CHUNK = 512 * 1024
# Frames for a restore in progress: name -> [bytes, ...]. Cleared by
# _restore(), so a failed or timed-out transfer cannot leak into the next.
_restore_parts = {}


def _sizeof(value, cap):
    """A bounded deep size: sys.getsizeof over the reachable object graph.

    Stops as soon as the cap is exceeded, so a pathological object cannot
    make the prune itself the slow thing. Anything unmeasurable contributes
    its shallow size only."""
    total = 0
    seen = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        try:
            total += sys.getsizeof(item, 64)
        except Exception:
            total += 64
        if total > cap or len(seen) > 100000:
            return cap + 1
        if isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset, deque)):
            stack.extend(item)
    return total


def _prune(limit):
    """Delete variables above the per-variable cap; return kept/removed."""
    kept, removed = [], []
    for name, value in list(_namespace.items()):
        if name.startswith("__") or name in _KERNEL_API_NAMES:
            continue
        if inspect.ismodule(value):
            kept.append(name)
            continue
        if _sizeof(value, limit) > limit:
            del _namespace[name]
            removed.append(name)
        else:
            kept.append(name)
    return {"kept": sorted(kept), "removed": sorted(removed)}


def _reader():
    # stdin is owned by a thread: the loop must never block on it.
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        _loop.call_soon_threadsafe(_loop.create_task, _handle(request))
    _loop.call_soon_threadsafe(_loop.stop)


threading.Thread(target=_reader, daemon=True).start()

_send(event="ready")
while True:
    try:
        _loop.run_forever()
        break
    except KeyboardInterrupt:
        # SIGINT landed on the loop itself rather than inside the cell: stop
        # the cell (if one is running) and keep the loop alive.
        if _cell_task is not None and not _cell_task.done():
            _cell_task.cancel()
        continue
'''

# The generated API functions sit between the header and the rest; the
# placeholder in the footer is replaced with (:func:`_render_kernel_functions`)
# when this module is imported.
_KERNEL_TEMPLATE = _KERNEL_HEADER + "@@API@@" + _KERNEL_FOOTER

# Generated once: the kernel source and the prompt block both derive from
# KERNEL_API, so the API the model is told about is the API that exists.
KERNEL_SOURCE = _KERNEL_TEMPLATE.replace("@@API@@", _render_kernel_functions())


@dataclass(slots=True)
class ReplResult:
    """One cell's outcome, ready to become a ToolResult.

    ``text`` is what the model reads: streamed output, then the last
    expression's repr, then a traceback. ``status`` is ``ok``, ``error``,
    ``aborted`` (interrupted but the namespace survived) or ``timeout``
    (escalated: the kernel was replaced). ``restarted`` says the kernel was
    started (or replaced) for this call, so the model knows the namespace it
    remembered is gone."""

    text: str
    status: str = "ok"  # ok | error | aborted | timeout
    restarted: bool = False


class ReplUnavailable(Exception):
    """The kernel could not be started at all (no interpreter, no bwrap)."""


def default_interpreter(config: SandboxConfig | None) -> str:
    """The Python the kernel runs: the project's env when there is one.

    Inside the container ``tool_root/.venv`` is the uv-managed project
    environment that build_argv binds there, so the model can import the
    project's own dependencies. Without a project (or unsandboxed with no
    venv on disk) it is whatever ``python3`` the environment provides."""
    if config is not None and config.uses_project_venv():
        candidate = Path(config.tool_root) / ".venv" / "bin" / "python"
        if config.use_sandbox or candidate.exists():
            return str(candidate)
    return "python3"


# How much of a cell's output the return value keeps: a head and a tail with
# the middle elided. The live stream is not bounded here (the session's sink
# caps what reaches a client, and the registry caps what reaches the model).
_CAPTURE_HEAD = 64 * 1024
_CAPTURE_TAIL = 64 * 1024
# Frames read after ``done`` while draining the tail of the output (a few
# milliseconds of quiet is the normal case: the kernel flushes before it says
# done, so this is only a backstop).
_DRAIN_FRAMES = 16
_DRAIN_TIMEOUT = 0.005
# How long an interrupted cell gets to yield after SIGINT before the kernel
# is killed and restarted. The normal case (an await, a sleeping cell) yields
# immediately; this grace is for a cell blocked in C.
INTERRUPT_GRACE = 2.0
# A cap on the prune round trip; sizing a namespace is quick (bounded walk).
PRUNE_TIMEOUT = 30.0
# Host requests whose wall time must not be charged to the cell's clock:
# a human's thinking time and a durable child turn are not the cell running.
PAUSE_HOST_WAIT = frozenset({"ask_user", "subagent", "mcp"})

# ----------------------------------------------------------------------
# kernel snapshots (TODO.md §1.5)
#
# A cell's namespace is the one piece of session state that dies with the
# process: a resume starts an empty kernel, and before this the model was
# told so and had to rebuild whatever it had. The snapshot is a suspend /
# restore frame, not an undo log: it exists so a resume keeps the variables,
# and so the prune at compaction has a bound to delete against.

# One variable above this is skipped (a 200 MB DataFrame would make the
# snapshot the slow thing); the whole file above the aggregate budget is
# pruned. Both are the numbers the design doc locks.
SNAPSHOT_VAR_LIMIT = 16 * 1024 * 1024
SNAPSHOT_TOTAL_LIMIT = 256 * 1024 * 1024
# The pre-prune generation keeps the object the prune is about to delete, so
# it lifts the *per-variable* cap (within the same aggregate budget).
SNAPSHOT_PRE_PRUNE_VAR_LIMIT = SNAPSHOT_TOTAL_LIMIT
# How many pre-prune generations are kept so a human can recover a pruned
# object. Not exposed to the model.
SNAPSHOT_PRE_PRUNE_KEEP = 2
# Raw bytes per protocol frame: 512 KiB base64s to ~683 KiB, comfortably
# under the 8 MiB stdout limit a single JSON line must fit in.
SNAPSHOT_CHUNK = 512 * 1024
# Debounce: a settled cell is snapshotted once it has been quiet this long, so
# an agent making twenty quick cells costs one write. A flush on a clean stop
# covers the case where the session ends inside the window.
SNAPSHOT_DELAY = 1.5
# Bounds on the two round trips. A corrupt or slow snapshot must fail as a
# restore error, never as a half-installed namespace or a hanged session.
SNAPSHOT_TIMEOUT = 60.0
RESTORE_TIMEOUT = 30.0
# Bumped if the file's shape changes; an unknown version is "no snapshot".
SNAPSHOT_VERSION = 1


class SnapshotError(Exception):
    """The snapshot file is unusable: corrupt, truncated or from a build
    that wrote a shape this one cannot read. Always fatal to the *restore*,
    never half-applied."""


def _b64encode(data: bytes) -> str:
    """Pickled bytes on the JSON protocol: base64, never raw text."""
    return base64.b64encode(data).decode("ascii")


def _b64decode(data: Any) -> bytes:
    """One chunk from the kernel; a malformed one is a corrupt transfer."""
    if not isinstance(data, str):
        raise SnapshotError("a snapshot chunk arrived without data")
    try:
        return base64.b64decode(data.encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise SnapshotError(f"a snapshot chunk was not base64: {exc}") from exc


def write_snapshot(path: Path, payload: dict[str, Any]) -> None:
    """Write a snapshot payload, stage-then-replace.

    The rename is what makes the promise "a corrupt snapshot is a restore
    error, never a partial namespace": a reader sees either the previous
    complete file or the new complete file, never the one being written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(path.name + ".tmp")
    with open(stage, "wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(stage, path)


def read_snapshot(path: Path) -> dict[str, Any]:
    """Load and validate one snapshot file.

    ``FileNotFoundError`` means "there is no snapshot" (an ordinary resume);
    :class:`SnapshotError` means "there is one and it cannot be trusted".
    The whole file is validated before anything is sent to a kernel, so a
    bad file can never install half a namespace."""
    try:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
    except FileNotFoundError:
        raise
    except Exception as exc:  # unpickling anything at all can raise
        raise SnapshotError(f"unreadable ({type(exc).__name__}: {exc})") from exc
    if not isinstance(payload, dict) or payload.get("version") != SNAPSHOT_VERSION:
        raise SnapshotError("written by a different build")
    saved = payload.get("saved")
    if not isinstance(saved, dict) or not all(
        isinstance(name, str) and isinstance(blob, bytes)
        for name, blob in saved.items()
    ):
        raise SnapshotError("the saved namespace is not a name -> bytes map")
    total = sum(len(blob) for blob in saved.values())
    if total > SNAPSHOT_TOTAL_LIMIT:
        raise SnapshotError(
            f"the saved namespace is {total} bytes, over the "
            f"{SNAPSHOT_TOTAL_LIMIT}-byte cap")
    return payload


class ReplSession:
    """One persistent Python kernel for a whole session.

    Same contract as :class:`~xarness.sandbox.SandboxSession`: calls are
    serialized, the process is restarted when the mounts change (a mode
    flip, a ref edit), a deadline interrupts the cell (and only escalates to
    a kill when it will not yield), and closing is idempotent. ``skills`` is
    the host's handler table; a session swaps it when the mode changes and
    the next cell sees the new set. ``mcp_manifest`` is server/tool metadata
    for the kernel's static ``mcp`` object.
    """

    def __init__(
        self,
        config: SandboxConfig | None = None,
        *,
        skills: dict[str, SkillHandler] | None = None,
        default_timeout: float = DEFAULT_TIMEOUT,
        interpreter: str = "",
    ) -> None:
        self.config = config
        self.skills: dict[str, SkillHandler] = dict(skills or {})
        self.default_timeout = default_timeout
        self.interpreter = interpreter or default_interpreter(config)
        self.mcp_manifest: dict[str, Any] = {}
        self._proc: asyncio.subprocess.Process | None = None
        self._argv: tuple[list[str], bool] | None = None
        self._lock = asyncio.Lock()
        self._seq = 0
        # Output a background task printed between cells: it has no cell to
        # belong to, so it rides along with the next one under a label.
        self._background: list[str] = []
        # Set when this call had to (re)start the kernel.
        self._restarted = False
        # The cell's captured output, readable from the interrupt path.
        self._head: list[str] = []
        self._tail: deque[str] = deque()
        self._head_size = 0
        self._tail_size = 0
        # Cell clock: host-request time is paused out of the deadline.
        self._clock_start = 0.0
        self._host_wait_total = 0.0
        self._host_wait_started: float | None = None
        self._host_waiting = 0
        # Capability a cell is waiting on (for the interrupt text), and the
        # host-request tasks dispatched during the current cell.
        self._pending_capabilities: dict[int, str] = {}
        self._skill_tasks: set[asyncio.Task] = set()
        self._cell_skill_tasks: set[asyncio.Task] = set()
        # The suspend/restore frame: where this session's namespace is kept
        # (None for a run that is not saved), the debounce task, and the last
        # snapshot failure (diagnostics only; never raised at a cell).
        self.snapshot_path: Path | None = None
        self.snapshot_delay = SNAPSHOT_DELAY
        self.snapshot_error: str | None = None
        self._snapshot_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # process lifecycle

    def _command(self) -> tuple[list[str], tuple[list[str], bool]]:
        command = [self.interpreter, "-u", "-c", KERNEL_SOURCE]
        argv = (
            self.config.build_argv(command) if self.config is not None
            else command
        )
        # The git shim changes only the env (session_env), not the argv; a
        # sandboxed kernel gets it from the container PATH instead.
        shimmed = bool(
            self.config is not None
            and not self.config.use_sandbox
            and self.config.git_shim
        )
        return argv, (argv, shimmed)

    def _send_frame(self, frame: dict[str, Any]) -> None:
        """Write one protocol frame if the kernel is alive (best-effort)."""
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            return
        try:
            proc.stdin.write((json.dumps(frame) + "\n").encode())
        except (ConnectionResetError, BrokenPipeError):
            pass

    def set_mcp_manifest(self, servers: dict[str, Any]) -> None:
        """Replace the kernel's MCP metadata (no per-tool installation).

        Safe to call at any time: a live kernel gets a frame, a stopped one
        receives the manifest right after its next ``ready``."""
        self.mcp_manifest = servers
        self._send_frame({"op": "mcp_manifest", "servers": servers})

    async def _ensure_started(self) -> bool:
        """Start the kernel if needed; True when an existing one was replaced
        (the namespace the caller remembers is gone)."""
        argv, key = self._command()
        replaced = False
        if self._proc is not None and self._proc.returncode is None:
            if self._argv == key:
                return False
            # A mount change (plan/write flip, refs) alters argv: restart so
            # the kernel sees the new view, exactly like the shell.
            await self.close()
            argv, key = self._command()
            replaced = True
        self._argv = key
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *argv,
                env=session_env(self.config),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                # Unsandboxed mode: the kernel starts in the workspace.
                cwd=(str(self.config.workspace) if self.config is not None
                     and not self.config.use_sandbox else None),
                limit=8 * 1024 * 1024,
                # Own process group, so an interrupt can signal the cell and
                # every child it spawned, not just the kernel.
                start_new_session=True,
            )
        except (FileNotFoundError, PermissionError) as exc:
            raise ReplUnavailable(str(exc)) from exc
        self._restarted = self._restarted or replaced
        # Wait for "ready": a bad interpreter or a bwrap refusal must surface
        # here, not as a hung first cell.
        try:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=30)
        except asyncio.TimeoutError as exc:
            await self.close(force=True)
            raise ReplUnavailable("the Python kernel did not start in 30s") from exc
        if not line or b'"ready"' not in line:
            tail = line.decode(errors="replace").strip() if line else ""
            await self.close(force=True)
            raise ReplUnavailable(
                "the Python kernel exited during startup"
                + (f": {tail}" if tail else ""))
        if self.mcp_manifest:
            self._send_frame(
                {"op": "mcp_manifest", "servers": self.mcp_manifest})
        return replaced

    async def close(self, *, force: bool = False) -> None:
        """Stop the kernel (idempotent). ``force`` kills it immediately.

        Closing a kernel that was running sets the restart notice: the
        namespace the model remembers is gone, and the next cell must say so
        (unless the caller already reported it, like escalation or a reset).
        A pending snapshot window is dropped: the file on disk is the last
        settled cell, which is exactly what a resume should get."""
        self._cancel_snapshot()
        proc = self._proc
        self._proc = None
        self._argv = None
        if proc is None:
            return
        self._restarted = True
        try:
            if proc.stdin is not None and not force:
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=0 if force else 5)
        except (asyncio.TimeoutError, ProcessLookupError):
            self._kill_group(proc)
            await proc.wait()
        except Exception:
            self._kill_group(proc)

    @staticmethod
    def _kill_group(proc: asyncio.subprocess.Process) -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass

    # ------------------------------------------------------------------
    # execution

    def _start_clock(self) -> None:
        self._clock_start = asyncio.get_running_loop().time()
        self._host_wait_total = 0.0
        self._host_wait_started = None
        self._host_waiting = 0

    def _host_wait_begin(self) -> None:
        if self._host_waiting == 0:
            self._host_wait_started = asyncio.get_running_loop().time()
        self._host_waiting += 1

    def _host_wait_end(self) -> None:
        self._host_waiting = max(0, self._host_waiting - 1)
        if self._host_waiting == 0 and self._host_wait_started is not None:
            self._host_wait_total += (
                asyncio.get_running_loop().time() - self._host_wait_started)
            self._host_wait_started = None

    def _elapsed(self) -> float:
        """Seconds the cell itself has run (host-request waits excluded)."""
        now = asyncio.get_running_loop().time()
        active = (
            now - self._host_wait_started
            if self._host_waiting and self._host_wait_started is not None
            else 0.0
        )
        return now - self._clock_start - self._host_wait_total - active

    async def execute(
        self,
        code: str,
        on_output: Callable[[str], None] | None = None,
        timeout: float | None = None,
    ) -> ReplResult:
        """Run one cell and return its text.

        ``on_output`` receives each streamed chunk as it arrives (the TUI's
        live row). ``timeout`` is per call. On the deadline the kernel gets
        SIGINT (the namespace survives); only a cell that will not yield is
        killed and restarted."""
        async with self._lock:
            # A new cell supersedes the pending snapshot window: its own end
            # schedules a fresh one, so the file never lags the namespace by
            # an earlier cell's state.
            self._cancel_snapshot()
            try:
                await self._ensure_started()
            except ReplUnavailable as exc:
                return ReplResult(text=f"repl unavailable: {exc}", status="error")
            limit = timeout if timeout is not None else self.default_timeout
            self._reset_capture()
            self._cell_skill_tasks = set()
            self._start_clock()
            self._seq += 1
            ident = self._seq
            frame = json.dumps({"op": "execute", "id": ident, "code": code})
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write((frame + "\n").encode())
                await self._proc.stdin.drain()
            except (ConnectionResetError, BrokenPipeError):
                await self.close(force=True)
                return ReplResult(
                    text="[the kernel had exited; it will restart on the next "
                         "call — variables and imports are gone]",
                    status="error", restarted=True)
            cell = asyncio.get_running_loop().create_task(
                self._read_cell(on_output))
            try:
                while True:
                    remaining = limit - self._elapsed()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    done, _ = await asyncio.wait(
                        {cell}, timeout=min(remaining, 0.1))
                    if done:
                        return cell.result()
            except asyncio.TimeoutError:
                return await self._interrupt("timeout", limit, cell)
            except asyncio.CancelledError:
                # Escape / /cancel: interrupt the cell, preserve the namespace
                # when it yields, then let the turn unwind.
                await self._interrupt("cancel", self._elapsed(), cell)
                raise
            finally:
                if not cell.done():
                    cell.cancel()
                self._cell_skill_tasks = set()
                # Debounced: written once this session goes quiet, flushed on
                # a clean stop (see flush_snapshot). Only a live kernel that
                # carries a snapshot path has anything to write.
                self._schedule_snapshot()

    async def _interrupt(
        self, kind: str, seconds: float, cell: asyncio.Task,
    ) -> ReplResult:
        """SIGINT the kernel, wait the grace, and shape the outcome.

        ``kind`` is ``timeout`` (the deadline) or ``cancel`` (the turn was
        cancelled); ``cancel`` re-raises after the cleanup."""
        pending = next(iter(self._pending_capabilities.values()), None)
        # Stop the host requests this cell started; the cell's own task and
        # any background task it created are separate and keep running.
        for task in list(self._cell_skill_tasks):
            task.cancel()
        partial = self._captured()
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                try:
                    proc.send_signal(signal.SIGINT)
                except ProcessLookupError:
                    pass
        result: ReplResult | None = None
        try:
            result = await asyncio.wait_for(
                asyncio.shield(cell), timeout=INTERRUPT_GRACE)
        except asyncio.TimeoutError:
            result = None
        except asyncio.CancelledError:
            # Our own caller was cancelled again while we waited: treat it as
            # "did not yield" and let the escalation path re-raise.
            result = None
        except Exception:
            result = None

        if result is not None:
            self._restarted = False
            if result.status != "aborted":
                # It finished on its own inside the grace (its last frame was
                # already queued when the deadline hit; the SIGINT may have
                # landed in the idle loop). Nothing was cut short, so the
                # result stands and no interrupt notice is added.
                return ReplResult(
                    text=result.text, status=result.status, restarted=False)
            # The cell yielded to the interrupt. Its variables, imports and
            # background tasks are still there, so the model continues in the
            # same namespace.
            notice = self._interrupt_notice(kind, seconds, pending, result)
            return ReplResult(
                text=_join(result.text, notice), status="aborted",
                restarted=False)

        # It will not yield (a C-level block, a wedged syscall): kill the
        # process group and restart on the next call. This path is rare.
        if not cell.done():
            cell.cancel()
        await self.close(force=True)
        self._restarted = False
        if kind == "cancel":
            raise asyncio.CancelledError()
        text = _join(
            partial,
            f"[cell timed out after {int(seconds)}s and would not yield to an "
            "interrupt; the kernel was restarted, so its variables and "
            "imports are gone. The bash() shell is a separate process, so "
            "cwd and exported variables there survive. The output above is "
            "what the cell printed before the timeout]",
        )
        return ReplResult(text=text, status="timeout", restarted=True)

    @staticmethod
    def _interrupt_notice(
        kind: str, seconds: float, pending: str | None, result: ReplResult,
    ) -> str:
        """The line appended to an interrupted cell's output.

        Naming the interrupter (rather than only the deadline) is what tells
        the model whether its code was at fault: an interrupt while waiting
        on ``ask_user`` means the *question* ran out of time, not the cell.
        """
        if pending == "ask_user":
            return ("[interrupted while waiting on ask_user — the user did "
                    "not answer]")
        if pending:
            return (f"[interrupted while waiting on {pending} — the call did "
                    "not finish; variables and imports survived; the output "
                    "above is what was printed]")
        why = "timed out" if kind == "timeout" else "was interrupted"
        return (
            f"[cell {why} after {seconds:g}s; variables and imports "
            "survived; the output above is what was printed]")

    async def prune(self, limit_bytes: int = 16 * 1024 * 1024) -> dict[str, list[str]]:
        """Delete variables above ``limit_bytes`` from the live namespace.

        Returns ``{"kept": [...], "removed": [...]}``. A kernel that was
        never started has nothing to prune; a dead one is simply skipped."""
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                return {"kept": [], "removed": []}
            try:
                await self._ensure_started()
            except ReplUnavailable:
                return {"kept": [], "removed": []}
            self._seq += 1
            self._send_frame(
                {"op": "prune", "id": self._seq, "limit": limit_bytes})
            deadline = asyncio.get_running_loop().time() + PRUNE_TIMEOUT
            event = await self._read_until(
                deadline, lambda event: event.get("event") == "pruned")
            if event is None:
                return {"kept": [], "removed": []}
            return {
                "kept": list(event.get("kept") or []),
                "removed": list(event.get("removed") or []),
            }

    # ------------------------------------------------------------------
    # snapshots: suspend/restore frame for the namespace

    def _cancel_snapshot(self) -> None:
        task = self._snapshot_task
        self._snapshot_task = None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_snapshot(self) -> None:
        """Snapshot once the kernel has been quiet for ``snapshot_delay``.

        An agent making twenty quick cells then costs one write; a new cell
        cancels the window (its own end reschedules it), and a clean stop
        flushes it. Best effort by design: a snapshot that fails never fails
        the cell that produced it."""
        if self.snapshot_path is None or self._proc is None:
            return
        self._cancel_snapshot()
        self._snapshot_task = asyncio.get_running_loop().create_task(
            self._debounced_snapshot())

    async def _debounced_snapshot(self) -> None:
        try:
            await asyncio.sleep(self.snapshot_delay)
            await self.save_snapshot()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # never let a snapshot break a session
            self.snapshot_error = f"{type(exc).__name__}: {exc}"

    async def save_snapshot(
        self,
        *,
        path: Path | None = None,
        max_var: int = SNAPSHOT_VAR_LIMIT,
        max_total: int = SNAPSHOT_TOTAL_LIMIT,
    ) -> dict[str, list[str]] | None:
        """Pickle the namespace into ``path`` (default: the session's file).

        Returns the manifest ``{"saved", "skipped", "pruned"}``, or None
        when there is nothing to write to or no live kernel. The two caps
        are applied *inside* the kernel while pickling, so a variable too
        big to keep is never sent over the pipe at all.
        """
        async with self._lock:
            return await self._save_snapshot_locked(
                path=path, max_var=max_var, max_total=max_total)

    async def _save_snapshot_locked(
        self,
        *,
        path: Path | None = None,
        max_var: int = SNAPSHOT_VAR_LIMIT,
        max_total: int = SNAPSHOT_TOTAL_LIMIT,
    ) -> dict[str, list[str]] | None:
        """The body of :meth:`save_snapshot`, with the lock already held.

        A caller that took the lock for its own reasons (a flush bounded on
        it) calls this instead, so the two never nest on the same lock."""
        target = path or self.snapshot_path
        if target is None:
            return None
        if self._proc is None or self._proc.returncode is not None:
            return None
        parts: dict[str, list[bytes]] = {}
        self._seq += 1
        self._send_frame({
            "op": "snapshot", "id": self._seq,
            "max_var": max_var, "max_total": max_total,
        })
        deadline = asyncio.get_running_loop().time() + SNAPSHOT_TIMEOUT

        def handle(event: dict) -> bool:
            kind = event.get("event")
            if kind == "snapshot_part":
                name = event.get("name")
                if isinstance(name, str):
                    parts.setdefault(name, []).append(
                        _b64decode(event.get("data")))
                return False
            return kind in ("snapshot_done", "snapshot_failed")

        event = await self._read_until(deadline, handle)
        if event is None or event.get("event") == "snapshot_failed":
            self.snapshot_error = (
                (event or {}).get("error") or "the kernel did not answer"
            )
            return None
        saved = [name for name in event.get("saved") or []
                 if name in parts]
        payload = {
            "version": SNAPSHOT_VERSION,
            "saved": {name: b"".join(parts[name]) for name in saved},
            "skipped": list(event.get("skipped") or []),
            "pruned": list(event.get("pruned") or []),
        }
        try:
            write_snapshot(target, payload)
        except OSError as exc:
            self.snapshot_error = f"{type(exc).__name__}: {exc}"
            return None
        self.snapshot_error = None
        return {
            "saved": saved,
            "skipped": payload["skipped"],
            "pruned": payload["pruned"],
        }

    async def flush_snapshot(self, wait: float = 5.0) -> None:
        """Write the pending snapshot now (a clean stop inside the window).

        Bounded on the lock: a cell that is somehow still running must not
        hold a shutdown open (its own end reschedules the write)."""
        if self.snapshot_path is None or self._proc is None:
            return
        self._cancel_snapshot()
        try:
            try:
                await asyncio.wait_for(self._lock.acquire(), wait)
            except TimeoutError:
                return
            try:
                await self._save_snapshot_locked()
            finally:
                self._lock.release()
        except Exception as exc:
            self.snapshot_error = f"{type(exc).__name__}: {exc}"

    async def restore_snapshot(
        self, *, path: Path | None = None, timeout: float = RESTORE_TIMEOUT,
    ) -> dict[str, Any]:
        """Install the saved namespace into a fresh kernel.

        Returns ``{"ok": bool, ...}``: ``ok`` with the restored names, or a
        ``reason`` of ``"none"`` (no file), ``"corrupt"`` (unreadable or
        from another build) or ``"failed"`` (the kernel refused it, or did
        not finish in ``timeout``). Nothing is installed unless every value
        loads, so a failure is always an empty kernel.
        """
        target = path or self.snapshot_path
        if target is None:
            return {"ok": False, "reason": "none"}
        try:
            payload = read_snapshot(target)
        except FileNotFoundError:
            return {"ok": False, "reason": "none"}
        except SnapshotError as exc:
            return {"ok": False, "reason": "corrupt", "error": str(exc)}
        async with self._lock:
            try:
                await self._ensure_started()
            except ReplUnavailable as exc:
                return {"ok": False, "reason": "failed", "error": str(exc)}
            for name, blob in payload["saved"].items():
                for seq, start in enumerate(
                    range(0, len(blob), SNAPSHOT_CHUNK)
                ):
                    self._send_frame({
                        "op": "restore_part", "name": name, "seq": seq,
                        "data": _b64encode(blob[start:start + SNAPSHOT_CHUNK]),
                    })
            self._seq += 1
            self._send_frame({"op": "restore_end", "id": self._seq})
            deadline = asyncio.get_running_loop().time() + timeout
            event = await self._read_until(
                deadline, lambda event: event.get("event") == "restored")
            if event is None:
                # A loader that will not finish is a wedged kernel: kill it
                # rather than leave a half-built namespace running.
                await self.close(force=True)
                return {"ok": False, "reason": "failed",
                        "error": f"no answer in {timeout:g}s"}
            if not event.get("ok"):
                return {"ok": False, "reason": "failed",
                        "error": event.get("error") or "the kernel refused it"}
            return {"ok": True, "names": list(event.get("names") or [])}

    async def _read_until(
        self, deadline: float, handler: Callable[[dict], bool],
    ) -> dict | None:
        """Read kernel frames until ``handler`` claims one (or time is up).

        Frames the caller did not ask for are not lost: cell output is queued
        for the next cell's ``[background output]`` block and a host request
        is dispatched, so a snapshot never swallows an ask_user that a
        background task happens to make while it runs."""
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        while True:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                return None
            try:
                line = await asyncio.wait_for(
                    proc.stdout.readline(), remaining)
            except asyncio.TimeoutError:
                return None
            if not line:
                return None
            try:
                event = json.loads(line)
            except ValueError:
                self._background.append(line.decode(errors="replace"))
                continue
            if handler(event):
                return event
            kind = event.get("event")
            if kind == "stream":
                self._background.append(event.get("text", ""))
            elif kind == "host_request":
                self._dispatch_skill(event)

    def _reset_capture(self) -> None:
        self._head = []
        self._tail = deque()
        self._head_size = 0
        self._tail_size = 0

    def _keep(self, text: str, on_output: Callable[[str], None] | None) -> None:
        if on_output is not None:
            on_output(text)
        if self._head_size + len(text) <= _CAPTURE_HEAD:
            self._head.append(text)
            self._head_size += len(text)
            return
        self._tail.append(text)
        self._tail_size += len(text)
        while len(self._tail) > 1 and self._tail_size > _CAPTURE_TAIL:
            self._tail_size -= len(self._tail.popleft())

    def _captured(self) -> str:
        return "".join(self._head) + "".join(self._tail)

    def _dispatch_skill(self, event: dict) -> None:
        """Run one host_request as a task (the cell awaits its reply)."""
        task = asyncio.get_running_loop().create_task(self._run_skill(event))
        self._skill_tasks.add(task)
        self._cell_skill_tasks.add(task)
        task.add_done_callback(self._skill_tasks.discard)

    async def _read_cell(
        self,
        on_output: Callable[[str], None] | None,
    ) -> ReplResult:
        started = False
        result_text = ""
        error_text = ""
        status = "ok"

        assert self._proc is not None and self._proc.stdout is not None
        while True:
            line = await self._proc.stdout.readline()
            if not line:
                # The kernel died mid-cell (OOM, os._exit, kill -9).
                self._proc = None
                self._argv = None
                return ReplResult(
                    text=_join(
                        self._captured(),
                        "[the kernel exited during the cell; it will restart on "
                        "the next call — variables and imports are gone]",
                    ),
                    status="error", restarted=True)
            try:
                event = json.loads(line)
            except ValueError:
                # Not ours (should not happen: the framing channel is a dup
                # of fd 1). Keep it as output rather than corrupting the cell.
                self._keep(line.decode(errors="replace"), on_output)
                continue
            kind = event.get("event")
            if kind == "stream":
                text = event.get("text", "")
                if started:
                    self._keep(text, on_output)
                else:
                    # Arrived before the kernel acknowledged this cell: a
                    # background task from an earlier one printed it.
                    self._background.append(text)
            elif kind == "started":
                started = True
            elif kind == "host_request":
                # A skill call: dispatch it as a task so the cell can be
                # awaiting it (the reply comes back on stdin).
                self._dispatch_skill(event)
            elif kind == "done":
                status = event.get("status", "ok")
                result_text = event.get("result", "") or ""
                error_text = event.get("error", "") or ""
                break

        # A stream frame can still be inside the pipe when ``done`` arrives
        # (the kernel's pump thread forwards asynchronously). Drain briefly so
        # the cell's own last lines are not attributed to the next cell.
        for _ in range(_DRAIN_FRAMES):
            assert self._proc is not None and self._proc.stdout is not None
            try:
                line = await asyncio.wait_for(
                    self._proc.stdout.readline(), _DRAIN_TIMEOUT)
            except asyncio.TimeoutError:
                break
            if not line:
                break
            try:
                event = json.loads(line)
            except ValueError:
                self._keep(line.decode(errors="replace"), on_output)
                continue
            if event.get("event") == "host_request":
                # A background task calling a skill after the cell ended: it
                # must still be answered, or the task would hang forever.
                self._dispatch_skill(event)
                continue
            if event.get("event") != "stream":
                continue
            self._keep(event.get("text", ""), on_output)

        prefix = ""
        if self._background:
            prefix = "[background output]\n" + "".join(self._background)
            self._background.clear()
        restarted = self._restarted
        self._restarted = False
        text = _join(prefix, self._captured(), result_text, error_text)
        if status not in ("ok", "aborted") and not text:
            text = "the cell failed without output"
        return ReplResult(text=text, status=status, restarted=restarted)

    async def _run_skill(self, event: dict) -> None:
        """Run one host_request and reply on the kernel's stdin."""
        ident = event.get("id")
        name = event.get("name", "")
        args = event.get("args") or {}
        handler = self.skills.get(name)
        if ident is not None:
            self._pending_capabilities[ident] = name
        paused = name in PAUSE_HOST_WAIT
        if paused:
            self._host_wait_begin()
        try:
            if handler is None:
                raise SkillError(
                    f"{name}() is not available in this session "
                    f"(available: {', '.join(sorted(self.skills)) or 'none'})")
            value = await handler(**args)
            reply = {
                "op": "host_reply", "id": ident, "ok": True,
                "result": value if isinstance(value, str) else str(value),
            }
        except SkillError as exc:
            # The refusal as written: the cell raises SkillError with it, so
            # the model reads the message, not a harness class name.
            reply = {"op": "host_reply", "id": ident, "ok": False,
                     "error": str(exc)}
        except Exception as exc:  # a bug in a handler: name its type
            reply = {
                "op": "host_reply", "id": ident, "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            if paused:
                self._host_wait_end()
            if ident is not None:
                self._pending_capabilities.pop(ident, None)
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            return
        try:
            proc.stdin.write((json.dumps(reply) + "\n").encode())
            await proc.stdin.drain()
        except (ConnectionResetError, BrokenPipeError):
            pass


def _join(*parts: str) -> str:
    """Join non-empty parts with newlines, without doubling separators."""
    cleaned = [part.rstrip("\n") for part in parts if part and part.strip()]
    return "\n".join(cleaned)
