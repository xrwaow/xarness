"""The repl interface: kernel protocol, skills, tool set and prompt wiring.

The kernel tests run the interpreter directly (no bwrap, no container), so
they are fast and portable: the protocol, the namespace and the skills are
the same code path a sandboxed session uses.

Async tests follow the suite's style: a sync test driving ``asyncio.run``.
"""

import asyncio
import contextlib
import json
import pickle
import subprocess
import sys

import dill
import pytest

from xarness import prompts, protocol, session_store
from xarness.config import ProviderProfile, SandboxSettings
from xarness.conversation import Conversation, ToolCall
from xarness.errors import SessionError
from xarness.protocol import (
    ContentDelta,
    RoundComplete,
    SendMessage,
    SetMode,
    ToolCallArgumentsDone,
    ToolCallStarted,
    Usage,
)
from xarness.repl import (
    KERNEL_API,
    KERNEL_SOURCE,
    SNAPSHOT_PRE_PRUNE_KEEP,
    SNAPSHOT_VERSION,
    ReplSession,
    ReplUnavailable,
    SkillError,
    default_interpreter,
    read_snapshot,
    write_snapshot,
)
from xarness.sandbox import SandboxConfig, SandboxRuntime, SandboxSession
from xarness.session import MUTATING_TOOLS, Session, SessionParts
from xarness.session_store import StoredSession
from xarness.surface import SURFACES, clamp_interface, clamp_mode
from xarness.tools import (
    ToolResult,
    build_capabilities,
    build_registry,
    build_repl_skills,
)
from xarness.workspace import open_workspace

PROFILE = ProviderProfile(
    base_url="https://api.example.test/v1", model_id="test-model", max_context=1000,
)


# ----------------------------------------------------------------------
# helpers


def host_config(tmp_path) -> SandboxConfig:
    """An unsandboxed config: the kernel runs on this interpreter, no bwrap."""
    settings = SandboxSettings(use_sandbox=False, enable_tracking=False)
    return SandboxConfig.from_settings(tmp_path, settings, None)


def make_session(
    tmp_path, *, mode="write", interface="repl", no_save=True,
    kernel_interpreter: str | None = None,
) -> Session:
    """One unsaved session on the host interpreter (no bwrap, no container).

    ``kernel_interpreter`` overrides the kernel's Python: the snapshot tests
    need ``sys.executable`` so ``dill`` (a declared dependency, therefore
    installed in the venv running the tests) is importable there. A kernel
    that only has whatever ``python3`` resolves to still works — it just
    cannot snapshot.
    """
    settings = SandboxSettings(use_sandbox=False, enable_tracking=False)
    config = SandboxConfig.from_settings(tmp_path, settings, None)
    runtime = SandboxRuntime(
        config=config,
        shell=SandboxSession(config, default_timeout=30),
        name="test",
        settings=settings,
    )
    session = Session(
        name="test", workspace=tmp_path, profile=PROFILE, profile_name="test",
        api_key="key", sandbox=runtime, mode=mode, interface=interface,
        no_save=no_save,
    )
    if kernel_interpreter and session._repl is not None:
        session._repl.interpreter = kernel_interpreter
    return session


def _fake_spec(server: str, name: str):
    """Minimal McpToolMeta stand-in for capability tests."""
    from types import SimpleNamespace

    return SimpleNamespace(
        server=server, name=name, description=f"{name} tool",
        input_schema={"type": "object", "properties": {}},
        exposed_name=f"mcp__{server}__{name}")


def _git(repo, *args: str) -> str:
    """Real git, like tests/test_workspace.py: this test needs a repo.

    ``git init`` is the one environmental precondition, so it skips (the
    way the bwrap tests do) where git cannot write — a read-only shim."""
    result = subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=False,
    )
    if result.returncode != 0 and args and args[0] == "init":
        pytest.skip(f"no usable git here: {result.stderr.strip()}")
    assert result.returncode == 0, f"git {' '.join(args)}: {result.stderr}"
    return result.stdout


class _ScriptedClient:
    """Replays scripted rounds, keeping what the session sent the provider."""

    def __init__(self, rounds: list[list]) -> None:
        self.rounds = list(rounds)
        self.wire: list[tuple[list[dict], list[dict] | None]] = []

    async def stream(self, wire_messages, tools=None):
        self.wire.append((list(wire_messages), tools))
        for event in (self.rounds.pop(0) if self.rounds else []):
            yield event


@contextlib.asynccontextmanager
async def kernel(timeout: float = 10, interpreter: str = ""):
    """One host-interpreter kernel, closed afterwards."""
    session = ReplSession(None, default_timeout=timeout, interpreter=interpreter)
    try:
        yield session
    finally:
        await session.close(force=True)


@contextlib.asynccontextmanager
async def snapshot_kernel(timeout: float = 10):
    """A kernel whose Python is this one, so ``dill`` is importable."""
    async with kernel(timeout, interpreter=sys.executable) as session:
        yield session


# ----------------------------------------------------------------------
# kernel protocol


def test_every_documented_skill_is_defined_in_the_kernel():
    """The prompt's table and the kernel's namespace cannot drift."""
    for function in KERNEL_API:
        if function.renders:
            assert f"async def {function.name}(" in KERNEL_SOURCE
            for param in function.params:
                assert param in KERNEL_SOURCE
        else:
            assert f"{function.name} = _Mcp()" in KERNEL_SOURCE


def test_the_surface_table_keeps_repl_at_three_native_tools() -> None:
    assert SURFACES["tools"].native is None
    assert SURFACES["repl"].native == frozenset(
        {"repl", "subagent", "ask_user"})


def test_a_skill_refusal_reads_as_one_cell_frame():
    """The harness must not narrate itself: a refusal is the cell's line that
    called the skill, then the message — no ``_host`` frame, no ``<string>``
    (the kernel source), no internal ``_SkillError`` class name."""

    async def go():
        async with kernel() as k:
            refusal = (
                'edit 1: old_string is not unique (2 matches); include more '
                'surrounding context, or set "replace_all": true on that edit'
            )

            async def edit_file(path, edits):
                raise SkillError(refusal)

            async def buggy(**kwargs):
                raise ValueError("boom")

            k.skills = {"edit_file": edit_file, "read_file": buggy}
            refused = await k.execute("await edit_file(path='x', edits=[])")
            assert refused.status == "error"
            assert refused.text.count("Traceback") == 1
            assert '  File "<cell>", line 1, in <module>' in refused.text
            assert "<string>" not in refused.text
            assert "_host" not in refused.text
            assert "_SkillError" not in refused.text
            assert "RuntimeError" not in refused.text
            assert refused.text.rstrip().endswith(refusal)

            # A bug in a handler keeps its own class name, so the model can
            # tell "the harness broke" from "my arguments were wrong".
            broken = await k.execute("await read_file(path='x')")
            assert broken.status == "error"
            assert broken.text.rstrip().endswith("SkillError: ValueError: boom")

    asyncio.run(go())


def test_the_namespace_persists_and_the_last_expression_is_echoed():
    async def go():
        async with kernel() as k:
            assert (await k.execute("x = 41")).text == ""
            result = await k.execute("x + 1")
            assert result.status == "ok"
            assert result.text == "42"
            # A None-returning expression echoes nothing.
            assert (await k.execute("print(x)")).text == "41"

    asyncio.run(go())


def test_top_level_await_works_and_output_streams_live():
    async def go():
        async with kernel() as k:
            chunks: list[str] = []
            result = await k.execute(
                "import asyncio\n"
                "print('start')\n"
                "await asyncio.sleep(0)\n"
                "6 * 7\n",
                on_output=chunks.append,
            )
            assert result.status == "ok"
            assert "start" in result.text and "42" in result.text
            assert any("start" in chunk for chunk in chunks)

    asyncio.run(go())


def test_traceback_names_the_cell_line_and_keeps_the_kernel():
    async def go():
        async with kernel() as k:
            result = await k.execute("def f():\n    return 1 / 0\n\nf()")
            assert result.status == "error"
            assert "ZeroDivisionError" in result.text
            # The cell's own frames only: no kernel frames, real source lines.
            assert 'File "<cell>", line 4, in <module>' in result.text
            assert 'File "<cell>", line 2, in f' in result.text
            assert "return 1 / 0" in result.text
            # Still alive and stateful after the error.
            await k.execute("y = 5")
            assert (await k.execute("y")).text == "5"

    asyncio.run(go())


def test_a_raw_fd_write_cannot_corrupt_the_framing():
    async def go():
        async with kernel() as k:
            result = await k.execute(
                "import os\nos.write(1, b'raw fd\\n')\nprint('after')")
            assert result.status == "ok"
            assert "raw fd" in result.text and "after" in result.text

    asyncio.run(go())


def test_system_exit_is_reported_not_fatal():
    async def go():
        async with kernel() as k:
            result = await k.execute("import sys\nsys.exit(3)")
            assert result.status == "error"
            assert "SystemExit" in result.text
            assert (await k.execute("1 + 1")).text == "2"

    asyncio.run(go())


def test_skills_round_trip_their_values_and_raise_their_errors():
    async def go():
        async with kernel() as k:
            seen: list[dict] = []

            async def bash(command, timeout_seconds=None):
                seen.append(
                    {"command": command, "timeout_seconds": timeout_seconds})
                return "[exit 0]"

            async def broken(**kwargs):
                raise RuntimeError("nope")

            # Only the documented skills are in the kernel's namespace, so a
            # handler table has to be keyed by those names.
            k.skills = {"bash": bash, "read_file": broken}
            result = await k.execute("await bash(command='ls')")
            assert result.status == "ok"
            assert seen == [{"command": "ls", "timeout_seconds": None}]
            assert "'[exit 0]'" in result.text  # a REPL echoes the value

            failed = await k.execute("await read_file(path='x')")
            assert failed.status == "error"
            assert "RuntimeError: nope" in failed.text

            # A skill the host did not register raises at the call site, with
            # the available set spelled out.
            missing = await k.execute("await mcp(server='s', tool='t')")
            assert missing.status == "error"
            assert "mcp() is not available in this session" in missing.text
            assert "available: bash, read_file" in missing.text

    asyncio.run(go())


def test_a_task_the_cell_creates_is_shown_not_awaited():
    async def go():
        async with kernel() as k:
            # A bare task expression must not block the cell until the task
            # ends: a background task is the whole point of a persistent REPL.
            result = await asyncio.wait_for(
                k.execute(
                    "import asyncio, time\n"
                    "async def bg():\n"
                    "    await asyncio.sleep(30)\n"
                    "asyncio.get_running_loop().create_task(bg())"),
                timeout=5)
            assert result.status == "ok"
            assert "Task" in result.text

            # A coroutine the cell produced without awaiting is run for it.
            awaited = await k.execute(
                "import asyncio\n"
                "async def value():\n"
                "    await asyncio.sleep(0)\n"
                "    return 'coro'",
            )
            assert awaited.status == "ok"
            assert (await k.execute("await value()")).text == "'coro'"
            assert (await k.execute("value()")).text == "'coro'"

    asyncio.run(go())


def test_background_output_rides_the_next_cell():
    async def go():
        async with kernel() as k:
            # Long enough that the print lands clearly between cells: the host
            # drains a few milliseconds after ``done`` so a cell's own tail
            # output cannot be attributed to the next one.
            await k.execute(
                "import asyncio\n"
                "async def bg():\n"
                "    await asyncio.sleep(0.15)\n"
                "    print('late')\n"
                "asyncio.get_running_loop().create_task(bg())\n")
            await asyncio.sleep(0.5)
            result = await k.execute("1")
            assert "late" in result.text
            assert "[background output]" in result.text

    asyncio.run(go())


def test_timeout_interrupts_the_cell_and_keeps_the_namespace():
    async def go():
        async with kernel(timeout=0.5) as k:
            assert (await k.execute("x = 41")).status == "ok"
            interrupted = await k.execute("import time\ntime.sleep(30)")
            assert interrupted.status == "aborted"
            assert "variables and imports survived" in interrupted.text
            # The namespace really is still there.
            kept = await k.execute("x + 1")
            assert kept.status == "ok"
            assert kept.text == "42"

    asyncio.run(go())


def test_a_cell_that_ignores_sigint_is_killed_and_restarted():
    """Escalation is the rare path: after the grace, kill the group."""

    async def go():
        async with kernel(timeout=0.5) as k:
            assert (await k.execute("x = 41")).status == "ok"
            stuck = await k.execute(
                "import signal, time\n"
                "signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
                "time.sleep(30)")
            assert stuck.status == "timeout"
            assert stuck.restarted is True
            assert "would not yield" in stuck.text
            fresh = await k.execute("x")
            assert fresh.status == "error"
            assert "NameError" in fresh.text

    asyncio.run(go())


def test_a_background_task_survives_an_interrupt():
    async def go():
        async with kernel(timeout=5) as k:
            await k.execute(
                "import asyncio\n"
                "async def bg():\n"
                "    await asyncio.sleep(0.5)\n"
                "    print('bg done')\n"
                "asyncio.get_running_loop().create_task(bg())")
            interrupted = await k.execute("while True: pass", timeout=0.2)
            assert interrupted.status == "aborted"
            later = await k.execute("await asyncio.sleep(0.6)")
            assert "bg done" in later.text

    asyncio.run(go())


def test_a_host_request_wait_does_not_consume_the_cell_deadline():
    async def go():
        async with kernel(timeout=0.3) as k:
            async def ask_user(**kwargs):
                await asyncio.sleep(0.8)
                return "answered"

            k.skills = {"ask_user": ask_user}
            result = await k.execute("await ask_user(questions=[])")
            assert result.status == "ok"
            assert "answered" in result.text

    asyncio.run(go())


def test_the_framing_survives_an_interrupt_mid_stream():
    """The interrupt lands while the cell is writing to fd 1, so the pump
    thread is mid-chunk when the KeyboardInterrupt arrives. The protocol
    channel is a private dup of fd 1, so the frames must still line up: the
    next cell parses, and the interrupted one reports as aborted rather than
    as a decode error."""

    async def go():
        chunks: list[str] = []
        async with kernel(timeout=0.3) as k:
            result = await k.execute(
                "import time\n"
                "while True:\n"
                "    print('y' * 200)\n"
                "    time.sleep(0.01)",
                on_output=chunks.append, timeout=0.3)
            assert result.status == "aborted"
            assert any("y" in chunk for chunk in chunks)
            kept = await k.execute("1 + 1")
            assert kept.status == "ok" and kept.text == "2"

    asyncio.run(go())


def test_prune_removes_over_cap_variables_and_names_survivors():
    async def go():
        async with kernel() as k:
            await k.execute("big = 'x' * 100000\nsmall = 1\nimport json")
            report = await k.prune(limit_bytes=50000)
            assert report["removed"] == ["big"]
            assert "small" in report["kept"] and "json" in report["kept"]
            result = await k.execute("print('big' in globals(), small)")
            assert result.text.strip() == "False 1"

    asyncio.run(go())


def test_a_closed_kernel_reports_the_restart_on_the_next_cell():
    async def go():
        async with kernel() as k:
            assert (await k.execute("z = 9")).status == "ok"
            await k.close()
            result = await k.execute("1 + 1")
            assert result.status == "ok"
            assert result.restarted is True
            assert result.text == "2"

    asyncio.run(go())


def test_an_unstartable_kernel_is_an_error_result_not_a_crash():
    async def go():
        session = ReplSession(None, interpreter="/nonexistent/python")
        result = await session.execute("1")
        assert result.status == "error"
        assert "repl unavailable" in result.text
        with pytest.raises(ReplUnavailable):
            await session._ensure_started()

    asyncio.run(go())


def test_the_per_variable_cap_skips_and_names_the_big_one(tmp_path):
    """TODO §4 item 15: the cap is applied *inside* the kernel.

    A variable too big to keep is never sent over the pipe at all, so the
    snapshot cannot become the slow thing; it is named in the manifest so a
    reader knows what is missing rather than silently getting less."""

    async def go():
        path = tmp_path / "kernel.snapshot"
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            assert (await k.execute(
                "small = 1\nbig = b'0' * 200000\nother = 2"
            )).status == "ok"
            manifest = await k.save_snapshot(max_var=100_000)
            assert manifest["saved"] == ["other", "small"]
            assert manifest["skipped"] == ["big"]
            assert manifest["pruned"] == []
            # Really absent, not merely reported absent.
            payload = read_snapshot(path)
            assert sorted(payload["saved"]) == ["other", "small"]
            assert payload["skipped"] == ["big"]

        # The budget lifted: the same namespace keeps everything.
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            assert (await k.restore_snapshot()) == {
                "ok": True, "names": ["other", "small"]}
            result = await k.execute("print('big' in globals(), small + other)")
            assert result.text.strip() == "False 3"

    asyncio.run(go())


def test_the_aggregate_cap_prunes_what_does_not_fit(tmp_path):
    """TODO §4 item 15: three medium variables, a two-variable budget.

    ``skipped`` is "this one alone is too big", ``pruned`` is "the namespace
    ran out of room" — different words for a reader, and the survivors are
    the first names in scope order so the outcome is reproducible."""

    async def go():
        path = tmp_path / "kernel.snapshot"
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            assert (await k.execute(
                "a = b'a' * 100000\nb = b'b' * 100000\nc = b'c' * 100000"
            )).status == "ok"
            manifest = await k.save_snapshot(
                max_var=10_000_000, max_total=250_000)
            assert manifest["saved"] == ["a", "b"]
            assert manifest["pruned"] == ["c"]
            assert manifest["skipped"] == []
            payload = read_snapshot(path)
            assert (sum(len(blob) for blob in payload["saved"].values())
                    <= 250_000)

    asyncio.run(go())


def test_a_missing_snapshot_is_an_ordinary_resume(tmp_path):
    async def go():
        async with snapshot_kernel() as k:
            k.snapshot_path = tmp_path / "nope.snapshot"
            assert (await k.restore_snapshot()) == {
                "ok": False, "reason": "none"}
            # And a kernel with no snapshot path at all is the same case.
            bare = ReplSession(None, interpreter=sys.executable)
            try:
                assert (await bare.restore_snapshot()) == {
                    "ok": False, "reason": "none"}
            finally:
                await bare.close(force=True)

    asyncio.run(go())


def test_a_corrupt_snapshot_is_a_restore_error_never_a_partial_namespace(
    tmp_path,
):
    """TODO §4 item 15: an unreadable file is reported, not half-installed.

    The whole file is validated before a single chunk reaches a kernel, so a
    truncated or foreign-version snapshot leaves an empty namespace and says
    why — the resume notice then names the problem instead of pretending the
    session is fresh."""

    async def go():
        path = tmp_path / "kernel.snapshot"
        path.write_bytes(b"\x80\x04not a pickle at all")
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            report = await k.restore_snapshot()
            assert report["ok"] is False
            assert report["reason"] == "corrupt"
            assert "unreadable" in report["error"]
            # Empty, not partially installed, and the kernel still works.
            # (The harness's own API is in scope by construction; nothing
            # else may be.)
            harness = sorted(function.name for function in KERNEL_API)
            assert (await k.execute(
                "print(sorted(n for n in globals() if not n.startswith('_')))")
            ).text.strip() == str(harness)

        # A file from a build that wrote a different shape is the same case.
        write_snapshot(path, {"version": SNAPSHOT_VERSION + 1, "saved": {}})
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            report = await k.restore_snapshot()
            assert report["ok"] is False
            assert report["reason"] == "corrupt"
            assert "different build" in report["error"]

    asyncio.run(go())


def test_a_value_that_will_not_load_installs_nothing(tmp_path):
    """A snapshot is all-or-nothing: `_restore` loads every value into a
    scratch dict before touching the namespace, so one dead blob (a class
    whose module is gone) cannot leave a session half restored."""

    async def go():
        path = tmp_path / "kernel.snapshot"
        write_snapshot(path, {
            "version": SNAPSHOT_VERSION,
            "saved": {"good": dill.dumps(1), "bad": b"\x80\x04 nonsense"},
        })
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            report = await k.restore_snapshot()
            assert report["ok"] is False
            assert report["reason"] == "failed"
            assert (await k.execute("print('good' in globals())")).text.strip() \
                == "False"

    asyncio.run(go())


def test_a_restore_that_does_not_finish_is_bounded(tmp_path):
    """A loader that will not answer is a wedged kernel, not a hung session:
    the round trip gives up, kills the process, and reports a failure."""

    async def go():
        path = tmp_path / "kernel.snapshot"
        write_snapshot(path, {
            "version": SNAPSHOT_VERSION, "saved": {"x": dill.dumps(1)}})
        async with snapshot_kernel() as k:
            k.snapshot_path = path
            report = await k.restore_snapshot(timeout=0.0)
            assert report["ok"] is False
            assert report["reason"] == "failed"
            assert "no answer" in report["error"]
            assert k._proc is None

    asyncio.run(go())


def test_default_interpreter_is_the_project_venv_when_there_is_one(tmp_path):
    # No project markers: the interpreter is whatever python3 resolves to.
    assert default_interpreter(host_config(tmp_path)) == "python3"
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    config = host_config(tmp_path)
    # Unsandboxed and no venv on disk: still the plain interpreter.
    assert default_interpreter(config) == "python3"


# ----------------------------------------------------------------------
# interface selection and the tool set


def test_clamp_interface_composes_mode_and_container(tmp_path) -> None:
    unsandboxed = host_config(tmp_path)
    assert clamp_interface("repl", unsandboxed) == "repl"  # write mode
    unsandboxed.read_only = True
    # Plan mode without a container cannot make a kernel read-only.
    assert clamp_interface("repl", unsandboxed) == "tools"
    sandboxed_config = host_config(tmp_path)
    sandboxed_config.use_sandbox = True
    sandboxed_config.read_only = True
    assert clamp_interface("repl", sandboxed_config) == "repl"
    assert clamp_interface("tools", unsandboxed) == "tools"
    assert clamp_interface("repl", None) == "tools"
    # The host repl has no plan mode at all; a sandboxed one keeps it.
    assert clamp_mode("repl", host_config(tmp_path), "plan") == "write"
    assert clamp_mode("repl", sandboxed_config, "plan") == "plan"
    assert clamp_mode("tools", host_config(tmp_path), "plan") == "plan"


def test_repl_registry_has_exactly_three_tools(tmp_path) -> None:
    config = host_config(tmp_path)
    shell = SandboxSession(config)
    k = ReplSession(config)

    async def ask(questions):
        return []

    async def spawn(prompt, mode):
        return ""

    registry = build_registry(
        config, shell, mode="write", interface="repl", repl=k,
        ask_callback=ask, spawn_subagent=spawn,
    )
    assert [tool.name for tool in registry.tools()] == [
        "repl", "subagent", "ask_user"]
    schema = registry.schema()
    assert [entry["function"]["name"] for entry in schema] == [
        "repl", "subagent", "ask_user"]


def test_a_repl_cell_streams_through_the_registry(tmp_path) -> None:
    async def go():
        config = host_config(tmp_path)
        shell = SandboxSession(config)
        k = ReplSession(config)
        registry = build_registry(
            config, shell, mode="write", interface="repl", repl=k)
        chunks: list[str] = []
        try:
            result = await registry.call(
                "repl", json.dumps({"code": "print('hi')\n1 + 1"}),
                output_sink=chunks.append,
            )
            assert result.status == "ok"
            assert "hi" in result.content and "2" in result.content
            assert any("hi" in chunk for chunk in chunks)
        finally:
            await k.close(force=True)
            await shell.close(force=True)

    asyncio.run(go())


def test_repl_skills_are_the_same_capability_records(tmp_path) -> None:
    config = host_config(tmp_path)
    shell = SandboxSession(config)

    def caps(mode):
        return build_capabilities(
            config, shell, mode, interface="repl", repl=ReplSession(config))

    write = build_repl_skills(caps("write"))
    assert {"bash", "read_file", "write_file", "edit_file", "glob",
            "grep"} <= set(write)
    assert "repl" not in write
    assert "ask_user" not in write and "subagent" not in write

    plan = build_repl_skills(caps("plan"))
    assert {"bash", "read_file", "glob", "grep"} <= set(plan)
    # Read-only: the writing helpers are not registered at all.
    assert "write_file" not in plan and "edit_file" not in plan


def test_a_sandboxed_plan_repl_is_a_read_only_kernel(tmp_path) -> None:
    """Plan + container is the only supported read-only kernel.

    The workspace is mounted read-only, so ``bash`` stays (a command cannot
    write through the mount) and the writing helpers are not registered at
    all — the same rule the tools surface uses. No process is started here:
    the capability table and the provider's tool list are the assertion.
    """
    config = host_config(tmp_path)
    config.use_sandbox = True
    config.read_only = True
    shell = SandboxSession(config)
    repl = ReplSession(config)

    skills = build_repl_skills(
        build_capabilities(
            config, shell, "plan", interface="repl", repl=repl))
    assert "bash" in skills
    assert {"read_file", "glob", "grep"} <= set(skills)
    assert "write_file" not in skills and "edit_file" not in skills

    registry = build_registry(
        config, shell, mode="plan", interface="repl", repl=repl)
    assert [tool.name for tool in registry.tools()] == ["repl"]


def test_ask_user_and_subagent_skills(tmp_path) -> None:
    async def go():
        config = host_config(tmp_path)
        shell = SandboxSession(config)
        asked: list[str] = []

        async def ask(questions):
            asked.extend(q.question for q in questions)
            return ["yes"]

        async def spawn(prompt, mode):
            return f"{mode}:{prompt}"

        capabilities = build_capabilities(
            config, shell, "write", ask_callback=ask,
            spawn_subagent=spawn, interface="repl",
            repl=ReplSession(config))
        skills = build_repl_skills(capabilities)
        assert await skills["ask_user"](questions=[{"question": "go?"}]) == (
            "Q: go?\nA: yes")
        assert asked == ["go?"]
        assert await skills["subagent"](prompt="look") == "write:look"
        assert await skills["subagent"](prompt="look", mode="plan") == (
            "plan:look")

        # A plan-mode parent can only start plan children.
        plan_caps = build_capabilities(
            config, shell, "plan", spawn_subagent=spawn, interface="repl",
            repl=ReplSession(config))
        plan_skills = build_repl_skills(plan_caps)
        with pytest.raises(Exception, match="read-only"):
            await plan_skills["subagent"](prompt="look", mode="write")

    asyncio.run(go())


def test_mcp_capability_forwards_and_raises(tmp_path):
    async def go():
        class FakeMcp:
            def tool_specs(self):
                return [_fake_spec("s", "t"), _fake_spec("s", "boom")]

            def connected_server_names(self):
                return ["s"]

            def server_tool_names(self, server):
                return ["t", "boom"]

            async def call(self, server, tool, arguments):
                if tool == "boom":
                    return ToolResult(status="error", content="server said no")
                return ToolResult(
                    status="ok", content=f"{server}/{tool}: {arguments}")

        capabilities = build_capabilities(
            host_config(tmp_path), None, "write", mcp=FakeMcp(),
            interface="repl")
        skills = build_repl_skills(capabilities)
        assert await skills["mcp"](server="s", tool="t", n=1) == (
            "s/t: {'n': 1}")
        with pytest.raises(Exception, match="server said no"):
            await skills["mcp"](server="s", tool="boom")
        with pytest.raises(Exception, match="did you mean: boom"):
            await skills["mcp"](server="s", tool="boon")

    asyncio.run(go())


# ----------------------------------------------------------------------
# prompt


def test_the_prompt_describes_the_kernel_and_its_api(tmp_path) -> None:
    config = host_config(tmp_path)
    text = prompts.system_prompt(config, "write", interface="repl")
    assert "Interface: REPL" in text
    for function in KERNEL_API:
        if function.name != "repl":
            assert function.signature in text
    assert "Interface: REPL" not in prompts.system_prompt(config, "write")
    # The one option a model cannot guess the place of (extra="ignore" would
    # silently drop it) is documented where the model reads the API.
    assert "replace_all" in text
    assert "variables and imports survive" in text


def test_the_repl_prompt_names_the_mcp_namespace_not_every_tool(tmp_path) -> None:
    config = host_config(tmp_path)
    text = prompts.system_prompt(
        config, "write", interface="repl", mcp_servers=["exa-ai", "fs"])
    assert "mcp.<server>.<tool>" in text
    assert "dir(mcp.<server>)" in text
    assert "exa-ai, fs" in text

    tools_prompt = prompts.system_prompt(
        config, "write", mcp_servers=["exa-ai"])
    assert "mcp.<server>.<tool>" not in tools_prompt

    # A server with no enabled tools registers no ``mcp`` capability, so the
    # namespace must not be documented: `mcp.exa.tool` would be a NameError.
    no_tools = prompts.system_prompt(
        config, "write", interface="repl", mcp_servers=["empty"],
        kernel_names={"bash", "read_file"})
    assert "mcp.<server>.<tool>" not in no_tools


def test_the_plan_prompt_says_the_session_is_read_only(tmp_path) -> None:
    config = host_config(tmp_path)
    config.read_only = True
    text = prompts.system_prompt(config, "plan", interface="repl")
    assert "mounted read-only" in text


def test_a_repl_child_has_neither_ask_user_nor_subagent(tmp_path) -> None:
    """A child never nests and has nobody to ask, in either surface.

    The kernel API is filtered from the same capability records, so the two
    names must be absent from the prompt and from the kernel namespace, not
    merely from the provider's tool list."""

    async def go():
        settings = SandboxSettings(use_sandbox=False, enable_tracking=False)
        config = SandboxConfig.from_settings(tmp_path, settings, None)
        runtime = SandboxRuntime(
            config=config,
            shell=SandboxSession(config, default_timeout=30),
            name="agent-1",
            settings=settings,
        )
        session = Session(
            name="agent-1", workspace=tmp_path, profile=PROFILE,
            profile_name="test", api_key="key", sandbox=runtime,
            mode="write", interface="repl", parent_id="parent",
            no_save=True,
        )
        try:
            assert [tool.name for tool in session.tool_registry.tools()] == [
                "repl"]
            skills = set(session._repl.skills)
            assert "ask_user" not in skills and "subagent" not in skills
            text = session.system_prompt
            assert "also a native tool" not in text
            assert "also native tools" not in text
            assert "await ask_user(" not in text
            assert "await subagent(" not in text
        finally:
            await session.stop()

    asyncio.run(go())


def test_the_prompt_names_exactly_the_capabilities_the_surface_registers(
    tmp_path,
) -> None:
    """Prompt guard: the surface the model is told about is the one it has.

    The prompt is the model's only map of a repl session. A function named
    there that the session did not register is an instruction to call
    something that raises ``NameError``; a registered function the prompt
    omits is one the model will never reach for. Both drift silently when a
    capability is added or a permission changes, so this compares the two
    sets rather than trusting the renderer: every ``await ...`` signature in
    the prompt belongs to a registered kernel function, every registered one
    is in the prompt, and every native tool in the prompt is a real one.
    """

    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            session._refresh_system_prompt()
            text = session.system_prompt
            kernel_names = set(session._repl.skills)
            native = [tool.name for tool in session.tool_registry.tools()]

            documented = {
                function.name for function in KERNEL_API
                if function.signature in text
            }
            # The kernel table and the kernel's namespace are the same set:
            # nothing is documented that the session cannot call, and nothing
            # callable is left undocumented.
            assert documented == kernel_names
            # The native tools are the surface table's row for this session
            # (no spawner here, so no ``subagent``), and the prompt calls
            # exactly those native — nothing it names as a tool is missing
            # from the registry.
            assert native == ["repl", "ask_user"]
            assert "also a native tool" in text
            mentioned_native = {
                name for name in ("subagent", "ask_user")
                if f"`{name}` is also" in text or f"`{name}` and" in text
            }
            assert mentioned_native == set(native) - {"repl"}

            # The tools surface documents no kernel API at all.
            tools_session = make_session(
                tmp_path, interface="tools", mode="plan")
            try:
                tools_session._refresh_system_prompt()
                tools_text = tools_session.system_prompt
                for function in KERNEL_API:
                    assert function.signature not in tools_text
                assert "Interface: REPL" not in tools_text
            finally:
                await tools_session.stop()
        finally:
            await session.stop()

    asyncio.run(go())


# ----------------------------------------------------------------------
# session wiring


def test_the_interface_is_fixed_at_creation(tmp_path) -> None:
    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            assert session.status().interface == "repl"
            assert [tool.name for tool in session.tool_registry.tools()] == [
                "repl", "ask_user"]
            payload, _meta = session._persist_state()
            assert payload["state"]["interface"] == "repl"
            # There is no command to switch it after attach.
            assert not hasattr(protocol, "SetInterface")
            assert not hasattr(session, "_cmd_set_interface")
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_host_repl_forces_write_and_refuses_plan(tmp_path) -> None:
    async def go():
        session = make_session(tmp_path, mode="plan", interface="repl")
        try:
            assert session.status().interface == "repl"
            assert session.mode == "write"
            with pytest.raises(SessionError, match="always read/write"):
                await session.execute(SetMode(mode="plan"))
            assert session.mode == "write"

            # The clamp is disclosed once, at the start of the first turn
            # (the constructor has no subscribers yet), not silently applied.
            assert session._interface_notice is not None
            _snapshot, queue = session.subscribe()
            session._flush_interface_notice()
            notices = []
            while not queue.empty():
                event = queue.get_nowait()
                if type(event).__name__ == "Notice":
                    notices.append(event)
            assert notices and "always read/write" in notices[0].text
            assert session._interface_notice is None
            session._flush_interface_notice()
            assert queue.empty()
        finally:
            await session.stop()

    asyncio.run(go())


def test_resume_restores_the_interface_and_restores_lazily(tmp_path) -> None:
    async def go():
        config = host_config(tmp_path)
        state = StoredSession(
            conversation=Conversation(), mode="write", interface="repl",
            profile="test", workspace=str(tmp_path),
        )
        parts = SessionParts(
            workspace=tmp_path, profile=PROFILE, profile_name="test",
            api_key="key", config_path=None,
            sandbox=SandboxRuntime(config=config),
            workspace_state=None, tool_output_limit=None,
        )
        session = Session.load("restored", parts=parts, state=state)
        session.no_save = True
        try:
            assert session.status().interface == "repl"
            # Lazy: an attach never waits on a kernel start, so the notice is
            # queued by the first turn's restore, not by load().
            assert session._snapshot_restore_pending
            assert session._pending_python_notice is None
            assert session._repl is not None
            session._repl.snapshot_path = tmp_path / "kernel.snapshot"
            await session._restore_kernel_snapshot()
            assert not session._snapshot_restore_pending
            assert session._pending_python_notice is not None
            assert "Python kernel is empty" in session._pending_python_notice
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_repl_cell_runs_through_the_session_and_stop_closes_it(tmp_path) -> None:
    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            result = await session.tool_registry.call(
                "repl",
                json.dumps({"code": "open('made.txt', 'w').write('hi')\n'done'"}),
            )
            assert result.status == "ok"
            assert "done" in result.content
            assert (tmp_path / "made.txt").read_text() == "hi"
            assert session._repl is not None and session._repl._proc is not None
        finally:
            repl = session._repl
            await session.stop()
            assert repl._proc is None

    asyncio.run(go())


def test_a_cell_that_writes_then_raises_is_still_tracked(tmp_path) -> None:
    """A repl cell is a command window, not an explicit write: what it left on
    disk is recorded whatever its status, and it is attributed to the
    session that ran the cell (not to anonymous drift)."""

    async def go():
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main", ".")
        _git(repo, "config", "user.email", "t@t")
        _git(repo, "config", "user.name", "t")
        (repo / "app.py").write_text("x = 1\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "init")

        state = await open_workspace(repo, persist=False)
        assert state is not None
        session = make_session(repo, interface="repl")
        session.workspace_state = state
        try:
            # The cell writes a file and *then* fails: the write is on disk.
            await session._execute_calls([ToolCall(
                call_id="c1", name="repl",
                arguments_json=json.dumps({"code": (
                    "open('made.txt', 'w').write('hi')\n"
                    "raise ValueError('boom')")}),
            )])
            assert (repo / "made.txt").read_text() == "hi"
            summary = await state.diff(viewer=session.name)
            rows = {row.path: row.kind for row in summary.files}
            assert rows == {"made.txt": "mine"}
        finally:
            await session.stop()

    asyncio.run(go())


def test_pruning_at_compaction_names_the_survivors_in_a_notice(
    tmp_path,
) -> None:
    """TODO §4 item 14 at the session level: the GC, its text, newest-only.

    The kernel persists through compaction, so a variable above the
    per-variable cap is deleted rather than the whole namespace thrown away —
    and the model is told which names it lost and which it can still use.
    """

    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            ran = await session.tool_registry.call("repl", json.dumps({
                "code": "small = 1\nbig = b'0' * (17 * 1024 * 1024)"}))
            assert ran.status == "ok"
            assert session._pending_python_notice is None

            await session._prune_kernel()
            notice = session._pending_python_notice
            assert notice is not None
            assert "persisted through compaction" in notice
            assert "removed: big" in notice
            assert "still defined: small" in notice

            # Newest-only: an older notice describes a namespace that is gone.
            session._queue_python_notice("[python-state]\n\nsecond")
            session._inject_python_notice()
            assert session._pending_python_notice is None
            notices = [
                message for message in session.conversation.messages
                if getattr(message, "is_notice", False)
            ]
            assert len(notices) == 1
            assert notices[0].content.endswith("second")

            # Really gone, not merely announced as gone.
            after = await session.tool_registry.call("repl", json.dumps({
                "code": "print('big' in globals(), small)"}))
            assert "False 1" in after.content
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_resumed_session_restores_its_namespace_and_says_so(
    tmp_path, monkeypatch,
) -> None:
    """TODO §4 item 17: the resume that does have a snapshot.

    The namespace is written when the session stops (inside the debounce
    window, so stopping is what flushes it), restored before the resumed
    session's first turn, and disclosed as a list of names — the model must
    not re-derive what is already defined."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "sessions")

    async def go():
        session = make_session(
            tmp_path, interface="repl", no_save=False,
            kernel_interpreter=sys.executable)
        try:
            ran = await session.tool_registry.call("repl", json.dumps({
                "code": "kept = 42\nimport json as j"}))
            assert ran.status == "ok"
            path = session._kernel_snapshot_path()
            assert path is not None and not path.exists()
            # Nothing is written during the debounce window: a clean stop is
            # what flushes it, and it must happen before the process dies.
            session._repl.snapshot_delay = 30
        finally:
            await session.stop()
        assert path.exists()
        assert sorted(read_snapshot(path)["saved"]) == ["j", "kept"]

        resumed = make_session(
            tmp_path, interface="repl", no_save=False,
            kernel_interpreter=sys.executable)
        resumed._snapshot_restore_pending = True
        try:
            await resumed._restore_kernel_snapshot()
            notice = resumed._pending_python_notice
            assert notice is not None
            assert "restored from the previous host" in notice
            assert "j, kept" in notice
            after = await resumed.tool_registry.call(
                "repl", json.dumps({"code": "(kept, j.dumps([1]))"}))
            assert after.content.strip().endswith("(42, '[1]')")
        finally:
            await resumed.stop()

    asyncio.run(go())


def test_a_resume_with_a_corrupt_snapshot_says_the_namespace_is_gone(
    tmp_path, monkeypatch,
) -> None:
    """A lost namespace must never read as a fresh session: the notice names
    the snapshot that existed and could not be used."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "sessions")

    async def go():
        session = make_session(
            tmp_path, interface="repl", no_save=False,
            kernel_interpreter=sys.executable)
        session._snapshot_restore_pending = True
        try:
            path = session._kernel_snapshot_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\x80\x04not a pickle")
            await session._restore_kernel_snapshot()
            notice = session._pending_python_notice
            assert notice is not None
            assert "Python kernel is empty" in notice
            assert "could not be restored" in notice
            assert "unreadable" in notice
            # The kernel is usable, just empty.
            after = await session.tool_registry.call(
                "repl", json.dumps({"code": "1 + 1"}))
            assert "2" in after.content
        finally:
            await session.stop()

    asyncio.run(go())


def test_an_unsaved_session_never_writes_a_snapshot(
    tmp_path, monkeypatch,
) -> None:
    """``no_session`` means nothing about it survives the host — and a
    snapshot is the largest thing it would write."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "sessions")

    async def go():
        session = make_session(tmp_path, interface="repl", no_save=True)
        try:
            assert session._kernel_snapshot_path() is None
            assert session._repl is not None
            assert session._repl.snapshot_path is None
            ran = await session.tool_registry.call(
                "repl", json.dumps({"code": "x = 1"}))
            assert ran.status == "ok"
            assert await session._repl.save_snapshot() is None
            assert not (tmp_path / "sessions").exists()
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_prune_keeps_a_recovery_copy_and_rotates_it(
    tmp_path, monkeypatch,
) -> None:
    """Pre-prune retention: the object compaction deletes is kept for a
    human, in the same directory as the resume snapshot, with the
    per-variable cap lifted (the variable the prune targets is exactly the
    one a default snapshot would skip). The newest generations survive."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "sessions")

    async def go():
        session = make_session(
            tmp_path, interface="repl", no_save=False,
            kernel_interpreter=sys.executable)
        try:
            ran = await session.tool_registry.call("repl", json.dumps({
                "code": "small = 1\nbig = b'0' * (17 * 1024 * 1024)"}))
            assert ran.status == "ok"
            await session._prune_kernel()
            directory = session_store.session_dir(session.name)
            generations = sorted(directory.glob(
                "kernel.pre-prune-*.snapshot"))
            assert len(generations) == 1
            payload = read_snapshot(generations[-1])
            assert "big" in payload["saved"]  # the cap the prune deletes past
            assert "small" in payload["saved"]

            # Rotation: three more generations, the newest two kept.
            for _ in range(3):
                await session._save_pre_prune_snapshot()
            generations = sorted(directory.glob(
                "kernel.pre-prune-*.snapshot"))
            assert len(generations) == SNAPSHOT_PRE_PRUNE_KEEP
        finally:
            await session.stop()

    asyncio.run(go())


def test_rollback_is_refused_and_a_kernel_reset_queues_a_notice(
    tmp_path,
) -> None:
    """Kernel state is a second history with no versioning, so /undo and
    /retry are refused; an out-of-band reset (reject, a restart) is disclosed
    as a persisted, non-user-authored notice placed before the next user
    text, because the model otherwise assumes its namespace survived."""

    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            ran = await session.tool_registry.call(
                "repl", json.dumps({"code": "kept = 42"}))
            assert ran.status == "ok"

            for command in (
                protocol.Rollback(), protocol.Rollback(resend=True),
            ):
                with pytest.raises(SessionError, match="no version history"):
                    await session.execute(command)

            await session._reset_kernel_state("reject")
            pending = session._pending_python_notice
            assert pending is not None and "reset after reject" in pending
            # The notice is a message in the history, marked so neither the
            # TUI nor the provider mistakes it for something you said.
            session._inject_python_notice()
            assert session._pending_python_notice is None
            notice = session.conversation.messages[-1]
            assert notice.is_notice is True
            assert "[python-state]" in notice.parts[0].text

            # The variable really is gone, not merely announced as gone.
            after = await session.tool_registry.call(
                "repl", json.dumps({"code": "print(kept)"}))
            assert "NameError" in after.content
        finally:
            await session.stop()

    asyncio.run(go())


def test_reject_reverts_the_files_and_resets_the_kernel(tmp_path) -> None:
    """§1.5: reject reverts the files those variables were derived from, so
    the namespace goes with them — otherwise the model keeps an object that
    describes a file that no longer exists."""

    async def go():
        repo = tmp_path / "repo"
        repo.mkdir()
        _git(repo, "init", "-q", "-b", "main", ".")
        _git(repo, "config", "user.email", "t@t")
        _git(repo, "config", "user.name", "t")
        (repo / "app.py").write_text("x = 1\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-qm", "init")

        state = await open_workspace(repo, persist=False)
        assert state is not None
        session = make_session(repo, interface="repl")
        session.workspace_state = state
        try:
            ran = await session.tool_registry.call("repl", json.dumps({
                "code": (
                    "open('app.py', 'w').write('x = 2\\n')\n"
                    "data = open('app.py').read()")}))
            assert ran.status == "ok"
            assert (repo / "app.py").read_text() == "x = 2\n"

            await session.execute(protocol.Reject())
            assert (repo / "app.py").read_text() == "x = 1\n"
            assert session._pending_python_notice is not None
            assert "reset after reject" in session._pending_python_notice

            # The namespace went with the revert: `data` described a file
            # that is no longer on disk.
            after = await session.tool_registry.call(
                "repl", json.dumps({"code": "print(data)"}))
            assert "NameError" in after.content
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_repl_turn_offers_the_surface_and_streams_the_cell(tmp_path) -> None:
    """End to end through a turn: the provider sees the repl surface tools
    and a REPL prompt, the cell's output streams live, and its value reaches
    the model as the tool result."""

    async def go():
        settings = SandboxSettings(use_sandbox=False, enable_tracking=False)
        config = SandboxConfig.from_settings(tmp_path, settings, None)
        runtime = SandboxRuntime(
            config=config,
            shell=SandboxSession(config, default_timeout=30),
            name="test",
            settings=settings,
        )
        client = _ScriptedClient([
            [
                ContentDelta(text="computing"),
                ToolCallStarted(call_id="c1", name="repl"),
                ToolCallArgumentsDone(
                    call_id="c1", name="repl",
                    arguments_json=json.dumps(
                        {"code": "print('cell ran')\n21 * 2"})),
                RoundComplete(usage=Usage(input_tokens=5, output_tokens=3)),
            ],
            [
                ContentDelta(text="it is 42"),
                RoundComplete(usage=Usage(input_tokens=6, output_tokens=2)),
            ],
        ])
        session = Session(
            name="test", workspace=tmp_path, profile=PROFILE,
            profile_name="test", api_key="key", sandbox=runtime,
            mode="write", interface="repl", client=client, no_save=True,
        )
        try:
            _snapshot, queue = session.subscribe()
            await session.execute(SendMessage(text="what is 21 * 2?"))
            await asyncio.wait_for(session.wait_idle(), timeout=60)
            events = []
            while not queue.empty():
                events.append(queue.get_nowait())
        finally:
            await session.stop()

        names = [entry["function"]["name"] for entry in client.wire[0][1]]
        assert names == ["repl", "ask_user"]
        assert "Interface: REPL" in json.dumps(client.wire[0][0])

        streamed = "".join(
            event.text for event in events
            if type(event).__name__ == "ToolOutputDelta")
        assert "cell ran" in streamed
        finished = [
            event for event in events
            if type(event).__name__ == "ToolFinished"]
        assert finished and finished[0].status == "ok"
        assert "42" in finished[0].content

    asyncio.run(go())


def test_a_resumed_turn_restores_the_kernel_before_its_first_cell(
    tmp_path, monkeypatch,
) -> None:
    """The resume hook, end to end: :meth:`Session._run_turn` restores the
    snapshot before the first cell, and the notice naming the restored
    variables reaches the history *before* the user's own message."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "sessions")

    async def go():
        settings = SandboxSettings(use_sandbox=False, enable_tracking=False)
        config = SandboxConfig.from_settings(tmp_path, settings, None)
        runtime = SandboxRuntime(
            config=config,
            shell=SandboxSession(config, default_timeout=30),
            name="test",
            settings=settings,
        )
        client = _ScriptedClient([
            [
                ToolCallStarted(call_id="c1", name="repl"),
                ToolCallArgumentsDone(
                    call_id="c1", name="repl",
                    arguments_json=json.dumps({"code": "kept * 2"})),
                RoundComplete(usage=Usage(input_tokens=5, output_tokens=3)),
            ],
            [
                ContentDelta(text="84"),
                RoundComplete(usage=Usage(input_tokens=6, output_tokens=2)),
            ],
        ])
        session = Session(
            name="test", workspace=tmp_path, profile=PROFILE,
            profile_name="test", api_key="key", sandbox=runtime,
            mode="write", interface="repl", client=client, no_save=False,
        )
        # A namespace left behind by the previous host.
        path = session._kernel_snapshot_path()
        async with snapshot_kernel() as k:
            assert (await k.execute("kept = 42")).status == "ok"
            assert (await k.save_snapshot(path=path)) is not None
        session._repl.interpreter = sys.executable
        session._snapshot_restore_pending = True
        try:
            await session.execute(SendMessage(text="doubled?"))
            await asyncio.wait_for(session.wait_idle(), timeout=60)
        finally:
            await session.stop()

        wire = json.dumps(client.wire[0][0])
        assert "[python-state]" in wire and "kept" in wire
        assert "restored from the previous host" in wire
        assert wire.index("[python-state]") < wire.index("doubled?")
        # The cell really saw the restored variable: the result reaches the
        # provider in the round after the tool ran.
        assert "84" in json.dumps(client.wire[1][0])
        assert session._pending_python_notice is None

    asyncio.run(go())


def test_replace_all_goes_inside_the_edit_and_works(tmp_path) -> None:
    """The refusal names the option *and where it lives*; the documented
    position really is accepted (``extra="ignore"`` would otherwise swallow
    a top-level ``replace_all`` and leave the model guessing)."""

    async def go():
        (tmp_path / "a.txt").write_text("x\nx\n")
        session = make_session(tmp_path, interface="repl")
        try:
            plain = await session.tool_registry.call("repl", json.dumps({
                "code": (
                    "await edit_file(path='a.txt', edits=[{'old_string': 'x',"
                    " 'new_string': 'y'}])")}))
            assert plain.status == "error"
            assert "not unique" in plain.content
            assert 'set "replace_all": true on that edit' in plain.content
            assert (tmp_path / "a.txt").read_text() == "x\nx\n"

            flagged = await session.tool_registry.call("repl", json.dumps({
                "code": (
                    "await edit_file(path='a.txt', edits=[{'old_string': 'x',"
                    " 'new_string': 'y', 'replace_all': True}])")}))
            assert flagged.status == "ok"
            assert (tmp_path / "a.txt").read_text() == "y\ny\n"
        finally:
            await session.stop()

    asyncio.run(go())


def test_a_cell_that_ends_the_shell_reads_its_real_status(tmp_path) -> None:
    """Through the session, a `bash()` call that ends the shell is not a bare
    `[exit -1]`, and the next cell says the cwd and exports started over."""

    async def go():
        session = make_session(tmp_path, interface="repl")
        try:
            code = (
                "print(await bash(command='cd /; export LARK=1; exit 7'))"
            )
            first = await session.tool_registry.call(
                "repl", json.dumps({"code": code}))
            assert first.status == "ok"  # the cell itself did not fail
            assert "[exit 7]" in first.content
            assert "[exit -1]" not in first.content
            assert "the shell exited here" in first.content

            second = await session.tool_registry.call("repl", json.dumps(
                {"code": "print(await bash(command='pwd; echo ${LARK:-unset}'))"}))
            assert "the shell was restarted" in second.content
            assert f"{tmp_path}" in second.content
            assert "unset" in second.content
        finally:
            await session.stop()

    asyncio.run(go())


def test_repl_is_a_mutating_tool() -> None:
    assert "repl" in MUTATING_TOOLS
