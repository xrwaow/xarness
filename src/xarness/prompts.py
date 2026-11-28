"""System prompt for the chat agent.

The prompt carries only facts about the session that is actually running —
facts the model cannot get from the tool descriptions or by looking around:
the mode, the interface, what the sandbox is, where the workspace lives,
what git does, whether there is a network, and which toolchains are
first-class here. Behavioral policy (how to edit, when to verify, how to
report) is deliberately absent: the tool descriptions state what a tool
does, and anything beyond that is the model's judgement, not the harness's.

:func:`system_prompt` is the single place that turns a session's sandbox into
text, so the prompt always matches the tool set it was given.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .repl import KERNEL_API
from .sandbox import REFS_ANCHOR, has_ref_mounts

if TYPE_CHECKING:  # annotation-only; avoids an import cycle at runtime
    from .sandbox import SandboxConfig


def _repl_lines(
    mode: str,
    kernel_names: set[str] | None = None,
    mcp_servers: list[str] | None = None,
    native_names: set[str] | None = None,
) -> list[str]:
    """The interface block: what acting through a kernel changes.

    The kernel-API table comes from :data:`repl.KERNEL_API`, the same tuple
    the kernel source is generated from and the pairing test checks, so the
    documented API cannot drift from the one that exists. ``kernel_names``
    limits it to the functions this session actually registered, and
    ``native_names`` does the same for the sentence about the capabilities
    that are native *and* in the namespace — a child has neither, so it must
    not be told it can call them."""
    lines = [
        "Interface: REPL",
        "- You act by writing Python in one persistent kernel for this "
        "session: variables, imports and objects persist between calls, and "
        "top-level `await` works.",
        "- Only what the code prints — plus the repr of a final expression "
        "when it is not None — reaches this context. Keep large results in "
        "variables and print a slice (`print(x[:2000])`); a value you never "
        "print never costs tokens.",
        "- Background asyncio tasks keep running between cells; their output "
        "is reported with the next cell under a [background output] label.",
        "- A cell that runs past its deadline is interrupted, and its "
        "variables and imports survive; only a cell that will not yield to "
        "the interrupt is restarted, and the result then says the namespace "
        "is gone. bash() runs in the session's own shell, so its cwd, "
        "exported variables and background jobs survive a kernel restart; a "
        "command that ends that shell (`exit`, `kill $$`) loses them, and "
        "its result says so.",
        "- These functions are already in the kernel's namespace:",
    ]
    for function in KERNEL_API:
        if kernel_names is not None and function.name not in kernel_names:
            continue
        lines.append(f"    {function.signature}")
        lines.append(f"      {function.purpose}")
    native_also = [
        name for name in ("subagent", "ask_user")
        if native_names is None or name in native_names
    ]
    if native_also:
        names = " and ".join(f"`{name}`" for name in native_also)
        plural = len(native_also) > 1
        lines.append(
            f"- {names} {'are' if plural else 'is'} also "
            f"{'native tools' if plural else 'a native tool'}; calling "
            f"{'either' if plural else 'it'} from a cell runs the same host "
            "request and does not consume the cell's deadline.")
    if mode == "plan":
        lines.append(
            "- This is a read-only session: the workspace is mounted "
            "read-only and the writing helpers are not registered."
        )
    if mcp_servers and (kernel_names is None or "mcp" in kernel_names):
        # Only when the session actually registered the ``mcp`` capability: a
        # connected server with no enabled tools has nothing to call, and
        # naming the namespace would document a function that does not exist.
        lines.append(
            "- MCP servers (" + ", ".join(mcp_servers) + ") are "
            "`mcp.<server>.<tool>(...)`; `dir(mcp.<server>)` lists a "
            "server's tools, `mcp.<server>` alone prints a table with each "
            "tool's summary, and `mcp(server, tool, **kwargs)` reaches any "
            "tool without a modelled signature.")
    return lines


def system_prompt(
    sandbox: "SandboxConfig | None",
    mode: str,
    *,
    tracked: bool = False,
    git_write: bool = False,
    default_timeout: float | None = None,
    mcp_servers: list[str] | None = None,
    kernel_names: set[str] | None = None,
    native_names: set[str] | None = None,
    interface: str = "tools",
) -> str:
    """Render the whole system prompt for one session.

    ``tracked``, ``git_write`` and ``default_timeout`` are session facts the
    sandbox config does not carry (tracking can fail after the config was
    built; the tool timeout lives on the session that enforces it).
    ``default_timeout`` of None means the number is unknown, so the prompt
    says nothing rather than promising a timeout that is not the real one."""
    modename = "PLAN" if mode == "plan" else "WRITE"
    if sandbox is None:
        # No tools at all: the plain fallback, mode still named.
        return (
            "You are a coding agent working in the user's workspace.\n"
            f"Mode: {modename}\n"
        )
    container = sandbox.use_sandbox
    # Same rule as tools.build_registry: plan mode has no shell unless the
    # sandbox is a container (where the read-only mount enforces it).
    shell = container or mode != "plan"
    lines = [
        (
            "You are a coding agent working in a container with the user's "
            "project mounted at /workspace."
        )
        if container else (
            "You are a coding agent working directly in the user's project "
            f"at {sandbox.tool_root}."
        ),
        f"Mode: {modename}" + (" (read-only)" if mode == "plan" else " (read/write)"),
        "",
    ]
    if interface == "repl":
        lines += _repl_lines(mode, kernel_names, mcp_servers, native_names)
    lines += ["Environment"]
    if container:
        lines.append(
            "- /tmp is a tmpfs wiped when the shell restarts; the host home "
            "and the rest of the host filesystem are not mounted. /cache is "
            "the exception: shared, writable toolchain state (uv, pip, cargo, "
            "npm caches) that persists across sessions."
        )
    else:
        lines.append("- No container: tools run directly on the host.")
    lines.append(
        "- Tool paths are relative to the workspace root; an absolute path "
        "inside it is accepted too."
    )
    lines.append(
        "- The file tools are text-only: a binary, UTF-16 or non-UTF-8 file "
        "is refused." + (" Use run_bash (xxd, base64, printf) for those."
                        if shell else "")
    )
    if mcp_servers:
        lines.append(
            "- MCP tools (" + ", ".join(mcp_servers) + ") run on the host "
            "outside the container: they are not sandboxed, and their file "
            "changes are not tracked or undone by xarness."
        )
    if default_timeout is not None:
        lines.append(
            f"- Tool commands are killed after {int(default_timeout)}s by "
            "default; pass timeout_seconds to run_bash for slower work."
        )
    if container:
        # Unsandboxed mode has no network isolation, so no claim either way.
        if sandbox.allow_network:
            lines.append("- Network access is available.")
        else:
            lines.append(
                "- There is no network (uv runs offline, UV_OFFLINE): only "
                "cached packages and index data are available."
            )
    if sandbox.uses_project_venv():
        if container:
            lines.append(
                "- Python: `.venv` is the sandbox's uv-managed environment "
                "(not the host's) and `uv.lock` is read-only; use "
                "`uv run --frozen <cmd>` or `.venv/bin/python`."
            )
        else:
            lines.append(
                "- Python: `.venv` is the project's uv environment; use "
                "`uv run <cmd>` or `.venv/bin/python`."
            )
    if container and (sandbox.workspace / "Cargo.toml").is_file():
        lines.append(
            "- Cargo: builds use `target-sandbox/`, which is not tracked; "
            "the user's `target/` is untouched. `Cargo.lock` is not tracked "
            "either."
        )
    # Nothing can change in READ mode, so git/undo facts only matter when
    # editing is possible.
    if shell and mode != "plan":
        if git_write:
            lines.append(
                "- git is read-write in the shell: staging, commits, branches "
                "and switches work."
            )
        else:
            lines.append("- git in the shell is read-only (inspection only).")
    # With allow_git_write the agent manages git itself and the snapshot
    # guarantees no longer hold — say nothing rather than over-promise.
    if tracked and not git_write and mode != "plan":
        lines.append(
            "- Changes are snapshotted so the user can review and undo them, "
            "except gitignored files, binaries and media, files over 1 MB, "
            "and Cargo build trees."
        )
    if has_ref_mounts(sandbox):
        lines.append(
            f"- Externally referenced paths are mounted read-only under "
            f"{REFS_ANCHOR}/."
        )
    return "\n".join(lines) + "\n"


# Appended as one extra user message to the live conversation, so the whole
# prefix (system prompt + history) stays byte-identical to the round that just
# ran and the provider's prompt cache still covers it. The instruction itself
# carries the "no tools" notice on purpose: changing the system prompt or the
# tool list would invalidate that cached prefix.
COMPACTION_PROMPT = (
    "The conversation above is being handed off to a fresh context. This "
    "round runs without tools: do not call a tool, do not attempt to make "
    "changes, and do not continue the task. Instead write the handoff the "
    "next assistant instance needs to continue the work seamlessly.\n\n"
    "Important: your handoff is the ONLY thing the next instance receives — "
    "it will not see any of the conversation above, so nothing you omit "
    "exists for it. Do not refer to \"the conversation\" or \"what we "
    "discussed\"; state everything self-contained, as if briefing someone "
    "who just walked in.\n\n"
    "Cover, in this order:\n"
    "1. The task: what the user is trying to accomplish, in their words, "
    "plus any context around it (related work, prior attempts, why it "
    "matters) that shaped the approach so far.\n"
    "2. What's known so far: key decisions and their rationale, relevant "
    "file paths, commands and their results, constraints and gotchas "
    "discovered, and anything that was tried and did NOT work.\n"
    "3. Where things stand: the current state of any work in progress "
    "(including half-finished edits or unverified changes) and the "
    "immediate next steps.\n"
    "4. Anything else the next instance can't rediscover from the repo or "
    "environment alone (user preferences shown, open questions, promises "
    "made).\n\n"
    "Be thorough on facts a fresh context cannot recover cheaply, concise "
    "everywhere else. Reply with the handoff only."
)
