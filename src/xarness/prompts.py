"""System prompt for the chat agent.

The prompt carries only facts about the session that is actually running —
facts the model cannot get from the tool descriptions or by looking around:
the mode, what the sandbox is, where the workspace lives, what git does,
whether there is a network, and which toolchains are first-class here.
Behavioral policy (how to edit, when to verify, how to report) is
deliberately absent: the tool descriptions state what a tool does, and
anything beyond that is the model's judgement, not the harness's.

:func:`system_prompt` is the single place that turns a session's sandbox into
text, so the prompt always matches the tool set it was given.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .sandbox import REFS_ANCHOR, has_ref_mounts

if TYPE_CHECKING:  # annotation-only; avoids an import cycle at runtime
    from .sandbox import SandboxConfig


def system_prompt(
    sandbox: SandboxConfig | None,
    mode: str,
    *,
    tracked: bool = False,
    git_write: bool = False,
    default_timeout: float | None = None,
    mcp_servers: list[str] | None = None,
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
            f"project mounted at {sandbox.tool_root}."
        )
        if container else (
            "You are a coding agent working directly in the user's project "
            f"at {sandbox.tool_root}."
        ),
        f"Mode: {modename}" + (" (read-only)" if mode == "plan" else " (read/write)"),
        "",
        "Environment",
    ]
    if container:
        if sandbox.host_toolchain:
            lines.append(
                "- The workspace and the host's toolchain directories are "
                "mounted at their real host paths, so builds, installs and "
                "`.venv` are shared with the host; /cache holds the "
                "sandbox's own pip/npm caches, /tmp the workspace scratch."
            )
        else:
            lines.append(
                "- /tmp is the workspace's scratch space on the host (shared "
                "with the shell, never the host's own /tmp); the host home "
                "and the rest of the host filesystem are not mounted. /cache "
                "is the exception: shared, writable toolchain state (uv, pip, "
                "cargo, npm caches) that persists across sessions."
            )
    else:
        lines.append("- No container: tools run directly on the host.")
    lines.append(
        "- Tool paths are relative to the workspace root; an absolute path "
        "inside it is accepted too."
    )
    if mode != "plan":
        # The write tools' one rule, in this environment's own terms (the
        # descriptions repeat it; a model planning a write needs it here).
        scope = ("inside the workspace or /tmp" if container
                 else "only inside the workspace")
        elsewhere = "anywhere else" if container else "outside it"
        lines.append(
            f"- write_file and edit_file write {scope}; use run_bash to "
            f"create or edit files {elsewhere}."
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
        if container and not sandbox.host_toolchain:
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
        if sandbox.host_toolchain:
            lines.append(
                "- Cargo: builds use the host's `./target` and `~/.cargo` "
                "(shared with the user's own builds). `Cargo.lock` is not "
                "tracked."
            )
        else:
            lines.append(
                "- Cargo: builds use `target-sandbox/`, which is not tracked; "
                "the user's `target/` is untouched. `Cargo.lock` is not "
                "tracked either."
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
            "- Changes inside the workspace are snapshotted so the user can "
            "review and undo them, except gitignored files, binaries and "
            "media, files over 1 MB, and Cargo build trees."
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
