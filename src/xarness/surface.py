"""How the model acts: the two surfaces and their capability policy.

This module owns the small amount of policy that used to be spread over
``tools.effective_interface``, ``session._registry_interface`` and the
interface branches in ``build_registry``:

* there are exactly two surfaces, ``tools`` and ``repl``;
* each capability is native (a provider tool) or a kernel function, per
  surface — the :data:`SURFACES` table is that decision as data;
* one clamp function decides which surface a sandbox can actually honour.

Everything else (which capabilities exist in a given mode) is a permission
predicate in :mod:`xarness.tools`, and the capability *records* themselves
are ``Tool`` objects.
"""

from __future__ import annotations

from dataclasses import dataclass

from .sandbox import SandboxConfig

TOOLS = "tools"
REPL = "repl"

# Capabilities that are native tools in the repl surface. Everything else the
# kernel can call is a kernel function there. ``ask_user`` and ``subagent``
# stay native because their kernel form is not equivalent (a human's thinking
# time, and a durable child with a turn boundary), yet both are also callable
# inside a cell — the host-request path pauses the cell clock.
REPL_NATIVE = frozenset({"repl", "subagent", "ask_user"})


@dataclass(frozen=True, slots=True)
class Surface:
    """One row of the surface table.

    ``native`` is the set of capability names rendered as provider tools;
    ``None`` means every available capability is native (the tools surface).
    """

    name: str
    native: frozenset[str] | None


SURFACES: dict[str, Surface] = {
    TOOLS: Surface(TOOLS, None),
    REPL: Surface(REPL, REPL_NATIVE),
}


def is_native(surface: str, capability: str) -> bool:
    """Whether ``capability`` is a provider tool on ``surface``."""
    row = SURFACES.get(surface, SURFACES[TOOLS])
    return row.native is None or capability in row.native


def is_repl(surface: str) -> bool:
    return surface == REPL


def clamp_interface(interface: str, sandbox: SandboxConfig | None) -> str:
    """The surface this session can actually offer.

    A Python kernel cannot be made read-only without a container to mount the
    workspace read-only in, so a container-free plan mode always gets the
    tool set. Non-sandboxed repl sessions are forced into write mode at
    creation (see :func:`clamp_mode`), so this is the backstop rather than
    the common path. An unknown/legacy name is the tools surface.
    """
    if interface not in SURFACES or sandbox is None:
        return TOOLS
    if interface == REPL and sandbox.read_only and not sandbox.use_sandbox:
        return TOOLS
    return interface


def clamp_mode(interface: str, sandbox: SandboxConfig | None, mode: str) -> str:
    """The mode a surface can honour.

    Nothing can make arbitrary Python read-only without a mount, so a
    non-sandboxed repl session has no plan mode: it runs write. Sandboxed
    repl keeps plan (the workspace is mounted read-only) and the tools
    surface is untouched.
    """
    if (
        interface == REPL
        and mode == "plan"
        and sandbox is not None
        and not sandbox.use_sandbox
    ):
        return "write"
    return mode
