"""Write models: the command union and its flat result.

Commands are the only way to mutate a session (the HTTP handlers route
them through the session's serialized ``execute``). ``CommandResult`` is
one flat model — the fields a given command sets are the ones its caller
reads — instead of a payload union per command.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..config import McpServerSpec
from ..images import ImageRef
from .views import McpScope, Mode, ViewState


class CommandBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SendMessage(CommandBase):
    type: Literal["send_message"] = "send_message"
    text: str
    images: list[ImageRef] | None = None


class Cancel(CommandBase):
    type: Literal["cancel"] = "cancel"


class AnswerAsk(CommandBase):
    type: Literal["answer_ask"] = "answer_ask"
    ask_id: str
    answers: list[str] | None = None


class DiscardQueued(CommandBase):
    type: Literal["discard_queued"] = "discard_queued"


class FlushQueued(CommandBase):
    type: Literal["flush_queued"] = "flush_queued"


class Rollback(CommandBase):
    """Undo or retry. Without ``message_id``: the last user turn (resend
    re-sends it). With one: drop that message and everything after it
    (click-to-undo); ``resend`` is ignored."""

    type: Literal["rollback"] = "rollback"
    resend: bool = False
    message_id: str | None = None


class Compact(CommandBase):
    type: Literal["compact"] = "compact"


class Accept(CommandBase):
    type: Literal["accept"] = "accept"


class Reject(CommandBase):
    type: Literal["reject"] = "reject"


class SetMode(CommandBase):
    type: Literal["set_mode"] = "set_mode"
    mode: Mode


class SetViewState(CommandBase):
    """Replace the clients' saved view state for this session (the /diff
    panel's scope chip today). Saved with the session, so it survives a
    reattach."""

    type: Literal["set_view_state"] = "set_view_state"
    view: ViewState


class SwitchModel(CommandBase):
    type: Literal["switch_model"] = "switch_model"
    name: str


class SetEffort(CommandBase):
    """Set this session's reasoning effort ("off"/"auto"/low/medium/high)."""

    type: Literal["set_effort"] = "set_effort"
    effort: str


class SetSandbox(CommandBase):
    """Switch the sandbox profile and/or container mode (idle only).

    An omitted ``name`` keeps the current profile (and its filters); an
    omitted ``use_sandbox`` keeps the profile's own setting."""

    type: Literal["set_sandbox"] = "set_sandbox"
    name: str | None = None
    use_sandbox: bool | None = None


class Filter(CommandBase):
    """Add/remove a sandbox mount exclusion."""

    type: Literal["filter"] = "filter"
    path: str
    add: bool


class SetMcpServerScope(CommandBase):
    """Set where one MCP server's on/off choice lives (idle only).

    ``off`` is off everywhere, ``global`` on in every workspace, and
    ``workspace`` on only in the current workspace."""

    type: Literal["set_mcp_server_scope"] = "set_mcp_server_scope"
    name: str
    scope: McpScope


class SetMcpToolEnabled(CommandBase):
    """Include/exclude one tool of a connected MCP server."""

    type: Literal["set_mcp_tool_enabled"] = "set_mcp_tool_enabled"
    server: str
    tool: str
    enabled: bool


class AddMcpServer(McpServerSpec):
    """Add and start one MCP server, persisted to the config.

    The transport fields (and their validation) are the config's own
    :class:`~xarness.config.McpServerSpec`: a command that parses is exactly
    one :class:`McpServerSettings` accepts."""

    type: Literal["add_mcp_server"] = "add_mcp_server"
    name: str


Command = Annotated[
    SendMessage | Cancel | AnswerAsk | DiscardQueued | FlushQueued | Rollback
    | Compact | Accept | Reject | SetMode | SetViewState | SwitchModel
    | SetEffort | SetSandbox | Filter | SetMcpServerScope
    | SetMcpToolEnabled | AddMcpServer,
    Field(discriminator="type"),
]


class CommandResult(BaseModel):
    """Reply to one command, delivered only to its issuer.

    Only what the command's issuer needs and no broadcast carries: the
    settings it changed already arrive on ``StatusChanged``."""

    # rollback: what the input box gets back
    user_text: str | None = None
    images: list[ImageRef] | None = None
    # set_view_state: the state now saved, so the issuer need not wait for
    # the broadcast or keep a pending copy of its click.
    view: ViewState | None = None


class DeleteResult(BaseModel):
    deleted: bool


class CreateSessionRequest(BaseModel):
    """POST /v1/sessions body.

    ``sandbox`` names a sandbox profile; ``use_sandbox``/``network``/``gpu``/
    ``enable_tracking`` are the tri-state CLI overrides (None = keep the
    profile's value, which is also what an absent flag sends).

    ``draft=True`` creates a real hosted :class:`Session` that is neither
    listed in ``GET /v1/sessions`` nor persisted until its first
    ``send_message`` promotes it — so every pre-session slash command
    (``/tools``, ``/diff``, ``/accept``, ``/reject``, ``/model``, ``/effort``,
    ``/sandbox``, ``/mode``, ``/filter``) uses the exact same session
    endpoints as a started chat."""

    workspace: str | None = None
    model: str | None = None
    # Session-level reasoning-effort override (off/auto/low/medium/high);
    # None keeps the profile's own value.
    cot_strength: str | None = None
    sandbox: str | None = None
    preset: str | None = None
    # Plan/write mode is per session: an omitted mode starts the session in
    # "write". The field's default keeps old clients valid; the host checks
    # whether it was actually sent (``model_fields_set``).
    mode: Mode = "write"
    no_init_repo: bool = False
    use_sandbox: bool | None = None
    network: bool | None = None
    gpu: bool | None = None
    enable_tracking: bool | None = None
    no_session: bool = False
    draft: bool = False
    first_message: str | None = None
    # The view state the creating client had selected, so a session started
    # from a narrowed view keeps that view.
    view: ViewState = Field(default_factory=ViewState)
