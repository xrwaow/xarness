"""Write models: the command union and its flat result.

Commands are the only way to mutate a session (the HTTP handlers route
them through the session's serialized ``execute``). ``CommandResult`` is
one flat model — the fields a given command sets are the ones its caller
reads — instead of a payload union per command.
"""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from ..images import ImageRef
from .views import McpScope, Mode, Interface, ViewState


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


class SetSandbox(CommandBase):
    type: Literal["set_sandbox"] = "set_sandbox"
    name: str


class Filter(CommandBase):
    """Add/remove a sandbox mount exclusion."""

    type: Literal["filter"] = "filter"
    path: str
    add: bool


class Ref(CommandBase):
    """Add/remove an external reference path for the session's workspace."""

    type: Literal["ref"] = "ref"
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


class AddMcpServer(CommandBase):
    """Add and start one MCP server, persisted to the config.

    A server is either a stdio command or a remote URL; exactly one of
    ``command``/``url`` is set."""

    type: Literal["add_mcp_server"] = "add_mcp_server"
    name: str
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    url: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    timeout: float = 120.0


Command = Annotated[
    Union[
        SendMessage,
        Cancel,
        AnswerAsk,
        DiscardQueued,
        FlushQueued,
        Rollback,
        Compact,
        Accept,
        Reject,
        SetMode,
        SetViewState,
        SwitchModel,
        SetSandbox,
        Filter,
        Ref,
        SetMcpServerScope,
        SetMcpToolEnabled,
        AddMcpServer,
    ],
    Field(discriminator="type"),
]


class CommandResult(BaseModel):
    """Reply to one command, delivered only to its issuer.

    Only what the command's issuer needs and no broadcast carries: the
    settings it changed already arrive on ``StatusChanged``."""

    # rollback: what the input box gets back
    user_text: str | None = None
    images: list[ImageRef] | None = None


class DeleteResult(BaseModel):
    deleted: bool


class CreateSessionRequest(BaseModel):
    """POST /v1/sessions body.

    ``sandbox`` names a sandbox profile; ``use_sandbox``/``network``/``gpu``/
    ``enable_tracking`` are the tri-state CLI overrides (None = keep the
    profile's value, which is also what an absent flag sends)."""

    workspace: str | None = None
    model: str | None = None
    sandbox: str | None = None
    preset: str | None = None
    no_init_repo: bool = False
    use_sandbox: bool | None = None
    network: bool | None = None
    gpu: bool | None = None
    enable_tracking: bool | None = None
    no_session: bool = False
    first_message: str | None = None
    # How the model acts (see ``Interface``). Sent on creation, so the first
    # turn already runs in the requested surface: a create-then-promote
    # command could overtake the first SendMessage and the message would run
    # in the wrong one (the "wait for the current turn" 400 race).
    interface: Interface = "tools"
    # The view state the creating client had selected, so a session started
    # from a narrowed view keeps that view.
    view: ViewState = Field(default_factory=ViewState)
