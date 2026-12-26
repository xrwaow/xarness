"""Modal for managing a workspace's external references.

Typing a path into ``add path:`` hands it to ``add_ref``; each row's ``x``
hands the path to ``remove_ref``. Rows come from the session status, so the
dimmed line is the canonical container path (``/tmp/refs/<alias>``) — nothing
is ever created there in the worktree.
"""

from __future__ import annotations

from typing import ClassVar

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from ..protocol import RefInfo


class RefsScreen(ModalScreen[None]):
    """Add/remove reference paths for the current workspace.

    The screen is passive: it posts :class:`AddRef` / :class:`RemoveRef` and
    the app owns the command round-trip. Fresh rows arrive as a
    :class:`RefsChanged` message (the app never reaches into the widget).
    """

    BINDINGS: ClassVar = [("escape", "dismiss_none", "Done")]

    class AddRef(Message):
        def __init__(self, path: str) -> None:
            self.path = path
            super().__init__()

    class RemoveRef(Message):
        def __init__(self, path: str) -> None:
            self.path = path
            super().__init__()

    class RefsChanged(Message):
        def __init__(self, refs: list[RefInfo]) -> None:
            self.refs = refs
            super().__init__()

    def __init__(self, refs: list[RefInfo]) -> None:
        super().__init__()
        self._refs = list(refs)

    def compose(self) -> ComposeResult:
        with Vertical(id="refs-modal", classes="modal-panel"):
            yield Label("references", id="refs-title", classes="modal-title")
            yield Label("add path:", id="refs-add-label")
            yield Input(
                placeholder="file or directory", id="refs-input",
                classes="modal-input",
            )
            yield Vertical(id="refs-list")

    async def on_mount(self) -> None:
        await self._render_refs()
        self.query_one("#refs-input", Input).focus()

    async def _render_refs(self) -> None:
        container = self.query_one("#refs-list", Vertical)
        await container.remove_children()
        if not self._refs:
            container.mount(Static("no references yet", id="refs-empty"))
            return
        def row(index: int, ref: RefInfo) -> Vertical:
            button = Button("x", id=f"refs-remove-{index}", classes="refs-remove")
            # The path travels on the button itself: a re-render renumbers
            # the ids, so an id is only a DOM handle, never the target.
            button.ref_path = ref.path  # type: ignore[attr-defined]
            return Vertical(
                Horizontal(
                    Static(ref.path, classes="refs-path", markup=False),
                    button,
                    classes="refs-row-top",
                ),
                Static(ref.mount, classes="refs-mount", markup=False),
                classes="refs-row",
            )

        container.mount_all(
            row(index, ref) for index, ref in enumerate(self._refs)
        )

    def on_refs_screen_refs_changed(self, event: RefsChanged) -> None:
        self._refs = list(event.refs)
        if self.is_mounted:
            self.run_worker(self._render_refs(), group="refs-render", exclusive=True)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if path := event.value.strip():
            event.input.value = ""
            self.post_message(self.AddRef(path))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        path = getattr(event.button, "ref_path", None)
        if path is None:
            return
        event.stop()
        self.post_message(self.RemoveRef(path))
        self.query_one("#refs-input", Input).focus()

    def action_dismiss_none(self) -> None:
        self.dismiss(None)
