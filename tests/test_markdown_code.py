"""Code blocks render with the transcript's own palette, nested or not.

A fence at the top level is highlighted by the presenter itself; one nested
in a list item or blockquote only reaches the screen through rich.markdown,
which would draw it with rich's Syntax theme (monokai, on its own
background) unless the transcript overrides that element too.
"""

from __future__ import annotations

import unittest
from contextlib import contextmanager

from textual.app import App, active_app

from xarness.tui import transcript


@contextmanager
def _active_app():
    """``highlight_code`` reads the active app's color mode off the context
    var, so rendering code needs one."""
    token = active_app.set(App())
    try:
        yield
    finally:
        active_app.reset(token)


def _render(markdown: str, width: int = 60) -> tuple[list[str], list]:
    with _active_app():
        strips, copy = transcript._settled_tagged(markdown, width)
    return [strip.text.rstrip() for strip in strips], copy


def _ink(markdown: str, needle: str) -> list[tuple[str, str]]:
    """The non-blank segments of the row containing ``needle``."""
    with _active_app():
        strips, _ = transcript._settled_tagged(markdown, 60)
    row = next(strip for strip in strips if needle in strip.text)
    return [(seg.text.strip(), str(seg.style)) for seg in row if seg.text.strip()]


class NestedFenceTest(unittest.TestCase):
    def test_fence_in_a_list_item_renders_as_ours(self) -> None:
        """Same palette colors as a top-level fence (no monokai Syntax)."""
        from xarness import theme

        nested = "- hooks:\n\n    ```python\n    def f(x):\n        return x\n    ```\n"

        self.assertEqual(
            _ink(nested, "def"),
            _ink("```python\ndef f(x):\n    return x\n```\n", "def"),
        )
        # Pinned to the palette, so both paths breaking together still fails.
        keyword = _ink(nested, "def")[0]
        self.assertEqual((keyword[0], keyword[1].lower()),
                         ("def", theme.PALETTE["accent"].lower()))

    def test_fence_in_a_list_item_is_indented_under_the_item(self) -> None:
        rows, _ = _render(
            "- hooks:\n\n    ```python\n    def f(x):\n        return x\n    ```\n"
        )

        self.assertEqual(
            rows,
            ["- hooks:", "", "  def f(x):", "      return x", ""],
        )

    def test_fence_in_a_blockquote_keeps_the_bar(self) -> None:
        rows, _ = _render("> note:\n>\n> ```py\n> x = 1\n> ```\n")

        self.assertEqual(rows, ["▌ note:", "", "▌ x = 1", ""])

    def test_a_fence_containing_the_gap_cell_still_renders_as_code(self) -> None:
        """The gap marker is a run of private-use cells, so the renderer
        picks one the markdown does not contain: code that happens to hold
        the cell is code, not a gap to blank."""
        cell = "\ue000"

        rows, _ = _render(f"- hooks:\n\n    ```\n    {cell}\n    ```\n")

        self.assertEqual(rows, ["- hooks:", "", f"  {cell}", ""])

    def test_nested_fence_keeps_the_blocks_verbatim_markdown_for_copy(
        self,
    ) -> None:
        """A quote's rows copy the LLM's markdown, fence included."""
        _, copy = _render("> note:\n>\n> ```py\n> x = 1\n> ```\n")

        self.assertEqual(copy[0].source[1], "> note:\n>\n> ```py\n> x = 1\n> ```")

    def test_nested_fence_keeps_its_own_blank_lines(self) -> None:
        rows, _ = _render(
            "- item:\n\n  ```py\n  x = 1\n\n  y = 2\n  ```\n"
        )

        self.assertEqual(
            rows, ["- item:", "", "  x = 1", "", "  y = 2", ""],
        )

    def test_a_fence_first_list_item_keeps_its_marker(self) -> None:
        """The fence's leading gap row must not land on the bullet row."""
        rows, _ = _render("- ```\n  x = 1\n  ```\n")
        self.assertEqual(rows, ["- x = 1", ""])
        rows, _ = _render("1. ```\n   x = 1\n   ```\n")
        self.assertEqual(rows, ["1. x = 1", ""])

    def test_the_gap_marker_never_leaks_when_it_wraps(self) -> None:
        """Even with a private-use char in the source and a pane narrower
        than the row, the fence's gap row renders blank, not as the marker."""
        rows, _ = _render("> note\n>\n> ```\n> \ue000\n> ```\n", width=5)

        self.assertEqual(
            rows,
            ["▌ n", "▌ o", "▌ t", "▌ e", "", "▌ \ue000", ""],
        )
