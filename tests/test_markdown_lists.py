"""Assistant-message markdown lists render as markdown, item after item."""

from __future__ import annotations

import unittest

from xarness.tui import transcript


def _render(markdown: str, width: int = 60) -> tuple[list[str], list[bool]]:
    strips, copy = transcript._settled_tagged(markdown, width)
    return [strip.text.rstrip() for strip in strips], [c.starts for c in copy]


class MarkdownListTest(unittest.TestCase):
    def test_numbered_items_render_as_markdown_on_consecutive_rows(self) -> None:
        rows, _ = _render("1. One\n2. Two\n3. Three\n")

        self.assertEqual(rows, ["1. One", "2. Two", "3. Three"])

    def test_bullet_items_render_as_markdown_on_consecutive_rows(self) -> None:
        rows, _ = _render("- One\n- Two\n- Three\n")

        self.assertEqual(rows, ["- One", "- Two", "- Three"])

    def test_nested_items_hang_under_their_parent(self) -> None:
        rows, _ = _render("1. outer\n   - inner one\n   - inner two\n2. next\n")

        self.assertEqual(
            rows,
            ["1. outer", "   - inner one", "   - inner two", "2. next"],
        )

    def test_list_stays_contiguous_with_surrounding_prose(self) -> None:
        rows, _ = _render("Intro\n\n1. One\n2. Two\n\nOutro\n")

        self.assertEqual(rows, ["Intro", "1. One", "2. Two", "Outro"])

    def test_wrapped_item_tags_continuations_as_soft_wraps(self) -> None:
        """A wrapped item is one logical line: only its first row starts a
        line, so a copy pastes it as one line (no blank rows between items)."""
        width = 40
        strips, copy = transcript._settled_tagged(
            "1. " + "word " * 30 + "\n2. Second\n", width,
        )
        rows = [strip.text.rstrip() for strip in strips]

        first = next(i for i, row in enumerate(rows) if row.startswith("1. "))
        second = next(i for i, row in enumerate(rows) if row.startswith("2. "))
        self.assertTrue(all(not copy[i].starts for i in range(first + 1, second)))
        self.assertTrue(copy[second].starts)
        self.assertTrue(all(strip.cell_length == width for strip in strips))
