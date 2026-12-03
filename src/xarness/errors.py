"""Small error types shared across modules.

``SessionError`` lives here (not in ``session``) because lower-level
modules — the workspace store, ``diffview`` — need it too, and a local
import from ``session`` would be a cycle.
"""

from __future__ import annotations


class SessionError(Exception):
    """A user-facing command failure (reported as ``ok=False``/HTTP 400)."""
