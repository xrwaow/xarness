"""Small error types shared across modules.

``SessionError`` lives here (not in ``session``) because lower-level
modules — the workspace store, ``diffview`` — need it too, and a local
import from ``session`` would be a cycle.
"""

from __future__ import annotations


class SessionError(Exception):
    """A user-facing command failure (reported as ``ok=False``/HTTP 400)."""


class SessionNotFound(SessionError):
    """No saved session by that name (the API's 404).

    A subclass so callers that only care that a load failed keep catching
    :class:`SessionError`, while the API can tell a missing session from a
    broken config or an unreadable file."""
