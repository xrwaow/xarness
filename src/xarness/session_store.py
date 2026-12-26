"""Save/load sessions, keyed by session name.

One :class:`StoredSession` (pydantic) is the whole persisted shape — the
single place its field names live. Sessions live in one SQLite database
(``sessions.db`` inside :data:`SESSIONS_DIR`): the session row carries the
state (including the turn checkpoints) and the cheap listing metadata, and
the conversation is a ``messages`` table — messages are immutable, so a
write only ever has to replace rows from a watermark onward
(``DELETE ... WHERE seq >= from_seq``, then insert). Nothing
re-serializes O(history) on every tool result. Image blobs stay
content-addressed files under the session directory.

Per-workspace state (tracking trees, exclusion sets, reference paths, and
settings such as servers kept on only there) lives in the same database,
in the ``workspaces`` / ``workspace_excludes`` / ``workspace_events``
tables: it is shared by every session opened in the same repo. Those tables
belong to :mod:`xarness.workspace`; this module owns the schema and the
connection.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import uuid
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .config import SandboxSettings
from .conversation import MESSAGE_ADAPTER, Conversation, Message, Usage
from .gitwork import TurnCheckpoint
from .images import ImageAttachment, ImageRef
from .protocol.views import SessionSummary, ViewState
from .util import utcnow_iso as _utcnow_iso

LOG = logging.getLogger(__name__)

SESSIONS_DIR = Path("~/.local/share/xarness/sessions").expanduser()

# Persisted-payload schema. Older states are migrated stepwise in
# :func:`load_state` (see MIGRATIONS); newer ones are rejected.
SCHEMA_VERSION = 6

_SAFE_SESSION_NAME = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}"
    r"(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,99})?$"
)


def _validate_session_name(name: str) -> str:
    """Reject names that could escape the sessions directory.

    A subagent's name is ``<parent>/agent-N``: exactly one slash, with a
    safe segment on either side."""
    if not isinstance(name, str) or not _SAFE_SESSION_NAME.match(name) or ".." in name:
        raise ValueError(f"invalid session name: {name!r}")
    return name


TITLE_MAX_CHARS = 64


def session_title(text: str, name: str) -> str:
    """A display title from the session's first user input: the opening of
    that message, whitespace-collapsed and cut at ``TITLE_MAX_CHARS`` (an
    input with nothing to show falls back to the session id)."""
    line = " ".join(text.split())
    if len(line) <= TITLE_MAX_CHARS:
        return line or name
    return line[:TITLE_MAX_CHARS].rstrip() + "…"


def display_name(name: str) -> str:
    """The short name shown for a session in a listing.

    A subagent is stored as ``<parent>/agent-N`` so it stays unique across
    parents; users only ever need the ``agent-N`` half, which is scoped by
    the group it is nested under."""
    return name.rsplit("/", 1)[-1]


def session_dir(name: str) -> Path:
    """Per-session directory: the image blobs.

    The slash in a subagent name is encoded so every session's blobs live
    in a flat directory: deleting a parent never takes its children's
    blobs with it."""
    return SESSIONS_DIR / _validate_session_name(name).replace("/", "%2F")


def _blob_path(name: str, image_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", image_id or ""):
        raise ValueError(f"invalid image id: {image_id!r}")
    return session_dir(name) / "blobs" / image_id


class SessionImageStore:
    """Content-addressed image bytes for one session.

    ``persist=False`` (a ``no_session`` conversation) keeps the blobs in
    memory: images still work for the provider, nothing touches disk."""

    # data-URL cache bound: to_wire re-encodes the same blobs every round
    # otherwise; the bytes never change once stored.
    URL_CACHE_LIMIT = 64

    def __init__(self, name: str, persist: bool = True) -> None:
        self.name = name
        self.persist = persist
        self._memory: dict[str, bytes] = {}
        self._url_cache: OrderedDict[str, str] = OrderedDict()

    def save(self, attachment: ImageAttachment) -> ImageRef:
        """Store one attachment's bytes; returns its content-addressed
        ref (the attachment already carries the id — the hash was computed
        once, on load)."""
        self._write(attachment.id, attachment.data())
        return ImageRef(
            id=attachment.id, name=attachment.name, mime=attachment.mime,
            width=attachment.width, height=attachment.height,
        )

    def load(self, image_id: str) -> bytes | None:
        if not self.persist:
            return self._memory.get(image_id)
        return load_blob(self.name, image_id)

    def store(self, data: bytes, image_id: str | None = None) -> str:
        """Store raw uploaded bytes under their content hash; returns the id.

        The one write path for blobs — client uploads use it (and a
        ``no_save`` session keeps them in memory, where the provider round
        can still reach them). A caller that already hashed the body passes
        ``image_id`` so it is not hashed twice."""
        image_id = image_id or hashlib.sha256(data).hexdigest()
        self._write(image_id, data)
        return image_id

    def enable_persistence(self) -> None:
        """Promote an in-memory draft image store to disk, flushing any
        blobs uploaded before the first message."""
        if self.persist:
            return
        self.persist = True
        for image_id, data in list(self._memory.items()):
            self._write(image_id, data)
        self._memory.clear()

    def _write(self, image_id: str, data: bytes) -> None:
        if self.persist:
            path = _blob_path(self.name, image_id)
            if not path.exists():
                path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                tmp = path.with_suffix(f".tmp-{uuid.uuid4().hex}")
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
        else:
            self._memory[image_id] = data

    def data_url(self, ref: ImageRef) -> str | None:
        """``data:<mime>;base64,...`` for one stored image, cached by id."""
        url = self._url_cache.get(ref.id)
        if url is None:
            data = self.load(ref.id)
            if data is None:
                return None
            url = f"data:{ref.mime};base64,{base64.b64encode(data).decode('ascii')}"
            self._url_cache[ref.id] = url
            while len(self._url_cache) > self.URL_CACHE_LIMIT:
                self._url_cache.popitem(last=False)
        else:
            self._url_cache.move_to_end(ref.id)
        return url


def load_blob(name: str, image_id: str) -> bytes | None:
    """Read one stored image blob straight from disk (saved sessions included,
    hosted or not)."""
    try:
        return _blob_path(name, image_id).read_bytes()
    except (OSError, ValueError):
        return None


def new_session_name() -> str:
    """A fresh UUID (hex, no dashes), unique for a newly started session."""
    return uuid.uuid4().hex


class StoredSession(BaseModel):
    """The persisted session shape: the one place its field names live.

    ``schema_version`` is serialized as ``schema`` (the sessions table's
    schema column). Optional keys are omitted when empty, so the row stays
    small."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = Field(alias="schema", default=SCHEMA_VERSION)
    updated_at: str = Field(default_factory=_utcnow_iso)
    # The runtime owner of both ``messages`` and the turn checkpoints. It is
    # never dumped whole (that would serialize the history on every write):
    # ``_state_block`` and ``serialize_state`` read the parts they need.
    conversation: Conversation = Field(default_factory=Conversation)
    # Generated once, from the first user input (see session_title); None
    # on a session saved by an older build — display falls back to the id.
    title: str | None = None
    profile: str | None = None
    # This session's own reasoning-effort override (None = the profile's
    # configured value), so a resumed session keeps what /effort set.
    cot_strength: str | None = None
    workspace: str | None = None
    # Set only for a subagent's session: the session that spawned it.
    parent_id: str | None = None
    # Per-session sandbox settings (resolved at creation from the config's
    # sandbox profiles; fixed except via /sandbox or /filter).
    sandbox_name: str | None = None
    sandbox_settings: SandboxSettings | None = None
    usage_total: Usage = Field(default_factory=Usage)
    last_usage: Usage = Field(default_factory=Usage)
    mode: str | None = None
    # The clients' view choices (see protocol.ViewState). View state, but
    # per-session, so it rides along with the rest of the session info.
    view: ViewState = Field(default_factory=ViewState)


# Meta blocks written before it was a summary: old key -> field name.
_LEGACY_META_KEYS = {"profile": "model", "sandbox_name": "sandbox"}


def _meta_block(stored: StoredSession) -> dict[str, Any]:
    """The small listing block, built without parsing a conversation on the
    read path. ``name``/``updated_at`` live in their own columns."""
    conversation = stored.conversation
    return {
        "title": stored.title,
        "workspace": stored.workspace,
        "model": stored.profile,
        "mode": stored.mode or "write",
        "sandbox": stored.sandbox_name,
        "parent_id": stored.parent_id,
        "message_count": conversation.visible_count(),
        "last_user_message_at": conversation.last_user_message_at(),
    }


def _db_path() -> Path:
    return SESSIONS_DIR / "sessions.db"


_local = threading.local()


def _connect(*, readonly: bool = False) -> sqlite3.Connection | None:
    """A per-thread cached connection (keyed by the database path, so tests
    that redirect SESSIONS_DIR get a fresh one).

    ``readonly`` is for paths that must not create anything (a
    ``--no-session`` run reads metas/refs/events): no database file means no
    answer, and an existing one is opened ``mode=ro``, so a read can neither
    create nor migrate it.

    The persist writes come from worker threads (to_thread reuses its pool
    threads), listing reads from the event loop; one connection per thread
    avoids cross-thread check_same_thread issues entirely and skips the
    per-operation PRAGMAs/DDL. WAL keeps a reader and the writer from
    blocking each other."""
    path = _db_path()
    slot = "ro" if readonly else "rw"
    cache = getattr(_local, "connections", None)
    if cache is None:
        cache = _local.connections = {}
    cached_path, cached = cache.get(slot, (None, None))
    if cached is not None and cached_path == path:
        return cached
    if cached is not None:
        cached.close()
        cache.pop(slot, None)
    if readonly:
        if not path.exists():
            return None
        connection = sqlite3.connect(
            f"file:{path}?mode=ro", uri=True, timeout=10.0,
        )
    else:
        SESSIONS_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
        connection = sqlite3.connect(path, timeout=10.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA busy_timeout=10000")
        _ensure_schema(connection)
    cache[slot] = (path, connection)
    return connection


@contextlib.contextmanager
def connection() -> sqlite3.Connection:
    """The thread's cached writer connection. An open transaction is
    committed on a clean exit (writers that do not manage their own ``with
    db`` block) and rolled back on error, so the next use starts clean."""
    db = _connect()
    assert db is not None
    try:
        yield db
    except BaseException:
        if db.in_transaction:
            db.rollback()
        raise
    else:
        if db.in_transaction:
            db.commit()


@contextlib.contextmanager
def read_connection() -> Iterator[sqlite3.Connection | None]:
    """The thread's cached read-only connection, or None when there is no
    database yet. Reading must never create (or migrate) the file."""
    yield _connect(readonly=True)


def migrate() -> None:
    """Bring an existing database up to the current schema.

    Reads stay side-effect free (they neither create nor migrate the file),
    so a host calls this once at startup: otherwise the first listings after
    an upgrade would query columns an old file does not have and report
    nothing."""
    if _db_path().exists():
        with connection():
            pass


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(_TABLES_DDL + _WORKSPACES_DDL + _EVENTS_DDL)
    # The rebuilds drop and recreate tables, and sqlite3 autocommits DDL
    # outside an explicit transaction: keep the whole migration atomic so a
    # crash cannot leave an empty table behind.
    connection.execute("BEGIN IMMEDIATE")
    try:
        _migrate_workspaces(connection)
        _migrate_events(connection)
        # After the migrations: an old event table has no ``session`` column.
        connection.execute(
            "CREATE INDEX IF NOT EXISTS workspace_events_turn "
            "ON workspace_events (root, session, turn)")
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


_TABLES_DDL = """
    CREATE TABLE IF NOT EXISTS sessions (
        name TEXT PRIMARY KEY,
        schema INTEGER NOT NULL,
        state TEXT NOT NULL,
        meta TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS messages (
        name TEXT NOT NULL,
        seq INTEGER NOT NULL,
        data TEXT NOT NULL,
        PRIMARY KEY (name, seq)
    );
    -- A workspace's exclusion sets: one row per excluded path, not a blob.
    CREATE TABLE IF NOT EXISTS workspace_excludes (
        root TEXT NOT NULL,
        path TEXT NOT NULL,
        kind TEXT NOT NULL,
        size INTEGER NOT NULL DEFAULT 0,
        mtime_ns INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (root, path, kind)
    );
"""

# The workspace's trees are columns: a refresh writes one row, not a JSON
# blob.
_WORKSPACES_DDL = """
    CREATE TABLE IF NOT EXISTS workspaces (
        root TEXT PRIMARY KEY,
        baseline_tree TEXT NOT NULL DEFAULT '',
        refs TEXT NOT NULL,
        settings TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL
    );
"""

# The event log's keys are columns (the path lists stay JSON: variable
# length). ``seq`` comes from the table, so no writer computes MAX(seq).
_EVENTS_DDL = """
    CREATE TABLE IF NOT EXISTS workspace_events (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        root TEXT NOT NULL,
        session TEXT NOT NULL,
        tool TEXT NOT NULL,
        turn TEXT,
        paths TEXT NOT NULL DEFAULT '[]',
        auto TEXT NOT NULL DEFAULT '[]',
        writes TEXT NOT NULL DEFAULT '[]'
    );
"""


def _migrate_workspaces(connection: sqlite3.Connection) -> None:
    """Split the old one-JSON-column ``workspaces`` shape into the new
    columns and excludes rows. The table is rebuilt rather than left with a
    dead NOT NULL ``state`` column that every new insert would have to fill.
    """
    columns = {row[1] for row in connection.execute(
        "PRAGMA table_info(workspaces)")}
    if "state" not in columns:
        return
    settings = "settings" if "settings" in columns else "''"
    rows = connection.execute(
        f"SELECT root, state, refs, {settings}, updated_at FROM workspaces",
    ).fetchall()
    connection.execute("DROP TABLE workspaces")
    connection.execute(_WORKSPACES_DDL)
    for root, state, refs, saved_settings, updated_at in rows:
        try:
            saved = json.loads(state or "{}")
        except json.JSONDecodeError:
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        baseline = str(saved.get("baseline_tree") or "")
        connection.execute(
            "INSERT OR REPLACE INTO workspaces (root, baseline_tree, "
            "refs, settings, updated_at) VALUES (?, ?, ?, ?, ?)",
            (root, baseline, refs, saved_settings, updated_at),
        )
        for kind in ("auto", "oversized"):
            connection.executemany(
                "INSERT OR IGNORE INTO workspace_excludes "
                "(root, path, kind) VALUES (?, ?, ?)",
                [(root, path, kind) for path in saved.get(kind) or ()
                 if isinstance(path, str)],
            )
        for path, key in (saved.get("binary") or {}).items():
            if isinstance(path, str) and isinstance(key, (list, tuple)) \
                    and len(key) == 2:
                connection.execute(
                    "INSERT OR IGNORE INTO workspace_excludes "
                    "(root, path, kind, size, mtime_ns) "
                    "VALUES (?, ?, 'binary', ?, ?)", (root, path, *key),
                )


def _migrate_events(connection: sqlite3.Connection) -> None:
    """Rebuild the old ``(root, seq, data)`` event table with its keys as
    columns, parsing the JSON once on the way over."""
    columns = {row[1] for row in connection.execute(
        "PRAGMA table_info(workspace_events)")}
    if "data" not in columns:
        return
    rows = connection.execute(
        "SELECT root, data FROM workspace_events ORDER BY seq").fetchall()
    connection.execute("DROP TABLE workspace_events")
    connection.execute(_EVENTS_DDL)
    for root, data in rows:
        try:
            raw = json.loads(data)
            connection.execute(
                "INSERT INTO workspace_events "
                "(root, session, tool, turn, paths, auto, writes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (root, raw["session"], raw["tool"], raw.get("turn"),
                 json.dumps(raw.get("paths") or ()),
                 json.dumps(raw.get("auto") or ()),
                 json.dumps(raw.get("writes") or ())),
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            continue


def _migrate_pre_v5(state: dict[str, Any]) -> dict[str, Any]:
    """The one shape change before schema 5: tracking moved out of the
    session row into the shared workspace row (``git``), and ``parent_id``
    was added."""
    state.pop("git", None)
    state.setdefault("parent_id", None)
    return state


def _migrate_v5(state: dict[str, Any]) -> dict[str, Any]:
    """Turn checkpoints no longer carry the workspace epoch. Dropping it
    makes every old turn non-revertible (there is no baseline tree to match),
    which is the conservative answer: its trees may be gone."""
    for turn in state.get("turns", {}).values():
        if isinstance(turn, dict):
            turn.pop("epoch", None)
    return state


# version N -> the function that turns a schema-N state into schema N+1.
# Applied stepwise by :func:`load_state`.
MIGRATIONS: dict[int, Any] = {
    **{version: _migrate_pre_v5 for version in range(1, 5)},
    5: _migrate_v5,
}


def _state_block(stored: StoredSession) -> dict[str, Any]:
    """Everything but the messages (and the redundant schema/version key).

    Dumping only the small fields — never the whole model — keeps a persist
    O(state), not O(history). ``turns`` is the conversation's own dict, the
    one runtime home."""
    state = stored.model_dump(
        mode="json", by_alias=True, exclude_none=True,
        exclude={"conversation", "schema_version", "updated_at"},
    )
    state["turns"] = {
        message_id: turn.model_dump(mode="json", exclude_none=True)
        for message_id, turn in stored.conversation.turns.items()
    }
    return state


def serialize_state(
    stored: StoredSession, from_seq: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Snapshot the live state into write instructions (call on the event
    loop; pydantic dumps copy, so the writer thread only ever touches plain
    data while the session keeps mutating).

    ``from_seq`` is the watermark: the first message index not known to be
    already on disk. Messages are immutable, so rows before the watermark
    stay; ``from_seq=0`` (first write, or after a truncation moved the
    watermark back) rewrites everything."""
    meta = _meta_block(stored)
    messages = stored.conversation.messages
    from_seq = max(0, min(from_seq, len(messages)))
    state = _state_block(stored)
    payload = {
        "state": state,
        "messages": [
            m.model_dump(
                mode="json", exclude_none=True, exclude_computed_fields=True,
            )
            for m in messages[from_seq:]
        ],
        "from_seq": from_seq,
        # A column, not a field inside the state blob.
        "updated_at": stored.updated_at,
    }
    return payload, meta


def write_state(
    name: str, payload: dict[str, Any], meta: dict[str, Any],
) -> None:
    """Apply one serialized write (runs in a worker thread).

    One transaction per write: readers never see a half-applied session,
    and a crash mid-write leaves the previous state intact. Rows from the
    watermark on are replaced — that covers appends AND the (rare)
    truncations, with no separate full-snapshot mode to keep in step."""
    _validate_session_name(name)
    state_json = json.dumps(payload["state"], separators=(",", ":"))
    from_seq = payload["from_seq"]
    rows = [
        (name, from_seq + index,
         json.dumps(message, separators=(",", ":")))
        for index, message in enumerate(payload["messages"])
    ]
    with connection() as db:
        db.execute(
            "DELETE FROM messages WHERE name = ? AND seq >= ?",
            (name, from_seq),
        )
        db.executemany(
            "INSERT OR REPLACE INTO messages (name, seq, data) VALUES (?, ?, ?)",
            rows,
        )
        db.execute(
            "INSERT OR REPLACE INTO sessions "
            "(name, schema, state, meta, updated_at) VALUES (?, ?, ?, ?, ?)",
            (name, SCHEMA_VERSION, state_json,
             json.dumps(meta, separators=(",", ":")),
             payload["updated_at"]),
        )


def load_state(name: str) -> StoredSession:
    """Load one saved session: the state row plus its replayed messages.

    Uses the writer connection (unlike the listing reads): loading a saved
    session may have to run the one-off schema import, and it is only
    reached once a meta row proved the database exists."""
    _validate_session_name(name)
    if not _db_path().exists():
        raise OSError(f"no saved session named {name!r}")
    with connection() as db:
        row = db.execute(
            "SELECT schema, state, updated_at FROM sessions WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            raise OSError(f"no saved session named {name!r}")
        schema, state_json, updated_at = row
        if schema > SCHEMA_VERSION:
            raise ValueError(
                f"session schema {schema} is not supported "
                f"(current {SCHEMA_VERSION}); start a new session"
            )
        rows = db.execute(
            "SELECT data FROM messages WHERE name = ? ORDER BY seq", (name,)
        ).fetchall()
    raw_state = json.loads(state_json)
    while schema < SCHEMA_VERSION:
        migrate = MIGRATIONS.get(schema)
        if migrate is None:
            raise ValueError(
                f"session schema {schema} is not supported "
                f"(current {SCHEMA_VERSION}); start a new session"
            )
        raw_state = migrate(raw_state)
        schema += 1
    # A state saved by an older build may carry a since-renamed key. Config
    # files reject it with a pointed error (SandboxSettings), but a saved
    # session cannot be hand-edited — migrate it or it stays unloadable.
    settings = raw_state.get("sandbox_settings")
    if isinstance(settings, dict) and "use_container" in settings:
        settings["use_sandbox"] = settings.pop("use_container")
    raw_state["updated_at"] = updated_at
    # ``turns`` is the persisted shape of Conversation.turns; it lives in the
    # state row (not on the messages) and is folded back into the one runtime
    # home instead of being validated as a second model field.
    turns = raw_state.pop("turns", None) or {}
    stored = StoredSession(schema=SCHEMA_VERSION, **raw_state)
    stored.conversation.turns = {
        message_id: TurnCheckpoint.model_validate(turn)
        for message_id, turn in turns.items()
    }
    messages: list[Message] = []
    for (data,) in rows:
        messages.append(MESSAGE_ADAPTER.validate_python(json.loads(data)))
    stored.conversation.messages = messages
    # The list was replaced wholesale: recompute the derived visible index.
    stored.conversation._recompute_visible()
    return stored


def load_meta(name: str) -> SessionSummary | None:
    """One saved session's listing row."""
    try:
        with read_connection() as db:
            if db is None:
                return None
            row = db.execute(
                "SELECT meta, updated_at FROM sessions WHERE name = ?",
                (name,),
            ).fetchone()
    except sqlite3.Error as exc:
        # A locked or corrupt database must not look like "no saved sessions".
        LOG.warning("could not read session %s: %s", name, exc)
        return None
    return _meta_row(name, row)


def load_metas() -> dict[str, SessionSummary]:
    """Every saved session's listing row, in one query that never parses a
    conversation. Side-effect free: a ``--no-session`` host may call it."""
    _warn_legacy_json_sessions()
    try:
        with read_connection() as db:
            if db is None:
                return {}
            rows = db.execute(
                "SELECT name, meta, updated_at FROM sessions"
            ).fetchall()
    except sqlite3.Error as exc:
        LOG.warning("could not list saved sessions: %s", exc)
        return {}
    metas: dict[str, SessionSummary] = {}
    for name, meta_json, updated_at in rows:
        meta = _meta_row(name, (meta_json, updated_at))
        if meta is not None:
            metas[name] = meta
    return metas


def _meta_row(
    name: str, row: tuple[str, str] | None,
) -> SessionSummary | None:
    """Decode one (meta JSON, updated_at column) row, injecting the name
    and the column value the meta block deliberately does not duplicate."""
    if row is None:
        return None
    meta_json, updated_at = row
    try:
        meta = json.loads(meta_json)
    except json.JSONDecodeError:
        return None
    # A meta block written before the summary shape owned these names.
    meta = {
        _LEGACY_META_KEYS.get(key, key): value for key, value in meta.items()
    }
    return SessionSummary.model_validate(
        {**meta, "name": name, "updated_at": updated_at},
    )


def delete_session(name: str) -> bool:
    # Validate before touching the database: the name is the only guard
    # against a path escape in ``session_dir``, and a bad one must not leave
    # the rows already deleted.
    _validate_session_name(name)
    existed = False
    if _db_path().exists():
        with connection() as db:
            cursor = db.execute(
                "DELETE FROM messages WHERE name = ?", (name,))
            existed = cursor.rowcount > 0
            cursor = db.execute(
                "DELETE FROM sessions WHERE name = ?", (name,))
            existed = existed or cursor.rowcount > 0
    directory = session_dir(name)
    if directory.is_dir():
        shutil.rmtree(directory)
        existed = True
    return existed


_legacy_warned = False


def _warn_legacy_json_sessions() -> None:
    """Log, once, that pre-SQLite (schema 3 JSON) sessions exist on disk but
    are not readable by this build — they are silently invisible in
    listings otherwise."""
    global _legacy_warned
    if _legacy_warned:
        return
    _legacy_warned = True
    try:
        legacy = [
            path.parent.name for path in SESSIONS_DIR.glob("*/meta.json")
        ]
    except OSError:
        return
    if legacy:
        LOG.warning(
            "skipping %d session(s) saved in the pre-SQLite JSON format "
            "(no importer in this build): %s",
            len(legacy), ", ".join(sorted(legacy)),
        )
