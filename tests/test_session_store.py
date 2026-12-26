"""Tests for session persistence: round-trip of local-only message fields."""

import asyncio
import json
import tempfile
import uuid
from pathlib import Path

import pytest

from xarness import session_store
from xarness.config import CotStrength, ProviderProfile
from xarness.conversation import (
    SUMMARY_PREFIX,
    AssistantMessage,
    Conversation,
    Timing,
    ToolCall,
    Usage,
    user_message,
)
from xarness.protocol import ContentDelta, RoundComplete
from xarness.session import Session

PROFILE = ProviderProfile(
    base_url="https://api.example.test/v1", api_key_env=None,
    model_id="test-model",
    max_context=1000,
    cot_strength=CotStrength.MEDIUM,
)


def _save(name: str, stored: session_store.StoredSession) -> None:
    # Turn checkpoints live on the conversation (the one home) and land in
    # the state row at serialize time.
    payload, meta = session_store.serialize_state(stored)
    session_store.write_state(name, payload, meta)


def test_new_session_names_are_uuids() -> None:
    names = {session_store.new_session_name() for _ in range(20)}
    assert all(uuid.UUID(name).hex == name for name in names)
    assert len(names) == 20


def test_subagent_names_keep_their_parent_but_show_the_short_half(
    tmp_path, monkeypatch,
) -> None:
    """A child is stored as ``<parent>/agent-N`` (unique in the DB) but a
    listing shows just ``agent-N``; its blobs stay in a flat directory so
    deleting the parent cannot remove them."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    parent = "550e8400e29b41d4a716446655440000"
    child = f"{parent}/agent-1"
    assert session_store.display_name(child) == "agent-1"
    assert session_store.display_name(parent) == parent

    assert session_store.session_dir(child) == (
        tmp_path / f"{parent}%2Fagent-1"
    )
    assert session_store.session_dir(parent) == tmp_path / parent
    with pytest.raises(ValueError):
        session_store.session_dir("../../escape")


def test_message_fields_round_trip(tmp_path, monkeypatch) -> None:
    """usage / turn checkpoints survive save + load, and stay out of the
    wire format."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)

    conversation = Conversation()
    user = user_message("hi")
    assistant = AssistantMessage(
        content="hello", reasoning="thoughts",
        usage=Usage(input_tokens=12, output_tokens=3),
    )
    conversation.add(user)
    conversation.add(assistant)
    conversation.begin_turn(user, "abc123")
    conversation.turns[user.id].after_tree = "def456"
    _save("s", session_store.StoredSession(profile="m", conversation=conversation))

    loaded = session_store.load_state("s").conversation
    assert [m.role for m in loaded.messages] == ["user", "assistant"]
    assert loaded.messages[1].usage == Usage(input_tokens=12, output_tokens=3)
    assert loaded.messages[1].reasoning == "thoughts"
    turn = loaded.turns[loaded.messages[0].id]
    assert turn.before_tree == "abc123"
    assert turn.after_tree == "def456"

    # Local-only fields never reach the wire.
    assert all(
        "usage" not in m and "checkpoint" not in m
        for m in loaded.to_wire()
    )


def test_usage_totals_round_trip(tmp_path, monkeypatch) -> None:
    """Cumulative and last-round token counters persist, so a reloaded
    session's footer shows real in/out/ctx instead of 0."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)

    conversation = Conversation()
    conversation.add(user_message("hi"))
    conversation.add(AssistantMessage(content="hello"))
    _save("s", session_store.StoredSession(
        profile="m", workspace="/w", conversation=conversation,
        usage_total=Usage(input_tokens=1200, output_tokens=340),
        last_usage=Usage(input_tokens=1100, output_tokens=300),
    ))
    loaded = session_store.load_state("s")
    # The model and context accounting a resumed session needs are all here.
    assert loaded.profile == "m" and loaded.workspace == "/w"
    assert loaded.usage_total == Usage(input_tokens=1200, output_tokens=340)
    assert loaded.last_usage == Usage(input_tokens=1100, output_tokens=300)

    # A session saved with no usage yet loads as zeros.
    _save("empty", session_store.StoredSession(profile="m", conversation=conversation))
    empty = session_store.load_state("empty")
    assert (empty.usage_total.input_tokens, empty.usage_total.output_tokens) == (0, 0)
    assert (empty.last_usage.input_tokens, empty.last_usage.output_tokens) == (0, 0)


def test_mode_round_trips(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    _save("s", session_store.StoredSession(
        profile="m", conversation=Conversation(), mode="plan",
    ))
    assert session_store.load_state("s").mode == "plan"
    # The listing row tracks the session's own mode too.
    meta = session_store.load_meta("s")
    assert meta is not None and meta.mode == "plan"


def test_to_wire_drops_unpaired_tool_calls() -> None:
    """A tool call without a recorded result (turn interrupted mid-execution,
    session saved) must not reach the wire as an unpaired call: providers
    reject unpaired calls. Repair adds the synthetic result; to_wire then
    sends every message as-is."""

    def make_conversation(content, calls, results):
        conversation = Conversation()
        conversation.add(user_message("go"))
        conversation.add(AssistantMessage(content=content, tool_calls=calls))
        for call_id, output in results:
            conversation.add(
                __import__("xarness.conversation", fromlist=["ToolMessage"]).ToolMessage(
                    tool_call_id=call_id, content=output,
                )
            )
        conversation.repair_orphaned_tool_calls()
        return conversation

    # Two calls, one answered: the orphaned call gets a synthetic result.
    conversation = make_conversation(
        "",
        [ToolCall(call_id="call_1", name="run_bash", arguments_json="{}"), ToolCall(call_id="call_2", name="read_file", arguments_json="{}")],
        [("call_1", "ok")],
    )
    wire = conversation.to_wire()
    assert [m["role"] for m in wire] == ["user", "assistant", "tool", "tool"]
    assert [c["id"] for c in wire[1]["tool_calls"]] == ["call_1", "call_2"]
    # The synthetic result sits directly after the assistant message that
    # owns the call (adjacency), before the recorded result.
    assert wire[2]["tool_call_id"] == "call_2"
    assert wire[2]["content"] == "interrupted"
    assert wire[3]["tool_call_id"] == "call_1"

    # Text plus both calls survive; the synthetic result keeps the round valid.
    wire = make_conversation(
        "let me check",
        [ToolCall(call_id="call_1", name="run_bash", arguments_json="{}"), ToolCall(call_id="call_2", name="read_file", arguments_json="{}")],
        [("call_1", "ok")],
    ).to_wire()
    assert wire[1]["content"] == "let me check"
    assert [c["id"] for c in wire[1]["tool_calls"]] == ["call_1", "call_2"]

    # No answered calls and no content: repair adds a synthetic result for
    # the unanswered call so the round stays valid.
    wire = make_conversation(
        "", [ToolCall(call_id="call_1", name="run_bash", arguments_json="{}")], []
    ).to_wire()
    assert [m["role"] for m in wire] == ["user", "assistant", "tool"]

    # Fully answered calls are untouched.
    wire = make_conversation(
        "",
        [ToolCall(call_id="call_1", name="run_bash", arguments_json="{}"), ToolCall(call_id="call_2", name="read_file", arguments_json="{}")],
        [("call_1", "ok"), ("call_2", "ok")],
    ).to_wire()
    assert [c["id"] for c in wire[1]["tool_calls"]] == ["call_1", "call_2"]


def test_resumed_session_undo_rolls_back(tmp_path, monkeypatch) -> None:
    """/undo works after a resume: the snapshot and checkpoint sha loaded
    from the session file drive the same rollback as in-session."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)

    client_script = [ContentDelta(text="answer"), RoundComplete(usage=Usage(input_tokens=10, output_tokens=4))]

    class FakeClient:
        async def stream(self, wire_messages, tools=None):
            for event in client_script:
                yield event

    session = _session(FakeClient())
    asyncio.run(_send(session, "hi"))
    _save("s", session_store.StoredSession(profile="m", conversation=session.conversation))

    resumed = session_store.load_state("s").conversation
    session2 = _session(FakeClient())
    session2.conversation = resumed

    plan = session2.conversation.rollback_plan()
    assert plan is not None and plan.user_text == "hi"
    session2.conversation.apply_rollback(plan)
    assert session2.conversation.messages == []
    assert session2.usage_total == Usage(input_tokens=0, output_tokens=0)


def _session(client) -> Session:
    """A non-persisting session: these tests own the store themselves."""
    return Session(
        name="test", workspace=Path(tempfile.mkdtemp()), profile=PROFILE,
        profile_name="test", api_key="k", client=client, no_save=True,
    )


async def _send(session: Session, text: str) -> None:
    session._begin_turn(text, None, None)
    async for _ in session._stream_round():
        pass


def test_session_title_comes_from_the_first_user_input(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)

    class FakeClient:
        async def stream(self, wire_messages, tools=None):
            yield RoundComplete(usage=Usage())

    long = "fix the login bug" + " x" * 60
    session = _session(FakeClient())
    asyncio.run(_send(session, f"  {long[:29]}\n  {long[29:]}  "))
    # The first input, whitespace-collapsed and cut, kept across turns.
    assert session.title == long[:64].rstrip() + "…"
    asyncio.run(_send(session, "second message"))
    assert session.title.startswith("fix the login")

    _save("s", session_store.StoredSession(conversation=session.conversation, title=session.title))
    assert session_store.load_state("s").title == session.title
    assert session_store.load_meta("s").title == session.title

    # A session saved before titles existed falls back to the id.
    _save("old", session_store.StoredSession())
    assert session_store.load_meta("old").title is None
    assert session_store.session_title("  \n ", "abc") == "abc"


def test_meta_block_written_and_read_without_parsing_conversation(tmp_path, monkeypatch) -> None:
    from xarness import session_store as store

    monkeypatch.setattr(store, "SESSIONS_DIR", tmp_path / "sessions")
    conversation = Conversation()
    conversation.add(user_message("q", timing=Timing(send="2026-01-01T00:00:00+00:00")))
    conversation.add(AssistantMessage(content="a"))
    _save("s", store.StoredSession(
        profile="p", workspace="/w", parent_id="parent",
        sandbox_name="sb", conversation=conversation,
    ))
    meta = store.load_meta("s")
    # A saved session's meta block IS its listing row.
    assert meta.name == "s" and meta.state == "saved" and not meta.active
    assert meta.workspace == "/w"
    assert meta.message_count == 2
    assert meta.last_user_message_at == "2026-01-01T00:00:00+00:00"
    assert meta.parent_id == "parent"
    assert not meta.tracking
    assert meta.model == "p" and meta.sandbox == "sb"

    # Reading the meta must not build Conversation objects (the whole point:
    # listing and last-used lookups stay cheap).
    def explode(*args, **kwargs):
        raise AssertionError("full conversation parsed")
    monkeypatch.setattr(store, "load_state", explode)
    meta = store.load_meta("s")
    assert meta.workspace == "/w" and meta.message_count == 2
    assert meta.last_user_message_at == "2026-01-01T00:00:00+00:00"
    assert store.load_metas()["s"].workspace == "/w"


def test_saved_sessions_carry_a_schema_version(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    conversation.add(user_message("hi"))
    _save("s", session_store.StoredSession(conversation=conversation))
    # The version lives in its own column (not duplicated in meta).
    with session_store.connection() as db:
        (schema,) = db.execute(
            "SELECT schema FROM sessions WHERE name = 's'").fetchone()
    assert schema == session_store.SCHEMA_VERSION
    assert session_store.load_state("s").schema_version == session_store.SCHEMA_VERSION


def test_tool_calls_persist_in_internal_shape(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    conversation.add(AssistantMessage(
        content="",
        tool_calls=[ToolCall(call_id="c1", name="run_bash", arguments_json="{}")],
    ))
    _save("s", session_store.StoredSession(conversation=conversation))
    loaded = session_store.load_state("s").conversation.messages[0]
    assert loaded.tool_calls == [
        ToolCall(call_id="c1", name="run_bash", arguments_json="{}"),
    ]


def test_schema_4_rows_are_migrated_on_load(tmp_path, monkeypatch) -> None:
    """Loading an old row applies the stepwise migration in memory: the git
    block is dropped and parent_id appears."""
    import sqlite3

    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    connection = sqlite3.connect(tmp_path / "sessions.db")
    connection.executescript(
        "CREATE TABLE sessions ("
        "name TEXT PRIMARY KEY, schema INTEGER NOT NULL, state TEXT NOT NULL,"
        " meta TEXT NOT NULL, updated_at TEXT NOT NULL);"
    )
    old_state = {
        "workspace": "/w",
        "git": {"repo_root": "/w", "git_dir": "/w/.git"},
    }
    with connection:
        connection.execute(
            "INSERT INTO sessions (name, schema, state, meta, updated_at)"
            " VALUES (?, ?, ?, ?, ?)",
            ("old", 4, json.dumps(old_state), "{}", ""),
        )
    connection.close()

    loaded = session_store.load_state("old")
    assert loaded.schema_version == session_store.SCHEMA_VERSION
    assert loaded.parent_id is None


def test_unsupported_schemas_are_rejected(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)

    def plant(name: str, schema: int) -> None:
        import sqlite3
        connection = sqlite3.connect(tmp_path / "sessions.db")
        connection.executescript(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "name TEXT PRIMARY KEY, schema INTEGER NOT NULL, state TEXT NOT NULL,"
            " meta TEXT NOT NULL, updated_at TEXT NOT NULL);"
        )
        with connection:
            connection.execute(
                "INSERT INTO sessions (name, schema, state, meta, updated_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (name, schema, "{}", "{}", ""),
            )
        connection.close()

    plant("future", session_store.SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="not supported"):
        session_store.load_state("future")

    # A known older schema migrates instead of failing.
    plant("old", session_store.SCHEMA_VERSION - 1)
    assert session_store.load_state("old").schema_version == (
        session_store.SCHEMA_VERSION)


def test_meta_written_and_removed(tmp_path, monkeypatch) -> None:
    """Writing folds metadata into the per-session meta file; deleting the
    session drops its directory."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    conversation.add(user_message("q", timing=Timing(send="2026-01-01T00:00:00+00:00")))
    _save("s", session_store.StoredSession(
        profile="m", workspace="/w", conversation=conversation,
    ))

    meta = session_store.load_meta("s")
    assert meta.workspace == "/w" and meta.message_count == 1
    assert list(session_store.load_metas()) == ["s"]

    assert session_store.delete_session("s") is True
    assert session_store.load_metas() == {}


def test_meta_block_written_before_the_summary_shape_still_loads(
    tmp_path, monkeypatch,
) -> None:
    """A meta row from an older build names its fields profile/sandbox_name;
    it must still list with its model and sandbox."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    _save("s", session_store.StoredSession(conversation=Conversation()))
    with session_store.connection() as db:
        db.execute(
            "UPDATE sessions SET meta = ? WHERE name = 's'",
            (json.dumps({"workspace": "/w", "profile": "p",
                         "sandbox_name": "sb"}),),
        )
    meta = session_store.load_meta("s")
    assert meta.workspace == "/w" and meta.model == "p" and meta.sandbox == "sb"


def test_summary_message_round_trips(tmp_path, monkeypatch) -> None:
    """A compacted session keeps its summary marker and its hidden history."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    conversation.add(user_message("before"))
    conversation.add(AssistantMessage(content="answer"))
    conversation.add(user_message(f"{SUMMARY_PREFIX}\n\nhandoff", is_summary=True))
    _save("s", session_store.StoredSession(profile="m", conversation=conversation))
    loaded = session_store.load_state("s").conversation
    assert [m.role for m in loaded.messages[:loaded.visible_index()]] == ["user", "assistant"]
    assert [m.role for m in loaded.visible_messages()] == ["user"]
    assert loaded.visible_messages()[0].is_summary is True


def test_watermark_write_replaces_truncated_rows(tmp_path, monkeypatch) -> None:
    """A rollback moves the persist watermark back: the rows past the cut
    are replaced on disk, not left behind by an append."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    first = conversation.add(user_message("one"))
    conversation.begin_turn(first, None)
    conversation.add(AssistantMessage(content="a"))
    second = conversation.add(user_message("two"))
    conversation.begin_turn(second, None)
    conversation.add(AssistantMessage(content="b"))
    stored = session_store.StoredSession(profile="m", conversation=conversation)
    session_store.write_state("s", *session_store.serialize_state(stored))
    assert [m.content for m in session_store.load_state("s").conversation.messages] == [
        "one", "a", "two", "b",
    ]

    # Truncate to the first turn and rewrite from the watermark.
    plan = conversation.rollback_plan_to(second)
    conversation.apply_rollback(plan)
    payload, meta = session_store.serialize_state(stored, from_seq=plan.drop_from)
    assert payload["from_seq"] == plan.drop_from
    session_store.write_state("s", payload, meta)
    assert [m.content for m in session_store.load_state("s").conversation.messages] == [
        "one", "a",
    ]
    # And the pruned turn is gone from the state row.
    assert second.id not in session_store.load_state("s").conversation.turns


def test_turns_persist_in_the_state_row_not_the_messages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    user = conversation.add(user_message("hi"))
    conversation.begin_turn(user, "abc")
    stored = session_store.StoredSession(profile="m", conversation=conversation)
    session_store.write_state("s", *session_store.serialize_state(stored))
    # The message row carries no checkpoint...
    with session_store.connection() as db:
        (row,) = db.execute(
            "SELECT data FROM messages WHERE name = 's'").fetchone()
    assert "turn" not in json.loads(row)
    # ...the state row does, and a reload restores it.
    loaded = session_store.load_state("s")
    turn = loaded.conversation.turns[user.id]
    assert turn.before_tree == "abc"
    assert turn.after_tree is None


def test_reads_never_create_the_database(tmp_path, monkeypatch) -> None:
    """The read side is side-effect free: with no database file the loaders
    answer "nothing saved" and leave the store directory unwritten (a
    --no-session run must never create sessions.db)."""
    from xarness import workspace as workspace_mod

    store = tmp_path / "db"
    monkeypatch.setattr(session_store, "SESSIONS_DIR", store)
    assert session_store.load_metas() == {}
    assert session_store.load_meta("anything") is None
    assert workspace_mod.load_workspace_refs(tmp_path) == []
    assert not store.exists()

    # Once a database exists, reads work against it in ``mode=ro``: they see
    # what was written (here by the writer path) without opening it for
    # writing themselves.
    workspace_mod.save_workspace_refs(tmp_path, ["notes.md"])
    assert workspace_mod.load_workspace_refs(tmp_path) == ["notes.md"]
    assert session_store.load_metas() == {}


def test_change_workspace_ref_adds_and_removes(tmp_path, monkeypatch) -> None:
    from xarness import workspace as workspace_mod
    from xarness.errors import SessionError

    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path / "db")
    notes = tmp_path / "notes"
    notes.mkdir()
    specs, _host = workspace_mod.change_workspace_ref(
        tmp_path, str(notes), add=True,
    )
    assert specs == [str(notes.resolve())]
    # Adding twice is idempotent (no duplicate).
    specs, _ = workspace_mod.change_workspace_ref(tmp_path, "notes", add=True)
    assert specs == [str(notes.resolve())]
    specs, _ = workspace_mod.change_workspace_ref(tmp_path, "notes", add=False)
    assert specs == []
    with pytest.raises(SessionError):
        workspace_mod.change_workspace_ref(tmp_path, "missing", add=True)
    with pytest.raises(SessionError):
        workspace_mod.change_workspace_ref(tmp_path, "notes", add=False)


def test_schema_5_checkpoints_drop_the_epoch_on_load(tmp_path, monkeypatch) -> None:
    """A schema-5 checkpoint carried an epoch. It is dropped on load and no
    baseline is invented, so old turns read as non-revertible (conservative:
    their trees may be gone)."""
    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    conversation = Conversation()
    user = conversation.add(user_message("hi"))
    conversation.begin_turn(user, "abc")
    conversation.turns[user.id].after_tree = "def"
    _save("s", session_store.StoredSession(conversation=conversation))
    with session_store.connection() as db:
        (state_json,) = db.execute(
            "SELECT state FROM sessions WHERE name = 's'").fetchone()
        state = json.loads(state_json)
        state["turns"][user.id].update({"epoch": 3, "closed": True})
        state["turns"][user.id].pop("baseline_tree", None)
        db.execute(
            "UPDATE sessions SET schema = 5, state = ? WHERE name = 's'",
            (json.dumps(state),),
        )

    loaded = session_store.load_state("s").conversation
    turn = loaded.turns[user.id]
    assert (turn.before_tree, turn.after_tree) == ("abc", "def")
    assert loaded.turn_checkpoints(baseline_tree="any") == []


def test_migrate_upgrades_before_a_readonly_read(tmp_path, monkeypatch) -> None:
    """Reads never migrate on their own, so a host calls ``migrate`` once at
    startup; without it an old file's new columns would read as absent."""
    import sqlite3

    from xarness import workspace as workspace_mod

    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    connection = sqlite3.connect(tmp_path / "sessions.db")
    connection.executescript(
        "CREATE TABLE workspaces (root TEXT PRIMARY KEY,"
        " state TEXT NOT NULL, refs TEXT NOT NULL,"
        " settings TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL);"
    )
    with connection:
        connection.execute(
            "INSERT INTO workspaces VALUES (?, ?, ?, ?, ?)",
            ("/w", json.dumps({"baseline_tree": "b" * 40,
                                "head_tree": "h" * 40}), "[]", "{}", ""),
        )
    connection.close()

    assert workspace_mod._row(Path("/w")) is None  # old columns
    session_store.migrate()
    row = workspace_mod._row(Path("/w"))
    assert row is not None and row[0] == "b" * 40


def test_old_workspace_blobs_migrate_to_columns_and_excludes(
    tmp_path, monkeypatch,
) -> None:
    """An existing database's JSON workspace state and JSON event rows are
    split into the new tables once, when the schema is created."""
    import sqlite3

    from xarness import workspace as workspace_mod

    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    connection = sqlite3.connect(tmp_path / "sessions.db")
    connection.executescript(
        "CREATE TABLE workspaces (root TEXT PRIMARY KEY,"
        " state TEXT NOT NULL, refs TEXT NOT NULL,"
        " settings TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL);"
        "CREATE TABLE workspace_events (root TEXT NOT NULL,"
        " seq INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY (root, seq));"
    )
    with connection:
        connection.execute(
            "INSERT INTO workspaces VALUES (?, ?, ?, ?, ?)",
            ("/w", json.dumps({
                "baseline_tree": "b" * 40, "head_tree": "h" * 40, "epoch": 7,
                "auto": ["dist"], "oversized": ["big.bin"],
                "binary": {"img.png": [3, 4]},
            }), '["/notes.md"]', "{}", ""),
        )
        connection.execute(
            "INSERT INTO workspace_events VALUES (?, ?, ?)",
            ("/w", 1, json.dumps({
                "session": "s", "tool": "edit_file", "turn": "t",
                "paths": ["a.py"], "auto": [], "writes": [["a.py", None, "x"]],
            })),
        )
    connection.close()

    with session_store.connection() as db:  # opens, migrating on the way
        assert db.execute(
            "SELECT baseline_tree FROM workspaces").fetchone() == ("b" * 40,)
        assert sorted(db.execute(
            "SELECT path, kind, size, mtime_ns FROM workspace_excludes"
        ).fetchall()) == [
            ("big.bin", "oversized", 0, 0),
            ("dist", "auto", 0, 0),
            ("img.png", "binary", 3, 4),
        ]
        assert "state" not in {
            row[1] for row in db.execute("PRAGMA table_info(workspaces)")}

    assert workspace_mod.load_workspace_refs("/w") == ["/notes.md"]
    (event,) = workspace_mod._read_events(Path("/w"))
    assert (event.session, event.tool, event.turn) == ("s", "edit_file", "t")
    assert event.paths == ("a.py",)
    assert event.writes == (("a.py", None, "x"),)
