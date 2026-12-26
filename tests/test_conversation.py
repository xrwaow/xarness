"""Domain invariants for the conversation model."""

from xarness.conversation import Conversation, user_message


def test_sent_user_message_owns_a_turn_checkpoint() -> None:
    conversation = Conversation()
    user = conversation.add(user_message("hi"))
    conversation.begin_turn(user, "before")

    turn = conversation.turns[user.id]
    assert turn.before_tree == "before"
    assert turn.after_tree is None  # open
    assert conversation.open_turn is turn
    # The message itself stays immutable: the checkpoint lives in the
    # conversation's side table, keyed by the message id.
    assert "turn" not in user.model_dump()


def test_steered_user_message_does_not_own_a_checkpoint() -> None:
    conversation = Conversation()
    user = conversation.add(user_message("hi"))
    conversation.begin_turn(user, "before")
    steered = conversation.add(user_message("steered"))

    assert user.id in conversation.turns
    assert steered.id not in conversation.turns


def test_rollback_to_a_steered_message_drops_from_its_turn() -> None:
    """A message sent mid-turn has no checkpoint of its own, so its edits
    belong to the turn it landed in: the drop starts at that turn's opening
    message. Starting at the steered message would remove it and leave every
    file it caused edited."""
    conversation = Conversation()
    opener = conversation.add(user_message("do it"))
    conversation.begin_turn(opener, "a")
    conversation.turns[opener.id].after_tree = "b"
    steered = conversation.add(user_message("also this"))

    plan = conversation.rollback_plan_to(steered)

    assert plan.widened
    assert plan.drop_from == 0
    assert plan.user_text == "do it"
    assert plan.revert_turns == [opener.id]


def test_open_and_finished_turn() -> None:
    conversation = Conversation()
    user = conversation.add(user_message("hi"))
    conversation.begin_turn(user, "before")
    turn = conversation.turns[user.id]
    assert conversation.open_turn is turn

    turn.after_tree = "after"
    assert conversation.open_turn is None
    # An untracked turn still finishes: the empty string is the sentinel.
    turn.after_tree = ""
    assert conversation.open_turn is None


def test_turn_checkpoints_are_baseline_scoped() -> None:
    """A turn opened against an earlier baseline (before an accept/reject)
    is not revertible; the current baseline's turns are."""
    conversation = Conversation()
    first = conversation.add(user_message("one"))
    conversation.begin_turn(first, "a", baseline_tree="t0")
    conversation.turns[first.id].after_tree = "b"
    second = conversation.add(user_message("two"))
    conversation.begin_turn(second, "b", baseline_tree="t1")
    conversation.turns[second.id].after_tree = "c"

    assert [
        t.after_tree for t in conversation.turn_checkpoints(baseline_tree="t1")
    ] == ["c"]
    assert len(conversation.turn_checkpoints(baseline_tree="t0")) == 1
    assert len(conversation.turn_checkpoints()) == 2


def test_rollback_prunes_dropped_turns() -> None:
    conversation = Conversation()
    first = conversation.add(user_message("one"))
    conversation.begin_turn(first, "a")
    second = conversation.add(user_message("two"))
    conversation.begin_turn(second, "b")

    plan = conversation.rollback_plan_to(first)
    conversation.apply_rollback(plan)

    # Rolling back TO first truncates at first: both turns are gone.
    assert second.id not in conversation.turns
    assert first.id not in conversation.turns
    assert conversation.turns == {}


def test_the_last_summary_defines_the_visible_slice() -> None:
    conversation = Conversation()
    conversation.add(user_message("old"))
    conversation.add(user_message("summary", is_summary=True))

    assert [m.content for m in conversation.visible_messages()] == ["summary"]
    assert [m.content for m in conversation.messages[:conversation.visible_index()]] == ["old"]
    # Undoing a compaction pops the summary: the old messages come back.
    conversation.apply_rollback(
        conversation.rollback_plan()
    )
    assert [m.content for m in conversation.visible_messages()] == ["old"]


def test_a_tool_call_carries_its_derived_line() -> None:
    """Both clients render one tool row from the host's numbers: the
    one-line detail and the +/− counts are derived here, not per client, so
    the same edit_file cannot show two different totals."""
    from xarness.conversation import ToolCall
    from xarness.tool_text import display_name

    edit = ToolCall(
        call_id="c1", name="edit_file",
        arguments_json=(
            '{"path": "app.py", "edits": [{"old_string": "a\\nb", '
            '"new_string": "a\\nc\\nd"}]}'
        ),
    )
    assert edit.detail == "+2 -1 app.py"
    assert (edit.additions, edit.deletions) == (2, 1)
    # The provider payload is spelled out, so the derived fields never reach a
    # model.
    assert edit.to_wire()["function"] == {
        "name": "edit_file", "arguments": edit.arguments_json,
    }

    write = ToolCall(
        call_id="c2", name="write_file",
        arguments_json='{"path": "b.txt", "content": "x\\ny\\n"}',
    )
    assert (write.detail, write.additions, write.deletions) == ("+2 b.txt", 2, 0)

    # An MCP tool reads server · tool; a plain read names its window.
    mcp = ToolCall(
        call_id="c3", name="mcp__fs__read",
        arguments_json='{"path": "notes.md"}',
    )
    assert (display_name(mcp.name), mcp.detail) == ("fs · read", "notes.md")
    read = ToolCall(
        call_id="c4", name="read_file",
        arguments_json='{"path": "c.py", "start_line": 2, "end_line": 5}',
    )
    assert read.detail == "c.py [start_line=2, end_line=5]"


def test_a_finished_tool_call_event_carries_the_same_line() -> None:
    """The live arguments-done event carries the derived fields too, so a
    client's row is the host's number before the message is persisted."""
    from xarness.conversation import ToolCall
    from xarness.protocol import ToolCallArgumentsDone

    args = '{"path": "a.py", "edits": [{"old_string": "x", "new_string": "y"}]}'
    event = ToolCallArgumentsDone(call_id="c1", name="edit_file", arguments_json=args)
    call = ToolCall(call_id="c1", name="edit_file", arguments_json=args)
    for field in ("detail", "additions", "deletions"):
        assert getattr(event, field) == getattr(call, field)
    # It is an event: the derived fields ride the wire, the type still routes.
    payload = event.model_dump()
    assert payload["type"] == "tool_call_arguments_done"
    assert payload["detail"] == "+1 -1 a.py"
