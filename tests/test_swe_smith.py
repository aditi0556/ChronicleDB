import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fixtures.swe_smith_sample import MESSAGES, ROW

from chronicle.loaders.swe_smith import load_swe_smith
from chronicle.schema import MalformedRecord, SessionLog


def row(messages=MESSAGES, **overrides):
    return {**ROW, "messages": json.dumps(messages), **overrides}


def load(tmp_path, *lines):
    path = tmp_path / "in.jsonl"
    path.write_text("\n".join(x if isinstance(x, str) else json.dumps(x) for x in lines))
    return list(load_swe_smith(path))


def test_one_request_per_assistant_message(tmp_path):
    [session] = load(tmp_path, row())
    assert [len(r.context) for r in session.requests] == [2, 4]
    assert [r.request_index for r in session.requests] == [0, 1]
    first = session.requests[0].response
    assert first.tool_calls[0].name == "bash"
    assert first.extra["action"] == "ls"
    assert session.requests[1].context[3].tool_call_ids == ("call_1",)
    assert session.requests[1].context[1].content == "Fix the bug."
    assert session.metadata["resolved"] is True


def test_trailing_messages_are_kept(tmp_path):
    [session] = load(tmp_path, row(MESSAGES[:4]))
    assert session.requests[-1].response is None
    assert len(session.requests[-1].context) == 4


def test_demonstration_turns_are_not_requests(tmp_path):
    demo = {"role": "assistant", "content": "example", "is_demo": True}
    [session] = load(tmp_path, row([demo, *MESSAGES]))
    assert len(session.requests) == 2
    assert session.requests[0].context[0].content == "example"


def test_list_messages_and_multiple_blocks(tmp_path):
    blocks = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    [session] = load(tmp_path, {**ROW, "messages": [{"role": "user", "content": blocks}]})
    message = session.requests[0].context[0]
    assert message.content == "ab"
    assert message.extra["content_blocks"] == blocks


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("{not json", "invalid JSON line"),
        ("[1, 2]", "not a JSON object"),
        (row(traj_id=""), "traj_id"),
        ({**ROW, "messages": "[broken"}, "Expecting"),
        (row([]), "non-empty"),
        (row([{"role": "robot", "content": "x"}]), "message 0: role"),
        (row([{"role": "user", "content": 5}]), "unsupported content"),
        (row([{"role": "assistant", "tool_calls": [{"id": "1"}]}]), "function object"),
        (row([{"role": "assistant", "tool_calls": 5}]), "must be a list"),
        (row(model=7), "model"),
    ],
)
def test_malformed_rows_are_reported_and_loading_continues(tmp_path, bad, reason):
    first, second = load(tmp_path, bad, row(traj_id="good"))
    assert isinstance(first, MalformedRecord)
    assert reason in first.reason
    assert first.location == "in.jsonl:1"
    assert isinstance(second, SessionLog)


def test_duplicate_traj_id(tmp_path):
    _, duplicate = load(tmp_path, row(), row())
    assert duplicate.reason == "duplicate traj_id"


def test_parquet(tmp_path):
    path = tmp_path / "in.parquet"
    pq.write_table(pa.Table.from_pylist([row()]), path)
    [session] = load_swe_smith(path)
    assert len(session.requests) == 2


def test_unsupported_file_type(tmp_path):
    with pytest.raises(ValueError, match="unsupported file type"):
        list(load_swe_smith(tmp_path / "in.csv"))
