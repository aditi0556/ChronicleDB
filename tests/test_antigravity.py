"""All steps here are synthetic, not real transcript content."""

import json

import pytest

from chronicle.loaders.antigravity import load_antigravity
from chronicle.schema import MalformedRecord


def step(index, kind, source="MODEL", **extra):
    return {"step_index": index, "type": kind, "source": source, "status": "DONE", **extra}


def call(path):
    return {"name": "read_file", "args": {"Path": json.dumps(path)}}


STEPS = [
    step(0, "USER_INPUT", "USER_EXPLICIT",
         content="<USER_REQUEST>\nexplain\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x"),
    step(1, "PLANNER_RESPONSE", model="m", input_tokens=10,
         tool_calls=[call("a.py"), call("b.py")]),
    step(2, "GENERIC", content="A"),
    step(3, "SYSTEM_MESSAGE", "SYSTEM", content="notice"),
    step(4, "GENERIC", content="B"),
    step(5, "PLANNER_RESPONSE", model="m", tool_calls=[call("c.py")]),
]


def load(tmp_path, steps, **kwargs):
    path = tmp_path / "log.jsonl"
    path.write_text("\n".join(s if isinstance(s, str) else json.dumps(s) for s in steps))
    return list(load_antigravity(path, **kwargs))


def test_session(tmp_path):
    [session] = load(tmp_path, STEPS)
    assert session.session_id == "log"
    first, second = session.requests
    assert first.model == "m"
    assert first.context[0].extra["user_request"] == "explain"
    assert first.context[0].content.endswith("<ADDITIONAL_METADATA>x")
    assert json.loads(first.response.tool_calls[0].arguments) == {"Path": "a.py"}
    assert first.telemetry == {"input_tokens": 10}
    results = [m.tool_call_ids for m in second.context if m.role == "tool"]
    assert results == [("1-0",), ("1-1",)]
    assert session.metadata["unmatched_tool_calls"] == ["5-0"]
    assert session.metadata["truncated"] is False


def test_session_id_from_brain_folder(tmp_path):
    folder = tmp_path / "brain" / "abc" / ".system_generated" / "logs"
    folder.mkdir(parents=True)
    [session] = load(folder, STEPS)
    assert session.session_id == "abc"


def test_trailing_result_and_truncation(tmp_path):
    result = step(2, "GENERIC", content="A", truncated_fields=["content"])
    [session] = load(tmp_path, [*STEPS[:2], result], session_id="s")
    assert session.requests[-1].response is None
    assert session.metadata["truncated"] is True
    assert session.metadata["unmatched_tool_calls"] == ["1-0", "1-1"]
    assert session.requests[-1].context[-1].tool_call_ids == ()


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("{oops", "invalid JSON line"),
        ({"type": "USER_INPUT"}, "step_index"),
        (STEPS[0], "duplicate step_index"),
        (step(9, "MYSTERY", "SYSTEM"), "unknown step type"),
        (step(9, "PLANNER_RESPONSE", tool_calls=[{"name": "x"}]), "args"),
    ],
)
def test_bad_line_rejects_session(tmp_path, bad, reason):
    [record] = load(tmp_path, [*STEPS, bad])
    assert isinstance(record, MalformedRecord)
    assert reason in record.reason
    assert record.location == "log.jsonl:7"


def test_result_without_call(tmp_path):
    [record] = load(tmp_path, [STEPS[0], step(1, "GENERIC")])
    assert "without a pending tool call" in record.reason


def test_empty_file(tmp_path):
    [record] = load(tmp_path, [])
    assert record.reason == "file has no steps"
