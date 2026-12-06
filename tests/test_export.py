import pytest

from chronicle.export import export
from chronicle.schema import MalformedRecord, SessionLog

SESSION = SessionLog(source="s", session_id="a", requests=[])
BAD = MalformedRecord(source="s", location="in:2", reason="broken")


def test_export(tmp_path):
    source = tmp_path / "in.jsonl"
    source.touch()
    output, sessions, bad = export([SESSION, BAD], source, tmp_path / "IR")
    assert output == tmp_path / "IR" / "in_IR.jsonl"
    assert (sessions, bad) == (1, 1)
    assert SessionLog.model_validate_json(output.read_text()) == SESSION
    errors = tmp_path / "IR" / "in_IR_malformed.jsonl"
    assert MalformedRecord.model_validate_json(errors.read_text()) == BAD

    with pytest.raises(FileExistsError):
        export([SESSION], source, tmp_path / "IR")
    export([SESSION], source, tmp_path / "IR", force=True)
    assert not errors.exists()


def test_missing_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        export([], tmp_path / "none.jsonl", tmp_path / "IR")
    assert not (tmp_path / "IR").exists()
