"""Loader for SWE-bench/SWE-smith-trajectories (Parquet or JSONL).

Each source row is one session with the columns messages, instance_id, resolved, model,
traj_id and patch. `messages` is a JSON string in the published files and a list in the
output of SWE-smith's collect_trajs.py; both are accepted.

Each assistant message becomes one request whose context is every message before it.
Messages after the last assistant message become a final request with response=None,
so no logged message is dropped. The dataset has no per-request telemetry, so none is
produced.

Usage: python -m chronicle.loaders.swe_smith FILE [--limit N]
"""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from chronicle.loaders.common import error_reason, split_requests
from chronicle.schema import (
    MalformedRecord,
    Message,
    SessionLog,
    ToolCall,
)

SOURCE = "swe-smith"
# `patch` values can be hundreds of MB, so read Parquet in small batches.
BATCH_SIZE = 16


def load_swe_smith(path: str | Path) -> Iterator[SessionLog | MalformedRecord]:
    """Stream one SessionLog per good row and one MalformedRecord per bad row.

    A row with any invalid message is rejected whole, because a partial context would
    be a wrong context. Repeated traj_id values within a file are reported as malformed.
    """
    path = Path(path)
    seen: set[str] = set()
    for number, row, error in _read_rows(path):
        location = f"{path.name}:{number}"
        session_id = None
        try:
            if error:
                raise ValueError(error)
            if not isinstance(row, dict):
                raise ValueError("row is not a JSON object")
            session_id = row.get("traj_id")
            if not isinstance(session_id, str) or not session_id:
                session_id = None
                raise ValueError("missing or empty traj_id")
            if session_id in seen:
                raise ValueError("duplicate traj_id")
            session = _parse_session(session_id, row)
        except ValueError as exc:  # includes JSONDecodeError and pydantic ValidationError
            yield MalformedRecord(
                source=SOURCE, location=location, session_id=session_id, reason=error_reason(exc)
            )
            continue
        seen.add(session_id)
        yield session


def _read_rows(path: Path) -> Iterator[tuple[int, Any, str | None]]:
    """Yield (1-based line or row number, row, read error)."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        number = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_SIZE):
            for row in batch.to_pylist():
                number += 1
                yield number, row, None
    elif suffix == ".jsonl":
        with path.open("rb") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line.decode("utf-8"))
                except ValueError as exc:
                    yield number, None, f"invalid JSON line: {exc}"
                else:
                    yield number, row, None
    else:
        raise ValueError(f"unsupported file type {suffix!r}; expected .parquet or .jsonl")


def _parse_session(session_id: str, row: dict) -> SessionLog:
    raw = row.get("messages")
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list) or not raw:
        raise ValueError("messages must be a non-empty list")

    messages = [_parse_message(i, item) for i, item in enumerate(raw)]
    model = row.get("model")

    requests = [
        r.model_copy(update={"model": model}) for r in split_requests(SOURCE, session_id, messages)
    ]
    if model is not None and not isinstance(model, str):
        raise ValueError("model must be a string")

    return SessionLog(
        source=SOURCE,
        session_id=session_id,
        requests=requests,
        metadata={k: row.get(k) for k in ("instance_id", "resolved", "model", "patch")},
    )


def _parse_message(index: int, item: Any) -> Message:
    try:
        if not isinstance(item, dict):
            raise ValueError("not an object")
        calls = item.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list")
        extra = {
            k: v
            for k, v in item.items()
            if k not in ("role", "content", "tool_calls", "tool_call_ids") and v is not None
        }
        return Message(
            role=item.get("role"),
            content=_parse_content(item.get("content"), extra),
            tool_calls=tuple(_parse_tool_call(c) for c in calls),
            tool_call_ids=item.get("tool_call_ids") or (),
            extra=extra,
        )
    except ValueError as exc:
        raise ValueError(f"message {index}: {error_reason(exc)}") from exc


def _parse_content(content: Any, extra: dict) -> str:
    """Content is a string, null, or a list of {"type": "text", "text": ...} blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        for b in content
    ):
        if len(content) != 1 or set(content[0]) != {"type", "text"}:
            extra["content_blocks"] = content  # keep boundaries and block-level keys
        return "".join(b["text"] for b in content)
    raise ValueError("unsupported content")


def _parse_tool_call(call: Any) -> ToolCall:
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        raise ValueError("tool call without a function object")
    return ToolCall(
        id=call.get("id"), name=function.get("name"), arguments=function.get("arguments")
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load a SWE-smith file and print a summary.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, help="stop after N rows")
    args = parser.parse_args(argv)

    sessions = requests = bad = 0
    for count, item in enumerate(load_swe_smith(args.path), start=1):
        if isinstance(item, MalformedRecord):
            bad += 1
            print(f"MALFORMED {item.location} {item.session_id or '-'}: {item.reason}")
        else:
            sessions += 1
            requests += len(item.requests)
        if args.limit and count >= args.limit:
            break
    print(f"sessions={sessions} requests={requests} malformed={bad}")


if __name__ == "__main__":
    main()
