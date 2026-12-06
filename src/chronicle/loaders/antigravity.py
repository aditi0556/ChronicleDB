"""Loader for Antigravity CLI transcripts (transcript_full.jsonl).

One file is one session and each line is one step. The format is inferred from sample
logs of a single session, not from a published specification.

- USER_INPUT -> user, SYSTEM_MESSAGE -> system, PLANNER_RESPONSE -> assistant.
- Any other step with source MODEL is treated as a tool result (GENERIC in the samples).
- Tool calls carry no IDs, so this loader makes them up ("<step_index>-<n>"). Results
  are paired with calls by order, only when a reply has as many results as calls.
- The logs seen so far have no system prompt or tool definitions, so a request's context
  is what the transcript records, not exactly what the model received.

Prefer transcript_full.jsonl: transcript.jsonl truncates long fields.

Usage: python -m chronicle.loaders.antigravity FILE [--session-id ID]
"""

import argparse
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from chronicle.loaders.common import error_reason, split_requests
from chronicle.schema import MalformedRecord, Message, SessionLog, ToolCall

SOURCE = "antigravity"
USER_REQUEST = re.compile(r"<USER_REQUEST>\n?(.*?)\n?</USER_REQUEST>", re.DOTALL)
# Step keys copied into Message.extra when present.
EXTRA_KEYS = (
    "step_index", "type", "status", "created_at", "model", "thinking",
    "input_tokens", "cache_read_tokens", "output_tokens", "truncated_fields",
)


def load_antigravity(
    path: str | Path, session_id: str | None = None
) -> Iterator[SessionLog | MalformedRecord]:
    """Yield the file's SessionLog, or one MalformedRecord per bad line.

    A file with any bad line yields no session, because a partial context would be a
    wrong context.
    """
    path = Path(path)
    session_id = session_id or _session_id_from_path(path)
    bad: list[MalformedRecord] = []

    def report(number: int, reason: str) -> None:
        bad.append(
            MalformedRecord(
                source=SOURCE,
                location=f"{path.name}:{number}",
                session_id=session_id,
                reason=reason,
            )
        )

    steps: list[tuple[int, dict]] = []  # (line number, step)
    seen: set[int] = set()
    with path.open("rb") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                step = json.loads(line.decode("utf-8"))
            except ValueError as exc:
                report(number, f"invalid JSON line: {exc}")
                continue
            index = step.get("step_index") if isinstance(step, dict) else None
            if type(index) is not int:
                report(number, "not a step object with an integer step_index")
            elif index in seen:
                report(number, "duplicate step_index")
            else:
                seen.add(index)
                steps.append((number, step))
    steps.sort(key=lambda item: item[1]["step_index"])

    messages: list[Message] = []
    calls: list[str] = []  # call IDs of the latest assistant message
    results: list[int] = []  # positions in `messages` of the results that followed
    unanswered: list[str] = []

    def pair() -> None:
        if len(results) == len(calls):
            for position, call_id in zip(results, calls, strict=True):
                messages[position] = messages[position].model_copy(
                    update={"tool_call_ids": (call_id,)}
                )
        elif len(results) < len(calls):
            # With some results missing, order alone cannot say which calls they are.
            unanswered.extend(calls)

    for number, step in steps:
        try:
            message = _parse_step(step)
            if message.role == "tool":
                if len(results) >= len(calls):
                    raise ValueError("tool result without a pending tool call")
                results.append(len(messages))
            elif message.role in ("assistant", "user"):
                pair()
                calls = [call.id for call in message.tool_calls]
                results = []
            messages.append(message)
        except ValueError as exc:
            report(number, error_reason(exc))
    pair()

    if not steps and not bad:
        report(0, "file has no steps")
    if bad:
        yield from sorted(bad, key=lambda r: int(r.location.rsplit(":", 1)[1]))
        return

    yield SessionLog(
        source=SOURCE,
        session_id=session_id,
        requests=split_requests(SOURCE, session_id, messages),
        metadata={
            "transcript_file": path.name,
            "truncated": any("truncated_fields" in m.extra for m in messages),
            "unmatched_tool_calls": unanswered,
        },
    )


def _session_id_from_path(path: Path) -> str:
    """Use <id> from .../brain/<id>/.system_generated/logs/<file>, else the file name."""
    parts = path.resolve().parts
    if len(parts) >= 4 and parts[-3] == ".system_generated" and parts[-2] == "logs":
        return parts[-4]
    return path.stem


def _parse_step(step: dict) -> Message:
    kind, source = step.get("type"), step.get("source")
    if kind == "USER_INPUT":
        role = "user"
    elif kind == "SYSTEM_MESSAGE":
        role = "system"
    elif kind == "PLANNER_RESPONSE":
        role = "assistant"
    elif source == "MODEL" and isinstance(kind, str):
        role = "tool"
    else:
        raise ValueError("unknown step type")

    content = step.get("content")
    if content is not None and not isinstance(content, str):
        raise ValueError("content must be a string")
    content = content or ""
    extra = {k: step[k] for k in EXTRA_KEYS if step.get(k) is not None}

    if role == "user":
        match = USER_REQUEST.search(content)
        if match:
            extra["user_request"] = match.group(1)

    calls = step.get("tool_calls") or []
    if not isinstance(calls, list) or (calls and role != "assistant"):
        raise ValueError("tool_calls must be a list on a PLANNER_RESPONSE")
    tool_calls = []
    for n, call in enumerate(calls):
        if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
            raise ValueError("tool call without an args object")
        args = {k: _decode(v) for k, v in call["args"].items()}
        tool_calls.append(
            ToolCall(
                id=f"{step['step_index']}-{n}",
                name=call.get("name"),
                arguments=json.dumps(args),
            )
        )
    if calls:
        extra["raw_tool_args"] = [call["args"] for call in calls]
        extra["tool_call_ids_inferred"] = True

    return Message(role=role, content=content, tool_calls=tuple(tool_calls), extra=extra)


def _decode(value: Any) -> Any:
    """Argument values are usually JSON encoded a second time; keep others unchanged."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Load an Antigravity transcript.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--session-id", help="override the ID taken from the path")
    args = parser.parse_args(argv)

    sessions = requests = bad = 0
    for item in load_antigravity(args.path, args.session_id):
        if isinstance(item, MalformedRecord):
            bad += 1
            print(f"MALFORMED {item.location}: {item.reason}")
        else:
            sessions += 1
            requests += len(item.requests)
            print(f"session_id={item.session_id} {item.metadata}")
    print(f"sessions={sessions} requests={requests} malformed={bad}")


if __name__ == "__main__":
    main()
