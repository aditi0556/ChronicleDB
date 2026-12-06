"""Common request-log schema that every loader normalizes to (proposal section 3.1).

One RequestRecord is one model request: the full context the model saw and what it
answered. This is deliberately not the Trajectory IR; turns, steps, forks and lineage
are derived later by the hierarchy reconstructor.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = None
    name: str
    arguments: str  # raw string as logged, so nothing is lost by re-serializing


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_ids: tuple[str, ...] = ()
    extra: dict[str, Any] = Field(default_factory=dict)  # source-specific keys, kept verbatim


class RequestRecord(BaseModel):
    source: str
    session_id: str
    request_index: int  # 0-based order within the session
    context: list[Message]
    response: Message | None  # None: the log ends before the model's answer
    model: str | None = None
    timestamp: str | None = None  # as logged
    telemetry: dict[str, int] = Field(default_factory=dict)  # only what the source reports


class SessionLog(BaseModel):
    """All requests of one source session, plus session-level facts."""

    source: str
    session_id: str
    requests: list[RequestRecord]
    metadata: dict[str, Any] = Field(default_factory=dict)


class MalformedRecord(BaseModel):
    source: str
    location: str  # "<file>:<line or row number>"
    session_id: str | None = None
    reason: str
