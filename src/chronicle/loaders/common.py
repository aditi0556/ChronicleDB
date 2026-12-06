"""Logic shared by the loaders, so every source builds requests the same way."""

from pydantic import ValidationError

from chronicle.schema import Message, RequestRecord

TELEMETRY_KEYS = ("input_tokens", "cache_read_tokens", "output_tokens")


def split_requests(source: str, session_id: str, messages: list[Message]) -> list[RequestRecord]:
    """One request per assistant message, with every earlier message as context.

    Messages after the last assistant message become a final request with response=None.
    Demonstration turns are prompt text, not requests. Model, timestamp and token counts
    are taken from the response's extra when the source logs them.
    """
    requests: list[RequestRecord] = []

    def add(end: int, response: Message | None) -> None:
        extra = response.extra if response else {}
        requests.append(
            RequestRecord(
                source=source,
                session_id=session_id,
                request_index=len(requests),
                context=messages[:end],
                response=response,
                model=extra.get("model"),
                timestamp=extra.get("created_at"),
                telemetry={k: extra[k] for k in TELEMETRY_KEYS if k in extra},
            )
        )

    answered = 0  # number of messages covered by requests so far
    for i, message in enumerate(messages):
        if message.role == "assistant" and not message.extra.get("is_demo"):
            add(i, message)
            answered = i + 1
    if answered < len(messages):
        add(len(messages), None)
    return requests


def error_reason(exc: ValueError) -> str:
    """Short reason that does not echo (possibly huge) input values."""
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors(include_input=False)
        )
    return str(exc)
