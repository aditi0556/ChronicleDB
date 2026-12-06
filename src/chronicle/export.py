"""Write loader output to IR/<input name>_IR.jsonl.

Each line is one SessionLog (the common request-log format). Despite the folder name,
this is not yet the Trajectory IR, which the hierarchy reconstructor will build.
Bad records go to IR/<input name>_IR_malformed.jsonl.

Every request repeats its full context, so output can be far larger than the input.
"""

from collections.abc import Iterable
from itertools import islice
from pathlib import Path

from chronicle.schema import MalformedRecord, SessionLog


def export(
    items: Iterable[SessionLog | MalformedRecord],
    input_path: str | Path,
    out_dir: str | Path = "IR",
    limit: int | None = None,
    force: bool = False,
) -> tuple[Path, int, int]:
    """Return (output path, sessions written, malformed records).

    Existing output is not replaced unless force is True.
    """
    input_path, out_dir = Path(input_path), Path(out_dir)
    if not input_path.is_file():
        raise FileNotFoundError(f"input file not found: {input_path}")
    output = out_dir / f"{input_path.stem}_IR.jsonl"
    errors = out_dir / f"{input_path.stem}_IR_malformed.jsonl"
    if output.exists() and not force:
        raise FileExistsError(f"{output} already exists; use --force to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    errors.unlink(missing_ok=True)

    # Write to a temporary name so a failed run does not leave a partial output file.
    partial = output.with_name(output.name + ".partial")
    sessions = bad = 0
    with partial.open("w", encoding="utf-8") as handle:
        for item in islice(items, limit):
            if isinstance(item, MalformedRecord):
                bad += 1
                with errors.open("a", encoding="utf-8") as error_handle:
                    error_handle.write(item.model_dump_json() + "\n")
            else:
                sessions += 1
                handle.write(item.model_dump_json() + "\n")
    partial.replace(output)
    return output, sessions, bad
