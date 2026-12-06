"""Convert an Antigravity transcript to IR/<name>_IR.jsonl.

Usage (from the project folder):
    python tests/script-antigravity.py FILE [--session-id ID] [--force]
"""

import argparse

from chronicle.export import export
from chronicle.loaders.antigravity import load_antigravity

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path", help="transcript_full.jsonl input file")
parser.add_argument("--session-id", help="override the ID taken from the path")
parser.add_argument("--force", action="store_true", help="replace existing output")
args = parser.parse_args()

try:
    output, sessions, bad = export(
        load_antigravity(args.path, args.session_id), args.path, force=args.force
    )
except (OSError, ValueError) as exc:
    parser.error(str(exc))
print(f"wrote {output}: sessions={sessions} malformed={bad}")
