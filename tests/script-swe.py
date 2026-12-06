"""Convert a SWE-smith file to IR/<name>_IR.jsonl.

Usage (from the project folder): python tests/script-swe.py FILE [--limit N] [--force]
"""

import argparse

from chronicle.export import export
from chronicle.loaders.swe_smith import load_swe_smith

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("path", help=".parquet or .jsonl input file")
parser.add_argument("--limit", type=int, help="stop after N rows")
parser.add_argument("--force", action="store_true", help="replace existing output")
args = parser.parse_args()

try:
    output, sessions, bad = export(
        load_swe_smith(args.path), args.path, limit=args.limit, force=args.force
    )
except (OSError, ValueError) as exc:
    parser.error(str(exc))
print(f"wrote {output}: sessions={sessions} malformed={bad}")
