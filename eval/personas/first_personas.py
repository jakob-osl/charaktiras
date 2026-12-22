#!/usr/bin/env python3
"""Copy the first N nonblank JSONL records without loading the whole file.

Usage:
    python3 eval/personas/first_personas.py personas.jsonl
    python3 eval/personas/first_personas.py personas.jsonl --output first_50.jsonl
"""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source JSONL file")
    parser.add_argument("--output", type=Path, help="Destination (must not exist)")
    parser.add_argument("--count", type=int, default=50, help="Records to copy (default: 50)")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be at least 1")

    output = args.output or args.input.with_name(
        f"{args.input.stem}_first_{args.count}.jsonl"
    )
    copied = 0
    try:
        with args.input.open("rb") as source, output.open("xb") as destination:
            for line in source:
                if not line.strip():
                    continue
                destination.write(line if line.endswith(b"\n") else line + b"\n")
                copied += 1
                if copied == args.count:
                    break
    except OSError as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"Copied {copied} records to {output}")


if __name__ == "__main__":
    main()
