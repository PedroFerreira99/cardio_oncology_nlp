from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Find exact start/end offsets for a PHI expression in one report.")
    p.add_argument("--input", required=True, help="Report .txt file")
    p.add_argument("--text", required=True, help="Exact expression to find")
    args = p.parse_args()

    path = Path(args.input)
    source = path.read_text(encoding="utf-8")
    target = args.text

    start = 0
    matches = []
    while True:
        idx = source.find(target, start)
        if idx < 0:
            break
        matches.append((idx, idx + len(target)))
        start = idx + 1

    if not matches:
        raise SystemExit(f"Expression not found: {target!r}")

    print(f"report_id={path.stem}")
    for s, e in matches:
        print(f"{path.stem},{s},{e},LABEL,{source[s:e]}")


if __name__ == "__main__":
    main()
