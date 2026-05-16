#!/usr/bin/env python3
import argparse
import re
from pathlib import Path


def load_placements(path):
    placements = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        _, name, x, y, orient = parts[:5]
        placements[name] = (int(x), int(y), orient)
    return placements


def collect_statement(lines, start):
    stmt = lines[start].strip()
    idx = start
    while ";" not in stmt and idx + 1 < len(lines):
        idx += 1
        stmt += " " + lines[idx].strip()
    return stmt, idx


def rewrite_component(stmt, placements):
    m = re.match(r"(-\s+)(\S+)(\s+\S+)(.*);", stmt)
    if not m:
        return stmt
    name = m.group(2)
    if name not in placements:
        return stmt
    x, y, orient = placements[name]
    rest = m.group(4)
    if re.search(r"\+\s+(?:PLACED|FIXED)\s+\(", rest):
        rest = re.sub(r"\+\s+(?:PLACED|FIXED)\s+\(\s*-?\d+\s+-?\d+\s*\)\s+\S+", f"+ PLACED ( {x} {y} ) {orient}", rest)
    else:
        rest = rest + f" + PLACED ( {x} {y} ) {orient}"
    return f"- {name}{m.group(3)}{rest} ;"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-def", required=True)
    parser.add_argument("--placement", required=True)
    parser.add_argument("--output-def", required=True)
    args = parser.parse_args()

    placements = load_placements(args.placement)
    lines = Path(args.input_def).read_text(encoding="utf-8").splitlines()
    out = []
    i = 0
    in_components = False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("COMPONENTS "):
            in_components = True
            out.append(line)
            i += 1
            continue
        if in_components and stripped.startswith("END COMPONENTS"):
            in_components = False
            out.append(line)
            i += 1
            continue
        if in_components and stripped.startswith("- "):
            stmt, i = collect_statement(lines, i)
            out.append(rewrite_component(stmt, placements))
            i += 1
            continue
        out.append(line)
        i += 1
    Path(args.output_def).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
