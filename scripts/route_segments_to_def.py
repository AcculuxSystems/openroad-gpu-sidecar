#!/usr/bin/env python3
import argparse
import re
from collections import OrderedDict
from pathlib import Path


def load_segments(path):
    nets = OrderedDict()
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("net "):
            current = text.split(maxsplit=1)[1]
            nets[current] = []
        elif text == "endnet":
            current = None
        elif current is not None:
            nets[current].append(text.split())
    return nets


def collect_statement(lines, start):
    stmt = lines[start].strip()
    idx = start
    while ";" not in stmt and idx + 1 < len(lines):
        idx += 1
        stmt += " " + lines[idx].strip()
    return stmt, idx


def rewrite_net(stmt, routes):
    m = re.match(r"-\s+(\S+)(.*);", stmt)
    if not m:
        return stmt
    net_name = m.group(1)
    if net_name not in routes:
        return stmt
    rest = re.sub(r"\+\s+ROUTED.*", "", m.group(2))
    rest = re.sub(r"\+\s+NEW.*", "", rest)
    pieces = [f"- {net_name}{rest}"]
    first_wire = True
    for item in routes[net_name]:
        if item[0] == "wire" and len(item) >= 6:
            keyword = "+ ROUTED" if first_wire else "  NEW"
            first_wire = False
            _, layer, x1, y1, x2, y2 = item[:6]
            pieces.append(f"{keyword} {layer} ( {x1} {y1} ) ( {x2} {y2} )")
        elif item[0] == "via" and len(item) >= 6:
            _, via_name, x, y, lower, upper = item[:6]
            pieces.append(f"  NEW {lower} ( {x} {y} ) {via_name}")
            pieces.append(f"  NEW {upper} ( {x} {y} )")
    pieces[-1] = pieces[-1] + " ;"
    return "\n".join(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-def", required=True)
    parser.add_argument("--segments", required=True)
    parser.add_argument("--output-def", required=True)
    args = parser.parse_args()

    routes = load_segments(args.segments)
    lines = Path(args.input_def).read_text(encoding="utf-8").splitlines()
    out = []
    i = 0
    in_nets = False
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("NETS "):
            in_nets = True
            out.append(line)
            i += 1
            continue
        if in_nets and stripped.startswith("END NETS"):
            in_nets = False
            out.append(line)
            i += 1
            continue
        if in_nets and stripped.startswith("- "):
            stmt, i = collect_statement(lines, i)
            out.append(rewrite_net(stmt, routes))
            i += 1
            continue
        out.append(line)
        i += 1
    Path(args.output_def).write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
