#!/usr/bin/env python3
import argparse
import re
import struct
from collections import OrderedDict
from pathlib import Path


HEADER = struct.Struct("<4sI9q6I")
ROW = struct.Struct("<iqqqqi8s")
CELL = struct.Struct("<i64s64sqqi8q")
NET = struct.Struct("<i64siifi")
PIN = struct.Struct("<iiiii64sqqqqii")
LAYER = struct.Struct("<i32siqqqq")
VIA = struct.Struct("<64sii")


def pack_name(text: str, size: int) -> bytes:
    encoded = text.encode("utf-8")[: size - 1]
    return encoded + b"\0" * (size - len(encoded))


def strip_comments(text: str) -> str:
    return re.sub(r"#.*", "", text)


def parse_lefs(paths):
    layers = OrderedDict()
    macros = {}
    vias = []
    site_sizes = {}
    lef_units = None

    for path in paths:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        current_layer = None
        current_macro = None
        current_pin = None
        current_port_layer = None
        current_via = None
        current_site = None

        for raw in lines:
            line = strip_comments(raw).strip()
            if not line:
                continue

            m = re.match(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)\s*;", line)
            if m:
                lef_units = int(m.group(1))
                continue

            m = re.match(r"SITE\s+(\S+)", line)
            if m and current_site is None:
                current_site = {"name": m.group(1), "size": (0.0, 0.0)}
                continue
            if current_site is not None:
                m = re.match(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", line)
                if m:
                    current_site["size"] = (float(m.group(1)), float(m.group(2)))
                    continue
                if line == f"END {current_site['name']}":
                    site_sizes[current_site["name"]] = current_site["size"]
                    current_site = None
                    continue

            m = re.match(r"LAYER\s+(\S+)", line)
            if m and current_via is None and current_macro is None:
                current_layer = {"name": m.group(1), "routing": False, "direction": None, "pitch": 0.0, "offset": 0.0, "width": 0.0, "spacing": 0.0}
                continue
            if current_layer is not None:
                if "TYPE ROUTING" in line:
                    current_layer["routing"] = True
                m = re.match(r"DIRECTION\s+(HORIZONTAL|VERTICAL)\s*;", line)
                if m:
                    current_layer["direction"] = m.group(1)
                m = re.match(r"PITCH\s+([0-9.]+)\s*;", line)
                if m:
                    current_layer["pitch"] = float(m.group(1))
                m = re.match(r"OFFSET\s+([0-9.]+)\s*;", line)
                if m:
                    current_layer["offset"] = float(m.group(1))
                m = re.match(r"WIDTH\s+([0-9.]+)\s*;", line)
                if m:
                    current_layer["width"] = float(m.group(1))
                m = re.match(r"SPACING\s+([0-9.]+)\s*;", line)
                if m:
                    current_layer["spacing"] = float(m.group(1))
                if line == f"END {current_layer['name']}":
                    if current_layer["routing"]:
                        layers[current_layer["name"]] = current_layer
                    current_layer = None
                continue

            m = re.match(r"MACRO\s+(\S+)", line)
            if m and current_macro is None:
                current_macro = {"name": m.group(1), "size": (0.0, 0.0), "pins": {}}
                continue
            if current_macro is not None:
                m = re.match(r"SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)\s*;", line)
                if m:
                    current_macro["size"] = (float(m.group(1)), float(m.group(2)))
                    continue
                m = re.match(r"PIN\s+(\S+)", line)
                if m and current_pin is None:
                    current_pin = {"name": m.group(1), "direction": "INOUT", "rects": []}
                    continue
                if current_pin is not None:
                    m = re.match(r"DIRECTION\s+(\S+)\s*;", line)
                    if m:
                        current_pin["direction"] = m.group(1)
                    m = re.match(r"LAYER\s+(\S+)\s*;", line)
                    if m:
                        current_port_layer = m.group(1)
                    m = re.match(r"RECT\s+([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s+([0-9.\-]+)\s*;", line)
                    if m and current_port_layer:
                        rect = tuple(float(m.group(i)) for i in range(1, 5))
                        current_pin["rects"].append((current_port_layer, rect))
                    if line == f"END {current_pin['name']}":
                        current_macro["pins"][current_pin["name"]] = current_pin
                        current_pin = None
                        current_port_layer = None
                    continue
                if line == f"END {current_macro['name']}":
                    macros[current_macro["name"]] = current_macro
                    current_macro = None
                continue

            m = re.match(r"VIA\s+(\S+)", line)
            if m and current_via is None:
                current_via = {"name": m.group(1), "layers": []}
                continue
            if current_via is not None:
                m = re.match(r"LAYER\s+(\S+)\s*;", line)
                if m:
                    current_via["layers"].append(m.group(1))
                if line == f"END {current_via['name']}":
                    routing_layers = [name for name in current_via["layers"] if name in layers]
                    if len(routing_layers) >= 2:
                        vias.append({"name": current_via["name"], "lower": routing_layers[0], "upper": routing_layers[-1]})
                    current_via = None

    return {
        "units": lef_units,
        "layers": layers,
        "macros": macros,
        "vias": vias,
        "site_sizes": site_sizes,
    }


def collect_statements(lines, start_index, end_marker):
    statements = []
    i = start_index
    while i < len(lines):
        stripped = strip_comments(lines[i]).strip()
        if stripped.startswith(end_marker):
            return statements, i
        if not stripped:
            i += 1
            continue
        text = stripped
        while ";" not in text and i + 1 < len(lines):
            i += 1
            text += " " + strip_comments(lines[i]).strip()
        statements.append(text)
        i += 1
    return statements, i


def parse_def(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    design = {
        "dbu": 1000,
        "die": (0, 0, 0, 0),
        "rows": [],
        "components": OrderedDict(),
        "pins": {},
        "nets": OrderedDict(),
    }

    i = 0
    while i < len(lines):
        line = strip_comments(lines[i]).strip()
        if not line:
            i += 1
            continue
        m = re.match(r"UNITS\s+DISTANCE\s+MICRONS\s+(\d+)\s*;", line)
        if m:
            design["dbu"] = int(m.group(1))
        m = re.match(r"DIEAREA\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s*;", line)
        if m:
            design["die"] = tuple(int(m.group(j)) for j in range(1, 5))
        m = re.match(r"ROW\s+\S+\s+\S+\s+(-?\d+)\s+(-?\d+)\s+(\S+)\s+DO\s+(\d+)\s+BY\s+\d+\s+STEP\s+(-?\d+)\s+(-?\d+)\s*;", line)
        if m:
            design["rows"].append({
                "x": int(m.group(1)),
                "y": int(m.group(2)),
                "orient": m.group(3),
                "count": int(m.group(4)),
                "step_x": int(m.group(5)),
                "step_y": int(m.group(6)),
            })
        if line.startswith("COMPONENTS "):
            statements, i = collect_statements(lines, i + 1, "END COMPONENTS")
            for stmt in statements:
                m = re.match(r"-\s+(\S+)\s+(\S+)(.*);", stmt)
                if not m:
                    continue
                name, master, rest = m.group(1), m.group(2), m.group(3)
                pm = re.search(r"\+\s+(PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)", rest)
                status = pm.group(1) if pm else "UNPLACED"
                x = int(pm.group(2)) if pm else 0
                y = int(pm.group(3)) if pm else 0
                orient = pm.group(4) if pm else "N"
                design["components"][name] = {"master": master, "status": status, "x": x, "y": y, "orient": orient}
        elif line.startswith("PINS "):
            statements, i = collect_statements(lines, i + 1, "END PINS")
            for stmt in statements:
                m = re.match(r"-\s+(\S+)(.*);", stmt)
                if not m:
                    continue
                name, rest = m.group(1), m.group(2)
                nm = re.search(r"\+\s+NET\s+(\S+)", rest)
                dm = re.search(r"\+\s+DIRECTION\s+(\S+)", rest)
                lm = re.search(r"\+\s+LAYER\s+(\S+)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)", rest)
                pm = re.search(r"\+\s+(?:PLACED|FIXED)\s+\(\s*(-?\d+)\s+(-?\d+)\s*\)\s+(\S+)", rest)
                design["pins"][name] = {
                    "net": nm.group(1) if nm else name,
                    "direction": dm.group(1) if dm else "INOUT",
                    "layer": lm.group(1) if lm else "",
                    "rect": tuple(int(lm.group(j)) for j in range(2, 6)) if lm else (0, 0, 0, 0),
                    "x": int(pm.group(1)) if pm else 0,
                    "y": int(pm.group(2)) if pm else 0,
                    "orient": pm.group(3) if pm else "N",
                }
        elif line.startswith("NETS "):
            statements, i = collect_statements(lines, i + 1, "END NETS")
            for stmt in statements:
                m = re.match(r"-\s+(\S+)(.*);", stmt)
                if not m:
                    continue
                name, rest = m.group(1), m.group(2)
                conn_text = rest.split(" + ", 1)[0]
                conns = re.findall(r"\(\s*([^\s()]+)\s+([^\s()]+)\s*\)", conn_text)
                design["nets"][name] = conns
        i += 1

    if design["rows"]:
        row_y = [row["y"] for row in design["rows"]]
        row_x = [row["x"] for row in design["rows"]]
        site_w = design["rows"][0]["step_x"]
        core = (min(row_x), min(row_y), max(row["x"] + row["count"] * site_w for row in design["rows"]), max(row_y) + abs(design["rows"][0]["step_y"] or 0))
    else:
        core = design["die"]
    design["core"] = core
    return design


def macro_pin_center(macro, pin_name, dbu, default_layer):
    pin = macro.get("pins", {}).get(pin_name)
    if not pin or not pin["rects"]:
        size_x, size_y = macro["size"]
        return int(size_x * dbu / 2), int(size_y * dbu / 2), default_layer, "INOUT"
    sx = sy = 0.0
    for _, rect in pin["rects"]:
        sx += (rect[0] + rect[2]) * 0.5
        sy += (rect[1] + rect[3]) * 0.5
    sx /= len(pin["rects"])
    sy /= len(pin["rects"])
    layer = pin["rects"][0][0]
    return int(round(sx * dbu)), int(round(sy * dbu)), layer, pin["direction"]


def export_orax(def_data, lef_data, out_path):
    dbu = def_data["dbu"]
    ordered_layers = list(lef_data["layers"].values())
    layer_index = {layer["name"]: idx for idx, layer in enumerate(ordered_layers)}
    rows = []
    for idx, row in enumerate(def_data["rows"]):
        site_h = abs(row["step_y"]) if row["step_y"] else (abs(def_data["rows"][1]["y"] - row["y"]) if len(def_data["rows"]) > 1 else dbu)
        rows.append({
            "id": idx,
            "x": row["x"],
            "y": row["y"],
            "site_w": abs(row["step_x"]) or dbu,
            "site_h": site_h or dbu,
            "count": row["count"],
            "orient": row["orient"],
        })

    cells = []
    component_id = {}
    for idx, (name, comp) in enumerate(def_data["components"].items()):
        macro = lef_data["macros"].get(comp["master"], {"size": (1.0, 1.0), "pins": {}})
        width = int(round(macro["size"][0] * dbu))
        height = int(round(macro["size"][1] * dbu))
        component_id[name] = idx
        cells.append({
            "id": idx,
            "name": name,
            "master": comp["master"],
            "width": width,
            "height": height,
            "fixed": 1 if comp["status"] == "FIXED" else 0,
            "init_x": comp["x"],
            "init_y": comp["y"],
            "placed_x": comp["x"],
            "placed_y": comp["y"],
            "region": def_data["core"],
        })

    nets = []
    pins = []
    pin_id = 0
    for net_id, (net_name, conns) in enumerate(def_data["nets"].items()):
        pin_start = len(pins)
        for owner, pin_name in conns:
            if owner == "PIN":
                port = def_data["pins"].get(pin_name, {"direction": "INOUT", "x": 0, "y": 0, "layer": "", "rect": (0, 0, 0, 0)})
                rect = port["rect"]
                pins.append({
                    "id": pin_id,
                    "net_id": net_id,
                    "cell_id": -1,
                    "is_port": 1,
                    "is_driver": 1 if port["direction"] == "INPUT" else 0,
                    "name": pin_name,
                    "offset_x": 0,
                    "offset_y": 0,
                    "abs_x": port["x"] + (rect[0] + rect[2]) // 2,
                    "abs_y": port["y"] + (rect[1] + rect[3]) // 2,
                    "layer_idx": layer_index.get(port["layer"], 0),
                })
            else:
                comp = def_data["components"][owner]
                macro = lef_data["macros"].get(comp["master"], {"size": (1.0, 1.0), "pins": {}})
                ox, oy, layer_name, direction = macro_pin_center(macro, pin_name, dbu, ordered_layers[0]["name"] if ordered_layers else "")
                pins.append({
                    "id": pin_id,
                    "net_id": net_id,
                    "cell_id": component_id[owner],
                    "is_port": 0,
                    "is_driver": 1 if direction == "OUTPUT" else 0,
                    "name": f"{owner}/{pin_name}",
                    "offset_x": ox,
                    "offset_y": oy,
                    "abs_x": 0,
                    "abs_y": 0,
                    "layer_idx": layer_index.get(layer_name, 0),
                })
            pin_id += 1
        nets.append({"id": net_id, "name": net_name, "pin_start": pin_start, "pin_count": len(pins) - pin_start, "weight": 1.0})

    vias = []
    for via in lef_data["vias"]:
        if via["lower"] in layer_index and via["upper"] in layer_index:
            vias.append({"name": via["name"], "lower": layer_index[via["lower"]], "upper": layer_index[via["upper"]]})

    with open(out_path, "wb") as f:
        f.write(
            HEADER.pack(
                b"ORAX",
                1,
                dbu,
                *def_data["die"],
                *def_data["core"],
                len(rows),
                len(cells),
                len(nets),
                len(pins),
                len(ordered_layers),
                len(vias),
            )
        )
        for row in rows:
            f.write(ROW.pack(row["id"], row["x"], row["y"], row["site_w"], row["site_h"], row["count"], pack_name(row["orient"], 8)))
        for cell in cells:
            f.write(
                CELL.pack(
                    cell["id"],
                    pack_name(cell["name"], 64),
                    pack_name(cell["master"], 64),
                    cell["width"],
                    cell["height"],
                    cell["fixed"],
                    cell["init_x"],
                    cell["init_y"],
                    cell["placed_x"],
                    cell["placed_y"],
                    *cell["region"],
                )
            )
        for net in nets:
            f.write(NET.pack(net["id"], pack_name(net["name"], 64), net["pin_start"], net["pin_count"], net["weight"], 0))
        for pin in pins:
            f.write(
                PIN.pack(
                    pin["id"],
                    pin["net_id"],
                    pin["cell_id"],
                    pin["is_port"],
                    pin["is_driver"],
                    pack_name(pin["name"], 64),
                    pin["offset_x"],
                    pin["offset_y"],
                    pin["abs_x"],
                    pin["abs_y"],
                    pin["layer_idx"],
                    0,
                )
            )
        for idx, layer in enumerate(ordered_layers):
            preferred = 0 if layer["direction"] == "HORIZONTAL" else 1
            f.write(
                LAYER.pack(
                    idx,
                    pack_name(layer["name"], 32),
                    preferred,
                    int(round(layer["pitch"] * dbu)),
                    int(round(layer["offset"] * dbu)),
                    int(round(layer["width"] * dbu)),
                    int(round(layer["spacing"] * dbu)),
                )
            )
        for via in vias:
            f.write(VIA.pack(pack_name(via["name"], 64), via["lower"], via["upper"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--def", dest="def_file", required=True)
    parser.add_argument("--lef", dest="lef_files", action="append", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    lef_data = parse_lefs(args.lef_files)
    def_data = parse_def(args.def_file)
    export_orax(def_data, lef_data, args.out)


if __name__ == "__main__":
    main()
