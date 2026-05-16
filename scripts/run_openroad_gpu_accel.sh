#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DEF_IN="${OR_GPU_INPUT_DEF:?set OR_GPU_INPUT_DEF}"
OUT_DIR="${OR_GPU_OUT_DIR:-$ROOT_DIR/work}"
PLACED_DEF="${OR_GPU_PLACED_DEF:-$OUT_DIR/gpu_placed.def}"
ROUTED_DEF="${OR_GPU_ROUTED_DEF:-$OUT_DIR/gpu_routed.def}"
ORAX="${OR_GPU_ORAX:-$OUT_DIR/design.orax}"
PLACEMENT_OUT="${OR_GPU_PLACEMENT_OUT:-$OUT_DIR/placement.out}"
GUIDE_OUT="${OR_GPU_GUIDE_OUT:-$OUT_DIR/route.guide}"
SEGMENTS_OUT="${OR_GPU_SEGMENTS_OUT:-$OUT_DIR/detailed_route_segments.txt}"

mkdir -p "$OUT_DIR"

LEF_ARGS=()
for lef in ${OR_GPU_LEFS:?set OR_GPU_LEFS as a space-separated LEF list}; do
  LEF_ARGS+=(--lef "$lef")
done

python3 "$SCRIPT_DIR/def_to_openroad_gpu.py" --def "$DEF_IN" "${LEF_ARGS[@]}" --out "$ORAX"
"$ROOT_DIR/build.sh" place "$ORAX" "$PLACEMENT_OUT"
python3 "$SCRIPT_DIR/openroad_gpu_to_def.py" --input-def "$DEF_IN" --placement "$PLACEMENT_OUT" --output-def "$PLACED_DEF"
"$ROOT_DIR/build.sh" global_route "$ORAX" "$PLACEMENT_OUT" "$GUIDE_OUT"
"$ROOT_DIR/build.sh" detailed_route "$ORAX" "$PLACEMENT_OUT" "$GUIDE_OUT" "$SEGMENTS_OUT"
python3 "$SCRIPT_DIR/route_segments_to_def.py" --input-def "$PLACED_DEF" --segments "$SEGMENTS_OUT" --output-def "$ROUTED_DEF"

echo "OpenROAD GPU acceleration artifacts written under $OUT_DIR"
