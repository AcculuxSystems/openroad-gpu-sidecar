#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

GPU_ARCH="${GPU_ARCH:-sm_90a}"
JOBS="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"

case "${1:-build}" in
  clean)
    make clean GPU_ARCH="$GPU_ARCH"
    ;;
  build)
    make -j"$JOBS" GPU_ARCH="$GPU_ARCH"
    ;;
  place)
    make -j"$JOBS" GPU_ARCH="$GPU_ARCH"
    ./gpu_openroad_accel place "${2:?design.orax}" "${3:?placement.out}"
    ;;
  global_route)
    make -j"$JOBS" GPU_ARCH="$GPU_ARCH"
    ./gpu_openroad_accel global_route "${2:?design.orax}" "${3:?placement.out}" "${4:?route.guide}"
    ;;
  detailed_route)
    make -j"$JOBS" GPU_ARCH="$GPU_ARCH"
    ./gpu_openroad_accel detailed_route "${2:?design.orax}" "${3:?placement.out}" "${4:?route.guide}" "${5:?detailed_route_segments.txt}"
    ;;
  test)
    python3 test/test_adapters.py
    ;;
  *)
    echo "Usage: $0 [build|clean|place|global_route|detailed_route|test]"
    exit 1
    ;;
esac
