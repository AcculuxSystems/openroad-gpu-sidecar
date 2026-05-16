# OpenROAD GPU Sidecar

CUDA sidecar for OpenROAD-style placement, global routing, and detailed routing.

This is an experimental Acculux Systems sidecar. It is not affiliated with,
endorsed by, or merged into the OpenROAD project.

## Performance

Measured on the HC-1 proxy design on a RunPod `NVIDIA GeForce RTX 4070 Ti`:

| Stage | Runtime |
| --- | ---: |
| Placement | `1.00s` |
| Global routing | `0.93s` |
| Detailed routing | `5.10s` |

Profiled detailed-route run on the same pod:

- Detailed-route wall time: `3.80s`
- Total CUDA-timed GPU work: `10.377 ms`
- Placement CUDA-timed GPU work: `30.252 ms`
- Global-route CUDA-timed GPU work: `16.508 ms`

This is the working sidecar path validated on the pod. The remaining wall-clock
overhead is mostly host-side I/O and allocation work, not the routing kernels
themselves.

Performance depends on design size, GPU, DEF/LEF export/import costs, and QoR
requirements. Treat the numbers above as a captured HC-1 proxy replay, not a
universal OpenROAD benchmark.

## What It Is

This package mirrors the shape of `GPUKL/gpu_drc`: a self-contained GPU module
with host orchestration, build scripts, and adapters. It does **not** clone or
embed OpenROAD. The intended integration model is:

1. Export a floorplanned or placed OpenROAD design from DEF/LEF into the
   compact `ORAX` interchange format.
2. Run the GPU sidecar for placement, global routing, and detailed routing.
3. Feed the generated placement/guide/segment artifacts back into an external
   ORFS/OpenROAD environment on RunPod.

## Assumptions

- The OpenROAD checkout lives outside this repository.
- ORFS provides the DEF/LEF inputs and a place to consume the outputs later.
- This first drop is an experimental accelerator sidecar, not a patch against
  OpenROAD internals.

## What Is Here

- `gpu_openroad_accel`: single CLI with three stages:
  - `place`
  - `global_route`
  - `detailed_route`
- CUDA kernels for:
  - net-force and density-force placement updates
  - batched L-shape route scoring on a congestion grid
  - track scoring for guide-constrained detailed routing
- Python adapters for:
  - DEF/LEF -> `ORAX` export
  - placement import back into DEF
  - route segment import back into DEF
- A shell wrapper that stitches the whole path together without cloning
  OpenROAD.

## ORAX Interchange

`ORAX` is a small binary format used here to move OpenROAD-compatible design
data into the GPU sidecar. It captures:

- die/core boxes
- rows
- placed or initial component coordinates
- net/pin connectivity
- routing layers
- basic via mappings

The exporter uses DEF/LEF only, so the package can run entirely outside the
OpenROAD source tree.

## Build

```bash
GPU_ARCH=sm_89 ./build.sh build
```

For Hopper:

```bash
GPU_ARCH=sm_90a ./build.sh build
```

## CLI

```bash
./gpu_openroad_accel place design.orax placement.out
./gpu_openroad_accel global_route design.orax placement.out route.guide
./gpu_openroad_accel detailed_route design.orax placement.out route.guide detailed_route_segments.txt
```

Enable built-in CUDA profiling with:

```bash
ORA_GPU_PROFILE=1 ./gpu_openroad_accel detailed_route design.orax placement.out route.guide detailed_route_segments.txt
```

The profiler prints device identity plus per-stage `gpu` and `host` timings to
`stderr`, including H2D transfers, kernel groups, D2H transfers, and host-side
assembly work.

## Adapter Flow

```bash
python3 scripts/def_to_openroad_gpu.py --def input.def --lef tech.lef --lef cells.lef --out design.orax
python3 scripts/openroad_gpu_to_def.py --input-def input.def --placement placement.out --output-def gpu_placed.def
python3 scripts/route_segments_to_def.py --input-def gpu_placed.def --segments detailed_route_segments.txt --output-def gpu_routed.def
```

## RunPod Path

When you move this onto an ORFS/OpenROAD pod:

1. Export the design from the relevant OpenROAD stage to DEF/LEF.
2. Run `scripts/run_openroad_gpu_accel.sh`.
3. Compare runtime and QoR against the stock OpenROAD stages.

The detailed-routing handoff writes a routed DEF for straight Manhattan
segments with explicit via names from the LEF-derived via map.

## Test

The Python adapter smoke test does not require CUDA:

```bash
./build.sh test
```

## License

Apache License 2.0. See `LICENSE`.
