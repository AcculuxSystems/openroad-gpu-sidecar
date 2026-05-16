#include "../include/ora_detailed_route.h"
#include "../include/ora_cuda_profile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace ora_gpu {

namespace {

int find_via(const DesignData& design, int lower, int upper)
{
  for (int i = 0; i < static_cast<int>(design.vias.size()); ++i) {
    if (design.vias[i].lower_layer == lower && design.vias[i].upper_layer == upper) {
      return i;
    }
    if (design.vias[i].lower_layer == upper && design.vias[i].upper_layer == lower) {
      return i;
    }
  }
  return -1;
}

void append_segment(std::vector<RouteSegment>& out, const GpuSegmentRecord& seg)
{
  if (!seg.valid) {
    return;
  }
  out.push_back({seg.net_id, seg.layer_idx, seg.x1, seg.y1, seg.x2, seg.y2});
}

}  // namespace

DetailedRouteResult run_gpu_detailed_route(const DesignData& design,
                                           const PlacementResult& placement,
                                           const GlobalRouteResult& guides,
                                           const RoutingParams& params,
                                           std::string* error)
{
  CudaProfileSession profile("detailed_route");
  auto host_section_start = std::chrono::steady_clock::now();
  (void) placement;
  DetailedRouteResult result;
  if (guides.guides.empty()) {
    return result;
  }

  const int guide_count = static_cast<int>(guides.guides.size());
  const int layer_count = static_cast<int>(design.layers.size());

  std::vector<GpuTrackTask> tasks(guide_count);
  std::vector<int> min_track_idx(layer_count, 0);
  std::vector<int> max_track_idx(layer_count, 0);
  std::vector<bool> seen_layer(layer_count, false);

  for (int i = 0; i < guide_count; ++i) {
    const auto& guide = guides.guides[i];
    const auto& layer = design.layers.at(guide.layer_idx);
    bool vertical = !is_horizontal(layer.preferred);
    float pitch = static_cast<float>(std::max<coord_t>(1, layer.pitch));
    float offset = static_cast<float>(layer.offset);
    float center = vertical ? static_cast<float>((guide.box.lx + guide.box.ux) * 0.5f)
                            : static_cast<float>((guide.box.ly + guide.box.uy) * 0.5f);
    int base_track = static_cast<int>(floorf((center - offset + 0.5f * pitch) / pitch));
    int local_min = base_track - params.candidate_span;
    int local_max = base_track + params.candidate_span + 64;
    if (!seen_layer[guide.layer_idx]) {
      min_track_idx[guide.layer_idx] = local_min;
      max_track_idx[guide.layer_idx] = local_max;
      seen_layer[guide.layer_idx] = true;
    } else {
      min_track_idx[guide.layer_idx] = std::min(min_track_idx[guide.layer_idx], local_min);
      max_track_idx[guide.layer_idx] = std::max(max_track_idx[guide.layer_idx], local_max);
    }

    tasks[i] = {
      guide.layer_idx,
      guide.net_id,
      vertical ? 1 : 0,
      vertical ? static_cast<float>(guide.box.ly) : static_cast<float>(guide.box.lx),
      vertical ? static_cast<float>(guide.box.uy) : static_cast<float>(guide.box.ux),
      center,
      pitch,
      offset,
      static_cast<float>(guide.box.lx),
      static_cast<float>(guide.box.ly),
      static_cast<float>(guide.box.ux),
      static_cast<float>(guide.box.uy),
      params.candidate_span,
    };
  }

  std::vector<int> layer_bucket_offsets(layer_count, 0);
  int total_buckets = 0;
  for (int layer_idx = 0; layer_idx < layer_count; ++layer_idx) {
    layer_bucket_offsets[layer_idx] = total_buckets;
    if (seen_layer[layer_idx]) {
      total_buckets += max_track_idx[layer_idx] - min_track_idx[layer_idx] + 1;
    }
  }

  std::vector<int> layer_via_idx(layer_count * layer_count, -1);
  for (int lower = 0; lower < layer_count; ++lower) {
    for (int upper = 0; upper < layer_count; ++upper) {
      layer_via_idx[lower * layer_count + upper] = find_via(design, lower, upper);
    }
  }
  profile.add_host_ms("build_tasks",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  GpuTrackTask* d_tasks = nullptr;
  GpuResolvedGuide* d_resolved = nullptr;
  GpuSegmentRecord* d_primary_segments = nullptr;
  GpuSegmentRecord* d_bridge_segments = nullptr;
  GpuViaRecordLite* d_bridge_vias = nullptr;
  int* d_layer_bucket_offsets = nullptr;
  int* d_layer_min_track_indices = nullptr;
  int* d_bucket_counts = nullptr;
  int* d_layer_via_idx = nullptr;

  std::vector<GpuResolvedGuide> resolved(guide_count);
  std::vector<GpuSegmentRecord> primary_segments(guide_count);
  std::vector<GpuSegmentRecord> bridge_segments(std::max(0, (guide_count - 1) * 2));
  std::vector<GpuViaRecordLite> bridge_vias(std::max(0, guide_count - 1));

  auto fail = [&](const char* msg) -> DetailedRouteResult {
    if (error) {
      *error = msg;
    }
    cudaFree(d_tasks);
    cudaFree(d_resolved);
    cudaFree(d_primary_segments);
    cudaFree(d_bridge_segments);
    cudaFree(d_bridge_vias);
    cudaFree(d_layer_bucket_offsets);
    cudaFree(d_layer_min_track_indices);
    cudaFree(d_bucket_counts);
    cudaFree(d_layer_via_idx);
    return {};
  };

  host_section_start = std::chrono::steady_clock::now();
  if (cudaMalloc(&d_tasks, tasks.size() * sizeof(GpuTrackTask)) != cudaSuccess ||
      cudaMalloc(&d_resolved, resolved.size() * sizeof(GpuResolvedGuide)) != cudaSuccess ||
      cudaMalloc(&d_primary_segments, primary_segments.size() * sizeof(GpuSegmentRecord)) != cudaSuccess ||
      cudaMalloc(&d_bridge_segments, std::max<size_t>(1, bridge_segments.size()) * sizeof(GpuSegmentRecord)) != cudaSuccess ||
      cudaMalloc(&d_bridge_vias, std::max<size_t>(1, bridge_vias.size()) * sizeof(GpuViaRecordLite)) != cudaSuccess ||
      cudaMalloc(&d_layer_bucket_offsets, std::max<size_t>(1, layer_bucket_offsets.size()) * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_layer_min_track_indices, std::max<size_t>(1, min_track_idx.size()) * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_bucket_counts, std::max(1, total_buckets) * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_layer_via_idx, std::max<size_t>(1, layer_via_idx.size()) * sizeof(int)) != cudaSuccess) {
    return fail("cudaMalloc failed during detailed routing setup");
  }
  profile.add_host_ms("cuda_alloc",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  if (profile_cuda_section(&profile, "h2d_inputs", [&]() -> cudaError_t {
        cudaError_t status = cudaMemcpy(d_tasks,
                                        tasks.data(),
                                        tasks.size() * sizeof(GpuTrackTask),
                                        cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(d_layer_bucket_offsets,
                            layer_bucket_offsets.data(),
                            layer_bucket_offsets.size() * sizeof(int),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(d_layer_min_track_indices,
                            min_track_idx.data(),
                            min_track_idx.size() * sizeof(int),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(d_layer_via_idx,
                            layer_via_idx.data(),
                            layer_via_idx.size() * sizeof(int),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        return cudaMemset(d_bucket_counts, 0, std::max(1, total_buckets) * sizeof(int));
      }) != cudaSuccess) {
    return fail("detailed routing input transfer failed");
  }

  if (profile_cuda_section(&profile, "resolve_guides", [&]() -> cudaError_t {
        launch_resolve_guides_kernel(guide_count,
                                     d_tasks,
                                     d_layer_bucket_offsets,
                                     d_layer_min_track_indices,
                                     d_bucket_counts,
                                     d_resolved);
        return cudaGetLastError();
      }) != cudaSuccess) {
    return fail("detailed routing guide resolution failed");
  }
  if (profile_cuda_section(&profile, "emit_primary_segments", [&]() -> cudaError_t {
        launch_emit_primary_segments_kernel(guide_count, d_resolved, d_primary_segments);
        return cudaGetLastError();
      }) != cudaSuccess) {
    return fail("detailed routing primary segment emission failed");
  }
  if (profile_cuda_section(&profile, "emit_bridge_segments", [&]() -> cudaError_t {
        launch_emit_bridge_segments_kernel(guide_count,
                                           d_resolved,
                                           d_layer_via_idx,
                                           layer_count,
                                           d_bridge_segments,
                                           d_bridge_vias);
        return cudaGetLastError();
      }) != cudaSuccess) {
    return fail("detailed routing bridge segment emission failed");
  }

  if (profile_cuda_section(&profile, "d2h_outputs", [&]() -> cudaError_t {
        cudaError_t status = cudaMemcpy(resolved.data(),
                                        d_resolved,
                                        resolved.size() * sizeof(GpuResolvedGuide),
                                        cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(primary_segments.data(),
                            d_primary_segments,
                            primary_segments.size() * sizeof(GpuSegmentRecord),
                            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) {
          return status;
        }
        if (!bridge_segments.empty()) {
          status = cudaMemcpy(bridge_segments.data(),
                              d_bridge_segments,
                              bridge_segments.size() * sizeof(GpuSegmentRecord),
                              cudaMemcpyDeviceToHost);
          if (status != cudaSuccess) {
            return status;
          }
        }
        if (!bridge_vias.empty()) {
          status = cudaMemcpy(bridge_vias.data(),
                              d_bridge_vias,
                              bridge_vias.size() * sizeof(GpuViaRecordLite),
                              cudaMemcpyDeviceToHost);
          if (status != cudaSuccess) {
            return status;
          }
        }
        return cudaSuccess;
      }) != cudaSuccess) {
    return fail("detailed routing output transfer failed");
  }

  host_section_start = std::chrono::steady_clock::now();
  result.segments.reserve(primary_segments.size() + bridge_segments.size());
  for (const auto& seg : primary_segments) {
    append_segment(result.segments, seg);
  }
  for (const auto& seg : bridge_segments) {
    append_segment(result.segments, seg);
  }
  for (const auto& via : bridge_vias) {
    if (!via.valid || via.via_idx < 0 || via.via_idx >= static_cast<int>(design.vias.size())) {
      continue;
    }
    const auto& via_name = design.vias[via.via_idx];
    result.vias.push_back({via.net_id, via_name.name, via.lower_layer, via.upper_layer, via.x, via.y});
  }
  profile.add_host_ms("assemble_output",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  cudaFree(d_tasks);
  cudaFree(d_resolved);
  cudaFree(d_primary_segments);
  cudaFree(d_bridge_segments);
  cudaFree(d_bridge_vias);
  cudaFree(d_layer_bucket_offsets);
  cudaFree(d_layer_min_track_indices);
  cudaFree(d_bucket_counts);
  cudaFree(d_layer_via_idx);
  return result;
}

}  // namespace ora_gpu
