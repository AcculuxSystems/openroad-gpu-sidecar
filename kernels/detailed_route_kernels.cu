#include "../include/ora_detailed_route.h"

#include <cuda_runtime.h>
#include <cmath>

namespace ora_gpu {

namespace {

__device__ coord_t round_track_index(float center, float pitch, float offset)
{
  if (pitch <= 0.0f) {
    return 0;
  }
  return static_cast<coord_t>(floorf((center - offset + 0.5f * pitch) / pitch));
}

__device__ coord_t track_coord(coord_t track_idx, float pitch, float offset)
{
  return static_cast<coord_t>(llroundf(offset + static_cast<float>(track_idx) * pitch));
}

__global__ void resolve_guides_kernel(int task_count,
                                      const GpuTrackTask* tasks,
                                      const int* layer_bucket_offsets,
                                      const int* layer_min_track_indices,
                                      int* bucket_counts,
                                      GpuResolvedGuide* resolved)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= task_count) {
    return;
  }

  const auto& task = tasks[idx];
  coord_t base_idx = round_track_index(task.center, task.pitch, task.offset);
  int best_shift = 0;
  float best_cost = 1e30f;
  for (int shift = -task.candidate_span; shift <= task.candidate_span; ++shift) {
    coord_t candidate_idx = base_idx + shift;
    float track = task.offset + static_cast<float>(candidate_idx) * task.pitch;
    float cost = fabsf(track - task.center);
    if (task.vertical) {
      if (track < task.guide_lx || track > task.guide_ux) {
        cost += 1000.0f;
      }
    } else {
      if (track < task.guide_ly || track > task.guide_uy) {
        cost += 1000.0f;
      }
    }
    if (cost < best_cost) {
      best_cost = cost;
      best_shift = shift;
    }
  }

  coord_t chosen_idx = base_idx + best_shift;
  int bucket_offset = layer_bucket_offsets[task.layer_idx];
  int min_idx = layer_min_track_indices[task.layer_idx];
  int bucket_idx = bucket_offset + static_cast<int>(chosen_idx - min_idx);
  int lane = atomicAdd(&bucket_counts[bucket_idx], 1);
  coord_t final_idx = chosen_idx + lane;
  coord_t final_track = track_coord(final_idx, task.pitch, task.offset);

  GpuResolvedGuide out{};
  out.valid = 1;
  out.net_id = task.net_id;
  out.layer_idx = task.layer_idx;
  out.vertical = task.vertical;
  if (task.vertical) {
    out.x1 = final_track;
    out.y1 = static_cast<coord_t>(llroundf(task.guide_ly));
    out.x2 = final_track;
    out.y2 = static_cast<coord_t>(llroundf(task.guide_uy));
  } else {
    out.x1 = static_cast<coord_t>(llroundf(task.guide_lx));
    out.y1 = final_track;
    out.x2 = static_cast<coord_t>(llroundf(task.guide_ux));
    out.y2 = final_track;
  }
  resolved[idx] = out;
}

__global__ void emit_primary_segments_kernel(int task_count,
                                             const GpuResolvedGuide* resolved,
                                             GpuSegmentRecord* primary_segments)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= task_count) {
    return;
  }
  const auto& guide = resolved[idx];
  GpuSegmentRecord out{};
  out.valid = guide.valid;
  out.net_id = guide.net_id;
  out.layer_idx = guide.layer_idx;
  out.x1 = guide.x1;
  out.y1 = guide.y1;
  out.x2 = guide.x2;
  out.y2 = guide.y2;
  primary_segments[idx] = out;
}

__global__ void emit_bridge_segments_kernel(int task_count,
                                            const GpuResolvedGuide* resolved,
                                            const int* layer_via_idx,
                                            int layer_count,
                                            GpuSegmentRecord* bridge_segments,
                                            GpuViaRecordLite* bridge_vias)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= task_count - 1) {
    return;
  }

  const auto& a = resolved[idx];
  const auto& b = resolved[idx + 1];
  GpuSegmentRecord seg0{};
  GpuSegmentRecord seg1{};
  GpuViaRecordLite via{};

  if (!a.valid || !b.valid || a.net_id != b.net_id) {
    bridge_segments[idx * 2] = seg0;
    bridge_segments[idx * 2 + 1] = seg1;
    bridge_vias[idx] = via;
    return;
  }

  if (a.layer_idx == b.layer_idx) {
    seg0.valid = 1;
    seg0.net_id = a.net_id;
    seg0.layer_idx = a.layer_idx;
    seg0.x1 = a.x2;
    seg0.y1 = a.y2;
    seg0.x2 = b.x1;
    seg0.y2 = a.y2;

    if (seg0.y2 != b.y1) {
      seg1.valid = 1;
      seg1.net_id = a.net_id;
      seg1.layer_idx = a.layer_idx;
      seg1.x1 = b.x1;
      seg1.y1 = a.y2;
      seg1.x2 = b.x1;
      seg1.y2 = b.y1;
    }
  } else {
    coord_t vx = b.x1;
    coord_t vy = a.y2;

    seg0.valid = 1;
    seg0.net_id = a.net_id;
    seg0.layer_idx = a.layer_idx;
    seg0.x1 = a.x2;
    seg0.y1 = a.y2;
    seg0.x2 = vx;
    seg0.y2 = vy;

    seg1.valid = 1;
    seg1.net_id = a.net_id;
    seg1.layer_idx = b.layer_idx;
    seg1.x1 = vx;
    seg1.y1 = vy;
    seg1.x2 = b.x1;
    seg1.y2 = b.y1;

    int via_idx = layer_via_idx[a.layer_idx * layer_count + b.layer_idx];
    if (via_idx >= 0) {
      via.valid = 1;
      via.net_id = a.net_id;
      via.via_idx = via_idx;
      via.lower_layer = a.layer_idx;
      via.upper_layer = b.layer_idx;
      via.x = vx;
      via.y = vy;
    }
  }

  bridge_segments[idx * 2] = seg0;
  bridge_segments[idx * 2 + 1] = seg1;
  bridge_vias[idx] = via;
}

}  // namespace

void launch_resolve_guides_kernel(int task_count,
                                  const GpuTrackTask* tasks,
                                  const int* layer_bucket_offsets,
                                  const int* layer_min_track_indices,
                                  int* bucket_counts,
                                  GpuResolvedGuide* resolved)
{
  int threads = 128;
  int blocks = (task_count + threads - 1) / threads;
  resolve_guides_kernel<<<blocks, threads>>>(task_count,
                                             tasks,
                                             layer_bucket_offsets,
                                             layer_min_track_indices,
                                             bucket_counts,
                                             resolved);
}

void launch_emit_primary_segments_kernel(int task_count,
                                         const GpuResolvedGuide* resolved,
                                         GpuSegmentRecord* primary_segments)
{
  int threads = 128;
  int blocks = (task_count + threads - 1) / threads;
  emit_primary_segments_kernel<<<blocks, threads>>>(task_count, resolved, primary_segments);
}

void launch_emit_bridge_segments_kernel(int task_count,
                                        const GpuResolvedGuide* resolved,
                                        const int* layer_via_idx,
                                        int layer_count,
                                        GpuSegmentRecord* bridge_segments,
                                        GpuViaRecordLite* bridge_vias)
{
  int threads = 128;
  int blocks = (task_count + threads - 1) / threads;
  emit_bridge_segments_kernel<<<blocks, threads>>>(task_count,
                                                   resolved,
                                                   layer_via_idx,
                                                   layer_count,
                                                   bridge_segments,
                                                   bridge_vias);
}

}  // namespace ora_gpu
