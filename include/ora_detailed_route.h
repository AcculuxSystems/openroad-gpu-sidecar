#pragma once

#include "ora_types.h"

namespace ora_gpu {

struct GpuTrackTask {
  int layer_idx;
  int net_id;
  int vertical;
  float lower;
  float upper;
  float center;
  float pitch;
  float offset;
  float guide_lx;
  float guide_ly;
  float guide_ux;
  float guide_uy;
  int candidate_span;
};

struct GpuTrackChoice {
  int best_shift;
  float best_cost;
};

struct GpuResolvedGuide {
  int valid;
  int net_id;
  int layer_idx;
  int vertical;
  coord_t x1;
  coord_t y1;
  coord_t x2;
  coord_t y2;
};

struct GpuSegmentRecord {
  int valid;
  int net_id;
  int layer_idx;
  coord_t x1;
  coord_t y1;
  coord_t x2;
  coord_t y2;
};

struct GpuViaRecordLite {
  int valid;
  int net_id;
  int via_idx;
  int lower_layer;
  int upper_layer;
  coord_t x;
  coord_t y;
};

DetailedRouteResult run_gpu_detailed_route(const DesignData& design,
                                           const PlacementResult& placement,
                                           const GlobalRouteResult& guides,
                                           const RoutingParams& params,
                                           std::string* error);

void launch_resolve_guides_kernel(int task_count,
                                  const GpuTrackTask* tasks,
                                  const int* layer_bucket_offsets,
                                  const int* layer_min_track_indices,
                                  int* bucket_counts,
                                  GpuResolvedGuide* resolved);

void launch_emit_primary_segments_kernel(int task_count,
                                         const GpuResolvedGuide* resolved,
                                         GpuSegmentRecord* primary_segments);

void launch_emit_bridge_segments_kernel(int task_count,
                                        const GpuResolvedGuide* resolved,
                                        const int* layer_via_idx,
                                        int layer_count,
                                        GpuSegmentRecord* bridge_segments,
                                        GpuViaRecordLite* bridge_vias);

}  // namespace ora_gpu
