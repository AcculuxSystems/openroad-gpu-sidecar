#pragma once

#include "ora_types.h"

namespace ora_gpu {

struct GpuRouteTask {
  int net_id;
  int src_x;
  int src_y;
  int dst_x;
  int dst_y;
  int h_layer;
  int v_layer;
};

struct GpuRouteChoice {
  float hv_cost;
  float vh_cost;
};

GlobalRouteResult run_gpu_global_route(const DesignData& design,
                                       const PlacementResult& placement,
                                       const RoutingParams& params,
                                       std::string* error);

void launch_route_choice_kernel(int task_count,
                                const GpuRouteTask* tasks,
                                int grid_w,
                                int grid_h,
                                int layer_count,
                                const float* h_usage,
                                const float* v_usage,
                                GpuRouteChoice* choices);

}  // namespace ora_gpu
