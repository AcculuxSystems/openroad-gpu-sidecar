#include "../include/ora_global_route.h"

#include <cuda_runtime.h>

namespace ora_gpu {

namespace {

__device__ float horizontal_cost(const GpuRouteTask& task,
                                 int y,
                                 int x1,
                                 int x2,
                                 int grid_w,
                                 int grid_h,
                                 const float* usage)
{
  float cost = 0.0f;
  int lo = min(x1, x2);
  int hi = max(x1, x2);
  for (int x = lo; x <= hi; ++x) {
    int cx = max(0, min(grid_w - 1, x));
    int cy = max(0, min(grid_h - 1, y));
    size_t idx = static_cast<size_t>(task.h_layer) * grid_w * grid_h + static_cast<size_t>(cy) * grid_w + static_cast<size_t>(cx);
    cost += 1.0f + usage[idx];
  }
  return cost;
}

__device__ float vertical_cost(const GpuRouteTask& task,
                               int x,
                               int y1,
                               int y2,
                               int grid_w,
                               int grid_h,
                               const float* usage)
{
  float cost = 0.0f;
  int lo = min(y1, y2);
  int hi = max(y1, y2);
  for (int y = lo; y <= hi; ++y) {
    int cx = max(0, min(grid_w - 1, x));
    int cy = max(0, min(grid_h - 1, y));
    size_t idx = static_cast<size_t>(task.v_layer) * grid_w * grid_h + static_cast<size_t>(cy) * grid_w + static_cast<size_t>(cx);
    cost += 1.0f + usage[idx];
  }
  return cost;
}

__global__ void route_choice_kernel(int task_count,
                                    const GpuRouteTask* tasks,
                                    int grid_w,
                                    int grid_h,
                                    int layer_count,
                                    const float* h_usage,
                                    const float* v_usage,
                                    GpuRouteChoice* choices)
{
  (void) layer_count;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= task_count) {
    return;
  }
  GpuRouteTask task = tasks[idx];
  float hv = horizontal_cost(task, task.src_y, task.src_x, task.dst_x, grid_w, grid_h, h_usage) +
             vertical_cost(task, task.dst_x, task.src_y, task.dst_y, grid_w, grid_h, v_usage);
  float vh = vertical_cost(task, task.src_x, task.src_y, task.dst_y, grid_w, grid_h, v_usage) +
             horizontal_cost(task, task.dst_y, task.src_x, task.dst_x, grid_w, grid_h, h_usage);
  choices[idx] = {hv, vh};
}

}  // namespace

void launch_route_choice_kernel(int task_count,
                                const GpuRouteTask* tasks,
                                int grid_w,
                                int grid_h,
                                int layer_count,
                                const float* h_usage,
                                const float* v_usage,
                                GpuRouteChoice* choices)
{
  int threads = 128;
  int blocks = (task_count + threads - 1) / threads;
  route_choice_kernel<<<blocks, threads>>>(task_count, tasks, grid_w, grid_h, layer_count, h_usage, v_usage, choices);
}

}  // namespace ora_gpu
