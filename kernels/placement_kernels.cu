#include "../include/ora_placement.h"

#include <cuda_runtime.h>

namespace ora_gpu {

__global__ void clear_float_kernel(int count, float* data)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    data[idx] = 0.0f;
  }
}

__global__ void net_force_kernel(int num_nets,
                                 const int* net_pin_starts,
                                 const int* net_pin_counts,
                                 const GpuPlacePin* pins,
                                 const GpuPlaceCell* cells,
                                 float* fx,
                                 float* fy)
{
  int net_id = blockIdx.x * blockDim.x + threadIdx.x;
  if (net_id >= num_nets) {
    return;
  }
  int start = net_pin_starts[net_id];
  int count = net_pin_counts[net_id];
  if (count <= 1) {
    return;
  }

  float min_x = 1e30f;
  float min_y = 1e30f;
  float max_x = -1e30f;
  float max_y = -1e30f;
  for (int i = 0; i < count; ++i) {
    const auto& pin = pins[start + i];
    float px = pin.is_port ? pin.abs_x : cells[pin.cell_id].x + pin.offset_x;
    float py = pin.is_port ? pin.abs_y : cells[pin.cell_id].y + pin.offset_y;
    min_x = min(min_x, px);
    min_y = min(min_y, py);
    max_x = max(max_x, px);
    max_y = max(max_y, py);
  }

  for (int i = 0; i < count; ++i) {
    const auto& pin = pins[start + i];
    if (pin.is_port || pin.cell_id < 0 || cells[pin.cell_id].fixed) {
      continue;
    }
    float px = cells[pin.cell_id].x + pin.offset_x;
    float py = cells[pin.cell_id].y + pin.offset_y;
    float local_fx = 0.0f;
    float local_fy = 0.0f;
    if (px <= min_x + 1.0f) {
      local_fx += 1.0f;
    }
    if (px >= max_x - 1.0f) {
      local_fx -= 1.0f;
    }
    if (py <= min_y + 1.0f) {
      local_fy += 1.0f;
    }
    if (py >= max_y - 1.0f) {
      local_fy -= 1.0f;
    }
    atomicAdd(&fx[pin.cell_id], local_fx);
    atomicAdd(&fy[pin.cell_id], local_fy);
  }
}

__global__ void density_accumulate_kernel(int num_cells,
                                          const GpuPlaceCell* cells,
                                          int bins_x,
                                          int bins_y,
                                          float core_lx,
                                          float core_ly,
                                          float bin_w,
                                          float bin_h,
                                          float* bins)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_cells || cells[idx].fixed) {
    return;
  }
  float cx = cells[idx].x + cells[idx].w * 0.5f;
  float cy = cells[idx].y + cells[idx].h * 0.5f;
  int bx = max(0, min(bins_x - 1, static_cast<int>((cx - core_lx) / bin_w)));
  int by = max(0, min(bins_y - 1, static_cast<int>((cy - core_ly) / bin_h)));
  int offset = by * bins_x + bx;
  atomicAdd(&bins[offset], (cells[idx].w * cells[idx].h) / max(1.0f, bin_w * bin_h));
}

__global__ void density_force_kernel(int num_cells,
                                     const GpuPlaceCell* cells,
                                     int bins_x,
                                     int bins_y,
                                     float core_lx,
                                     float core_ly,
                                     float bin_w,
                                     float bin_h,
                                     float density_weight,
                                     const float* bins,
                                     float* fx,
                                     float* fy)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_cells || cells[idx].fixed) {
    return;
  }
  float cx = cells[idx].x + cells[idx].w * 0.5f;
  float cy = cells[idx].y + cells[idx].h * 0.5f;
  int bx = max(0, min(bins_x - 1, static_cast<int>((cx - core_lx) / bin_w)));
  int by = max(0, min(bins_y - 1, static_cast<int>((cy - core_ly) / bin_h)));
  float center = bins[by * bins_x + bx];
  float left = bx > 0 ? bins[by * bins_x + bx - 1] : center;
  float right = bx + 1 < bins_x ? bins[by * bins_x + bx + 1] : center;
  float down = by > 0 ? bins[(by - 1) * bins_x + bx] : center;
  float up = by + 1 < bins_y ? bins[(by + 1) * bins_x + bx] : center;
  atomicAdd(&fx[idx], density_weight * ((center - right) - (center - left)));
  atomicAdd(&fy[idx], density_weight * ((center - up) - (center - down)));
}

__global__ void apply_force_kernel(int num_cells,
                                   GpuPlaceCell* cells,
                                   const float* fx,
                                   const float* fy,
                                   float step,
                                   float core_lx,
                                   float core_ly,
                                   float core_ux,
                                   float core_uy)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_cells || cells[idx].fixed) {
    return;
  }
  float nx = cells[idx].x + fx[idx] * step;
  float ny = cells[idx].y + fy[idx] * step;
  nx = min(max(nx, core_lx), core_ux - cells[idx].w);
  ny = min(max(ny, core_ly), core_uy - cells[idx].h);
  cells[idx].x = nx;
  cells[idx].y = ny;
}

void launch_clear_float(int count, float* data)
{
  int threads = 256;
  int blocks = (count + threads - 1) / threads;
  clear_float_kernel<<<blocks, threads>>>(count, data);
}

void launch_clear_bins(int count, float* data)
{
  launch_clear_float(count, data);
}

void launch_net_force_kernel(int num_nets,
                             const int* net_pin_starts,
                             const int* net_pin_counts,
                             const GpuPlacePin* pins,
                             const GpuPlaceCell* cells,
                             float* fx,
                             float* fy)
{
  int threads = 128;
  int blocks = (num_nets + threads - 1) / threads;
  net_force_kernel<<<blocks, threads>>>(num_nets, net_pin_starts, net_pin_counts, pins, cells, fx, fy);
}

void launch_density_accumulate_kernel(int num_cells,
                                      const GpuPlaceCell* cells,
                                      int bins_x,
                                      int bins_y,
                                      float core_lx,
                                      float core_ly,
                                      float bin_w,
                                      float bin_h,
                                      float* bins)
{
  int threads = 256;
  int blocks = (num_cells + threads - 1) / threads;
  density_accumulate_kernel<<<blocks, threads>>>(num_cells, cells, bins_x, bins_y, core_lx, core_ly, bin_w, bin_h, bins);
}

void launch_density_force_kernel(int num_cells,
                                 const GpuPlaceCell* cells,
                                 int bins_x,
                                 int bins_y,
                                 float core_lx,
                                 float core_ly,
                                 float bin_w,
                                 float bin_h,
                                 float density_weight,
                                 const float* bins,
                                 float* fx,
                                 float* fy)
{
  int threads = 256;
  int blocks = (num_cells + threads - 1) / threads;
  density_force_kernel<<<blocks, threads>>>(num_cells,
                                            cells,
                                            bins_x,
                                            bins_y,
                                            core_lx,
                                            core_ly,
                                            bin_w,
                                            bin_h,
                                            density_weight,
                                            bins,
                                            fx,
                                            fy);
}

void launch_apply_force_kernel(int num_cells,
                               GpuPlaceCell* cells,
                               const float* fx,
                               const float* fy,
                               float step,
                               float core_lx,
                               float core_ly,
                               float core_ux,
                               float core_uy)
{
  int threads = 256;
  int blocks = (num_cells + threads - 1) / threads;
  apply_force_kernel<<<blocks, threads>>>(num_cells, cells, fx, fy, step, core_lx, core_ly, core_ux, core_uy);
}

}  // namespace ora_gpu
