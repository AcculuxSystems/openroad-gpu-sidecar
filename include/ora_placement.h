#pragma once

#include "ora_types.h"

namespace ora_gpu {

struct GpuPlaceCell {
  float x;
  float y;
  float w;
  float h;
  int fixed;
};

struct GpuPlacePin {
  int cell_id;
  int is_port;
  float offset_x;
  float offset_y;
  float abs_x;
  float abs_y;
};

PlacementResult run_gpu_placement(const DesignData& design,
                                  const PlacementParams& params,
                                  std::string* error);

void launch_clear_float(int count, float* data);
void launch_clear_bins(int count, float* data);
void launch_net_force_kernel(int num_nets,
                             const int* net_pin_starts,
                             const int* net_pin_counts,
                             const GpuPlacePin* pins,
                             const GpuPlaceCell* cells,
                             float* fx,
                             float* fy);
void launch_density_accumulate_kernel(int num_cells,
                                      const GpuPlaceCell* cells,
                                      int bins_x,
                                      int bins_y,
                                      float core_lx,
                                      float core_ly,
                                      float bin_w,
                                      float bin_h,
                                      float* bins);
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
                                 float* fy);
void launch_apply_force_kernel(int num_cells,
                               GpuPlaceCell* cells,
                               const float* fx,
                               const float* fy,
                               float step,
                               float core_lx,
                               float core_ly,
                               float core_ux,
                               float core_uy);

}  // namespace ora_gpu
