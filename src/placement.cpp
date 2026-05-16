#include "../include/ora_placement.h"
#include "../include/ora_cuda_profile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <unordered_map>

namespace ora_gpu {

namespace {

int nearest_row_index(const DesignData& design, coord_t y)
{
  int best = 0;
  coord_t best_dist = std::numeric_limits<coord_t>::max();
  for (size_t i = 0; i < design.rows.size(); ++i) {
    coord_t dist = std::llabs(design.rows[i].origin_y - y);
    if (dist < best_dist) {
      best = static_cast<int>(i);
      best_dist = dist;
    }
  }
  return best;
}

coord_t snap_to_site(coord_t value, coord_t site_w, coord_t origin)
{
  if (site_w <= 0) {
    return value;
  }
  coord_t delta = value - origin;
  coord_t snapped = origin + ((delta + site_w / 2) / site_w) * site_w;
  return snapped;
}

void legalize_rows(const DesignData& design, PlacementResult& result)
{
  if (design.rows.empty()) {
    return;
  }

  struct Interval {
    coord_t lx;
    coord_t ux;
  };

  std::vector<std::vector<int>> row_cells(design.rows.size());
  std::vector<std::vector<Interval>> row_fixed(design.rows.size());

  for (const auto& cell : design.cells) {
    int row = nearest_row_index(design, result.cells[cell.id].y);
    if (cell.fixed) {
      row_fixed[row].push_back({result.cells[cell.id].x, result.cells[cell.id].x + cell.width});
    } else {
      row_cells[row].push_back(cell.id);
    }
  }

  for (size_t row_idx = 0; row_idx < design.rows.size(); ++row_idx) {
    auto& movable = row_cells[row_idx];
    auto& fixed = row_fixed[row_idx];
    const auto& row = design.rows[row_idx];
    std::sort(movable.begin(), movable.end(), [&](int a, int b) {
      return result.cells[a].x < result.cells[b].x;
    });
    std::sort(fixed.begin(), fixed.end(), [](const Interval& a, const Interval& b) {
      return a.lx < b.lx;
    });

    coord_t row_lx = row.origin_x;
    coord_t row_ux = row.origin_x + row.site_w * row.site_count;
    coord_t cursor = row_lx;
    size_t fixed_idx = 0;

    for (int cell_id : movable) {
      const auto& cell = design.cells[cell_id];
      coord_t target_x = std::max(cursor, result.cells[cell_id].x);
      target_x = snap_to_site(target_x, row.site_w, row.origin_x);

      while (fixed_idx < fixed.size() && fixed[fixed_idx].ux <= target_x) {
        ++fixed_idx;
      }
      while (fixed_idx < fixed.size() && target_x + cell.width > fixed[fixed_idx].lx) {
        target_x = snap_to_site(fixed[fixed_idx].ux, row.site_w, row.origin_x);
        ++fixed_idx;
      }

      target_x = std::min(target_x, row_ux - cell.width);
      target_x = std::max(target_x, row_lx);

      result.cells[cell_id].x = target_x;
      result.cells[cell_id].y = row.origin_y;
      result.cells[cell_id].orient = row.orient.empty() ? "N" : row.orient;
      cursor = target_x + cell.width;
    }
  }
}

}  // namespace

PlacementResult run_gpu_placement(const DesignData& design,
                                  const PlacementParams& params,
                                  std::string* error)
{
  CudaProfileSession profile("placement");
  auto host_section_start = std::chrono::steady_clock::now();
  PlacementResult result;
  result.cells.resize(design.cells.size());
  if (design.cells.empty()) {
    return result;
  }
  if (design.rows.empty()) {
    if (error) {
      *error = "placement requires at least one row";
    }
    return {};
  }

  std::vector<GpuPlaceCell> host_cells(design.cells.size());
  for (const auto& cell : design.cells) {
    coord_t x = cell.placed_x != 0 ? cell.placed_x : cell.init_x;
    coord_t y = cell.placed_y != 0 ? cell.placed_y : cell.init_y;
    host_cells[cell.id] = {
      static_cast<float>(x),
      static_cast<float>(y),
      static_cast<float>(cell.width),
      static_cast<float>(cell.height),
      cell.fixed ? 1 : 0,
    };
  }

  std::vector<int> net_starts(design.nets.size());
  std::vector<int> net_counts(design.nets.size());
  for (const auto& net : design.nets) {
    net_starts[net.id] = net.pin_start;
    net_counts[net.id] = net.pin_count;
  }

  std::vector<GpuPlacePin> host_pins(design.pins.size());
  for (const auto& pin : design.pins) {
    host_pins[pin.id] = {
      pin.cell_id,
      pin.is_port ? 1 : 0,
      static_cast<float>(pin.offset_x),
      static_cast<float>(pin.offset_y),
      static_cast<float>(pin.abs_x),
      static_cast<float>(pin.abs_y),
    };
  }

  GpuPlaceCell* d_cells = nullptr;
  GpuPlacePin* d_pins = nullptr;
  int* d_net_starts = nullptr;
  int* d_net_counts = nullptr;
  float* d_fx = nullptr;
  float* d_fy = nullptr;
  float* d_bins = nullptr;

  const int cell_count = static_cast<int>(host_cells.size());
  const int pin_count = static_cast<int>(host_pins.size());
  const int net_count = static_cast<int>(design.nets.size());
  const int bins_x = params.bin_count;
  const int bins_y = params.bin_count;
  const float bin_w = static_cast<float>(std::max<coord_t>(1, design.core.width() / bins_x));
  const float bin_h = static_cast<float>(std::max<coord_t>(1, design.core.height() / bins_y));
  profile.add_host_ms("build_inputs",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  auto fail = [&](const char* msg) -> PlacementResult {
    if (error) {
      *error = msg;
    }
    cudaFree(d_cells);
    cudaFree(d_pins);
    cudaFree(d_net_starts);
    cudaFree(d_net_counts);
    cudaFree(d_fx);
    cudaFree(d_fy);
    cudaFree(d_bins);
    return {};
  };

  host_section_start = std::chrono::steady_clock::now();
  if (cudaMalloc(&d_cells, host_cells.size() * sizeof(GpuPlaceCell)) != cudaSuccess ||
      cudaMalloc(&d_pins, host_pins.size() * sizeof(GpuPlacePin)) != cudaSuccess ||
      cudaMalloc(&d_net_starts, net_starts.size() * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_net_counts, net_counts.size() * sizeof(int)) != cudaSuccess ||
      cudaMalloc(&d_fx, host_cells.size() * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_fy, host_cells.size() * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_bins, bins_x * bins_y * sizeof(float)) != cudaSuccess) {
    return fail("cudaMalloc failed during placement setup");
  }
  profile.add_host_ms("cuda_alloc",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  if (profile_cuda_section(&profile, "h2d_inputs", [&]() -> cudaError_t {
        cudaError_t status = cudaMemcpy(d_cells,
                                        host_cells.data(),
                                        host_cells.size() * sizeof(GpuPlaceCell),
                                        cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(d_pins,
                            host_pins.data(),
                            host_pins.size() * sizeof(GpuPlacePin),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        status = cudaMemcpy(d_net_starts,
                            net_starts.data(),
                            net_starts.size() * sizeof(int),
                            cudaMemcpyHostToDevice);
        if (status != cudaSuccess) {
          return status;
        }
        return cudaMemcpy(d_net_counts,
                          net_counts.data(),
                          net_counts.size() * sizeof(int),
                          cudaMemcpyHostToDevice);
      }) != cudaSuccess) {
    return fail("placement host-to-device transfer failed");
  }

  for (int iter = 0; iter < params.iterations; ++iter) {
    float step = params.wire_step * std::pow(0.985f, static_cast<float>(iter));
    if (profile_cuda_section(&profile, "clear_force_buffers", [&]() -> cudaError_t {
          launch_clear_float(cell_count, d_fx);
          launch_clear_float(cell_count, d_fy);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement clear kernel launch failed");
    }
    if (profile_cuda_section(&profile, "net_force", [&]() -> cudaError_t {
          launch_net_force_kernel(net_count, d_net_starts, d_net_counts, d_pins, d_cells, d_fx, d_fy);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement net force kernel launch failed");
    }
    if (profile_cuda_section(&profile, "clear_density_bins", [&]() -> cudaError_t {
          launch_clear_bins(bins_x * bins_y, d_bins);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement density bin clear failed");
    }
    if (profile_cuda_section(&profile, "density_accumulate", [&]() -> cudaError_t {
          launch_density_accumulate_kernel(cell_count,
                                           d_cells,
                                           bins_x,
                                           bins_y,
                                           static_cast<float>(design.core.lx),
                                           static_cast<float>(design.core.ly),
                                           bin_w,
                                           bin_h,
                                           d_bins);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement density accumulation failed");
    }
    if (profile_cuda_section(&profile, "density_force", [&]() -> cudaError_t {
          launch_density_force_kernel(cell_count,
                                      d_cells,
                                      bins_x,
                                      bins_y,
                                      static_cast<float>(design.core.lx),
                                      static_cast<float>(design.core.ly),
                                      bin_w,
                                      bin_h,
                                      params.density_weight,
                                      d_bins,
                                      d_fx,
                                      d_fy);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement density force kernel launch failed");
    }
    if (profile_cuda_section(&profile, "apply_force", [&]() -> cudaError_t {
          launch_apply_force_kernel(cell_count,
                                    d_cells,
                                    d_fx,
                                    d_fy,
                                    step,
                                    static_cast<float>(design.core.lx),
                                    static_cast<float>(design.core.ly),
                                    static_cast<float>(design.core.ux),
                                    static_cast<float>(design.core.uy));
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("placement apply force kernel launch failed");
    }
  }

  if (profile_cuda_section(&profile, "d2h_cells", [&]() -> cudaError_t {
        return cudaMemcpy(host_cells.data(),
                          d_cells,
                          host_cells.size() * sizeof(GpuPlaceCell),
                          cudaMemcpyDeviceToHost);
      }) != cudaSuccess) {
    return fail("placement device-to-host transfer failed");
  }

  host_section_start = std::chrono::steady_clock::now();
  for (const auto& cell : design.cells) {
    result.cells[cell.id] = {
      cell.id,
      static_cast<coord_t>(std::llround(host_cells[cell.id].x)),
      static_cast<coord_t>(std::llround(host_cells[cell.id].y)),
      cell.fixed ? "FIXED" : "N",
    };
  }

  legalize_rows(design, result);
  profile.add_host_ms("assemble_output",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  cudaFree(d_cells);
  cudaFree(d_pins);
  cudaFree(d_net_starts);
  cudaFree(d_net_counts);
  cudaFree(d_fx);
  cudaFree(d_fy);
  cudaFree(d_bins);
  return result;
}

}  // namespace ora_gpu
