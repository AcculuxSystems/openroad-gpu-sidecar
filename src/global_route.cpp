#include "../include/ora_global_route.h"
#include "../include/ora_cuda_profile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace ora_gpu {

namespace {

struct TaskHost {
  GpuRouteTask task;
  coord_t src_x;
  coord_t src_y;
  coord_t dst_x;
  coord_t dst_y;
};

coord_t pin_x(const DesignData& design, const PlacementResult& placement, const PinRecord& pin)
{
  if (pin.is_port || pin.cell_id < 0) {
    return pin.abs_x;
  }
  return placement.cells.at(pin.cell_id).x + pin.offset_x;
}

coord_t pin_y(const DesignData& design, const PlacementResult& placement, const PinRecord& pin)
{
  if (pin.is_port || pin.cell_id < 0) {
    return pin.abs_y;
  }
  return placement.cells.at(pin.cell_id).y + pin.offset_y;
}

int pick_layer(const DesignData& design, PreferredDir dir, int fallback)
{
  for (const auto& layer : design.layers) {
    if (layer.preferred == dir) {
      return layer.idx;
    }
  }
  return fallback;
}

int to_grid(coord_t value, coord_t origin, coord_t pitch)
{
  return static_cast<int>(std::max<coord_t>(0, (value - origin) / std::max<coord_t>(1, pitch)));
}

coord_t from_grid(int index, coord_t origin, coord_t pitch)
{
  return origin + static_cast<coord_t>(index) * pitch;
}

size_t usage_index(int layer, int y, int x, int grid_w, int grid_h)
{
  return static_cast<size_t>(layer) * grid_w * grid_h + static_cast<size_t>(y) * grid_w + static_cast<size_t>(x);
}

void add_rect(GlobalRouteResult& result,
              int net_id,
              int layer_idx,
              coord_t x1,
              coord_t y1,
              coord_t x2,
              coord_t y2,
              coord_t halo)
{
  Box box;
  box.lx = std::min(x1, x2) - halo;
  box.ly = std::min(y1, y2) - halo;
  box.ux = std::max(x1, x2) + halo;
  box.uy = std::max(y1, y2) + halo;
  result.guides.push_back({net_id, layer_idx, box});
}

void apply_horizontal(std::vector<float>& usage,
                      int layer,
                      int y,
                      int x1,
                      int x2,
                      int grid_w,
                      int grid_h)
{
  int lo = std::min(x1, x2);
  int hi = std::max(x1, x2);
  for (int x = lo; x <= hi; ++x) {
    usage[usage_index(layer, std::clamp(y, 0, grid_h - 1), std::clamp(x, 0, grid_w - 1), grid_w, grid_h)] += 1.0f;
  }
}

void apply_vertical(std::vector<float>& usage,
                    int layer,
                    int x,
                    int y1,
                    int y2,
                    int grid_w,
                    int grid_h)
{
  int lo = std::min(y1, y2);
  int hi = std::max(y1, y2);
  for (int y = lo; y <= hi; ++y) {
    usage[usage_index(layer, std::clamp(y, 0, grid_h - 1), std::clamp(x, 0, grid_w - 1), grid_w, grid_h)] += 1.0f;
  }
}

}  // namespace

GlobalRouteResult run_gpu_global_route(const DesignData& design,
                                       const PlacementResult& placement,
                                       const RoutingParams& params,
                                       std::string* error)
{
  CudaProfileSession profile("global_route");
  auto host_section_start = std::chrono::steady_clock::now();
  GlobalRouteResult result;
  if (design.layers.empty()) {
    if (error) {
      *error = "routing requires at least one routing layer";
    }
    return result;
  }

  coord_t base_pitch = 0;
  for (const auto& layer : design.layers) {
    if (layer.pitch > 0 && (base_pitch == 0 || layer.pitch < base_pitch)) {
      base_pitch = layer.pitch;
    }
  }
  if (base_pitch == 0) {
    base_pitch = std::max<coord_t>(1, design.rows.empty() ? 100 : design.rows.front().site_h * 8);
  }

  coord_t gcell_pitch = base_pitch * 8;
  int grid_w = std::max<int>(1, static_cast<int>((design.die.width() / gcell_pitch) + 2));
  int grid_h = std::max<int>(1, static_cast<int>((design.die.height() / gcell_pitch) + 2));
  int layer_count = static_cast<int>(design.layers.size());
  int h_layer = pick_layer(design, PreferredDir::Horizontal, 0);
  int v_layer = pick_layer(design, PreferredDir::Vertical, h_layer);

  std::vector<TaskHost> tasks;
  for (const auto& net : design.nets) {
    if (net.pin_count < 2) {
      continue;
    }
    int root_pin = net.pin_start;
    for (int i = 0; i < net.pin_count; ++i) {
      const auto& pin = design.pins[net.pin_start + i];
      if (pin.is_driver) {
        root_pin = net.pin_start + i;
        break;
      }
    }
    const auto& root = design.pins[root_pin];
    coord_t root_x = pin_x(design, placement, root);
    coord_t root_y = pin_y(design, placement, root);
    for (int i = 0; i < net.pin_count; ++i) {
      int pin_idx = net.pin_start + i;
      if (pin_idx == root_pin) {
        continue;
      }
      const auto& sink = design.pins[pin_idx];
      coord_t sink_x = pin_x(design, placement, sink);
      coord_t sink_y = pin_y(design, placement, sink);
      TaskHost task{};
      task.task.net_id = net.id;
      task.task.src_x = to_grid(root_x, design.die.lx, gcell_pitch);
      task.task.src_y = to_grid(root_y, design.die.ly, gcell_pitch);
      task.task.dst_x = to_grid(sink_x, design.die.lx, gcell_pitch);
      task.task.dst_y = to_grid(sink_y, design.die.ly, gcell_pitch);
      task.task.h_layer = h_layer;
      task.task.v_layer = v_layer;
      task.src_x = root_x;
      task.src_y = root_y;
      task.dst_x = sink_x;
      task.dst_y = sink_y;
      tasks.push_back(task);
    }
  }

  std::vector<float> h_usage(layer_count * grid_w * grid_h, 0.0f);
  std::vector<float> v_usage(layer_count * grid_w * grid_h, 0.0f);
  std::vector<GpuRouteTask> host_tasks(tasks.size());
  for (size_t i = 0; i < tasks.size(); ++i) {
    host_tasks[i] = tasks[i].task;
  }
  profile.add_host_ms("build_tasks",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  GpuRouteTask* d_tasks = nullptr;
  GpuRouteChoice* d_choices = nullptr;
  float* d_h_usage = nullptr;
  float* d_v_usage = nullptr;
  std::vector<GpuRouteChoice> host_choices(tasks.size());

  auto fail = [&](const char* msg) -> GlobalRouteResult {
    if (error) {
      *error = msg;
    }
    cudaFree(d_tasks);
    cudaFree(d_choices);
    cudaFree(d_h_usage);
    cudaFree(d_v_usage);
    return {};
  };

  host_section_start = std::chrono::steady_clock::now();
  if (cudaMalloc(&d_tasks, host_tasks.size() * sizeof(GpuRouteTask)) != cudaSuccess ||
      cudaMalloc(&d_choices, host_choices.size() * sizeof(GpuRouteChoice)) != cudaSuccess ||
      cudaMalloc(&d_h_usage, h_usage.size() * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_v_usage, v_usage.size() * sizeof(float)) != cudaSuccess) {
    return fail("cudaMalloc failed during global routing setup");
  }
  profile.add_host_ms("cuda_alloc",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  if (profile_cuda_section(&profile, "h2d_tasks", [&]() -> cudaError_t {
        return cudaMemcpy(d_tasks,
                          host_tasks.data(),
                          host_tasks.size() * sizeof(GpuRouteTask),
                          cudaMemcpyHostToDevice);
      }) != cudaSuccess) {
    return fail("global routing task transfer failed");
  }

  for (int iter = 0; iter < params.iterations; ++iter) {
    if (profile_cuda_section(&profile, "h2d_usage", [&]() -> cudaError_t {
          cudaError_t status = cudaMemcpy(d_h_usage,
                                          h_usage.data(),
                                          h_usage.size() * sizeof(float),
                                          cudaMemcpyHostToDevice);
          if (status != cudaSuccess) {
            return status;
          }
          return cudaMemcpy(d_v_usage,
                            v_usage.data(),
                            v_usage.size() * sizeof(float),
                            cudaMemcpyHostToDevice);
        }) != cudaSuccess) {
      return fail("global routing usage transfer failed");
    }
    if (profile_cuda_section(&profile, "route_choice", [&]() -> cudaError_t {
          launch_route_choice_kernel(static_cast<int>(host_tasks.size()),
                                     d_tasks,
                                     grid_w,
                                     grid_h,
                                     layer_count,
                                     d_h_usage,
                                     d_v_usage,
                                     d_choices);
          return cudaGetLastError();
        }) != cudaSuccess) {
      return fail("global routing kernel execution failed");
    }
    if (profile_cuda_section(&profile, "d2h_choices", [&]() -> cudaError_t {
          return cudaMemcpy(host_choices.data(),
                            d_choices,
                            host_choices.size() * sizeof(GpuRouteChoice),
                            cudaMemcpyDeviceToHost);
        }) != cudaSuccess) {
      return fail("global routing choice transfer failed");
    }

    if (iter == 0) {
      host_section_start = std::chrono::steady_clock::now();
      for (size_t i = 0; i < tasks.size(); ++i) {
        const auto& task = tasks[i];
        const auto& choice = host_choices[i];
        bool use_hv = choice.hv_cost <= choice.vh_cost;
        int turn_x = use_hv ? task.task.dst_x : task.task.src_x;
        int turn_y = use_hv ? task.task.src_y : task.task.dst_y;
        apply_horizontal(h_usage, task.task.h_layer, task.task.src_y, task.task.src_x, turn_x, grid_w, grid_h);
        apply_vertical(v_usage, task.task.v_layer, turn_x, task.task.src_y, task.task.dst_y, grid_w, grid_h);
        apply_horizontal(h_usage, task.task.h_layer, task.task.dst_y, turn_x, task.task.dst_x, grid_w, grid_h);

        coord_t halo = gcell_pitch / 2;
        coord_t src_gx = from_grid(task.task.src_x, design.die.lx, gcell_pitch);
        coord_t src_gy = from_grid(task.task.src_y, design.die.ly, gcell_pitch);
        coord_t dst_gx = from_grid(task.task.dst_x, design.die.lx, gcell_pitch);
        coord_t dst_gy = from_grid(task.task.dst_y, design.die.ly, gcell_pitch);
        coord_t turn_gx = from_grid(turn_x, design.die.lx, gcell_pitch);
        coord_t turn_gy = from_grid(turn_y, design.die.ly, gcell_pitch);
        add_rect(result, task.task.net_id, task.task.h_layer, src_gx, src_gy, turn_gx, src_gy, halo);
        add_rect(result, task.task.net_id, task.task.v_layer, turn_gx, src_gy, turn_gx, dst_gy, halo);
        add_rect(result, task.task.net_id, task.task.h_layer, turn_gx, dst_gy, dst_gx, dst_gy, halo);
      }
      profile.add_host_ms("commit_guides",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                              .count());
    }
  }

  host_section_start = std::chrono::steady_clock::now();
  std::stable_sort(result.guides.begin(), result.guides.end(), [](const GuideRect& a, const GuideRect& b) {
    if (a.net_id != b.net_id) {
      return a.net_id < b.net_id;
    }
    return a.layer_idx < b.layer_idx;
  });
  profile.add_host_ms("sort_guides",
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host_section_start)
                          .count());

  cudaFree(d_tasks);
  cudaFree(d_choices);
  cudaFree(d_h_usage);
  cudaFree(d_v_usage);
  return result;
}

}  // namespace ora_gpu
