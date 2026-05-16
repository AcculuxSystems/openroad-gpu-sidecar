#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ora_gpu {

using coord_t = int64_t;

enum class PreferredDir : int32_t {
  Horizontal = 0,
  Vertical = 1,
};

struct Box {
  coord_t lx = 0;
  coord_t ly = 0;
  coord_t ux = 0;
  coord_t uy = 0;

  coord_t width() const { return ux - lx; }
  coord_t height() const { return uy - ly; }
  bool empty() const { return ux <= lx || uy <= ly; }
};

struct RowRecord {
  int32_t id = -1;
  coord_t origin_x = 0;
  coord_t origin_y = 0;
  coord_t site_w = 0;
  coord_t site_h = 0;
  int32_t site_count = 0;
  std::string orient;
};

struct CellRecord {
  int32_t id = -1;
  std::string name;
  std::string master;
  coord_t width = 0;
  coord_t height = 0;
  bool fixed = false;
  coord_t init_x = 0;
  coord_t init_y = 0;
  coord_t placed_x = 0;
  coord_t placed_y = 0;
  Box region;
};

struct PinRecord {
  int32_t id = -1;
  int32_t net_id = -1;
  int32_t cell_id = -1;
  bool is_port = false;
  bool is_driver = false;
  std::string name;
  coord_t offset_x = 0;
  coord_t offset_y = 0;
  coord_t abs_x = 0;
  coord_t abs_y = 0;
  int32_t layer_idx = -1;
};

struct NetRecord {
  int32_t id = -1;
  std::string name;
  int32_t pin_start = 0;
  int32_t pin_count = 0;
  float weight = 1.0f;
};

struct RouteLayerRecord {
  int32_t idx = -1;
  std::string name;
  PreferredDir preferred = PreferredDir::Horizontal;
  coord_t pitch = 0;
  coord_t offset = 0;
  coord_t min_width = 0;
  coord_t min_spacing = 0;
};

struct ViaRecord {
  std::string name;
  int32_t lower_layer = -1;
  int32_t upper_layer = -1;
};

struct DesignData {
  int64_t dbu_per_micron = 1000;
  Box die;
  Box core;
  std::vector<RowRecord> rows;
  std::vector<CellRecord> cells;
  std::vector<PinRecord> pins;
  std::vector<NetRecord> nets;
  std::vector<RouteLayerRecord> layers;
  std::vector<ViaRecord> vias;
};

struct CellPlacement {
  int32_t cell_id = -1;
  coord_t x = 0;
  coord_t y = 0;
  std::string orient;
};

struct PlacementResult {
  std::vector<CellPlacement> cells;
};

struct GuideRect {
  int32_t net_id = -1;
  int32_t layer_idx = -1;
  Box box;
};

struct GlobalRouteResult {
  std::vector<GuideRect> guides;
};

struct RouteSegment {
  int32_t net_id = -1;
  int32_t layer_idx = -1;
  coord_t x1 = 0;
  coord_t y1 = 0;
  coord_t x2 = 0;
  coord_t y2 = 0;
};

struct RouteVia {
  int32_t net_id = -1;
  std::string via_name;
  int32_t lower_layer = -1;
  int32_t upper_layer = -1;
  coord_t x = 0;
  coord_t y = 0;
};

struct DetailedRouteResult {
  std::vector<RouteSegment> segments;
  std::vector<RouteVia> vias;
};

struct PlacementParams {
  int32_t iterations = 200;
  float wire_step = 0.015f;
  float density_weight = 0.05f;
  int32_t bin_count = 64;
};

struct RoutingParams {
  int32_t iterations = 2;
  int32_t candidate_span = 8;
};

inline bool is_horizontal(PreferredDir dir)
{
  return dir == PreferredDir::Horizontal;
}

}  // namespace ora_gpu
