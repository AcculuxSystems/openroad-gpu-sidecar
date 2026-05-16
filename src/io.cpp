#include "../include/ora_io.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_map>

namespace ora_gpu {

namespace {

constexpr uint32_t kVersion = 1;
constexpr char kMagic[4] = {'O', 'R', 'A', 'X'};

#pragma pack(push, 1)
struct HeaderBin {
  char magic[4];
  uint32_t version;
  int64_t dbu_per_micron;
  int64_t die_lx;
  int64_t die_ly;
  int64_t die_ux;
  int64_t die_uy;
  int64_t core_lx;
  int64_t core_ly;
  int64_t core_ux;
  int64_t core_uy;
  uint32_t row_count;
  uint32_t cell_count;
  uint32_t net_count;
  uint32_t pin_count;
  uint32_t layer_count;
  uint32_t via_count;
};

struct RowBin {
  int32_t id;
  int64_t origin_x;
  int64_t origin_y;
  int64_t site_w;
  int64_t site_h;
  int32_t site_count;
  char orient[8];
};

struct CellBin {
  int32_t id;
  char name[64];
  char master[64];
  int64_t width;
  int64_t height;
  int32_t fixed;
  int64_t init_x;
  int64_t init_y;
  int64_t placed_x;
  int64_t placed_y;
  int64_t region_lx;
  int64_t region_ly;
  int64_t region_ux;
  int64_t region_uy;
};

struct PinBin {
  int32_t id;
  int32_t net_id;
  int32_t cell_id;
  int32_t is_port;
  int32_t is_driver;
  char name[64];
  int64_t offset_x;
  int64_t offset_y;
  int64_t abs_x;
  int64_t abs_y;
  int32_t layer_idx;
  int32_t reserved;
};

struct NetBin {
  int32_t id;
  char name[64];
  int32_t pin_start;
  int32_t pin_count;
  float weight;
  int32_t reserved;
};

struct LayerBin {
  int32_t idx;
  char name[32];
  int32_t preferred_dir;
  int64_t pitch;
  int64_t offset;
  int64_t min_width;
  int64_t min_spacing;
};

struct ViaBin {
  char name[64];
  int32_t lower_layer;
  int32_t upper_layer;
};
#pragma pack(pop)

template <typename T>
bool read_exact(FILE* f, T* out)
{
  return std::fread(out, sizeof(T), 1, f) == 1;
}

std::string trim(const std::string& text)
{
  size_t start = 0;
  while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) {
    ++start;
  }
  size_t end = text.size();
  while (end > start && std::isspace(static_cast<unsigned char>(text[end - 1]))) {
    --end;
  }
  return text.substr(start, end - start);
}

int find_net_id(const DesignData& design, const std::string& name)
{
  for (const auto& net : design.nets) {
    if (net.name == name) {
      return net.id;
    }
  }
  return -1;
}

}  // namespace

bool load_design(const std::string& path, DesignData& design, std::string* error)
{
  design = DesignData{};
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    if (error) {
      *error = "failed to open design file: " + path;
    }
    return false;
  }

  HeaderBin header{};
  if (!read_exact(f, &header) || std::memcmp(header.magic, kMagic, 4) != 0 || header.version != kVersion) {
    if (error) {
      *error = "invalid ORAX header in " + path;
    }
    std::fclose(f);
    return false;
  }

  design.dbu_per_micron = header.dbu_per_micron;
  design.die = {header.die_lx, header.die_ly, header.die_ux, header.die_uy};
  design.core = {header.core_lx, header.core_ly, header.core_ux, header.core_uy};

  design.rows.reserve(header.row_count);
  design.cells.reserve(header.cell_count);
  design.pins.reserve(header.pin_count);
  design.nets.reserve(header.net_count);
  design.layers.reserve(header.layer_count);
  design.vias.reserve(header.via_count);

  for (uint32_t i = 0; i < header.row_count; ++i) {
    RowBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading rows";
      }
      std::fclose(f);
      return false;
    }
    RowRecord row;
    row.id = bin.id;
    row.origin_x = bin.origin_x;
    row.origin_y = bin.origin_y;
    row.site_w = bin.site_w;
    row.site_h = bin.site_h;
    row.site_count = bin.site_count;
    row.orient = trim(std::string(bin.orient, strnlen(bin.orient, sizeof(bin.orient))));
    design.rows.push_back(row);
  }

  for (uint32_t i = 0; i < header.cell_count; ++i) {
    CellBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading cells";
      }
      std::fclose(f);
      return false;
    }
    CellRecord cell;
    cell.id = bin.id;
    cell.name = trim(std::string(bin.name, strnlen(bin.name, sizeof(bin.name))));
    cell.master = trim(std::string(bin.master, strnlen(bin.master, sizeof(bin.master))));
    cell.width = bin.width;
    cell.height = bin.height;
    cell.fixed = bin.fixed != 0;
    cell.init_x = bin.init_x;
    cell.init_y = bin.init_y;
    cell.placed_x = bin.placed_x;
    cell.placed_y = bin.placed_y;
    cell.region = {bin.region_lx, bin.region_ly, bin.region_ux, bin.region_uy};
    design.cells.push_back(cell);
  }

  for (uint32_t i = 0; i < header.net_count; ++i) {
    NetBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading nets";
      }
      std::fclose(f);
      return false;
    }
    NetRecord net;
    net.id = bin.id;
    net.name = trim(std::string(bin.name, strnlen(bin.name, sizeof(bin.name))));
    net.pin_start = bin.pin_start;
    net.pin_count = bin.pin_count;
    net.weight = bin.weight;
    design.nets.push_back(net);
  }

  for (uint32_t i = 0; i < header.pin_count; ++i) {
    PinBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading pins";
      }
      std::fclose(f);
      return false;
    }
    PinRecord pin;
    pin.id = bin.id;
    pin.net_id = bin.net_id;
    pin.cell_id = bin.cell_id;
    pin.is_port = bin.is_port != 0;
    pin.is_driver = bin.is_driver != 0;
    pin.name = trim(std::string(bin.name, strnlen(bin.name, sizeof(bin.name))));
    pin.offset_x = bin.offset_x;
    pin.offset_y = bin.offset_y;
    pin.abs_x = bin.abs_x;
    pin.abs_y = bin.abs_y;
    pin.layer_idx = bin.layer_idx;
    design.pins.push_back(pin);
  }

  for (uint32_t i = 0; i < header.layer_count; ++i) {
    LayerBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading layers";
      }
      std::fclose(f);
      return false;
    }
    RouteLayerRecord layer;
    layer.idx = bin.idx;
    layer.name = trim(std::string(bin.name, strnlen(bin.name, sizeof(bin.name))));
    layer.preferred = bin.preferred_dir == 0 ? PreferredDir::Horizontal : PreferredDir::Vertical;
    layer.pitch = bin.pitch;
    layer.offset = bin.offset;
    layer.min_width = bin.min_width;
    layer.min_spacing = bin.min_spacing;
    design.layers.push_back(layer);
  }

  for (uint32_t i = 0; i < header.via_count; ++i) {
    ViaBin bin{};
    if (!read_exact(f, &bin)) {
      if (error) {
        *error = "unexpected EOF while reading vias";
      }
      std::fclose(f);
      return false;
    }
    ViaRecord via;
    via.name = trim(std::string(bin.name, strnlen(bin.name, sizeof(bin.name))));
    via.lower_layer = bin.lower_layer;
    via.upper_layer = bin.upper_layer;
    design.vias.push_back(via);
  }

  std::fclose(f);
  return true;
}

bool write_placement_result(const std::string& path,
                            const DesignData& design,
                            const PlacementResult& result,
                            std::string* error)
{
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    if (error) {
      *error = "failed to open placement output: " + path;
    }
    return false;
  }

  std::fprintf(f, "# cell_id name x y orient\n");
  for (const auto& placement : result.cells) {
    const auto& cell = design.cells.at(placement.cell_id);
    std::fprintf(f, "%d %s %lld %lld %s\n",
                 placement.cell_id,
                 cell.name.c_str(),
                 static_cast<long long>(placement.x),
                 static_cast<long long>(placement.y),
                 placement.orient.c_str());
  }
  std::fclose(f);
  return true;
}

bool load_placement_result(const std::string& path,
                           const DesignData& design,
                           PlacementResult& result,
                           std::string* error)
{
  result = PlacementResult{};
  result.cells.resize(design.cells.size());
  for (const auto& cell : design.cells) {
    result.cells[cell.id] = {cell.id, cell.placed_x, cell.placed_y, "N"};
  }

  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) {
    if (error) {
      *error = "failed to open placement input: " + path;
    }
    return false;
  }

  char line[512];
  while (std::fgets(line, sizeof(line), f)) {
    std::string text = trim(line);
    if (text.empty() || text[0] == '#') {
      continue;
    }
    std::istringstream iss(text);
    int cell_id = -1;
    std::string name;
    long long x = 0;
    long long y = 0;
    std::string orient;
    if (!(iss >> cell_id >> name >> x >> y >> orient)) {
      continue;
    }
    if (cell_id >= 0 && cell_id < static_cast<int>(result.cells.size())) {
      result.cells[cell_id] = {cell_id, static_cast<coord_t>(x), static_cast<coord_t>(y), orient};
    }
  }

  std::fclose(f);
  return true;
}

bool write_guide_file(const std::string& path,
                      const DesignData& design,
                      const GlobalRouteResult& result,
                      std::string* error)
{
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    if (error) {
      *error = "failed to open guide output: " + path;
    }
    return false;
  }

  int32_t current_net = -1;
  for (const auto& guide : result.guides) {
    if (guide.net_id != current_net) {
      if (current_net != -1) {
        std::fprintf(f, ")\n");
      }
      current_net = guide.net_id;
      std::fprintf(f, "%s\n(\n", design.nets.at(current_net).name.c_str());
    }
    const auto& layer = design.layers.at(guide.layer_idx);
    std::fprintf(f, "%lld %lld %lld %lld %s\n",
                 static_cast<long long>(guide.box.lx),
                 static_cast<long long>(guide.box.ly),
                 static_cast<long long>(guide.box.ux),
                 static_cast<long long>(guide.box.uy),
                 layer.name.c_str());
  }
  if (current_net != -1) {
    std::fprintf(f, ")\n");
  }
  std::fclose(f);
  return true;
}

bool load_guide_file(const std::string& path,
                     const DesignData& design,
                     GlobalRouteResult& result,
                     std::string* error)
{
  result = GlobalRouteResult{};
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) {
    if (error) {
      *error = "failed to open guide input: " + path;
    }
    return false;
  }

  char line[512];
  int current_net = -1;
  while (std::fgets(line, sizeof(line), f)) {
    std::string text = trim(line);
    if (text.empty()) {
      continue;
    }
    if (text == "(" || text == ")") {
      if (text == ")") {
        current_net = -1;
      }
      continue;
    }
    if (current_net == -1) {
      current_net = find_net_id(design, text);
      continue;
    }
    std::istringstream iss(text);
    long long lx = 0;
    long long ly = 0;
    long long ux = 0;
    long long uy = 0;
    std::string layer_name;
    if (!(iss >> lx >> ly >> ux >> uy >> layer_name)) {
      continue;
    }
    int layer_idx = -1;
    for (const auto& layer : design.layers) {
      if (layer.name == layer_name) {
        layer_idx = layer.idx;
        break;
      }
    }
    if (current_net >= 0 && layer_idx >= 0) {
      result.guides.push_back({current_net, layer_idx, {lx, ly, ux, uy}});
    }
  }
  std::fclose(f);
  return true;
}

bool write_segment_file(const std::string& path,
                        const DesignData& design,
                        const DetailedRouteResult& result,
                        std::string* error)
{
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    if (error) {
      *error = "failed to open segment output: " + path;
    }
    return false;
  }

  std::vector<std::vector<const RouteSegment*>> segments_by_net(design.nets.size());
  std::vector<std::vector<const RouteVia*>> vias_by_net(design.nets.size());

  for (const auto& segment : result.segments) {
    if (segment.net_id >= 0 && segment.net_id < static_cast<int>(segments_by_net.size())) {
      segments_by_net[segment.net_id].push_back(&segment);
    }
  }
  for (const auto& via : result.vias) {
    if (via.net_id >= 0 && via.net_id < static_cast<int>(vias_by_net.size())) {
      vias_by_net[via.net_id].push_back(&via);
    }
  }

  for (const auto& net : design.nets) {
    std::fprintf(f, "net %s\n", net.name.c_str());
    for (const auto* segment : segments_by_net[net.id]) {
      const auto& layer = design.layers.at(segment->layer_idx);
      std::fprintf(f, "wire %s %lld %lld %lld %lld\n",
                   layer.name.c_str(),
                   static_cast<long long>(segment->x1),
                   static_cast<long long>(segment->y1),
                   static_cast<long long>(segment->x2),
                   static_cast<long long>(segment->y2));
    }
    for (const auto* via : vias_by_net[net.id]) {
      std::fprintf(f, "via %s %lld %lld %s %s\n",
                   via->via_name.c_str(),
                   static_cast<long long>(via->x),
                   static_cast<long long>(via->y),
                   design.layers.at(via->lower_layer).name.c_str(),
                   design.layers.at(via->upper_layer).name.c_str());
    }
    std::fprintf(f, "endnet\n");
  }

  std::fclose(f);
  return true;
}

}  // namespace ora_gpu
