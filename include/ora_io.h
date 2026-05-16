#pragma once

#include "ora_types.h"

#include <string>
#include <vector>

namespace ora_gpu {

bool load_design(const std::string& path, DesignData& design, std::string* error);
bool write_placement_result(const std::string& path,
                            const DesignData& design,
                            const PlacementResult& result,
                            std::string* error);
bool load_placement_result(const std::string& path,
                           const DesignData& design,
                           PlacementResult& result,
                           std::string* error);
bool write_guide_file(const std::string& path,
                      const DesignData& design,
                      const GlobalRouteResult& result,
                      std::string* error);
bool load_guide_file(const std::string& path,
                     const DesignData& design,
                     GlobalRouteResult& result,
                     std::string* error);
bool write_segment_file(const std::string& path,
                        const DesignData& design,
                        const DetailedRouteResult& result,
                        std::string* error);

}  // namespace ora_gpu
