#include "../include/ora_detailed_route.h"
#include "../include/ora_global_route.h"
#include "../include/ora_io.h"
#include "../include/ora_placement.h"

#include <cstdio>
#include <string>

using namespace ora_gpu;

int main(int argc, char** argv)
{
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <place|global_route|detailed_route> ...\n", argv[0]);
    return 1;
  }

  std::string command = argv[1];
  std::string error;
  DesignData design;

  if (command == "place") {
    if (argc < 4) {
      std::fprintf(stderr, "Usage: %s place design.orax placement.out\n", argv[0]);
      return 1;
    }
    if (!load_design(argv[2], design, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    PlacementResult placement = run_gpu_placement(design, PlacementParams{}, &error);
    if (!error.empty()) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    if (!write_placement_result(argv[3], design, placement, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    return 0;
  }

  if (command == "global_route") {
    if (argc < 5) {
      std::fprintf(stderr, "Usage: %s global_route design.orax placement.out route.guide\n", argv[0]);
      return 1;
    }
    if (!load_design(argv[2], design, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    PlacementResult placement;
    if (!load_placement_result(argv[3], design, placement, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    GlobalRouteResult routes = run_gpu_global_route(design, placement, RoutingParams{}, &error);
    if (!error.empty()) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    if (!write_guide_file(argv[4], design, routes, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    return 0;
  }

  if (command == "detailed_route") {
    if (argc < 6) {
      std::fprintf(stderr, "Usage: %s detailed_route design.orax placement.out route.guide segments.txt\n", argv[0]);
      return 1;
    }
    if (!load_design(argv[2], design, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    PlacementResult placement;
    GlobalRouteResult guides;
    if (!load_placement_result(argv[3], design, placement, &error) ||
        !load_guide_file(argv[4], design, guides, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    DetailedRouteResult detailed = run_gpu_detailed_route(design, placement, guides, RoutingParams{}, &error);
    if (!error.empty()) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    if (!write_segment_file(argv[5], design, detailed, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    return 0;
  }

  std::fprintf(stderr, "Unknown command: %s\n", command.c_str());
  return 1;
}
