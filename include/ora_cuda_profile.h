#pragma once

#include <cuda_runtime.h>

#include <functional>
#include <string>
#include <vector>

namespace ora_gpu {

class CudaProfileSession {
public:
  explicit CudaProfileSession(const char* stage_name);
  ~CudaProfileSession();

  bool enabled() const { return enabled_; }
  const char* stage_name() const { return stage_name_; }

  void add_host_ms(const char* label, double ms);
  void add_gpu_ms(const char* label, float ms);

private:
  struct Entry {
    std::string kind;
    std::string label;
    double ms;
  };

  void accumulate(const char* kind, const char* label, double ms);

  const char* stage_name_;
  bool enabled_;
  std::vector<Entry> entries_;
  double total_host_ms_;
  double total_gpu_ms_;
};

cudaError_t profile_cuda_section(CudaProfileSession* session,
                                 const char* label,
                                 const std::function<cudaError_t()>& fn);

}  // namespace ora_gpu
