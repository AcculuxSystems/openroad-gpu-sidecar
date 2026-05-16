#include "../include/ora_cuda_profile.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace ora_gpu {

namespace {

bool env_enabled()
{
  const char* value = std::getenv("ORA_GPU_PROFILE");
  if (!value || !value[0]) {
    return false;
  }
  return std::string(value) != "0";
}

void log_device_once()
{
  static std::once_flag once;
  std::call_once(once, []() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
      return;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
      return;
    }
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    std::fprintf(stderr,
                 "[ORA_GPU_PROFILE] device=%d name=%s compute=%d.%d free_mib=%.1f total_mib=%.1f\n",
                 device,
                 prop.name,
                 prop.major,
                 prop.minor,
                 static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                 static_cast<double>(total_bytes) / (1024.0 * 1024.0));
  });
}

}  // namespace

CudaProfileSession::CudaProfileSession(const char* stage_name)
    : stage_name_(stage_name),
      enabled_(env_enabled()),
      total_host_ms_(0.0),
      total_gpu_ms_(0.0)
{
  if (enabled_) {
    log_device_once();
  }
}

CudaProfileSession::~CudaProfileSession()
{
  if (!enabled_) {
    return;
  }
  for (const auto& entry : entries_) {
    std::fprintf(stderr,
                 "[ORA_GPU_PROFILE] stage=%s kind=%s label=%s ms=%.3f\n",
                 stage_name_,
                 entry.kind.c_str(),
                 entry.label.c_str(),
                 entry.ms);
  }
  std::fprintf(stderr,
               "[ORA_GPU_PROFILE] stage=%s total_gpu_ms=%.3f total_host_ms=%.3f\n",
               stage_name_,
               total_gpu_ms_,
               total_host_ms_);
}

void CudaProfileSession::add_host_ms(const char* label, double ms)
{
  if (!enabled_) {
    return;
  }
  total_host_ms_ += ms;
  accumulate("host", label, ms);
}

void CudaProfileSession::add_gpu_ms(const char* label, float ms)
{
  if (!enabled_) {
    return;
  }
  total_gpu_ms_ += ms;
  accumulate("gpu", label, static_cast<double>(ms));
}

void CudaProfileSession::accumulate(const char* kind, const char* label, double ms)
{
  for (auto& entry : entries_) {
    if (entry.kind == kind && entry.label == label) {
      entry.ms += ms;
      return;
    }
  }
  entries_.push_back({kind, label, ms});
}

cudaError_t profile_cuda_section(CudaProfileSession* session,
                                 const char* label,
                                 const std::function<cudaError_t()>& fn)
{
  if (!session || !session->enabled()) {
    return fn();
  }

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaError_t status = cudaEventCreate(&start);
  if (status != cudaSuccess) {
    return status;
  }
  status = cudaEventCreate(&stop);
  if (status != cudaSuccess) {
    cudaEventDestroy(start);
    return status;
  }

  status = cudaEventRecord(start);
  if (status == cudaSuccess) {
    status = fn();
  }
  if (status == cudaSuccess) {
    status = cudaEventRecord(stop);
  }
  if (status == cudaSuccess) {
    status = cudaEventSynchronize(stop);
  }

  if (status == cudaSuccess) {
    float ms = 0.0f;
    cudaError_t elapsed_status = cudaEventElapsedTime(&ms, start, stop);
    if (elapsed_status != cudaSuccess) {
      status = elapsed_status;
    } else {
      session->add_gpu_ms(label, ms);
    }
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return status;
}

}  // namespace ora_gpu
