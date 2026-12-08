// SPDX-License-Identifier: BSD-3-Clause
//
// Thin aliasing layer over the CUDA and HIP runtime APIs. Only names whose
// CUDA and HIP spellings differ solely by the cuda/hip prefix go through
// PORTEX_GPU_API; the few that differ otherwise (pinned host allocation)
// are spelled out per backend.
#pragma once

#include "config.hpp"

#if PORTEX_HAS_GPU

#include <cstdio>
#include <sstream>
#include <string>

#include "error.hpp"

#if defined(PORTEX_ENABLE_CUDA)
#include <cuda_runtime.h>
#define PORTEX_GPU_API(name) cuda##name
#elif defined(PORTEX_ENABLE_HIP)
#include <hip/hip_runtime.h>
#define PORTEX_GPU_API(name) hip##name
#endif

namespace portex {
namespace gpu {

using stream_t = PORTEX_GPU_API(Stream_t);
using error_t = PORTEX_GPU_API(Error_t);

inline void check(error_t err, const char* expr, const char* file, int line) {
  if (err != PORTEX_GPU_API(Success)) {
    std::ostringstream os;
    os << expr << " returned " << static_cast<int>(err) << " ("
       << PORTEX_GPU_API(GetErrorString)(err) << ")";
    ::portex::detail::raise(file, line, os.str());
  }
}

// Number of visible devices; 0 when there is no driver or no device.
inline int device_count() noexcept {
  int n = 0;
  if (PORTEX_GPU_API(GetDeviceCount)(&n) != PORTEX_GPU_API(Success)) {
    (void)PORTEX_GPU_API(GetLastError)();  // clear the error state
    return 0;
  }
  return n;
}

// PCI bus id of a visible device, e.g. "0000:CA:00.0". Identifies the
// physical GPU when a launcher renumbers the visible devices per rank.
inline std::string pci_bus_id(int device) {
  char buf[64] = {0};
  check(PORTEX_GPU_API(DeviceGetPCIBusId)(buf, static_cast<int>(sizeof buf), device), "DeviceGetPCIBusId", __FILE__,
        __LINE__);
  return std::string(buf);
}

inline error_t host_alloc_pinned(void** p, std::size_t bytes) {
#if defined(PORTEX_ENABLE_CUDA)
  return cudaMallocHost(p, bytes);
#else
  return hipHostMalloc(p, bytes, hipHostMallocDefault);
#endif
}

inline error_t host_free_pinned(void* p) {
#if defined(PORTEX_ENABLE_CUDA)
  return cudaFreeHost(p);
#else
  return hipHostFree(p);
#endif
}

// Selects a device for the lifetime of the guard and restores the previous
// one afterwards, so portex never leaks a cudaSetDevice into user code.
class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    check(PORTEX_GPU_API(GetDevice)(&prev_), "GetDevice", __FILE__, __LINE__);
    if (prev_ != device) {
      check(PORTEX_GPU_API(SetDevice)(device), "SetDevice", __FILE__, __LINE__);
      changed_ = true;
    }
  }
  ~DeviceGuard() {
    if (changed_) (void)PORTEX_GPU_API(SetDevice)(prev_);
  }
  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int prev_ = 0;
  bool changed_ = false;
};

}  // namespace gpu
}  // namespace portex

#define PORTEX_GPU_CHECK(expr) ::portex::gpu::check((expr), #expr, __FILE__, __LINE__)

#endif  // PORTEX_HAS_GPU
