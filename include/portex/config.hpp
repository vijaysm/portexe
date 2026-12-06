// portex: portable executors for hybrid CPU/GPU scientific codes.
// SPDX-License-Identifier: BSD-3-Clause
//
// Build configuration. Backends are selected by the build system through
// compile definitions applied uniformly to every translation unit that
// links portex::portex:
//
//   PORTEX_ENABLE_CUDA    NVIDIA device backend (CUDA runtime API)
//   PORTEX_ENABLE_HIP     AMD device backend (HIP runtime API)
//   PORTEX_ENABLE_OPENMP  OpenMP threading for host executors
//   PORTEX_ENABLE_MPI     MPI helpers (device binding, halo exchange)
//   PORTEX_BOUNDS_CHECK   bounds checks in View::operator[] (debug)
//
// Exactly zero or one device backend may be enabled per build. This mirrors
// the Kokkos model and keeps compile times short: no translation unit is
// ever compiled for two GPU vendors.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(PORTEX_ENABLE_CUDA) && defined(PORTEX_ENABLE_HIP)
#error "portex: enable at most one device backend (CUDA or HIP) per build"
#endif

#if defined(PORTEX_ENABLE_CUDA) || defined(PORTEX_ENABLE_HIP)
#define PORTEX_HAS_GPU 1
#else
#define PORTEX_HAS_GPU 0
#endif

// PORTEX_DEVICE_COMPILE is 1 when the current translation unit is compiled
// by a device capable compiler (nvcc, clang CUDA, hipcc/amdclang). Only such
// translation units can launch kernels; plain C++ translation units can still
// allocate, copy and synchronize through the runtime API.
#if (defined(PORTEX_ENABLE_CUDA) && defined(__CUDACC__)) || \
    (defined(PORTEX_ENABLE_HIP) && defined(__HIPCC__))
#define PORTEX_DEVICE_COMPILE 1
#define PORTEX_HOST_DEVICE __host__ __device__
#else
#define PORTEX_DEVICE_COMPILE 0
#define PORTEX_HOST_DEVICE
#endif

// True only inside the device compilation pass of a device translation unit.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define PORTEX_DEVICE_PASS 1
#else
#define PORTEX_DEVICE_PASS 0
#endif

#define PORTEX_INLINE PORTEX_HOST_DEVICE inline

// Lambda for parallel_for / parallel_reduce bodies. Captures by value.
// Never use it inside a member function that touches members: [=] captures
// `this`, a host pointer, which is invalid on the device. Copy views into
// locals first (see DESIGN.md, "Lambda capture rules").
#define PORTEX_LAMBDA [=] PORTEX_HOST_DEVICE

// OpenMP consistency check (host pass only). Mixing OpenMP and non OpenMP
// translation units would give different bodies for the same inline
// templates, which is an ODR violation. Fail loudly instead.
#if defined(PORTEX_ENABLE_OPENMP) && !defined(_OPENMP) && !PORTEX_DEVICE_PASS
#error "portex: PORTEX_ENABLE_OPENMP is defined but this translation unit is not compiled with OpenMP"
#endif

#if defined(PORTEX_ENABLE_OPENMP) && defined(_OPENMP)
#define PORTEX_HAS_OPENMP 1
#else
#define PORTEX_HAS_OPENMP 0
#endif

namespace portex {

// Signed 64 bit loop index everywhere: meshes beyond 2^31 entries per rank
// are realistic at scale and signed indices keep OpenMP loops well defined.
using index_t = std::int64_t;

inline constexpr int version_major = 0;
inline constexpr int version_minor = 3;
inline constexpr int version_patch = 0;

}  // namespace portex
