// SPDX-License-Identifier: BSD-3-Clause
//
// Execution dispatch:
//
//   parallel_for(exec, begin, end, f)           f(index_t i)
//   parallel_reduce_sum<T>(exec, begin, end, f)  f(index_t i, T& acc)
//
// Bodies are written once with PORTEX_LAMBDA and run on whichever executor
// is passed at run time:
//
//   Serial, EmulatedDevice : sequential host loop
//   OpenMP                 : static schedule host loop
//   Cuda, Hip              : grid stride kernel on the executor's stream
//
// GPU launches are asynchronous with respect to the host (stream ordered);
// call exec.synchronize() or a Blocking copy before reading results on the
// host. parallel_reduce_sum always returns a completed value.
//
// Reproducibility: reductions are deterministic run to run for a fixed
// (backend, n, OpenMP thread count). They are not bitwise identical across
// backends, because the summation order differs.
#pragma once

#include <type_traits>
#include <vector>

#include "array.hpp"
#include "config.hpp"
#include "error.hpp"
#include "executor.hpp"

#if PORTEX_HAS_OPENMP
#include <omp.h>
#endif

namespace portex {

namespace detail {

inline constexpr int kBlock = 256;              // threads per block (power of 2)
inline constexpr index_t kMaxGrid = 65536;      // grid stride beyond this
inline constexpr index_t kMaxReduceBlocks = 1024;
inline constexpr index_t kOmpMinWork = 4096;    // below this, stay serial

inline index_t grid_size(index_t n, index_t cap) {
  const index_t g = (n + kBlock - 1) / kBlock;
  return g < 1 ? 1 : (g > cap ? cap : g);
}

#if PORTEX_DEVICE_COMPILE
template <class F>
__global__ void for_kernel(index_t begin, index_t end, F f) {
  const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
  for (index_t i = begin + static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
       i += stride)
    f(i);
}

template <class T>
__device__ inline void block_tree_sum(T* s) {
  for (int w = kBlock / 2; w > 0; w >>= 1) {
    if (static_cast<int>(threadIdx.x) < w) s[threadIdx.x] += s[threadIdx.x + w];
    __syncthreads();
  }
}

// Pass 1: each block reduces a grid stride slice into partials[blockIdx.x].
template <class T, class F>
__global__ void reduce_pass1(index_t begin, index_t end, F f, T* partials) {
  __shared__ T s[kBlock];
  T acc = T(0);
  const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
  for (index_t i = begin + static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
       i += stride)
    f(i, acc);
  s[threadIdx.x] = acc;
  __syncthreads();
  block_tree_sum(s);
  if (threadIdx.x == 0) partials[blockIdx.x] = s[0];
}

// Pass 2: one block reduces the partials in a fixed order (deterministic,
// and avoids floating point atomics entirely).
template <class T>
__global__ void reduce_pass2(index_t nparts, const T* partials, T* out) {
  __shared__ T s[kBlock];
  T acc = T(0);
  for (index_t i = threadIdx.x; i < nparts; i += kBlock) acc += partials[i];
  s[threadIdx.x] = acc;
  __syncthreads();
  block_tree_sum(s);
  if (threadIdx.x == 0) *out = s[0];
}

inline void check_launch(const char* what) {
  const auto err = PORTEX_GPU_API(GetLastError)();
  if (err != PORTEX_GPU_API(Success)) gpu::check(err, what, __FILE__, __LINE__);
}
#endif  // PORTEX_DEVICE_COMPILE

[[noreturn]] inline void no_device_compiler(const Executor& exec) {
  detail::raise(__FILE__, __LINE__,
                "kernel launch on " + exec.name() +
                    " from a translation unit not compiled as CUDA/HIP; mark the source with "
                    "portex_device_sources() in CMake");
}

}  // namespace detail

template <class F>
void parallel_for(const Executor& exec, index_t begin, index_t end, const F& f) {
  if (end <= begin) return;
  switch (exec.backend()) {
    case Backend::Serial:
    case Backend::EmulatedDevice:
      for (index_t i = begin; i < end; ++i) f(i);
      return;
    case Backend::OpenMP:
#if PORTEX_HAS_OPENMP
#pragma omp parallel for schedule(static) if (end - begin >= detail::kOmpMinWork)
      for (index_t i = begin; i < end; ++i) f(i);
#else
      for (index_t i = begin; i < end; ++i) f(i);
#endif
      return;
    case Backend::Cuda:
    case Backend::Hip: {
#if PORTEX_DEVICE_COMPILE
      const auto& d = static_cast<const DeviceExecutor&>(exec);
      gpu::DeviceGuard guard(d.device_id());
      const index_t grid = detail::grid_size(end - begin, detail::kMaxGrid);
      detail::for_kernel<<<static_cast<unsigned>(grid), detail::kBlock, 0, d.stream()>>>(begin, end, f);
      detail::check_launch("parallel_for kernel launch");
      return;
#else
      detail::no_device_compiler(exec);
#endif
    }
  }
}

template <class F>
void parallel_for(const Executor& exec, index_t n, const F& f) {
  parallel_for(exec, index_t(0), n, f);
}

template <class T, class F>
T parallel_reduce_sum(const Executor& exec, index_t begin, index_t end, const F& f) {
  static_assert(std::is_arithmetic<T>::value, "parallel_reduce_sum supports arithmetic types");
  if (end <= begin) return T(0);
  switch (exec.backend()) {
    case Backend::Serial:
    case Backend::EmulatedDevice: {
      T acc = T(0);
      for (index_t i = begin; i < end; ++i) f(i, acc);
      return acc;
    }
    case Backend::OpenMP: {
#if PORTEX_HAS_OPENMP
      // Per thread partials combined in thread order: deterministic for a
      // fixed team size (static schedule assignment is deterministic).
      std::vector<T> part(static_cast<std::size_t>(omp_get_max_threads()), T(0));
#pragma omp parallel if (end - begin >= detail::kOmpMinWork)
      {
        T acc = T(0);
#pragma omp for schedule(static)
        for (index_t i = begin; i < end; ++i) f(i, acc);
        part[static_cast<std::size_t>(omp_get_thread_num())] = acc;
      }
      T total = T(0);
      for (const T& p : part) total += p;
      return total;
#else
      T acc = T(0);
      for (index_t i = begin; i < end; ++i) f(i, acc);
      return acc;
#endif
    }
    case Backend::Cuda:
    case Backend::Hip: {
#if PORTEX_DEVICE_COMPILE
      const auto& d = static_cast<const DeviceExecutor&>(exec);
      gpu::DeviceGuard guard(d.device_id());
      const index_t nblocks = detail::grid_size(end - begin, detail::kMaxReduceBlocks);
      // scratch() is non const: executors are logically mutable resources.
      T* buf = static_cast<T*>(const_cast<Executor&>(exec).scratch(sizeof(T) * (nblocks + 1)));
      detail::reduce_pass1<T><<<static_cast<unsigned>(nblocks), detail::kBlock, 0, d.stream()>>>(
          begin, end, f, buf);
      detail::check_launch("parallel_reduce_sum pass 1");
      detail::reduce_pass2<T><<<1, detail::kBlock, 0, d.stream()>>>(nblocks, buf, buf + nblocks);
      detail::check_launch("parallel_reduce_sum pass 2");
      T result{};
      HostExecutor host(false);
      copy_bytes(host, &result, exec, buf + nblocks, sizeof(T), Sync::Blocking);
      return result;
#else
      detail::no_device_compiler(exec);
#endif
    }
  }
  return T(0);
}

template <class T, class F>
T parallel_reduce_sum(const Executor& exec, index_t n, const F& f) {
  return parallel_reduce_sum<T>(exec, index_t(0), n, f);
}

// ------------------------------------------------------ transform_reduce --
// result = op(...op(op(init, f(begin)), f(begin+1))..., f(end-1)), with the
// grouping chosen by the backend. `op` must be associative and commutative
// and `init` its identity (0 for Sum, +inf/max for Min, -inf/lowest for Max).
// T may be any trivially copyable aggregate (e.g. a bounding box struct).
// Deterministic run to run under the same conditions as parallel_reduce_sum.
template <class T>
struct Sum {
  PORTEX_INLINE T operator()(const T& a, const T& b) const { return a + b; }
};
template <class T>
struct Min {
  PORTEX_INLINE T operator()(const T& a, const T& b) const { return b < a ? b : a; }
};
template <class T>
struct Max {
  PORTEX_INLINE T operator()(const T& a, const T& b) const { return a < b ? b : a; }
};

namespace detail {
#if PORTEX_DEVICE_COMPILE
template <class T, class Op>
__device__ inline void block_tree(T* s, const Op& op) {
  for (int w = kBlock / 2; w > 0; w >>= 1) {
    if (static_cast<int>(threadIdx.x) < w) s[threadIdx.x] = op(s[threadIdx.x], s[threadIdx.x + w]);
    __syncthreads();
  }
}

template <class T, class Op, class F>
__global__ void treduce_pass1(index_t begin, index_t end, T init, Op op, F f, T* partials) {
  __shared__ T s[kBlock];
  T acc = init;
  const index_t stride = static_cast<index_t>(blockDim.x) * gridDim.x;
  for (index_t i = begin + static_cast<index_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < end;
       i += stride)
    acc = op(acc, f(i));
  s[threadIdx.x] = acc;
  __syncthreads();
  block_tree(s, op);
  if (threadIdx.x == 0) partials[blockIdx.x] = s[0];
}

template <class T, class Op>
__global__ void treduce_pass2(index_t nparts, const T* partials, T init, Op op, T* out) {
  __shared__ T s[kBlock];
  T acc = init;
  for (index_t i = threadIdx.x; i < nparts; i += kBlock) acc = op(acc, partials[i]);
  s[threadIdx.x] = acc;
  __syncthreads();
  block_tree(s, op);
  if (threadIdx.x == 0) *out = s[0];
}
#endif
}  // namespace detail

template <class T, class Op, class F>
T transform_reduce(const Executor& exec, index_t begin, index_t end, T init, Op op, const F& f) {
  static_assert(std::is_trivially_copyable<T>::value && std::is_trivially_default_constructible<T>::value,
                "transform_reduce needs a trivially copyable, trivially constructible T");
  if (end <= begin) return init;
  switch (exec.backend()) {
    case Backend::Serial:
    case Backend::EmulatedDevice: {
      T acc = init;
      for (index_t i = begin; i < end; ++i) acc = op(acc, f(i));
      return acc;
    }
    case Backend::OpenMP: {
#if PORTEX_HAS_OPENMP
      std::vector<T> part(static_cast<std::size_t>(omp_get_max_threads()), init);
#pragma omp parallel if (end - begin >= detail::kOmpMinWork)
      {
        T acc = init;
#pragma omp for schedule(static)
        for (index_t i = begin; i < end; ++i) acc = op(acc, f(i));
        part[static_cast<std::size_t>(omp_get_thread_num())] = acc;
      }
      T total = init;
      for (const T& p : part) total = op(total, p);
      return total;
#else
      T acc = init;
      for (index_t i = begin; i < end; ++i) acc = op(acc, f(i));
      return acc;
#endif
    }
    case Backend::Cuda:
    case Backend::Hip: {
#if PORTEX_DEVICE_COMPILE
      const auto& d = static_cast<const DeviceExecutor&>(exec);
      gpu::DeviceGuard guard(d.device_id());
      const index_t nblocks = detail::grid_size(end - begin, detail::kMaxReduceBlocks);
      T* buf = static_cast<T*>(const_cast<Executor&>(exec).scratch(sizeof(T) * (nblocks + 1)));
      detail::treduce_pass1<T><<<static_cast<unsigned>(nblocks), detail::kBlock, 0, d.stream()>>>(
          begin, end, init, op, f, buf);
      detail::check_launch("transform_reduce pass 1");
      detail::treduce_pass2<T><<<1, detail::kBlock, 0, d.stream()>>>(nblocks, buf, init, op, buf + nblocks);
      detail::check_launch("transform_reduce pass 2");
      T result = init;
      HostExecutor host(false);
      copy_bytes(host, &result, exec, buf + nblocks, sizeof(T), Sync::Blocking);
      return result;
#else
      detail::no_device_compiler(exec);
#endif
    }
  }
  return init;
}

template <class T, class Op, class F>
T transform_reduce(const Executor& exec, index_t n, T init, Op op, const F& f) {
  return transform_reduce<T>(exec, index_t(0), n, init, op, f);
}

// Fill a view with a value on the given executor.
template <class T>
void fill(const Executor& exec, View<T> v, T value) {
  parallel_for(exec, v.size(), PORTEX_LAMBDA(index_t i) { v[i] = value; });
}

}  // namespace portex
