// SPDX-License-Identifier: BSD-3-Clause
//
// Executors own a memory space and an execution resource:
//
//   HostExecutor            serial or OpenMP, pageable or pinned memory
//   DeviceExecutor          one GPU + one non blocking stream (CUDA or HIP)
//   EmulatedDeviceExecutor  host memory that is *treated* as device memory;
//                           lets CPU only CI exercise every host/device
//                           synchronization path (dirty flags, staging)
//
// Threading contract: an executor is not thread safe. Use one executor per
// host thread (typically one per MPI rank).
#pragma once

#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>

#include "config.hpp"
#include "error.hpp"
#include "gpu_runtime.hpp"

namespace portex {

enum class MemorySpace : int { Host, Device };
enum class Backend : int { Serial, OpenMP, Cuda, Hip, EmulatedDevice };

inline const char* to_string(Backend b) noexcept {
  switch (b) {
    case Backend::Serial: return "Serial";
    case Backend::OpenMP: return "OpenMP";
    case Backend::Cuda: return "Cuda";
    case Backend::Hip: return "Hip";
    case Backend::EmulatedDevice: return "EmulatedDevice";
  }
  return "Unknown";
}

// Ordering semantics of copies:
//  Blocking: on return the copy has completed and it was ordered after all
//            work previously submitted to both executors.
//  Async:    enqueued on the stream of the GPU side (if any) and ordered only
//            after earlier work on that stream. Host buffers involved must
//            stay alive and unmodified until that executor is synchronized.
enum class Sync : int { Blocking, Async };

namespace detail {
inline constexpr std::size_t kHostAlign = 64;  // cache line, AVX-512 friendly
inline std::size_t round_up(std::size_t n, std::size_t a) { return (n + a - 1) / a * a; }
inline void* aligned_host_alloc(std::size_t bytes) {
  return ::operator new(round_up(bytes, kHostAlign), std::align_val_t{kHostAlign});
}
inline void aligned_host_free(void* p) noexcept {
  ::operator delete(p, std::align_val_t{kHostAlign});
}
}  // namespace detail

class Executor {
 public:
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;
  virtual ~Executor() = default;

  virtual Backend backend() const noexcept = 0;
  virtual MemorySpace memory_space() const noexcept = 0;
  // Can the host dereference pointers allocated by this executor?
  virtual bool host_accessible() const noexcept { return memory_space() == MemorySpace::Host; }
  virtual int device_id() const noexcept { return -1; }

  // Zero byte requests return nullptr; deallocate(nullptr) is a no-op.
  virtual void* allocate(std::size_t bytes) = 0;
  virtual void deallocate(void* p) noexcept = 0;
  // Wait for all work submitted to this executor.
  virtual void synchronize() const = 0;

  bool is_gpu() const noexcept {
    return backend() == Backend::Cuda || backend() == Backend::Hip;
  }

  std::string name() const {
    std::string s = to_string(backend());
    if (device_id() >= 0) s += ":" + std::to_string(device_id());
    return s;
  }

  // Reusable per executor scratch buffer (reductions, packing). Growing it
  // synchronizes first, so earlier asynchronous users are complete. The
  // returned pointer is valid until the next scratch() call.
  void* scratch(std::size_t bytes) {
    if (bytes > scratch_bytes_) {
      synchronize();
      deallocate(scratch_);
      scratch_ = nullptr;
      scratch_bytes_ = 0;
      const std::size_t want = bytes > 2 * scratch_bytes_ ? bytes : 2 * scratch_bytes_;
      scratch_ = allocate(want);
      scratch_bytes_ = want;
    }
    return scratch_;
  }

 protected:
  Executor() = default;
  // Derived destructors must call this while the derived object is alive.
  void release_scratch() noexcept {
    if (scratch_) deallocate(scratch_);
    scratch_ = nullptr;
    scratch_bytes_ = 0;
  }

 private:
  void* scratch_ = nullptr;
  std::size_t scratch_bytes_ = 0;
};

// ---------------------------------------------------------------- host ----
class HostExecutor final : public Executor {
 public:
  // use_openmp is ignored when portex is built without OpenMP.
  // pinned is ignored when portex is built without a GPU backend.
  explicit HostExecutor(bool use_openmp = true, bool pinned = false)
      : openmp_(use_openmp && PORTEX_HAS_OPENMP), pinned_(pinned && PORTEX_HAS_GPU) {}
  ~HostExecutor() override { release_scratch(); }

  Backend backend() const noexcept override { return openmp_ ? Backend::OpenMP : Backend::Serial; }
  MemorySpace memory_space() const noexcept override { return MemorySpace::Host; }
  bool pinned() const noexcept { return pinned_; }

  void* allocate(std::size_t bytes) override {
    if (bytes == 0) return nullptr;
#if PORTEX_HAS_GPU
    if (pinned_) {
      void* p = nullptr;
      PORTEX_GPU_CHECK(gpu::host_alloc_pinned(&p, bytes));
      return p;
    }
#endif
    return detail::aligned_host_alloc(bytes);
  }

  void deallocate(void* p) noexcept override {
    if (!p) return;
#if PORTEX_HAS_GPU
    if (pinned_) {
      if (gpu::host_free_pinned(p) != PORTEX_GPU_API(Success))
        std::fprintf(stderr, "portex warning: pinned host free failed (runtime shut down?)\n");
      return;
    }
#endif
    detail::aligned_host_free(p);
  }

  void synchronize() const override {}

 private:
  bool openmp_;
  bool pinned_;
};

// ----------------------------------------------------- emulated device ----
class EmulatedDeviceExecutor final : public Executor {
 public:
  // poison fills fresh allocations with 0xA5 bytes so that a missing
  // host->device synchronization produces obviously wrong values in tests.
  explicit EmulatedDeviceExecutor(bool poison = true) : poison_(poison) {}
  ~EmulatedDeviceExecutor() override { release_scratch(); }

  Backend backend() const noexcept override { return Backend::EmulatedDevice; }
  MemorySpace memory_space() const noexcept override { return MemorySpace::Device; }
  bool host_accessible() const noexcept override { return true; }

  void* allocate(std::size_t bytes) override {
    if (bytes == 0) return nullptr;
    void* p = detail::aligned_host_alloc(bytes);
    if (poison_) std::memset(p, 0xA5, bytes);
    return p;
  }
  void deallocate(void* p) noexcept override {
    if (p) detail::aligned_host_free(p);
  }
  void synchronize() const override {}

 private:
  bool poison_;
};

// -------------------------------------------------------------- device ----
#if PORTEX_HAS_GPU
class DeviceExecutor final : public Executor {
 public:
  explicit DeviceExecutor(int device_id) : dev_(device_id) {
    const int n = gpu::device_count();
    PORTEX_REQUIRE(n > 0, "no GPU device visible to this process");
    PORTEX_REQUIRE(device_id >= 0 && device_id < n,
                   "device id " << device_id << " out of range [0," << n << ")");
    gpu::DeviceGuard g(dev_);
    PORTEX_GPU_CHECK(PORTEX_GPU_API(StreamCreateWithFlags)(&stream_, PORTEX_GPU_API(StreamNonBlocking)));
  }

  ~DeviceExecutor() override {
    release_scratch();
    // Errors are ignored: destruction may run after runtime teardown.
    if (PORTEX_GPU_API(SetDevice)(dev_) == PORTEX_GPU_API(Success)) {
      (void)PORTEX_GPU_API(StreamSynchronize)(stream_);
      (void)PORTEX_GPU_API(StreamDestroy)(stream_);
    }
  }

  Backend backend() const noexcept override {
#if defined(PORTEX_ENABLE_CUDA)
    return Backend::Cuda;
#else
    return Backend::Hip;
#endif
  }
  MemorySpace memory_space() const noexcept override { return MemorySpace::Device; }
  int device_id() const noexcept override { return dev_; }
  gpu::stream_t stream() const noexcept { return stream_; }

  void* allocate(std::size_t bytes) override {
    if (bytes == 0) return nullptr;
    gpu::DeviceGuard g(dev_);
    void* p = nullptr;
    PORTEX_GPU_CHECK(PORTEX_GPU_API(Malloc)(&p, bytes));
    return p;
  }

  void deallocate(void* p) noexcept override {
    if (!p) return;
    // Finish pending work on our stream that may still touch p.
    int prev = 0;
    (void)PORTEX_GPU_API(GetDevice)(&prev);
    (void)PORTEX_GPU_API(SetDevice)(dev_);
    (void)PORTEX_GPU_API(StreamSynchronize)(stream_);
    if (PORTEX_GPU_API(Free)(p) != PORTEX_GPU_API(Success))
      std::fprintf(stderr, "portex warning: device free failed (runtime shut down?)\n");
    (void)PORTEX_GPU_API(SetDevice)(prev);
  }

  void synchronize() const override {
    gpu::DeviceGuard g(dev_);
    PORTEX_GPU_CHECK(PORTEX_GPU_API(StreamSynchronize)(stream_));
  }

 private:
  int dev_;
  gpu::stream_t stream_{};
};
#endif

// ----------------------------------------------------------- factories ----
inline std::shared_ptr<Executor> make_host_executor(bool use_openmp = true, bool pinned = false) {
  return std::make_shared<HostExecutor>(use_openmp, pinned);
}

inline std::shared_ptr<Executor> make_emulated_device_executor(bool poison = true) {
  return std::make_shared<EmulatedDeviceExecutor>(poison);
}

// Number of usable GPUs (0 if built without a GPU backend or none visible).
inline int gpu_device_count() noexcept {
#if PORTEX_HAS_GPU
  return gpu::device_count();
#else
  return 0;
#endif
}

// PCI bus id of visible device `device_id` ("" without a GPU backend).
inline std::string gpu_pci_bus_id(int device_id) {
#if PORTEX_HAS_GPU
  return gpu::pci_bus_id(device_id);
#else
  (void)device_id;
  return std::string();
#endif
}

inline std::shared_ptr<Executor> make_gpu_executor(int device_id = 0) {
#if PORTEX_HAS_GPU
  return std::make_shared<DeviceExecutor>(device_id);
#else
  (void)device_id;
  PORTEX_REQUIRE(false, "portex was built without a GPU backend");
  return nullptr;
#endif
}

// GPU executor when one is available, otherwise a host executor. Code written
// against the (host, device) pair therefore runs unchanged on CPU only nodes;
// DualArray then aliases instead of copying.
inline std::shared_ptr<Executor> make_default_device_executor(int device_id = 0) {
  if (gpu_device_count() > device_id) return make_gpu_executor(device_id);
  return make_host_executor();
}

// --------------------------------------------------------------- copies ---
inline void copy_bytes(const Executor& dst_exec, void* dst, const Executor& src_exec,
                       const void* src, std::size_t bytes, Sync sync = Sync::Blocking) {
  if (bytes == 0 || dst == src) return;
  PORTEX_REQUIRE(dst != nullptr && src != nullptr, "copy_bytes with null pointer");
  if (sync == Sync::Blocking) {
    src_exec.synchronize();
    dst_exec.synchronize();
  }
#if PORTEX_HAS_GPU
  const bool sg = src_exec.is_gpu();
  const bool dg = dst_exec.is_gpu();
  if (sg || dg) {
    const auto& owner = static_cast<const DeviceExecutor&>(sg ? src_exec : dst_exec);
    gpu::DeviceGuard guard(owner.device_id());
    if (sg && dg && src_exec.device_id() != dst_exec.device_id()) {
      PORTEX_GPU_CHECK(PORTEX_GPU_API(MemcpyPeerAsync)(dst, dst_exec.device_id(), src,
                                                       src_exec.device_id(), bytes, owner.stream()));
    } else {
      const auto kind = sg && dg ? PORTEX_GPU_API(MemcpyDeviceToDevice)
                      : sg       ? PORTEX_GPU_API(MemcpyDeviceToHost)
                                 : PORTEX_GPU_API(MemcpyHostToDevice);
      PORTEX_GPU_CHECK(PORTEX_GPU_API(MemcpyAsync)(dst, src, bytes, kind, owner.stream()));
    }
    if (sync == Sync::Blocking) owner.synchronize();
    return;
  }
#endif
  // Both sides host accessible (host, pinned host, emulated device).
  std::memcpy(dst, src, bytes);
}

}  // namespace portex
