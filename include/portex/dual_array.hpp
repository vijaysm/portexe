// SPDX-License-Identifier: BSD-3-Clause
//
// DualArray<T>: a host copy and a device copy of the same logical array with
// explicit modification flags (same idea as Kokkos::DualView).
//
//   write on host   ->  modify_host()    ->  sync_device() copies host->device
//   write on device ->  modify_device()  ->  sync_host()   copies device->host
//
// sync_* only copies when the other side was marked modified, so repeated
// syncs are free. Marking both sides modified is a data race in the program
// and throws instead of silently dropping one side.
//
// When the device executor lives in host memory (CPU only node, see
// make_default_device_executor) both sides alias one buffer and syncs are
// no-ops.
#pragma once

#include <memory>

#include "array.hpp"

namespace portex {

template <class T>
class DualArray {
 public:
  DualArray() = default;
  DualArray(std::shared_ptr<Executor> host, std::shared_ptr<Executor> device, index_t n)
      : dev_exec_(std::move(device)) {
    PORTEX_REQUIRE(host && host->memory_space() == MemorySpace::Host,
                   "DualArray: first executor must be a host executor");
    PORTEX_REQUIRE(dev_exec_ != nullptr, "DualArray: null device executor");
    host_ = Array<T>(std::move(host), n);
    aliased_ = dev_exec_->memory_space() == MemorySpace::Host;
    if (!aliased_) dev_ = Array<T>(dev_exec_, n);
  }

  index_t size() const noexcept { return host_.size(); }
  bool aliased() const noexcept { return aliased_; }

  Array<T>& host() noexcept { return host_; }
  const Array<T>& host() const noexcept { return host_; }
  Array<T>& device() noexcept { return aliased_ ? host_ : dev_; }
  const Array<T>& device() const noexcept { return aliased_ ? host_ : dev_; }
  const std::shared_ptr<Executor>& host_executor() const noexcept { return host_.executor(); }
  const std::shared_ptr<Executor>& device_executor() const noexcept { return dev_exec_; }

  View<T> host_view() noexcept { return host_.view(); }
  View<const T> host_view() const noexcept { return host_.view(); }
  View<T> device_view() noexcept { return device().view(); }
  View<const T> device_view() const noexcept { return device().view(); }

  void modify_host() {
    if (aliased_) return;
    PORTEX_REQUIRE(!mod_device_,
                   "DualArray: host marked modified while device holds unsynchronized changes");
    mod_host_ = true;
  }
  void modify_device() {
    if (aliased_) return;
    PORTEX_REQUIRE(!mod_host_,
                   "DualArray: device marked modified while host holds unsynchronized changes");
    mod_device_ = true;
  }
  bool need_sync_device() const noexcept { return mod_host_; }
  bool need_sync_host() const noexcept { return mod_device_; }
  void clear_sync_state() noexcept { mod_host_ = mod_device_ = false; }

  // With Sync::Async the flag is cleared immediately; the data is usable on
  // the destination once the device executor has been synchronized.
  void sync_device(Sync s = Sync::Blocking) {
    if (!mod_host_) return;
    dev_.copy_from(host_, s);
    mod_host_ = false;
  }
  void sync_host(Sync s = Sync::Blocking) {
    if (!mod_device_) return;
    host_.copy_from(dev_, s);
    mod_device_ = false;
  }

 private:
  std::shared_ptr<Executor> dev_exec_;
  Array<T> host_;
  Array<T> dev_;
  bool aliased_ = true;
  bool mod_host_ = false;
  bool mod_device_ = false;
};

}  // namespace portex
