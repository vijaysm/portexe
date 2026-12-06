// SPDX-License-Identifier: BSD-3-Clause
//
// DualMatrix<T, DeviceLayout, HostLayout>: a rows-by-cols matrix with a host
// copy and a device copy, each in its own layout, and DualArray style
// modification flags.
//
//   host side   : HostLayout (default LayoutRight, interleaved rows)
//   device side : DeviceLayout (default DefaultDeviceLayout)
//
// sync_device()/sync_host() copy only when the other side was marked
// modified. When the two layouts differ the copy goes through a host staging
// buffer and a host side transpose (parallel over rows with the host
// executor), so DualMatrix stays usable from plain C++ translation units; in
// that case syncs are always blocking. When the device executor lives in host
// memory and the layouts are equal, both sides alias one buffer.
#pragma once

#include <memory>

#include "array.hpp"
#include "layout.hpp"
#include "parallel.hpp"

namespace portex {

// dst(i, j) = src(i, j) for host accessible views of any two layouts.
template <class T, class LD, class LS>
void copy_matrix_host(const Executor& host, MatrixView<T, LD> dst, MatrixView<const T, LS> src) {
  PORTEX_REQUIRE(dst.rows == src.rows && dst.cols == src.cols, "matrix shape mismatch");
  const index_t cols = src.cols;
  parallel_for(host, src.rows, PORTEX_LAMBDA(index_t i) {
    for (index_t j = 0; j < cols; ++j) dst(i, j) = src(i, j);
  });
}

template <class T, class DeviceLayout = DefaultDeviceLayout, class HostLayout = LayoutRight>
class DualMatrix {
 public:
  using value_type = T;
  using device_layout = DeviceLayout;
  using host_layout = HostLayout;
  static constexpr bool same_layout = std::is_same<DeviceLayout, HostLayout>::value;

  DualMatrix() = default;
  DualMatrix(std::shared_ptr<Executor> host, std::shared_ptr<Executor> device, index_t rows, index_t cols)
      : dev_exec_(std::move(device)), rows_(rows), cols_(cols) {
    PORTEX_REQUIRE(host && host->memory_space() == MemorySpace::Host,
                   "DualMatrix: first executor must be a host executor");
    PORTEX_REQUIRE(dev_exec_ != nullptr, "DualMatrix: null device executor");
    PORTEX_REQUIRE(rows >= 0 && cols >= 1, "DualMatrix: bad shape " << rows << "x" << cols);
    host_ = Array<T>(std::move(host), rows * cols);
    // A single column has the same storage in every layout.
    aliased_ = dev_exec_->memory_space() == MemorySpace::Host && (same_layout || cols == 1);
    if (!aliased_) dev_ = Array<T>(dev_exec_, rows * cols);
  }

  index_t rows() const noexcept { return rows_; }
  index_t cols() const noexcept { return cols_; }
  index_t size() const noexcept { return rows_ * cols_; }
  bool aliased() const noexcept { return aliased_; }
  // True when host and device storage orders differ (sync transposes).
  bool transposes() const noexcept { return !same_layout && cols_ > 1; }

  const std::shared_ptr<Executor>& host_executor() const noexcept { return host_.executor(); }
  const std::shared_ptr<Executor>& device_executor() const noexcept { return dev_exec_; }
  Array<T>& host_storage() noexcept { return host_; }
  Array<T>& device_storage() noexcept { return aliased_ ? host_ : dev_; }

  MatrixView<T, HostLayout> host_view() noexcept { return {host_.data(), rows_, cols_}; }
  MatrixView<const T, HostLayout> host_view() const noexcept { return {host_.data(), rows_, cols_}; }
  MatrixView<T, DeviceLayout> device_view() noexcept { return {device_storage().data(), rows_, cols_}; }
  MatrixView<const T, DeviceLayout> device_view() const noexcept {
    return {(aliased_ ? host_ : dev_).data(), rows_, cols_};
  }

  void modify_host() {
    if (aliased_) return;
    PORTEX_REQUIRE(!mod_device_,
                   "DualMatrix: host marked modified while device holds unsynchronized changes");
    mod_host_ = true;
  }
  void modify_device() {
    if (aliased_) return;
    PORTEX_REQUIRE(!mod_host_,
                   "DualMatrix: device marked modified while host holds unsynchronized changes");
    mod_device_ = true;
  }
  bool need_sync_device() const noexcept { return mod_host_; }
  bool need_sync_host() const noexcept { return mod_device_; }
  void clear_sync_state() noexcept { mod_host_ = mod_device_ = false; }

  void sync_device(Sync s = Sync::Blocking) {
    if (!mod_host_) return;
    if (!transposes()) {
      dev_.copy_from(host_, s);
    } else {
      ensure_staging();
      MatrixView<T, DeviceLayout> st{staging_.data(), rows_, cols_};
      copy_matrix_host<T, DeviceLayout, HostLayout>(*host_.executor(), st, host_view());
      dev_.copy_from(staging_, Sync::Blocking);
    }
    mod_host_ = false;
  }

  void sync_host(Sync s = Sync::Blocking) {
    if (!mod_device_) return;
    if (!transposes()) {
      host_.copy_from(dev_, s);
    } else {
      ensure_staging();
      staging_.copy_from(dev_, Sync::Blocking);
      MatrixView<const T, DeviceLayout> st{staging_.data(), rows_, cols_};
      copy_matrix_host<T, HostLayout, DeviceLayout>(*host_.executor(), host_view(), st);
    }
    mod_device_ = false;
  }

 private:
  void ensure_staging() {
    if (staging_.size() != rows_ * cols_) staging_ = Array<T>(host_.executor(), rows_ * cols_);
  }

  std::shared_ptr<Executor> dev_exec_;
  index_t rows_ = 0, cols_ = 1;
  Array<T> host_, dev_, staging_;  // staging: host memory in device layout
  bool aliased_ = true;
  bool mod_host_ = false;
  bool mod_device_ = false;
};

}  // namespace portex
