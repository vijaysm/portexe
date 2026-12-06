// SPDX-License-Identifier: BSD-3-Clause
//
// View<T>:  non owning (pointer, size) pair; trivially copyable, so it is
//           captured by value into kernels.
// Array<T>: owning, move only buffer bound to one executor.
#pragma once

#include <memory>
#include <type_traits>
#include <utility>

#include "config.hpp"
#include "error.hpp"
#include "executor.hpp"

namespace portex {

template <class T>
struct View {
  T* ptr = nullptr;
  index_t n = 0;

  PORTEX_INLINE T& operator[](index_t i) const {
    PORTEX_ASSERT(i >= 0 && i < n);
    return ptr[i];
  }
  PORTEX_INLINE T* data() const { return ptr; }
  PORTEX_INLINE index_t size() const { return n; }
  // Implicit View<T> -> View<const T>
  template <class U = T,
            std::enable_if_t<!std::is_const<U>::value && std::is_same<U, T>::value, int> = 0>
  PORTEX_INLINE operator View<const U>() const { return View<const U>{ptr, n}; }
};

template <class T>
class Array {
  static_assert(std::is_trivially_copyable<T>::value,
                "portex::Array<T> requires a trivially copyable T (bytes are memcpy'd)");

 public:
  using value_type = T;

  Array() = default;
  Array(std::shared_ptr<Executor> exec, index_t n) : exec_(std::move(exec)), size_(n) {
    PORTEX_REQUIRE(exec_ != nullptr, "Array needs an executor");
    PORTEX_REQUIRE(n >= 0, "negative Array size " << n);
    data_ = static_cast<T*>(exec_->allocate(static_cast<std::size_t>(n) * sizeof(T)));
  }
  ~Array() { reset(); }

  Array(const Array&) = delete;
  Array& operator=(const Array&) = delete;
  Array(Array&& o) noexcept
      : exec_(std::move(o.exec_)), data_(std::exchange(o.data_, nullptr)), size_(std::exchange(o.size_, 0)) {}
  Array& operator=(Array&& o) noexcept {
    if (this != &o) {
      reset();
      exec_ = std::move(o.exec_);
      data_ = std::exchange(o.data_, nullptr);
      size_ = std::exchange(o.size_, 0);
    }
    return *this;
  }

  void reset() noexcept {
    if (exec_ && data_) exec_->deallocate(data_);
    data_ = nullptr;
    size_ = 0;
  }

  index_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  std::size_t bytes() const noexcept { return static_cast<std::size_t>(size_) * sizeof(T); }
  T* data() noexcept { return data_; }
  const T* data() const noexcept { return data_; }
  const std::shared_ptr<Executor>& executor() const noexcept { return exec_; }

  View<T> view() noexcept { return {data_, size_}; }
  View<const T> view() const noexcept { return {data_, size_}; }

  // Host access helpers; throw if the memory is not host accessible.
  View<T> host_view() {
    require_host();
    return view();
  }
  View<const T> host_view() const {
    require_host();
    return view();
  }

  // Deep copy into a new Array on `target` (blocking).
  Array clone(std::shared_ptr<Executor> target) const {
    Array out(std::move(target), size_);
    if (size_ > 0) copy_bytes(*out.exec_, out.data_, *exec_, data_, bytes(), Sync::Blocking);
    return out;
  }

  // Copy contents of src (same size, any executor) into this array.
  void copy_from(const Array& src, Sync sync = Sync::Blocking) {
    PORTEX_REQUIRE(src.size_ == size_, "copy_from size mismatch " << src.size_ << " vs " << size_);
    if (size_ > 0) copy_bytes(*exec_, data_, *src.exec_, src.data_, bytes(), sync);
  }

 private:
  void require_host() const {
    PORTEX_REQUIRE(!exec_ || exec_->host_accessible(),
                   "host access to memory owned by " << exec_->name());
  }

  std::shared_ptr<Executor> exec_;
  T* data_ = nullptr;
  index_t size_ = 0;
};

}  // namespace portex
