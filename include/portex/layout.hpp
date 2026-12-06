// SPDX-License-Identifier: BSD-3-Clause
//
// Dense matrix layouts and MatrixView.
//
// An entity block (coordinates, multi component fields) is a dense
// rows-by-cols matrix with one row per entity:
//
//   LayoutRight (row major):    (i, j) -> i * cols + j
//       coordinates stored interleaved:  x0 y0 z0 x1 y1 z1 ...
//   LayoutLeft  (column major): (i, j) -> j * rows + i
//       coordinates stored strided:      x0 x1 ... y0 y1 ... z0 z1 ...
//
// Code indexes through MatrixView::operator()(i, j) and never assumes a
// layout, so the storage order can be chosen per memory space: interleaved
// on the host (what MOAB, VTK and the text format use) and, by default,
// column major on GPUs, where consecutive threads then read consecutive
// addresses for every component. The layout is a template argument, so the
// choice costs nothing at run time and can be benchmarked per kernel.
#pragma once

#include <type_traits>

#include "array.hpp"
#include "config.hpp"
#include "error.hpp"

namespace portex {

struct LayoutRight {
  static constexpr const char* name = "LayoutRight";
  PORTEX_INLINE static index_t offset(index_t i, index_t j, index_t /*rows*/, index_t cols) {
    return i * cols + j;
  }
};

struct LayoutLeft {
  static constexpr const char* name = "LayoutLeft";
  PORTEX_INLINE static index_t offset(index_t i, index_t j, index_t rows, index_t /*cols*/) {
    return j * rows + i;
  }
};

// Default device side layout of DualMatrix (and so of Mesh): column major
// for GPU builds, row major otherwise. Override with the template argument.
#if PORTEX_HAS_GPU
using DefaultDeviceLayout = LayoutLeft;
#else
using DefaultDeviceLayout = LayoutRight;
#endif

template <class T, class Layout>
struct MatrixView {
  using layout_type = Layout;
  T* ptr = nullptr;
  index_t rows = 0, cols = 0;

  PORTEX_INLINE T& operator()(index_t i, index_t j) const {
    PORTEX_ASSERT(i >= 0 && i < rows && j >= 0 && j < cols);
    return ptr[Layout::offset(i, j, rows, cols)];
  }
  PORTEX_INLINE T* data() const { return ptr; }
  PORTEX_INLINE index_t size() const { return rows * cols; }

  // The underlying storage as a flat vector, in storage order. For a single
  // column matrix (a scalar field) this is simply the vector of values,
  // identical for both layouts.
  PORTEX_INLINE View<T> storage() const { return View<T>{ptr, rows * cols}; }
  // Scalar field access: requires cols == 1 (checked on the host).
  View<T> vec() const {
    PORTEX_REQUIRE(cols == 1, "vec() needs a single column matrix, this one has " << cols << " columns");
    return View<T>{ptr, rows};
  }

  template <class U = T,
            std::enable_if_t<!std::is_const<U>::value && std::is_same<U, T>::value, int> = 0>
  PORTEX_INLINE operator MatrixView<const U, Layout>() const {
    return MatrixView<const U, Layout>{ptr, rows, cols};
  }
};

}  // namespace portex
