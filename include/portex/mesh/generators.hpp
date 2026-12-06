// SPDX-License-Identifier: BSD-3-Clause
//
// Structured test meshes, built on the host (marked host modified).
//
// make_strip_partition(nx, ny, rank, nranks): an nx-by-ny vertex grid of
// quads on [0,1]^2, partitioned into horizontal strips of rows. Rank r owns
// rows [r*ny/P, (r+1)*ny/P) and additionally holds one ghost row on each
// side (when it exists), together with every quad between two local rows.
// Global vertex id = j*nx + i. With nranks = 1 this is the full serial mesh,
// which makes partition independence easy to test.
#pragma once

#include "mesh.hpp"

namespace portex {
namespace gen {

inline index_t strip_row_begin(index_t ny, int rank, int nranks) {
  return static_cast<index_t>(rank) * ny / nranks;
}

inline int strip_row_owner(index_t j, index_t ny, int nranks) {
  // Largest p with p*ny/nranks <= j; O(log P) by bisection on monotone starts.
  int lo = 0, hi = nranks - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) / 2;
    if (strip_row_begin(ny, mid, nranks) <= j) lo = mid; else hi = mid - 1;
  }
  return lo;
}

template <class Real = double, class Index = std::int32_t, class L = DefaultDeviceLayout>
Mesh<Real, Index, L> make_strip_partition(index_t nx, index_t ny, int rank, int nranks,
                                       std::shared_ptr<Executor> host, std::shared_ptr<Executor> device) {
  PORTEX_REQUIRE(nx >= 2 && ny >= 2, "grid needs at least 2x2 vertices");
  PORTEX_REQUIRE(nranks >= 1 && rank >= 0 && rank < nranks, "bad rank/nranks");
  PORTEX_REQUIRE(ny >= nranks, "need at least one row per rank (ny >= nranks)");
  const index_t r0 = strip_row_begin(ny, rank, nranks), r1 = strip_row_begin(ny, rank + 1, nranks);
  const index_t lo = r0 > 0 ? r0 - 1 : 0, hi = r1 < ny ? r1 + 1 : ny;  // local rows [lo, hi)
  const index_t rows = hi - lo, nv = rows * nx, ne = (rows - 1) * (nx - 1);

  Mesh<Real, Index, L> mesh(std::move(host), std::move(device));
  mesh.allocate(2, nv, ne, 4 * ne);
  const auto hv = mesh.host_view();
  auto gid = mesh.global_id().host_view();
  auto own = mesh.owner().host_view();
  for (index_t j = lo; j < hi; ++j) {
    const int o = strip_row_owner(j, ny, nranks);
    for (index_t i = 0; i < nx; ++i) {
      const index_t v = (j - lo) * nx + i;
      hv.set_point(v, {static_cast<Real>(i) / static_cast<Real>(nx - 1),
                       static_cast<Real>(j) / static_cast<Real>(ny - 1), Real(0)});
      gid[v] = j * nx + i;
      own[v] = o;
    }
  }
  auto off = mesh.offsets().host_view();
  auto c = mesh.connectivity().host_view();
  index_t e = 0;
  for (index_t j = 0; j + 1 < rows; ++j)
    for (index_t i = 0; i + 1 < nx; ++i, ++e) {
      const index_t a = j * nx + i;
      c[4 * e] = static_cast<Index>(a);
      c[4 * e + 1] = static_cast<Index>(a + 1);
      c[4 * e + 2] = static_cast<Index>(a + nx + 1);
      c[4 * e + 3] = static_cast<Index>(a + nx);
      off[e + 1] = static_cast<Index>(4 * (e + 1));
    }
  mesh.mark_all_host_modified();
  return mesh;
}

}  // namespace gen
}  // namespace portex
