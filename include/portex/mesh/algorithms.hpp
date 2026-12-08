// SPDX-License-Identifier: BSD-3-Clause
//
// Portable mesh kernels: traversal and queries that run on
// mesh.device_executor(). All are layout generic (they read coordinates via
// MeshView::point). Inputs must be current on the device (sync_device());
// callers mark outputs they own with modify_device(). Kernels are
// asynchronous (stream ordered) unless they return a value or say otherwise.
//
// Traversal:   element -> vertex (CSR connectivity), vertex -> element
//              (build_vertex_to_element), element -> element across facets
//              (build_element_neighbors).
// Queries:     centroids, measures (length/area/volume), valence, bounding
//              box, nearest vertex to query points.
#pragma once

#include <cmath>
#include <limits>
#include <vector>

#include "mesh.hpp"

namespace portex {
namespace algo {

template <class Real>
struct Box {
  Vec3<Real> lo, hi;
};

template <class Real>
struct BoxUnion {
  PORTEX_INLINE Box<Real> operator()(const Box<Real>& a, const Box<Real>& b) const {
    Box<Real> r;
    r.lo = {a.lo.x < b.lo.x ? a.lo.x : b.lo.x, a.lo.y < b.lo.y ? a.lo.y : b.lo.y, a.lo.z < b.lo.z ? a.lo.z : b.lo.z};
    r.hi = {a.hi.x > b.hi.x ? a.hi.x : b.hi.x, a.hi.y > b.hi.y ? a.hi.y : b.hi.y, a.hi.z > b.hi.z ? a.hi.z : b.hi.z};
    return r;
  }
};

// ---------------------------------------------------------------- geometry --

// centroid(e, d) = mean of the element's vertex positions (ne x 3 matrix).
template <class Real, class Index, class L, class LC>
void element_centroids(Mesh<Real, Index, L>& mesh, MatrixView<Real, LC> centroid) {
  PORTEX_REQUIRE(centroid.rows == mesh.num_elements() && centroid.cols == 3, "centroid view shape");
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.ne, PORTEX_LAMBDA(index_t e) {
    Vec3<Real> c{0, 0, 0};
    const index_t k = m.num_nodes(e);
    for (index_t j = 0; j < k; ++j) c += m.point(m.node(e, j));
    c *= Real(1) / static_cast<Real>(k);
    centroid(e, 0) = c.x;
    centroid(e, 1) = c.y;
    centroid(e, 2) = c.z;
  });
}

// out[v] = |(x, y, z)| for each vertex.
template <class Real, class Index, class L>
void vertex_radius(Mesh<Real, Index, L>& mesh, View<Real> out) {
  PORTEX_REQUIRE(out.size() == mesh.num_vertices(), "radius view size");
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.nv, PORTEX_LAMBDA(index_t v) { out[v] = norm(m.point(v)); });
}

// Scales coordinates in place: (x, y, z) *= s.
template <class Real, class Index, class L>
void scale_coordinates(Mesh<Real, Index, L>& mesh, Real s) {
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.nv, PORTEX_LAMBDA(index_t v) { m.set_point(v, s * m.point(v)); });
}

// Translates coordinates in place: (x, y, z) += t.
template <class Real, class Index, class L>
void translate_coordinates(Mesh<Real, Index, L>& mesh, Vec3<Real> t) {
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.nv, PORTEX_LAMBDA(index_t v) { m.set_point(v, m.point(v) + t); });
}

// Element measure: length (dim 1), area (dim 2, any polygon, as the norm of
// the vector area of a fan from the first vertex: exact for planar
// polygons; for a warped polygon it is the projected area, which MOAB's
// mbsize, summing triangle areas around the vertex mean, exceeds at second
// order in the warping), volume (dim 3: tetrahedra and hexahedra in
// VTK/MOAB node order). The hex volume is that of the trilinear map,
// the integral of det J over the reference cube; det J has degree <= 2 in
// each reference coordinate, so the 2 point Gauss rule per direction is
// exact. (Splitting into tetrahedra is exact only for planar faces; on
// warped hexes the five and six tet splits are both off by up to ~10%.)
// Other 3D element types are rejected on the host before launching.
template <class Real, class Index, class L>
void element_measure(Mesh<Real, Index, L>& mesh, View<Real> out) {
  PORTEX_REQUIRE(out.size() == mesh.num_elements(), "measure view size");
  const int dim = mesh.topological_dim();
  if (dim == 3) {
    PORTEX_REQUIRE(!mesh.offsets().need_sync_host(), "offsets modified on the device; sync_host first");
    const auto off = mesh.offsets().host_view();
    for (index_t e = 0; e < mesh.num_elements(); ++e) {
      const auto k = off[e + 1] - off[e];
      PORTEX_REQUIRE(k == 4 || k == 8, "element_measure: 3D element " << e << " has " << k
                                                                      << " nodes (only tets and hexes)");
    }
  }
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.ne, PORTEX_LAMBDA(index_t e) {
    const index_t k = m.num_nodes(e);
    const Vec3<Real> p0 = m.point(m.node(e, 0));
    Real r = 0;
    if (dim == 1) {
      r = norm(m.point(m.node(e, 1)) - p0);
    } else if (dim == 2) {
      Vec3<Real> a{0, 0, 0};
      for (index_t j = 1; j + 1 < k; ++j) a += cross(m.point(m.node(e, j)) - p0, m.point(m.node(e, j + 1)) - p0);
      r = Real(0.5) * norm(a);
    } else if (k == 4) {
      const Vec3<Real> a = m.point(m.node(e, 1)) - p0, b = m.point(m.node(e, 2)) - p0, c = m.point(m.node(e, 3)) - p0;
      const Real v6 = dot(a, cross(b, c));
      r = (v6 < 0 ? -v6 : v6) / Real(6);
    } else {
      // Node j sits at reference corner (bx, by, bz) in {0,1}^3, VTK order.
      Vec3<Real> x[8];
      for (int j = 0; j < 8; ++j) x[j] = m.point(m.node(e, j)) - p0;  // shifted: less round off
      const Real g[2] = {Real(0.21132486540518711775), Real(0.78867513459481288225)};  // (1 -+ 1/sqrt 3) / 2
      Real v = 0;
      for (int q = 0; q < 8; ++q) {
        const Real u = g[q & 1], w = g[(q >> 1) & 1], s = g[q >> 2];
        Vec3<Real> du{0, 0, 0}, dw{0, 0, 0}, ds{0, 0, 0};
        for (int j = 0; j < 8; ++j) {
          const bool bx = j == 1 || j == 2 || j == 5 || j == 6, by = j == 2 || j == 3 || j == 6 || j == 7,
                     bz = j >= 4;
          const Real lu = bx ? u : 1 - u, lw = by ? w : 1 - w, ls = bz ? s : 1 - s;
          du += ((bx ? 1 : -1) * lw * ls) * x[j];
          dw += (lu * (by ? 1 : -1) * ls) * x[j];
          ds += (lu * lw * (bz ? 1 : -1)) * x[j];
        }
        v += dot(du, cross(dw, ds));
      }
      r = (v < 0 ? -v : v) / Real(8);  // equal Gauss weights 1/8 on the unit cube
    }
    out[e] = r;
  });
}

// Axis aligned bounding box of all vertices (blocking, deterministic).
template <class Real, class Index, class L>
Box<Real> bounding_box(Mesh<Real, Index, L>& mesh) {
  const Real inf = std::numeric_limits<Real>::infinity();
  const Box<Real> empty{{inf, inf, inf}, {-inf, -inf, -inf}};
  const auto m = mesh.device_view();
  return transform_reduce(*mesh.device_executor(), m.nv, empty, BoxUnion<Real>{}, PORTEX_LAMBDA(index_t v) {
    const Vec3<Real> p = m.point(v);
    return Box<Real>{p, p};
  });
}

// result[q] = index of the vertex nearest to query point q (rows of a
// q x 3 matrix in device memory). Brute force O(nq * nv); ties go to the
// smallest vertex index, so the answer is deterministic.
template <class Real, class Index, class L, class LQ>
void nearest_vertex(Mesh<Real, Index, L>& mesh, MatrixView<const Real, LQ> queries, View<Index> result) {
  PORTEX_REQUIRE(queries.cols == 3 && result.size() == queries.rows, "query shapes");
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), queries.rows, PORTEX_LAMBDA(index_t q) {
    const Vec3<Real> x{queries(q, 0), queries(q, 1), queries(q, 2)};
    index_t best = -1;
    Real bd = 0;
    for (index_t v = 0; v < m.nv; ++v) {
      const Vec3<Real> d = m.point(v) - x;
      const Real dd = dot(d, d);
      if (best < 0 || dd < bd) {
        best = v;
        bd = dd;
      }
    }
    result[q] = static_cast<Index>(best);
  });
}

// ----------------------------------------------------------------- fields --

// efield[e] = mean over the element's vertices of vfield.
template <class Real, class Index, class L>
void element_mean_of_vertex_field(Mesh<Real, Index, L>& mesh, View<const Real> vfield, View<Real> efield) {
  PORTEX_REQUIRE(vfield.size() == mesh.num_vertices() && efield.size() == mesh.num_elements(),
                 "field view sizes");
  const auto m = mesh.device_view();
  parallel_for(*mesh.device_executor(), m.ne, PORTEX_LAMBDA(index_t e) {
    Real s = 0;
    const index_t k = m.num_nodes(e);
    for (index_t j = 0; j < k; ++j) s += vfield[m.node(e, j)];
    efield[e] = s / static_cast<Real>(k);
  });
}

template <class Real, class Index, class L>
void require_v2e(Mesh<Real, Index, L>& mesh) {
  PORTEX_REQUIRE(mesh.v2e_offsets().size() == mesh.num_vertices() + 1, "call build_vertex_to_element() first");
  PORTEX_REQUIRE(!mesh.v2e().need_sync_device() && !mesh.v2e_offsets().need_sync_device(),
                 "vertex to element adjacency not synced to the device");
}

// vfield[v] = mean over elements adjacent to v of efield (0 if isolated).
template <class Real, class Index, class L>
void vertex_mean_of_element_field(Mesh<Real, Index, L>& mesh, View<const Real> efield, View<Real> vfield) {
  require_v2e(mesh);
  const View<const Index> vo = mesh.v2e_offsets().device_view();
  const View<const Index> ve = mesh.v2e().device_view();
  parallel_for(*mesh.device_executor(), mesh.num_vertices(), PORTEX_LAMBDA(index_t v) {
    const index_t b = vo[v], e = vo[v + 1];
    Real s = 0;
    for (index_t k = b; k < e; ++k) s += efield[ve[k]];
    vfield[v] = e > b ? s / static_cast<Real>(e - b) : Real(0);
  });
}

// -------------------------------------------------------------- traversal --

// out[v] = number of elements adjacent to vertex v.
template <class Real, class Index, class L>
void vertex_valence(Mesh<Real, Index, L>& mesh, View<Index> out) {
  require_v2e(mesh);
  PORTEX_REQUIRE(out.size() == mesh.num_vertices(), "valence view size");
  const View<const Index> vo = mesh.v2e_offsets().device_view();
  parallel_for(*mesh.device_executor(), mesh.num_vertices(),
               PORTEX_LAMBDA(index_t v) { out[v] = static_cast<Index>(vo[v + 1] - vo[v]); });
}

namespace detail {
// Visits each distinct element f != e that shares at least `need` vertices
// with e, in order of first appearance along e's vertex list. Device and
// host callable; uses only the CSR arrays (no scratch memory).
template <class Real, class Index, class L, class Fn>
PORTEX_INLINE void for_each_facet_neighbor(const MeshView<Real, Index, L>& m, const View<const Index>& vo,
                                           const View<const Index>& ve, index_t e, index_t need, Fn&& fn) {
  const index_t k = m.num_nodes(e);
  for (index_t a = 0; a < k; ++a) {
    const index_t va = m.node(e, a);
    for (index_t p = vo[va]; p < vo[va + 1]; ++p) {
      const index_t f = ve[p];
      if (f == e) continue;
      bool seen = false;  // f already handled at an earlier vertex of e?
      for (index_t b = 0; b < a && !seen; ++b) {
        const index_t vb = m.node(e, b);
        for (index_t q = vo[vb]; q < vo[vb + 1]; ++q)
          if (ve[q] == f) {
            seen = true;
            break;
          }
      }
      if (seen) continue;
      index_t shared = 1;
      for (index_t b = a + 1; b < k; ++b) {
        const index_t vb = m.node(e, b);
        for (index_t q = vo[vb]; q < vo[vb + 1]; ++q)
          if (ve[q] == f) {
            ++shared;
            break;
          }
      }
      if (shared >= need) fn(f);
    }
  }
}
}  // namespace detail

// Builds element -> element adjacency across facets (edges in 2D, faces in
// 3D) as CSR in mesh.e2e_offsets() / mesh.e2e(), on the device. Two
// elements are facet neighbors when they share at least `dim` vertices
// (2 in 2D, 3 in 3D; exact for conforming meshes of linear elements, and
// a shared vertex or edge alone does not count). Count pass, host prefix
// sum, fill pass. Blocking. Requires build_vertex_to_element() synced.
template <class Real, class Index, class L>
void build_element_neighbors(Mesh<Real, Index, L>& mesh) {
  require_v2e(mesh);
  const auto& dev = *mesh.device_executor();
  const index_t ne = mesh.num_elements();
  const index_t need = mesh.topological_dim() == 1 ? 1 : mesh.topological_dim();
  const auto m = mesh.device_view();
  const View<const Index> vo = mesh.v2e_offsets().device_view();
  const View<const Index> ve = mesh.v2e().device_view();

  DualArray<Index> offs(mesh.host_executor(), mesh.device_executor(), ne + 1);
  const View<Index> cnt = offs.device_view();
  parallel_for(dev, ne, PORTEX_LAMBDA(index_t e) {
    Index c = 0;
    detail::for_each_facet_neighbor(m, vo, ve, e, need, [&](index_t) { ++c; });
    cnt[e + 1] = c;
  });
  offs.modify_device();
  offs.sync_host();
  auto ho = offs.host_view();
  ho[0] = 0;
  for (index_t e = 0; e < ne; ++e) ho[e + 1] += ho[e];  // inclusive scan of counts
  offs.clear_sync_state();
  offs.modify_host();
  offs.sync_device();

  DualArray<Index> list(mesh.host_executor(), mesh.device_executor(), ho[ne]);
  const View<const Index> o = offs.device_view();
  const View<Index> out = list.device_view();
  parallel_for(dev, ne, PORTEX_LAMBDA(index_t e) {
    index_t w = o[e];
    detail::for_each_facet_neighbor(m, vo, ve, e, need, [&](index_t f) { out[w++] = static_cast<Index>(f); });
  });
  list.modify_device();
  dev.synchronize();
  mesh.e2e_offsets() = std::move(offs);
  mesh.e2e() = std::move(list);
}

}  // namespace algo
}  // namespace portex
