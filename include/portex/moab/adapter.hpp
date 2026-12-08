// SPDX-License-Identifier: BSD-3-Clause
//
// MOAB <-> portex::Mesh bridge (requires PORTEX_ENABLE_MOAB).
//
// Tested against MOAB 5.7.0 (and 5.5.1) by tests/test_moab.cpp, which compares portex
// device answers (centroids, valence, facet neighbors, measures, bounding
// box, nearest vertex) with MOAB's own API answers. Uses
// get_entities_by_dimension, get_connectivity, the interleaved
// get_coords/set_coords on a Range, tag_get_handle, tag_get/set_data,
// globalId_tag and ParallelComm::get_owner.
//
// Index mapping: local vertex i is the i-th handle of Binding::verts and
// local element e the e-th handle of Binding::elems (Range order).
//
// Typical flow per MPI rank:
//   moab::Core mb; ... load_file("mesh.h5m", 0, "PARALLEL=READ_PART;...");
//   auto b = portex::moab_bridge::import(mb, set, 2, host, dev, pcomm);
//   b.mesh.sync_device();  ... kernels ...
//   portex::moab_bridge::export_field(mb, b, "temperature");
//   mb.write_file("out.h5m", 0, "PARALLEL=WRITE_PART");
#pragma once

#if !defined(PORTEX_ENABLE_MOAB)
#error "portex/moab/adapter.hpp requires PORTEX_ENABLE_MOAB"
#endif

#include <string>
#include <type_traits>
#include <vector>

#include "moab/Core.hpp"
#include "moab/Range.hpp"
#ifdef MOAB_HAVE_MPI
#include "moab/ParallelComm.hpp"
#endif

#include "../mesh/mesh.hpp"

namespace portex {
namespace moab_bridge {

#define PORTEX_MOAB_CHECK(expr)                                                  \
  do {                                                                           \
    ::moab::ErrorCode portex_rc_ = (expr);                                       \
    PORTEX_REQUIRE(portex_rc_ == ::moab::MB_SUCCESS, #expr " -> " << portex_rc_); \
  } while (0)

template <class Real = double, class Index = std::int32_t, class L = DefaultDeviceLayout>
struct Binding {
  Mesh<Real, Index, L> mesh;
  ::moab::Range verts;  // local vertex i  <-> verts[i]
  ::moab::Range elems;  // local element e <-> elems[e]
};

// Imports all entities of dimension `dim` in `set` (0 = root set) and their
// vertices. Global ids come from MOAB's GLOBAL_ID tag when present; owners
// from ParallelComm when pcomm != nullptr, otherwise 0.
template <class Real = double, class Index = std::int32_t, class L = DefaultDeviceLayout>
Binding<Real, Index, L> import(::moab::Interface& mb, ::moab::EntityHandle set, int dim,
                            std::shared_ptr<Executor> host, std::shared_ptr<Executor> device,
                            void* pcomm_ptr = nullptr) {
  Binding<Real, Index, L> b{Mesh<Real, Index, L>(host, device), {}, {}};
  PORTEX_MOAB_CHECK(mb.get_entities_by_dimension(set, dim, b.elems));
  // A polyhedron's connectivity lists faces, not vertices.
  PORTEX_REQUIRE(b.elems.num_of_type(::moab::MBPOLYHEDRON) == 0,
                 "moab_bridge::import: MBPOLYHEDRON elements are not supported");
  PORTEX_MOAB_CHECK(mb.get_connectivity(b.elems, b.verts, /*corners_only=*/true));

  // Connectivity (corner nodes only; higher order nodes are not imported).
  // Padded polygons (MPAS meshes: every cell stored with the same node
  // count, the last vertex repeated, ABCDEFFF) lose the repeats, with MOAB's
  // own rule (Skinner, Intx2Mesh): drop the last node while it equals the
  // one before and more than three remain.
  std::vector<Index> off{0}, conn;
  std::vector<::moab::EntityHandle> storage;  // for non contiguous (e.g. structured) connectivity
  for (auto it = b.elems.begin(); it != b.elems.end(); ++it) {
    const ::moab::EntityHandle* c = nullptr;
    int n = 0;
    PORTEX_MOAB_CHECK(mb.get_connectivity(*it, c, n, /*corners_only=*/true, &storage));
    if (mb.type_from_handle(*it) == ::moab::MBPOLYGON)
      while (n > 3 && c[n - 1] == c[n - 2]) --n;
    for (int k = 0; k < n; ++k) {
      const int idx = b.verts.index(c[k]);
      PORTEX_REQUIRE(idx >= 0, "vertex handle not in vertex range");
      conn.push_back(static_cast<Index>(idx));
    }
    off.push_back(static_cast<Index>(conn.size()));
  }

  const index_t nv = static_cast<index_t>(b.verts.size());
  const index_t ne = static_cast<index_t>(b.elems.size());
  b.mesh.allocate(dim, nv, ne, static_cast<index_t>(conn.size()));

  // The host copy is row major (interleaved), the layout of MOAB's Range
  // overload of get_coords: for double the call fills it directly.
  auto hxyz = b.mesh.coords().host_view().storage();
  if constexpr (std::is_same<Real, double>::value) {
    if (nv > 0) PORTEX_MOAB_CHECK(mb.get_coords(b.verts, hxyz.data()));
  } else {
    std::vector<double> xyz(static_cast<std::size_t>(3 * nv));
    if (nv > 0) PORTEX_MOAB_CHECK(mb.get_coords(b.verts, xyz.data()));
    for (index_t i = 0; i < 3 * nv; ++i) hxyz[i] = static_cast<Real>(xyz[static_cast<std::size_t>(i)]);
  }
  auto ho = b.mesh.offsets().host_view();
  auto hc = b.mesh.connectivity().host_view();
  for (std::size_t i = 0; i < off.size(); ++i) ho[static_cast<index_t>(i)] = off[i];
  for (std::size_t i = 0; i < conn.size(); ++i) hc[static_cast<index_t>(i)] = conn[i];

  // Global ids (GLOBAL_ID is a 4 byte integer tag in MOAB).
  std::vector<int> gids(static_cast<std::size_t>(nv), -1);
  if (mb.tag_get_data(mb.globalId_tag(), b.verts, gids.data()) == ::moab::MB_SUCCESS) {
    auto g = b.mesh.global_id().host_view();
    for (index_t i = 0; i < nv; ++i) g[i] = gids[static_cast<std::size_t>(i)];
  }
#ifdef MOAB_HAVE_MPI
  if (pcomm_ptr) {
    auto* pcomm = static_cast<::moab::ParallelComm*>(pcomm_ptr);
    auto o = b.mesh.owner().host_view();
    index_t i = 0;
    for (auto it = b.verts.begin(); it != b.verts.end(); ++it, ++i) {
      int owner = 0;
      PORTEX_MOAB_CHECK(pcomm->get_owner(*it, owner));
      o[i] = owner;
    }
  }
#else
  (void)pcomm_ptr;
#endif
  b.mesh.mark_all_host_modified();
  b.mesh.validate_host();
  return b;
}

// Writes the (host synchronized) coordinates back to MOAB.
template <class Real, class Index, class L>
void export_coords(::moab::Interface& mb, Binding<Real, Index, L>& b) {
  b.mesh.coords().sync_host();
  const index_t nv = b.mesh.num_vertices();
  if (nv == 0) return;
  auto hxyz = b.mesh.coords().host_view().storage();
  if constexpr (std::is_same<Real, double>::value) {
    PORTEX_MOAB_CHECK(mb.set_coords(b.verts, hxyz.data()));
  } else {
    std::vector<double> xyz(static_cast<std::size_t>(3 * nv));
    for (index_t i = 0; i < 3 * nv; ++i) xyz[static_cast<std::size_t>(i)] = hxyz[i];
    PORTEX_MOAB_CHECK(mb.set_coords(b.verts, xyz.data()));
  }
}

// Writes a field to a dense double tag of the same name (created if absent).
template <class Real, class Index, class L>
void export_field(::moab::Interface& mb, Binding<Real, Index, L>& b, const std::string& name) {
  auto& f = b.mesh.field(name);
  f.data.sync_host();
  ::moab::Tag tag;
  PORTEX_MOAB_CHECK(mb.tag_get_handle(name.c_str(), f.ncomp(), ::moab::MB_TYPE_DOUBLE, tag,
                                      ::moab::MB_TAG_DENSE | ::moab::MB_TAG_CREAT));
  auto h = f.data.host_view().storage();  // row major = MOAB tag order
  std::vector<double> buf(static_cast<std::size_t>(h.size()));
  for (index_t i = 0; i < h.size(); ++i) buf[static_cast<std::size_t>(i)] = h[i];
  const ::moab::Range& ents = f.kind == EntityKind::Vertex ? b.verts : b.elems;
  PORTEX_MOAB_CHECK(mb.tag_set_data(tag, ents, buf.data()));
}

// Reads a dense double tag into a (new or existing) field.
template <class Real, class Index, class L>
void import_field(::moab::Interface& mb, Binding<Real, Index, L>& b, const std::string& name,
                  EntityKind kind, int ncomp) {
  ::moab::Tag tag;
  PORTEX_MOAB_CHECK(mb.tag_get_handle(name.c_str(), ncomp, ::moab::MB_TYPE_DOUBLE, tag));
  auto& f = b.mesh.has_field(name) ? b.mesh.field(name) : b.mesh.add_field(name, kind, ncomp);
  PORTEX_REQUIRE(f.kind == kind && f.ncomp() == ncomp, "field '" << name << "' shape mismatch");
  const ::moab::Range& ents = kind == EntityKind::Vertex ? b.verts : b.elems;
  std::vector<double> buf(static_cast<std::size_t>(ents.size()) * static_cast<std::size_t>(ncomp));
  PORTEX_MOAB_CHECK(mb.tag_get_data(tag, ents, buf.data()));
  auto h = f.data.host_view().storage();
  for (index_t i = 0; i < h.size(); ++i) h[i] = static_cast<Real>(buf[static_cast<std::size_t>(i)]);
  f.data.modify_host();
}

}  // namespace moab_bridge
}  // namespace portex
