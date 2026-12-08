// Compare portex answers for a MOAB-imported mesh with MOAB's own API
// (shared by tests/test_moab.cpp and examples/moab_gpu_query.cpp --verify).
//
// The caller computes the answers (on any executor) and brings them to the
// host; this header only reads host views. MOAB is the oracle:
//   coordinates, GLOBAL_ID  : get_coords / tag_get_data on Binding::verts
//   facet neighbors         : facets of e (created if missing), then their
//                             dim-dimensional adjacencies, minus e
//   valence                 : get_adjacencies(vertex, dim)
//   centroids               : MeshTopoUtil::get_average_position
//   bounding box            : min / max over get_coords
//   nearest vertex          : brute force over get_coords, compared by
//                             distance (a device FMA may flip an exact tie)
//
// Note: the facet query creates MOAB edges / faces that were not in the
// file, so run it after anything is written back.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "moab/Core.hpp"
#include "moab/MeshTopoUtil.hpp"
#include "portex/mesh/algorithms.hpp"
#include "portex/moab/adapter.hpp"

namespace moab_verify {

struct Report {
  long long coords = 0, gids = 0, neighbors = 0, valence = 0, centroids = 0, box = 0, nearest = 0;
  long long checked_elems = 0, checked_verts = 0, checked_probes = 0;
  double max_centroid_err = 0;  // relative to max(box diagonal, max |coordinate|)
  long long mismatches() const { return coords + gids + neighbors + valence + centroids + box + nearest; }
  bool ok() const { return mismatches() == 0; }
  void print(std::FILE* f = stdout) const {
    std::fprintf(f,
                 "verify vs MOAB: %s | %lld elems, %lld verts, %lld probes | mismatches: coords %lld, gid %lld, "
                 "neighbors %lld, valence %lld, centroids %lld (max rel err %.2e), bbox %lld, nearest %lld\n",
                 ok() ? "PASS" : "FAIL", checked_elems, checked_verts, checked_probes, coords, gids, neighbors,
                 valence, centroids, max_centroid_err, box, nearest);
  }
};

inline std::vector<moab::EntityHandle> facet_neighbors(moab::Interface& mb, moab::EntityHandle e, int dim) {
  moab::Range facets, adj;
  mb.get_adjacencies(&e, 1, dim - 1, true, facets);
  mb.get_adjacencies(facets, dim, false, adj, moab::Interface::UNION);
  adj.erase(e);
  return std::vector<moab::EntityHandle>(adj.begin(), adj.end());
}

// b.mesh must have host copies of coordinates, global ids and e2e (synced).
// centroid: ne x 3 host matrix; valence: nv host values; probes: nq x 3 host
// matrix; nearest: nq host indices into b.verts. centroid_rtol is relative to
// max(box diagonal, max |coordinate|) (the summation order differs from MOAB's).
template <class Real, class Index, class L, class CentroidView, class ValenceView, class ProbeView, class NearView>
Report compare(moab::Interface& mb, int dim, portex::moab_bridge::Binding<Real, Index, L>& b, const CentroidView& centroid,
               const ValenceView& valence, const portex::algo::Box<Real>& box, const ProbeView& probes, const NearView& nearest,
               portex::index_t nq, double centroid_rtol = 1e-14) {
  using portex::index_t;
  Report r;
  auto& m = b.mesh;
  const index_t nv = m.num_vertices(), ne = m.num_elements();
  r.checked_verts = nv;
  r.checked_elems = ne;
  r.checked_probes = nq;

  std::vector<double> xyz(static_cast<std::size_t>(3 * nv));
  if (nv > 0) mb.get_coords(b.verts, xyz.data());
  std::vector<int> gids(static_cast<std::size_t>(nv), -1);
  const bool have_gid = nv > 0 && mb.tag_get_data(mb.globalId_tag(), b.verts, gids.data()) == moab::MB_SUCCESS;
  const auto hv = m.host_view();
  for (index_t i = 0; i < nv; ++i) {
    for (int d = 0; d < 3; ++d)
      if (hv.coord(i, d) != static_cast<Real>(xyz[static_cast<std::size_t>(3 * i + d)])) {
        ++r.coords;
        break;
      }
    if (have_gid && m.global_id().host_view()[i] != gids[static_cast<std::size_t>(i)]) ++r.gids;
  }

  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (index_t i = 0; i < nv; ++i)
    for (int d = 0; d < 3; ++d) {
      lo[d] = std::min(lo[d], xyz[static_cast<std::size_t>(3 * i + d)]);
      hi[d] = std::max(hi[d], xyz[static_cast<std::size_t>(3 * i + d)]);
    }
  const double blo[3] = {double(box.lo.x), double(box.lo.y), double(box.lo.z)};
  const double bhi[3] = {double(box.hi.x), double(box.hi.y), double(box.hi.z)};
  if (nv == 0) {  // empty part (more ranks than parts): the empty box and no nearest vertex
    for (int d = 0; d < 3; ++d) r.box += !(std::isinf(blo[d]) && blo[d] > 0) + !(std::isinf(bhi[d]) && bhi[d] < 0);
    for (index_t q = 0; q < nq; ++q) r.nearest += nearest[q] != -1;
    return r;
  }
  for (int d = 0; d < 3; ++d) r.box += (blo[d] != lo[d]) + (bhi[d] != hi[d]);
  const double diag = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]) +
                                (hi[2] - lo[2]) * (hi[2] - lo[2]));
  // The centroid round-off bound is ~ k u max|x|, so normalise by the larger
  // of the box diagonal and the largest coordinate magnitude.
  double maxabs = 0;
  for (double c : xyz) maxabs = std::max(maxabs, std::fabs(c));
  const double scale = std::max(diag, maxabs) > 0 ? std::max(diag, maxabs) : 1.0;

  moab::MeshTopoUtil mtu(&mb);
  const auto eo = m.e2e_offsets().host_view();
  const auto el = m.e2e().host_view();
  index_t e = 0;
  for (auto it = b.elems.begin(); it != b.elems.end(); ++it, ++e) {
    double avg[3];
    mtu.get_average_position(*it, avg);
    double err = 0;
    for (int d = 0; d < 3; ++d) err = std::max(err, std::fabs(double(centroid(e, d)) - avg[d]) / scale);
    r.max_centroid_err = std::max(r.max_centroid_err, err);
    if (!(err <= centroid_rtol)) ++r.centroids;
    std::vector<moab::EntityHandle> ours;
    for (index_t k = eo[e]; k < eo[e + 1]; ++k) ours.push_back(b.elems[static_cast<std::size_t>(el[k])]);
    std::sort(ours.begin(), ours.end());
    if (ours != facet_neighbors(mb, *it, dim)) ++r.neighbors;
  }

  index_t v = 0;
  for (auto it = b.verts.begin(); it != b.verts.end(); ++it, ++v) {
    moab::Range adj;
    moab::EntityHandle h = *it;
    mb.get_adjacencies(&h, 1, dim, false, adj);
    if (double(valence[v]) != static_cast<double>(adj.size())) ++r.valence;
  }

  for (index_t q = 0; q < nq; ++q) {
    double bd = 1e300;
    for (std::size_t k = 0; k < static_cast<std::size_t>(nv); ++k) {
      double dd = 0;
      for (int d = 0; d < 3; ++d) {
        const double t = xyz[3 * k + static_cast<std::size_t>(d)] - double(probes(q, d));
        dd += t * t;
      }
      bd = std::min(bd, dd);
    }
    const auto k = static_cast<std::size_t>(nearest[q]);
    if (nearest[q] < 0 || k >= static_cast<std::size_t>(nv)) {
      ++r.nearest;
      continue;
    }
    double dd = 0;
    for (int d = 0; d < 3; ++d) {
      const double t = xyz[3 * k + static_cast<std::size_t>(d)] - double(probes(q, d));
      dd += t * t;
    }
    if (!(dd <= bd * (1 + 1e-12) + 1e-300)) ++r.nearest;
  }
  return r;
}

}  // namespace moab_verify
