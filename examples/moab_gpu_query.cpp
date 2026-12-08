// Load a mesh with MOAB, copy it to the GPU (or the host fallback), traverse
// and query it there, and write the results back as MOAB tags.
//
// Usage: moab_gpu_query [--verify] [mesh file readable by MOAB] [output file]
//   Without a mesh file a mixed triangle/quad/polygon mesh is generated with
//   the MOAB API. Output format follows the extension (.h5m, .vtk, ...).
//   --verify compares every device answer with MOAB's own API (see
//   tests/moab_verify.hpp) and exits with status 2 on any mismatch.
//
// Device work: vertex->element and element->element (facet) adjacency,
// valence, element measure (length/area/volume), centroids, bounding box,
// boundary facet count, nearest vertex for a few probe points.
#include <chrono>
#include <cmath>
#include <limits>
#include <cstdio>
#include <string>

#include "moab/Core.hpp"
#include "moab_meshes.hpp"
#include "moab_verify.hpp"
#include "portex/moab/adapter.hpp"
#include "portex/portex.hpp"

#ifdef MOAB_HAVE_MPI
#include <mpi.h>
#endif

using namespace portex;
using clk = std::chrono::steady_clock;

static double ms(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

int run(int argc, char** argv) {
  bool verify = false;
  std::vector<std::string> args;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--verify")
      verify = true;
    else
      args.emplace_back(argv[i]);
  }
  moab::Core mb;
  if (!args.empty()) {
    if (mb.load_file(args[0].c_str()) != moab::MB_SUCCESS) {
      std::fprintf(stderr, "MOAB could not read '%s'\n", args[0].c_str());
      return 1;
    }
  } else {
    moab_meshes::build_mixed_2d(mb, 64, 48);
  }
  const std::string out = args.size() > 1 ? args[1] : "moab_gpu_query_out.h5m";
  int dim = 3;
  for (; dim >= 1; --dim) {
    int n = 0;
    mb.get_number_entities_by_dimension(0, dim, n);
    if (n > 0) break;
  }
  if (dim < 1) {
    std::fprintf(stderr, "no elements found\n");
    return 1;
  }

  auto dev = make_default_device_executor();  // GPU when present, else host
  auto host = make_host_executor(true, dev->is_gpu());
  std::printf("MOAB %s | device %s | coordinate layout on device: %s\n", MOAB_VERSION, dev->name().c_str(),
              DefaultDeviceLayout::name);

  auto t0 = clk::now();
  auto b = moab_bridge::import(mb, 0, dim, host, dev);  // host copy, MOAB order
  auto& m = b.mesh;
  m.build_vertex_to_element();
  auto t1 = clk::now();
  m.sync_device();  // the only host -> device copy
  dev->synchronize();
  auto t2 = clk::now();

  algo::build_element_neighbors(m);
  auto& val = m.add_field("portex_valence", EntityKind::Vertex);
  auto& meas = m.add_field("portex_measure", EntityKind::Element);
  auto& nnb = m.add_field("portex_neighbors", EntityKind::Element);
  auto& cent = m.add_field("portex_centroid", EntityKind::Element, 3);
  val.data.sync_device();
  meas.data.sync_device();
  nnb.data.sync_device();
  cent.data.sync_device();

  DualArray<std::int32_t> ival(host, dev, m.num_vertices());
  algo::vertex_valence(m, ival.device_view());
  const auto iv = ival.device_view();
  const auto vv = val.data.device_view().vec();
  parallel_for(*dev, m.num_vertices(), PORTEX_LAMBDA(index_t v) { vv[v] = static_cast<double>(iv[v]); });
  algo::element_measure(m, meas.data.device_view().vec());
  algo::element_centroids(m, cent.data.device_view());
  const auto eo = m.e2e_offsets().device_view();
  const auto nb = nnb.data.device_view().vec();
  parallel_for(*dev, m.num_elements(), PORTEX_LAMBDA(index_t e) { nb[e] = static_cast<double>(eo[e + 1] - eo[e]); });

  // Queries returning values (blocking).
  const auto mv = meas.data.device_view().vec();
  const double total = parallel_reduce_sum<double>(*dev, m.num_elements(), PORTEX_LAMBDA(index_t e, double& a) { a += mv[e]; });
  const double inf = std::numeric_limits<double>::infinity();
  const double mmin = transform_reduce(*dev, m.num_elements(), inf, Min<double>{}, PORTEX_LAMBDA(index_t e) { return mv[e]; });
  const double mmax = transform_reduce(*dev, m.num_elements(), -inf, Max<double>{}, PORTEX_LAMBDA(index_t e) { return mv[e]; });
  const auto mesh_dv = m.device_view();
  const int tdim = dim;
  // Facets of an element minus its facet neighbors = facets on the boundary.
  const auto boundary = parallel_reduce_sum<std::int64_t>(*dev, m.num_elements(), PORTEX_LAMBDA(index_t e, std::int64_t& a) {
    const index_t k = mesh_dv.num_nodes(e);
    // edges of a polygon; faces of a tet (4), hex (6), wedge or pyramid (5)
    const index_t facets = tdim == 1 ? 2 : (tdim == 2 ? k : (k == 4 ? 4 : (k == 8 ? 6 : 5)));
    a += facets - (eo[e + 1] - eo[e]);
  });
  const auto box = algo::bounding_box(m);
  // Probes: box corners and centre first (printed), then points spread over
  // the box by an additive recurrence (deterministic, low discrepancy).
  const index_t nq = 64;
  DualMatrix<double> probes(host, dev, nq, 3);
  const Vec3<double> pts[3] = {box.lo, 0.5 * (box.lo + box.hi), box.hi};
  const double alpha[3] = {0.8191725133961645, 0.6710436067037893, 0.5497004779019703};  // R3 sequence
  for (index_t i = 0; i < nq; ++i)
    for (int d = 0; d < 3; ++d) {
      const double t = i < 3 ? 0.0 : std::fmod(0.5 + alpha[d] * static_cast<double>(i), 1.0);
      probes.host_view()(i, d) = i < 3 ? pts[i][d] : box.lo[d] + t * (box.hi[d] - box.lo[d]);
    }
  probes.modify_host();
  probes.sync_device();
  DualArray<std::int32_t> nearest(host, dev, nq);
  algo::nearest_vertex<double, std::int32_t, DefaultDeviceLayout, DefaultDeviceLayout>(m, probes.device_view(),
                                                                                      nearest.device_view());
  val.data.modify_device();
  meas.data.modify_device();
  nnb.data.modify_device();
  cent.data.modify_device();
  nearest.modify_device();
  dev->synchronize();
  auto t3 = clk::now();

  m.sync_host();  // only the result fields come back
  nearest.sync_host();
  auto t4 = clk::now();

  for (const char* f : {"portex_valence", "portex_measure", "portex_neighbors", "portex_centroid"})
    moab_bridge::export_field(mb, b, f);
  const moab::ErrorCode wrc = mb.write_file(out.c_str());

  std::printf("mesh: dim %d, %lld vertices, %lld elements\n", dim, static_cast<long long>(m.num_vertices()),
              static_cast<long long>(m.num_elements()));
  std::printf("total %s = %.12g (min %.6g, max %.6g), boundary facets = %lld\n",
              dim == 1 ? "length" : (dim == 2 ? "area" : "volume"), total, mmin, mmax,
              static_cast<long long>(boundary));
  std::printf("bounding box: (%g, %g, %g) - (%g, %g, %g)\n", box.lo.x, box.lo.y, box.lo.z, box.hi.x, box.hi.y,
              box.hi.z);
  for (int i = 0; i < 3; ++i) {
    int gid = 0;
    const moab::EntityHandle vh = b.verts[static_cast<std::size_t>(nearest.host_view()[i])];
    mb.tag_get_data(mb.globalId_tag(), &vh, 1, &gid);
    std::printf("nearest vertex to probe %d: local %d, MOAB handle %llu, GLOBAL_ID %d\n", i,
                static_cast<int>(nearest.host_view()[i]), static_cast<unsigned long long>(vh), gid);
  }
  std::printf("timings [ms]: import %.3f | to device %.3f | device queries %.3f | to host %.3f\n", ms(t0, t1),
              ms(t1, t2), ms(t2, t3), ms(t3, t4));
  std::printf("%s %s (tags portex_valence, portex_measure, portex_neighbors, portex_centroid)\n",
              wrc == moab::MB_SUCCESS ? "wrote" : "FAILED to write", out.c_str());
  if (wrc != moab::MB_SUCCESS) return 1;
  if (!verify) return 0;
  // After the write: the facet query adds MOAB edges/faces to the instance.
  const auto rep = moab_verify::compare(mb, dim, b, cent.data.host_view(), val.data.host_view().vec(), box,
                                        probes.host_view(), nearest.host_view(), nq, 1e-13);
  rep.print();
  return rep.ok() ? 0 : 2;
}

int main(int argc, char** argv) {
#ifdef MOAB_HAVE_MPI
  MPI_Init(&argc, &argv);
#endif
  int rc = 1;
  try {
    rc = run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
#ifdef MOAB_HAVE_MPI
  MPI_Finalize();
#endif
  return rc;
}
