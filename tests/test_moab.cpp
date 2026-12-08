// MOAB -> device -> MOAB: import meshes built with the MOAB API, run every
// traversal and query kernel on the device, and compare each answer with
// what MOAB's own API returns. Both device layouts, every executor pair.
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include "moab/Core.hpp"
#include "moab/MeshTopoUtil.hpp"
#include "moab_meshes.hpp"
#include "moab_verify.hpp"
#include "portex/moab/adapter.hpp"
#include "portex_test.hpp"

#ifdef MOAB_HAVE_MPI
#include <mpi.h>
#endif

using namespace portex;
using moab::EntityHandle;

template <class L>
void check_against_moab(moab::Core& mb, int dim, const ptest::ExecPair& p, double expected_total_measure) {
  auto b = moab_bridge::import<double, std::int32_t, L>(mb, 0, dim, p.host, p.dev);
  auto& m = b.mesh;
  const index_t nv = m.num_vertices(), ne = m.num_elements();
  PT_CHECK(nv == static_cast<index_t>(b.verts.size()) && ne == static_cast<index_t>(b.elems.size()));

  // Coordinates and global ids exactly as MOAB stores them.
  std::vector<double> xyz(static_cast<std::size_t>(3 * nv));
  mb.get_coords(b.verts, xyz.data());
  std::vector<int> gids(static_cast<std::size_t>(nv));
  mb.tag_get_data(mb.globalId_tag(), b.verts, gids.data());
  bool same = true;
  for (index_t i = 0; i < nv; ++i) {
    for (int d = 0; d < 3; ++d) same = same && m.host_view().coord(i, d) == xyz[static_cast<std::size_t>(3 * i + d)];
    same = same && m.global_id().host_view()[i] == gids[static_cast<std::size_t>(i)];
  }
  PT_CHECK(same);

  // ---------------------------------------------- device work
  m.build_vertex_to_element();
  m.sync_device();
  algo::build_element_neighbors(m);
  auto& cent = m.add_field("centroid", EntityKind::Element, 3);
  auto& meas = m.add_field("measure", EntityKind::Element, 1);
  auto& val = m.add_field("valence", EntityKind::Vertex, 1);
  m.sync_device();
  algo::element_centroids(m, cent.data.device_view());
  algo::element_measure(m, meas.data.device_view().vec());
  DualArray<std::int32_t> ival(p.host, p.dev, nv);
  algo::vertex_valence(m, ival.device_view());
  const auto iv = ival.device_view();
  const auto vv = val.data.device_view().vec();
  parallel_for(*p.dev, nv, PORTEX_LAMBDA(index_t v) { vv[v] = static_cast<double>(iv[v]); });
  cent.data.modify_device();
  meas.data.modify_device();
  val.data.modify_device();
  const auto box = algo::bounding_box(m);
  const auto mv = meas.data.device_view().vec();
  const double total = parallel_reduce_sum<double>(*p.dev, ne, PORTEX_LAMBDA(index_t e, double& a) { a += mv[e]; });
  // Nearest vertex for probe points spread over the mesh.
  const index_t nq = 25;
  DualMatrix<double, L> q(p.host, p.dev, nq, 3);
  for (index_t i = 0; i < nq; ++i) {
    q.host_view()(i, 0) = 0.03 + 0.04 * static_cast<double>(i);
    q.host_view()(i, 1) = 0.5 + 0.45 * std::sin(1.7 * static_cast<double>(i));
    q.host_view()(i, 2) = 0.2;
  }
  q.modify_host();
  q.sync_device();
  DualArray<std::int32_t> near(p.host, p.dev, nq);
  algo::nearest_vertex<double, std::int32_t, L, L>(m, q.device_view(), near.device_view());
  near.modify_device();
  near.sync_host();
  m.sync_host();

  // ---------------------------------------------- compare with MOAB
  const auto rep = moab_verify::compare(mb, dim, b, cent.data.host_view(), val.data.host_view().vec(), box,
                                        q.host_view(), near.host_view(), nq);
  if (!rep.ok()) rep.print(stderr);
  PT_CHECK(rep.ok());
  PT_CHECK(rep.max_centroid_err <= 1e-14);
  PT_CHECK_NEAR(total, expected_total_measure, 1e-12);

  // ---------------------------------------------- results back into MOAB
  moab_bridge::export_field(mb, b, "valence");
  moab::Tag tag;
  mb.tag_get_handle("valence", 1, moab::MB_TYPE_DOUBLE, tag);
  std::vector<double> tv(static_cast<std::size_t>(nv));
  mb.tag_get_data(tag, b.verts, tv.data());
  bool tag_ok = true;
  for (index_t i = 0; i < nv; ++i) tag_ok = tag_ok && tv[static_cast<std::size_t>(i)] == val.data.host_view()(i, 0);
  PT_CHECK(tag_ok);

  algo::translate_coordinates(m, Vec3<double>{1.0, -2.0, 0.5});
  m.coords().modify_device();
  moab_bridge::export_coords(mb, b);
  std::vector<double> moved(static_cast<std::size_t>(3 * nv));
  mb.get_coords(b.verts, moved.data());
  const double t[3] = {1.0, -2.0, 0.5};
  bool mv_ok = true;
  for (std::size_t k = 0; k < moved.size(); ++k) mv_ok = mv_ok && moved[k] == xyz[k] + t[k % 3];
  PT_CHECK(mv_ok);
  mb.set_coords(b.verts, xyz.data());  // restore for the next executor pair
  mb.tag_delete(tag);
}

template <class L>
void run_layout(moab::Core& mb, int dim, double total) {
  for (auto& p : ptest::exec_pairs(false)) check_against_moab<L>(mb, dim, p, total);
}

void test_mixed_2d() {
  moab::Core mb;
  const auto elems = moab_meshes::build_mixed_2d(mb, 10, 7);
  std::map<moab::EntityType, int> types;
  for (auto e : elems) ++types[mb.type_from_handle(e)];
  PT_CHECK(types[moab::MBTRI] > 0 && types[moab::MBQUAD] > 0 && types[moab::MBPOLYGON] > 0);
  run_layout<LayoutRight>(mb, 2, 1.0);
  run_layout<LayoutLeft>(mb, 2, 1.0);
}

// MPAS meshes read by MOAB store every cell with the same node count, the
// last vertex repeated; the import must drop the padding (MOAB's own rule).
void test_padded_polygons() {
  moab::Core mb;
  const auto elems = moab_meshes::build_mixed_2d(mb, 10, 7, 8);
  int padded = 0;
  for (auto e : elems) padded += mb.type_from_handle(e) == moab::MBPOLYGON;
  PT_CHECK(padded > 0);
  auto b = moab_bridge::import(mb, 0, 2, make_host_executor(false), make_emulated_device_executor());
  bool sizes_ok = true;
  const auto hv = b.mesh.host_view();
  for (index_t e = 0; e < b.mesh.num_elements(); ++e) {
    const index_t k = hv.num_nodes(e);
    sizes_ok = sizes_ok && (k == 3 || k == 4 || k == 6);
  }
  PT_CHECK(sizes_ok);
  run_layout<LayoutRight>(mb, 2, 1.0);
  run_layout<LayoutLeft>(mb, 2, 1.0);
}

// Polyhedron connectivity is faces, not vertices: refuse instead of
// importing face handles as vertices.
void test_polyhedron_rejected() {
  moab::Core mb;
  const auto hexes = moab_meshes::build_hex_3d(mb, 1, 1.0);
  moab::Range faces;
  mb.get_adjacencies(hexes, 2, true, faces, moab::Interface::UNION);
  std::vector<moab::EntityHandle> f(faces.begin(), faces.end());
  moab::EntityHandle ph;
  PT_CHECK(mb.create_element(moab::MBPOLYHEDRON, f.data(), static_cast<int>(f.size()), ph) == moab::MB_SUCCESS);
  mb.delete_entities(hexes);
  PT_CHECK_THROWS(moab_bridge::import(mb, 0, 3, make_host_executor(false), make_host_executor(false)));
}

void test_hex_3d() {
  moab::Core mb;
  moab_meshes::build_hex_3d(mb, 4, 0.25);
  run_layout<LayoutRight>(mb, 3, 1.0);
  run_layout<LayoutLeft>(mb, 3, 1.0);
}

// Through a file: write with MOAB (HDF5 .h5m), read into a fresh instance,
// import, and compare coordinates by global id with the in memory import.
void test_file_roundtrip() {
#ifdef MOAB_HAVE_HDF5
  auto h = make_host_executor(false);
  auto d = make_emulated_device_executor();
  std::map<int, Vec3<double>> before;
  {
    moab::Core mb;
    moab_meshes::build_mixed_2d(mb, 6, 5);
    auto b = moab_bridge::import<double, std::int32_t, LayoutLeft>(mb, 0, 2, h, d);
    for (index_t i = 0; i < b.mesh.num_vertices(); ++i)
      before[static_cast<int>(b.mesh.global_id().host_view()[i])] = b.mesh.host_view().point(i);
    PT_CHECK(mb.write_file("portex_moab_roundtrip.h5m") == moab::MB_SUCCESS);
  }
  moab::Core mb2;
  PT_CHECK(mb2.load_file("portex_moab_roundtrip.h5m") == moab::MB_SUCCESS);
  auto b2 = moab_bridge::import<double, std::int32_t, LayoutLeft>(mb2, 0, 2, h, d);
  PT_CHECK(static_cast<std::size_t>(b2.mesh.num_vertices()) == before.size());
  bool ok = true;
  for (index_t i = 0; i < b2.mesh.num_vertices(); ++i) {
    const auto a = before.at(static_cast<int>(b2.mesh.global_id().host_view()[i]));
    const auto c = b2.mesh.host_view().point(i);
    ok = ok && a.x == c.x && a.y == c.y && a.z == c.z;
  }
  PT_CHECK(ok);
#else
  std::printf("  note: MOAB built without HDF5; file round trip skipped\n");
#endif
}

int main(int argc, char** argv) {
#ifdef MOAB_HAVE_MPI
  MPI_Init(&argc, &argv);
#else
  (void)argc;
  (void)argv;
#endif
  std::printf("test_moab (MOAB %s)\n", MOAB_VERSION);
  ptest::exec_pairs(true);
  ptest::run("mixed 2D mesh (tri, quad, polygon) vs MOAB, both layouts", test_mixed_2d);
  ptest::run("padded polygons (MPAS convention) vs MOAB, both layouts", test_padded_polygons);
  ptest::run("polyhedra are rejected", test_polyhedron_rejected);
  ptest::run("3D hex mesh vs MOAB, both layouts", test_hex_3d);
  ptest::run("h5m file round trip through MOAB", test_file_roundtrip);
  const int rc = ptest::finish();
#ifdef MOAB_HAVE_MPI
  MPI_Finalize();
#endif
  return rc;
}
