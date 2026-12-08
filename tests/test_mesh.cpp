// Mesh container, I/O round trips, adjacency, device algorithms, and the
// full workflow: load on host -> compute on device -> sync -> write.
#include <algorithm>
#include <cstring>
#include <fstream>
#include <string>

#include "portex_test.hpp"

using namespace portex;
template <class L = DefaultDeviceLayout>
using MeshL = Mesh<double, std::int32_t, L>;

// I/O and adjacency fixture: 2 triangles, 1 quad and 1 pentagon sharing
// vertices (mixed CSR connectivity). Not meant to be a conforming tiling.
template <class L = DefaultDeviceLayout>
MeshL<L> make_mixed(std::shared_ptr<Executor> h, std::shared_ptr<Executor> d) {
  MeshL<L> m(h, d);
  m.allocate(2, 7, 4, 3 + 3 + 4 + 5);
  const double xs[7] = {0, 1, 0.5, 2, 2, 1.5, 3};
  const double ys[7] = {0, 0, 1, 0, 1, 2, 1.25};
  for (index_t i = 0; i < 7; ++i) {
    // non trivial binary fractions, so lossy output would be detected
    m.host_view().set_point(i, {xs[i] + 1.0 / 3.0, ys[i] - 1e-7, 0.1 * static_cast<double>(i)});
  }
  const std::int32_t off[5] = {0, 3, 6, 10, 15};
  const std::int32_t conn[15] = {0, 1, 2, 1, 4, 2, 1, 3, 4, 2, 4, 3, 6, 5, 2};
  for (int i = 0; i < 5; ++i) m.offsets().host_view()[i] = off[i];
  for (int i = 0; i < 15; ++i) m.connectivity().host_view()[i] = conn[i];
  m.mark_all_host_modified();
  return m;
}

std::string tmp(const std::string& name) { return "portex_test_" + name; }

void test_text_roundtrip() {
  auto h = make_host_executor(false);
  auto m = make_mixed(h, make_emulated_device_executor());
  m.validate_host();
  io::write_text(m, tmp("mixed.txt"));
  auto r = io::read_text(tmp("mixed.txt"), h, make_emulated_device_executor());
  PT_CHECK(r.num_vertices() == 7 && r.num_elements() == 4 && r.connectivity_size() == 15);
  PT_CHECK(r.topological_dim() == 2);
  bool same = true;
  same = std::memcmp(m.coords().host_view().data(), r.coords().host_view().data(), 21 * sizeof(double)) == 0;
  PT_CHECK(same);  // bitwise identical coordinates (17 significant digits)
  for (index_t k = 0; k < 15; ++k) PT_CHECK(m.connectivity().host_view()[k] == r.connectivity().host_view()[k]);
  for (index_t e = 0; e <= 4; ++e) PT_CHECK(m.offsets().host_view()[e] == r.offsets().host_view()[e]);
}

void test_legacy_reader() {
  // Exactly what the earlier prototype wrote (including trailing vertex data).
  {
    std::ofstream f(tmp("legacy.txt"));
    f << "4 2 3\n0 0 0\n1 0 0\n0.5 1 0\n0.5 0.5 1\n0 1 2\n0 1 3\n0\n0\n0\n0\n";
  }
  auto h = make_host_executor(false);
  auto r = io::read_text(tmp("legacy.txt"), h, h);
  PT_CHECK(r.num_vertices() == 4 && r.num_elements() == 2);
  PT_CHECK(r.offsets().host_view()[2] == 6);
  PT_CHECK(r.connectivity().host_view()[5] == 3);
  PT_CHECK(r.host_view().point(3).z == 1.0 && r.host_view().point(2).x == 0.5);
  PT_CHECK(r.coords().host_view()(2, 1) == 1.0);               // y of vertex 2
  PT_CHECK(r.coords().host_view().storage()[3 * 2 + 1] == 1.0);  // host storage is interleaved
}

void test_validation() {
  auto h = make_host_executor(false);
  auto m = make_mixed(h, h);
  m.connectivity().host_view()[4] = 7;  // out of range
  PT_CHECK_THROWS(m.validate_host());
  m.connectivity().host_view()[4] = 4;
  m.offsets().host_view()[2] = 2;  // non monotone
  PT_CHECK_THROWS(m.validate_host());
  {
    std::ofstream f(tmp("bad.txt"));
    f << "PORTEXMESH 1\n2 3 1\n0 0 0\n1 0 0\n0 1 0\n3 0 1 5\n";
  }
  PT_CHECK_THROWS(io::read_text(tmp("bad.txt"), h, h));
  PT_CHECK_THROWS(io::read_text(tmp("does_not_exist.txt"), h, h));
}

void test_vertex_to_element() {
  auto h = make_host_executor(false);
  auto m = make_mixed(h, h);
  m.build_vertex_to_element();
  auto vo = m.v2e_offsets().host_view();
  auto ve = m.v2e().host_view();
  auto off = m.offsets().host_view();
  auto c = m.connectivity().host_view();
  for (index_t v = 0; v < 7; ++v) {
    std::vector<std::int32_t> brute;
    for (index_t e = 0; e < 4; ++e)
      for (index_t k = off[e]; k < off[e + 1]; ++k)
        if (c[k] == v) brute.push_back(static_cast<std::int32_t>(e));
    std::vector<std::int32_t> got(ve.data() + vo[v], ve.data() + vo[v + 1]);
    PT_CHECK(got == brute);
  }
}

// Device algorithms against straightforward host computations.
template <class L>
void algorithms_for_layout() {
  for (auto& p : ptest::exec_pairs(false)) {
    auto m = make_mixed<L>(p.host, p.dev);
    m.build_vertex_to_element();
    m.sync_device();
    auto& cent = m.add_field("centroid", EntityKind::Element, 3);
    auto& rad = m.add_field("radius", EntityKind::Vertex, 1);
    cent.data.sync_device();
    rad.data.sync_device();
    algo::element_centroids(m, cent.data.device_view());
    algo::vertex_radius(m, rad.data.device_view().vec());
    cent.data.modify_device();
    rad.data.modify_device();
    // Smoothing building blocks.
    auto& ev = m.add_field("e_of_v", EntityKind::Element, 1);
    auto& ve = m.add_field("v_of_e", EntityKind::Vertex, 1);
    ev.data.sync_device();
    ve.data.sync_device();
    algo::element_mean_of_vertex_field<double, std::int32_t, L>(m, rad.data.device_view().vec(), ev.data.device_view().vec());
    algo::vertex_mean_of_element_field<double, std::int32_t, L>(m, ev.data.device_view().vec(), ve.data.device_view().vec());
    ev.data.modify_device();
    ve.data.modify_device();
    m.sync_host();

    auto hv = m.host_view();
    std::vector<double> r(7), e_of_v(4);
    for (index_t v = 0; v < 7; ++v) {
      const auto pv = hv.point(v);
      r[static_cast<std::size_t>(v)] = std::sqrt(pv.x * pv.x + pv.y * pv.y + pv.z * pv.z);
      PT_CHECK_NEAR(rad.data.host_view()(v, 0), r[static_cast<std::size_t>(v)], 1e-14);
    }
    for (index_t e = 0; e < 4; ++e) {
      double c[3] = {0, 0, 0}, s = 0;
      for (index_t k = 0; k < hv.num_nodes(e); ++k) {
        const auto v = hv.node(e, k);
        c[0] += hv.coord(v, 0);
        c[1] += hv.coord(v, 1);
        c[2] += hv.coord(v, 2);
        s += r[static_cast<std::size_t>(v)];
      }
      for (int d = 0; d < 3; ++d)
        PT_CHECK_NEAR(cent.data.host_view()(e, d), c[d] / static_cast<double>(hv.num_nodes(e)), 1e-14);
      e_of_v[static_cast<std::size_t>(e)] = s / static_cast<double>(hv.num_nodes(e));
      PT_CHECK_NEAR(ev.data.host_view()(e, 0), e_of_v[static_cast<std::size_t>(e)], 1e-14);
    }
    auto vo = m.v2e_offsets().host_view();
    auto vel = m.v2e().host_view();
    for (index_t v = 0; v < 7; ++v) {
      double s = 0;
      for (index_t k = vo[v]; k < vo[v + 1]; ++k) s += e_of_v[static_cast<std::size_t>(vel[k])];
      PT_CHECK_NEAR(ve.data.host_view()(v, 0), s / static_cast<double>(vo[v + 1] - vo[v]), 1e-14);
    }
  }
}

void test_algorithms() {
  algorithms_for_layout<LayoutRight>();
  algorithms_for_layout<LayoutLeft>();
}

// The workflow the prototype promised: load (host) -> clone to device ->
// modify on device -> sync back -> write -> reload and verify.
void test_workflow() {
  for (auto& p : ptest::exec_pairs(false)) {
    auto src = make_mixed(p.host, p.host);
    io::write_text(src, tmp("in.txt"));
    auto m = io::read_text(tmp("in.txt"), p.host, p.dev);
    m.sync_device();
    algo::scale_coordinates(m, 2.0);
    m.coords().modify_device();
    auto& r = m.add_field("radius", EntityKind::Vertex);
    r.data.sync_device();
    algo::vertex_radius(m, r.data.device_view().vec());
    r.data.modify_device();
    io::write_text(m, tmp("out.txt"));  // writer syncs to host itself
    io::write_vtu(m, tmp("out.vtu"));
    auto back = io::read_text(tmp("out.txt"), p.host, p.host);
    for (index_t i = 0; i < 7; ++i) {
      for (int d = 0; d < 3; ++d)  // exact: scaling by a power of two
        PT_CHECK(back.host_view().coord(i, d) == 2.0 * src.host_view().coord(i, d));
    }
    PT_CHECK(r.data.host_view()(1, 0) > 0.0);
    std::ifstream vtu(tmp("out.vtu"));
    PT_CHECK(vtu.good());
  }
}

template <class L>
void translate_scale_for_layout();

// Host coordinates are interleaved; Vec3 point accessors.
void test_coordinate_layout() {
  auto h = make_host_executor(false);
  auto m = make_mixed(h, h);
  auto hv = m.host_view();
  hv.set_point(5, {1.5, -2.25, 4.0});
  const auto raw = m.coords().host_view().storage();
  PT_CHECK(raw.size() == 3 * m.num_vertices());
  PT_CHECK(raw[15] == 1.5 && raw[16] == -2.25 && raw[17] == 4.0);  // [x5 y5 z5] contiguous
  PT_CHECK(&hv.coord(5, 1) == &raw[16]);
  const Vec3<double> p = hv.point(5);
  PT_CHECK(p.x == 1.5 && p.y == -2.25 && p.z == 4.0 && p[1] == -2.25);
  const Vec3<double> a{1, 2, 3}, b{-4, 0.5, 2};
  PT_CHECK(dot(a, b) == 3.0);
  const auto c = cross(a, b);
  PT_CHECK(c.x == 2.5 && c.y == -14.0 && c.z == 8.5);
  PT_CHECK(dot(c, a) == 0.0 && dot(c, b) == 0.0);
  PT_CHECK(norm(Vec3<double>{3, 4, 12}) == 13.0);
  const auto d = 2.0 * (a - b) + a;
  PT_CHECK(d.x == 11.0 && d.y == 5.0 && d.z == 5.0);

  // Device side translation and scaling through point/set_point, both layouts.
  translate_scale_for_layout<LayoutRight>();
  translate_scale_for_layout<LayoutLeft>();
}

template <class L>
void translate_scale_for_layout() {
  for (auto& pr : ptest::exec_pairs(false)) {
    auto mm = make_mixed<L>(pr.host, pr.dev);
    std::vector<double> before(mm.coords().host_view().data(), mm.coords().host_view().data() + 21);
    mm.sync_device();
    algo::translate_coordinates(mm, Vec3<double>{0.5, -1.0, 2.0});
    algo::scale_coordinates(mm, 4.0);
    mm.coords().modify_device();
    mm.sync_host();
    bool ok = true;
    const double t[3] = {0.5, -1.0, 2.0};
    for (index_t v = 0; v < 7; ++v)
      for (int k = 0; k < 3; ++k)
        ok = ok && mm.host_view().coord(v, k) == 4.0 * (before[static_cast<std::size_t>(3 * v + k)] + t[k]);
    PT_CHECK(ok);
  }
}

// nx*ny*nz grid of axis aligned hexahedra of edge h, VTK/MOAB node order.
template <class L>
MeshL<L> make_hex_grid(index_t n, double h, std::shared_ptr<Executor> host, std::shared_ptr<Executor> dev) {
  const index_t nv1 = n + 1;
  MeshL<L> m(host, dev);
  m.allocate(3, nv1 * nv1 * nv1, n * n * n, 8 * n * n * n);
  auto hv = m.host_view();
  auto id = [&](index_t i, index_t j, index_t k) { return (k * nv1 + j) * nv1 + i; };
  for (index_t k = 0; k <= n; ++k)
    for (index_t j = 0; j <= n; ++j)
      for (index_t i = 0; i <= n; ++i)
        hv.set_point(id(i, j, k), {h * static_cast<double>(i), h * static_cast<double>(j), h * static_cast<double>(k)});
  auto off = m.offsets().host_view();
  auto c = m.connectivity().host_view();
  index_t e = 0;
  for (index_t k = 0; k < n; ++k)
    for (index_t j = 0; j < n; ++j)
      for (index_t i = 0; i < n; ++i, ++e) {
        const index_t q[8] = {id(i, j, k),         id(i + 1, j, k),         id(i + 1, j + 1, k),     id(i, j + 1, k),
                              id(i, j, k + 1),     id(i + 1, j, k + 1),     id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)};
        for (int t = 0; t < 8; ++t) c[8 * e + t] = static_cast<std::int32_t>(q[t]);
        off[e + 1] = static_cast<std::int32_t>(8 * (e + 1));
      }
  m.mark_all_host_modified();
  return m;
}

// Host brute force facet neighbors: f != e sharing >= need vertices, sorted.
template <class MV>
std::vector<std::vector<index_t>> brute_neighbors(const MV& hv, index_t need) {
  std::vector<std::vector<index_t>> nb(static_cast<std::size_t>(hv.ne));
  for (index_t e = 0; e < hv.ne; ++e)
    for (index_t f = 0; f < hv.ne; ++f) {
      if (f == e) continue;
      index_t shared = 0;
      for (index_t a = 0; a < hv.num_nodes(e); ++a)
        for (index_t b = 0; b < hv.num_nodes(f); ++b) shared += hv.node(e, a) == hv.node(f, b);
      if (shared >= need) nb[static_cast<std::size_t>(e)].push_back(f);
    }
  return nb;
}

template <class MeshT>
bool neighbors_match(MeshT& m, index_t need) {
  m.build_vertex_to_element();
  m.v2e_offsets().sync_device();
  m.v2e().sync_device();
  algo::build_element_neighbors(m);
  m.e2e_offsets().sync_host();
  m.e2e().sync_host();
  const auto ref = brute_neighbors(m.host_view(), need);
  auto eo = m.e2e_offsets().host_view();
  auto el = m.e2e().host_view();
  bool ok = true;
  for (index_t e = 0; e < m.num_elements(); ++e) {
    std::vector<index_t> got(el.data() + eo[e], el.data() + eo[e + 1]);
    std::sort(got.begin(), got.end());
    ok = ok && got == ref[static_cast<std::size_t>(e)];
  }
  return ok;
}

// Traversal and queries on the device against host brute force.
template <class L>
void traversal_for_layout() {
  for (auto& p : ptest::exec_pairs(false)) {
    // 2D quads on the unit square.
    const index_t nx = 9, ny = 6;
    auto q = gen::make_strip_partition<double, std::int32_t, L>(nx, ny, 0, 1, p.host, p.dev);
    q.sync_device();
    PT_CHECK(neighbors_match(q, 2));
    DualArray<std::int32_t> val(p.host, p.dev, q.num_vertices());
    algo::vertex_valence(q, val.device_view());
    val.modify_device();
    val.sync_host();
    PT_CHECK(val.host_view()[0] == 1 && val.host_view()[1] == 2 && val.host_view()[nx + 1] == 4);
    DualArray<double> area(p.host, p.dev, q.num_elements());
    algo::element_measure(q, area.device_view());
    const auto av = area.device_view();
    const double total = parallel_reduce_sum<double>(*p.dev, av.size(), PORTEX_LAMBDA(index_t e, double& a) { a += av[e]; });
    PT_CHECK_NEAR(total, 1.0, 1e-13);
    const auto box = algo::bounding_box(q);
    PT_CHECK(box.lo.x == 0.0 && box.lo.y == 0.0 && box.hi.x == 1.0 && box.hi.y == 1.0 && box.hi.z == 0.0);

    // Nearest vertex for scattered query points (ties: smallest index).
    const index_t nq = 37;
    DualMatrix<double, L> qp(p.host, p.dev, nq, 3);
    for (index_t i = 0; i < nq; ++i) {
      const double t = 0.37 * static_cast<double>(i);
      qp.host_view()(i, 0) = 0.5 + 0.6 * std::sin(t);
      qp.host_view()(i, 1) = 0.5 + 0.6 * std::cos(1.3 * t);
      qp.host_view()(i, 2) = 0.1 * static_cast<double>(i % 3);
    }
    qp.modify_host();
    qp.sync_device();
    DualArray<std::int32_t> near(p.host, p.dev, nq);
    algo::nearest_vertex<double, std::int32_t, L, L>(q, qp.device_view(), near.device_view());
    near.modify_device();
    near.sync_host();
    const auto hv = q.host_view();
    bool ok = true;
    for (index_t i = 0; i < nq; ++i) {
      const Vec3<double> x{qp.host_view()(i, 0), qp.host_view()(i, 1), qp.host_view()(i, 2)};
      index_t best = 0;
      for (index_t v = 1; v < hv.nv; ++v) {
        const auto d1 = hv.point(v) - x, d0 = hv.point(best) - x;
        if (dot(d1, d1) < dot(d0, d0)) best = v;
      }
      ok = ok && near.host_view()[i] == best;
    }
    PT_CHECK(ok);

    // Mixed polygons: area against a host fan formula.
    auto mx = make_mixed<L>(p.host, p.dev);
    mx.sync_device();
    DualArray<double> ma(p.host, p.dev, mx.num_elements());
    algo::element_measure(mx, ma.device_view());
    ma.modify_device();
    ma.sync_host();
    const auto mh = mx.host_view();
    for (index_t e = 0; e < mx.num_elements(); ++e) {
      Vec3<double> a{0, 0, 0};
      const auto p0 = mh.point(mh.node(e, 0));
      for (index_t j = 1; j + 1 < mh.num_nodes(e); ++j)
        a += cross(mh.point(mh.node(e, j)) - p0, mh.point(mh.node(e, j + 1)) - p0);
      PT_CHECK_NEAR(ma.host_view()[e], 0.5 * norm(a), 1e-14);
    }

    // 3D hexahedra: face neighbors and volumes.
    auto hx = make_hex_grid<L>(3, 0.5, p.host, p.dev);
    hx.sync_device();
    PT_CHECK(neighbors_match(hx, 3));
    PT_CHECK(hx.e2e_offsets().host_view()[1] == 3);    // corner hex: 3 face neighbors
    PT_CHECK(hx.e2e_offsets().host_view()[14] - hx.e2e_offsets().host_view()[13] == 6);  // center hex
    DualArray<double> vol(p.host, p.dev, hx.num_elements());
    algo::element_measure(hx, vol.device_view());
    vol.modify_device();
    vol.sync_host();
    bool vok = true;
    for (index_t e = 0; e < hx.num_elements(); ++e) vok = vok && std::fabs(vol.host_view()[e] - 0.125) < 1e-15;
    PT_CHECK(vok);
  }
}

// Hexahedra with non-planar faces: the measure is the volume of the
// trilinear map. Analytic references: lifting nodes 5 and 7 of the unit cube
// by a gives the saddle top z = 1 + a (u (1 - v) + (1 - u) v), volume
// 1 + a / 2 (a tet split along a diagonal gives 1 + a / 3); an affine image
// of the unit cube has volume |det A|.
template <class L>
void warped_hex_for_layout() {
  const double a = 0.5;
  const double A[3][3] = {{1.3, 0.2, -0.1}, {0.4, 0.9, 0.3}, {-0.2, 0.1, 1.7}};
  const double detA = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                      A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                      A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  const double cube[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  for (auto& p : ptest::exec_pairs(false)) {
    MeshL<L> m(p.host, p.dev);
    m.allocate(3, 16, 2, 16);
    for (int i = 0; i < 8; ++i) {
      const double lift = (i == 5 || i == 7) ? a : 0.0;
      m.host_view().set_point(i, {cube[i][0], cube[i][1], cube[i][2] + lift});
      Vec3<double> y{0, 0, 0};
      for (int r = 0; r < 3; ++r) y[r] = A[r][0] * cube[i][0] + A[r][1] * cube[i][1] + A[r][2] * cube[i][2];
      m.host_view().set_point(8 + i, y);
    }
    for (int e = 0; e < 3; ++e) m.offsets().host_view()[e] = 8 * e;
    for (int k = 0; k < 16; ++k) m.connectivity().host_view()[k] = k;
    m.mark_all_host_modified();
    m.sync_device();
    DualArray<double> vol(p.host, p.dev, 2);
    algo::element_measure(m, vol.device_view());
    vol.modify_device();
    vol.sync_host();
    PT_CHECK_NEAR(vol.host_view()[0], 1.0 + 0.5 * a, 1e-14);
    PT_CHECK_NEAR(vol.host_view()[1], std::fabs(detA), 1e-14);
  }
}

void test_warped_hex() {
  warped_hex_for_layout<LayoutRight>();
  warped_hex_for_layout<LayoutLeft>();
}

void test_traversal() {
  traversal_for_layout<LayoutRight>();
  traversal_for_layout<LayoutLeft>();
}

void test_generator() {
  auto h = make_host_executor(false);
  auto full = gen::make_strip_partition(5, 4, 0, 1, h, h);
  PT_CHECK(full.num_vertices() == 20 && full.num_elements() == 12);
  full.validate_host();
  // 3 ranks over 4 rows: owned rows {0}, {1}, {2,3}; local rows with ghosts.
  index_t total_owned = 0;
  for (int r = 0; r < 3; ++r) {
    auto part = gen::make_strip_partition(5, 4, r, 3, h, h);
    part.validate_host();
    for (index_t v = 0; v < part.num_vertices(); ++v) total_owned += part.owner().host_view()[v] == r;
  }
  PT_CHECK(total_owned == 20);
  PT_CHECK(gen::strip_row_owner(3, 4, 3) == 2 && gen::strip_row_owner(0, 4, 3) == 0);
  PT_CHECK_THROWS(gen::make_strip_partition(5, 2, 0, 3, h, h));
}

int main() {
  std::printf("test_mesh\n");
  ptest::exec_pairs(true);
  ptest::run("text format round trip is lossless", test_text_roundtrip);
  ptest::run("legacy prototype format reader", test_legacy_reader);
  ptest::run("validation catches corrupt meshes", test_validation);
  ptest::run("vertex to element adjacency", test_vertex_to_element);
  ptest::run("device algorithms match host reference", test_algorithms);
  ptest::run("load -> device -> sync -> write workflow", test_workflow);
  ptest::run("interleaved coordinates and Vec3 accessors", test_coordinate_layout);
  ptest::run("strip partition generator", test_generator);
  ptest::run("hex volume is exact for trilinear (warped) hexahedra", test_warped_hex);
  ptest::run("traversal and queries (both layouts): neighbors, valence, measure, bbox, nearest", test_traversal);
  return ptest::finish();
}
