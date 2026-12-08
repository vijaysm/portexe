// MPI tests (run under mpiexec with 1..N ranks):
//  1. halo plan consistency (global send total == global receive total)
//  2. ghost values equal their owners' values after exchange (several types,
//     ncomp 1 and 3)
//  3. partition independence: an iterated smoothing with halo exchanges on
//     P ranks matches the same computation on one rank to 1e-12.
#include <algorithm>
#include <map>

#include "portex/mpi.hpp"
#include "portex_test.hpp"

using namespace portex;
using M = Mesh<double, std::int32_t>;

int g_rank = 0, g_size = 1;
const index_t NX = 23, NY = 17;

double init_value(std::int64_t gid) { return std::sin(0.37 * static_cast<double>(gid)) + 0.001 * static_cast<double>(gid); }

void test_plan_consistency() {
  for (auto& p : ptest::exec_pairs(false)) {
    auto m = gen::make_strip_partition(NX, NY, g_rank, g_size, p.host, p.host);
    auto halo = mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, p.host, p.dev, m.owner().host_view(),
                                                              m.global_id().host_view());
    long long s = halo.send_count(), r = halo.recv_count(), gs = 0, gr = 0;
    MPI_Allreduce(&s, &gs, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&r, &gr, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    PT_CHECK(gs == gr);
    // Strip partition: every interior strip boundary contributes 2 ghost rows.
    PT_CHECK(gr == 2 * NX * (g_size - 1));
    PT_CHECK(halo.staged() == (p.dev->memory_space() == MemorySpace::Device && !halo.gpu_aware()));
  }
}

// Device binding: every rank follows device = node local rank mod visible
// GPUs; where every rank of a node sees at least as many GPUs as the node has
// ranks, the ranks must sit on distinct physical GPUs (PCI bus ids). Rank 0
// prints the table (the multi GPU evidence on real nodes).
void test_device_binding() {
  auto dev = mpi::make_rank_device_executor(MPI_COMM_WORLD);
  const auto bs = mpi::gather_device_bindings(MPI_COMM_WORLD, *dev);
  std::map<std::string, std::pair<int, int>> distinct;
  const std::string err = mpi::check_device_bindings(bs, &distinct);
  if (g_rank == 0) {
    for (const auto& b : bs)
      std::printf("  binding: rank %d node %s local %d/%d visible %d device %d pci %s\n", b.rank, b.node.c_str(),
                  b.local_rank, b.local_size, b.visible, b.device, b.pci.empty() ? "-" : b.pci.c_str());
    for (const auto& kv : distinct)
      std::printf("  binding: node %s: %d rank(s) on %d distinct GPU(s)\n", kv.first.c_str(), kv.second.first,
                  kv.second.second);
    if (!err.empty()) std::printf("  binding errors: %s\n", err.c_str());
  }
  PT_CHECK(err.empty());
  bool all_see_enough = true;
  for (const auto& b : bs)
    if (b.node == bs[static_cast<std::size_t>(g_rank)].node) all_see_enough = all_see_enough && b.visible >= b.local_size;
  if (all_see_enough) PT_CHECK(distinct[bs[static_cast<std::size_t>(g_rank)].node].second == bs[static_cast<std::size_t>(g_rank)].local_size);
}

// The binding check itself, on synthetic 4 GPU nodes.
void test_binding_check_synthetic() {
  auto table = [](const int dev[4], const char* const pci[4], int visible) {
    std::vector<mpi::DeviceBinding> bs(4);
    for (int r = 0; r < 4; ++r) bs[static_cast<std::size_t>(r)] = {"n0", r, r, 4, visible, dev[r], pci[r]};
    return bs;
  };
  const char* const four[4] = {"0000:03:00.0", "0000:41:00.0", "0000:82:00.0", "0000:C1:00.0"};
  const char* const same[4] = {"0000:03:00.0", "0000:03:00.0", "0000:03:00.0", "0000:03:00.0"};
  const int good[4] = {0, 1, 2, 3}, bad[4] = {0, 1, 1, 3}, one[4] = {0, 0, 0, 0};
  std::map<std::string, std::pair<int, int>> d;
  PT_CHECK(mpi::check_device_bindings(table(good, four, 4), &d).empty() && d["n0"].first == 4 && d["n0"].second == 4);
  PT_CHECK(!mpi::check_device_bindings(table(bad, four, 4), &d).empty());
  // --gpus-per-task=1: each rank sees one GPU (device 0), distinct hardware.
  PT_CHECK(mpi::check_device_bindings(table(one, four, 1), &d).empty() && d["n0"].second == 4);
  // Four ranks on one GPU: rule holds, one distinct GPU.
  PT_CHECK(mpi::check_device_bindings(table(one, same, 1), &d).empty() && d["n0"].second == 1);
}

// Invalid input on a single rank must throw on every rank (not leave the
// others waiting in a collective): a duplicated owned global id on rank 0,
// then an out of range owner on the last rank.
void test_invalid_plan_input() {
  auto h = make_host_executor(false);
  {
    auto m = gen::make_strip_partition(NX, NY, g_rank, g_size, h, h);
    if (g_rank == 0) {
      auto o = m.owner().host_view();
      auto g = m.global_id().host_view();
      index_t first = -1;
      for (index_t v = 0; v < m.num_vertices(); ++v)
        if (o[v] == 0) {
          if (first < 0)
            first = v;
          else {
            g[v] = g[first];
            break;
          }
        }
    }
    PT_CHECK_THROWS(mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, h, h, m.owner().host_view(),
                                                                 m.global_id().host_view()));
  }
  {
    auto m = gen::make_strip_partition(NX, NY, g_rank, g_size, h, h);
    if (g_rank == g_size - 1) m.owner().host_view()[0] = g_size;
    PT_CHECK_THROWS(mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, h, h, m.owner().host_view(),
                                                                 m.global_id().host_view()));
  }
}

// A GPU aware request that the MPI library says it cannot serve must throw
// (on every rank) instead of crashing inside MPI with a device pointer.
void test_gpu_aware_guard() {
  const auto support = mpi::mpi_gpu_support();
  for (auto& p : ptest::exec_pairs(false)) {
    if (!p.dev->is_gpu() || support != mpi::MpiGpuSupport::No) continue;
    auto m = gen::make_strip_partition(NX, NY, g_rank, g_size, p.host, p.host);
    PT_CHECK_THROWS(mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, p.host, p.dev, m.owner().host_view(),
                                                                 m.global_id().host_view(), true));
  }
}

template <class T>
void check_exchange(const ptest::ExecPair& p, int ncomp) {
  auto m = gen::make_strip_partition(NX, NY, g_rank, g_size, p.host, p.dev);
  m.sync_device();
  auto halo = mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, p.host, p.dev, m.owner().host_view(),
                                                            m.global_id().host_view());
  const index_t nv = m.num_vertices();
  DualArray<T> f(p.host, p.dev, nv * ncomp);
  auto gid = m.global_id().host_view();
  auto own = m.owner().host_view();
  for (index_t v = 0; v < nv; ++v)
    for (int c = 0; c < ncomp; ++c)
      f.host_view()[v * ncomp + c] = own[v] == g_rank ? static_cast<T>(gid[v] * 10 + c) : static_cast<T>(-1);
  f.modify_host();
  f.sync_device();
  halo.exchange(f, ncomp);
  PT_CHECK(f.need_sync_host() || f.aliased());
  f.sync_host();
  bool ok = true;
  for (index_t v = 0; v < nv; ++v)
    for (int c = 0; c < ncomp; ++c) ok = ok && f.host_view()[v * ncomp + c] == static_cast<T>(gid[v] * 10 + c);
  PT_CHECK(ok);
}

void test_exchange() {
  for (auto& p : ptest::exec_pairs(false)) {
    check_exchange<double>(p, 1);
    check_exchange<double>(p, 3);
    check_exchange<float>(p, 2);
    check_exchange<std::int64_t>(p, 1);
  }
}

// Coordinates are an interleaved 3 component vertex array, so the halo
// exchange can refresh ghost positions directly (e.g. after mesh motion).
template <class L>
void coordinate_exchange_for_layout() {
  for (auto& p : ptest::exec_pairs(false)) {
    auto m = gen::make_strip_partition<double, std::int32_t, L>(NX, NY, g_rank, g_size, p.host, p.dev);
    auto halo = mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, p.host, p.dev, m.owner().host_view(),
                                                              m.global_id().host_view());
    auto hv = m.host_view();
    std::vector<Vec3<double>> expect(static_cast<std::size_t>(m.num_vertices()));
    for (index_t v = 0; v < m.num_vertices(); ++v) {
      expect[static_cast<std::size_t>(v)] = hv.point(v);
      if (m.owner().host_view()[v] != g_rank) hv.set_point(v, {-9.0, -9.0, -9.0});  // corrupt ghosts
    }
    m.coords().modify_host();
    m.sync_device();
    halo.exchange(m.coords());  // nv x 3 matrix in device layout L
    m.sync_host();
    bool ok = true;
    for (index_t v = 0; v < m.num_vertices(); ++v) {
      const auto q = hv.point(v), e = expect[static_cast<std::size_t>(v)];
      ok = ok && q.x == e.x && q.y == e.y && q.z == e.z;
    }
    PT_CHECK(ok);
  }
}

void test_coordinate_exchange() {
  coordinate_exchange_for_layout<LayoutRight>();
  coordinate_exchange_for_layout<LayoutLeft>();
}

// Returns gid -> value for owned vertices after `iters` smoothing steps.
std::map<std::int64_t, double> smooth(MPI_Comm comm, const ptest::ExecPair& p, int iters) {
  int rank = 0, size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);
  auto m = gen::make_strip_partition(NX, NY, rank, size, p.host, p.dev);
  m.build_vertex_to_element();
  auto& u = m.add_field("u", EntityKind::Vertex);
  auto& un = m.add_field("u_new", EntityKind::Vertex);
  auto& ue = m.add_field("u_elem", EntityKind::Element);
  for (index_t v = 0; v < m.num_vertices(); ++v) u.data.host_view()(v, 0) = init_value(m.global_id().host_view()[v]);
  m.sync_device();
  auto halo = mpi::HaloExchange<std::int32_t>::from_owners(comm, p.host, p.dev, m.owner().host_view(),
                                                            m.global_id().host_view());
  auto* cur = &u.data;
  auto* nxt = &un.data;
  for (int it = 0; it < iters; ++it) {
    algo::element_mean_of_vertex_field<double, std::int32_t>(m, cur->device_view().vec(), ue.data.device_view().vec());
    algo::vertex_mean_of_element_field<double, std::int32_t>(m, ue.data.device_view().vec(), nxt->device_view().vec());
    nxt->modify_device();
    halo.exchange(*nxt);
    std::swap(cur, nxt);
  }
  cur->sync_host();
  std::map<std::int64_t, double> out;
  for (index_t v = 0; v < m.num_vertices(); ++v)
    if (m.owner().host_view()[v] == rank) out[m.global_id().host_view()[v]] = cur->host_view()(v, 0);
  return out;
}

void test_partition_independence() {
  const int iters = 12;
  for (auto& p : ptest::exec_pairs(false)) {
    auto local = smooth(MPI_COMM_WORLD, p, iters);
    // Gather (gid, value) pairs on rank 0.
    std::vector<std::int64_t> gids;
    std::vector<double> vals;
    for (auto& kv : local) {
      gids.push_back(kv.first);
      vals.push_back(kv.second);
    }
    int n = static_cast<int>(gids.size());
    std::vector<int> counts(static_cast<std::size_t>(g_size)), displ(static_cast<std::size_t>(g_size), 0);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    int total = 0;
    for (int r = 0; r < g_size; ++r) {
      displ[static_cast<std::size_t>(r)] = total;
      total += counts[static_cast<std::size_t>(r)];
    }
    std::vector<std::int64_t> all_g(static_cast<std::size_t>(g_rank == 0 ? total : 0));
    std::vector<double> all_v(all_g.size());
    MPI_Gatherv(gids.data(), n, MPI_INT64_T, all_g.data(), counts.data(), displ.data(), MPI_INT64_T, 0,
                MPI_COMM_WORLD);
    MPI_Gatherv(vals.data(), n, MPI_DOUBLE, all_v.data(), counts.data(), displ.data(), MPI_DOUBLE, 0,
                MPI_COMM_WORLD);
    if (g_rank == 0) {
      auto serial = smooth(MPI_COMM_SELF, p, iters);
      PT_CHECK(static_cast<index_t>(total) == NX * NY);
      PT_CHECK(serial.size() == static_cast<std::size_t>(NX * NY));
      double maxdiff = 0;
      for (std::size_t k = 0; k < all_g.size(); ++k)
        maxdiff = std::max(maxdiff, std::fabs(all_v[k] - serial.at(all_g[k])));
      PT_CHECK_NEAR(maxdiff, 0.0, 1e-12);
      std::printf("  %-24s P=%d max |parallel - serial| = %.3e\n", p.name.c_str(), g_size, maxdiff);
    }
  }
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &g_size);
  ptest::quiet() = g_rank != 0;
  if (g_rank == 0) {
    const auto s = mpi::mpi_gpu_support();
    std::printf("test_halo_mpi on %d rank(s); MPI device buffer support: %s\n", g_size,
                s == mpi::MpiGpuSupport::Yes ? "yes" : (s == mpi::MpiGpuSupport::No ? "no" : "unknown"));
    ptest::exec_pairs(true);
  }
  ptest::run("device binding (node local rank mod visible GPUs)", test_device_binding);
  ptest::run("binding check on synthetic 4 GPU nodes", test_binding_check_synthetic);
  ptest::run("halo plan consistency", test_plan_consistency);
  ptest::run("invalid plan input throws on every rank", test_invalid_plan_input);
  ptest::run("GPU aware request refused when MPI lacks device support", test_gpu_aware_guard);
  ptest::run("ghost values match owners (double/float/int64, ncomp 1..3)", test_exchange);
  ptest::run("coordinate halo exchange (nv x 3, both device layouts)", test_coordinate_exchange);
  ptest::run("smoothing is partition independent", test_partition_independence);
  int local = ptest::failures(), global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  MPI_Finalize();
  return global ? 1 : 0;
}
