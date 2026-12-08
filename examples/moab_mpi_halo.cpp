// Partitioned MOAB mesh -> one device per rank -> halo exchange -> verify.
//
// Usage: mpiexec -n P moab_mpi_halo <partitioned .h5m> [iters=20]
//
// Each rank reads its parts with MOAB (READ_PART, shared entities resolved,
// one layer of ghost elements bridged by vertices), imports owned + ghost
// elements with ParallelComm vertex owners and MOAB GLOBAL_IDs, binds to a
// GPU by node local rank (several ranks may share one GPU), and iterates on
// the device
//   u_elem = mean of u over element nodes
//   u      = mean of u_elem over the vertex's elements
//   halo exchange of u (owners -> shared and ghost copies)
// The ghost layer makes the element set of every owned vertex complete, so
// the result must not depend on the partition. Checks (exit status 2 on
// failure):
//   1. per rank: the device copy of the local part (adjacency, valence,
//      centroids, box, nearest vertex) against MOAB (tests/moab_verify.hpp)
//   2. rank 0 reads the whole file serially and runs the same kernels; u at
//      every owned vertex must match by GLOBAL_ID (|diff| <= 1e-12, the
//      summation order differs), every vertex must be owned exactly once,
//      and the measure summed over owned elements must equal the serial one.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "moab/Core.hpp"
#include "moab/ParallelComm.hpp"
#include "moab_verify.hpp"
#include "portex/moab/adapter.hpp"
#include "portex/mpi.hpp"
#include "portex/portex.hpp"

using namespace portex;
using Binding = moab_bridge::Binding<double, std::int32_t, DefaultDeviceLayout>;

// Same initial field in the serial and the parallel run (from coordinates).
void init_field(Binding& b, DualMatrix<double>& u) {
  const auto hv = b.mesh.host_view();
  auto h = u.host_view().vec();
  for (index_t v = 0; v < b.mesh.num_vertices(); ++v) {
    const auto p = hv.point(v);
    h[v] = std::sin(7.0 * p.x + 1.0) * std::cos(5.0 * p.y - 0.5) + 0.3 * std::sin(3.0 * p.z);
  }
  u.modify_host();
  u.sync_device();
}

// One smoothing step on the device: u <- vertex mean of element means of u.
void smooth(Binding& b, DualMatrix<double>& u, DualMatrix<double>& ue, DualMatrix<double>& tmp) {
  algo::element_mean_of_vertex_field<double, std::int32_t>(b.mesh, u.device_view().vec(), ue.device_view().vec());
  algo::vertex_mean_of_element_field<double, std::int32_t>(b.mesh, ue.device_view().vec(), tmp.device_view().vec());
  u.device_storage().copy_from(tmp.device_storage(), Sync::Blocking);
  u.modify_device();
}

double owned_measure(Binding& b, const std::vector<char>& owned_elem) {
  DualArray<double> meas(b.mesh.host_executor(), b.mesh.device_executor(), b.mesh.num_elements());
  algo::element_measure(b.mesh, meas.device_view());
  meas.modify_device();
  meas.sync_host();
  double s = 0;
  for (index_t e = 0; e < b.mesh.num_elements(); ++e) s += owned_elem[static_cast<std::size_t>(e)] ? meas.host_view()[e] : 0;
  return s;
}

// Device copy of the local part against MOAB's own answers.
moab_verify::Report verify_part(moab::Interface& mb, int dim, Binding& b) {
  auto& m = b.mesh;
  auto host = m.host_executor();
  auto dev = m.device_executor();
  algo::build_element_neighbors(m);
  DualMatrix<double> cent(host, dev, m.num_elements(), 3), val(host, dev, m.num_vertices(), 1);
  algo::element_centroids(m, cent.device_view());
  DualArray<std::int32_t> ival(host, dev, m.num_vertices());
  algo::vertex_valence(m, ival.device_view());
  const auto iv = ival.device_view();
  const auto vv = val.device_view().vec();
  parallel_for(*dev, m.num_vertices(), PORTEX_LAMBDA(index_t v) { vv[v] = static_cast<double>(iv[v]); });
  const auto box = algo::bounding_box(m);
  const index_t nq = 16;
  DualMatrix<double> q(host, dev, nq, 3);
  for (index_t i = 0; i < nq; ++i)
    for (int d = 0; d < 3; ++d) {
      const double t = std::fmod(0.5 + (0.8191725133961645 - 0.15 * d) * static_cast<double>(i + 1), 1.0);
      q.host_view()(i, d) = box.lo[d] + t * (box.hi[d] - box.lo[d]);
    }
  q.modify_host();
  q.sync_device();
  DualArray<std::int32_t> near(host, dev, nq);
  algo::nearest_vertex<double, std::int32_t, DefaultDeviceLayout, DefaultDeviceLayout>(m, q.device_view(), near.device_view());
  cent.modify_device();
  val.modify_device();
  near.modify_device();
  cent.sync_host();
  val.sync_host();
  near.sync_host();
  m.e2e_offsets().sync_host();
  m.e2e().sync_host();
  return moab_verify::compare(mb, dim, b, cent.host_view(), val.host_view().vec(), box, q.host_view(), near.host_view(),
                              nq, 1e-13);
}

int run(int rank, int size, const std::string& file, int iters) {
  auto dev = mpi::make_rank_device_executor(MPI_COMM_WORLD);
  auto host = make_host_executor(true, dev->is_gpu());

  // ------------------------------------------------ parallel read with MOAB
  moab::Core mb;
  moab::ParallelComm pcomm(&mb, MPI_COMM_WORLD);
  const std::string opts = "PARALLEL=READ_PART;PARTITION=PARALLEL_PARTITION;PARALLEL_RESOLVE_SHARED_ENTS";
  PORTEX_REQUIRE(mb.load_file(file.c_str(), nullptr, opts.c_str()) == moab::MB_SUCCESS,
                 "parallel read of '" << file << "' failed (is it partitioned?)");
  int ldim = 0;
  for (int d = 3; d >= 1 && ldim == 0; --d) {
    int n = 0;
    mb.get_number_entities_by_dimension(0, d, n);
    if (n > 0) ldim = d;
  }
  int dim = 0;
  MPI_Allreduce(&ldim, &dim, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
  PORTEX_REQUIRE(dim >= 1, "no elements in '" << file << "'");
  PORTEX_REQUIRE(pcomm.exchange_ghost_cells(dim, 0, 1, 0, true) == moab::MB_SUCCESS, "exchange_ghost_cells");
  moab::Range verts;
  mb.get_entities_by_dimension(0, 0, verts);
  moab::Tag gid_tag = mb.globalId_tag();
  PORTEX_REQUIRE(pcomm.exchange_tags(gid_tag, verts) == moab::MB_SUCCESS, "exchange_tags(GLOBAL_ID)");

  auto b = moab_bridge::import(mb, 0, dim, host, dev, &pcomm);
  auto& m = b.mesh;
  m.build_vertex_to_element();
  m.sync_device();
  std::vector<char> owned_elem(static_cast<std::size_t>(m.num_elements()));
  {
    index_t e = 0;
    for (auto it = b.elems.begin(); it != b.elems.end(); ++it, ++e) {
      int o = -1;
      pcomm.get_owner(*it, o);
      owned_elem[static_cast<std::size_t>(e)] = o == rank;
    }
  }
  long long counts[4] = {0, 0, 0, 0};  // owned verts, all verts, owned elems, all elems
  for (index_t v = 0; v < m.num_vertices(); ++v) counts[0] += m.owner().host_view()[v] == rank;
  counts[1] = m.num_vertices();
  for (char c : owned_elem) counts[2] += c;
  counts[3] = m.num_elements();
  std::vector<long long> all(static_cast<std::size_t>(4 * size));
  MPI_Gather(counts, 4, MPI_LONG_LONG, all.data(), 4, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf("moab_mpi_halo: %s, dim %d, %d rank(s), device %s, %s halo\n", file.c_str(), dim, size,
                dev->name().c_str(), mpi::gpu_aware_from_env() ? "GPU aware" : "host staged");
    for (int r = 0; r < size; ++r)
      std::printf("  rank %d: %lld/%lld owned/local vertices, %lld/%lld owned/local elements\n", r,
                  all[static_cast<std::size_t>(4 * r)], all[static_cast<std::size_t>(4 * r + 1)],
                  all[static_cast<std::size_t>(4 * r + 2)], all[static_cast<std::size_t>(4 * r + 3)]);
  }

  // ------------------------------------------------ device smoothing + halo
  auto halo = mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, host, dev, m.owner().host_view(),
                                                            m.global_id().host_view());
  DualMatrix<double> u(host, dev, m.num_vertices(), 1), tmp(host, dev, m.num_vertices(), 1),
      ue(host, dev, m.num_elements(), 1);
  init_field(b, u);
  halo.exchange(u);  // ghosts start from their owners' values (same as serial)
  double t_halo = 0;
  for (int it = 0; it < iters; ++it) {
    smooth(b, u, ue, tmp);
    dev->synchronize();
    const double t0 = MPI_Wtime();
    halo.exchange(u);
    dev->synchronize();
    t_halo += MPI_Wtime() - t0;
  }
  u.sync_host();
  const double area = owned_measure(b, owned_elem);
  double total = 0;
  MPI_Reduce(&area, &total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

  // Owned (gid, u) pairs to rank 0.
  std::vector<double> mine;  // gid, u interleaved
  for (index_t v = 0; v < m.num_vertices(); ++v)
    if (m.owner().host_view()[v] == rank) {
      mine.push_back(static_cast<double>(m.global_id().host_view()[v]));
      mine.push_back(u.host_view()(v, 0));
    }
  int n = static_cast<int>(mine.size());
  std::vector<int> ns(static_cast<std::size_t>(size)), displ(static_cast<std::size_t>(size), 0);
  MPI_Gather(&n, 1, MPI_INT, ns.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  for (int r = 1; r < size; ++r) displ[static_cast<std::size_t>(r)] = displ[static_cast<std::size_t>(r - 1)] + ns[static_cast<std::size_t>(r - 1)];
  std::vector<double> gathered(rank == 0 ? static_cast<std::size_t>(displ.back() + ns.back()) : 0);
  MPI_Gatherv(mine.data(), n, MPI_DOUBLE, gathered.data(), ns.data(), displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

  // ------------------------------------------------ per rank MOAB oracle
  const auto rep = verify_part(mb, dim, b);
  long long bad_local = rep.mismatches(), bad_parts = 0;
  MPI_Reduce(&bad_local, &bad_parts, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  if (!rep.ok()) {
    std::printf("rank %d ", rank);
    rep.print();
  }

  int ok = 1;
  if (rank == 0) {
    // ---------------------------------------------- serial reference
    moab::Core mbs;
    PORTEX_REQUIRE(mbs.load_file(file.c_str()) == moab::MB_SUCCESS, "serial read of '" << file << "'");
    auto s = moab_bridge::import(mbs, 0, dim, host, dev);
    s.mesh.build_vertex_to_element();
    s.mesh.sync_device();
    DualMatrix<double> su(host, dev, s.mesh.num_vertices(), 1), stmp(host, dev, s.mesh.num_vertices(), 1),
        sue(host, dev, s.mesh.num_elements(), 1);
    init_field(s, su);
    for (int it = 0; it < iters; ++it) smooth(s, su, sue, stmp);
    su.sync_host();
    const double stotal = owned_measure(s, std::vector<char>(static_cast<std::size_t>(s.mesh.num_elements()), 1));
    std::map<std::int64_t, double> ref;
    for (index_t v = 0; v < s.mesh.num_vertices(); ++v) ref[s.mesh.global_id().host_view()[v]] = su.host_view()(v, 0);

    std::map<std::int64_t, int> seen;
    double maxdiff = 0, maxabs = 0;
    long long missing = 0;
    for (std::size_t k = 0; k + 1 < gathered.size(); k += 2) {
      const auto g = static_cast<std::int64_t>(gathered[k]);
      ++seen[g];
      const auto it = ref.find(g);
      if (it == ref.end()) {
        ++missing;
        continue;
      }
      maxdiff = std::max(maxdiff, std::fabs(gathered[k + 1] - it->second));
      maxabs = std::max(maxabs, std::fabs(it->second));
    }
    long long dup = 0;
    for (auto& kv : seen) dup += kv.second != 1;
    const long long uncovered = static_cast<long long>(ref.size()) - static_cast<long long>(seen.size()) + missing;
    const double rel_total = std::fabs(total - stotal) / std::max(std::fabs(stotal), 1e-300);
    ok = bad_parts == 0 && dup == 0 && uncovered == 0 && missing == 0 && maxdiff <= 1e-12 * std::max(1.0, maxabs) &&
         rel_total <= 1e-12;
    std::printf("after %d iterations: max |u_parallel - u_serial| = %.3e over %zu vertices (dup %lld, uncovered %lld)\n",
                iters, maxdiff, seen.size(), dup, uncovered);
    std::printf("measure over owned elements: parallel %.15g, serial %.15g (rel diff %.2e)\n", total, stotal, rel_total);
    std::printf("per rank device copy vs MOAB: %lld mismatches; halo %.3f ms per exchange (max over ranks: rank 0)\n",
                bad_parts, 1e3 * t_halo / std::max(iters, 1));
    std::printf("%s\n", ok ? "PASS" : "FAIL");
  }
  MPI_Bcast(&ok, 1, MPI_INT, 0, MPI_COMM_WORLD);
  return ok ? 0 : 2;
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 1;
  if (argc < 2) {
    if (rank == 0) std::fprintf(stderr, "usage: mpiexec -n P %s <partitioned .h5m> [iters=20]\n", argv[0]);
  } else {
    try {
      rc = run(rank, size, argv[1], argc > 2 ? std::atoi(argv[2]) : 20);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "rank %d error: %s\n", rank, e.what());
      MPI_Abort(MPI_COMM_WORLD, 1);
    }
  }
  MPI_Finalize();
  return rc;
}
