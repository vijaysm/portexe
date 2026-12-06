// Distributed field smoothing with halo exchange on hybrid nodes.
//
// Each rank owns a strip of a global nx-by-ny quad grid plus one ghost row on
// each side, is bound to a GPU by its node local rank (or runs on the host
// when no GPU is visible), and iterates
//   u_elem = mean of u over element nodes        (device kernel)
//   u      = mean of u_elem over vertex elements (device kernel)
//   halo exchange of u                           (device pack, MPI, unpack)
// Output: global L2 norm per checkpoint, timings, and a .pvtu for ParaView.
//
// Usage: mpiexec -n P mpi_smoothing [nx=512] [ny=512] [iters=50] [out=smooth]
// Set PORTEX_GPU_AWARE_MPI=1 to pass device pointers straight to MPI.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "portex/mpi.hpp"
#include "portex/portex.hpp"

using namespace portex;

// Root mean square over owned vertices (ghosts are masked out). Collective.
double rms(const Executor& dev, View<const double> fv, View<const double> ov, index_t nglobal) {
  const double local = parallel_reduce_sum<double>(dev, fv.size(), PORTEX_LAMBDA(index_t i, double& a) {
    a += ov[i] * fv[i] * fv[i];
  });
  double global = 0;
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return std::sqrt(global / static_cast<double>(nglobal));
}

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  int rc = 0;
  try {
    const index_t nx = argc > 1 ? std::atoll(argv[1]) : 512;
    const index_t ny = argc > 2 ? std::atoll(argv[2]) : 512;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
    const std::string out = argc > 4 ? argv[4] : "smooth";

    auto dev = mpi::make_rank_device_executor(MPI_COMM_WORLD);
    auto host = make_host_executor(true, dev->is_gpu());
    if (rank == 0)
      std::printf("ranks=%d grid=%lldx%lld iters=%d device=%s gpu_aware_mpi=%d\n", size,
                  static_cast<long long>(nx), static_cast<long long>(ny), iters, dev->name().c_str(),
                  mpi::gpu_aware_from_env() ? 1 : 0);

    auto mesh = gen::make_strip_partition(nx, ny, rank, size, host, dev);
    mesh.build_vertex_to_element();
    auto& u = mesh.add_field("u", EntityKind::Vertex);
    auto& tmp = mesh.add_field("u_next", EntityKind::Vertex);
    auto& ue = mesh.add_field("u_elem", EntityKind::Element);
    {
      const auto hv = mesh.host_view();
      auto h = u.data.host_view().vec();
      for (index_t v = 0; v < mesh.num_vertices(); ++v) {  // rough initial field
        const auto p = hv.point(v);
        h[v] = std::sin(40.0 * p.x) * std::cos(31.0 * p.y) + (p.x > 0.5 ? 1.0 : 0.0);
      }
    }
    mesh.sync_device();
    auto halo = mpi::HaloExchange<std::int32_t>::from_owners(MPI_COMM_WORLD, host, dev, mesh.owner().host_view(),
                                                              mesh.global_id().host_view());

    // Owned mask on the device for norms (ghosts must not be counted twice).
    DualArray<double> owned(host, dev, mesh.num_vertices());
    for (index_t v = 0; v < mesh.num_vertices(); ++v) owned.host_view()[v] = mesh.owner().host_view()[v] == rank;
    owned.modify_host();
    owned.sync_device();

    auto* cur = &u.data;
    auto* nxt = &tmp.data;
    double t_compute = 0, t_halo = 0;
    // Collectives must be called by every rank: compute first, print on rank 0.
    const double r0 = rms(*dev, cur->device_view().vec(), owned.device_view(), nx * ny);
    if (rank == 0) std::printf("iter %4d  rms(u) = %.12f\n", 0, r0);
    for (int it = 1; it <= iters; ++it) {
      double t0 = MPI_Wtime();
      algo::element_mean_of_vertex_field<double, std::int32_t>(mesh, cur->device_view().vec(), ue.data.device_view().vec());
      algo::vertex_mean_of_element_field<double, std::int32_t>(mesh, ue.data.device_view().vec(), nxt->device_view().vec());
      nxt->modify_device();
      dev->synchronize();
      double t1 = MPI_Wtime();
      halo.exchange(*nxt);
      dev->synchronize();
      double t2 = MPI_Wtime();
      t_compute += t1 - t0;
      t_halo += t2 - t1;
      std::swap(cur, nxt);
      const double r = rms(*dev, cur->device_view().vec(), owned.device_view(), nx * ny);  // collective: every rank calls it
      if (rank == 0 && (it % 10 == 0 || it == iters)) std::printf("iter %4d  rms(u) = %.12f\n", it, r);
    }

    double tc = 0, th = 0;
    MPI_Reduce(&t_compute, &tc, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&t_halo, &th, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
      std::printf("max over ranks, per iteration: compute %.3f ms, halo %.3f ms (%s)\n", 1e3 * tc / iters,
                  1e3 * th / iters, halo.staged() ? "host staged" : "direct");

    // Make sure the field written is the final one, then write VTK pieces.
    if (cur != &u.data) {
      u.data.device_storage().copy_from(cur->device_storage(), Sync::Blocking);
      u.data.modify_device();
    }
    const std::string piece = out + "_" + std::to_string(rank) + ".vtu";
    io::write_vtu(mesh, piece);
    if (rank == 0) {
      std::vector<std::string> pieces;
      for (int r = 0; r < size; ++r) pieces.push_back(out + "_" + std::to_string(r) + ".vtu");
      io::write_pvtu(mesh, out + ".pvtu", pieces);
      std::printf("wrote %s.pvtu (%d pieces)\n", out.c_str(), size);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d error: %s\n", rank, e.what());
    rc = 1;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  MPI_Finalize();
  return rc;
}
