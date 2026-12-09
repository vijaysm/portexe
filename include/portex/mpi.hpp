// SPDX-License-Identifier: BSD-3-Clause
//
// MPI helpers for hybrid runs (requires PORTEX_ENABLE_MPI):
//
//  * node_info / make_rank_device_executor: bind each rank to a GPU using its
//    node local rank (MPI_Comm_split_type). If the launcher already restricts
//    visibility per rank (e.g. srun --gpus-per-task, CUDA_VISIBLE_DEVICES or
//    ROCR_VISIBLE_DEVICES), each rank sees one device and gets device 0.
//    Falls back to a host executor when no GPU is visible.
//
//  * HaloExchange: owner -> ghost update of DualArray data that lives on the
//    device. Pack and unpack run as kernels; the MPI transfer uses device
//    pointers when GPU aware MPI is enabled, otherwise it is staged through
//    pinned host buffers. GPU awareness is opt in (environment variable
//    PORTEX_GPU_AWARE_MPI=1 or the constructor flag) because passing device
//    pointers to an MPI without GPU support crashes rather than failing
//    cleanly. When the MPI library can say whether it supports the backend
//    (mpi_gpu_support(): MPICH >= 4 and Open MPI), a GPU aware request it
//    does not support throws instead of crashing.
#pragma once

#if !defined(PORTEX_ENABLE_MPI)
#error "portex/mpi.hpp requires PORTEX_ENABLE_MPI (configure with -DPORTEX_ENABLE_MPI=ON)"
#endif

#include <mpi.h>
#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>  // MPIX_Query_cuda_support / MPIX_Query_rocm_support
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dual_array.hpp"
#include "dual_matrix.hpp"
#include "layout.hpp"
#include "parallel.hpp"

namespace portex {
namespace mpi {

inline void check(int err, const char* expr, const char* file, int line) {
  if (err != MPI_SUCCESS) {
    char msg[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(err, msg, &len);
    ::portex::detail::raise(file, line, std::string(expr) + " failed: " + std::string(msg, len));
  }
}
#define PORTEX_MPI_CHECK(expr) ::portex::mpi::check((expr), #expr, __FILE__, __LINE__)

struct NodeInfo {
  int local_rank = 0;
  int local_size = 1;
};

inline NodeInfo node_info(MPI_Comm comm) {
  int rank = 0;
  PORTEX_MPI_CHECK(MPI_Comm_rank(comm, &rank));
  MPI_Comm node;
  PORTEX_MPI_CHECK(MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node));
  NodeInfo info;
  PORTEX_MPI_CHECK(MPI_Comm_rank(node, &info.local_rank));
  PORTEX_MPI_CHECK(MPI_Comm_size(node, &info.local_size));
  PORTEX_MPI_CHECK(MPI_Comm_free(&node));
  return info;
}

inline std::shared_ptr<Executor> make_rank_device_executor(MPI_Comm comm) {
  const int ndev = gpu_device_count();
  if (ndev == 0) return make_host_executor();
  return make_gpu_executor(node_info(comm).local_rank % ndev);
}

// Where each rank's device executor landed. gather_device_bindings is
// collective and returns every rank's entry on every rank (rank order).
struct DeviceBinding {
  std::string node;  // MPI_Get_processor_name
  int rank = 0, local_rank = 0, local_size = 1;
  int visible = 0;  // GPUs visible to the rank
  int device = -1;  // device id used (-1: host executor)
  std::string pci;  // PCI bus id of that device ("" on the host)
};

inline std::vector<DeviceBinding> gather_device_bindings(MPI_Comm comm, const Executor& dev) {
  constexpr int W = 128;  // fixed width text fields
  int rank = 0, size = 1;
  PORTEX_MPI_CHECK(MPI_Comm_rank(comm, &rank));
  PORTEX_MPI_CHECK(MPI_Comm_size(comm, &size));
  const NodeInfo ni = node_info(comm);
  char name[MPI_MAX_PROCESSOR_NAME] = {0};
  int len = 0;
  PORTEX_MPI_CHECK(MPI_Get_processor_name(name, &len));
  const int device = dev.is_gpu() ? dev.device_id() : -1;
  const std::string pci = device >= 0 ? gpu_pci_bus_id(device) : std::string();
  int ints[5] = {rank, ni.local_rank, ni.local_size, gpu_device_count(), device};
  char text[2 * W] = {0};
  std::snprintf(text, W, "%s", name);
  std::snprintf(text + W, W, "%s", pci.c_str());
  std::vector<int> all_ints(static_cast<std::size_t>(5 * size));
  std::vector<char> all_text(static_cast<std::size_t>(2 * W * size));
  PORTEX_MPI_CHECK(MPI_Allgather(ints, 5, MPI_INT, all_ints.data(), 5, MPI_INT, comm));
  PORTEX_MPI_CHECK(MPI_Allgather(text, 2 * W, MPI_CHAR, all_text.data(), 2 * W, MPI_CHAR, comm));
  std::vector<DeviceBinding> out(static_cast<std::size_t>(size));
  for (int r = 0; r < size; ++r) {
    const auto k = static_cast<std::size_t>(r);
    auto& b = out[k];
    b.rank = all_ints[5 * k];
    b.local_rank = all_ints[5 * k + 1];
    b.local_size = all_ints[5 * k + 2];
    b.visible = all_ints[5 * k + 3];
    b.device = all_ints[5 * k + 4];
    b.node = std::string(&all_text[2 * W * k]);
    b.pci = std::string(&all_text[2 * W * k + W]);
  }
  return out;
}

// Checks make_rank_device_executor's rule on every rank (device = node local
// rank mod visible GPUs, host executor when none is visible) and counts the
// distinct physical GPUs (PCI bus ids) per node. Returns "" when the rule
// holds, otherwise a description. distinct_per_node: node -> {ranks, GPUs}.
inline std::string check_device_bindings(const std::vector<DeviceBinding>& bs,
                                         std::map<std::string, std::pair<int, int>>* distinct_per_node = nullptr) {
  std::string err;
  std::map<std::string, std::map<std::string, int>> per_node;
  for (const auto& b : bs) {
    const int expect = b.visible > 0 ? b.local_rank % b.visible : -1;
    if (b.device != expect)
      err += "rank " + std::to_string(b.rank) + " on " + b.node + ": device " + std::to_string(b.device) +
             ", expected " + std::to_string(expect) + "; ";
    ++per_node[b.node][b.pci];
  }
  if (distinct_per_node) {
    distinct_per_node->clear();
    for (const auto& kv : per_node) {
      int ranks = 0;
      for (const auto& g : kv.second) ranks += g.second;
      const int gpus = static_cast<int>(kv.second.size()) - (kv.second.count("") ? 1 : 0);
      (*distinct_per_node)[kv.first] = {ranks, gpus};
    }
  }
  return err;
}

inline bool gpu_aware_from_env() {
  const char* v = std::getenv("PORTEX_GPU_AWARE_MPI");
  return v != nullptr && (std::string(v) == "1" || std::string(v) == "ON" || std::string(v) == "on");
}

// Does the MPI library accept device pointers of the compiled backend?
// Unknown when it has no query (e.g. older Cray MPICH); then the user's
// PORTEX_GPU_AWARE_MPI choice is trusted. Call after MPI_Init.
enum class MpiGpuSupport { Yes, No, Unknown };

inline MpiGpuSupport mpi_gpu_support() {
#if defined(PORTEX_ENABLE_CUDA) && defined(MPIX_GPU_SUPPORT_CUDA)  // MPICH >= 4.0
  int ok = 0;
  if (MPIX_GPU_query_support(MPIX_GPU_SUPPORT_CUDA, &ok) == MPI_SUCCESS) return ok ? MpiGpuSupport::Yes : MpiGpuSupport::No;
#elif defined(PORTEX_ENABLE_HIP) && defined(MPIX_GPU_SUPPORT_HIP)
  int ok = 0;
  if (MPIX_GPU_query_support(MPIX_GPU_SUPPORT_HIP, &ok) == MPI_SUCCESS) return ok ? MpiGpuSupport::Yes : MpiGpuSupport::No;
#elif defined(PORTEX_ENABLE_CUDA) && defined(MPIX_CUDA_AWARE_SUPPORT)  // Open MPI
  return MPIX_Query_cuda_support() ? MpiGpuSupport::Yes : MpiGpuSupport::No;
#elif defined(PORTEX_ENABLE_HIP) && defined(MPIX_ROCM_AWARE_SUPPORT)
  return MPIX_Query_rocm_support() ? MpiGpuSupport::Yes : MpiGpuSupport::No;
#endif
  return MpiGpuSupport::Unknown;
}

// Throws on every rank of comm when any rank passes a non empty message, so
// an input error found on one rank cannot leave the others waiting in the
// next collective. Collective.
inline void collective_require(MPI_Comm comm, const std::string& local_error) {
  int bad = local_error.empty() ? 0 : 1, any = 0;
  PORTEX_MPI_CHECK(MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, comm));
  PORTEX_REQUIRE(any == 0, (bad ? local_error : std::string("invalid input on another rank (see its message)")));
}

// Communication plan for one entity type. Index lists are local entity ids.
//   send side: for neighbor send_ranks[p], entities send_idx[send_off[p] .. send_off[p+1])
//   recv side: for neighbor recv_ranks[p], entities recv_idx[recv_off[p] .. recv_off[p+1])
// The k-th sent entity to rank q must correspond to the k-th received entity
// on q from this rank; from_owners() guarantees this.
template <class Index = std::int32_t>
class HaloExchange {
 public:
  HaloExchange(MPI_Comm comm, std::shared_ptr<Executor> host, std::shared_ptr<Executor> device,
               std::vector<int> send_ranks, const std::vector<Index>& send_off,
               const std::vector<Index>& send_idx, std::vector<int> recv_ranks,
               const std::vector<Index>& recv_off, const std::vector<Index>& recv_idx,
               bool gpu_aware = gpu_aware_from_env())
      : comm_(comm),
        host_(std::move(host)),
        dev_(std::move(device)),
        send_ranks_(std::move(send_ranks)),
        recv_ranks_(std::move(recv_ranks)),
        send_off_(send_off),
        recv_off_(recv_off),
        gpu_aware_(gpu_aware) {
    PORTEX_REQUIRE(send_off_.size() == send_ranks_.size() + 1, "send offsets size");
    PORTEX_REQUIRE(recv_off_.size() == recv_ranks_.size() + 1, "recv offsets size");
    PORTEX_REQUIRE(static_cast<std::size_t>(send_off_.back()) == send_idx.size(), "send offsets end");
    PORTEX_REQUIRE(static_cast<std::size_t>(recv_off_.back()) == recv_idx.size(), "recv offsets end");
    PORTEX_REQUIRE(!(gpu_aware_ && dev_->is_gpu() && mpi_gpu_support() == MpiGpuSupport::No),
                   "GPU aware MPI was requested (PORTEX_GPU_AWARE_MPI or the gpu_aware flag), but this MPI "
                   "library reports no support for device buffers; unset it to stage through host memory");
    send_idx_ = upload(send_idx);
    recv_idx_ = upload(recv_idx);
    // Pinned staging buffers only make sense with a real GPU backend.
    stage_exec_ = dev_->is_gpu() ? make_host_executor(false, true) : host_;
  }

  // Builds the plan from per entity owner ranks and global ids (host data).
  // Every rank sends its ghost global ids to their owners (MPI_Alltoall of
  // counts + MPI_Alltoallv of ids); owners map ids to local indices.
  // Global ids of owned entities must be unique on their owner (otherwise a
  // ghost could be matched to the wrong entity); invalid owners, duplicate
  // owned ids and ids requested from a rank that does not own them throw on
  // every rank. Collective over comm.
  static HaloExchange from_owners(MPI_Comm comm, std::shared_ptr<Executor> host,
                                  std::shared_ptr<Executor> device, View<const std::int32_t> owner,
                                  View<const std::int64_t> gid, bool gpu_aware = gpu_aware_from_env()) {
    int rank = 0, size = 1;
    PORTEX_MPI_CHECK(MPI_Comm_rank(comm, &rank));
    PORTEX_MPI_CHECK(MPI_Comm_size(comm, &size));
    PORTEX_REQUIRE(owner.size() == gid.size(), "owner/gid size mismatch");
    const index_t n = owner.size();

    std::map<int, std::vector<Index>> ghosts;  // owner rank -> local ghost ids (local order)
    std::unordered_map<std::int64_t, Index> owned;  // gid -> local id
    std::string err;
    for (index_t i = 0; i < n && err.empty(); ++i) {
      if (owner[i] < 0 || owner[i] >= size) {
        err = "rank " + std::to_string(rank) + ": owner " + std::to_string(owner[i]) + " of entity " +
              std::to_string(i) + " out of range";
      } else if (owner[i] == rank) {
        const auto ins = owned.emplace(gid[i], static_cast<Index>(i));
        if (!ins.second)
          err = "rank " + std::to_string(rank) + ": global id " + std::to_string(gid[i]) + " of owned entities " +
                std::to_string(ins.first->second) + " and " + std::to_string(i) + " is not unique";
      } else {
        ghosts[owner[i]].push_back(static_cast<Index>(i));
      }
    }
    collective_require(comm, err);

    std::vector<int> req_count(static_cast<std::size_t>(size), 0), inc_count(static_cast<std::size_t>(size), 0);
    std::vector<int> recv_ranks;
    std::vector<Index> recv_off{0}, recv_idx;
    std::vector<std::int64_t> req_gids;
    for (auto& kv : ghosts) {
      PORTEX_REQUIRE(kv.second.size() <= static_cast<std::size_t>(INT_MAX), "too many ghosts");
      req_count[static_cast<std::size_t>(kv.first)] = static_cast<int>(kv.second.size());
      recv_ranks.push_back(kv.first);
      for (Index i : kv.second) {
        recv_idx.push_back(i);
        req_gids.push_back(gid[i]);
      }
      recv_off.push_back(static_cast<Index>(recv_idx.size()));
    }
    PORTEX_MPI_CHECK(MPI_Alltoall(req_count.data(), 1, MPI_INT, inc_count.data(), 1, MPI_INT, comm));

    std::vector<int> sdispl(static_cast<std::size_t>(size), 0), rdispl(static_cast<std::size_t>(size), 0);
    long long stot = 0, rtot = 0;
    for (int p = 0; p < size; ++p) {
      sdispl[static_cast<std::size_t>(p)] = static_cast<int>(stot);
      rdispl[static_cast<std::size_t>(p)] = static_cast<int>(rtot);
      stot += req_count[static_cast<std::size_t>(p)];
      rtot += inc_count[static_cast<std::size_t>(p)];
    }
    PORTEX_REQUIRE(stot <= INT_MAX && rtot <= INT_MAX, "halo too large for MPI_Alltoallv int counts");
    std::vector<std::int64_t> inc_gids(static_cast<std::size_t>(rtot));
    PORTEX_MPI_CHECK(MPI_Alltoallv(req_gids.data(), req_count.data(), sdispl.data(), MPI_INT64_T,
                                   inc_gids.data(), inc_count.data(), rdispl.data(), MPI_INT64_T, comm));

    std::vector<int> send_ranks;
    std::vector<Index> send_off{0}, send_idx;
    for (int p = 0; p < size; ++p) {
      const int c = inc_count[static_cast<std::size_t>(p)];
      if (c == 0) continue;
      send_ranks.push_back(p);
      for (int k = 0; k < c; ++k) {
        const std::int64_t g = inc_gids[static_cast<std::size_t>(rdispl[static_cast<std::size_t>(p)] + k)];
        auto it = owned.find(g);
        if (it == owned.end()) {
          if (err.empty())
            err = "rank " + std::to_string(rank) + " asked by rank " + std::to_string(p) + " for global id " +
                  std::to_string(g) + " it does not own";
          continue;
        }
        send_idx.push_back(it->second);
      }
      send_off.push_back(static_cast<Index>(send_idx.size()));
    }
    collective_require(comm, err);
    return HaloExchange(comm, std::move(host), std::move(device), std::move(send_ranks), send_off,
                        send_idx, std::move(recv_ranks), recv_off, recv_idx, gpu_aware);
  }

  index_t send_count() const noexcept { return send_off_.back(); }
  index_t recv_count() const noexcept { return recv_off_.back(); }
  const std::vector<int>& send_ranks() const noexcept { return send_ranks_; }
  const std::vector<int>& recv_ranks() const noexcept { return recv_ranks_; }
  bool gpu_aware() const noexcept { return gpu_aware_; }
  // True when transfers go through host staging buffers.
  bool staged() const noexcept { return dev_->memory_space() == MemorySpace::Device && !gpu_aware_; }

  // Updates ghost rows of an entities-by-ncomp matrix (coordinates, fields)
  // on the device side, in whatever layout the device copy uses. Requires
  // the device copy to be current; marks it modified. Collective over the
  // neighbors.
  template <class T, class DL, class HL>
  void exchange(DualMatrix<T, DL, HL>& data) {
    PORTEX_REQUIRE(!data.need_sync_device(), "HaloExchange works on device data; call sync_device() first");
    exchange_view(data.device_view());
    data.modify_device();
  }

  // Same for a flat DualArray holding `ncomp` values per entity, entity major.
  template <class T>
  void exchange(DualArray<T>& data, int ncomp = 1) {
    PORTEX_REQUIRE(ncomp >= 1 && data.size() % ncomp == 0, "ncomp " << ncomp << " vs size " << data.size());
    PORTEX_REQUIRE(!data.need_sync_device(), "HaloExchange works on device data; call sync_device() first");
    exchange_view(MatrixView<T, LayoutRight>{data.device_view().data(), data.size() / ncomp, ncomp});
    data.modify_device();
  }

  // Low level: exchange ghost rows of a matrix view in device memory (rows
  // are local entity ids). Does not touch any modification flags.
  template <class T, class L>
  void exchange_view(MatrixView<T, L> d) {
    const index_t ncomp = d.cols;
    const Executor& dev = *dev_;
    const index_t ns = send_count() * ncomp, nr = recv_count() * ncomp;
    const std::size_t sbytes = static_cast<std::size_t>(ns) * sizeof(T);
    const std::size_t rbytes = static_cast<std::size_t>(nr) * sizeof(T);
    ensure(dsend_, sbytes, dev_);
    ensure(drecv_, rbytes, dev_);

    // Pack on the device. Views are copied into locals: no `this` capture.
    T* const sbuf = reinterpret_cast<T*>(dsend_.data());
    T* const rbuf = reinterpret_cast<T*>(drecv_.data());
    const View<const Index> sidx = send_idx_.view();
    const View<const Index> ridx = recv_idx_.view();
    const index_t nc = ncomp;
    parallel_for(dev, ns, PORTEX_LAMBDA(index_t k) {
      sbuf[k] = d(sidx[k / nc], k % nc);
    });
    dev.synchronize();  // MPI is not stream aware

    unsigned char* mpi_send = dsend_.data();
    unsigned char* mpi_recv = drecv_.data();
    if (staged()) {
      ensure(hsend_, sbytes, stage_exec_);
      ensure(hrecv_, rbytes, stage_exec_);
      copy_bytes(*stage_exec_, hsend_.data(), dev, dsend_.data(), sbytes, Sync::Blocking);
      mpi_send = hsend_.data();
      mpi_recv = hrecv_.data();
    }

#if PORTEX_HAS_GPU
    // GPU aware MPI resolves device pointers in the calling thread's current
    // context (Cray GTL: cuMemGetAddressRange), so the buffers' device must be
    // current until the transfers complete. Without this, a rank on device k
    // != 0 fails large sends with CUDA_ERROR_NOT_FOUND when all GPUs are
    // visible (Polaris job 7975445).
    std::optional<gpu::DeviceGuard> mpi_device;
    if (!staged() && dev.device_id() >= 0) mpi_device.emplace(dev.device_id());
#endif
    std::vector<MPI_Request> reqs;
    reqs.reserve(send_ranks_.size() + recv_ranks_.size());
    for (std::size_t p = 0; p < recv_ranks_.size(); ++p) {
      const std::size_t off = static_cast<std::size_t>(recv_off_[p]) * ncomp * sizeof(T);
      const std::size_t len = static_cast<std::size_t>(recv_off_[p + 1] - recv_off_[p]) * ncomp * sizeof(T);
      PORTEX_REQUIRE(len <= static_cast<std::size_t>(INT_MAX), "message exceeds INT_MAX bytes");
      reqs.emplace_back();
      PORTEX_MPI_CHECK(MPI_Irecv(mpi_recv + off, static_cast<int>(len), MPI_BYTE, recv_ranks_[p], kTag,
                                 comm_, &reqs.back()));
    }
    for (std::size_t p = 0; p < send_ranks_.size(); ++p) {
      const std::size_t off = static_cast<std::size_t>(send_off_[p]) * ncomp * sizeof(T);
      const std::size_t len = static_cast<std::size_t>(send_off_[p + 1] - send_off_[p]) * ncomp * sizeof(T);
      PORTEX_REQUIRE(len <= static_cast<std::size_t>(INT_MAX), "message exceeds INT_MAX bytes");
      reqs.emplace_back();
      PORTEX_MPI_CHECK(MPI_Isend(mpi_send + off, static_cast<int>(len), MPI_BYTE, send_ranks_[p], kTag,
                                 comm_, &reqs.back()));
    }
    PORTEX_MPI_CHECK(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE));

    if (staged()) copy_bytes(dev, drecv_.data(), *stage_exec_, hrecv_.data(), rbytes, Sync::Blocking);

    parallel_for(dev, nr, PORTEX_LAMBDA(index_t k) {
      d(ridx[k / nc], k % nc) = rbuf[k];
    });
  }

 private:
  static constexpr int kTag = 0x5054;  // "PT"

  Array<Index> upload(const std::vector<Index>& v) {
    Array<Index> a(dev_, static_cast<index_t>(v.size()));
    if (!v.empty()) {
      HostExecutor h(false);
      copy_bytes(*dev_, a.data(), h, v.data(), v.size() * sizeof(Index), Sync::Blocking);
    }
    return a;
  }
  static void ensure(Array<unsigned char>& buf, std::size_t bytes, const std::shared_ptr<Executor>& exec) {
    if (static_cast<std::size_t>(buf.size()) < bytes) buf = Array<unsigned char>(exec, static_cast<index_t>(bytes));
  }

  MPI_Comm comm_;
  std::shared_ptr<Executor> host_, dev_, stage_exec_;
  std::vector<int> send_ranks_, recv_ranks_;
  std::vector<Index> send_off_, recv_off_;
  Array<Index> send_idx_, recv_idx_;
  Array<unsigned char> dsend_, drecv_, hsend_, hrecv_;
  bool gpu_aware_;
};

}  // namespace mpi
}  // namespace portex
