// SPDX-License-Identifier: BSD-3-Clause
//
// Unstructured mesh container for hybrid CPU/GPU workflows.
//
// Layout choices (see DESIGN.md for rationale):
//  * coordinates are a dense nv-by-3 matrix (DualMatrix). The host copy is
//    row major, i.e. interleaved [x0 y0 z0 x1 y1 z1 ...], which is what
//    MOAB's get_coords/set_coords, VTK's Points array and the text format
//    use. The device copy uses the DeviceLayout template argument: row major
//    (interleaved) or column major (x0 x1 ... y0 ... z0 ...). Kernels access
//    positions through MeshView::point(v) / set_point / coord(v, d) and are
//    layout independent. Fields are dense ne-or-nv-by-ncomp matrices with
//    the same rules;
//  * element -> vertex connectivity is CSR (offsets + indices), so mixed
//    element types and arbitrary polygons (MPAS style meshes) are supported;
//  * every array is a DualArray or DualMatrix: load and write on the host,
//    compute on the device, and only arrays marked modified are transferred.
#pragma once

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../dual_array.hpp"
#include "../dual_matrix.hpp"
#include "../layout.hpp"
#include "../parallel.hpp"
#include "../vec3.hpp"

namespace portex {

enum class EntityKind : int { Vertex, Element };

// Trivially copyable bundle of device (or host) views for use in kernels.
// Layout is the storage order of the coordinate matrix in this memory space.
template <class Real, class Index, class Layout>
struct MeshView {
  using layout_type = Layout;
  index_t nv = 0, ne = 0;
  MatrixView<Real, Layout> xyz;  // nv x 3: xyz(v, d), d = 0, 1, 2
  View<Index> offsets, conn;

  PORTEX_INLINE Vec3<Real> point(index_t v) const { return {xyz(v, 0), xyz(v, 1), xyz(v, 2)}; }
  PORTEX_INLINE void set_point(index_t v, const Vec3<Real>& p) const {
    xyz(v, 0) = p.x;
    xyz(v, 1) = p.y;
    xyz(v, 2) = p.z;
  }
  PORTEX_INLINE Real& coord(index_t v, int d) const { return xyz(v, d); }

  PORTEX_INLINE index_t num_nodes(index_t e) const {
    return static_cast<index_t>(offsets[e + 1]) - static_cast<index_t>(offsets[e]);
  }
  PORTEX_INLINE Index node(index_t e, index_t k) const {
    return conn[static_cast<index_t>(offsets[e]) + k];
  }
};

template <class Real = double, class Index = std::int32_t, class DeviceLayout = DefaultDeviceLayout>
class Mesh {
  static_assert(std::is_floating_point<Real>::value, "Real must be floating point");
  static_assert(std::is_integral<Index>::value && std::is_signed<Index>::value,
                "Index must be a signed integer");

 public:
  using real_type = Real;
  using index_type = Index;
  using device_layout = DeviceLayout;
  using coord_matrix = DualMatrix<Real, DeviceLayout, LayoutRight>;
  using device_view_type = MeshView<Real, Index, DeviceLayout>;
  using host_view_type = MeshView<Real, Index, LayoutRight>;

  struct Field {
    EntityKind kind;
    DualMatrix<Real, DeviceLayout, LayoutRight> data;  // entities x ncomp
    int ncomp() const noexcept { return static_cast<int>(data.cols()); }
  };

  Mesh(std::shared_ptr<Executor> host, std::shared_ptr<Executor> device)
      : host_(std::move(host)), dev_(std::move(device)) {
    PORTEX_REQUIRE(host_ && host_->memory_space() == MemorySpace::Host, "Mesh: invalid host executor");
    PORTEX_REQUIRE(dev_ != nullptr, "Mesh: null device executor");
  }

  // Allocates all topology/geometry arrays (contents uninitialized except
  // offsets[0] = 0, global_id = local index, owner = 0) and drops fields.
  void allocate(int topological_dim, index_t nv, index_t ne, index_t nconn) {
    PORTEX_REQUIRE(topological_dim >= 1 && topological_dim <= 3, "topological dim " << topological_dim);
    PORTEX_REQUIRE(nv >= 0 && ne >= 0 && nconn >= 0, "negative sizes");
    PORTEX_REQUIRE(nv <= static_cast<index_t>(std::numeric_limits<Index>::max()) &&
                       nconn <= static_cast<index_t>(std::numeric_limits<Index>::max()),
                   "mesh too large for Index type; use a 64 bit Index");
    dim_ = topological_dim;
    nv_ = nv;
    ne_ = ne;
    coords_ = coord_matrix(host_, dev_, nv, 3);
    offsets_ = DualArray<Index>(host_, dev_, ne + 1);
    conn_ = DualArray<Index>(host_, dev_, nconn);
    gid_ = DualArray<std::int64_t>(host_, dev_, nv);
    owner_ = DualArray<std::int32_t>(host_, dev_, nv);
    v2e_offsets_ = DualArray<Index>();
    v2e_ = DualArray<Index>();
    e2e_offsets_ = DualArray<Index>();
    e2e_ = DualArray<Index>();
    fields_.clear();
    offsets_.host_view()[0] = 0;
    auto g = gid_.host_view();
    auto o = owner_.host_view();
    for (index_t i = 0; i < nv; ++i) {
      g[i] = i;
      o[i] = 0;
    }
    mark_all_host_modified();
  }

  int topological_dim() const noexcept { return dim_; }
  index_t num_vertices() const noexcept { return nv_; }
  index_t num_elements() const noexcept { return ne_; }
  index_t connectivity_size() const noexcept { return conn_.size(); }
  const std::shared_ptr<Executor>& host_executor() const noexcept { return host_; }
  const std::shared_ptr<Executor>& device_executor() const noexcept { return dev_; }

  // Coordinates: nv x 3 matrix; host side interleaved, device side DeviceLayout.
  coord_matrix& coords() noexcept { return coords_; }
  DualArray<Index>& offsets() noexcept { return offsets_; }
  DualArray<Index>& connectivity() noexcept { return conn_; }
  DualArray<std::int64_t>& global_id() noexcept { return gid_; }
  DualArray<std::int32_t>& owner() noexcept { return owner_; }
  DualArray<Index>& v2e_offsets() noexcept { return v2e_offsets_; }
  DualArray<Index>& v2e() noexcept { return v2e_; }
  // Element -> element facet adjacency (filled by algo::build_element_neighbors).
  DualArray<Index>& e2e_offsets() noexcept { return e2e_offsets_; }
  DualArray<Index>& e2e() noexcept { return e2e_; }

  // ----- fields ----------------------------------------------------------
  Field& add_field(const std::string& name, EntityKind kind, int ncomp = 1) {
    PORTEX_REQUIRE(ncomp >= 1, "ncomp must be >= 1");
    PORTEX_REQUIRE(fields_.count(name) == 0, "field '" << name << "' already exists");
    const index_t rows = kind == EntityKind::Vertex ? nv_ : ne_;
    auto it = fields_
                  .emplace(name, Field{kind, DualMatrix<Real, DeviceLayout, LayoutRight>(host_, dev_, rows, ncomp)})
                  .first;
    auto h = it->second.data.host_view().storage();
    for (index_t i = 0; i < h.size(); ++i) h[i] = Real(0);
    it->second.data.modify_host();
    return it->second;
  }
  bool has_field(const std::string& name) const { return fields_.count(name) != 0; }
  Field& field(const std::string& name) {
    auto it = fields_.find(name);
    PORTEX_REQUIRE(it != fields_.end(), "no field '" << name << "'");
    return it->second;
  }
  std::map<std::string, Field>& fields() noexcept { return fields_; }
  const std::map<std::string, Field>& fields() const noexcept { return fields_; }

  // ----- synchronization -------------------------------------------------
  void mark_all_host_modified() {
    for_each_array([](auto& a) { a.modify_host(); });
  }
  // Only arrays marked modified are transferred.
  void sync_device(Sync s = Sync::Blocking) {
    for_each_array([s](auto& a) { a.sync_device(s); });
  }
  void sync_host(Sync s = Sync::Blocking) {
    for_each_array([s](auto& a) { a.sync_host(s); });
  }

  device_view_type device_view() {
    return {nv_, ne_, coords_.device_view(), offsets_.device_view(), conn_.device_view()};
  }
  host_view_type host_view() {
    return {nv_, ne_, coords_.host_view(), offsets_.host_view(), conn_.host_view()};
  }

  // ----- host side utilities --------------------------------------------
  // Structural validation of the host copy; throws with a precise message.
  void validate_host() const {
    auto off = offsets_.host_view();
    auto c = conn_.host_view();
    PORTEX_REQUIRE(off[0] == 0, "offsets[0] = " << off[0]);
    for (index_t e = 0; e < ne_; ++e)
      PORTEX_REQUIRE(off[e + 1] >= off[e], "offsets not monotone at element " << e);
    PORTEX_REQUIRE(static_cast<index_t>(off[ne_]) == conn_.size(),
                   "offsets[ne] = " << off[ne_] << " but connectivity size is " << conn_.size());
    for (index_t k = 0; k < conn_.size(); ++k)
      PORTEX_REQUIRE(c[k] >= 0 && static_cast<index_t>(c[k]) < nv_,
                     "connectivity entry " << k << " = " << c[k] << " out of range [0," << nv_ << ")");
  }

  // Builds vertex -> element adjacency (CSR, elements in increasing order)
  // from the host connectivity by a counting sort, O(nv + nconn).
  // A vertex repeated inside one element is listed once per occurrence.
  void build_vertex_to_element() {
    auto off = offsets_.host_view();
    auto c = conn_.host_view();
    v2e_offsets_ = DualArray<Index>(host_, dev_, nv_ + 1);
    v2e_ = DualArray<Index>(host_, dev_, conn_.size());
    auto vo = v2e_offsets_.host_view();
    auto ve = v2e_.host_view();
    for (index_t v = 0; v <= nv_; ++v) vo[v] = 0;
    for (index_t k = 0; k < conn_.size(); ++k) ++vo[static_cast<index_t>(c[k]) + 1];
    for (index_t v = 0; v < nv_; ++v) vo[v + 1] += vo[v];
    std::vector<Index> cursor(vo.data(), vo.data() + nv_);
    for (index_t e = 0; e < ne_; ++e)
      for (index_t k = off[e]; k < off[e + 1]; ++k) ve[cursor[static_cast<std::size_t>(c[k])]++] = static_cast<Index>(e);
    v2e_offsets_.modify_host();
    v2e_.modify_host();
  }

 private:
  template <class Fn>
  void for_each_array(Fn&& fn) {
    fn(coords_);
    fn(offsets_);
    fn(conn_);
    fn(gid_);
    fn(owner_);
    fn(v2e_offsets_);
    fn(v2e_);
    fn(e2e_offsets_);
    fn(e2e_);
    for (auto& kv : fields_) fn(kv.second.data);
  }

  std::shared_ptr<Executor> host_, dev_;
  int dim_ = 2;
  index_t nv_ = 0, ne_ = 0;
  coord_matrix coords_;
  DualArray<Index> offsets_, conn_;
  DualArray<std::int64_t> gid_;
  DualArray<std::int32_t> owner_;
  DualArray<Index> v2e_offsets_, v2e_, e2e_offsets_, e2e_;
  std::map<std::string, Field> fields_;
};

}  // namespace portex
