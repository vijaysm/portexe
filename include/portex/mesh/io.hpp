// SPDX-License-Identifier: BSD-3-Clause
//
// Host side mesh I/O. Writers call mesh.sync_host() first, so they always
// write current data regardless of where it was last modified.
//
//  * portex text format (lossless: 17 significant digits)
//      PORTEXMESH 1
//      <topological_dim> <num_vertices> <num_elements>
//      x y z                       (num_vertices lines)
//      k n_0 ... n_{k-1}           (num_elements lines)
//  * legacy format of the earlier prototype (read only):
//      <nv> <ne> <vpe>, nv coordinate triples, ne*vpe indices
//  * VTK XML UnstructuredGrid (.vtu, ASCII) with point and cell fields,
//    plus a .pvtu index for MPI runs (ParaView / VisIt).
//
// These formats are for testing, small cases and visual inspection. For
// production scale parallel I/O use MOAB's parallel HDF5 (h5m) through
// portex/moab/adapter.hpp.
#pragma once

#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "mesh.hpp"

namespace portex {
namespace io {

template <class Real = double, class Index = std::int32_t, class L = DefaultDeviceLayout>
Mesh<Real, Index, L> read_text(const std::string& path, std::shared_ptr<Executor> host,
                            std::shared_ptr<Executor> device, int legacy_dim = 2) {
  std::ifstream in(path);
  PORTEX_REQUIRE(in.good(), "cannot open '" << path << "'");
  Mesh<Real, Index, L> mesh(std::move(host), std::move(device));
  std::string first;
  in >> first;
  if (first == "PORTEXMESH") {
    int version = 0, dim = 0;
    index_t nv = 0, ne = 0;
    in >> version >> dim >> nv >> ne;
    PORTEX_REQUIRE(in && version == 1, "bad PORTEXMESH header in '" << path << "'");
    // Read element lines into a temporary first: nconn is not in the header.
    std::vector<Real> xyz(static_cast<std::size_t>(3 * nv));
    for (auto& v : xyz) in >> v;
    std::vector<Index> off{0}, conn;
    off.reserve(static_cast<std::size_t>(ne + 1));
    for (index_t e = 0; e < ne; ++e) {
      index_t k = 0;
      in >> k;
      PORTEX_REQUIRE(in && k > 0, "bad node count for element " << e << " in '" << path << "'");
      for (index_t j = 0; j < k; ++j) {
        Index n;
        in >> n;
        conn.push_back(n);
      }
      off.push_back(static_cast<Index>(conn.size()));
    }
    PORTEX_REQUIRE(static_cast<bool>(in), "truncated file '" << path << "'");
    mesh.allocate(dim, nv, ne, static_cast<index_t>(conn.size()));
    auto xyz_h = mesh.coords().host_view().storage();  // host: row major = file order
    for (index_t i = 0; i < 3 * nv; ++i) xyz_h[i] = xyz[static_cast<std::size_t>(i)];
    auto o = mesh.offsets().host_view();
    auto c = mesh.connectivity().host_view();
    for (std::size_t i = 0; i < off.size(); ++i) o[static_cast<index_t>(i)] = off[i];
    for (std::size_t i = 0; i < conn.size(); ++i) c[static_cast<index_t>(i)] = conn[i];
  } else {
    // Legacy: header "nv ne vpe", fixed element size.
    index_t nv = 0, ne = 0, vpe = 0;
    std::istringstream(first) >> nv;
    in >> ne >> vpe;
    PORTEX_REQUIRE(in && nv > 0 && ne >= 0 && vpe > 0, "unrecognized mesh file '" << path << "'");
    mesh.allocate(legacy_dim, nv, ne, ne * vpe);
    auto xyz = mesh.coords().host_view().storage();
    for (index_t i = 0; i < 3 * nv; ++i) in >> xyz[i];
    auto o = mesh.offsets().host_view();
    auto c = mesh.connectivity().host_view();
    for (index_t e = 0; e <= ne; ++e) o[e] = static_cast<Index>(e * vpe);
    for (index_t k = 0; k < ne * vpe; ++k) in >> c[k];
    PORTEX_REQUIRE(static_cast<bool>(in), "truncated legacy file '" << path << "'");
  }
  mesh.mark_all_host_modified();
  mesh.validate_host();
  return mesh;
}

template <class Real, class Index, class L>
void write_text(Mesh<Real, Index, L>& mesh, const std::string& path) {
  mesh.sync_host();
  std::ofstream out(path);
  PORTEX_REQUIRE(out.good(), "cannot write '" << path << "'");
  out << std::setprecision(std::numeric_limits<Real>::max_digits10);
  out << "PORTEXMESH 1\n"
      << mesh.topological_dim() << " " << mesh.num_vertices() << " " << mesh.num_elements() << "\n";
  auto v = mesh.host_view();
  for (index_t i = 0; i < v.nv; ++i) out << v.xyz(i, 0) << " " << v.xyz(i, 1) << " " << v.xyz(i, 2) << "\n";
  for (index_t e = 0; e < v.ne; ++e) {
    out << v.num_nodes(e);
    for (index_t k = 0; k < v.num_nodes(e); ++k) out << " " << v.node(e, k);
    out << "\n";
  }
  PORTEX_REQUIRE(out.good(), "write failed for '" << path << "'");
}

// VTK cell type id for an element of the given dimension and node count.
inline int vtk_cell_type(int dim, index_t nodes) {
  if (dim == 1 && nodes == 2) return 3;  // VTK_LINE
  if (dim == 2) {
    if (nodes == 3) return 5;            // VTK_TRIANGLE
    if (nodes == 4) return 9;            // VTK_QUAD
    if (nodes >= 3) return 7;            // VTK_POLYGON
  }
  if (dim == 3) {
    if (nodes == 4) return 10;           // VTK_TETRA
    if (nodes == 8) return 12;           // VTK_HEXAHEDRON
    if (nodes == 6) return 13;           // VTK_WEDGE
    if (nodes == 5) return 14;           // VTK_PYRAMID
  }
  detail::raise(__FILE__, __LINE__,
                "no VTK linear cell for dim " + std::to_string(dim) + " with " +
                    std::to_string(nodes) + " nodes (polyhedra are not supported)");
}

template <class Real, class Index, class L>
void write_vtu(Mesh<Real, Index, L>& mesh, const std::string& path) {
  mesh.sync_host();
  std::ofstream out(path);
  PORTEX_REQUIRE(out.good(), "cannot write '" << path << "'");
  out << std::setprecision(std::numeric_limits<Real>::max_digits10);
  const char* real_name = sizeof(Real) == 8 ? "Float64" : "Float32";
  auto v = mesh.host_view();
  auto write_fields = [&](EntityKind kind, const char* tag) {
    out << "      <" << tag << ">\n";
    for (auto& kv : mesh.fields()) {
      if (kv.second.kind != kind) continue;
      auto d = kv.second.data.host_view().storage();  // row major: entity major
      out << "        <DataArray type=\"" << real_name << "\" Name=\"" << kv.first
          << "\" NumberOfComponents=\"" << kv.second.ncomp() << "\" format=\"ascii\">\n";
      for (index_t i = 0; i < d.size(); ++i) out << d[i] << (i + 1 == d.size() ? "\n" : " ");
      out << "        </DataArray>\n";
    }
    out << "      </" << tag << ">\n";
  };
  out << "<?xml version=\"1.0\"?>\n"
      << "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
      << "  <UnstructuredGrid>\n"
      << "    <Piece NumberOfPoints=\"" << v.nv << "\" NumberOfCells=\"" << v.ne << "\">\n";
  write_fields(EntityKind::Vertex, "PointData");
  write_fields(EntityKind::Element, "CellData");
  out << "      <Points>\n        <DataArray type=\"" << real_name
      << "\" NumberOfComponents=\"3\" format=\"ascii\">\n";  // VTK Points are interleaved too
  for (index_t i = 0; i < v.nv; ++i) out << v.xyz(i, 0) << " " << v.xyz(i, 1) << " " << v.xyz(i, 2) << "\n";
  out << "        </DataArray>\n      </Points>\n      <Cells>\n"
      << "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";
  for (index_t k = 0; k < v.conn.size(); ++k) out << v.conn[k] << (k + 1 == v.conn.size() ? "\n" : " ");
  out << "        </DataArray>\n"
      << "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";  // end offsets
  for (index_t e = 0; e < v.ne; ++e) out << v.offsets[e + 1] << (e + 1 == v.ne ? "\n" : " ");
  out << "        </DataArray>\n"
      << "        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";
  for (index_t e = 0; e < v.ne; ++e)
    out << vtk_cell_type(mesh.topological_dim(), v.num_nodes(e)) << (e + 1 == v.ne ? "\n" : " ");
  out << "        </DataArray>\n      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n";
  PORTEX_REQUIRE(out.good(), "write failed for '" << path << "'");
}

// Index file tying per rank .vtu pieces together. `pieces` are paths
// relative to the .pvtu location. Field metadata is taken from `mesh`
// (all ranks are assumed to carry the same fields).
template <class Real, class Index, class L>
void write_pvtu(const Mesh<Real, Index, L>& mesh, const std::string& path,
                const std::vector<std::string>& pieces) {
  std::ofstream out(path);
  PORTEX_REQUIRE(out.good(), "cannot write '" << path << "'");
  const char* real_name = sizeof(Real) == 8 ? "Float64" : "Float32";
  auto meta = [&](EntityKind kind, const char* tag) {
    out << "    <" << tag << ">\n";
    for (auto& kv : mesh.fields())
      if (kv.second.kind == kind)
        out << "      <PDataArray type=\"" << real_name << "\" Name=\"" << kv.first
            << "\" NumberOfComponents=\"" << kv.second.ncomp() << "\"/>\n";
    out << "    </" << tag << ">\n";
  };
  out << "<?xml version=\"1.0\"?>\n"
      << "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n"
      << "  <PUnstructuredGrid GhostLevel=\"0\">\n";
  meta(EntityKind::Vertex, "PPointData");
  meta(EntityKind::Element, "PCellData");
  out << "    <PPoints>\n      <PDataArray type=\"" << real_name << "\" NumberOfComponents=\"3\"/>\n"
      << "    </PPoints>\n";
  for (const auto& p : pieces) out << "    <Piece Source=\"" << p << "\"/>\n";
  out << "  </PUnstructuredGrid>\n</VTKFile>\n";
  PORTEX_REQUIRE(out.good(), "write failed for '" << path << "'");
}

}  // namespace io
}  // namespace portex
