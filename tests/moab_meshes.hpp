// Conforming test meshes built directly through the MOAB API (shared by
// tests/test_moab.cpp and examples/moab_gpu_query.cpp).
#pragma once

#include <vector>

#include "moab/Core.hpp"
#include "moab/Range.hpp"

namespace moab_meshes {

// nx-by-ny cells on [0,1]^2 (z = 0), every cell row mixing element types:
//   rows j % 3 == 0 : cells (i, i+1) merged into hexagonal MBPOLYGONs
//                     (6 nodes, the shared mid edge nodes keep it conforming)
//   other rows      : (i + j) odd -> two MBTRIs, even -> one MBQUAD
// Vertices get GLOBAL_ID = 1 + creation index. Returns the 2D elements.
// pad_to > 6 stores the hexagons as padded polygons with pad_to nodes, the
// last vertex repeated (ABCDEFFF), as MOAB's MPAS reader does.
inline moab::Range build_mixed_2d(moab::Interface& mb, int nx, int ny, int pad_to = 0) {
  std::vector<moab::EntityHandle> v(static_cast<std::size_t>((nx + 1) * (ny + 1)));
  const moab::Tag gid = mb.globalId_tag();
  for (int j = 0; j <= ny; ++j)
    for (int i = 0; i <= nx; ++i) {
      const double x[3] = {static_cast<double>(i) / nx, static_cast<double>(j) / ny, 0.0};
      auto& h = v[static_cast<std::size_t>(j * (nx + 1) + i)];
      mb.create_vertex(x, h);
      const int id = j * (nx + 1) + i + 1;
      mb.tag_set_data(gid, &h, 1, &id);
    }
  auto V = [&](int i, int j) { return v[static_cast<std::size_t>(j * (nx + 1) + i)]; };
  moab::Range elems;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      moab::EntityHandle e;
      if (j % 3 == 0 && i % 2 == 0 && i + 1 < nx) {
        std::vector<moab::EntityHandle> c = {V(i, j), V(i + 1, j), V(i + 2, j), V(i + 2, j + 1), V(i + 1, j + 1), V(i, j + 1)};
        while (static_cast<int>(c.size()) < pad_to) c.push_back(c.back());
        mb.create_element(moab::MBPOLYGON, c.data(), static_cast<int>(c.size()), e);
        elems.insert(e);
        ++i;  // the next cell is part of this polygon
      } else if ((i + j) % 2 == 1) {
        const moab::EntityHandle t0[3] = {V(i, j), V(i + 1, j), V(i + 1, j + 1)};
        const moab::EntityHandle t1[3] = {V(i, j), V(i + 1, j + 1), V(i, j + 1)};
        mb.create_element(moab::MBTRI, t0, 3, e);
        elems.insert(e);
        mb.create_element(moab::MBTRI, t1, 3, e);
        elems.insert(e);
      } else {
        const moab::EntityHandle q[4] = {V(i, j), V(i + 1, j), V(i + 1, j + 1), V(i, j + 1)};
        mb.create_element(moab::MBQUAD, q, 4, e);
        elems.insert(e);
      }
    }
  return elems;
}

// n^3 axis aligned hexahedra of edge h. Returns the hexes.
inline moab::Range build_hex_3d(moab::Interface& mb, int n, double h) {
  const int m = n + 1;
  std::vector<moab::EntityHandle> v(static_cast<std::size_t>(m * m * m));
  const moab::Tag gid = mb.globalId_tag();
  for (int k = 0; k < m; ++k)
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < m; ++i) {
        const double x[3] = {h * i, h * j, h * k};
        auto& vh = v[static_cast<std::size_t>((k * m + j) * m + i)];
        mb.create_vertex(x, vh);
        const int id = (k * m + j) * m + i + 1;
        mb.tag_set_data(gid, &vh, 1, &id);
      }
  auto V = [&](int i, int j, int k) { return v[static_cast<std::size_t>((k * m + j) * m + i)]; };
  moab::Range elems;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const moab::EntityHandle c[8] = {V(i, j, k),         V(i + 1, j, k),         V(i + 1, j + 1, k),
                                         V(i, j + 1, k),     V(i, j, k + 1),         V(i + 1, j, k + 1),
                                         V(i + 1, j + 1, k + 1), V(i, j + 1, k + 1)};
        moab::EntityHandle e;
        mb.create_element(moab::MBHEX, c, 8, e);
        elems.insert(e);
      }
  return elems;
}

}  // namespace moab_meshes
