#!/usr/bin/env python3
"""Write test meshes in the portex text format (PORTEXMESH 1).

Pure standard library. Examples:
  generate_mesh.py tri  64 64 tri.txt     # structured triangles on [0,1]^2
  generate_mesh.py quad 64 64 quad.txt    # structured quads
  generate_mesh.py hex  32 32 hex.txt     # hexagon tiling (polygons, MPAS like)
  generate_mesh.py hex  32 32 hex.vtk     # legacy VTK, e.g. for MOAB: mbconvert hex.vtk hex.h5m
"""
import argparse
import math


def grid_vertices(nx, ny):
    return [(i / (nx - 1), j / (ny - 1), 0.1 * math.sin(math.pi * i / (nx - 1)) * math.sin(math.pi * j / (ny - 1)))
            for j in range(ny) for i in range(nx)]


def tri(nx, ny):
    elems = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            elems += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
    return grid_vertices(nx, ny), elems


def quad(nx, ny):
    elems = [[j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i]
             for j in range(ny - 1) for i in range(nx - 1)]
    return grid_vertices(nx, ny), elems


def hex_tiling(nx, ny):
    """Pointy top hexagons in offset rows; shared corners are merged."""
    verts, index, elems = [], {}, []
    r = 1.0
    w, h = math.sqrt(3.0) * r, 1.5 * r

    def vid(x, y):
        key = (round(x, 9), round(y, 9))
        if key not in index:
            index[key] = len(verts)
            verts.append((x, y, 0.0))
        return index[key]

    for j in range(ny):
        for i in range(nx):
            cx, cy = i * w + (w / 2 if j % 2 else 0.0), j * h
            elems.append([vid(cx + r * math.cos(math.pi / 6 + k * math.pi / 3),
                              cy + r * math.sin(math.pi / 6 + k * math.pi / 3)) for k in range(6)])
    return verts, elems


def write(path, dim, verts, elems):
    with open(path, "w") as f:
        f.write("PORTEXMESH 1\n%d %d %d\n" % (dim, len(verts), len(elems)))
        for x, y, z in verts:
            f.write("%r %r %r\n" % (x, y, z))
        for e in elems:
            f.write("%d %s\n" % (len(e), " ".join(map(str, e))))


def write_vtk(path, verts, elems):
    """Legacy ASCII VTK unstructured grid (readable by MOAB, ParaView, VisIt)."""
    vtk_type = {3: 5, 4: 9}
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\nportex generate_mesh.py\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write("POINTS %d double\n" % len(verts))
        for x, y, z in verts:
            f.write("%r %r %r\n" % (x, y, z))
        f.write("CELLS %d %d\n" % (len(elems), sum(len(e) + 1 for e in elems)))
        for e in elems:
            f.write("%d %s\n" % (len(e), " ".join(map(str, e))))
        f.write("CELL_TYPES %d\n" % len(elems))
        for e in elems:
            f.write("%d\n" % vtk_type.get(len(e), 7))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["tri", "quad", "hex"])
    ap.add_argument("nx", type=int)
    ap.add_argument("ny", type=int)
    ap.add_argument("out")
    a = ap.parse_args()
    if min(a.nx, a.ny) < 2:
        ap.error("nx and ny must be >= 2")
    verts, elems = {"tri": tri, "quad": quad, "hex": hex_tiling}[a.kind](a.nx, a.ny)
    (write_vtk if a.out.endswith(".vtk") else lambda p, v, e: write(p, 2, v, e))(a.out, verts, elems)
    print("wrote %s: %d vertices, %d elements" % (a.out, len(verts), len(elems)))


if __name__ == "__main__":
    main()
