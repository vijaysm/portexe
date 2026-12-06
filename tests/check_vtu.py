"""Reads a .vtu written by portex with VTK's XML reader and checks it.

Usage: python check_vtu.py file.vtu [same_mesh.txt]
Exit code 0 when VTK parses the file, finds the expected point/cell counts,
the mixed cell types (triangle, quad, polygon) and the 'radius' point field,
and, given the portex text file of the same mesh, every point coordinate
matches it to 1e-12.
"""
import sys

import vtk


def read_points_txt(path):
    with open(path) as f:
        tok = f.read().split()
    assert tok[0] == "PORTEXMESH", "not a portex text mesh"
    nv = int(tok[3])
    vals = [float(t) for t in tok[5:5 + 3 * nv]]
    return [tuple(vals[3 * i:3 * i + 3]) for i in range(nv)]


def main(path, txt=None):
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    grid = reader.GetOutput()
    npts, ncells = grid.GetNumberOfPoints(), grid.GetNumberOfCells()
    types = sorted({grid.GetCellType(i) for i in range(ncells)})
    radius = grid.GetPointData().GetArray("radius")
    print(f"points={npts} cells={ncells} cell_types={types} radius={'yes' if radius else 'no'}")
    ok = npts == 7 and ncells == 4 and types == [5, 7, 9] and radius is not None
    if ok:
        # Pentagon (cell 3) must come back with its 5 nodes in order.
        ids = vtk.vtkIdList()
        grid.GetCellPoints(3, ids)
        ok = [ids.GetId(k) for k in range(ids.GetNumberOfIds())] == [4, 3, 6, 5, 2]
    if ok and txt:
        ref = read_points_txt(txt)
        err = max(abs(a - b) for i, p in enumerate(ref) for a, b in zip(grid.GetPoint(i), p))
        print(f"max |vtu point - text point| = {err:.3e}")
        ok = len(ref) == npts and err <= 1e-12
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
