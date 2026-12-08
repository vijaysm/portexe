# portex

Header only C++17 library for running the same mesh and array code on CPUs
(serial or OpenMP) and on NVIDIA (CUDA) or AMD (HIP) GPUs, with MPI support
for hybrid nodes and a bridge to [MOAB](https://sigma.mcs.anl.gov/moab-library/).
Load on the host, compute on the device, synchronize only what changed, write
from the host.

```cpp
#include <portex/portex.hpp>
using namespace portex;

auto host = make_host_executor(/*openmp=*/true, /*pinned=*/gpu_device_count() > 0);
auto dev  = make_default_device_executor();      // GPU if present, else host
auto mesh = io::read_text("mesh.txt", host, dev); // loaded on the host
mesh.sync_device();                              // copies arrays marked modified

auto& r = mesh.add_field("radius", EntityKind::Vertex);
r.data.sync_device();
algo::vertex_radius(mesh, r.data.device_view().vec()); // kernel on dev
r.data.modify_device();

const auto rv = r.data.device_view().vec();
double sum = parallel_reduce_sum<double>(*dev, rv.size(),
    PORTEX_LAMBDA(index_t i, double& acc) { acc += rv[i]; });

// Positions are rows of an nv x 3 matrix; kernels never see the layout.
const auto m = mesh.device_view();
parallel_for(*dev, m.nv, PORTEX_LAMBDA(index_t v) {
  Vec3<double> p = m.point(v);
  m.set_point(v, p + Vec3<double>{0, 0, 1e-3 * p.x});
});
mesh.coords().modify_device();

io::write_vtu(mesh, "out.vtu");                  // syncs to host itself
```

## Dense matrices and layouts

Coordinates and every multi component field are dense `entities x ncomp`
matrices (`DualMatrix`). Each memory space picks its storage order:

| Layout | Element (i, j) | Coordinates stored as | Default for |
|---|---|---|---|
| `LayoutRight` (row major) | `i * cols + j` | `x0 y0 z0 x1 y1 z1 ...` (interleaved) | host copy, always (MOAB, VTK, files) |
| `LayoutLeft` (column major) | `j * rows + i` | `x0 x1 ... y0 y1 ... z0 z1 ...` (strided) | device copy in CUDA/HIP builds |

The device layout is a template argument, `Mesh<Real, Index, DeviceLayout>`,
so it can be chosen per application and benchmarked. Kernels index through
`MatrixView::operator()(i, j)`, `MeshView::point(v)` or `coord(v, d)` and
compile for either layout. When host and device layouts differ, `sync_*`
transposes through a host staging buffer; when they agree and the device is
host memory, both sides share one buffer.

## MOAB to GPU

```cpp
moab::Core mb;  mb.load_file("mesh.h5m");
auto b = portex::moab_bridge::import(mb, 0, /*dim=*/2, host, dev);  // b.verts, b.elems: MOAB order
b.mesh.build_vertex_to_element();
b.mesh.sync_device();
portex::algo::build_element_neighbors(b.mesh);        // facet adjacency, built on the device
auto box = portex::algo::bounding_box(b.mesh);        // device reduction
// ... more kernels, fields ...
portex::moab_bridge::export_field(mb, b, "my_field"); // back into a MOAB tag
```

Device traversal and queries (`mesh/algorithms.hpp`): element to vertex,
vertex to element and element to element (across edges in 2D, faces in 3D)
adjacency, valence, centroids, element measure (length, polygon area, tet and
hex volume; exact for trilinear hexes with warped faces), bounding box,
nearest vertex to query points, plus `transform_reduce` with `Sum`, `Min`,
`Max` or any associative operation. The import drops MPAS style polygon
padding (repeated last vertex) and refuses polyhedra.

* `examples/moab_gpu_query [--verify] mesh [out]` runs all of these on any
  mesh MOAB can read and writes the results back as tags; `--verify` checks
  every answer against MOAB's own API (`tests/moab_verify.hpp`).
* `mpiexec -n P examples/moab_mpi_halo partitioned.h5m [iters]` reads a
  partitioned file with MOAB (`READ_PART`, one ghost layer), puts each part on
  a GPU, iterates a smoothing with halo exchanges, and checks the result
  against a serial run of the same kernels plus each part against MOAB.
  Vertices need `GLOBAL_ID` values (MOAB's parallel read needs them too).

## Build

```bash
cmake -S . -B build -DPORTEX_DEVICE=CUDA -DCMAKE_CUDA_ARCHITECTURES=80 \
      -DPORTEX_ENABLE_MPI=ON -DPORTEX_ENABLE_MOAB=ON -DMOAB_DIR=$MOAB_ROOT/lib/cmake/MOAB
cmake --build build -j && (cd build && ctest --output-on-failure)
cmake --install build --prefix $HOME/opt/portex
```

| Option | Default | Meaning |
|---|---|---|
| `PORTEX_DEVICE` | `NONE` | `NONE`, `CUDA` or `HIP` (one per build) |
| `PORTEX_ENABLE_OPENMP` | `ON` | OpenMP host executors |
| `PORTEX_ENABLE_MPI` | `OFF` | device binding and halo exchange (`portex/mpi.hpp`) |
| `PORTEX_ENABLE_MOAB` | `OFF` | MOAB bridge, test and example (`portex/moab/adapter.hpp`) |
| `PORTEX_BOUNDS_CHECK` | `OFF` | bounds checks in `View` and `MatrixView` |
| `PORTEX_TEST_MAX_RANKS` | `4` | MPI tests run on 1..N ranks |
| `PORTEX_VTK_PYTHON` | empty | Python with `vtk` to validate written `.vtu` files |

With MOAB, use the MPI that MOAB was built with. A conda-forge MOAB
(`moab=5.7.0=mpi_mpich*`) works out of the box; see `.github/workflows/moab.yml`.

Use from another project:

```cmake
find_package(portex 0.3 REQUIRED)
add_executable(app app.cpp)
portex_device_sources(app.cpp)        # compile as CUDA/HIP when enabled
target_link_libraries(app PRIVATE portex::portex)
```

Runtime: `PORTEX_GPU_AWARE_MPI=1` passes device pointers directly to MPI;
otherwise halos are staged through pinned host memory. If the MPI library
reports that it cannot take device buffers (MPICH >= 4, Open MPI), the
request throws instead of crashing inside MPI.

A static `libMOAB.a` works: its dependencies (`MOAB_PACKAGE_LIBS`) are linked
after it. When MOABConfig's `MOAB_MESH_DIR` (or `PORTEX_MOAB_MESH_DIR`) is a
directory of MOAB's test meshes, CTest also runs `moab_gpu_query --verify` on
20 of them and `moab_mpi_halo` on 6 partitioned ones at 1..N ranks.

## Repository layout

```
include/portex/
  config.hpp error.hpp gpu_runtime.hpp   backend selection, CUDA/HIP aliasing
  executor.hpp                           Host, Device, EmulatedDevice executors; copy_bytes
  array.hpp dual_array.hpp               Array, View, DualArray (dirty flags)
  layout.hpp dual_matrix.hpp             LayoutRight/LayoutLeft, MatrixView, DualMatrix
  parallel.hpp                           parallel_for, parallel_reduce_sum, transform_reduce, fill
  vec3.hpp                               Vec3<Real> (+, -, *, dot, cross, norm)
  mesh/mesh.hpp                          coordinate matrix, CSR connectivity, adjacency, fields
  mesh/algorithms.hpp                    traversal and queries on the device
  mesh/generators.hpp                    strip partitioned structured meshes
  mesh/io.hpp                            text (lossless), legacy reader, VTU/PVTU
  mpi.hpp                                device binding, HaloExchange (any layout)
  moab/adapter.hpp                       MOAB import/export of meshes, coordinates, tags
tests/      core, mesh, MPI halo (1..4 ranks), MOAB comparison (moab_verify.hpp), VTU check
examples/   mesh_roundtrip, mpi_smoothing, moab_gpu_query, moab_mpi_halo
scripts/    generate_mesh.py (tri, quad, hexagon tilings; portex text or legacy VTK)
```

`DESIGN.md` covers the synchronization contract, lambda capture rules and
scaling limits; `REVIEW.md` lists what was wrong with the first prototype.

## Verification status

First GPU runs: 2026-12-08 on an NVIDIA A30 (sm_80), CUDA 13.3, GCC 12.1,
MPICH 4.1.2, static MOAB 5.6.0 (E3SM GNU environment on ANL CELS GCE).

| Item | Status | Evidence |
|---|---|---|
| Host backends (Serial, OpenMP) | verified | CTest, GCC 13 and Clang 18, `-Wall -Wextra -Wpedantic -Werror` |
| Host/device sync logic | verified | emulated device with poisoned memory over every executor pair |
| Both device layouts | verified | every mesh, halo and MOAB test runs with `LayoutRight` and `LayoutLeft` |
| Memory safety | verified | ASan + UBSan + bounds checks clean; LeakSanitizer clean on host tests |
| MPI halo exchange | verified | MPICH, 1 to 4 ranks; double, float, int64; 1 to 3 components; both layouts |
| Partition independence | verified | 12 smoothing iterations on P ranks equal 1 rank (max diff 0) |
| MOAB bridge | verified | MOAB 5.7.0 and 5.5.1 (conda-forge): centroids, valence, facet neighbors, measures, bounding box, nearest vertex all equal MOAB's answers; tags and coordinates round trip; `.h5m` file round trip |
| VTU/PVTU output | verified | parsed by VTK's XML readers (counts, cell types, fields, every point coordinate) |
| Test sensitivity | verified | 16 planted bugs (8 general, 4 coordinate layout, 4 MOAB/layout), each caught |
| Downstream `find_package` | verified | installed package consumed by a separate project |
| CUDA backend compiles | verified, compile only | Clang 18 as CUDA compiler, sm_70/80/90 through ptxas; binaries pass host/emulated tests |
| nvcc build | verified, compile + host paths | GitHub Actions: nvcc 12.6.85 with GCC 13.2 compiles every test and example (MOAB example included, OpenMP on, sm_70/80/90); all pass on host and emulated device paths |
| MOAB CI | verified | GitHub Actions: conda-forge MOAB 5.7.0 + GCC 15.3, 13/13 tests, generate -> `mbconvert` -> device queries -> tags in `.h5m` |
| CUDA kernels execute correctly | verified (A30, CUDA 13.3) | ctest 57/57 with pinned+gpu and pageable+gpu pairs; 108 kernel launches in `test_core` confirmed with Nsight Systems |
| Device mesh vs MOAB on real files | verified (A30) | `moab_gpu_query --verify` on all 79 files of MOAB's `MeshFiles/unittest`: 71 of 71 with elements pass (1D, 2D planar/sphere/torus/MPAS, tets, hexes, mixed, unmerged, warped, Hex27); 7 point clouds and 1 polyhedral file are refused |
| Measures vs MOAB `mbsize` | verified, with known differences | min/max agree to 5 digits on 63 of 71; the rest are warped polygons (definition, ~1e-3) and warped hexes where `mbsize`'s tet split is wrong (portex matches an independent exact trilinear reference) |
| MPI with MOAB partitions on the GPU | verified (A30, 1 GPU shared by 1..4 ranks) | `moab_mpi_halo`: 29 partitioned meshes (file partitions, Zoltan RCB and PHG) x 1..4 ranks, 116/116 pass, max difference from serial 4.4e-16 |
| Multi GPU device binding | **not verified** | node had one GPU; every rank used device 0 |
| HIP backend | **not verified** | no ROCm toolchain available |
| CUDA + OpenMP | verified with nvcc | compile + host paths in CI; not checked with Clang as the CUDA compiler (needs LLVM's OpenMP runtime) |
| GPU aware MPI path | **not verified** | no CUDA aware MPI on the test node; with MPICH ch3 the request is now refused with an error (was SIGSEGV) |
