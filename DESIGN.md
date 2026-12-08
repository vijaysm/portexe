# portex design notes

## 1. Model

```
             +-----------------------------+
             |  Mesh / your data structure |   DualArray<T> per array
             +--------------+--------------+
                            |  host_view() / device_view()
        +-------------------+-------------------+
        |                                       |
  HostExecutor                           DeviceExecutor (CUDA | HIP)
  Serial | OpenMP                        one GPU + one non blocking stream
  pageable | pinned memory               EmulatedDeviceExecutor (CPU tests)
        |                                       |
        +---- copy_bytes(dst_exec, dst, src_exec, src, n, Sync) ----+
        |                                       |
  parallel_for / parallel_reduce_sum  dispatch on executor backend at run time
```

* **Executor**: a memory space plus an execution resource. Not thread safe;
  use one per host thread (normally one per MPI rank).
* **Array<T>**: owning, move only buffer tied to one executor.
* **View<T>**: (pointer, size), trivially copyable, captured by value into
  kernels.
* **DualArray<T>**: host copy + device copy with modified flags. Aliases one
  buffer when the "device" executor is actually host memory, so the same code
  runs on CPU only nodes with no copies.

One device backend per build (CUDA xor HIP), chosen in CMake. This is the
Kokkos approach; it keeps every translation unit compiled once and keeps
build times short, which was the complaint about Ginkgo.

## 2. Synchronization contract

| Operation | Ordering guarantee |
|---|---|
| `parallel_for` on a GPU executor | asynchronous, ordered on the executor's stream |
| `parallel_reduce_sum` | returns a completed value (blocks) |
| `copy_bytes(..., Sync::Blocking)` | completes before return, ordered after all prior work on both executors |
| `copy_bytes(..., Sync::Async)` | ordered after prior work on the GPU side's stream only |
| `DualArray::sync_device/sync_host` | copies only if the other side was marked modified; Blocking by default |
| `HaloExchange::exchange` | synchronizes the stream before MPI (MPI is not stream aware) |

Rules for users:

1. After writing on the host, call `modify_host()`; after a kernel writes,
   call `modify_device()`.
2. Call `sync_device()` before kernels read; `sync_host()` before the host
   reads. Writers in `portex::io` call `sync_host()` themselves.
3. Marking both sides modified throws. That condition means one side's
   changes would be lost.

## 3. Lambda capture rules (CUDA/HIP)

`PORTEX_LAMBDA` is `[=] __host__ __device__`. Consequences:

* Never reference class members inside it: `[=]` captures `this`, a host
  pointer. Copy views into locals first (see `HaloExchange::exchange`).
* With nvcc, the enclosing function must not be private or protected, and
  the lambda must not be nested in another extended lambda or a generic
  lambda. Free functions, public member functions and function templates are
  fine. (nvcc needs `--extended-lambda`, which the CMake target adds.)
* Kernel argument size is limited (4 KB classic CUDA limit), so capture views,
  not containers.

Translation units that launch kernels must be compiled by the device
compiler: call `portex_device_sources(file.cpp ...)` in CMake. Plain C++
translation units can still allocate, copy and synchronize.

## 4. Reductions and reproducibility

`parallel_reduce_sum` is deterministic run to run for a fixed backend, size,
and OpenMP team size:

* GPU: two passes, fixed grid (at most 1024 blocks), shared memory tree in
  each block, then a single block reduces the partials in index order. No
  floating point atomics are used.
* OpenMP: per thread partials with a static schedule, combined in thread
  order (OpenMP's `reduction` clause does not specify combination order).

Results are not bitwise equal across backends (summation order differs).
The tests check accuracy against a `long double` reference and bitwise
repeatability.

## 5. Dense matrices, layouts and the mesh

* Coordinates and every multi component field are dense `rows x cols`
  matrices with one row per entity (`DualMatrix<T, DeviceLayout,
  HostLayout>`). Positions are rows: `MeshView::point(v)` returns a
  `Vec3<Real>`, `set_point(v, p)` stores one, `coord(v, d)` is one entry.
* Storage order is a per memory space template choice:
  `LayoutRight` (row major, interleaved `x0 y0 z0 x1 ...`) or `LayoutLeft`
  (column major, strided `x0 x1 ... y0 ... z0 ...`).
  - Host copies are always `LayoutRight`: MOAB's `get_coords(Range, double*)`
    and dense tags, VTK `Points` and the text format all use it, so no
    repacking happens at those boundaries.
  - Device copies default to `LayoutLeft` in CUDA/HIP builds
    (`DefaultDeviceLayout`), where thread `v` of a warp reading `(v, d)`
    makes consecutive threads touch consecutive addresses for every
    component; `LayoutRight` otherwise. Override with the template argument,
    e.g. `Mesh<double, int, LayoutRight>`.
  - Trade offs (not measured on a GPU here): when all three components are
    used the bytes moved are the same for both layouts; `LayoutLeft` keeps
    every load fully coalesced, `LayoutRight` reads each vertex as one 24 byte
    chunk and suits CPU caches; a kernel touching one component moves 3x
    the needed bytes with `LayoutRight`.
* Sync between different layouts transposes on the host (parallel over rows
  with the host executor) through a staging buffer in device order, then one
  contiguous copy. Such syncs are always blocking. A single column matrix is
  identical in both layouts, so scalar fields never transpose and alias on
  host only nodes.
* CSR element connectivity: mixed element types and polygons.
* `global_id` (int64) and `owner` (rank) per vertex for MPI.
* Vertex to element adjacency is built on the host by counting sort,
  O(nv + nconn), and uploaded like any other array.

## 5b. Traversal and queries on the device

* **Element to element across facets** (`algo::build_element_neighbors`):
  two elements are neighbors when they share at least `dim` vertices (2 in
  2D, 3 in 3D). For conforming meshes of linear elements this is exactly
  "shares an edge" / "shares a face", and it needs no edge or face entities.
  Built on the device in two passes over the vertex to element lists (count,
  host prefix sum, fill), no atomics, deterministic order.
* **Measures**: polygon area as the norm of the fan vector area (exact for
  planar polygons; for a warped polygon it is the projected area, which is
  below MOAB `mbsize`'s sum of triangle areas around the vertex mean at
  second order in the warping, about 1e-3 relative on coarse sphere meshes),
  tet volume by triple product, hex volume as the volume of the trilinear map
  (integral of det J by 2x2x2 Gauss, exact since det J has degree <= 2 per
  reference coordinate). Any split of a hex into tets is exact only for
  planar faces: on `hex01.vtk` and the corner hexes of `spectral.h5m` the
  five tet (mbsize) and six tet splits are off by up to 13%.
* **MOAB import**: corner nodes only (Hex27 becomes Hex8); MPAS padded
  polygons (`ABCDEFFF`) lose the repeated nodes with MOAB's own rule (drop
  the last node while it equals the previous and more than three remain);
  `MBPOLYHEDRON` throws (its connectivity is faces).
* **Bounding box** via `transform_reduce` with a box union operation;
  **nearest vertex** by brute force per query point (O(nq * nv); adequate for
  probes, use a spatial tree for many queries).
* `tests/moab_verify.hpp` (used by `test_moab` and
  `moab_gpu_query --verify`) checks each against MOAB's own answers
  (`MeshTopoUtil::get_average_position`, vertex to element adjacencies,
  facet adjacencies through created edges/faces, MOAB coordinates).

## 6. MPI on hybrid nodes

* **Device binding**: node local rank from `MPI_Comm_split_type(...,
  MPI_COMM_TYPE_SHARED, ...)`, device = local rank mod visible devices. If
  the launcher restricts visibility per rank, each rank sees one GPU and
  picks device 0. No GPU visible: falls back to a host executor.
* **Halo plan** (`HaloExchange::from_owners`): ghosts are grouped by owner;
  requested global ids go to owners with `MPI_Alltoall` (counts) and
  `MPI_Alltoallv` (ids); owners map ids to local indices. Matching order is
  the order of the request, so no sorting assumptions are needed. Owned
  global ids must be unique per rank. Invalid owners, duplicate owned ids
  and ids requested from a non owner are agreed on with an `MPI_Allreduce`
  and throw on every rank (`mpi::collective_require`), so one bad rank
  cannot leave the others blocked in the next collective.
* **Exchange** (`exchange(DualMatrix)` in either layout, or a flat `DualArray`
  with `ncomp`): pack kernel into a device buffer, stream sync, then either
  pass device pointers to MPI (GPU aware, opt in through
  `PORTEX_GPU_AWARE_MPI=1`) or stage through pinned host buffers, then an
  unpack kernel. A GPU aware request throws when the library reports no
  device buffer support (`mpi::mpi_gpu_support()`: MPICH >= 4
  `MPIX_GPU_query_support`, Open MPI `MPIX_Query_{cuda,rocm}_support`);
  with no such query the user's choice is trusted. Messages are `MPI_BYTE` and limited to `INT_MAX` bytes each.

## 7. Known limits and next steps (in priority order)

1. **Halo plan setup uses all to all collectives**, O(P) memory per rank.
   Fine to a few thousand ranks; beyond that switch to a sparse protocol
   (NBX with `MPI_Issend`/`MPI_Ibarrier`, or `MPI_Neighbor_alltoallv` on a
   distributed graph communicator). Exchange itself is already point to point.
2. **No overlap of halo exchange with interior compute.** Next step: split
   entities into interior and boundary sets, launch interior work on the
   stream, run the exchange, then the boundary work.
3. **Allocation cost**: `cudaMalloc` per Array. For frequent temporaries add
   stream ordered allocation (`cudaMallocAsync` / `hipMallocAsync`) behind an
   executor option.
4. **One stream per executor.** Multiple executors on one GPU give multiple
   streams; cross executor ordering then needs Blocking copies or events.
5. **I/O**: ASCII text and VTU are for tests and inspection. Production scale
   parallel I/O should go through MOAB's parallel HDF5 via the adapter.
6. **MOAB import runs on the host** (one pass over MOAB's connectivity) and
   the adapter imports corner nodes only (no higher order nodes). Parallel
   meshes: pass the `ParallelComm` to `import` to fill owners, then build a
   `HaloExchange` from owners and global ids.
7. **Transposing syncs run on the host.** For very large coordinate arrays a
   device side transpose kernel would avoid the host pass.
8. **SYCL** would be a third device backend following the same pattern
   (queue in place of stream, `parallel_for` over `sycl::range`).
