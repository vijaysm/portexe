# Review of the earlier prototype (executor.hpp / mesh.hpp / *.cu)

Each finding lists the evidence. "Proven" means reproduced by a program in
this review; "by inspection" means read from the code with the reason given.

## Critical

**C1. Copying device data back to the host always fails.** Proven.
`SimpleMesh::sync_from` calls `exec->copy_to(...)` on the CPU executor with a
device source, and `CpuExecutor::copy_to` throws for any non host source.
Steps 5 and 7 of `example.cu` therefore throw on a real GPU, so the advertised
load, compute, sync back, write workflow never completed. Reproduced on CPU
with a stand in device executor:

```
clone_to: ok
sync_from FAILED: CPU executor cannot copy from device
```

The root cause is the design: the copy direction was dispatched on the
destination executor's type, but only the side that owns a GPU stream can
perform a host/device copy. portex replaces the asymmetric `copy_to/copy_from`
pair with one free function, `copy_bytes(dst_exec, dst, src_exec, src, n)`,
that picks the GPU side regardless of direction (tested over every ordered
pair of executors, blocking and asynchronous).

**C2. One Definition Rule violation and silent loss of the GPU path.**
By inspection. `CudaExecutor` was declared only under `#ifdef __CUDACC__`, and
the inline `Executor::create_cuda` had different bodies in .cu and .cpp
translation units. Any plain C++ file in a CUDA build got the "CUDA support
not compiled" body. portex selects backends with build system definitions
applied to every translation unit (`PORTEX_ENABLE_CUDA`/`HIP`), keeps class
layouts identical everywhere, and fails with a clear message only when a
non device translation unit tries to launch a kernel.

**C3. The "operations" were not portable.** By inspection. All mesh kernels
were CUDA only; there was no CPU implementation and no HIP path, so the
executor abstraction moved memory but could not run the algorithms anywhere
else. portex writes each kernel once (`parallel_for` with `PORTEX_LAMBDA`)
and dispatches to Serial, OpenMP, CUDA or HIP at run time.

## High

**H1. No dirty tracking.** `sync_from` always copied coordinates and the
data field, never connectivity, and had no notion of which side was current.
portex `DualArray` copies only arrays marked modified and throws if both
sides are marked (a data race in the caller).

**H2. Device wide synchronization and the default stream.** Every copy used
synchronous `cudaMemcpy`; `synchronize()` called `cudaDeviceSynchronize`,
which also waits on other libraries' streams. portex uses one non blocking
stream per executor, stream ordered async copies, and stream level sync.

**H3. 32 bit index arithmetic in kernels.** `Index idx` with
`idx < num_vertices * 3` overflows at about 715 million vertices for
`int`. portex uses signed 64 bit loop indices and grid stride loops.

**H4. MPI claims without MPI support.** The README described MPI usage but
the code had no device binding, no halo exchange and no handling of non GPU
aware MPI. portex adds node local device binding, a halo exchange with
device packing and host staging, and tests on 1 to 4 ranks.

**H5. Fixed vertices per element.** Mixed meshes and polygons (MPAS style
grids) could not be represented. portex uses CSR connectivity.

## Medium

* M1. Lossy text output: `std::ofstream` defaults to 6 significant digits,
  so write then read changed coordinates. Proven for portex's writer by a
  planted mutation (setting precision 6 makes `test_mesh` fail); portex
  writes `max_digits10` (17 for double) and tests bitwise round trips.
* M2. Missing includes (`<cstdlib>` for `std::malloc`, `<stdexcept>`/
  `<string>` in `mesh_kernels.cuh`); compiled only by accident of
  transitive includes.
* M3. `cudaSetDevice` changed global state and was never restored. portex
  uses a scoped `DeviceGuard`.
* M4. `SimpleMesh::allocate` leaked when called twice.
* M5. Build: architecture hard coded to sm_70, `CUDA_SEPARABLE_COMPILATION`
  enabled without need (extra device link step, slower builds), no install
  or package export, no tests. `build.sh` guessed architectures from GPU
  marketing names.
* M6. Documentation stated the code was "fully functional and ready to
  compile" and quoted speedups and bandwidths without any measurement. It
  had not been compiled. portex documents exactly what was verified and how.
