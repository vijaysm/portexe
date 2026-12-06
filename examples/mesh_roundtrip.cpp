// The original workflow, done correctly:
//   load mesh on the host -> copy to the device -> query and modify there ->
//   synchronize back -> write to disk.
//
// Usage: mesh_roundtrip [input.txt] [output_prefix]
//   input: portex text format or the legacy prototype format. Without an
//   input file a 200x200 quad grid is generated.
#include <chrono>
#include <cstdio>
#include <string>

#include "portex/portex.hpp"

using namespace portex;

int main(int argc, char** argv) {
  try {
    auto host = make_host_executor(/*openmp=*/true, /*pinned=*/gpu_device_count() > 0);
    auto dev = make_default_device_executor();  // GPU if present, else host (aliased)
    std::printf("host executor: %s, device executor: %s\n", host->name().c_str(), dev->name().c_str());

    Mesh<double, std::int32_t> mesh =
        argc > 1 ? io::read_text(argv[1], host, dev) : gen::make_strip_partition(200, 200, 0, 1, host, dev);
    const std::string prefix = argc > 2 ? argv[2] : "roundtrip";
    std::printf("mesh: %lld vertices, %lld elements\n", static_cast<long long>(mesh.num_vertices()),
                static_cast<long long>(mesh.num_elements()));

    auto t0 = std::chrono::steady_clock::now();
    mesh.sync_device();  // host -> device for everything marked modified
    auto t1 = std::chrono::steady_clock::now();

    // Query on the device: per vertex radius and element centroids.
    auto& radius = mesh.add_field("radius", EntityKind::Vertex);
    auto& centroid = mesh.add_field("centroid", EntityKind::Element, 3);
    radius.data.sync_device();
    centroid.data.sync_device();
    algo::vertex_radius(mesh, radius.data.device_view().vec());
    algo::element_centroids(mesh, centroid.data.device_view());
    radius.data.modify_device();
    centroid.data.modify_device();

    // Device reduction (deterministic, returns a completed value).
    const auto r = radius.data.device_view().vec();
    const double rsum = parallel_reduce_sum<double>(*dev, r.size(), PORTEX_LAMBDA(index_t i, double& a) { a += r[i]; });

    // Manipulate on the device: scale geometry by 2.
    algo::scale_coordinates(mesh, 2.0);
    mesh.coords().modify_device();
    dev->synchronize();
    auto t2 = std::chrono::steady_clock::now();

    mesh.sync_host();  // only the arrays modified on the device are copied
    auto t3 = std::chrono::steady_clock::now();

    io::write_text(mesh, prefix + ".txt");
    io::write_vtu(mesh, prefix + ".vtu");

    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::printf("sum of vertex radii (before scaling) = %.15g\n", rsum);
    std::printf("timings [ms]: to device %.3f | compute %.3f | to host %.3f\n", ms(t0, t1), ms(t1, t2), ms(t2, t3));
    std::printf("wrote %s.txt and %s.vtu\n", prefix.c_str(), prefix.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
