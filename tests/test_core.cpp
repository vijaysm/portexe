// Executors, copies, Array, DualArray, parallel_for, parallel_reduce_sum.
#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>

#include "portex_test.hpp"

using namespace portex;

void test_allocation() {
  for (auto& p : ptest::exec_pairs(false)) {
    for (auto* e : {p.host.get(), p.dev.get()}) {
      PT_CHECK(e->allocate(0) == nullptr);
      e->deallocate(nullptr);
      void* q = e->allocate(1000);
      PT_CHECK(q != nullptr);
      if (e->host_accessible()) {
        PT_CHECK(reinterpret_cast<std::uintptr_t>(q) % 64 == 0);
        std::memset(q, 1, 1000);
      }
      e->deallocate(q);
      // Scratch grows and stays valid.
      void* s1 = e->scratch(16);
      void* s2 = e->scratch(8);
      PT_CHECK(s1 == s2);
      PT_CHECK(e->scratch(1 << 20) != nullptr);
    }
  }
}

// host -> A -> B -> host for every ordered pair of executors, both sync modes.
void test_copy_matrix() {
  std::vector<std::shared_ptr<Executor>> ex{make_host_executor(false), make_emulated_device_executor()};
#if PORTEX_HAS_GPU
  if (gpu_device_count() > 0) {
    ex.push_back(make_gpu_executor(0));
    ex.push_back(make_host_executor(false, true));
  }
#endif
  auto host = make_host_executor(false);
  const index_t n = 10007;
  std::vector<double> ref(static_cast<std::size_t>(n));
  for (index_t i = 0; i < n; ++i) ref[static_cast<std::size_t>(i)] = 0.5 * static_cast<double>(i) - 3.0;
  for (auto& a : ex)
    for (auto& b : ex)
      for (Sync s : {Sync::Blocking, Sync::Async}) {
        Array<double> A(a, n), B(b, n);
        std::vector<double> out(static_cast<std::size_t>(n), -1.0);
        copy_bytes(*a, A.data(), *host, ref.data(), A.bytes(), s);
        a->synchronize();
        copy_bytes(*b, B.data(), *a, A.data(), A.bytes(), s);
        a->synchronize();
        b->synchronize();
        copy_bytes(*host, out.data(), *b, B.data(), B.bytes(), s);
        b->synchronize();
        PT_CHECK(out == ref);
      }
}

void test_array_semantics() {
  auto h = make_host_executor(false);
  auto d = make_emulated_device_executor();
  Array<int> a(h, 5);
  for (int i = 0; i < 5; ++i) a.host_view()[i] = i * i;
  Array<int> b = a.clone(d);
  Array<int> c = b.clone(h);
  for (int i = 0; i < 5; ++i) PT_CHECK(c.host_view()[i] == i * i);
  Array<int> moved = std::move(c);
  PT_CHECK(c.data() == nullptr && c.size() == 0);
  PT_CHECK(moved.size() == 5);
  Array<int> wrong(h, 4);
  PT_CHECK_THROWS(wrong.copy_from(a));
  Array<int> z(h, 0);
  PT_CHECK(z.data() == nullptr && z.empty());
  Array<int> z2 = z.clone(d);
  PT_CHECK(z2.size() == 0);
#if PORTEX_HAS_GPU
  if (gpu_device_count() > 0) {
    Array<int> g(make_gpu_executor(0), 3);
    PT_CHECK_THROWS(g.host_view());
  }
#endif
}

void test_dual_array() {
  // Emulated device memory is poisoned, so forgetting sync_device is visible.
  auto h = make_host_executor(false);
  auto d = make_emulated_device_executor(true);
  DualArray<std::int32_t> a(h, d, 4);
  PT_CHECK(!a.aliased());
  for (int i = 0; i < 4; ++i) a.host_view()[i] = 10 + i;
  PT_CHECK(a.device_view()[0] == static_cast<std::int32_t>(0xA5A5A5A5u));  // not synced yet
  a.modify_host();
  PT_CHECK(a.need_sync_device());
  a.sync_device();
  PT_CHECK(!a.need_sync_device());
  for (int i = 0; i < 4; ++i) PT_CHECK(a.device_view()[i] == 10 + i);

  // Device write, unmarked: sync_host must not copy (no flag set).
  a.device_view()[0] = 99;
  a.sync_host();
  PT_CHECK(a.host_view()[0] == 10);
  a.modify_device();
  a.sync_host();
  PT_CHECK(a.host_view()[0] == 99);

  // Conflicting modifications are an error, not a silent overwrite.
  a.modify_host();
  PT_CHECK_THROWS(a.modify_device());
  a.clear_sync_state();

  // Aliased pair: one buffer, syncs are no-ops.
  DualArray<double> b(h, make_host_executor(false), 3);
  PT_CHECK(b.aliased());
  PT_CHECK(b.host_view().data() == b.device_view().data());
  b.modify_host();
  b.modify_device();  // allowed when aliased
  PT_CHECK(!b.need_sync_device() && !b.need_sync_host());

  PT_CHECK_THROWS((DualArray<int>(d, h, 3)));  // first executor must be host
}

void test_parallel_for() {
  for (auto& p : ptest::exec_pairs(false)) {
    for (index_t n : {index_t(0), index_t(1), index_t(255), index_t(256), index_t(257), index_t(4095),
                      index_t(4096), index_t(100003)}) {
      DualArray<double> a(p.host, p.dev, n);
      auto dv = a.device_view();
      fill(*p.dev, dv, -1.0);
      parallel_for(*p.dev, n, PORTEX_LAMBDA(index_t i) { dv[i] = 2.0 * static_cast<double>(i) + 1.0; });
      a.modify_device();
      a.sync_host();
      bool ok = true;
      for (index_t i = 0; i < n; ++i) ok = ok && a.host_view()[i] == 2.0 * static_cast<double>(i) + 1.0;
      PT_CHECK(ok);
    }
    // Sub range [begin, end) leaves the rest untouched.
    DualArray<int> b(p.host, p.dev, 1000);
    auto bv = b.device_view();
    fill(*p.dev, bv, 0);
    parallel_for(*p.dev, index_t(100), index_t(900), PORTEX_LAMBDA(index_t i) { bv[i] = 1; });
    b.modify_device();
    b.sync_host();
    int s = 0;
    for (index_t i = 0; i < 1000; ++i) s += b.host_view()[i];
    PT_CHECK(s == 800 && b.host_view()[99] == 0 && b.host_view()[100] == 1 && b.host_view()[899] == 1 &&
             b.host_view()[900] == 0);
  }
}

void test_reduce() {
  for (auto& p : ptest::exec_pairs(false)) {
    for (index_t n : {index_t(0), index_t(1), index_t(257), index_t(4096), index_t(1000003)}) {
      // Exact integer reduction.
      const auto si = parallel_reduce_sum<std::int64_t>(*p.dev, n, PORTEX_LAMBDA(index_t i, std::int64_t & acc) {
        acc += i;
      });
      PT_CHECK(si == n * (n - 1) / 2);
      // Floating point: accuracy against long double and run to run determinism.
      auto body = PORTEX_LAMBDA(index_t i, double& acc) { acc += 1.0 / static_cast<double>(i + 1); };
      const double s1 = parallel_reduce_sum<double>(*p.dev, n, body);
      const double s2 = parallel_reduce_sum<double>(*p.dev, n, body);
      long double ref = 0;
      for (index_t i = 0; i < n; ++i) ref += 1.0L / static_cast<long double>(i + 1);
      PT_CHECK(std::memcmp(&s1, &s2, sizeof(double)) == 0);
      PT_CHECK_NEAR(s1, static_cast<double>(ref), 1e-12 * (1.0 + static_cast<double>(ref)));
    }
    // Reduction reading device data.
    DualArray<float> a(p.host, p.dev, 5000);
    for (index_t i = 0; i < 5000; ++i) a.host_view()[i] = 0.25f;
    a.modify_host();
    a.sync_device();
    auto av = a.device_view();
    const float s = parallel_reduce_sum<float>(*p.dev, a.size(), PORTEX_LAMBDA(index_t i, float& acc) { acc += av[i]; });
    PT_CHECK(s == 1250.0f);  // exactly representable partial sums
  }
}

// DualMatrix in both device layouts over every executor pair.
template <class DL>
void check_dual_matrix(const ptest::ExecPair& p) {
  const index_t rows = 1001, cols = 3;
  DualMatrix<double, DL> a(p.host, p.dev, rows, cols);
  const bool expect_alias = p.dev->memory_space() == MemorySpace::Host && std::is_same<DL, LayoutRight>::value;
  PT_CHECK(a.aliased() == expect_alias);
  PT_CHECK((a.transposes() == !std::is_same<DL, LayoutRight>::value));
  auto h = a.host_view();
  for (index_t i = 0; i < rows; ++i)
    for (index_t j = 0; j < cols; ++j) h(i, j) = static_cast<double>(10 * i + j);
  PT_CHECK(h.storage()[3 * 7 + 2] == 72.0);  // host is always row major (interleaved)
  a.modify_host();
  a.sync_device();
  if (p.dev->host_accessible()) {  // inspect device storage order directly
    const auto st = a.device_view().storage();
    const index_t off = std::is_same<DL, LayoutLeft>::value ? 2 * rows + 7 : 3 * 7 + 2;
    PT_CHECK(st[off] == 72.0);
  }
  const auto d = a.device_view();
  parallel_for(*p.dev, rows, PORTEX_LAMBDA(index_t i) {
    for (index_t j = 0; j < cols; ++j) d(i, j) += 0.5;
  });
  a.modify_device();
  a.sync_host();
  bool ok = true;
  for (index_t i = 0; i < rows; ++i)
    for (index_t j = 0; j < cols; ++j) ok = ok && h(i, j) == static_cast<double>(10 * i + j) + 0.5;
  PT_CHECK(ok);
  a.modify_host();
  PT_CHECK(expect_alias || (a.need_sync_device() && !a.need_sync_host()));
  if (!expect_alias) PT_CHECK_THROWS(a.modify_device());
  a.clear_sync_state();
  // A single column is the same in every layout: aliases on host memory.
  DualMatrix<float, DL> v(p.host, p.dev, 10, 1);
  PT_CHECK(v.aliased() == (p.dev->memory_space() == MemorySpace::Host));
  PT_CHECK_THROWS(a.host_view().vec());
}

void test_dual_matrix() {
  for (auto& p : ptest::exec_pairs(false)) {
    check_dual_matrix<LayoutRight>(p);
    check_dual_matrix<LayoutLeft>(p);
  }
  MatrixView<int, LayoutLeft> l{nullptr, 5, 3};
  MatrixView<int, LayoutRight> r{nullptr, 5, 3};
  PT_CHECK(&l(4, 2) - l.ptr == 2 * 5 + 4 && &r(4, 2) - r.ptr == 4 * 3 + 2);
}

// Kernel template arguments must not be function local types (nvcc rule).
struct MinMax {
  double lo, hi;
};
struct MinMaxOp {
  PORTEX_INLINE MinMax operator()(const MinMax& x, const MinMax& y) const {
    return {x.lo < y.lo ? x.lo : y.lo, x.hi > y.hi ? x.hi : y.hi};
  }
};

void test_transform_reduce() {
  for (auto& p : ptest::exec_pairs(false)) {
    const index_t n = 100003;
    DualArray<double> a(p.host, p.dev, n);
    for (index_t i = 0; i < n; ++i) a.host_view()[i] = std::sin(0.001 * static_cast<double>(i * i % 7919));
    a.modify_host();
    a.sync_device();
    const auto av = a.device_view();
    double mn = 1e300, mx = -1e300, sm = 0;
    for (index_t i = 0; i < n; ++i) {
      mn = std::min(mn, a.host_view()[i]);
      mx = std::max(mx, a.host_view()[i]);
    }
    const double inf = std::numeric_limits<double>::infinity();
    PT_CHECK(transform_reduce(*p.dev, n, inf, Min<double>{}, PORTEX_LAMBDA(index_t i) { return av[i]; }) == mn);
    PT_CHECK(transform_reduce(*p.dev, n, -inf, Max<double>{}, PORTEX_LAMBDA(index_t i) { return av[i]; }) == mx);
    sm = transform_reduce(*p.dev, n, 0.0, Sum<double>{}, PORTEX_LAMBDA(index_t i) { return av[i]; });
    const double sm2 = parallel_reduce_sum<double>(*p.dev, n, PORTEX_LAMBDA(index_t i, double& acc) { acc += av[i]; });
    PT_CHECK_NEAR(sm, sm2, 1e-9);
    PT_CHECK(transform_reduce(*p.dev, 0, 7.0, Sum<double>{}, PORTEX_LAMBDA(index_t) { return 1.0; }) == 7.0);
    // Aggregate T: min and max in one pass.
    const MinMax r = transform_reduce(*p.dev, n, MinMax{inf, -inf}, MinMaxOp{},
                                      PORTEX_LAMBDA(index_t i) { return MinMax{av[i], av[i]}; });
    PT_CHECK(r.lo == mn && r.hi == mx);
  }
}

int main() {
  std::printf("portex %d.%d.%d test_core\n", version_major, version_minor, version_patch);
  ptest::exec_pairs(true);
  ptest::run("allocation and scratch", test_allocation);
  ptest::run("copy matrix (all executor pairs, blocking and async)", test_copy_matrix);
  ptest::run("Array semantics", test_array_semantics);
  ptest::run("DualArray sync semantics", test_dual_array);
  ptest::run("parallel_for sizes and ranges", test_parallel_for);
  ptest::run("parallel_reduce_sum accuracy and determinism", test_reduce);
  ptest::run("DualMatrix layouts, transposing sync, aliasing", test_dual_matrix);
  ptest::run("transform_reduce: min, max, sum, aggregate", test_transform_reduce);
  return ptest::finish();
}
