// Minimal test harness (no external dependency, keeps builds fast).
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "portex/portex.hpp"

namespace ptest {

inline int& failures() {
  static int f = 0;
  return f;
}

#define PT_CHECK(cond)                                                              \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
      ++::ptest::failures();                                                        \
    }                                                                               \
  } while (0)

#define PT_CHECK_NEAR(a, b, tol)                                                    \
  do {                                                                              \
    const double pt_a_ = static_cast<double>(a), pt_b_ = static_cast<double>(b);    \
    if (!(std::fabs(pt_a_ - pt_b_) <= (tol))) {                                     \
      std::fprintf(stderr, "  FAIL %s:%d: %s = %.17g vs %s = %.17g (tol %g)\n",     \
                   __FILE__, __LINE__, #a, pt_a_, #b, pt_b_, double(tol));          \
      ++::ptest::failures();                                                        \
    }                                                                               \
  } while (0)

#define PT_CHECK_THROWS(stmt)                                                       \
  do {                                                                              \
    bool pt_thrown_ = false;                                                        \
    try { stmt; } catch (const ::portex::Error&) { pt_thrown_ = true; }             \
    if (!pt_thrown_) {                                                              \
      std::fprintf(stderr, "  FAIL %s:%d: expected portex::Error from %s\n",        \
                   __FILE__, __LINE__, #stmt);                                      \
      ++::ptest::failures();                                                        \
    }                                                                               \
  } while (0)

struct ExecPair {
  std::string name;
  std::shared_ptr<portex::Executor> host, dev;
};

// Every (host, device) combination this build and machine can run.
inline std::vector<ExecPair> exec_pairs(bool verbose = true) {
  using namespace portex;
  std::vector<ExecPair> v;
  v.push_back({"serial+serial(aliased)", make_host_executor(false), make_host_executor(false)});
#if PORTEX_HAS_OPENMP
  v.push_back({"openmp+openmp(aliased)", make_host_executor(true), make_host_executor(true)});
  v.push_back({"openmp+emulated", make_host_executor(true), make_emulated_device_executor()});
#endif
  v.push_back({"serial+emulated", make_host_executor(false), make_emulated_device_executor()});
  if (gpu_device_count() > 0) {
    v.push_back({"pinned+gpu", make_host_executor(true, true), make_gpu_executor(0)});
    v.push_back({"pageable+gpu", make_host_executor(true, false), make_gpu_executor(0)});
  } else if (verbose) {
    std::printf("  note: no GPU visible (backend %s); GPU executor pairs skipped\n",
                PORTEX_HAS_GPU ? "compiled" : "not compiled");
  }
  return v;
}

inline bool& quiet() {
  static bool q = false;
  return q;
}

inline void run(const char* name, const std::function<void()>& fn) {
  const int before = failures();
  try {
    fn();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "  FAIL %s: unexpected exception: %s\n", name, e.what());
    ++failures();
  }
  if (!quiet() || failures() != before)
    std::printf("[%s] %s\n", failures() == before ? " ok " : "FAIL", name);
}

inline int finish() {
  if (failures()) std::printf("%d check(s) failed\n", failures());
  return failures() ? 1 : 0;
}

}  // namespace ptest
