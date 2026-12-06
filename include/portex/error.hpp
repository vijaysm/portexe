// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

#include "config.hpp"

namespace portex {

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace detail {
[[noreturn]] inline void raise(const char* file, int line, const std::string& msg) {
  std::ostringstream os;
  os << "portex error at " << file << ":" << line << ": " << msg;
  throw Error(os.str());
}
}  // namespace detail

}  // namespace portex

// Host side precondition check that is always on (cheap, user facing).
#define PORTEX_REQUIRE(cond, msg)                                      \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::ostringstream portex_os_;                                   \
      portex_os_ << "requirement failed: " #cond " : " << msg;         \
      ::portex::detail::raise(__FILE__, __LINE__, portex_os_.str());   \
    }                                                                  \
  } while (0)

// Device and host assertion used inside View accessors. Compiled out unless
// PORTEX_BOUNDS_CHECK is defined. assert() is supported in device code by
// both CUDA and HIP.
#if defined(PORTEX_BOUNDS_CHECK)
#include <cassert>
#define PORTEX_ASSERT(cond) assert(cond)
#else
#define PORTEX_ASSERT(cond) ((void)0)
#endif
