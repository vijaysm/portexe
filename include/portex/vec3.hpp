// SPDX-License-Identifier: BSD-3-Clause
//
// Vec3<Real>: a position or vector (x, y, z) as a value type, callable on
// host and device. Mesh coordinates are stored interleaved
// [x0 y0 z0 x1 y1 z1 ...]; MeshView::point(v) loads one Vec3 and
// MeshView::set_point(v, p) stores one.
#pragma once

#include <cmath>

#include "config.hpp"

namespace portex {

template <class Real>
struct Vec3 {
  Real x, y, z;

  PORTEX_INLINE Real& operator[](int d) { return d == 0 ? x : (d == 1 ? y : z); }
  PORTEX_INLINE const Real& operator[](int d) const { return d == 0 ? x : (d == 1 ? y : z); }

  PORTEX_INLINE Vec3& operator+=(const Vec3& o) {
    x += o.x;
    y += o.y;
    z += o.z;
    return *this;
  }
  PORTEX_INLINE Vec3& operator-=(const Vec3& o) {
    x -= o.x;
    y -= o.y;
    z -= o.z;
    return *this;
  }
  PORTEX_INLINE Vec3& operator*=(Real s) {
    x *= s;
    y *= s;
    z *= s;
    return *this;
  }
};

template <class Real>
PORTEX_INLINE Vec3<Real> operator+(Vec3<Real> a, const Vec3<Real>& b) { return a += b; }
template <class Real>
PORTEX_INLINE Vec3<Real> operator-(Vec3<Real> a, const Vec3<Real>& b) { return a -= b; }
template <class Real>
PORTEX_INLINE Vec3<Real> operator*(Vec3<Real> a, Real s) { return a *= s; }
template <class Real>
PORTEX_INLINE Vec3<Real> operator*(Real s, Vec3<Real> a) { return a *= s; }

template <class Real>
PORTEX_INLINE Real dot(const Vec3<Real>& a, const Vec3<Real>& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class Real>
PORTEX_INLINE Vec3<Real> cross(const Vec3<Real>& a, const Vec3<Real>& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
template <class Real>
PORTEX_INLINE Real norm(const Vec3<Real>& a) {
  using std::sqrt;
  return sqrt(dot(a, a));
}

}  // namespace portex
