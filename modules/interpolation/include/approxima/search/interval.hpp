/**
 * @file interval.hpp
 * @brief Binary search for the interval that contains a query point.
 */
#pragma once
#include <algorithm>
#include <vector>
#include <cstddef>
namespace numina::approxima::search {
/// @brief Index i of the interval [x_i, x_{i+1}] that contains q, clamped to the valid range.
template<class X>
std::size_t interval(const std::vector<X>& x, X q) {
    if (q <= x.front()) return 0;
    if (q >= x.back()) return x.size()-2;
    return static_cast<std::size_t>(std::upper_bound(x.begin(), x.end(), q)-x.begin()-1);
}
}
