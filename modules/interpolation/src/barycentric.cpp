/**
 * @file barycentric.cpp
 * @brief Implementation of the compiled barycentric Lagrange kernels.
 */
#include "approxima/kernels/barycentric.hpp"

#include <cfloat>
#include <cmath>

namespace numina::approxima::kernels {

void barycentric_weights(const double* x, std::size_t n, double* w) noexcept {
    // Signed index and a single parallel-for directive: the subset of OpenMP 2.0 that
    // MSVC /openmp supports. Each iteration writes only w[i], so there is no data race.
    const int count = static_cast<int>(n);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int i = 0; i < count; ++i) {
        const std::size_t k = static_cast<std::size_t>(i);
        double weight = 1.0;
        for (std::size_t j = 0; j < n; ++j)
            if (k != j) weight /= x[k] - x[j];
        w[k] = weight;
    }
}

double barycentric_rounding_estimate(const double* x, const double* w,
                                     std::size_t n, double q) noexcept {
    double sum = 0.0;
    double absolute_sum = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
        const double term = w[j] / (q - x[j]);
        sum += term;
        absolute_sum += std::abs(term);
    }
    return DBL_EPSILON * (absolute_sum / std::abs(sum));
}

} // namespace numina::approxima::kernels
