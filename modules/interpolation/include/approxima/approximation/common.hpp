/**
 * @file common.hpp
 * @brief Shared numerics for the polynomial and rational approximants.
 *
 * Contents:
 * - ScaledDomain maps abscissas to t in [-1, 1].
 * - plan_query applies the extrapolation policy to a query.
 * - Chebyshev basis rows, Clenshaw evaluation and its derivative.
 * - Dense solvers: pivoted Gaussian elimination for square systems, and Householder QR
 *   for linear least squares. Neither forms the normal equations.
 *
 * This header is internal to the approximation module. Users should include the
 * approximant headers instead.
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <utility>
#include <vector>
#include "../core/policies.hpp"
#include "../core/result.hpp"

namespace numina::approxima::detail {

/** @brief Affine map from the sample domain [lower, upper] onto t in [-1, 1]. */
struct ScaledDomain {
    double centre{0.0};      ///< Midpoint of the domain.
    double half_width{1.0};  ///< Half the domain length; must be positive.

    double lower() const noexcept { return centre - half_width; }
    double upper() const noexcept { return centre + half_width; }
    double to_t(double x) const noexcept { return (x - centre) / half_width; }
};

/** @brief Result of applying the extrapolation policy to one query. */
struct QueryPlan {
    double t{0.0};        ///< Scaled query in [-1, 1] (clamped under clamp).
    bool constant{false}; ///< True when the query was clamped; the derivative is then 0.
};

/**
 * @brief Applies the extrapolation policy to a query coordinate.
 *
 * Inside the domain the query is used as is. Outside it, reject returns out_of_range,
 * linear returns unsupported_operation, and clamp moves the query to the nearest
 * endpoint and marks the plan as constant.
 */
inline Result<QueryPlan> plan_query(double x, const ScaledDomain& domain, Extrapolation policy) {
    if (!std::isfinite(x))
        return std::unexpected(Error{ErrorCode::invalid_input, "Query coordinate is not finite"});
    if (x >= domain.lower() && x <= domain.upper())
        return QueryPlan{domain.to_t(x), false};
    if (policy == Extrapolation::reject)
        return std::unexpected(Error{ErrorCode::out_of_range, "Query is outside the fitted domain"});
    if (policy == Extrapolation::linear)
        return std::unexpected(Error{ErrorCode::unsupported_operation,
            "Linear extrapolation is not implemented for this approximant"});
    const double clamped = std::clamp(x, domain.lower(), domain.upper());
    return QueryPlan{domain.to_t(clamped), true};
}

/** @brief Fills row[0..p-1] with T_0(t)..T_{p-1}(t) by the three-term recurrence. */
inline void chebyshev_row(double t, std::size_t p, double* row) noexcept {
    if (p == 0) return;
    row[0] = 1.0;
    if (p > 1) row[1] = t;
    for (std::size_t j = 2; j < p; ++j)
        row[j] = 2.0 * t * row[j - 1] - row[j - 2];
}

/** @brief Value of sum_j c_j T_j(t) by Clenshaw's recurrence. @p n is the number of coefficients. */
inline double clenshaw(const double* c, std::size_t n, double t) noexcept {
    if (n == 0) return 0.0;
    double b1 = 0.0, b2 = 0.0;
    for (std::size_t j = n; j-- > 1;) {
        const double b0 = c[j] + 2.0 * t * b1 - b2;
        b2 = b1;
        b1 = b0;
    }
    return c[0] + t * b1 - b2;
}

/**
 * @brief Derivative of sum_j c_j T_j(t) with respect to t.
 *
 * Uses dT_{j+1}/dt = 2 T_j + 2 t dT_j/dt - dT_{j-1}/dt, tracking T_j and dT_j together.
 */
inline double clenshaw_derivative(const double* c, std::size_t n, double t) noexcept {
    if (n <= 1) return 0.0;
    double t_prev = 1.0, t_curr = t;  // T_0, T_1
    double d_prev = 0.0, d_curr = 1.0;  // dT_0, dT_1
    double sum = c[1];
    for (std::size_t j = 2; j < n; ++j) {
        const double t_next = 2.0 * t * t_curr - t_prev;
        const double d_next = 2.0 * t_curr + 2.0 * t * d_curr - d_prev;
        sum += c[j] * d_next;
        t_prev = t_curr; t_curr = t_next;
        d_prev = d_curr; d_curr = d_next;
    }
    return sum;
}

/**
 * @brief Solves the n x n system A x = b by Gaussian elimination with partial pivoting.
 *
 * A is row-major and is taken by value. A pivot at most n * epsilon times the largest
 * entry of A reports singular_system.
 */
inline Result<std::vector<double>> solve_square(std::vector<double> a, std::vector<double> b,
                                                std::size_t n) {
    double scale = 0.0;
    for (double v : a) {
        if (!std::isfinite(v))
            return std::unexpected(Error{ErrorCode::numerical_instability, "System matrix is not finite"});
        scale = std::max(scale, std::fabs(v));
    }
    const double tolerance = static_cast<double>(n) * std::numeric_limits<double>::epsilon() * scale;
    for (std::size_t k = 0; k < n; ++k) {
        std::size_t pivot = k;
        for (std::size_t i = k + 1; i < n; ++i)
            if (std::fabs(a[i * n + k]) > std::fabs(a[pivot * n + k])) pivot = i;
        if (!(std::fabs(a[pivot * n + k]) > tolerance))
            return std::unexpected(Error{ErrorCode::singular_system, "Linear system is singular"});
        if (pivot != k) {
            for (std::size_t j = 0; j < n; ++j) std::swap(a[k * n + j], a[pivot * n + j]);
            std::swap(b[k], b[pivot]);
        }
        for (std::size_t i = k + 1; i < n; ++i) {
            const double f = a[i * n + k] / a[k * n + k];
            for (std::size_t j = k; j < n; ++j) a[i * n + j] -= f * a[k * n + j];
            b[i] -= f * b[k];
        }
    }
    std::vector<double> x(n);
    for (std::size_t i = n; i-- > 0;) {
        double sum = b[i];
        for (std::size_t j = i + 1; j < n; ++j) sum -= a[i * n + j] * x[j];
        x[i] = sum / a[i * n + i];
    }
    return x;
}

/**
 * @brief Solves min ||A x - b||_2 for an m x p matrix (m >= p) by Householder QR.
 *
 * A is row-major and is taken by value. A diagonal entry of R that is at most
 * m * epsilon times the largest one reports singular_system.
 */
inline Result<std::vector<double>> solve_least_squares(std::vector<double> a, std::vector<double> b,
                                                       std::size_t m, std::size_t p) {
    std::vector<double> diagonal(p);
    std::vector<double> v(m);
    for (std::size_t j = 0; j < p; ++j) {
        double norm_sq = 0.0;
        for (std::size_t i = j; i < m; ++i) norm_sq += a[i * p + j] * a[i * p + j];
        const double norm = std::sqrt(norm_sq);
        if (!std::isfinite(norm))
            return std::unexpected(Error{ErrorCode::numerical_instability, "Design matrix is not finite"});
        if (norm == 0.0)
            return std::unexpected(Error{ErrorCode::singular_system, "Least-squares basis is rank-deficient"});

        // Householder vector: v_j = a_jj - alpha, v_i = a_ij for i > j.
        const double alpha = a[j * p + j] >= 0.0 ? -norm : norm;
        std::fill(v.begin(), v.end(), 0.0);
        v[j] = a[j * p + j] - alpha;
        for (std::size_t i = j + 1; i < m; ++i) v[i] = a[i * p + j];
        double vnorm_sq = 0.0;
        for (std::size_t i = j; i < m; ++i) vnorm_sq += v[i] * v[i];
        diagonal[j] = alpha;
        if (vnorm_sq == 0.0) continue;

        // Apply H = I - 2 v v^T / (v^T v) to the remaining columns and to b.
        for (std::size_t k = j; k < p; ++k) {
            double dot = 0.0;
            for (std::size_t i = j; i < m; ++i) dot += v[i] * a[i * p + k];
            const double f = 2.0 * dot / vnorm_sq;
            for (std::size_t i = j; i < m; ++i) a[i * p + k] -= f * v[i];
        }
        double dot_b = 0.0;
        for (std::size_t i = j; i < m; ++i) dot_b += v[i] * b[i];
        const double fb = 2.0 * dot_b / vnorm_sq;
        for (std::size_t i = j; i < m; ++i) b[i] -= fb * v[i];
    }

    double largest = 0.0;
    for (double d : diagonal) largest = std::max(largest, std::fabs(d));
    const double tolerance = static_cast<double>(m) * std::numeric_limits<double>::epsilon() * largest;
    for (double d : diagonal)
        if (!(std::fabs(d) > tolerance))
            return std::unexpected(Error{ErrorCode::singular_system,
                "Least-squares basis is numerically rank-deficient"});

    // Back substitution on R x = (Q^T b)_{0..p-1}.
    std::vector<double> c(p);
    for (std::size_t j = p; j-- > 0;) {
        double sum = b[j];
        for (std::size_t k = j + 1; k < p; ++k) sum -= a[j * p + k] * c[k];
        c[j] = sum / diagonal[j];
    }
    return c;
}

} // namespace numina::approxima::detail
