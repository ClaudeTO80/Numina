/**
 * @file gauss_legendre.hpp
 * @brief Fixed-order Gauss-Legendre quadrature.
 *
 * An N-point rule integrates polynomials of degree up to 2N-1 exactly. Nodes
 * and weights are computed once per order by Newton iteration on the Legendre
 * polynomial P_N, then cached in a function-local static.
 */
#ifndef NUMINA_QUADRATURE_GAUSS_LEGENDRE_HPP
#define NUMINA_QUADRATURE_GAUSS_LEGENDRE_HPP

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <type_traits>

namespace numina::quadrature {

/**
 * @brief Nodes and weights of the N-point Gauss-Legendre rule on [-1, 1].
 * @tparam N Number of points, at least 1.
 */
template <std::size_t N>
    requires(N >= 1)
struct GaussLegendreRule {
    /// Nodes in ascending order, all strictly inside (-1, 1).
    std::array<double, N> nodes{};
    /// Weights matching @ref nodes; they sum to 2.
    std::array<double, N> weights{};

    /**
     * @brief Returns the rule for order N, computing it on first use.
     * @return Reference to a rule with static storage duration.
     */
    [[nodiscard]] static const GaussLegendreRule& get() {
        static const GaussLegendreRule rule = make();
        return rule;
    }

private:
    /// @brief Builds the Gauss-Legendre rule of the order fixed by the class, with its nodes and weights.
    [[nodiscard]] static GaussLegendreRule make() {
        GaussLegendreRule r;
        const std::size_t half = (N + 1) / 2;
        const double n = static_cast<double>(N);
        for (std::size_t i = 0; i < half; ++i) {
            // Standard asymptotic initial guess for the i-th largest root.
            double x = std::cos(std::numbers::pi * (static_cast<double>(i) + 0.75) / (n + 0.5));
            double dp = 0.0;
            for (int iter = 0; iter < 100; ++iter) {
                // Three-term recurrence: p1 = P_k, p0 = P_{k-1} at the end of the loop.
                double p0 = 1.0;
                double p1 = x;
                for (std::size_t k = 2; k <= N; ++k) {
                    const double kd = static_cast<double>(k);
                    const double pk = ((2.0 * kd - 1.0) * x * p1 - (kd - 1.0) * p0) / kd;
                    p0 = p1;
                    p1 = pk;
                }
                const double pn = (N == 1) ? x : p1;
                const double pn_1 = (N == 1) ? 1.0 : p0;
                dp = n * (x * pn - pn_1) / (x * x - 1.0);
                const double dx = pn / dp;
                x -= dx;
                if (std::abs(dx) <= 1e-16) {
                    break;
                }
            }
            const double w = 2.0 / ((1.0 - x * x) * dp * dp);
            const std::size_t lo = i;
            const std::size_t hi = N - 1 - i;
            if (lo == hi) {
                r.nodes[lo] = 0.0;
                r.weights[lo] = w;
            } else {
                r.nodes[lo] = -x;
                r.nodes[hi] = x;
                r.weights[lo] = w;
                r.weights[hi] = w;
            }
        }
        return r;
    }
};

/**
 * @brief Integrates f over [a, b] with the N-point Gauss-Legendre rule.
 *
 * Exact for polynomials of degree up to 2N-1. The function does not check that
 * the integrand is finite: a non-finite value propagates to the result.
 *
 * @tparam N Number of points.
 * @tparam F Callable taking a double and returning a double-convertible value.
 * @param f Integrand, called N times.
 * @param a Lower endpoint.
 * @param b Upper endpoint.
 * @return Approximation of the integral of f over [a, b].
 */
template <std::size_t N, typename F>
    requires std::convertible_to<std::invoke_result_t<F&, double>, double>
[[nodiscard]] double gauss_legendre(F&& f, double a, double b) {
    const auto& rule = GaussLegendreRule<N>::get();
    const double c = 0.5 * (a + b);
    const double h = 0.5 * (b - a);
    double sum = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        sum += rule.weights[i] * static_cast<double>(f(c + h * rule.nodes[i]));
    }
    return h * sum;
}

} // namespace numina::quadrature

#endif // NUMINA_QUADRATURE_GAUSS_LEGENDRE_HPP
