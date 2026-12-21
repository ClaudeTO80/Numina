/**
 * @file gauss_kronrod.hpp
 * @brief 7-15 Gauss-Kronrod pair used as the local rule of adaptive quadrature.
 *
 * The 15-point Kronrod rule has degree of exactness 22; the embedded 7-point
 * Gauss rule has degree 13. Their difference is the local error estimate. The
 * abscissae and weights are the QUADPACK values (dqk15).
 */
#ifndef NUMINA_QUADRATURE_GAUSS_KRONROD_HPP
#define NUMINA_QUADRATURE_GAUSS_KRONROD_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace numina::quadrature::detail {

/// Kronrod abscissae on [-1, 1], descending on (0, 1]. Index 7 is the centre.
inline constexpr std::array<double, 8> kronrod_nodes = {
    0.991455371120812639206854697526329,
    0.949107912342758524526189684047851,
    0.864864423359769072789712788640926,
    0.741531185599394439863864773280788,
    0.586087235467691130294144845693013,
    0.405845151377397166906606412076961,
    0.207784955007898467600689403773245,
    0.0,
};

/// Kronrod weights matching @ref kronrod_nodes.
inline constexpr std::array<double, 8> kronrod_weights = {
    0.022935322010529224963732008058970,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510237,
    0.169004726639267902826583426598550,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
};

/// Gauss 7-point weights for the nodes kronrod_nodes[1], [3], [5] and the centre.
inline constexpr std::array<double, 4> gauss7_weights = {
    0.129484966168869693270611432679082,
    0.279705391489276667901467771423780,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
};

/// Result of one Gauss-Kronrod evaluation on a single interval.
struct GaussKronrodEstimate {
    /// Kronrod (degree 22) approximation of the integral.
    double value;
    /// Estimated absolute error, |Kronrod - Gauss|, with a rounding floor.
    double error;
};

/**
 * @brief Applies the 7-15 Gauss-Kronrod pair on [a, b].
 *
 * Makes exactly 15 calls to f. The Gauss nodes are a subset of the Kronrod
 * nodes, so no evaluation is wasted. If the integrand returns a non-finite
 * value the returned fields are non-finite too; the caller checks for that.
 *
 * @tparam F Callable taking a double.
 * @param f Integrand.
 * @param a Lower endpoint.
 * @param b Upper endpoint.
 * @return Kronrod value and error estimate on [a, b].
 */
template <typename F>
[[nodiscard]] GaussKronrodEstimate gauss_kronrod_15(F& f, double a, double b) {
    const double c = 0.5 * (a + b);
    const double h = 0.5 * (b - a);

    const double fc = static_cast<double>(f(c));
    double kron = fc * kronrod_weights[7];
    double gauss = fc * gauss7_weights[3];
    double resabs = std::abs(fc) * kronrod_weights[7];

    for (std::size_t j = 0; j < 7; ++j) {
        const double x = h * kronrod_nodes[j];
        const double f1 = static_cast<double>(f(c - x));
        const double f2 = static_cast<double>(f(c + x));
        const double s = f1 + f2;
        kron += kronrod_weights[j] * s;
        resabs += kronrod_weights[j] * (std::abs(f1) + std::abs(f2));
        if (j % 2 == 1) {
            gauss += gauss7_weights[j / 2] * s;
        }
    }

    const double value = h * kron;
    const double gauss_value = h * gauss;
    resabs *= std::abs(h);
    // Rounding floor: an estimate below 50 * eps * resabs is noise, so it is
    // not allowed to block convergence at tolerances tighter than rounding.
    const double floor = 50.0 * std::numeric_limits<double>::epsilon() * resabs;
    const double error = std::max(std::abs(value - gauss_value), floor);
    return {value, error};
}

} // namespace numina::quadrature::detail

#endif // NUMINA_QUADRATURE_GAUSS_KRONROD_HPP
