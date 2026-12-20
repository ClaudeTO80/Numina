/**
 * @file tableau.hpp
 * @brief Butcher tableaux of the explicit Runge-Kutta methods used by Numina.
 *
 * A tableau describes an s-stage explicit Runge-Kutta method by its nodes c,
 * its stage coefficients a (strictly lower triangular) and its weights b.
 * Adaptive methods also carry an embedded weight vector b_hat of a lower
 * order; the difference between b and b_hat gives a local error estimate
 * without extra function evaluations.
 *
 * The coefficients are exact rationals written as double literals. The unit
 * tests check the order conditions on them, so a transcription error shows up
 * as a failed condition rather than as a silently wrong solver.
 */
#ifndef NUMINA_ODE_TABLEAU_HPP
#define NUMINA_ODE_TABLEAU_HPP

#include <array>
#include <cstddef>

namespace numina::ode {

/**
 * @brief Butcher tableau of an s-stage explicit Runge-Kutta method.
 * @tparam S Number of stages.
 */
template <std::size_t S>
struct Tableau {
    /// Number of stages (function evaluations per step).
    static constexpr std::size_t stages = S;
    /// Order of the propagated solution b.
    int order;
    /// Order of the embedded solution b_hat, or 0 when there is no embedded pair.
    int embedded_order;
    /// Nodes: stage s is evaluated at t + c[s] * h.
    std::array<double, S> c;
    /// Stage coefficients: a[s][j] for j < s; the rest is zero.
    std::array<std::array<double, S>, S> a;
    /// Weights of the propagated solution.
    std::array<double, S> b;
    /// Weights of the embedded solution (all zero when embedded_order == 0).
    std::array<double, S> b_hat;
};

/**
 * @brief Classical fourth-order Runge-Kutta method. Fixed step, no error estimate.
 */
inline constexpr Tableau<4> rk4{
    .order = 4,
    .embedded_order = 0,
    .c = {0.0, 0.5, 0.5, 1.0},
    .a = {{
        {0.0, 0.0, 0.0, 0.0},
        {0.5, 0.0, 0.0, 0.0},
        {0.0, 0.5, 0.0, 0.0},
        {0.0, 0.0, 1.0, 0.0},
    }},
    .b = {1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0},
    .b_hat = {0.0, 0.0, 0.0, 0.0},
};

/**
 * @brief Dormand-Prince 5(4) pair. Propagates the fifth-order solution and
 *        estimates the local error with the embedded fourth-order one.
 *
 * Seven stages per step. The method is FSAL (first same as last), so an
 * implementation could reuse the last stage as the next first stage; the
 * current driver does not use that, and pays one extra evaluation per step.
 */
inline constexpr Tableau<7> dormand_prince_5_4{
    .order = 5,
    .embedded_order = 4,
    .c = {0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0},
    .a = {{
        {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0},
        {44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0, 0.0},
        {19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0, 0.0, 0.0, 0.0},
        {9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0, 0.0, 0.0},
        {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
    }},
    .b = {35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0, 0.0},
    .b_hat = {5179.0 / 57600.0, 0.0, 7571.0 / 16695.0, 393.0 / 640.0,
              -92097.0 / 339200.0, 187.0 / 2100.0, 1.0 / 40.0},
};

/// gamma = 1 - sqrt(2)/2 for the two-stage SDIRK below.
inline constexpr double kAlexanderGamma = 1.0 - 0.70710678118654752440084436210485;

/**
 * @brief Two-stage SDIRK of order 2 (Alexander), L-stable and stiffly accurate.
 *
 * Diagonally implicit: every stage has the same diagonal entry gamma, so one
 * Newton matrix I - h*gamma*J serves all stages. Stiffly accurate means b equals
 * the last row of a, so the step solution is the last stage value. The embedded
 * weights b_hat = (1, 0) give a first-order estimate; the local error is
 * h * (b - b_hat) . k = h * gamma * (k_2 - k_1).
 *
 * The order-2 and L-stability claims are checked in the unit tests (order
 * conditions and the stability function at z -> -infinity), not assumed here.
 */
inline constexpr Tableau<2> alexander_sdirk2{
    .order = 2,
    .embedded_order = 1,
    .c = {kAlexanderGamma, 1.0},
    .a = {{
        {kAlexanderGamma, 0.0},
        {1.0 - kAlexanderGamma, kAlexanderGamma},
    }},
    .b = {1.0 - kAlexanderGamma, kAlexanderGamma},
    .b_hat = {1.0, 0.0},
};

}  // namespace numina::ode

#endif  // NUMINA_ODE_TABLEAU_HPP
