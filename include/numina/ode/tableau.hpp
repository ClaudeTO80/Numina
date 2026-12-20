/**
 * @file tableau.hpp
 * @brief Butcher tableaux of the Runge-Kutta methods used by Numina: explicit
 *        (euler, midpoint, heun, kutta3, rk4, Dormand-Prince 5(4)) and
 *        diagonally implicit (Alexander SDIRK 2, SDIRK 3(2)).
 *
 * The fully implicit Radau IIA method is not a Tableau of this form: its
 * coefficients are in radau.hpp (RadauIIA5), because its stage system is coupled.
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
    /// True when the last stage equals f at the next step's start (first same as last).
    bool fsal = false;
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
 * Seven stages per step. The method is FSAL (first same as last): the last
 * stage is f at the accepted point and is reused as the next step's first stage.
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
    .fsal = true,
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

/// Diagonal entry gamma of sdirk_3_2: the real root of 6g^3 - 18g^2 + 9g - 1 = 0 in (0, 1).
inline constexpr double kSdirk32Gamma = 0.43586652150845906;

/**
 * @brief Three-stage stiffly accurate SDIRK pair, order 3 with an embedded order-2 solution.
 *
 * Diagonally implicit: every stage has the diagonal entry gamma, so one Newton
 * matrix I - h*gamma*J serves all stages. Stiffly accurate: b equals the last row
 * of a and c_3 = 1, so the step solution is the last stage value. The method is
 * A-stable, hence L-stable because it is stiffly accurate.
 *
 * The coefficients solve the order conditions of order 3 for the stiffly accurate
 * family. gamma is the root of the cubic above that gives an A-stable method; the
 * cubic has two roots in (0, 1), and the one used here is 0.43586652... . The embedded weights b_hat are
 * the order-2 solution with b_hat_3 = 0 (the two order-2 conditions then determine
 * b_hat_1 and b_hat_2 uniquely). The local error is h * (b - b_hat) . k, with
 * estimate order 2 used by the step controller.
 *
 * The order conditions and A-stability are checked in the unit tests from the
 * coefficients, not assumed here.
 */
inline constexpr Tableau<3> sdirk_3_2{
    .order = 3,
    .embedded_order = 2,
    .c = {kSdirk32Gamma, 0.7179332607542297, 1.0},
    .a = {{
        {kSdirk32Gamma, 0.0, 0.0},
        {0.28206673924577064, kSdirk32Gamma, 0.0},
        {1.2084966491760099, -0.6443631706844689, kSdirk32Gamma},
    }},
    .b = {1.2084966491760099, -0.6443631706844689, kSdirk32Gamma},
    .b_hat = {0.7726301276675513, 0.22736987233244865, 0.0},
};

/**
 * @brief Explicit Euler method. Order 1, fixed step.
 */
inline constexpr Tableau<1> euler{
    .order = 1,
    .embedded_order = 0,
    .c = {0.0},
    .a = {{{0.0}}},
    .b = {1.0},
    .b_hat = {0.0},
};

/**
 * @brief Explicit midpoint method. Order 2, fixed step.
 */
inline constexpr Tableau<2> midpoint{
    .order = 2,
    .embedded_order = 0,
    .c = {0.0, 0.5},
    .a = {{
        {0.0, 0.0},
        {0.5, 0.0},
    }},
    .b = {0.0, 1.0},
    .b_hat = {0.0, 0.0},
};

/**
 * @brief Heun's method (explicit trapezoidal rule). Order 2, fixed step.
 */
inline constexpr Tableau<2> heun{
    .order = 2,
    .embedded_order = 0,
    .c = {0.0, 1.0},
    .a = {{
        {0.0, 0.0},
        {1.0, 0.0},
    }},
    .b = {0.5, 0.5},
    .b_hat = {0.0, 0.0},
};

/**
 * @brief Kutta's third-order method. Order 3, fixed step.
 */
inline constexpr Tableau<3> kutta3{
    .order = 3,
    .embedded_order = 0,
    .c = {0.0, 0.5, 1.0},
    .a = {{
        {0.0, 0.0, 0.0},
        {0.5, 0.0, 0.0},
        {-1.0, 2.0, 0.0},
    }},
    .b = {1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0},
    .b_hat = {0.0, 0.0, 0.0},
};

/**
 * @brief Heun-Euler pair, order 2 with an embedded order-1 solution (explicit Euler).
 *
 * Two stages. The error estimate is of order 1, the lowest of the pairs here,
 * so it is the cheapest adaptive method and the least efficient at tight tolerances.
 */
inline constexpr Tableau<2> heun_euler_2_1{
    .order = 2,
    .embedded_order = 1,
    .c = {0.0, 1.0},
    .a = {{
        {0.0, 0.0},
        {1.0, 0.0},
    }},
    .b = {0.5, 0.5},
    .b_hat = {1.0, 0.0},
};

/**
 * @brief Bogacki-Shampine 3(2) pair. Order 3 with an embedded order-2 solution.
 *
 * Four stages, FSAL (the last stage equals the first stage of the next step, and
 * b equals the last row of a).
 */
inline constexpr Tableau<4> bogacki_shampine_3_2{
    .order = 3,
    .embedded_order = 2,
    .c = {0.0, 0.5, 0.75, 1.0},
    .a = {{
        {0.0, 0.0, 0.0, 0.0},
        {0.5, 0.0, 0.0, 0.0},
        {0.0, 0.75, 0.0, 0.0},
        {2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0},
    }},
    .b = {2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0},
    .b_hat = {7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0, 1.0 / 8.0},
    .fsal = true,
};

}  // namespace numina::ode

#endif  // NUMINA_ODE_TABLEAU_HPP
