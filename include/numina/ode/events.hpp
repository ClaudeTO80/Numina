/**
 * @file events.hpp
 * @brief Dense output and event location for a finished integration.
 *
 * Works on any Solution (explicit, SDIRK or Radau drivers). The output between
 * two accepted points is the cubic Hermite interpolant built from the states
 * and their derivatives at both ends. That interpolant is O(h^4) accurate on
 * each step, so its error is controlled by the step size of the driver.
 *
 * Derivatives at the accepted points come from the driver when it stored them
 * (Solution::dydt: FSAL, Radau and SDIRK drivers do). Otherwise f is called once per
 * point, reported in DenseOutput::evaluations and EventResult::evaluations.
 *
 * Event location: an event is a sign change of g(t, y) between two consecutive
 * accepted points. The root is found by bisection on the interpolant, which
 * needs no evaluation of f. Limits, which matter for correctness:
 *  - two crossings inside one step are not both seen (they cancel in the sign);
 *  - a touch that does not change sign is not an event;
 *  - the event is only as accurate as the interpolant, and a step that skips a
 *    crossing misses it. A tighter tolerance reduces both risks.
 */
#ifndef NUMINA_ODE_EVENTS_HPP
#define NUMINA_ODE_EVENTS_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "numina/error.hpp"
#include "numina/ode/explicit_rk.hpp"

namespace numina::ode {

/**
 * @brief A Solution together with the derivatives at its accepted points.
 */
struct DenseOutput {
    /// The integration this output refers to.
    Solution sol;
    /// Derivatives at the accepted points, flattened like sol.y.
    std::vector<double> dydt;
    /// Calls to f made to compute dydt.
    std::size_t evaluations = 0;
};

/**
 * @brief Builds dense output for sol by evaluating f at each accepted point.
 *
 * @return The DenseOutput, or invalid_interval if sol has no points, or dimension_mismatch
 *         if f returns no derivative of the right size (not checked: f fills dydt).
 */
template <class F>
[[nodiscard]] std::expected<DenseOutput, Error> make_dense_output(Solution sol, F&& f) {
    if (sol.t.empty() || sol.dimension == 0 || sol.y.size() != sol.t.size() * sol.dimension) {
        return std::unexpected(Error::invalid_interval);
    }
    DenseOutput out;
    const std::size_t n = sol.dimension;
    if (sol.dydt.size() == sol.y.size()) {
        // The driver stored the derivatives (last stage at each accepted point): no evaluation.
        out.dydt = sol.dydt;
    } else {
        out.dydt.resize(sol.y.size());
        for (std::size_t k = 0; k < sol.t.size(); ++k) {
            std::span<double> d(out.dydt.data() + k * n, n);
            f(sol.t[k], sol.state(k), d);
            ++out.evaluations;
        }
    }
    out.sol = std::move(sol);
    return out;
}

namespace detail {

/// Index k of the accepted interval [t_k, t_{k+1}] that contains t, in the integration direction.
inline std::size_t locate_interval(const Solution& sol, double t) {
    const double dir = sol.t.back() >= sol.t.front() ? 1.0 : -1.0;
    // First point strictly beyond t in the integration direction.
    const auto it = std::partition_point(sol.t.begin(), sol.t.end(), [&](double tk) {
        return dir * (tk - t) <= 0.0;
    });
    std::size_t idx = static_cast<std::size_t>(it - sol.t.begin());
    if (idx == 0) {
        return 0;
    }
    idx -= 1;
    return std::min(idx, sol.t.size() - 2);
}

/// Cubic Hermite interpolation on [t0, t1] with states y0, y1 and derivatives f0, f1.
inline void hermite(double t0, double t1, std::span<const double> y0, std::span<const double> y1,
                    std::span<const double> f0, std::span<const double> f1, double t,
                    std::span<double> out) {
    const double h = t1 - t0;
    const double s = h == 0.0 ? 0.0 : (t - t0) / h;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    const double h10 = s3 - 2.0 * s2 + s;
    const double h01 = -2.0 * s3 + 3.0 * s2;
    const double h11 = s3 - s2;
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = h00 * y0[i] + h10 * h * f0[i] + h01 * y1[i] + h11 * h * f1[i];
    }
}

}  // namespace detail

/**
 * @brief Evaluates the solution at time t, between the first and last accepted points.
 *
 * @param out Receives the state, size sol.dimension.
 * @return invalid_interval if t lies outside [t0, tf], or out has the wrong size
 *         (dimension_mismatch).
 */
[[nodiscard]] inline std::expected<void, Error> interpolate(const DenseOutput& d, double t,
                                                            std::span<double> out) {
    const Solution& sol = d.sol;
    if (out.size() != sol.dimension) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (sol.t.size() == 1) {
        if (t != sol.t.front()) {
            return std::unexpected(Error::invalid_interval);
        }
        std::copy(sol.state(0).begin(), sol.state(0).end(), out.begin());
        return {};
    }
    const double lo = std::min(sol.t.front(), sol.t.back());
    const double hi = std::max(sol.t.front(), sol.t.back());
    // Tolerance on the endpoints: rounding can put t a few ulps outside.
    const double slack = 16.0 * std::numeric_limits<double>::epsilon() * std::max(std::abs(lo), std::abs(hi));
    if (t < lo - slack || t > hi + slack) {
        return std::unexpected(Error::invalid_interval);
    }
    const std::size_t k = detail::locate_interval(sol, t);
    const std::size_t n = sol.dimension;
    detail::hermite(sol.t[k], sol.t[k + 1], sol.state(k), sol.state(k + 1),
                    std::span<const double>(d.dydt.data() + k * n, n),
                    std::span<const double>(d.dydt.data() + (k + 1) * n, n), t, out);
    return {};
}

/// One event: the time and state where g changes sign.
struct Event {
    /// Time of the crossing, located by bisection on the interpolant.
    double t = 0.0;
    /// State at the crossing.
    std::vector<double> y;
    /// +1 when g rises through zero, -1 when it falls.
    int direction = 0;
};

/// Result of find_events().
struct EventResult {
    /// Crossings in the order of integration.
    std::vector<Event> events;
    /// Calls to f made to build the dense output.
    std::size_t evaluations = 0;
};

/**
 * @brief Finds the sign changes of g(t, y) along a finished integration.
 *
 * @param sol The integration, taken by value (its derivatives are computed here).
 * @param f Right-hand side, void(double, span<const double>, span<double>).
 * @param g Event function, double(double, span<const double>). Cheap: it is called
 *          at the accepted points and during bisection, but f is not.
 * @return The events, or invalid_interval if sol is empty, or the errors of
 *         make_dense_output.
 */
template <class F, class G>
[[nodiscard]] std::expected<EventResult, Error> find_events(Solution sol, F&& f, G&& g) {
    auto dense = make_dense_output(std::move(sol), std::forward<F>(f));
    if (!dense) {
        return std::unexpected(dense.error());
    }
    const DenseOutput& d = *dense;
    const Solution& s = d.sol;
    const std::size_t n = s.dimension;

    EventResult result;
    result.evaluations = d.evaluations;

    // Event value at each accepted point.
    std::vector<double> gv(s.t.size());
    for (std::size_t k = 0; k < s.t.size(); ++k) {
        gv[k] = g(s.t[k], s.state(k));
    }

    std::vector<double> yb(n);
    for (std::size_t k = 0; k + 1 < s.t.size(); ++k) {
        const double ga0 = gv[k];
        const double ga1 = gv[k + 1];
        // A crossing is a change of sign with the zero counted once: from below
        // zero to zero-or-above (rising), or from above zero to zero-or-below (falling).
        const bool rising = ga0 < 0.0 && ga1 >= 0.0;
        const bool falling = ga0 > 0.0 && ga1 <= 0.0;
        if (!rising && !falling) {
            continue;
        }
        // Bisection on [a, b] where g changes sign, evaluated on the interpolant.
        double a = s.t[k];
        double b = s.t[k + 1];
        double sa = ga0;
        auto g_at = [&](double tt, std::span<double> ybuf) {
            detail::hermite(s.t[k], s.t[k + 1], s.state(k), s.state(k + 1),
                            std::span<const double>(d.dydt.data() + k * n, n),
                            std::span<const double>(d.dydt.data() + (k + 1) * n, n), tt, ybuf);
            return g(tt, std::span<const double>(ybuf));
        };
        double tm = b;
        for (int it = 0; it < 200; ++it) {
            tm = 0.5 * (a + b);
            if (tm <= a || tm >= b) {
                break;  // interval no longer representable
            }
            const double gm = g_at(tm, yb);
            if (gm == 0.0) {
                a = b = tm;
                break;
            }
            if ((gm < 0.0) == (sa < 0.0)) {
                a = tm;
                sa = gm;
            } else {
                b = tm;
            }
        }
        const double root = 0.5 * (a + b);
        Event ev;
        ev.t = root;
        ev.y.resize(n);
        detail::hermite(s.t[k], s.t[k + 1], s.state(k), s.state(k + 1),
                        std::span<const double>(d.dydt.data() + k * n, n),
                        std::span<const double>(d.dydt.data() + (k + 1) * n, n), root, ev.y);
        ev.direction = rising ? 1 : -1;
        result.events.push_back(std::move(ev));
    }
    return result;
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_EVENTS_HPP
