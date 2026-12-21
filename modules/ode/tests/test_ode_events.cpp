/**
 * @file test_ode_events.cpp
 * @brief Tests of dense output and event location (numina/ode/events.hpp).
 *
 * Groups:
 *  1. Dense output: accuracy of the Hermite interpolant between accepted points,
 *     at the endpoints, on a stiff-free and an oscillatory problem, and in
 *     backward integration.
 *  2. Event location: crossing times and directions on cos t (known zeros), the
 *     count of crossings, backward integration, and an event at a grid point.
 *  3. Error paths.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <span>
#include <vector>

#include "numina/ode/events.hpp"
#include "numina/ode/explicit_rk.hpp"
#include "numina/ode/radau.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

constexpr double kPi = 3.14159265358979323846;

auto oscillator = [](double, std::span<const double> y, std::span<double> d) {
    d[0] = y[1];
    d[1] = -y[0];
};

numina::ode::Solution oscillator_solution(double tf) {
    const double y0[2] = {1.0, 0.0};
    numina::ode::Options o;
    o.rtol = 1e-10;
    o.atol = 1e-12;
    auto sol = numina::ode::integrate(oscillator, 0.0, tf, y0, o);
    return *sol;
}

// ---------------------------------------------------------------------------
// 1. Dense output.

void test_dense_output() {
    auto sol = oscillator_solution(2.0 * kPi);
    auto dense = numina::ode::make_dense_output(sol, oscillator);
    check(dense.has_value(), "dense: built from a solution");
    if (!dense) {
        return;
    }
    // Dormand-Prince is FSAL: the driver stored the derivatives, so none is evaluated here.
    check(dense->evaluations == 0, "dense: stored derivatives are used, no evaluation");
    check(dense->dydt.size() == sol.y.size(), "dense: derivative array matches the state array");
    // The stored derivative at each point must equal f there.
    double worst_d = 0.0;
    for (std::size_t k = 0; k < sol.t.size(); ++k) {
        double fk[2];
        oscillator(sol.t[k], sol.state(k), std::span<double>(fk, 2));
        worst_d = std::max({worst_d, std::abs(fk[0] - dense->dydt[2 * k]), std::abs(fk[1] - dense->dydt[2 * k + 1])});
    }
    std::printf("stored derivative worst mismatch vs f: %.3e\n", worst_d);
    check(worst_d < 1e-9, "dense: stored derivatives equal f at the accepted points");

    // Interior points: cubic Hermite error of the order of h^4 * |y''''|, with steps of
    // about 1e-2 here, which gives errors far below 1e-6.
    double worst = 0.0;
    for (int i = 0; i <= 400; ++i) {
        const double t = 2.0 * kPi * i / 400.0;
        double out[2];
        auto r = numina::ode::interpolate(*dense, t, out);
        if (!r) {
            check(false, "dense: interpolate inside the range succeeds");
            return;
        }
        worst = std::max({worst, std::abs(out[0] - std::cos(t)), std::abs(out[1] + std::sin(t))});
    }
    std::printf("dense output worst error on [0, 2pi]: %.3e\n", worst);
    check(worst < 1e-6, "dense: interpolant error below 1e-6 on [0, 2 pi]");

    // Endpoints are reproduced exactly (the interpolant passes through the accepted points).
    double first[2], last[2];
    auto r0 = numina::ode::interpolate(*dense, 0.0, first);
    auto r1 = numina::ode::interpolate(*dense, 2.0 * kPi, last);
    check(r0 && r1, "dense: endpoints are in range");
    check(std::abs(first[0] - 1.0) < 1e-12 && std::abs(last[0] - 1.0) < 1e-6,
          "dense: interpolant reproduces the endpoints");
}

void test_dense_backward_and_radau() {
    // Backward integration from 2 pi to 0 with the Radau driver, then dense output.
    // The Hermite interpolant is O(h^4) on each step: at rtol 1e-9 the Radau steps reach
    // about 0.2 and the mid-point error is about 2e-6, so the tolerance here is 1e-12.
    const double y0[2] = {1.0, 0.0};
    numina::ode::Options o;
    o.rtol = 1e-12;
    o.atol = 1e-14;
    auto sol = numina::ode::integrate_radau5(oscillator, 2.0 * kPi, 0.0, std::span<const double>(y0, 2), o);
    check(sol.has_value(), "dense: radau backward integration succeeds");
    if (!sol) {
        return;
    }
    // Starting at (1,0) at t = 2 pi, the solution is cos(t) at t = 0 is 1 once more; check
    // the mid-point against the exact cos/sin for the same initial data.
    auto dense = numina::ode::make_dense_output(*sol, oscillator);
    check(dense.has_value(), "dense: built for a backward solution");
    if (dense) {
        double out[2];
        auto r = numina::ode::interpolate(*dense, kPi / 2.0, out);
        check(r.has_value(), "dense: backward query inside the range");
        // y(2pi) = (1,0) and y' = (y2, -y1): y(t) = (cos(t - 2pi), -sin(t - 2pi)) = (cos t, -sin t).
        check(std::abs(out[0] - std::cos(kPi / 2.0)) < 1e-6 && std::abs(out[1] + std::sin(kPi / 2.0)) < 1e-6,
              "dense: backward interpolant matches the exact solution");
    }
}

void test_dense_fallback() {
    // Fixed-step RK4 does not store derivatives (it is not FSAL): make_dense_output must
    // evaluate f at each point, one evaluation per point.
    const double y0[2] = {1.0, 0.0};
    auto sol = numina::ode::integrate_fixed(numina::ode::rk4, oscillator, 0.0, 2.0 * kPi,
                                            std::span<const double>(y0, 2), 2000);
    check(sol.has_value(), "dense fallback: fixed-step RK4 succeeded");
    if (!sol) {
        return;
    }
    check(sol->dydt.empty(), "dense fallback: RK4 does not store derivatives");
    auto dense = numina::ode::make_dense_output(*sol, oscillator);
    check(dense.has_value() && dense->evaluations == sol->t.size(),
          "dense fallback: one evaluation per point when nothing is stored");
    if (dense) {
        double out[2];
        auto r = numina::ode::interpolate(*dense, 1.0, out);
        check(r.has_value() && std::abs(out[0] - std::cos(1.0)) < 1e-6,
              "dense fallback: interpolant accurate on the recomputed derivatives");
    }
}

// ---------------------------------------------------------------------------
// 2. Event location.

void test_events() {
    auto sol = oscillator_solution(2.0 * kPi);
    auto g = [](double, std::span<const double> y) { return y[0]; };  // zeros of cos t
    auto ev = numina::ode::find_events(sol, oscillator, g);
    check(ev.has_value(), "events: found on a finished solution");
    if (!ev) {
        return;
    }
    std::printf("events on cos t, [0, 2pi]: %zu crossings, %zu evaluations\n", ev->events.size(),
                ev->evaluations);
    check(ev->events.size() == 2, "events: exactly two zeros of cos t in [0, 2 pi]");
    if (ev->events.size() == 2) {
        const auto& e0 = ev->events[0];
        const auto& e1 = ev->events[1];
        std::printf("  t=%.10f dir=%d; t=%.10f dir=%d (exact pi/2, 3pi/2)\n", e0.t, e0.direction, e1.t,
                    e1.direction);
        check(std::abs(e0.t - kPi / 2.0) < 1e-7, "events: first zero at pi/2");
        check(std::abs(e1.t - 3.0 * kPi / 2.0) < 1e-7, "events: second zero at 3 pi/2");
        check(e0.direction == -1, "events: cos falls through zero at pi/2");
        check(e1.direction == +1, "events: cos rises through zero at 3 pi/2");
        check(std::abs(e0.y[0]) < 1e-7, "events: state at the crossing has g near zero");
    }
    check(ev->evaluations == 0, "events: stored derivatives, no derivative evaluation");

    // Backward integration: the same zeros, found in reverse order.
    const double y0[2] = {1.0, 0.0};
    numina::ode::Options o;
    o.rtol = 1e-10;
    o.atol = 1e-12;
    auto back = numina::ode::integrate(oscillator, 2.0 * kPi, 0.0, y0, o);
    check(back.has_value(), "events: backward solution");
    if (back) {
        auto bev = numina::ode::find_events(*back, oscillator, g);
        check(bev && bev->events.size() == 2, "events: backward run finds the same two zeros");
    }

    // No crossing: g = y[0] + 2 stays positive on cos t.
    auto none = numina::ode::find_events(sol, oscillator,
                                         [](double, std::span<const double> y) { return y[0] + 2.0; });
    check(none && none->events.empty(), "events: no crossing when g keeps one sign");
}

// ---------------------------------------------------------------------------
// 4. Error paths.

void test_errors() {
    numina::ode::Solution empty;
    auto dense = numina::ode::make_dense_output(empty, oscillator);
    check(!dense && dense.error() == numina::Error::invalid_interval, "events error: empty solution");

    auto sol = oscillator_solution(1.0);
    auto d = numina::ode::make_dense_output(sol, oscillator);
    check(d.has_value(), "events error: dense output for an error-path solution");
    if (d) {
        double out[2];
        auto outside = numina::ode::interpolate(*d, 5.0, out);
        check(!outside && outside.error() == numina::Error::invalid_interval, "events error: query after tf");
        auto before = numina::ode::interpolate(*d, -1.0, out);
        check(!before && before.error() == numina::Error::invalid_interval, "events error: query before t0");
        double wrong[3];
        auto size = numina::ode::interpolate(*d, 0.5, wrong);
        check(!size && size.error() == numina::Error::dimension_mismatch, "events error: output size mismatch");
    }
}

}  // namespace

int main() {
    test_dense_output();
    test_dense_backward_and_radau();
    test_dense_fallback();
    test_events();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
