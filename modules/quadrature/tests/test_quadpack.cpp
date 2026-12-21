/**
 * @file test_quadpack.cpp
 * @brief Tests for the QUADPACK backend and the public dispatch. Built only with NUMINA_QUADPACK.
 *
 * Layers:
 *  1. dispatch: the public API selects QUADPACK, and Result::backend says so;
 *  2. accuracy against closed forms, including the cases the native driver misses;
 *  3. callback semantics: nesting, exceptions, threads, non-finite values;
 *  4. input validation and error mapping.
 * The native driver is run on the same cases for comparison only: its misses are
 * printed as known limitations and do not count as failures.
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <numbers>
#include <stdexcept>
#include <thread>
#include <vector>

#include "numina/quadrature.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_failures;                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #cond);                                                 \
        }                                                                        \
    } while (0)

namespace nq = numina::quadrature;

/// |value - exact| <= tol_rel * |exact|: the requested relative tolerance is met.
bool meets(double value, double exact, double tol_rel) {
    return std::abs(value - exact) <= tol_rel * std::abs(exact);
}

// ---------------------------------------------------------------------------
// Layer 1: dispatch.
// ---------------------------------------------------------------------------

void test_dispatch_selects_quadpack() {
    CHECK(nq::default_backend == nq::Backend::quadpack);
    auto r = nq::integrate([](double x) { return std::exp(x); }, 0.0, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->backend == nq::Backend::quadpack);
        CHECK(meets(r->value, std::exp(1.0) - 1.0, 1e-12));
    }
}

void test_native_namespace_still_native() {
    auto r = nq::native::integrate([](double x) { return std::exp(x); }, 0.0, 1.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->backend == nq::Backend::native);
    }
}

// ---------------------------------------------------------------------------
// Layer 2: accuracy. QUADPACK must meet every requested tolerance here.
// ---------------------------------------------------------------------------

void check_quadpack(const char* name, const std::expected<nq::Result, numina::Error>& r,
                    double exact, double tol_rel) {
    if (!r) {
        std::fprintf(stderr, "  %s: unexpected error %s\n", name,
                     std::string(numina::to_string(r.error())).c_str());
        ++g_checks;
        ++g_failures;
        return;
    }
    const double err = std::abs(r->value - exact);
    std::printf("  qp %-16s tol=%.0e evals=%5zu subs=%4zu |err|=%.2e\n", name, tol_rel,
                r->evaluations, r->subintervals, err);
    CHECK(meets(r->value, exact, tol_rel));
}

void report_native(const char* name, const std::expected<nq::Result, numina::Error>& r,
                   double exact, double tol_rel) {
    if (!r) {
        std::printf("  native %-12s tol=%.0e -> %s (refused)\n", name, tol_rel,
                    std::string(numina::to_string(r.error())).c_str());
        return;
    }
    const double err = std::abs(r->value - exact);
    const bool ok = meets(r->value, exact, tol_rel);
    std::printf("  native %-12s tol=%.0e evals=%5zu |err|=%.2e %s\n", name, tol_rel,
                r->evaluations, err, ok ? "" : "[KNOWN LIMITATION: misses tolerance]");
}

void test_accuracy_finite() {
    for (double tol : {1e-6, 1e-10}) {
        nq::Options o;
        o.abs_tol = 0.0;
        o.rel_tol = tol;
        o.max_subdivisions = 2000;

        check_quadpack("exp", nq::integrate([](double x) { return std::exp(x); }, 0, 1, o),
                       std::exp(1.0) - 1.0, tol);
        check_quadpack("pi4", nq::integrate([](double x) { return 4.0 / (1 + x * x); }, 0, 1, o),
                       std::numbers::pi, tol);
        check_quadpack("sin20", nq::integrate([](double x) { return std::sin(20 * x); }, 0, 1, o),
                       (1.0 - std::cos(20.0)) / 20.0, tol);
        check_quadpack("invsqrt", nq::integrate([](double x) { return 1 / std::sqrt(x); }, 0, 1, o),
                       2.0, tol);
        check_quadpack("log", nq::integrate([](double x) { return std::log(x); }, 0, 1, o), -1.0,
                       tol);
        check_quadpack("pow -0.9", nq::integrate([](double x) { return std::pow(x, -0.9); }, 0, 1, o),
                       10.0, tol);
        check_quadpack("1/sqrt(x(1-x))",
                       nq::integrate([](double x) { return 1 / std::sqrt(x * (1 - x)); }, 0, 1, o),
                       std::numbers::pi, tol);
        check_quadpack("gauss [-5,5]",
                       nq::integrate([](double x) { return std::exp(-x * x); }, -5, 5, o),
                       std::sqrt(std::numbers::pi) * std::erf(5.0), tol);

        // Same cases on the native driver, for comparison only.
        report_native("pow -0.9", nq::native::integrate([](double x) { return std::pow(x, -0.9); }, 0, 1, o),
                      10.0, tol);
        report_native("invsqrt", nq::native::integrate([](double x) { return 1 / std::sqrt(x); }, 0, 1, o),
                      2.0, tol);
    }
}

void test_accuracy_infinite() {
    for (double tol : {1e-6, 1e-10}) {
        nq::Options o;
        o.abs_tol = 0.0;
        o.rel_tol = tol;
        o.max_subdivisions = 2000;

        check_quadpack("exp(-x) [0,inf)",
                       nq::integrate_to_infinity([](double x) { return std::exp(-x); }, 0.0, o),
                       1.0, tol);
        check_quadpack("1/(1+x^2) [0,inf)",
                       nq::integrate_to_infinity([](double x) { return 1 / (1 + x * x); }, 0.0, o),
                       std::numbers::pi / 2, tol);
        check_quadpack("x^-1.5 [1,inf)",
                       nq::integrate_to_infinity([](double x) { return std::pow(x, -1.5); }, 1.0, o),
                       2.0, tol);
        check_quadpack("exp(x) (-inf,0]",
                       nq::integrate_from_infinity([](double x) { return std::exp(x); }, 0.0, o),
                       1.0, tol);
        check_quadpack("exp(-x^2) R",
                       nq::integrate_whole_line([](double x) { return std::exp(-x * x); }, o),
                       std::sqrt(std::numbers::pi), tol);
        check_quadpack("1/(1+x^2) R",
                       nq::integrate_whole_line([](double x) { return 1 / (1 + x * x); }, o),
                       std::numbers::pi, tol);

        report_native("x^-1.5 [1,inf)",
                      nq::native::integrate_to_infinity([](double x) { return std::pow(x, -1.5); }, 1.0, o),
                      2.0, tol);
    }
}

void test_reversed_and_empty() {
    // Integral of sqrt(x) over [1, 0] = -2/3.
    auto r = nq::integrate([](double x) { return std::sqrt(x); }, 1.0, 0.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(std::abs(r->value + 2.0 / 3.0) < 1e-12);
    }
    int calls = 0;
    auto z = nq::integrate([&calls](double x) { ++calls; return x; }, 0.5, 0.5);
    CHECK(z.has_value());
    if (z) {
        CHECK(z->value == 0.0);
        CHECK(z->evaluations == 0);
    }
    CHECK(calls == 0);
}

void test_evaluation_count_matches() {
    int calls = 0;
    auto r = nq::integrate([&calls](double x) { ++calls; return std::exp(-x * x); }, -5.0, 5.0);
    CHECK(r.has_value());
    if (r) {
        CHECK(r->evaluations == static_cast<std::size_t>(calls));
    }
}

// ---------------------------------------------------------------------------
// Layer 3: callback semantics.
// ---------------------------------------------------------------------------

void test_nested_integrals() {
    // Ein(1) = integral over [0,1] of (1 - exp(-x))/x = 0.79659959929705313428...
    auto outer = nq::integrate([](double x) {
        auto inner = nq::integrate([x](double t) { return std::exp(-x * t); }, 0.0, 1.0);
        return inner ? inner->value : std::nan("");
    }, 0.0, 1.0);
    CHECK(outer.has_value());
    if (outer) {
        CHECK(std::abs(outer->value - 0.79659959929705313428) < 1e-10);
    }
}

void test_exception_propagates_and_context_recovers() {
    bool caught = false;
    try {
        (void)nq::integrate([](double x) {
            if (x > 0.5) throw std::runtime_error("boom");
            return x;
        }, 0.0, 1.0);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    CHECK(caught);

    // The next integral on the same thread must work: the context was restored.
    auto ok = nq::integrate([](double x) { return x; }, 0.0, 1.0);
    CHECK(ok.has_value());
    if (ok) {
        CHECK(std::abs(ok->value - 0.5) < 1e-12);
    }
}

void test_exception_through_nested_call() {
    bool caught = false;
    try {
        (void)nq::integrate([](double x) {
            auto in = nq::integrate([x](double t) {
                if (x > 0.5 && t > 0.5) throw std::logic_error("inner");
                return t;
            }, 0.0, 1.0);
            return in ? in->value : 0.0;
        }, 0.0, 1.0);
    } catch (const std::logic_error&) {
        caught = true;
    }
    CHECK(caught);
}

void test_threads_are_independent() {
    std::vector<double> vals(8, 0.0);
    std::vector<std::thread> pool;
    for (int i = 0; i < 8; ++i) {
        pool.emplace_back([i, &vals] {
            auto r = nq::integrate([i](double x) { return std::pow(x, i); }, 0.0, 1.0);
            vals[static_cast<std::size_t>(i)] = r ? r->value : std::nan("");
        });
    }
    for (auto& t : pool) t.join();
    for (int i = 0; i < 8; ++i) {
        CHECK(std::abs(vals[static_cast<std::size_t>(i)] - 1.0 / (i + 1)) < 1e-12);
    }
}

void test_non_finite_integrand() {
    auto r = nq::integrate([](double x) { return x > 0.4 && x < 0.6 ? std::nan("") : x; }, 0.0, 1.0);
    CHECK(!r.has_value());
    if (!r) {
        CHECK(r.error() == numina::Error::non_finite_integrand);
    }
}

// ---------------------------------------------------------------------------
// Layer 4: validation and error mapping.
// ---------------------------------------------------------------------------

void test_validation() {
    auto f = [](double x) { return x; };
    CHECK(nq::integrate(f, HUGE_VAL, 1.0).error() == numina::Error::invalid_interval);
    CHECK(nq::integrate_to_infinity(f, std::nan("")).error() == numina::Error::invalid_interval);

    nq::Options bad_tol;
    bad_tol.abs_tol = -1.0;
    CHECK(nq::integrate(f, 0.0, 1.0, bad_tol).error() == numina::Error::invalid_tolerance);

    // QUADPACK refuses relative tolerances below 50*eps when abs_tol == 0.
    nq::Options too_tight;
    too_tight.abs_tol = 0.0;
    too_tight.rel_tol = 1e-16;
    CHECK(nq::integrate(f, 0.0, 1.0, too_tight).error() == numina::Error::invalid_tolerance);

    nq::Options no_limit;
    no_limit.max_subdivisions = 0;
    CHECK(nq::integrate(f, 0.0, 1.0, no_limit).error() == numina::Error::invalid_option);
}

void test_subdivision_limit_maps_to_error() {
    nq::Options opt;
    opt.abs_tol = 0.0;
    opt.rel_tol = 1e-12;
    opt.max_subdivisions = 1;
    auto r = nq::integrate([](double x) { return std::sin(20.0 * x); }, 0.0, 1.0, opt);
    CHECK(!r.has_value());
    if (!r) {
        CHECK(r.error() == numina::Error::max_subdivisions_reached);
    }
}

} // namespace

/// @brief Entry point: runs the the QUADPACK quadrature backend test cases of this file.
int main() {
    std::printf("Dispatch\n");
    test_dispatch_selects_quadpack();
    test_native_namespace_still_native();

    std::printf("Accuracy, finite (QUADPACK must meet every tolerance)\n");
    test_accuracy_finite();

    std::printf("Accuracy, infinite\n");
    test_accuracy_infinite();

    std::printf("Callback semantics\n");
    test_reversed_and_empty();
    test_evaluation_count_matches();
    test_nested_integrals();
    test_exception_propagates_and_context_recovers();
    test_exception_through_nested_call();
    test_threads_are_independent();
    test_non_finite_integrand();

    std::printf("Validation and error mapping\n");
    test_validation();
    test_subdivision_limit_maps_to_error();

    std::printf("%d/%d QUADPACK checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
