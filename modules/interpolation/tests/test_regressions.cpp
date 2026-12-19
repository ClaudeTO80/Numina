/**
 * @file test_regressions.cpp
 * @brief Regression tests for the defects listed in TODO.md, items 1-4.
 *
 * These checks do not depend on NDEBUG: every failure is counted and reported,
 * and the process exits with a non-zero status if any check fails.
 */
#include <approxima/approxima.hpp>

#include <cmath>
#include <cstdio>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

int failures = 0;

/** @brief Records a failed check and prints it. */
void check(bool condition, const char* description) {
    if (!condition) {
        ++failures;
        std::printf("FAILED: %s\n", description);
    }
}

/**
 * @brief Detects whether a linear interpolator can be instantiated for ordinate type Y.
 *
 * Uses a requires-expression so that an unsatisfied constraint on the class
 * template yields `false` rather than a hard error.
 */
template<class Y>
concept CanInstantiateLinear = requires(numina::approxima::SampleSet<double, Y> samples) {
    numina::approxima::LinearInterpolator<double, Y>(std::move(samples));
};

} // namespace

/// @brief Entry point: runs the regression test cases of this file.
int main() {
    using namespace numina::approxima;

    // ---------------------------------------------------------------- item 1
    // Integer ordinates must be rejected at compile time, not silently truncated.
    static_assert(!CanInstantiateLinear<int>,
                  "item 1: integer ordinates must not be accepted by interpolators");

    // ---------------------------------------------------------------- item 2
    // Linear derivative outside the domain under clamp must be zero, as for the spline.
    {
        auto samples = SampleSet<double, double>::create({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0}).value();
        LinearInterpolator<double, double> linear(samples, EvaluationOptions{Extrapolation::clamp});
        CubicSpline<double, double> spline = CubicSpline<double, double>::create(
            samples, SplineBoundary::natural, std::nullopt, std::nullopt,
            EvaluationOptions{Extrapolation::clamp}).value();

        auto linear_slope = linear.derivative(5.0);
        check(static_cast<bool>(linear_slope), "item 2: derivative(5) under clamp must succeed");
        check(linear_slope && linear_slope.value() == 0.0,
              "item 2: Linear derivative outside domain under clamp must be 0");
        check(spline.derivative(5.0).value() == 0.0,
              "item 2 baseline: spline derivative under clamp must be 0");
    }

    // ---------------------------------------------------------------- item 3
    // Barycentric Lagrange must honor Extrapolation::linear, consistently with Newton.
    {
        auto samples = SampleSet<double, double>::create(
            {0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 4.0, 9.0}).value();
        EvaluationOptions linear_policy{Extrapolation::linear};
        BarycentricLagrange<double, double> lagrange(samples, linear_policy);
        NewtonInterpolator<double, double> newton(samples, linear_policy);

        // Newton's linear tail at x = 5 is 9 + 6 * 2 = 21 for y = x^2.
        const auto lagrange_right = lagrange.evaluate(5.0);
        check(static_cast<bool>(lagrange_right), "item 3: Lagrange evaluate(5) under linear must succeed");
        check(lagrange_right && std::abs(lagrange_right.value() - 21.0) < 1e-10,
              "item 3: Lagrange linear tail at x=5 must equal 21");

        const auto lagrange_left = lagrange.evaluate(-2.0);
        const auto newton_left = newton.evaluate(-2.0);
        check(lagrange_left && newton_left &&
              std::abs(lagrange_left.value() - newton_left.value()) < 1e-10,
              "item 3: Lagrange and Newton must agree on the linear left tail");

        for (double q : {-3.5, -0.5, 3.25, 7.0}) {
            const auto a = lagrange.evaluate(q);
            const auto b = newton.evaluate(q);
            check(a && b && std::abs(a.value() - b.value()) < 1e-10,
                  "item 3: Lagrange and Newton must agree on linear extrapolation");
        }
    }

    // ---------------------------------------------------------------- item 4
    // Equispaced Runge data: a result must either be accurate or be reported as
    // numerical_instability. Silent wrong values are the defect.
    {
        const double truth = 1.0 / (1.0 + 25.0 * 0.37 * 0.37);
        auto build = [](int n) {
            std::vector<double> x, y;
            for (int i = 0; i < n; ++i) {
                const double xi = -1.0 + 2.0 * i / (n - 1);
                x.push_back(xi);
                y.push_back(1.0 / (1.0 + 25.0 * xi * xi));
            }
            return SampleSet<double, double>::create(x, y).value();
        };

        // Well-conditioned sizes must keep working accurately (no false rejection).
        for (int n : {100, 300}) {
            BarycentricLagrange<double, double> lagrange(build(n));
            const auto v = lagrange.evaluate(0.37);
            check(static_cast<bool>(v) && std::abs(v.value() - truth) < 1e-8,
                  "item 4: Lagrange must stay accurate for n=100 and n=300");
        }

        // Ill-conditioned sizes: accurate, or an explicit numerical_instability error.
        for (int n : {500, 700, 900}) {
            BarycentricLagrange<double, double> lagrange(build(n));
            const auto v = lagrange.evaluate(0.37);
            const bool accurate = v && std::abs(v.value() - truth) < 1e-8;
            const bool reported = !v && v.error().code == ErrorCode::numerical_instability;
            check(accurate || reported,
                  "item 4: Lagrange must not return silently wrong values for n=500/700/900");
        }
    }

    // ---------------------------------------------------------------- item 5
    // A well-posed spline must not be rejected because of the absolute scale of its
    // coordinates. Linear data is reproduced exactly by a natural spline.
    {
        for (double h : {1.0e-3, 1.0e-15, 1.0e-17}) {
            std::vector<double> x, y;
            for (int i = 0; i <= 8; ++i) { x.push_back(i * h); y.push_back(static_cast<double>(i)); }
            auto samples = SampleSet<double, double>::create(x, y).value();
            auto spline = CubicSpline<double, double>::create(samples);
            check(static_cast<bool>(spline), "item 5: natural spline must accept small coordinate scales");
            if (spline) {
                const auto v = spline.value().evaluate(4.5 * h);
                check(v && std::abs(v.value() - 4.5) < 1e-9,
                      "item 5: spline at small scale must reproduce linear data");
            }
        }
    }

    // ---------------------------------------------------------------- item 6
    // Extrapolation results that overflow must be reported, not returned as infinity.
    {
        auto samples = SampleSet<double, double>::create(
            {0.0, 1.0, 2.0, 3.0}, {0.0, 1.0e300, 2.0e300, 3.0e300}).value();
        AkimaInterpolator<double, double> akima(samples, EvaluationOptions{Extrapolation::linear});
        const auto v = akima.evaluate(1.0e308);
        check(!v && v.error().code == ErrorCode::numerical_instability,
              "item 6: Akima linear extrapolation overflow must report numerical_instability");
    }

    if (failures == 0) std::printf("All regression checks passed.\n");
    else std::printf("%d regression check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
