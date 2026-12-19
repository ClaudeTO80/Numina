/**
 * @file test_approximation.cpp
 * @brief Tests for minimax, orthogonal and rational approximation.
 */
#include <approxima/approxima.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <utility>
#include <vector>

using numina::approxima::EvaluationOptions;
using numina::approxima::Extrapolation;
using numina::approxima::LeastSquaresPolynomial;
using numina::approxima::MinimaxPolynomial;
using numina::approxima::OrthogonalPolynomialApproximation;
using numina::approxima::RationalApproximation;
using numina::approxima::SampleSet;

namespace {
int failures = 0;
void check(bool condition, const char* what) {
    if (!condition) { ++failures; std::printf("FAIL: %s\n", what); }
}
SampleSet<double, double> make_samples(std::vector<double> x, std::vector<double> y) {
    return std::move(SampleSet<double, double>::create(std::move(x), std::move(y))).value();
}
double max_error_on(const SampleSet<double, double>& set, auto&& model) {
    double worst = 0.0;
    for (const auto& s : set.samples()) worst = std::max(worst, std::fabs(s.y - model(s.x)));
    return worst;
}
} // namespace

/// @brief Entry point: runs the approximation test cases of this file.
int main() {
    // ---------------------------------------------------------------- minimax
    // Closed form. On [-1,1], x^4 = (T_4 + 4 T_2 + 3 T_0)/8. The best degree-3 approximation
    // drops T_4 and keeps (4 T_2 + 3 T_0)/8, with minimax error 1/8 equioscillating at
    // the extrema cos(k pi / 4). The grid below contains those extrema.
    {
        std::vector<double> x, y;
        for (int i = 400; i >= 0; --i) {
            const double xi = std::cos(std::numbers::pi * i / 400.0);
            x.push_back(xi);
            y.push_back(xi * xi * xi * xi);
        }
        auto set = make_samples(x, y);
        auto fit = MinimaxPolynomial<double, double>::fit(set, 3);
        check(fit.has_value(), "minimax x^4 fit succeeds");
        if (fit) {
            std::printf("minimax x^4 deg 3: max error %.12e, level %.12e, iterations %zu, converged %d\n",
                        fit->max_error(), fit->level(), fit->iterations(), fit->converged());
            check(fit->converged(), "minimax x^4 converges");
            check(std::fabs(fit->max_error() - 0.125) < 1e-10, "minimax error equals 1/8");
            check(std::fabs(fit->level() - 0.125) < 1e-10, "equioscillation level equals 1/8");
            const auto& c = fit->coefficients();
            check(std::fabs(c[0] - 0.375) < 1e-9, "minimax c0 = 3/8");
            check(std::fabs(c[1]) < 1e-9, "minimax c1 = 0");
            check(std::fabs(c[2] - 0.5) < 1e-9, "minimax c2 = 1/2");
            check(std::fabs(c[3]) < 1e-9, "minimax c3 = 0");
        }
    }

    // Minimax never exceeds least squares on the same samples.
    {
        std::vector<double> x, y;
        for (int i = 0; i <= 200; ++i) {
            const double xi = std::numbers::pi * i / 200.0;
            x.push_back(xi);
            y.push_back(std::sin(xi));
        }
        auto set = make_samples(x, y);
        auto minimax = MinimaxPolynomial<double, double>::fit(set, 5);
        auto ls = LeastSquaresPolynomial<double, double>::fit(set, 5);
        check(minimax.has_value() && ls.has_value(), "minimax and LS fits on sine succeed");
        if (minimax && ls) {
            std::printf("sin deg 5 on [0,pi]: minimax max %.6e (converged %d), LS max %.6e\n",
                        minimax->max_error(), minimax->converged(), ls->max_residual());
            check(minimax->max_error() <= ls->max_residual() + 1e-15,
                  "minimax max error does not exceed least-squares max error");
            check(minimax->max_error() < ls->max_residual(),
                  "minimax strictly improves least squares here");
        }
    }

    // Input errors.
    {
        auto set = make_samples({0, 1, 2}, {0, 1, 4});
        auto fit = MinimaxPolynomial<double, double>::fit(set, 2);
        check(!fit.has_value() && fit.error().code == numina::approxima::ErrorCode::invalid_input,
              "minimax needs degree + 2 samples");
    }

    // ---------------------------------------------------------------- orthogonal
    // Same polynomial as least squares, to rounding, on sine data.
    {
        std::vector<double> x, y;
        for (int i = 0; i < 200; ++i) {
            const double xi = std::numbers::pi * i / 199.0;
            x.push_back(xi);
            y.push_back(std::sin(xi));
        }
        auto set = make_samples(x, y);
        auto ortho = OrthogonalPolynomialApproximation<double, double>::fit(set, 7);
        auto ls = LeastSquaresPolynomial<double, double>::fit(set, 7);
        check(ortho.has_value() && ls.has_value(), "orthogonal and LS fits succeed");
        if (ortho && ls) {
            double worst = 0.0, worst_d = 0.0;
            for (int i = 0; i <= 100; ++i) {
                const double q = std::numbers::pi * i / 100.0;
                worst = std::max(worst, std::fabs(ortho->evaluate(q).value() - ls->evaluate(q).value()));
                worst_d = std::max(worst_d, std::fabs(ortho->derivative(q).value() - ls->derivative(q).value()));
            }
            std::printf("orthogonal vs LS (deg 7): max value diff %.3e, derivative diff %.3e\n", worst, worst_d);
            check(worst < 1e-10, "orthogonal equals least squares in values");
            check(worst_d < 1e-9, "orthogonal equals least squares in derivatives");
        }
    }

    // Weighted constant fit: the weighted mean.
    {
        auto set = make_samples({0, 1, 2, 5}, {1, 4, 2, 9});
        const std::vector<double> w = {1.0, 1.0, 3.0, 1.0};
        auto fit = OrthogonalPolynomialApproximation<double, double>::fit(set, 0, w);
        check(fit.has_value(), "weighted constant fit succeeds");
        if (fit) check(std::fabs(fit->evaluate(2.5).value() - 20.0 / 6.0) < 1e-12,
                       "weighted constant equals sum(w y)/sum(w)");
    }

    // Derivative against finite differences, and weight validation.
    {
        std::vector<double> x, y;
        for (int i = 0; i <= 80; ++i) {
            const double xi = -1.0 + i / 40.0;
            x.push_back(xi);
            y.push_back(std::exp(xi) * std::cos(3.0 * xi));
        }
        auto set = make_samples(x, y);
        auto fit = OrthogonalPolynomialApproximation<double, double>::fit(set, 10);
        check(fit.has_value(), "derivative fit succeeds");
        if (fit) {
            double worst = 0.0;
            for (double q : {-0.7, -0.1, 0.4, 0.9}) {
                const double h = 1e-6;
                const double fd = (fit->evaluate(q + h).value() - fit->evaluate(q - h).value()) / (2 * h);
                worst = std::max(worst, std::fabs(fd - fit->derivative(q).value()));
            }
            check(worst < 1e-6, "orthogonal derivative matches finite difference");
        }
        const std::vector<double> bad_size = {1.0, 1.0};
        check(!OrthogonalPolynomialApproximation<double, double>::fit(set, 3, bad_size).has_value(),
              "weights of the wrong length are rejected");
        auto zero_weight = std::vector<double>(set.size(), 1.0);
        zero_weight[4] = 0.0;
        check(!OrthogonalPolynomialApproximation<double, double>::fit(set, 3, zero_weight).has_value(),
              "zero weight is rejected");
    }

    // ---------------------------------------------------------------- rational
    // Exact rational data is recovered: (1 + 2x)/(1 + x^2/2), numerator degree 1, denominator 2.
    {
        std::vector<double> x, y;
        for (int i = 0; i < 60; ++i) {
            const double xi = -2.0 + 4.0 * i / 59.0;
            x.push_back(xi);
            y.push_back((1.0 + 2.0 * xi) / (1.0 + 0.5 * xi * xi));
        }
        auto set = make_samples(x, y);
        auto fit = RationalApproximation<double, double>::fit(set, 1, 2);
        check(fit.has_value(), "exact rational fit succeeds");
        if (fit) {
            std::printf("exact rational (1,2): max error %.3e, iterations %zu, converged %d\n",
                        fit->max_error(), fit->iterations(), fit->converged());
            check(fit->max_error() < 1e-9, "exact rational data is recovered");
            check(std::fabs(fit->evaluate(0.7).value() - (1.0 + 1.4) / (1.0 + 0.245)) < 1e-9,
                  "exact rational evaluation at 0.7");
            const double h = 1e-6;
            const double fd = (fit->evaluate(0.7 + h).value() - fit->evaluate(0.7 - h).value()) / (2 * h);
            check(std::fabs(fd - fit->derivative(0.7).value()) < 1e-6, "rational derivative matches finite difference");
        }
    }

    // Rational (3,3) against polynomial of degree 6 (both 7 parameters) on exp(2x), which is
    // not rational of low degree. Measured in 0.13.0 dev: rational 2.012e-5, minimax 4.559e-4,
    // least squares 1.095e-3. The check is the ordering, plus a 10% baseline on the rational error.
    {
        std::vector<double> x, y;
        for (int i = 0; i <= 200; ++i) {
            const double xi = -1.0 + 2.0 * i / 200.0;
            x.push_back(xi);
            y.push_back(std::exp(2.0 * xi));
        }
        auto set = make_samples(x, y);
        auto rational = RationalApproximation<double, double>::fit(set, 3, 3);
        auto ls = LeastSquaresPolynomial<double, double>::fit(set, 6);
        auto minimax = MinimaxPolynomial<double, double>::fit(set, 6);
        check(rational.has_value() && ls.has_value() && minimax.has_value(), "rational and polynomial fits on exp succeed");
        if (rational && ls && minimax) {
            std::printf("exp(2x) on [-1,1]: rational(3,3) max %.6e (iter %zu, converged %d); minimax deg 6 %.6e; LS deg 6 %.6e\n",
                        rational->max_error(), rational->iterations(), rational->converged(),
                        minimax->max_error(), ls->max_residual());
            check(rational->max_error() < minimax->max_error(), "rational (3,3) beats minimax degree 6");
            check(minimax->max_error() < ls->max_residual(), "minimax degree 6 beats least squares degree 6");
            constexpr double baseline = 2.012323e-5;
            check(rational->max_error() < 1.10 * baseline, "rational (3,3) error within 10% of baseline");
        }
    }

    // Degenerate case, documented limit: 1/(1.1-x) is exactly rational of type (0,1), so a
    // (3,3) fit has a null space in the linearised system. The fit must report
    // singular_system rather than return an arbitrary member of that family.
    {
        std::vector<double> x, y;
        for (int i = 0; i <= 200; ++i) {
            const double xi = -1.0 + 2.0 * i / 200.0;
            x.push_back(xi);
            y.push_back(1.0 / (1.1 - xi));
        }
        auto set = make_samples(x, y);
        auto fit = RationalApproximation<double, double>::fit(set, 3, 3);
        check(!fit.has_value() && fit.error().code == numina::approxima::ErrorCode::singular_system,
              "rational fit of a lower-degree rational function reports singular_system");
    }

    // Input errors.
    {
        auto set = make_samples({0, 1, 2}, {0, 1, 4});
        check(!RationalApproximation<double, double>::fit(set, 1, 2).has_value(),
              "rational needs (m + 1) + n samples");
    }

    if (failures == 0) std::printf("All approximation checks passed.\n");
    else std::printf("%d approximation check(s) failed.\n", failures);
    return failures == 0 ? 0 : 1;
}
