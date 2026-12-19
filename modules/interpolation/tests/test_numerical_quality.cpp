/**
 * @file test_numerical_quality.cpp
 * @brief Tests the numerical quality of derivatives and integrals against analytic references.
 */
#include <approxima/approxima.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace {
constexpr double pi = 3.1415926535897932384626433832795;

template<class Model, class Function>
double maximum_derivative_error(const Model& model, Function exact,
                                double first, double last, int count = 1000) {
    double maximum = 0.0;
    for (int i = 0; i <= count; ++i) {
        const double x = first + (last-first)*static_cast<double>(i)/count;
        const auto value = model.derivative(x);
        assert(value);
        maximum = std::max(maximum, std::abs(value.value()-exact(x)));
    }
    return maximum;
}

std::vector<double> uniform_coordinates(double first, double last, int intervals) {
    std::vector<double> x;
    x.reserve(static_cast<std::size_t>(intervals)+1);
    for (int i = 0; i <= intervals; ++i)
        x.push_back(first + (last-first)*static_cast<double>(i)/intervals);
    return x;
}
}

/// @brief Entry point: runs the numerical quality test cases of this file.
int main() {
    using namespace numina::approxima;

    // Derivative and second-derivative consistency on a smooth analytic function.
    {
        auto x = uniform_coordinates(0.0, pi, 32);
        std::vector<double> y;
        for (double xi : x) y.push_back(std::sin(xi));
        auto samples = SampleSet<double,double>::create(x,y); assert(samples);
        auto created = CubicSpline<double,double>::create(std::move(samples).value()); assert(created);
        const auto& spline = created.value();
        const double d1 = maximum_derivative_error(spline,
            [](double z){ return std::cos(z); }, 0.0, pi);
        double d2 = 0.0;
        for (int i = 0; i <= 1000; ++i) {
            const double q = pi*static_cast<double>(i)/1000.0;
            auto value = spline.second_derivative(q); assert(value);
            d2 = std::max(d2, std::abs(value.value()+std::sin(q)));
        }
        assert(d1 < 2.0e-3);
        assert(d2 < 2.0e-2);
    }

    // Cubic convergence trend: halving h should reduce interpolation error.
    {
        double previous = std::numeric_limits<double>::infinity();
        for (int intervals : {8, 16, 32, 64}) {
            auto x = uniform_coordinates(0.0, pi, intervals);
            std::vector<double> y;
            for (double xi : x) y.push_back(std::sin(xi));
            auto samples = SampleSet<double,double>::create(x,y); assert(samples);
            auto created = CubicSpline<double,double>::create(std::move(samples).value()); assert(created);
            double maximum = 0.0;
            for (int i = 0; i <= 2000; ++i) {
                const double q = pi*static_cast<double>(i)/2000.0;
                auto value = created.value().evaluate(q); assert(value);
                maximum = std::max(maximum, std::abs(value.value()-std::sin(q)));
            }
            assert(maximum < previous);
            previous = maximum;
        }
    }

    // Non-uniform monotone data: PCHIP must stay within each local data range.
    {
        const std::vector<double> x{0.0, 0.07, 0.31, 0.9, 1.15, 2.4, 3.0};
        std::vector<double> y;
        for (double xi : x) y.push_back(std::exp(0.45*xi));
        auto samples = SampleSet<double,double>::create(x,y); assert(samples);
        PchipInterpolator<double,double> pchip(std::move(samples).value());
        for (std::size_t i = 0; i+1 < x.size(); ++i) {
            for (int j = 0; j <= 100; ++j) {
                const double q = x[i] + (x[i+1]-x[i])*static_cast<double>(j)/100.0;
                auto value = pchip.evaluate(q); assert(value);
                const double lo = std::min(y[i],y[i+1]);
                const double hi = std::max(y[i],y[i+1]);
                assert(value.value() >= lo-1.0e-12);
                assert(value.value() <= hi+1.0e-12);
            }
        }
    }

    // Not-a-knot reproduces a cubic polynomial (up to floating-point error).
    {
        const std::vector<double> x{-1.0, -0.3, 0.2, 1.1, 2.0, 3.2};
        auto polynomial = [](double z) { return 1.25 - 2.0*z + 0.75*z*z + 0.2*z*z*z; };
        auto first = [](double z) { return -2.0 + 1.5*z + 0.6*z*z; };
        std::vector<double> y;
        for (double xi : x) y.push_back(polynomial(xi));
        auto samples = SampleSet<double,double>::create(x,y); assert(samples);
        auto created = CubicSpline<double,double>::create(std::move(samples).value(), SplineBoundary::not_a_knot);
        assert(created);
        for (int i = 0; i <= 500; ++i) {
            const double q = x.front() + (x.back()-x.front())*static_cast<double>(i)/500.0;
            auto value = created.value().evaluate(q); assert(value);
            auto derivative = created.value().derivative(q); assert(derivative);
            assert(std::abs(value.value()-polynomial(q)) < 2.0e-11);
            assert(std::abs(derivative.value()-first(q)) < 2.0e-10);
        }
    }

    // Periodic boundary continuity for value, first and second derivatives.
    {
        auto x = uniform_coordinates(0.0, 2.0*pi, 24);
        std::vector<double> y;
        for (double xi : x) y.push_back(std::sin(xi));
        y.back() = y.front();
        auto samples = SampleSet<double,double>::create(x,y); assert(samples);
        auto created = CubicSpline<double,double>::create(std::move(samples).value(), SplineBoundary::periodic);
        assert(created);
        auto left_d1 = created.value().derivative(x.front());
        auto right_d1 = created.value().derivative(x.back());
        auto left_d2 = created.value().second_derivative(x.front());
        auto right_d2 = created.value().second_derivative(x.back());
        assert(left_d1 && right_d1 && left_d2 && right_d2);
        assert(std::abs(left_d1.value()-right_d1.value()) < 1.0e-11);
        assert(std::abs(left_d2.value()-right_d2.value()) < 1.0e-11);
    }

    // Akima derivative remains finite on a non-uniform sample set.
    {
        const std::vector<double> x{0.0, 0.12, 0.5, 0.8, 1.7, 2.0};
        std::vector<double> y;
        for (double xi : x) y.push_back(std::sin(xi));
        auto samples = SampleSet<double,double>::create(x,y); assert(samples);
        AkimaInterpolator<double,double> akima(std::move(samples).value());
        for (int i = 0; i <= 500; ++i) {
            const double q = x.front()+(x.back()-x.front())*static_cast<double>(i)/500.0;
            auto derivative = akima.derivative(q); assert(derivative);
            assert(std::isfinite(derivative.value()));
        }
    }

    std::cout << "Numerical quality checks passed.\n";
}
