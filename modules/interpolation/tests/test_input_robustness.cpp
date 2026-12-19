/**
 * @file test_input_robustness.cpp
 * @brief Tests that invalid inputs (NaN, infinity, unsorted or mismatched samples) are rejected.
 */
#include <approxima/approxima.hpp>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

/// @brief Asserts the condition; the check is active only when assertions are enabled.
#define CHECK(...) assert((__VA_ARGS__))

/// @brief Entry point: runs the input robustness test cases of this file.
int main() {
    using namespace numina::approxima;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // Invalid coordinate and ordinate data are rejected at the data boundary.
    CHECK(!SampleSet<double,double>::create({0.0, nan}, {1.0, 2.0}));
    CHECK(!SampleSet<double,double>::create({0.0, inf}, {1.0, 2.0}));
    CHECK(!SampleSet<double,double>::create({0.0, 1.0}, {1.0, nan}));
    CHECK(!SampleSet<double,double>::create({0.0, 1.0}, {1.0, inf}));
    CHECK(!SampleSet<double,double>::create({0.0, 0.0}, {1.0, 2.0}));
    CHECK(!SampleSet<double,double>::create({0.0, 1.0, 1.0}, {1.0, 2.0, 3.0}));

    // Distinct integer coordinates that collapse to the same double are rejected.
    const long long base = 9007199254740992LL;
    CHECK(!SampleSet<long long,double>::create({base, base + 1}, {0.0, 1.0}));

    // Extreme spans/differences must not silently produce infinite secants.
    CHECK(!SampleSet<double,double>::create(
        {-std::numeric_limits<double>::max(), std::numeric_limits<double>::max()}, {0.0, 1.0}));
    CHECK(!SampleSet<double,double>::create(
        {0.0, 1.0}, {-std::numeric_limits<double>::max(), std::numeric_limits<double>::max()}));

    auto data = SampleSet<double,double>::create({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
    CHECK(data);
    LinearInterpolator<double,double> linear(data.value());
    CHECK(!linear.evaluate(nan));
    CHECK(!linear.evaluate(inf));
    CHECK(!linear.derivative(nan));
    CHECK(!linear.integral(0.0, inf));
    CHECK(!linear.integral(nan, 1.0));

    PchipInterpolator<double,double> pchip(data.value());
    CHECK(!pchip.evaluate(nan));
    CHECK(!pchip.derivative(inf));
    CHECK(!pchip.integral(0.0, nan));

    // Large, finite intervals must not overflow endpoint-slope weights.
    auto wide_data = SampleSet<double,double>::create(
        {0.0, 1.0e308, 1.7e308}, {0.0, 1.0, 2.0});
    CHECK(wide_data);
    PchipInterpolator<double,double> wide_pchip(std::move(wide_data).value());
    auto wide_slope = wide_pchip.derivative(0.0);
    CHECK(wide_slope && std::isfinite(wide_slope.value()));

    AkimaInterpolator<double,double> akima(data.value());
    CHECK(!akima.evaluate(inf));
    CHECK(!akima.derivative(nan));
    CHECK(!akima.second_derivative(inf));

    auto spline_result = CubicSpline<double,double>::create(data.value());
    CHECK(spline_result);
    auto spline = std::move(spline_result).value();
    CHECK(!spline.evaluate(nan));
    CHECK(!spline.derivative(inf));
    CHECK(!spline.second_derivative(nan));
    CHECK(!spline.integral(0.0, inf));

    using Axes = GridND<double,2,double>::axes_type;
    CHECK(!GridND<double,2,double>::create(Axes{{{0.0, 1.0}, {0.0, nan}}}, {0,1,2,3}));
    CHECK(!GridND<double,2,double>::create(Axes{{{0.0, 1.0}, {0.0, 1.0}}}, {0,1,2,inf}));
    auto grid = GridND<double,2,double>::create(Axes{{{0.0, 1.0}, {0.0, 1.0}}}, {0,1,2,3});
    CHECK(grid);
    MultilinearInterpolator<double,2,double> multilinear(std::move(grid).value());
    CHECK(!multilinear.evaluate({nan, 0.5}));

    // A valid but very large query can overflow polynomial evaluation; current
    // contract guarantees finite-input checks, not saturation of all outputs.
    auto stable = linear.evaluate(0.5);
    CHECK(stable && std::isfinite(stable.value()));

    auto extrapolation_data = SampleSet<double,double>::create({0.0, 1.0}, {0.0, 2.0});
    CHECK(extrapolation_data);
    LinearInterpolator<double,double> extrapolating(
        std::move(extrapolation_data).value(), EvaluationOptions{Extrapolation::linear});
    CHECK(!extrapolating.evaluate(std::numeric_limits<double>::max()));
}
