/**
 * @file test_accuracy.cpp
 * @brief Deterministic accuracy tests for the interpolators, with recorded baselines.
 *
 * Each case measures the maximum and RMS error on a fixed reference grid and checks
 * the maximum against a baseline recorded with GCC 13.3 (tolerance: 10% growth).
 * Results are printed as a table. If a file name is passed as the first argument,
 * they are also written to it as CSV for tracking across versions and platforms.
 */
#include <approxima/approxima.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

/** @brief Error summary of one accuracy case. */
struct ErrorMetrics {
    double maximum{};
    double rms{};
};

/** @brief One row of the accuracy report. */
struct Record {
    std::string name;
    ErrorMetrics metrics;
    double baseline;  // recorded maximum error
};

constexpr double tolerance_factor = 1.10;   // allowed growth over the baseline
constexpr double absolute_slack = 1.0e-14;  // rounding allowance for exact reproductions

/** @brief Maximum and RMS error of a 1D model on a uniform sample grid. */
template<class Interpolator, class Function>
ErrorMetrics measure_1d(const Interpolator& interpolator, Function exact,
                        double begin, double end, int samples = 2000) {
    double sum_squared = 0.0;
    double maximum = 0.0;
    for (int i = 0; i <= samples; ++i) {
        const double x = begin + (end - begin) * static_cast<double>(i) / samples;
        auto value = interpolator.evaluate(x);
        assert(value);
        const double error = std::abs(value.value() - exact(x));
        maximum = std::max(maximum, error);
        sum_squared += error * error;
    }
    return {maximum, std::sqrt(sum_squared / static_cast<double>(samples + 1))};
}

/** @brief Maximum and RMS error of a 2D model on a uniform sample grid. */
template<class Interpolator, class Function>
ErrorMetrics measure_2d(const Interpolator& interpolator, Function exact,
                        double x0, double x1, double y0, double y1, int samples = 200) {
    double sum_squared = 0.0;
    double maximum = 0.0;
    int count = 0;
    for (int i = 0; i <= samples; ++i) {
        for (int j = 0; j <= samples; ++j) {
            const double x = x0 + (x1 - x0) * static_cast<double>(i) / samples;
            const double y = y0 + (y1 - y0) * static_cast<double>(j) / samples;
            auto value = interpolator.evaluate(std::array<double, 2>{x, y});
            assert(value);
            const double error = std::abs(value.value() - exact(x, y));
            maximum = std::max(maximum, error);
            sum_squared += error * error;
            ++count;
        }
    }
    return {maximum, std::sqrt(sum_squared / count)};
}

/** @brief Nodes x_i = length * (i / (n-1))^power: strictly increasing, non-uniform for power > 1. */
std::vector<double> graded_axis(int n, double length, double power) {
    std::vector<double> x;
    x.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i)
        x.push_back(length * std::pow(static_cast<double>(i) / (n - 1), power));
    return x;
}

/** @brief Uniform nodes on [0, length] with n points. */
std::vector<double> uniform_axis(int n, double length) {
    return graded_axis(n, length, 1.0);
}

/** @brief Builds a bilinear model of f on the tensor grid xs x ys (row-major, x slowest). */
template<class F>
numina::approxima::MultilinearInterpolator<double, 2, double>
build_2d(const std::vector<double>& xs, const std::vector<double>& ys, F f) {
    std::vector<double> values;
    values.reserve(xs.size() * ys.size());
    for (double x : xs)
        for (double y : ys) values.push_back(f(x, y));
    auto grid = numina::approxima::GridND<double, 2, double>::create(
        std::array<std::vector<double>, 2>{xs, ys}, std::move(values));
    assert(grid);
    return numina::approxima::MultilinearInterpolator<double, 2, double>(std::move(grid).value());
}

} // namespace

/// @brief Entry point: runs the accuracy test cases of this file.
int main(int argc, char** argv) {
    using namespace numina::approxima;
    constexpr double pi = 3.14159265358979323846;
    std::vector<Record> records;

    // ---------------------------------------------------------------- 1D methods
    // Smooth periodic target on a uniform grid, compared across cubic methods.
    {
        std::vector<double> x, y;
        for (int i = 0; i <= 20; ++i) {
            const double xi = 2.0 * pi * static_cast<double>(i) / 20.0;
            x.push_back(xi);
            y.push_back(std::sin(xi));
        }
        auto spline = CubicSpline<double, double>::create(
            SampleSet<double, double>::create(x, y).value()).value();
        AkimaInterpolator<double, double> akima(SampleSet<double, double>::create(x, y).value());
        PchipInterpolator<double, double> pchip(SampleSet<double, double>::create(x, y).value());

        const auto sin_fn = [](double z) { return std::sin(z); };
        records.push_back({"spline_natural_sin", measure_1d(spline, sin_fn, 0.0, 2.0 * pi), 2.56779e-05});
        records.push_back({"akima_sin", measure_1d(akima, sin_fn, 0.0, 2.0 * pi), 1.97591e-03});
        records.push_back({"pchip_sin", measure_1d(pchip, sin_fn, 0.0, 2.0 * pi), 3.61618e-03});
    }
    {
        std::vector<double> xe, ye;
        for (int i = 0; i <= 20; ++i) {
            const double xi = static_cast<double>(i) / 10.0;
            xe.push_back(xi);
            ye.push_back(std::exp(xi));
        }
        PchipInterpolator<double, double> exp_pchip(SampleSet<double, double>::create(xe, ye).value());
        records.push_back({"pchip_exp", measure_1d(exp_pchip, [](double z) { return std::exp(z); }, 0.0, 2.0), 2.99796e-04});
    }

    // ---------------------------------------------------------------- multilinear
    // Bilinear interpolation of sin(x)cos(y) on a graded (non-uniform) 9x9 grid over [0,2]^2.
    {
        const auto xs = graded_axis(9, 2.0, 1.5);
        const auto ys = graded_axis(9, 2.0, 1.5);
        auto model = build_2d(xs, ys, [](double x, double y) { return std::sin(x) * std::cos(y); });
        records.push_back({"multilinear_graded_sincos",
            measure_2d(model, [](double x, double y) { return std::sin(x) * std::cos(y); }, 0.0, 2.0, 0.0, 2.0),
            1.98407e-02});
    }
    // Uniform refinement: halving the spacing must reduce the error by about 4 (second order).
    {
        double previous = 0.0;
        for (int n : {17, 33, 65}) {
            const auto axis = uniform_axis(n, 2.0);
            auto model = build_2d(axis, axis, [](double x, double y) { return std::sin(x) * std::cos(y); });
            const auto m = measure_2d(model, [](double x, double y) { return std::sin(x) * std::cos(y); }, 0.0, 2.0, 0.0, 2.0);
            if (previous > 0.0) {
                const double ratio = previous / m.maximum;
                std::printf("multilinear refinement n=%d ratio=%.3f\n", n, ratio);
                assert(ratio > 3.0);
            }
            previous = m.maximum;
            if (n == 65)
                records.push_back({"multilinear_uniform65_sincos", m, 2.42079e-04});
        }
    }
    // Exact reproduction: an affine function is reproduced exactly on any grid.
    {
        const auto xs = graded_axis(7, 3.0, 2.0);
        const auto ys = graded_axis(5, 1.0, 1.7);
        auto model = build_2d(xs, ys, [](double x, double y) { return 3.0 * x - 2.0 * y + 0.5; });
        records.push_back({"multilinear_affine_exact",
            measure_2d(model, [](double x, double y) { return 3.0 * x - 2.0 * y + 0.5; }, 0.0, 3.0, 0.0, 1.0),
            0.0});
    }
    // Trilinear interpolation reproduces x*y*z exactly on a non-uniform 3D grid.
    {
        const auto xs = graded_axis(5, 2.0, 1.3);
        const auto ys = graded_axis(4, 1.0, 2.0);
        const auto zs = graded_axis(6, 3.0, 1.6);
        std::vector<double> values;
        for (double x : xs) for (double y : ys) for (double z : zs) values.push_back(x * y * z);
        auto grid = GridND<double, 3, double>::create(
            std::array<std::vector<double>, 3>{xs, ys, zs}, std::move(values));
        assert(grid);
        MultilinearInterpolator<double, 3, double> trilinear(std::move(grid).value());
        double maximum = 0.0;
        double sum_squared = 0.0;
        int count = 0;
        for (int i = 0; i <= 20; ++i)
            for (int j = 0; j <= 20; ++j)
                for (int k = 0; k <= 20; ++k) {
                    const double x = 2.0 * i / 20.0, y = 1.0 * j / 20.0, z = 3.0 * k / 20.0;
                    auto value = trilinear.evaluate(std::array<double, 3>{x, y, z});
                    assert(value);
                    const double error = std::abs(value.value() - x * y * z);
                    maximum = std::max(maximum, error);
                    sum_squared += error * error;
                    ++count;
                }
        records.push_back({"multilinear3d_trilinear_exact",
            {maximum, std::sqrt(sum_squared / count)}, 0.0});
    }

    // ---------------------------------------------------------------- report
    std::printf("%-32s %14s %14s %14s\n", "case", "max_error", "rms_error", "baseline_max");
    for (const auto& r : records)
        std::printf("%-32s %14.6e %14.6e %14.6e\n", r.name.c_str(), r.metrics.maximum, r.metrics.rms, r.baseline);

    if (argc > 1) {
        if (std::FILE* out = std::fopen(argv[1], "w")) {
            std::fprintf(out, "case,max_error,rms_error,baseline_max,limit_max\n");
            for (const auto& r : records)
                std::fprintf(out, "%s,%.6e,%.6e,%.6e,%.6e\n", r.name.c_str(), r.metrics.maximum,
                             r.metrics.rms, r.baseline, tolerance_factor * r.baseline + absolute_slack);
            std::fclose(out);
        }
    }

    for (const auto& r : records)
        assert(r.metrics.maximum <= tolerance_factor * r.baseline + absolute_slack);
    std::printf("Accuracy checks passed.\n");
    return 0;
}
