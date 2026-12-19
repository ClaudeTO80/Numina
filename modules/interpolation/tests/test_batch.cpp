/**
 * @file test_batch.cpp
 * @brief Checks that batch evaluation matches serial evaluation, with and without OpenMP.
 */
#include <approxima/approxima.hpp>

#include <cmath>
#include <cstdio>
#include <vector>

/// @brief Entry point: runs the batch evaluation test cases of this file.
int main() {
    using namespace numina::approxima;
    std::vector<double> x, y;
    for (int i = 0; i <= 200; ++i) {
        x.push_back(static_cast<double>(i) / 20.0);
        y.push_back(std::sin(x.back()));
    }
    auto spline = CubicSpline<double, double>::create(
        SampleSet<double, double>::create(x, y).value()).value();

    std::vector<double> queries;
    // Range [0, 12): the last part lies beyond the domain [0, 10] and must report out_of_range.
    for (int i = 0; i < 5000; ++i) queries.push_back(12.0 * i / 5000.0);

    const auto batch = evaluate_all(spline, std::span<const double>(queries));
    int failures = 0;
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto serial = spline.evaluate(queries[i]);
        const bool same = (batch[i].has_value() == serial.has_value()) &&
                          (!serial.has_value() || batch[i].value() == serial.value());
        if (!same) ++failures;
    }
    // Queries beyond the domain [0, 10] must be errors under the default reject policy.
    if (batch.back().has_value() || batch.back().error().code != ErrorCode::out_of_range) ++failures;
    std::printf("batch evaluation: %zu queries, %d mismatches\n", queries.size(), failures);
    return failures == 0 ? 0 : 1;
}
