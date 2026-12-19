/**
 * @file test_legacy.cpp
 * @brief Checks that the deprecated numinterp/ headers and names still work.
 *
 * The deprecation message printed by numinterp/numinterp.hpp is expected at compile time.
 */
/// @brief Suppresses the deprecation warning of the legacy headers for this translation unit.
#define APPROXIMA_NO_LEGACY_WARNING
#include <numinterp/numinterp.hpp>

#include <cmath>
#include <cstdio>
#include <type_traits>

/// @brief Entry point: checks that the legacy API still compiles and behaves as before.
int main() {
    auto samples = numinterp::SampleSet<double, double>::create({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
    if (!samples) return 1;
    numinterp::PchipInterpolator<double, double> pchip(std::move(samples).value());
    const auto value = pchip.evaluate(1.5);
    if (!value) return 2;
    // The legacy alias must refer to the same types as the new namespace.
    static_assert(std::is_same_v<numinterp::Result<double>, numina::approxima::Result<double>>);
    std::printf("legacy evaluate(1.5) = %g\n", value.value());
    return std::abs(value.value() - 2.5) < 0.5 ? 0 : 3;
}
