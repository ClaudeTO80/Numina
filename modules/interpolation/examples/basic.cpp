/**
 * @file basic.cpp
 * @brief Minimal example: builds a linear interpolant from three samples and evaluates it.
 */
#include <approxima/approxima.hpp>
#include <iostream>
#include <vector>

/// @brief Entry point: runs the linear interpolation example.
int main() {
    using namespace numina::approxima;
    auto data=SampleSet<double,double>::create({0.0,1.0,2.0},{0.0,1.0,4.0});
    if(!data) { std::cerr << data.error().message << '\n'; return 1; }
    LinearInterpolator<double,double> linear(std::move(data).value());
    auto y=linear.evaluate(1.5);
    if(!y) { std::cerr << y.error().message << '\n'; return 1; }
    std::cout << "Linear interpolation at 1.5 = " << y.value() << '\n';
    return 0;
}
