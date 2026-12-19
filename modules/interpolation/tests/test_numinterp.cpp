/**
 * @file test_numinterp.cpp
 * @brief Tests the deprecated numinterp names, checking they still resolve to the approxima API.
 */
#include <approxima/approxima.hpp>
#include <cassert>
#include <cmath>
#include <array>
#include <vector>

/// @brief Two-dimensional vector, used as a sample value that supports the arithmetic the interpolators need.
struct Vec2 {
    /// @brief First component.
    double x;
    /// @brief Second component.
    double y;
    /// @brief Builds a vector from its two components.
    Vec2(double x_, double y_) : x(x_), y(y_) {}
    /// @brief Component-wise sum of two vectors.
    friend Vec2 operator+(const Vec2& a, const Vec2& b) { return {a.x+b.x, a.y+b.y}; }
    /// @brief Component-wise difference of two vectors.
    friend Vec2 operator-(const Vec2& a, const Vec2& b) { return {a.x-b.x, a.y-b.y}; }
    /// @brief Scales a vector by a scalar.
    friend Vec2 operator*(const Vec2& a, double s) { return {a.x*s, a.y*s}; }
    /// @brief Divides a vector by a scalar.
    friend Vec2 operator/(const Vec2& a, double s) { return {a.x/s, a.y/s}; }
};

static_assert(numina::approxima::Interpolator<numina::approxima::LinearInterpolator<double,double>, double, double>);
static_assert(numina::approxima::Interpolator<numina::approxima::BarycentricLagrange<double,double>, double, double>);
static_assert(numina::approxima::Interpolator<numina::approxima::NewtonInterpolator<double,double>, double, double>);
static_assert(numina::approxima::Interpolator<numina::approxima::PchipInterpolator<double,double>, double, double>);
static_assert(numina::approxima::Interpolator<numina::approxima::AkimaInterpolator<double,double>, double, double>);
static_assert(numina::approxima::Interpolator<numina::approxima::CubicSpline<double,double>, double, double>);
static_assert(numina::approxima::DifferentiableInterpolator<numina::approxima::LinearInterpolator<double,double>, double>);
static_assert(numina::approxima::TwiceDifferentiableInterpolator<numina::approxima::CubicSpline<double,double>, double>);
static_assert(numina::approxima::IntegrableInterpolator<numina::approxima::LinearInterpolator<double,double>, double>);
static_assert(numina::approxima::IntegrableInterpolator<numina::approxima::CubicSpline<double,double>, double>);
static_assert(numina::approxima::IntegrableInterpolator<numina::approxima::AkimaInterpolator<double,double>, double>);
static_assert(numina::approxima::IntegrableInterpolator<numina::approxima::PchipInterpolator<double,double>, double>);

/// @brief Entry point: runs the numinterp compatibility test cases of this file.
int main() {
    using namespace numina::approxima;
    auto s=SampleSet<double,double>::create({0,1,2},{0,1,4}); assert(s);
    LinearInterpolator<double,double> l(std::move(s).value());
    auto v=l.evaluate(1.5); assert(v && std::abs(v.value()-2.5)<1e-12);
    auto generic_value=interpolate(l,1.5); assert(generic_value && std::abs(generic_value.value()-2.5)<1e-12);
    auto generic_slope=differentiate(l,1.5); assert(generic_slope && std::abs(generic_slope.value()-3.0)<1e-12);
    auto linear_area=integrate(l,0.0,2.0); assert(linear_area && std::abs(linear_area.value()-3.0)<1e-12);
    auto linear_area_reverse=integrate(l,2.0,0.0); assert(linear_area_reverse && std::abs(linear_area_reverse.value()+3.0)<1e-12);
    auto s2=SampleSet<double,double>::create({0,1,2},{0,1,4}); assert(s2);
    BarycentricLagrange<double,double> p(std::move(s2).value());
    auto pv=p.evaluate(1.5); assert(pv && std::abs(pv.value()-2.25)<1e-11);
    using Axes=GridND<double,2,double>::axes_type;
    auto g=GridND<double,2,double>::create(Axes{{{0,1},{0,1}}},{0,1,2,3}); assert(g);
    MultilinearInterpolator<double,2,double> m(std::move(g).value());
    auto mv=m.evaluate(std::array<double,2>{0.5,0.5});
    assert(mv && std::abs(mv.value()-1.5)<1e-12);

    auto s3=SampleSet<double,double>::create({0,1,2},{0,1,4}); assert(s3);
    NewtonInterpolator<double,double> n(std::move(s3).value());
    auto nv=n.evaluate(1.5); assert(nv && std::abs(nv.value()-2.25)<1e-12);
    auto nd=n.derivative(1.5); assert(nd && std::abs(nd.value()-3.0)<1e-12);

    auto s4=SampleSet<double,double>::create({0,1,2},{0,1,4}); assert(s4);
    auto spline_result=CubicSpline<double,double>::create(
        std::move(s4).value(), SplineBoundary::natural);
    assert(spline_result);
    auto spline=std::move(spline_result).value();
    auto sv=spline.evaluate(1.5); assert(sv && std::abs(sv.value()-2.3125)<1e-12);
    auto sd=spline.derivative(1.5); assert(sd && std::abs(sd.value()-3.125)<1e-12);
    auto sdd=spline.second_derivative(0.0); assert(sdd && std::abs(sdd.value())<1e-12);
    auto spline_area=integrate(spline,0.0,2.0); assert(spline_area && std::abs(spline_area.value()-2.75)<1e-12);
    auto spline_partial=integrate(spline,0.5,1.5); assert(spline_partial && std::isfinite(spline_partial.value()));

    // Not-a-knot reproduces a cubic polynomial (its natural boundary model).
    auto nak_data = SampleSet<double,double>::create(
        {-1.0, 0.0, 1.0, 2.0, 3.0}, {-4.0, 2.0, 4.0, 8.0, 20.0});
    assert(nak_data);
    auto nak_result = CubicSpline<double,double>::create(
        std::move(nak_data).value(), SplineBoundary::not_a_knot);
    assert(nak_result);
    auto nak = std::move(nak_result).value();
    for (int k = -10; k <= 30; ++k) {
        const double x = static_cast<double>(k) / 10.0;
        const double expected = x*x*x - 2.0*x*x + 3.0*x + 2.0;
        auto value = nak.evaluate(x);
        assert(value && std::abs(value.value() - expected) < 1e-10);
    }

    // Periodic spline: matching endpoint values and periodic first/second derivatives.
    std::vector<double> periodic_x{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0};
    std::vector<double> periodic_y;
    for (double x : periodic_x) periodic_y.push_back(std::sin(0.5 * 3.14159265358979323846 * x));
    periodic_y.back() = periodic_y.front();
    auto periodic_data = SampleSet<double,double>::create(periodic_x, periodic_y);
    assert(periodic_data);
    auto periodic_result = CubicSpline<double,double>::create(
        std::move(periodic_data).value(), SplineBoundary::periodic);
    assert(periodic_result);
    auto periodic = std::move(periodic_result).value();
    auto p_left = periodic.derivative(0.0);
    auto p_right = periodic.derivative(4.0);
    auto pp_left = periodic.second_derivative(0.0);
    auto pp_right = periodic.second_derivative(4.0);
    assert(p_left && p_right && std::abs(p_left.value()-p_right.value()) < 1e-10);
    assert(pp_left && pp_right && std::abs(pp_left.value()-pp_right.value()) < 1e-10);
    auto invalid_periodic = SampleSet<double,double>::create({0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 0.0, 1.0});
    assert(invalid_periodic);
    auto invalid_periodic_result = CubicSpline<double,double>::create(
        std::move(invalid_periodic).value(), SplineBoundary::periodic);
    assert(!invalid_periodic_result);

    auto s5=SampleSet<double,double>::create({0,1,2},{0,1,4}); assert(s5);
    auto clamped_result=CubicSpline<double,double>::create(
        std::move(s5).value(), SplineBoundary::clamped, 0.0, 4.0);
    assert(clamped_result);
    auto clamped=std::move(clamped_result).value();
    auto cv=clamped.evaluate(1.5); assert(cv && std::abs(cv.value()-2.25)<1e-12);
    auto cd=clamped.derivative(1.5); assert(cd && std::abs(cd.value()-3.0)<1e-12);
    auto c0=clamped.derivative(0.0); assert(c0 && std::abs(c0.value())<1e-12);
    auto c2=clamped.derivative(2.0); assert(c2 && std::abs(c2.value()-4.0)<1e-12);

    std::vector<Vec2> vector_values;
    vector_values.emplace_back(0.0, 0.0);
    vector_values.emplace_back(1.0, 2.0);
    vector_values.emplace_back(4.0, 8.0);
    auto vector_data=SampleSet<double,Vec2>::create({0,1,2}, std::move(vector_values));
    assert(vector_data);
    NewtonInterpolator<double,Vec2> vector_newton(std::move(vector_data).value());
    auto vector_value=vector_newton.evaluate(1.5);
    assert(vector_value && std::abs(vector_value.value().x-2.25)<1e-12);
    assert(std::abs(vector_value.value().y-4.5)<1e-12);

    // PCHIP preserves monotonicity and interpolates every supplied sample.
    auto monotone_data = SampleSet<double,double>::create(
        {0.0, 1.0, 2.0, 3.0}, {0.0, 1.0, 1.5, 2.0});
    assert(monotone_data);
    PchipInterpolator<double,double> pchip(std::move(monotone_data).value());
    double previous = -1.0;
    for (int k = 0; k <= 300; ++k) {
        const double x = static_cast<double>(k) / 100.0;
        auto y = pchip.evaluate(x);
        assert(y);
        assert(y.value() >= previous - 1e-12);
        previous = y.value();
    }
    for (const auto& sample : pchip.data().samples()) {
        auto y = pchip.evaluate(sample.x);
        assert(y && std::abs(y.value() - sample.y) < 1e-12);
    }
    auto pchip_area = integrate(pchip, 0.0, 3.0);
    assert(pchip_area && std::abs(pchip_area.value() - 3.5625) < 1e-10);
    auto pchip_area_reverse = integrate(pchip, 3.0, 0.0);
    assert(pchip_area_reverse && std::abs(pchip_area.value()+pchip_area_reverse.value()) < 1e-12);
    auto pchip_d = pchip.derivative(1.0);
    assert(pchip_d && std::isfinite(pchip_d.value()));

    auto two_point_data = SampleSet<double,double>::create({0.0, 2.0}, {1.0, 5.0});
    assert(two_point_data);
    PchipInterpolator<double,double> two_point(std::move(two_point_data).value());
    auto two_point_mid = two_point.evaluate(1.0);
    assert(two_point_mid && std::abs(two_point_mid.value() - 3.0) < 1e-12);

    auto decreasing_data = SampleSet<double,double>::create(
        {0.0, 1.0, 2.0, 3.0}, {3.0, 2.0, 1.0, 0.0});
    assert(decreasing_data);
    PchipInterpolator<double,double> decreasing(std::move(decreasing_data).value());
    previous = 4.0;
    for (int k = 0; k <= 300; ++k) {
        auto y = decreasing.evaluate(static_cast<double>(k) / 100.0);
        assert(y && y.value() <= previous + 1e-12);
        previous = y.value();
    }

    auto clamp_data = SampleSet<double,double>::create({0.0, 1.0}, {2.0, 4.0});
    assert(clamp_data);
    PchipInterpolator<double,double> clamped_pchip(
        std::move(clamp_data).value(), EvaluationOptions{Extrapolation::clamp});
    auto clamp_value = clamped_pchip.evaluate(-1.0);
    auto clamp_derivative = clamped_pchip.derivative(-1.0);
    assert(clamp_value && std::abs(clamp_value.value() - 2.0) < 1e-12);
    assert(clamp_derivative && std::abs(clamp_derivative.value()) < 1e-12);

    // Akima interpolation reproduces linear data, interpolates every node,
    // and exposes consistent first/second derivatives.
    auto akima_linear_data = SampleSet<double,double>::create(
        {0.0, 1.0, 2.0, 3.0, 4.0}, {1.0, 3.0, 5.0, 7.0, 9.0});
    assert(akima_linear_data);
    AkimaInterpolator<double,double> akima_linear(std::move(akima_linear_data).value());
    for (int k = 0; k <= 40; ++k) {
        const double x = static_cast<double>(k) / 10.0;
        auto y = akima_linear.evaluate(x);
        auto d = akima_linear.derivative(x);
        auto dd = akima_linear.second_derivative(x);
        assert(y && std::abs(y.value() - (1.0 + 2.0*x)) < 1e-11);
        assert(d && std::abs(d.value() - 2.0) < 1e-11);
        assert(dd && std::abs(dd.value()) < 1e-11);
    }

    auto akima_data = SampleSet<double,double>::create(
        {0.0, 0.7, 1.8, 2.6, 4.0}, {0.0, 0.5, 1.7, 1.9, 3.2});
    assert(akima_data);
    AkimaInterpolator<double,double> akima(std::move(akima_data).value());
    for (const auto& sample : akima.data().samples()) {
        auto y = akima.evaluate(sample.x);
        assert(y && std::abs(y.value() - sample.y) < 1e-12);
    }
    auto akima_area = integrate(akima, 0.0, 4.0);
    assert(akima_area && std::isfinite(akima_area.value()));
    auto akima_area_reverse = integrate(akima, 4.0, 0.0);
    assert(akima_area_reverse && std::abs(akima_area.value()+akima_area_reverse.value()) < 1e-12);
    auto akima_d = akima.derivative(1.2);
    auto akima_dd = akima.second_derivative(1.2);
    assert(akima_d && std::isfinite(akima_d.value()));
    assert(akima_dd && std::isfinite(akima_dd.value()));

    auto akima_two_data = SampleSet<double,double>::create({0.0, 2.0}, {1.0, 5.0});
    assert(akima_two_data);
    AkimaInterpolator<double,double> akima_two(std::move(akima_two_data).value());
    auto akima_two_mid = akima_two.evaluate(1.0);
    assert(akima_two_mid && std::abs(akima_two_mid.value() - 3.0) < 1e-12);

    auto akima_clamp_data = SampleSet<double,double>::create({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
    assert(akima_clamp_data);
    AkimaInterpolator<double,double> akima_clamped(
        std::move(akima_clamp_data).value(), EvaluationOptions{Extrapolation::clamp});
    auto akima_clamp_value = akima_clamped.evaluate(-1.0);
    auto akima_clamp_derivative = akima_clamped.derivative(-1.0);
    assert(akima_clamp_value && std::abs(akima_clamp_value.value()) < 1e-12);
    assert(akima_clamp_derivative && std::abs(akima_clamp_derivative.value()) < 1e-12);

    auto extrap_data = SampleSet<double,double>::create({0.0, 1.0}, {2.0, 4.0});
    assert(extrap_data);
    PchipInterpolator<double,double> extrapolated_pchip(
        std::move(extrap_data).value(), EvaluationOptions{Extrapolation::linear});
    auto extrap_value = extrapolated_pchip.evaluate(-1.0);
    assert(extrap_value && std::abs(extrap_value.value() - 0.0) < 1e-12);
    auto extrap_area = integrate(extrapolated_pchip, -1.0, 3.0);
    assert(extrap_area && std::isfinite(extrap_area.value()));

    auto reject_data = SampleSet<double,double>::create({0.0, 1.0}, {0.0, 1.0});
    assert(reject_data);
    PchipInterpolator<double,double> reject_pchip(std::move(reject_data).value());
    auto rejected_area = integrate(reject_pchip, -1.0, 1.0);
    assert(!rejected_area);
}
