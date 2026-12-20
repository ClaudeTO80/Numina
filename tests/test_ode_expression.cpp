/**
 * @file test_ode_expression.cpp
 * @brief Tests of text-equation right-hand sides (numina/ode/expression.hpp).
 *
 * Checks that an ExpressionSystem behaves as a lambda: the same solver call
 * gives the same numbers, parameters change without recompiling, and
 * malformed input is reported with the expected Error.
 */
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <string>
#include <vector>

#include "numina/ode/expression.hpp"

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

// Two solutions agree componentwise within tol and have the same shape.
bool same_solution(const numina::ode::Solution& a, const numina::ode::Solution& b, double tol) {
    if (a.t.size() != b.t.size() || a.y.size() != b.y.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.y.size(); ++i) {
        if (std::abs(a.y[i] - b.y[i]) > tol) {
            return false;
        }
    }
    return true;
}

void test_lambda_equivalence() {
    using namespace numina::ode;
    // y' = -y on [0, 2]: the lambda and the text equation must produce the same run.
    const double y0[1] = {1.0};
    auto lam = [](double, std::span<const double> y, std::span<double> dy) { dy[0] = -y[0]; };
    const std::vector<std::string> eq = {"-y0"};
    auto text = integrate_expression(eq, {}, 0.0, 2.0, y0);
    auto ref = integrate(lam, 0.0, 2.0, y0);
    check(text.has_value() && ref.has_value(), "equivalence: both runs succeed");
    if (text && ref) {
        check(same_solution(*text, *ref, 0.0), "equivalence: scalar decay matches the lambda bitwise");
        check(text->stats.evaluations == ref->stats.evaluations,
              "equivalence: same number of evaluations");
    }

    // Harmonic oscillator as a system: y0' = y1, y1' = -y0.
    const double z0[2] = {1.0, 0.0};
    auto lam2 = [](double, std::span<const double> y, std::span<double> dy) {
        dy[0] = y[1];
        dy[1] = -y[0];
    };
    const std::vector<std::string> eq2 = {"y1", "-y0"};
    auto text2 = integrate_expression(eq2, {}, 0.0, 6.0, z0);
    auto ref2 = integrate(lam2, 0.0, 6.0, z0);
    check(text2.has_value() && ref2.has_value(), "equivalence: oscillator runs succeed");
    if (text2 && ref2) {
        check(same_solution(*text2, *ref2, 0.0), "equivalence: oscillator matches the lambda bitwise");
    }
}

void test_time_dependence() {
    using namespace numina::ode;
    // y' = cos(t), y(0) = 0: exact y(t) = sin(t). Checks that t is visible to the equation.
    const double y0[1] = {0.0};
    const std::vector<std::string> eq = {"cos(t)"};
    auto sol = integrate_expression(eq, {}, 0.0, std::numbers::pi / 2.0, y0);
    check(sol.has_value(), "time: run succeeds");
    if (sol) {
        check(std::abs(sol->y.back() - 1.0) < 1e-7, "time: y(pi/2) = sin(pi/2) = 1");
    }
}

void test_parameters() {
    using namespace numina::ode;
    // y' = -k*y0 with k set through the parameter map. Each k must give e^{-k}.
    auto sys = ExpressionSystem::compile(std::vector<std::string>{"-k*y0"}, {}, {{"k", 1.0}});
    check(sys.has_value(), "parameters: compiles");
    if (!sys) {
        return;
    }
    const double y0[1] = {1.0};
    Options opt;
    opt.rtol = 1e-9;
    opt.atol = 1e-12;
    for (double k : {0.5, 1.0, 2.0, 3.0}) {
        check(sys->set_parameter("k", k).has_value(), "parameters: set_parameter accepts k");
        auto sol = integrate(*sys, 0.0, 1.0, y0, opt);
        const bool ok = sol.has_value() && std::abs(sol->y.back() - std::exp(-k)) < 1e-6;
        check(ok, "parameters: sweep gives exp(-k) without recompiling");
    }
    auto k_now = sys->parameter("k");
    check(k_now.has_value() && *k_now == 3.0, "parameters: current value is read back");

    auto missing = sys->set_parameter("nope", 1.0);
    check(!missing && missing.error() == numina::Error::invalid_option,
          "parameters: unknown name is rejected");
}

void test_custom_state_names() {
    using namespace numina::ode;
    // Equations written with the caller's names instead of y0, y1.
    const std::vector<std::string> names = {"x", "v"};
    const std::vector<std::string> eq = {"v", "-x"};
    const double z0[2] = {1.0, 0.0};
    auto sol = integrate_expression(eq, names, 0.0, 1.0, z0);
    check(sol.has_value(), "names: custom state names compile and run");
    if (sol) {
        check(std::abs(sol->y[sol->dimension * (sol->t.size() - 1)] - std::cos(1.0)) < 1e-6,
              "names: first component equals cos(1)");
    }
}

void test_move_semantics() {
    using namespace numina::ode;
    auto sys = ExpressionSystem::compile(std::vector<std::string>{"-y0"}, {}, {});
    check(sys.has_value(), "move: compiles");
    if (!sys) {
        return;
    }
    ExpressionSystem moved = std::move(*sys);
    const double y[1] = {2.0};
    double dy[1] = {0.0};
    moved(0.0, y, dy);
    check(dy[0] == -2.0, "move: moved system still evaluates");
    check(moved.dimension() == 1, "move: dimension preserved");
}

void test_errors() {
    using namespace numina::ode;
    const double y0[1] = {1.0};

    auto empty = ExpressionSystem::compile(std::span<const std::string>{}, {}, {});
    check(!empty && empty.error() == numina::Error::dimension_mismatch, "error: no equations");

    auto unknown = ExpressionSystem::compile(std::vector<std::string>{"-zz*y0"}, {}, {});
    check(!unknown && unknown.error() == numina::Error::expression_error,
          "error: unknown symbol is an expression_error");

    auto syntax = ExpressionSystem::compile(std::vector<std::string>{"-y0 +* 2"}, {}, {});
    check(!syntax && syntax.error() == numina::Error::expression_error,
          "error: syntax error is an expression_error");

    const std::vector<std::string> one = {"-y0"};
    const std::vector<std::string> two_names = {"a", "b"};
    auto bad_names = ExpressionSystem::compile(one, two_names, {});
    check(!bad_names && bad_names.error() == numina::Error::invalid_option,
          "error: state name count differs from equation count");

    auto t_clash = ExpressionSystem::compile(one, {}, {{"t", 1.0}});
    check(!t_clash && t_clash.error() == numina::Error::invalid_option,
          "error: parameter named t clashes with the time variable");

    auto y_clash = ExpressionSystem::compile(one, {}, {{"y0", 1.0}});
    check(!y_clash && y_clash.error() == numina::Error::invalid_option,
          "error: parameter named like a state component clashes");

    auto mismatch = integrate_expression(one, {}, 0.0, 1.0, std::vector<double>{1.0, 2.0});
    check(!mismatch && mismatch.error() == numina::Error::dimension_mismatch,
          "error: y0 length differs from the number of equations");

    auto bad_text = integrate_expression(std::vector<std::string>{"sqrt(-"}, {}, 0.0, 1.0, y0);
    check(!bad_text && bad_text.error() == numina::Error::expression_error,
          "error: integrate_expression reports compile errors");
}

}  // namespace

int main() {
    test_lambda_equivalence();
    test_time_dependence();
    test_parameters();
    test_custom_state_names();
    test_move_semantics();
    test_errors();
    std::printf("%d/%d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}
