/**
 * @file expression.hpp
 * @brief Right-hand sides of y' = f(t, y) defined by text expressions (ExprTk).
 *
 * An ExpressionSystem is compiled from one text equation per component. It is
 * a callable with the same signature as a lambda, so every driver in
 * numina/ode/explicit_rk.hpp accepts it unchanged. The two forms are therefore
 * interchangeable: the same solver call takes either a lambda or a list of strings.
 *
 * Variables available in an equation:
 *  - t: the independent variable;
 *  - the state components, named y0, y1, ... by default or by the caller;
 *  - the parameters, given by name with their values.
 *
 * Parameter values are bound by reference to the symbol table, so
 * set_parameter() changes the value seen by the next evaluation without
 * recompiling. This is what makes parameter sweeps cheap.
 *
 * ExprTk is a third-party header-only library (MIT license) pinned in
 * 3rdParty/versions.txt. Include this header only when NUMINA_EXPRTK is on,
 * which puts exprtk.hpp on the include path.
 */
#ifndef NUMINA_ODE_EXPRESSION_HPP
#define NUMINA_ODE_EXPRESSION_HPP

#include <cstddef>
#include <expected>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "exprtk.hpp"
#include "numina/error.hpp"
#include "numina/ode/explicit_rk.hpp"

namespace numina::ode {

/**
 * @brief A system of ODEs given as text equations, callable as a right-hand side.
 *
 * Move-only: the compiled expressions keep references into shared storage that
 * is owned through a pointer, and copying would duplicate that storage.
 */
class ExpressionSystem {
public:
    /**
     * @brief Compiles one equation per component.
     *
     * @param equations Right-hand side of each component, dy_i/dt = equations[i].
     * @param state_names Names of the state components; empty means y0, y1, ...
     * @param parameters Named constants, changeable later with set_parameter().
     * @return The compiled system, or an Error:
     *  - dimension_mismatch: no equations;
     *  - invalid_option: state_names has the wrong length, or a name is repeated
     *    or collides with t or a parameter;
     *  - expression_error: an equation does not parse or uses an unknown symbol.
     */
    [[nodiscard]] static std::expected<ExpressionSystem, Error>
    compile(std::span<const std::string> equations,
            std::span<const std::string> state_names,
            const std::map<std::string, double>& parameters);

    /// @brief Evaluates dydt_i = equations[i] at (t, y). Callable as a right-hand side.
    void operator()(double t, std::span<const double> y, std::span<double> dydt);

    /// @brief Number of state components.
    [[nodiscard]] std::size_t dimension() const noexcept;

    /**
     * @brief Changes the value of a parameter used by the equations.
     * @return invalid_option if no parameter has that name.
     */
    [[nodiscard]] std::expected<void, Error> set_parameter(const std::string& name, double value);

    /// @brief Current value of a parameter, or an error if it does not exist.
    [[nodiscard]] std::expected<double, Error> parameter(const std::string& name) const;

    ExpressionSystem(ExpressionSystem&&) noexcept = default;
    ExpressionSystem& operator=(ExpressionSystem&&) noexcept = default;
    ExpressionSystem(const ExpressionSystem&) = delete;
    ExpressionSystem& operator=(const ExpressionSystem&) = delete;
    ~ExpressionSystem() = default;

private:
    struct Impl {
        double t = 0.0;
        std::vector<double> y;                       // state, sized once at compile time
        std::map<std::string, double> params;        // node-based: element addresses are stable
        exprtk::symbol_table<double> symbols;
        std::vector<exprtk::expression<double>> expr; // reserved before compiling
    };

    explicit ExpressionSystem(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

    std::unique_ptr<Impl> impl_;
};

inline std::expected<ExpressionSystem, Error>
ExpressionSystem::compile(std::span<const std::string> equations,
                          std::span<const std::string> state_names,
                          const std::map<std::string, double>& parameters) {
    const std::size_t n = equations.size();
    if (n == 0) {
        return std::unexpected(Error::dimension_mismatch);
    }
    if (!state_names.empty() && state_names.size() != n) {
        return std::unexpected(Error::invalid_option);
    }

    auto impl = std::make_unique<Impl>();
    impl->y.assign(n, 0.0);
    impl->expr.reserve(n);  // no reallocation below: expressions must not move

    // Variables are registered before compiling, so that every equation sees them.
    // add_variable fails on a repeated name, on a reserved word, and on a clash.
    if (!impl->symbols.add_variable("t", impl->t)) {
        return std::unexpected(Error::invalid_option);
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::string name = state_names.empty() ? "y" + std::to_string(i)
                                                     : std::string(state_names[i]);
        if (!impl->symbols.add_variable(name, impl->y[i])) {
            return std::unexpected(Error::invalid_option);
        }
    }
    for (const auto& [name, value] : parameters) {
        impl->params[name] = value;  // map nodes keep their address
        if (!impl->symbols.add_variable(name, impl->params[name])) {
            return std::unexpected(Error::invalid_option);
        }
    }

    exprtk::parser<double> parser;
    for (std::size_t i = 0; i < n; ++i) {
        impl->expr.emplace_back();
        impl->expr.back().register_symbol_table(impl->symbols);
        if (!parser.compile(equations[i], impl->expr.back())) {
            return std::unexpected(Error::expression_error);
        }
    }
    return ExpressionSystem(std::move(impl));
}

inline void ExpressionSystem::operator()(double t, std::span<const double> y,
                                         std::span<double> dydt) {
    impl_->t = t;
    for (std::size_t i = 0; i < impl_->y.size(); ++i) {
        impl_->y[i] = y[i];
    }
    for (std::size_t i = 0; i < impl_->expr.size(); ++i) {
        dydt[i] = impl_->expr[i].value();
    }
}

inline std::size_t ExpressionSystem::dimension() const noexcept {
    return impl_->y.size();
}

inline std::expected<void, Error> ExpressionSystem::set_parameter(const std::string& name,
                                                                  double value) {
    auto it = impl_->params.find(name);
    if (it == impl_->params.end()) {
        return std::unexpected(Error::invalid_option);
    }
    it->second = value;
    return {};
}

inline std::expected<double, Error> ExpressionSystem::parameter(const std::string& name) const {
    auto it = impl_->params.find(name);
    if (it == impl_->params.end()) {
        return std::unexpected(Error::invalid_option);
    }
    return it->second;
}

/**
 * @brief Compiles the equations and integrates them with the adaptive driver.
 *
 * Shortcut for the common case: one call from text equations to a solution.
 * The state names are y0, y1, ... unless state_names is given.
 *
 * @return The solution, or an Error from compile() or from integrate().
 *         Also dimension_mismatch when y0 does not match the number of equations.
 */
[[nodiscard]] inline std::expected<Solution, Error>
integrate_expression(std::span<const std::string> equations,
                     std::span<const std::string> state_names,
                     double t0, double tf, std::span<const double> y0,
                     const std::map<std::string, double>& parameters = {},
                     const Options& opt = {}) {
    if (y0.size() != equations.size()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    auto sys = ExpressionSystem::compile(equations, state_names, parameters);
    if (!sys) {
        return std::unexpected(sys.error());
    }
    return integrate(*sys, t0, tf, y0, opt);
}

}  // namespace numina::ode

#endif  // NUMINA_ODE_EXPRESSION_HPP
