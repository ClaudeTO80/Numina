/**
 * @file determinant.hpp
 * @brief Determinant value shared by the dense and sparse backends.
 *
 * A determinant is stored as mantissa * 10^exp10. The product of many pivots
 * overflows or underflows double long before the determinant itself does, so
 * the factors are multiplied with renormalization and the power of ten is kept
 * apart. value() converts back to double and may still overflow to inf.
 */
#ifndef NUMINA_DETERMINANT_HPP
#define NUMINA_DETERMINANT_HPP

#include <cmath>

namespace numina::linalg {

/// Backend that produced a determinant, reported so that the routing is visible.
enum class DetBackend : unsigned char {
    dense_lu,        ///< LAPACKE getrf on a dense matrix.
    sparse_umfpack,  ///< UMFPACK numeric factorization of a sparse matrix.
    sparse_cholmod,  ///< CHOLMOD Cholesky factorization of a symmetric positive definite matrix.
};

/// Determinant as mantissa * 10^exp10. Zero has mantissa 0 and exp10 0.
struct Determinant {
    double mantissa = 1.0;  ///< In magnitude in [1, 10), or 0 for a singular matrix.
    double exp10 = 0.0;     ///< Integer-valued power of ten.
    DetBackend backend = DetBackend::dense_lu; ///< Backend that computed it.

    /// @brief Multiplies by a factor and renormalizes the mantissa.
    void multiply(double x) noexcept {
        if (mantissa == 0.0) {
            return;
        }
        if (x == 0.0) {
            mantissa = 0.0;
            exp10 = 0.0;
            return;
        }
        double m = mantissa * x;
        normalize(m, exp10);
        mantissa = m;
    }

    /// @brief The determinant as a double. May overflow to inf or underflow to 0.
    [[nodiscard]] double value() const noexcept {
        return mantissa * std::pow(10.0, exp10);
    }

    /// @brief Builds a determinant from a mantissa and power of ten, normalized.
    [[nodiscard]] static Determinant from(double m, double e, DetBackend b) noexcept {
        Determinant d;
        d.backend = b;
        if (m == 0.0) {
            d.mantissa = 0.0;
            d.exp10 = 0.0;
            return d;
        }
        normalize(m, e);
        d.mantissa = m;
        d.exp10 = e;
        return d;
    }

private:
    /// @brief Moves the power of ten of m into e, so that 1 <= |m| < 10 (or m == 0).
    static void normalize(double& m, double& e) noexcept {
        if (m == 0.0 || !std::isfinite(m)) {
            return;
        }
        const double k = std::floor(std::log10(std::fabs(m)));
        m /= std::pow(10.0, k);
        e += k;
    }
};

} // namespace numina::linalg

#endif // NUMINA_DETERMINANT_HPP
