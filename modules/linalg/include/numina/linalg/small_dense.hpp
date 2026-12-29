/**
 * @file small_dense.hpp
 * @brief Dependency-free dense linear algebra for small and medium matrices.
 *
 * Provides the factorisations needed by the rank-based sampling and sensitivity
 * code of the optimisation libraries, without BLAS, LAPACK or Eigen:
 *  - cholesky():      lower factor of a symmetric positive definite matrix;
 *  - spd_inverse():   inverse of a symmetric positive definite matrix through Cholesky;
 *  - jacobi_eigen():  cyclic Jacobi eigen-decomposition of a symmetric matrix;
 *  - whiten_scores(): W = Sc * T^{-1/2}, with T the correlation of the standardised scores.
 *
 * Cost: Cholesky and inverse O(n^3); Jacobi O(n^3) per sweep, 6 to 10 sweeps in practice.
 * For large dense problems use the LAPACKE wrappers in numina/backend/lapack.hpp instead.
 */
#ifndef NUMINA_LINALG_SMALL_DENSE_HPP
#define NUMINA_LINALG_SMALL_DENSE_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace numina::linalg::small {

/**
 * @brief Dense row-major matrix of doubles, with no external dependency.
 */
class Matrix {
public:
    Matrix() = default;

    /**
     * @param rows Number of rows.
     * @param cols Number of columns.
     * @param fill Initial value of every entry.
     */
    Matrix(std::size_t rows, std::size_t cols, double fill = 0.0)
        : rows_(rows), cols_(cols), data_(rows * cols, fill) {}

    /// Number of rows.
    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    /// Number of columns.
    [[nodiscard]] std::size_t cols() const noexcept { return cols_; }

    /// Element access, no bounds check.
    double& operator()(std::size_t i, std::size_t j) noexcept { return data_[i * cols_ + j]; }
    /// Element access, no bounds check.
    double operator()(std::size_t i, std::size_t j) const noexcept { return data_[i * cols_ + j]; }

    /// Identity matrix of size n.
    [[nodiscard]] static Matrix identity(std::size_t n) {
        Matrix m(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            m(i, i) = 1.0;
        }
        return m;
    }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;
};

/**
 * @brief Matrix product a * b.
 * @throws std::invalid_argument if a.cols() != b.rows().
 */
[[nodiscard]] inline Matrix multiply(const Matrix& a, const Matrix& b) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("numina::linalg::small::multiply: inner dimensions differ");
    }
    Matrix c(a.rows(), b.cols());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j) {
                c(i, j) += aik * b(k, j);
            }
        }
    }
    return c;
}

/// Transpose of a matrix.
[[nodiscard]] inline Matrix transpose(const Matrix& a) {
    Matrix t(a.cols(), a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t j = 0; j < a.cols(); ++j) {
            t(j, i) = a(i, j);
        }
    }
    return t;
}

/**
 * @brief Cholesky factorisation A = L L^T of a symmetric matrix.
 * @param a Symmetric matrix; only the lower triangle is read.
 * @return The lower-triangular factor L, or std::nullopt when a pivot is not strictly
 *         positive and finite (the matrix is not numerically positive definite).
 * @throws std::invalid_argument if a is not square.
 */
[[nodiscard]] inline std::optional<Matrix> cholesky(const Matrix& a) {
    if (a.rows() != a.cols()) {
        throw std::invalid_argument("numina::linalg::small::cholesky: matrix is not square");
    }
    const std::size_t n = a.rows();
    Matrix l(n, n);
    for (std::size_t j = 0; j < n; ++j) {
        double pivot = a(j, j);
        for (std::size_t k = 0; k < j; ++k) {
            pivot -= l(j, k) * l(j, k);
        }
        if (!(pivot > 0.0) || !std::isfinite(pivot)) {
            return std::nullopt;
        }
        l(j, j) = std::sqrt(pivot);
        for (std::size_t i = j + 1; i < n; ++i) {
            double s = a(i, j);
            for (std::size_t k = 0; k < j; ++k) {
                s -= l(i, k) * l(j, k);
            }
            l(i, j) = s / l(j, j);
        }
    }
    return l;
}

/**
 * @brief Inverse of a symmetric positive definite matrix, computed through Cholesky.
 * @return The inverse, or std::nullopt if the matrix is not numerically positive definite.
 */
[[nodiscard]] inline std::optional<Matrix> spd_inverse(const Matrix& a) {
    auto lo = cholesky(a);
    if (!lo) {
        return std::nullopt;
    }
    const Matrix& l = *lo;
    const std::size_t n = a.rows();
    Matrix inv(n, n);
    // Solve L y = e_c (forward) and L^T x = y (backward) for every column c of the identity.
    for (std::size_t c = 0; c < n; ++c) {
        std::vector<double> y(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            double s = (i == c) ? 1.0 : 0.0;
            for (std::size_t k = 0; k < i; ++k) {
                s -= l(i, k) * y[k];
            }
            y[i] = s / l(i, i);
        }
        for (std::size_t ii = n; ii-- > 0;) {
            double s = y[ii];
            for (std::size_t k = ii + 1; k < n; ++k) {
                s -= l(k, ii) * inv(k, c);
            }
            inv(ii, c) = s / l(ii, ii);
        }
    }
    return inv;
}

/**
 * @brief Eigen-decomposition of a symmetric matrix: A = V diag(values) V^T.
 */
struct EigenDecomposition {
    std::vector<double> values; ///< Eigenvalues, in the order of the columns of vectors.
    Matrix vectors;             ///< Orthonormal eigenvectors stored as columns.
};

/**
 * @brief Cyclic Jacobi eigen-decomposition of a symmetric matrix.
 * @details Each sweep applies a Givens rotation to every off-diagonal pair (p, q). The loop stops
 *          when the off-diagonal Frobenius norm is negligible relative to the matrix norm, or after
 *          max_sweeps sweeps.
 * @param input Symmetric matrix, copied.
 * @param max_sweeps Upper bound on the number of sweeps.
 * @return Eigenvalues and eigenvectors.
 * @throws std::invalid_argument if input is not square.
 */
[[nodiscard]] inline EigenDecomposition jacobi_eigen(Matrix input, int max_sweeps = 100) {
    if (input.rows() != input.cols()) {
        throw std::invalid_argument("numina::linalg::small::jacobi_eigen: matrix is not square");
    }
    const std::size_t n = input.rows();
    Matrix v = Matrix::identity(n);

    double norm_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            norm_sq += input(i, j) * input(i, j);
        }
    }

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_sq = 0.0;
        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                off_sq += input(p, q) * input(p, q);
            }
        }
        if (off_sq <= 1e-30 * (norm_sq + 1e-300)) {
            break;
        }

        for (std::size_t p = 0; p < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = input(p, q);
                if (apq == 0.0) {
                    continue;
                }
                // Angle that annihilates input(p, q); stable form of the Numerical Recipes rotation.
                const double theta = (input(q, q) - input(p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;

                // input <- P^T input P, P = rotation on the (p, q) plane.
                for (std::size_t k = 0; k < n; ++k) {
                    const double akp = input(k, p);
                    const double akq = input(k, q);
                    input(k, p) = c * akp - s * akq;
                    input(k, q) = s * akp + c * akq;
                }
                for (std::size_t k = 0; k < n; ++k) {
                    const double apk = input(p, k);
                    const double aqk = input(q, k);
                    input(p, k) = c * apk - s * aqk;
                    input(q, k) = s * apk + c * aqk;
                }
                input(p, q) = 0.0;
                input(q, p) = 0.0;

                // v <- v P accumulates the eigenvectors.
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = v(k, p);
                    const double vkq = v(k, q);
                    v(k, p) = c * vkp - s * vkq;
                    v(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }

    EigenDecomposition out;
    out.values.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.values[i] = input(i, i);
    }
    out.vectors = std::move(v);
    return out;
}

/**
 * @brief Result of whiten_scores(): the whitened matrix and the path taken.
 */
struct WhitenResult {
    Matrix w;                  ///< Whitened scores, same shape as the input.
    bool used_cholesky = false; ///< True when the fast path was taken (n > d and T positive definite).
    std::size_t clipped = 0;    ///< Eigenvalues raised to eps_floor on the fallback path.
};

/**
 * @brief Whitens the columns of a score matrix.
 * @details Centres and standardises every column of s, builds the correlation matrix
 *          T = Sc^T Sc / (n - 1) + jitter * I, then:
 *          - fast path (n > d and Cholesky succeeds): W = Sc L^{-T}, T = L L^T, by forward
 *            substitution row by row, so no inverse is formed;
 *          - fallback: T = V Lambda V^T, eigenvalues clipped from below at eps_floor, W = Sc V Lambda^{-1/2} V^T.
 *          When n <= d, T has rank at most n - 1 and no W satisfies W^T W = (n - 1) I. The fallback then
 *          returns the projection onto the span of the samples; the caller must check n > d.
 * @param s Score matrix, n rows (samples) by d columns (variables), n >= 2.
 * @param jitter Diagonal regulariser added to T.
 * @param eps_floor Lower clip for the eigenvalues on the fallback path.
 * @return Whitened matrix and diagnostics.
 * @throws std::invalid_argument if s has fewer than two rows.
 */
[[nodiscard]] inline WhitenResult whiten_scores(const Matrix& s, double jitter = 1e-10, double eps_floor = 1e-6) {
    const std::size_t n = s.rows();
    const std::size_t d = s.cols();
    if (n < 2) {
        throw std::invalid_argument("numina::linalg::small::whiten_scores: at least two samples are required");
    }

    Matrix sc(n, d);
    for (std::size_t j = 0; j < d; ++j) {
        double mean = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            mean += s(i, j);
        }
        mean /= static_cast<double>(n);

        double var = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            var += (s(i, j) - mean) * (s(i, j) - mean);
        }
        const double sd = std::sqrt(var / static_cast<double>(n - 1));
        for (std::size_t i = 0; i < n; ++i) {
            sc(i, j) = sd > 0.0 ? (s(i, j) - mean) / sd : (s(i, j) - mean);
        }
    }

    Matrix t = multiply(transpose(sc), sc);
    for (std::size_t i = 0; i < d; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            t(i, j) /= static_cast<double>(n - 1);
        }
        t(i, i) += jitter;
    }

    WhitenResult out;
    if (n > d) {
        if (auto l = cholesky(t)) {
            out.w = Matrix(n, d);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t r = 0; r < d; ++r) {
                    double acc = sc(i, r);
                    for (std::size_t k = 0; k < r; ++k) {
                        acc -= (*l)(r, k) * out.w(i, k);
                    }
                    out.w(i, r) = acc / (*l)(r, r);
                }
            }
            out.used_cholesky = true;
            return out;
        }
    }

    const EigenDecomposition eig = jacobi_eigen(t);
    Matrix inv_sqrt(d, d);
    for (std::size_t k = 0; k < d; ++k) {
        double lambda = eig.values[k];
        if (lambda < eps_floor) {
            lambda = eps_floor;
            ++out.clipped;
        }
        const double f = 1.0 / std::sqrt(lambda);
        for (std::size_t i = 0; i < d; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                inv_sqrt(i, j) += f * eig.vectors(i, k) * eig.vectors(j, k);
            }
        }
    }
    out.w = multiply(sc, inv_sqrt);
    return out;
}

} // namespace numina::linalg::small

#endif // NUMINA_LINALG_SMALL_DENSE_HPP
