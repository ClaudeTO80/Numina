/**
 * @file test_spectra.cpp
 * @brief Tests of the Spectra partial-eigenproblem entry points.
 *
 * The reference of each case is the full dense LAPACK decomposition of the same
 * matrix. The symmetric cases are compared with the slice of the full spectrum that
 * the selection must return. The nonsymmetric cases check that every returned value
 * is an eigenvalue of the matrix and dominates the rest under the selection rule;
 * an index comparison would fail on complex-conjugate pairs of equal modulus.
 * Residuals, orthonormality and the error paths are checked directly.
 */
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <span>
#include <vector>

#include "numina/backend/lapack.hpp"
#include "numina/backend/spectra.hpp"

namespace {

using numina::Error;
using numina::linalg::GenSelection;
using numina::linalg::PartialEigenOptions;
using numina::linalg::PartialGeneralEigen;
using numina::linalg::PartialSymmetricEigen;
using numina::linalg::SymSelection;
using numina::matrix::DenseMatrix;
using numina::matrix::Triplet;

int checks = 0;
int failures = 0;

/// @brief Records a failed check with its location; the test continues.
#define CHECK(cond)                                                          \
    do {                                                                     \
        ++checks;                                                            \
        if (!(cond)) {                                                       \
            ++failures;                                                      \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

using Tr = Triplet<double>;

/// Random symmetric matrix. The diagonal is always present; each off-diagonal pair
/// is present with probability p and carries the same value in both triangles.
/// Returns the triplets and fills the dense copy with the same entries.
std::vector<Tr> random_symmetric(std::size_t n, double p, std::mt19937& rng,
                                 DenseMatrix<double>& dense) {
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::bernoulli_distribution keep(p);
    std::vector<Tr> t;
    CHECK(dense.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            if (i != j && !keep(rng)) continue;
            const double v = val(rng);
            dense(i, j) = v;
            dense(j, i) = v;
            t.push_back({i, j, v});
            if (i != j) t.push_back({j, i, v});
        }
    }
    return t;
}

/// Random nonsymmetric sparse matrix. The diagonal is always present.
std::vector<Tr> random_general_sparse(std::size_t n, double p, std::mt19937& rng,
                                      DenseMatrix<double>& dense) {
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    std::bernoulli_distribution keep(p);
    std::vector<Tr> t;
    CHECK(dense.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j && !keep(rng)) continue;
            const double v = val(rng);
            dense(i, j) = v;
            t.push_back({i, j, v});
        }
    }
    return t;
}

/// Random dense nonsymmetric matrix, every entry present.
void random_general_dense(std::size_t n, std::mt19937& rng, DenseMatrix<double>& dense) {
    std::uniform_real_distribution<double> val(-1.0, 1.0);
    CHECK(dense.resize(n, n).has_value());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) dense(i, j) = val(rng);
}

/// Largest absolute difference between two equal-length vectors, infinity if sizes differ.
double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
    return worst;
}

/// Max over the selected columns of |A v - lambda v| (infinity norm of the residual).
double residual_sym(const DenseMatrix<double>& A, const PartialSymmetricEigen<double>& e) {
    const std::size_t n = A.rows();
    double worst = 0.0;
    for (std::size_t c = 0; c < e.values.size(); ++c)
        for (std::size_t i = 0; i < n; ++i) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p) acc += A(i, p) * e.vectors(p, c);
            worst = std::max(worst, std::abs(acc - e.values[c] * e.vectors(i, c)));
        }
    return worst;
}

/// Max over the selected columns of |A v - lambda v| for complex eigenpairs.
double residual_gen(const DenseMatrix<double>& A, const PartialGeneralEigen<double>& e) {
    using C = std::complex<double>;
    const std::size_t n = A.rows();
    double worst = 0.0;
    for (std::size_t c = 0; c < e.values.size(); ++c)
        for (std::size_t i = 0; i < n; ++i) {
            C acc = 0.0;
            for (std::size_t p = 0; p < n; ++p) acc += A(i, p) * e.vectors(p, c);
            worst = std::max(worst, std::abs(acc - e.values[c] * e.vectors(i, c)));
        }
    return worst;
}

/// Max over (V^T V - I) entries: the departure from orthonormal columns.
double orthonormality_error(const DenseMatrix<double>& V) {
    const std::size_t n = V.rows(), k = V.cols();
    double worst = 0.0;
    for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = 0; b < k; ++b) {
            double acc = 0.0;
            for (std::size_t p = 0; p < n; ++p) acc += V(p, a) * V(p, b);
            worst = std::max(worst, std::abs(acc - (a == b ? 1.0 : 0.0)));
        }
    return worst;
}

/// Distance from lambda to the closest element of all (all = eigenvalues of A).
double distance_to_spectrum(std::complex<double> lambda,
                            const std::vector<std::complex<double>>& all) {
    double best = std::numeric_limits<double>::infinity();
    for (const auto& mu : all) best = std::min(best, std::abs(lambda - mu));
    return best;
}

/// Checks that every returned value is an eigenvalue of A, and that it is not
/// dominated by a non-selected one under the key (modulus, real part, or imaginary
/// magnitude). key_k is the k-th largest key of the whole spectrum.
void check_dominant(const std::vector<std::complex<double>>& returned,
                    const std::vector<std::complex<double>>& all, std::size_t k,
                    double (*key)(std::complex<double>), double tol, const char* label) {
    std::vector<double> keys;
    keys.reserve(all.size());
    for (const auto& mu : all) keys.push_back(key(mu));
    std::sort(keys.begin(), keys.end(), std::greater<double>());
    const double key_k = keys[k - 1];
    for (const auto& lam : returned) {
        CHECK(distance_to_spectrum(lam, all) <= tol);
        if (!(key(lam) >= key_k - tol)) {
            // Diagnostic: the selected value, its key, and the k-th key it should beat.
            std::fprintf(stderr, "  %s: lambda = (%.10g, %.10g), key %.10g < k-th key %.10g\n",
                         label, lam.real(), lam.imag(), key(lam), key_k);
        }
        CHECK(key(lam) >= key_k - tol);
    }
    std::printf("  %s: %zu values, k-th key %.6g\n", label, returned.size(), key_k);
}

double key_modulus(std::complex<double> z) { return std::abs(z); }
double key_real(std::complex<double> z) { return z.real(); }
double key_imag_magnitude(std::complex<double> z) { return std::abs(z.imag()); }

/// The k values of the ascending spectrum with largest |lambda|, ascending.
std::vector<double> top_by_magnitude(std::vector<double> all, std::size_t k) {
    std::sort(all.begin(), all.end(),
              [](double a, double b) { return std::abs(a) > std::abs(b); });
    all.resize(k);
    std::sort(all.begin(), all.end());
    return all;
}

/// The k values of the ascending spectrum with smallest |lambda|, ascending.
std::vector<double> bottom_by_magnitude(std::vector<double> all, std::size_t k) {
    std::sort(all.begin(), all.end(),
              [](double a, double b) { return std::abs(a) < std::abs(b); });
    all.resize(k);
    std::sort(all.begin(), all.end());
    return all;
}

// Symmetric sparse matrix: CSR and CSC give the same selection, and the values match
// the full dense spectrum for each selection rule.
void test_symmetric_sparse(std::mt19937& rng) {
    const std::size_t n = 120, k = 4;
    DenseMatrix<double> dense;
    const auto trip = random_symmetric(n, 0.06, rng, dense);
    auto csr = numina::matrix::SparseMatrixCSR<double>::from_triplets(n, n, trip);
    auto csc = numina::matrix::SparseMatrixCSC<double>::from_triplets(n, n, trip);
    CHECK(csr.has_value() && csc.has_value());
    if (!csr || !csc) return;

    auto full = numina::linalg::symmetric_eigenvalues<double>(dense.clone());
    CHECK(full.has_value());
    if (!full) return;
    const std::vector<double>& s = *full;  // ascending

    const double tol = 1e-9;
    struct Case {
        SymSelection sel;
        const char* name;
        std::vector<double> expected;
    };
    const std::vector<Case> cases = {
        {SymSelection::largest_magnitude, "largest_magnitude", top_by_magnitude(s, k)},
        {SymSelection::largest_algebraic, "largest_algebraic",
         std::vector<double>(s.end() - static_cast<std::ptrdiff_t>(k), s.end())},
        {SymSelection::smallest_algebraic, "smallest_algebraic",
         std::vector<double>(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(k))},
    };

    const PartialEigenOptions opt;
    for (const Case& c : cases) {
        auto r = numina::linalg::symmetric_sparse_eigen(*csr, k, c.sel, opt);
        CHECK(r.has_value());
        if (!r) continue;
        const double verr = max_abs_diff(r->values, c.expected);
        const double res = residual_sym(dense, *r);
        const double orth = orthonormality_error(r->vectors);
        CHECK(verr <= tol);
        CHECK(res <= tol);
        CHECK(orth <= tol);
        std::printf("symmetric csr %-18s value err %.2e  residual %.2e  orth %.2e\n",
                    c.name, verr, res, orth);

        auto rc = numina::linalg::symmetric_sparse_eigen(*csc, k, c.sel, opt);
        CHECK(rc.has_value());
        if (rc) CHECK(max_abs_diff(rc->values, r->values) <= tol);
    }

    // smallest_magnitude has no shift-and-invert behind it: it may converge to the right
    // values or report backend_failure, but it must never return wrong values silently.
    auto sm = numina::linalg::symmetric_sparse_eigen(*csr, k, SymSelection::smallest_magnitude, opt);
    if (sm) {
        CHECK(max_abs_diff(sm->values, bottom_by_magnitude(s, k)) <= tol);
        std::printf("symmetric csr smallest_magnitude converged\n");
    } else {
        CHECK(sm.error() == Error::backend_failure);
        std::printf("symmetric csr smallest_magnitude did not converge (backend_failure)\n");
    }
}

// Float instance: same matrix, float storage, compared with the double reference.
void test_symmetric_float(std::mt19937& rng) {
    const std::size_t n = 80, k = 3;
    DenseMatrix<double> dense;
    const auto trip = random_symmetric(n, 0.08, rng, dense);
    std::vector<Triplet<float>> tf;
    tf.reserve(trip.size());
    for (const Tr& t : trip) tf.push_back({t.row, t.col, static_cast<float>(t.value)});
    auto csr = numina::matrix::SparseMatrixCSR<float>::from_triplets(n, n, tf);
    CHECK(csr.has_value());
    if (!csr) return;

    auto full = numina::linalg::symmetric_eigenvalues<double>(dense.clone());
    CHECK(full.has_value());
    if (!full) return;
    const std::vector<double> expected = top_by_magnitude(*full, k);

    auto r = numina::linalg::symmetric_sparse_eigen(*csr, k, SymSelection::largest_magnitude);
    CHECK(r.has_value());
    if (!r) return;
    std::vector<double> got(r->values.begin(), r->values.end());
    const double verr = max_abs_diff(got, expected);
    CHECK(verr <= 1e-4);
    std::printf("symmetric float csr largest_magnitude value err %.2e\n", verr);
}

// Dense nonsymmetric matrix: the returned values are eigenvalues of A and are the k
// largest in modulus; the eigenvectors satisfy the eigen-equation.
void test_general_dense(std::mt19937& rng) {
    const std::size_t n = 40, k = 4;
    DenseMatrix<double> dense;
    random_general_dense(n, rng, dense);

    auto full = numina::linalg::general_eigenvalues<double>(dense.clone());
    CHECK(full.has_value());
    if (!full) return;

    const double tol = 1e-8;
    auto r = numina::linalg::general_dense_eigen<double>(dense, k, GenSelection::largest_magnitude);
    CHECK(r.has_value());
    if (!r) return;
    CHECK(r->values.size() == k);
    CHECK(r->vectors.rows() == n && r->vectors.cols() == k);
    check_dominant(r->values, *full, k, key_modulus, tol, "general dense largest_magnitude");
    const double res = residual_gen(dense, *r);
    CHECK(res <= tol);
    std::printf("general dense largest_magnitude residual %.2e\n", res);

    auto rr = numina::linalg::general_dense_eigen<double>(dense, k, GenSelection::largest_real);
    CHECK(rr.has_value());
    if (rr) {
        check_dominant(rr->values, *full, k, key_real, tol, "general dense largest_real");
        CHECK(residual_gen(dense, *rr) <= tol);
    }

    auto ri = numina::linalg::general_dense_eigen<double>(dense, k, GenSelection::largest_imag);
    CHECK(ri.has_value());
    if (ri) {
        check_dominant(ri->values, *full, k, key_imag_magnitude, tol, "general dense largest_imag");
        CHECK(residual_gen(dense, *ri) <= tol);
    }

    // Regression for the default subspace: on a batch of seeded random matrices the
    // default must return dominant eigenvalues. A subspace of 2k + 1 (9 here) failed
    // this check on about one matrix in eight when this test was written.
    int batch_failures = 0;
    for (unsigned seed = 1; seed <= 20; ++seed) {
        std::mt19937 batch(seed);
        DenseMatrix<double> B;
        random_general_dense(n, batch, B);
        auto fb = numina::linalg::general_eigenvalues<double>(B.clone());
        auto rb = numina::linalg::general_dense_eigen<double>(B, k, GenSelection::largest_magnitude);
        CHECK(fb.has_value() && rb.has_value());
        if (!fb || !rb) {
            ++batch_failures;
            continue;
        }
        std::vector<double> mods;
        for (const auto& z : *fb) mods.push_back(std::abs(z));
        std::sort(mods.begin(), mods.end(), std::greater<double>());
        const double kth = mods[k - 1];
        bool dominant = true;
        for (const auto& z : rb->values) {
            dominant = dominant && std::abs(z) >= kth - tol && distance_to_spectrum(z, *fb) <= tol;
        }
        if (!dominant) ++batch_failures;
    }
    CHECK(batch_failures == 0);
    std::printf("general dense default subspace: %d of 20 seeded matrices non-dominant\n",
                batch_failures);

    // Leading dimension different from n: DenseMatrix pads n = 30 to lda = 32, so this
    // case reads the matrix through the stride. With n = 40 the padding is zero and the
    // stride path would go untested.
    const std::size_t m = 30;
    DenseMatrix<double> P;
    random_general_dense(m, rng, P);
    CHECK(P.to_blas().has_value() && P.to_blas()->lda != static_cast<int>(m));
    auto fp = numina::linalg::general_eigenvalues<double>(P.clone());
    auto rp = numina::linalg::general_dense_eigen<double>(P, k, GenSelection::largest_magnitude);
    CHECK(fp.has_value() && rp.has_value());
    if (fp && rp) {
        check_dominant(rp->values, *fp, k, key_modulus, tol, "general dense padded lda largest_magnitude");
        CHECK(residual_gen(P, *rp) <= tol);
    }
}

// Sparse nonsymmetric matrix in CSR and CSC: same selected values, each checked as an
// eigenvalue of the dense copy, with small residuals.
void test_general_sparse(std::mt19937& rng) {
    const std::size_t n = 150, k = 3;
    DenseMatrix<double> dense;
    const auto trip = random_general_sparse(n, 0.04, rng, dense);
    auto csr = numina::matrix::SparseMatrixCSR<double>::from_triplets(n, n, trip);
    auto csc = numina::matrix::SparseMatrixCSC<double>::from_triplets(n, n, trip);
    CHECK(csr.has_value() && csc.has_value());
    if (!csr || !csc) return;

    auto full = numina::linalg::general_eigenvalues<double>(dense.clone());
    CHECK(full.has_value());
    if (!full) return;

    const double tol = 1e-7;
    auto r = numina::linalg::general_sparse_eigen(*csr, k, GenSelection::largest_real);
    CHECK(r.has_value());
    if (!r) return;
    check_dominant(r->values, *full, k, key_real, tol, "general sparse csr largest_real");
    const double res = residual_gen(dense, *r);
    CHECK(res <= tol);
    std::printf("general sparse csr largest_real residual %.2e\n", res);

    auto rc = numina::linalg::general_sparse_eigen(*csc, k, GenSelection::largest_real);
    CHECK(rc.has_value());
    if (rc) {
        // Both formats select by the same rule; the CSC run must dominate the same way.
        check_dominant(rc->values, *full, k, key_real, tol, "general sparse csc largest_real");
    }
}

// Error paths: every invalid input maps to the documented Error, before any solver runs.
void test_errors(std::mt19937& rng) {
    DenseMatrix<double> small;
    const auto trip = random_symmetric(10, 0.3, rng, small);
    auto csr = numina::matrix::SparseMatrixCSR<double>::from_triplets(10, 10, trip);
    CHECK(csr.has_value());
    if (!csr) return;

    const std::vector<Tr> rect_trip = {{0, 0, 1.0}, {2, 3, 2.0}};
    auto rect = numina::matrix::SparseMatrixCSR<double>::from_triplets(3, 4, rect_trip);
    CHECK(rect.has_value());
    if (!rect) return;

    const PartialEigenOptions ok;
    auto sym_rect = numina::linalg::symmetric_sparse_eigen(*rect, 1, SymSelection::largest_magnitude, ok);
    CHECK(!sym_rect.has_value() && sym_rect.error() == Error::dimension_mismatch);

    auto sym_k0 = numina::linalg::symmetric_sparse_eigen(*csr, 0, SymSelection::largest_magnitude, ok);
    CHECK(!sym_k0.has_value() && sym_k0.error() == Error::invalid_option);
    auto sym_kn = numina::linalg::symmetric_sparse_eigen(*csr, 10, SymSelection::largest_magnitude, ok);
    CHECK(!sym_kn.has_value() && sym_kn.error() == Error::invalid_option);

    PartialEigenOptions bad_ncv = ok;
    bad_ncv.ncv = 2;  // not above k = 2
    auto sym_ncv = numina::linalg::symmetric_sparse_eigen(*csr, 2, SymSelection::largest_magnitude, bad_ncv);
    CHECK(!sym_ncv.has_value() && sym_ncv.error() == Error::invalid_option);
    bad_ncv.ncv = 11;  // above n
    sym_ncv = numina::linalg::symmetric_sparse_eigen(*csr, 2, SymSelection::largest_magnitude, bad_ncv);
    CHECK(!sym_ncv.has_value() && sym_ncv.error() == Error::invalid_option);

    PartialEigenOptions bad_iter = ok;
    bad_iter.max_iters = 0;
    auto sym_it = numina::linalg::symmetric_sparse_eigen(*csr, 2, SymSelection::largest_magnitude, bad_iter);
    CHECK(!sym_it.has_value() && sym_it.error() == Error::invalid_option);

    PartialEigenOptions nan_tol = ok;
    nan_tol.tolerance = std::numeric_limits<double>::quiet_NaN();
    auto sym_nan = numina::linalg::symmetric_sparse_eigen(*csr, 2, SymSelection::largest_magnitude, nan_tol);
    CHECK(!sym_nan.has_value() && sym_nan.error() == Error::invalid_option);

    DenseMatrix<double> dense_rect;
    CHECK(dense_rect.resize(3, 4).has_value());
    auto gen_rect = numina::linalg::general_dense_eigen<double>(dense_rect, 1, GenSelection::largest_magnitude, ok);
    CHECK(!gen_rect.has_value() && gen_rect.error() == Error::dimension_mismatch);

    // The general solver needs k <= n - 2, so k = n - 1 is out of range.
    DenseMatrix<double> dense10;
    random_general_dense(10, rng, dense10);
    auto gen_big = numina::linalg::general_dense_eigen<double>(dense10, 9, GenSelection::largest_magnitude, ok);
    CHECK(!gen_big.has_value() && gen_big.error() == Error::invalid_option);
    PartialEigenOptions gen_ncv = ok;
    gen_ncv.ncv = 3;  // general needs ncv >= k + 2 = 4
    auto gen_small = numina::linalg::general_dense_eigen<double>(dense10, 2, GenSelection::largest_magnitude, gen_ncv);
    CHECK(!gen_small.has_value() && gen_small.error() == Error::invalid_option);

    std::printf("error paths: %s\n", failures == 0 ? "ok" : "see above");
}

}  // namespace

/// @brief Entry point: runs the the Spectra partial eigensolver test cases of this file.
int main() {
    std::mt19937 rng(20261218);
    test_symmetric_sparse(rng);
    test_symmetric_float(rng);
    test_general_dense(rng);
    test_general_sparse(rng);
    test_errors(rng);
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
