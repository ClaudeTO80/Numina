/**
 * @file lapack.hpp
 * @brief Dense factorizations, eigenproblems and singular value decomposition on Numina storage, executed by LAPACKE.
 *
 * Factorizations overwrite their input, so they take the matrix by value and
 * consume it: the caller passes std::move(A) to factor in place, or A.clone()
 * to keep a copy. No hidden copy is made. The buffer of the consumed matrix
 * becomes the factor, so the factorization occupies the same memory as the
 * input, with the padded leading dimension unchanged.
 *
 * Elements are float or double, or std::complex of either for the eigenproblems
 * and the Schur form (general_eigen, general_eigenvalues and complex_schur).
 * LP64 only, as for blas.hpp.
 *
 * Failure mapping:
 *   - non-square input                  -> dimension_mismatch
 *   - LU with an exactly zero pivot     -> singular_matrix
 *   - Cholesky of a non-SPD matrix      -> backend_failure
 *   - eigen solver not converging       -> backend_failure
 *   - eigenvalue index range invalid    -> invalid_option (first > last, or last >= n)
 *   - eigenvalue interval invalid       -> invalid_option (vl >= vu, or a NaN bound)
 *   - QR least squares, m < n           -> dimension_mismatch
 *   - QR least squares, rank deficient  -> rank_deficient (see QRFactorization)
 */
#ifndef NUMINA_BACKEND_LAPACK_HPP
#define NUMINA_BACKEND_LAPACK_HPP

// LAPACKE's complex types. The reference lapack.h picks the C99 _Complex type when
// compiled as C++, which -Wpedantic rejects. As the header documents, the C++ type
// is chosen here instead: std::complex has the layout of the C type, and LAPACKE
// then takes the element pointers of the matrices directly. Must come before lapacke.h.
#include <complex>
/// LAPACKE element type for single-precision complex data, std::complex<float> here.
#ifndef lapack_complex_float
#define lapack_complex_float std::complex<float>
#endif
/// LAPACKE element type for double-precision complex data, std::complex<double> here.
#ifndef lapack_complex_double
#define lapack_complex_double std::complex<double>
#endif
#include <lapacke.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <expected>
#include <limits>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "numina/determinant.hpp"
#include "numina/dense_matrix.hpp"
#include "numina/error.hpp"

namespace numina::linalg {

static_assert(sizeof(lapack_int) == sizeof(matrix::blas_int),
              "numina::linalg LAPACK wrappers require lapack_int and matrix::blas_int of the same size");

namespace detail {

// One overload per precision. Each forwards to the LAPACKE routine of the same
// precision, with column-major layout, which is the Numina storage order.

inline lapack_int lapacke_getrf(lapack_int m, lapack_int n, double* a, lapack_int lda,
                                lapack_int* ipiv) {
    return LAPACKE_dgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv);
}
inline lapack_int lapacke_getrf(lapack_int m, lapack_int n, float* a, lapack_int lda,
                                lapack_int* ipiv) {
    return LAPACKE_sgetrf(LAPACK_COL_MAJOR, m, n, a, lda, ipiv);
}

inline lapack_int lapacke_getrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, const lapack_int* ipiv, double* b,
                                lapack_int ldb) {
    return LAPACKE_dgetrs(LAPACK_COL_MAJOR, 'N', n, nrhs, a, lda, ipiv, b, ldb);
}
inline lapack_int lapacke_getrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, const lapack_int* ipiv, float* b,
                                lapack_int ldb) {
    return LAPACKE_sgetrs(LAPACK_COL_MAJOR, 'N', n, nrhs, a, lda, ipiv, b, ldb);
}

inline lapack_int lapacke_potrf(lapack_int n, double* a, lapack_int lda) {
    return LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, a, lda);
}
inline lapack_int lapacke_potrf(lapack_int n, float* a, lapack_int lda) {
    return LAPACKE_spotrf(LAPACK_COL_MAJOR, 'L', n, a, lda);
}

inline lapack_int lapacke_potrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, double* b, lapack_int ldb) {
    return LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'L', n, nrhs, a, lda, b, ldb);
}
inline lapack_int lapacke_potrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, float* b, lapack_int ldb) {
    return LAPACKE_spotrs(LAPACK_COL_MAJOR, 'L', n, nrhs, a, lda, b, ldb);
}

// Symmetric eigensolvers. jobz is 'V' (values and vectors) or 'N' (values only).
// Both read the lower triangle. syevd is divide-and-conquer, syev is QR iteration.
inline lapack_int lapacke_syevd(char jobz, lapack_int n, double* a, lapack_int lda,
                                double* w) {
    return LAPACKE_dsyevd(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syevd(char jobz, lapack_int n, float* a, lapack_int lda,
                                float* w) {
    return LAPACKE_ssyevd(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syev(char jobz, lapack_int n, double* a, lapack_int lda,
                               double* w) {
    return LAPACKE_dsyev(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}
inline lapack_int lapacke_syev(char jobz, lapack_int n, float* a, lapack_int lda,
                               float* w) {
    return LAPACKE_ssyev(LAPACK_COL_MAJOR, jobz, 'L', n, a, lda, w);
}

/**
 * @brief Symmetric eigensolver on an index range, LAPACKE syevr with range 'I'.
 *
 * il and iu are 1-based and inclusive, as LAPACK expects. abstol is 0, which selects
 * LAPACK's default tolerance. Only the lower triangle is read.
 *
 * @param jobz 'V' for values and vectors, 'N' for values only.
 * @param n Order of the matrix.
 * @param a Matrix, overwritten by the solver.
 * @param lda Leading dimension of a.
 * @param il Index of the smallest selected eigenvalue, 1-based.
 * @param iu Index of the largest selected eigenvalue, 1-based and inclusive.
 * @param m On return, the number of eigenvalues found (iu - il + 1).
 * @param w Eigenvalues in ascending order; must hold at least n entries.
 * @param z Eigenvectors, in the first *m columns, when jobz is 'V'. Null when 'N'.
 * @param ldz Leading dimension of z. Must be 1 when z is null.
 * @param isuppz Support array of 2 * max(1, iu - il + 1) entries.
 * @return The LAPACK info code: 0 on success.
 */
inline lapack_int lapacke_syevr_index(char jobz, lapack_int n, double* a, lapack_int lda,
                                      lapack_int il, lapack_int iu, lapack_int* m, double* w,
                                      double* z, lapack_int ldz, lapack_int* isuppz) {
    return LAPACKE_dsyevr(LAPACK_COL_MAJOR, jobz, 'I', 'L', n, a, lda, 0.0, 0.0, il, iu, 0.0,
                          m, w, z, ldz, isuppz);
}
/// Single-precision overload of lapacke_syevr_index; the arguments are those of the double overload.
inline lapack_int lapacke_syevr_index(char jobz, lapack_int n, float* a, lapack_int lda,
                                      lapack_int il, lapack_int iu, lapack_int* m, float* w,
                                      float* z, lapack_int ldz, lapack_int* isuppz) {
    return LAPACKE_ssyevr(LAPACK_COL_MAJOR, jobz, 'I', 'L', n, a, lda, 0.0f, 0.0f, il, iu, 0.0f,
                          m, w, z, ldz, isuppz);
}

/**
 * @brief Symmetric eigensolver on a value interval, LAPACKE syevr with range 'V'.
 *
 * Selects the eigenvalues in the half-open interval (vl, vu]: vl is excluded, vu is
 * included. Since the number of eigenvalues is not known beforehand, z must have n
 * columns when jobz is 'V', and isuppz must have 2 * n entries. Only the lower triangle
 * is read.
 *
 * @param jobz 'V' for values and vectors, 'N' for values only.
 * @param n Order of the matrix.
 * @param a Matrix, overwritten by the solver.
 * @param lda Leading dimension of a.
 * @param vl Lower bound of the interval, excluded.
 * @param vu Upper bound of the interval, included.
 * @param m On return, the number of eigenvalues found.
 * @param w Eigenvalues in ascending order; must hold at least n entries.
 * @param z Eigenvectors, in the first *m columns, when jobz is 'V'. Null when 'N'.
 * @param ldz Leading dimension of z. Must be 1 when z is null.
 * @param isuppz Support array of 2 * n entries.
 * @return The LAPACK info code: 0 on success.
 */
inline lapack_int lapacke_syevr_value(char jobz, lapack_int n, double* a, lapack_int lda,
                                      double vl, double vu, lapack_int* m, double* w,
                                      double* z, lapack_int ldz, lapack_int* isuppz) {
    return LAPACKE_dsyevr(LAPACK_COL_MAJOR, jobz, 'V', 'L', n, a, lda, vl, vu, 0, 0, 0.0,
                          m, w, z, ldz, isuppz);
}
/// Single-precision overload of lapacke_syevr_value; the arguments are those of the double overload.
inline lapack_int lapacke_syevr_value(char jobz, lapack_int n, float* a, lapack_int lda,
                                      float vl, float vu, lapack_int* m, float* w,
                                      float* z, lapack_int ldz, lapack_int* isuppz) {
    return LAPACKE_ssyevr(LAPACK_COL_MAJOR, jobz, 'V', 'L', n, a, lda, vl, vu, 0, 0, 0.0f,
                          m, w, z, ldz, isuppz);
}

// General (nonsymmetric) eigensolver. jobvl and jobvr are 'N' or 'V'. When a job is
// 'N', the matching vector pointer is null and its leading dimension is 1.
// Eigenvalues are returned as real and imaginary parts; complex pairs are packed
// in the vector arrays, see general_eigen.
inline lapack_int lapacke_geev(char jobvl, char jobvr, lapack_int n, double* a,
                               lapack_int lda, double* wr, double* wi, double* vl,
                               lapack_int ldvl, double* vr, lapack_int ldvr) {
    return LAPACKE_dgeev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr,
                         ldvr);
}
inline lapack_int lapacke_geev(char jobvl, char jobvr, lapack_int n, float* a,
                               lapack_int lda, float* wr, float* wi, float* vl,
                               lapack_int ldvl, float* vr, lapack_int ldvr) {
    return LAPACKE_sgeev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr,
                         ldvr);
}

// Singular value decomposition. jobz is 'N' (values only), 'S' (economy: U is m x k,
// Vt is k x n) or 'A' (full: U is m x m, Vt is n x n), with k = min(m, n).
inline lapack_int lapacke_gesdd(char jobz, lapack_int m, lapack_int n, double* a,
                                lapack_int lda, double* s, double* u, lapack_int ldu,
                                double* vt, lapack_int ldvt) {
    return LAPACKE_dgesdd(LAPACK_COL_MAJOR, jobz, m, n, a, lda, s, u, ldu, vt, ldvt);
}
inline lapack_int lapacke_gesdd(char jobz, lapack_int m, lapack_int n, float* a,
                                lapack_int lda, float* s, float* u, lapack_int ldu,
                                float* vt, lapack_int ldvt) {
    return LAPACKE_sgesdd(LAPACK_COL_MAJOR, jobz, m, n, a, lda, s, u, ldu, vt, ldvt);
}

// SVD by bidiagonal QR iteration (gesvd). jobu and jobvt are 'N', 'S' or 'A', with the
// same meaning as jobz for gesdd. superb is workspace of length min(m, n).
inline lapack_int lapacke_gesvd(char jobu, char jobvt, lapack_int m, lapack_int n, double* a,
                                lapack_int lda, double* s, double* u, lapack_int ldu,
                                double* vt, lapack_int ldvt, double* superb) {
    return LAPACKE_dgesvd(LAPACK_COL_MAJOR, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt,
                          superb);
}
inline lapack_int lapacke_gesvd(char jobu, char jobvt, lapack_int m, lapack_int n, float* a,
                                lapack_int lda, float* s, float* u, lapack_int ldu, float* vt,
                                lapack_int ldvt, float* superb) {
    return LAPACKE_sgesvd(LAPACK_COL_MAJOR, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt,
                          superb);
}

// Real Schur decomposition A = Z T Zᵀ. sort is 'N' (no reordering) or 'S' (the
// eigenvalues for which select returns true are moved to the top of T).
inline lapack_int lapacke_gees(char jobvs, char sort, LAPACK_D_SELECT2 select,
                               lapack_int n, double* a, lapack_int lda, lapack_int* sdim,
                               double* wr, double* wi, double* vs, lapack_int ldvs) {
    return LAPACKE_dgees(LAPACK_COL_MAJOR, jobvs, sort, select, n, a, lda, sdim, wr, wi,
                         vs, ldvs);
}
inline lapack_int lapacke_gees(char jobvs, char sort, LAPACK_S_SELECT2 select,
                               lapack_int n, float* a, lapack_int lda, lapack_int* sdim,
                               float* wr, float* wi, float* vs, lapack_int ldvs) {
    return LAPACKE_sgees(LAPACK_COL_MAJOR, jobvs, sort, select, n, a, lda, sdim, wr, wi,
                         vs, ldvs);
}

// Complex counterparts. The complex routines return the eigenvalues in a single
// array w, with no wr/wi split. The element type is lapack_complex_*, which is
// std::complex here (see the top of this file), so no pointer conversion is needed.

// Complex general eigensolver (zgeev, cgeev). Same job convention as the real one.
inline lapack_int lapacke_geev(char jobvl, char jobvr, lapack_int n, std::complex<double>* a,
                               lapack_int lda, std::complex<double>* w, std::complex<double>* vl,
                               lapack_int ldvl, std::complex<double>* vr, lapack_int ldvr) {
    return LAPACKE_zgeev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr);
}
inline lapack_int lapacke_geev(char jobvl, char jobvr, lapack_int n, std::complex<float>* a,
                               lapack_int lda, std::complex<float>* w, std::complex<float>* vl,
                               lapack_int ldvl, std::complex<float>* vr, lapack_int ldvr) {
    return LAPACKE_cgeev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, w, vl, ldvl, vr, ldvr);
}

// Complex Schur decomposition (zgees, cgees). The sort and select convention is that of
// the real routine; select takes the complex eigenvalue, see select_lhp_z below.
inline lapack_int lapacke_gees(char jobvs, char sort, LAPACK_Z_SELECT1 select, lapack_int n,
                               std::complex<double>* a, lapack_int lda, lapack_int* sdim,
                               std::complex<double>* w, std::complex<double>* vs,
                               lapack_int ldvs) {
    return LAPACKE_zgees(LAPACK_COL_MAJOR, jobvs, sort, select, n, a, lda, sdim, w, vs, ldvs);
}
inline lapack_int lapacke_gees(char jobvs, char sort, LAPACK_C_SELECT1 select, lapack_int n,
                               std::complex<float>* a, lapack_int lda, lapack_int* sdim,
                               std::complex<float>* w, std::complex<float>* vs,
                               lapack_int ldvs) {
    return LAPACKE_cgees(LAPACK_COL_MAJOR, jobvs, sort, select, n, a, lda, sdim, w, vs, ldvs);
}

// Generalized eigenproblem A x = λ B x (ggev, zggev). The real routine returns each
// eigenvalue as (alphar + i alphai) / beta with real beta; the complex one returns
// alpha and beta complex. A zero beta means an infinite eigenvalue.
inline lapack_int lapacke_ggev(char jobvl, char jobvr, lapack_int n, double* a, lapack_int lda,
                               double* b, lapack_int ldb, double* alphar, double* alphai,
                               double* beta, double* vl, lapack_int ldvl, double* vr,
                               lapack_int ldvr) {
    return LAPACKE_dggev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, b, ldb, alphar, alphai,
                         beta, vl, ldvl, vr, ldvr);
}
inline lapack_int lapacke_ggev(char jobvl, char jobvr, lapack_int n, float* a, lapack_int lda,
                               float* b, lapack_int ldb, float* alphar, float* alphai,
                               float* beta, float* vl, lapack_int ldvl, float* vr,
                               lapack_int ldvr) {
    return LAPACKE_sggev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, b, ldb, alphar, alphai,
                         beta, vl, ldvl, vr, ldvr);
}
inline lapack_int lapacke_ggev(char jobvl, char jobvr, lapack_int n, std::complex<double>* a,
                               lapack_int lda, std::complex<double>* b, lapack_int ldb,
                               std::complex<double>* alpha, std::complex<double>* beta,
                               std::complex<double>* vl, lapack_int ldvl,
                               std::complex<double>* vr, lapack_int ldvr) {
    return LAPACKE_zggev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, b, ldb, alpha, beta, vl,
                         ldvl, vr, ldvr);
}
inline lapack_int lapacke_ggev(char jobvl, char jobvr, lapack_int n, std::complex<float>* a,
                               lapack_int lda, std::complex<float>* b, lapack_int ldb,
                               std::complex<float>* alpha, std::complex<float>* beta,
                               std::complex<float>* vl, lapack_int ldvl,
                               std::complex<float>* vr, lapack_int ldvr) {
    return LAPACKE_cggev(LAPACK_COL_MAJOR, jobvl, jobvr, n, a, lda, b, ldb, alpha, beta, vl,
                         ldvl, vr, ldvr);
}

// Reordering of a Schur form by a selection array (trsen, ztrsen). Unlike gees, the
// criterion is not fixed by LAPACK: select[i] marks the eigenvalue at position i. For a
// real 2x2 block both of its positions must be marked alike. No condition numbers.
// The _work variants are used with a workspace of n elements, which is what the
// reordering needs when no condition numbers are requested. The high-level LAPACKE
// routine crashes in its workspace query in the LAPACKE 3.12 build tested here.
inline lapack_int lapacke_trsen(char job, char compq, const lapack_logical* select, lapack_int n,
                                double* t, lapack_int ldt, double* q, lapack_int ldq,
                                double* wr, double* wi, lapack_int* m) {
    std::vector<double> work(static_cast<std::size_t>(std::max<lapack_int>(n, 1)));
    lapack_int iwork = 1;
    return LAPACKE_dtrsen_work(LAPACK_COL_MAJOR, job, compq, select, n, t, ldt, q, ldq, wr,
                               wi, m, nullptr, nullptr, work.data(),
                               static_cast<lapack_int>(work.size()), &iwork, 1);
}
inline lapack_int lapacke_trsen(char job, char compq, const lapack_logical* select, lapack_int n,
                                float* t, lapack_int ldt, float* q, lapack_int ldq, float* wr,
                                float* wi, lapack_int* m) {
    std::vector<float> work(static_cast<std::size_t>(std::max<lapack_int>(n, 1)));
    lapack_int iwork = 1;
    return LAPACKE_strsen_work(LAPACK_COL_MAJOR, job, compq, select, n, t, ldt, q, ldq, wr,
                               wi, m, nullptr, nullptr, work.data(),
                               static_cast<lapack_int>(work.size()), &iwork, 1);
}
inline lapack_int lapacke_trsen(char job, char compq, const lapack_logical* select, lapack_int n,
                                std::complex<double>* t, lapack_int ldt, std::complex<double>* q,
                                lapack_int ldq, std::complex<double>* w, lapack_int* m) {
    std::vector<std::complex<double>> work(static_cast<std::size_t>(std::max<lapack_int>(n, 1)));
    return LAPACKE_ztrsen_work(LAPACK_COL_MAJOR, job, compq, select, n, t, ldt, q, ldq, w, m,
                               nullptr, nullptr, work.data(),
                               static_cast<lapack_int>(work.size()));
}
inline lapack_int lapacke_trsen(char job, char compq, const lapack_logical* select, lapack_int n,
                                std::complex<float>* t, lapack_int ldt, std::complex<float>* q,
                                lapack_int ldq, std::complex<float>* w, lapack_int* m) {
    std::vector<std::complex<float>> work(static_cast<std::size_t>(std::max<lapack_int>(n, 1)));
    return LAPACKE_ctrsen_work(LAPACK_COL_MAJOR, job, compq, select, n, t, ldt, q, ldq, w, m,
                               nullptr, nullptr, work.data(),
                               static_cast<lapack_int>(work.size()));
}

// The _work variants take a caller-provided workspace, so that no allocation
// happens inside LAPACKE. lwork = -1 asks for the optimal size, returned in work[0].
inline lapack_int lapacke_geqrf(lapack_int m, lapack_int n, double* a, lapack_int lda,
                                double* tau, double* work, lapack_int lwork) {
    return LAPACKE_dgeqrf_work(LAPACK_COL_MAJOR, m, n, a, lda, tau, work, lwork);
}
inline lapack_int lapacke_geqrf(lapack_int m, lapack_int n, float* a, lapack_int lda,
                                float* tau, float* work, lapack_int lwork) {
    return LAPACKE_sgeqrf_work(LAPACK_COL_MAJOR, m, n, a, lda, tau, work, lwork);
}

inline lapack_int lapacke_ormqr(char trans, lapack_int m, lapack_int n, lapack_int k,
                                const double* a, lapack_int lda, const double* tau,
                                double* c, lapack_int ldc, double* work, lapack_int lwork) {
    return LAPACKE_dormqr_work(LAPACK_COL_MAJOR, 'L', trans, m, n, k, a, lda, tau, c, ldc,
                               work, lwork);
}
inline lapack_int lapacke_ormqr(char trans, lapack_int m, lapack_int n, lapack_int k,
                                const float* a, lapack_int lda, const float* tau,
                                float* c, lapack_int ldc, float* work, lapack_int lwork) {
    return LAPACKE_sormqr_work(LAPACK_COL_MAJOR, 'L', trans, m, n, k, a, lda, tau, c, ldc,
                               work, lwork);
}

// Upper triangular solve, no transpose, non-unit diagonal.
inline lapack_int lapacke_trtrs(lapack_int n, lapack_int nrhs, const double* a,
                                lapack_int lda, double* b, lapack_int ldb) {
    return LAPACKE_dtrtrs(LAPACK_COL_MAJOR, 'U', 'N', 'N', n, nrhs, a, lda, b, ldb);
}
inline lapack_int lapacke_trtrs(lapack_int n, lapack_int nrhs, const float* a,
                                lapack_int lda, float* b, lapack_int ldb) {
    return LAPACKE_strtrs(LAPACK_COL_MAJOR, 'U', 'N', 'N', n, nrhs, a, lda, b, ldb);
}

// Forms the first k columns of Q from the reflectors stored in a (m x k, k <= m).
inline lapack_int lapacke_orgqr(lapack_int m, lapack_int k, double* a, lapack_int lda,
                                const double* tau, double* work, lapack_int lwork) {
    return LAPACKE_dorgqr_work(LAPACK_COL_MAJOR, m, k, k, a, lda, tau, work, lwork);
}
inline lapack_int lapacke_orgqr(lapack_int m, lapack_int k, float* a, lapack_int lda,
                                const float* tau, float* work, lapack_int lwork) {
    return LAPACKE_sorgqr_work(LAPACK_COL_MAJOR, m, k, k, a, lda, tau, work, lwork);
}

// Minimum-norm least squares with column pivoting (xGELSY): handles any shape and rank.
inline lapack_int lapacke_gelsy(lapack_int m, lapack_int n, lapack_int nrhs, double* a,
                                lapack_int lda, double* b, lapack_int ldb, lapack_int* jpvt,
                                double rcond, lapack_int* rank, double* work,
                                lapack_int lwork) {
    return LAPACKE_dgelsy_work(LAPACK_COL_MAJOR, m, n, nrhs, a, lda, b, ldb, jpvt, rcond,
                               rank, work, lwork);
}
inline lapack_int lapacke_gelsy(lapack_int m, lapack_int n, lapack_int nrhs, float* a,
                                lapack_int lda, float* b, lapack_int ldb, lapack_int* jpvt,
                                float rcond, lapack_int* rank, float* work, lapack_int lwork) {
    return LAPACKE_sgelsy_work(LAPACK_COL_MAJOR, m, n, nrhs, a, lda, b, ldb, jpvt, rcond,
                               rank, work, lwork);
}

// Turns the optimal workspace size returned by a LAPACK query into a usable length.
template <typename T>
[[nodiscard]] std::size_t lwork_from_query(T optimal) noexcept {
    const auto v = static_cast<std::size_t>(optimal);
    return v < 1 ? 1 : v;
}

} // namespace detail

/**
 * @brief LU factorization with partial pivoting, P A = L U, of a square matrix.
 *
 * Owns the factored matrix (L below the diagonal, U on and above) and the
 * pivot vector. Move-only, because the storage is move-only.
 *
 * @tparam T float or double.
 */
template <typename T>
class LUFactorization {
public:
    /**
     * @brief Factorizes a square matrix, consuming it.
     * @param A Square matrix. Passed by value: use std::move(A) to avoid a copy.
     * @return The factorization, dimension_mismatch if A is not square,
     *         singular_matrix if a pivot is exactly zero, or backend_failure.
     */
    [[nodiscard]] static std::expected<LUFactorization, Error> factorize(matrix::DenseMatrix<T> A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        LUFactorization f;
        f.piv_.resize(A.rows());
        const lapack_int info = detail::lapacke_getrf(bA->m, bA->n, bA->data, bA->lda,
                                                      f.piv_.data());
        if (info > 0) {
            return std::unexpected(Error::singular_matrix);
        }
        if (info < 0) {
            return std::unexpected(Error::backend_failure);
        }
        f.lu_ = std::move(A);
        return f;
    }

    /**
     * @brief Solves A X = B in place: on return B holds X.
     * @param B Right-hand sides, n x nrhs. Overwritten with the solution.
     * @return Success, dimension_mismatch if B.rows() != n, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> solve(matrix::DenseMatrix<T>& B) const {
        if (B.rows() != lu_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        if (lu_.rows() == 0 || B.cols() == 0) {
            return {};
        }
        auto bL = lu_.to_blas();
        auto bB = B.to_blas();
        if (!bL || !bB) {
            return std::unexpected(!bL ? bL.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_getrs(bL->n, bB->n, bL->data, bL->lda,
                                                      piv_.data(), bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    /// Order of the factored matrix.
    [[nodiscard]] std::size_t size() const noexcept { return lu_.rows(); }

    /**
     * @brief Determinant from the factors: det(A) = sign(P) * prod(U_ii).
     *
     * LAPACK pivots are 1-based row indices: piv_[i] != i + 1 is one row swap,
     * which flips the sign.
     */
    [[nodiscard]] Determinant determinant() const {
        Determinant d = Determinant::from(1.0, 0.0, DetBackend::dense_lu);
        for (std::size_t i = 0; i < lu_.rows(); ++i) {
            if (piv_[i] != static_cast<lapack_int>(i + 1)) {
                d.multiply(-1.0);
            }
            d.multiply(static_cast<double>(lu_(i, i)));
        }
        return d;
    }

private:
    /// @brief Default constructor is private: the object is created only by its factory function.
    LUFactorization() = default;

    matrix::DenseMatrix<T> lu_; ///< Packed LU factors: L below the diagonal (unit diagonal) and U on and above it.
    std::vector<lapack_int> piv_; ///< Pivot indices returned by the LU factorization.
};

/**
 * @brief Cholesky factorization A = L Lᵀ of a symmetric positive definite matrix.
 *
 * Only the lower triangle of the input is read. The upper triangle is left
 * untouched and never referenced, so it may hold anything. Move-only.
 *
 * @tparam T float or double.
 */
template <typename T>
class CholeskyFactorization {
public:
    /**
     * @brief Factorizes a symmetric positive definite matrix, consuming it.
     * @param A Square matrix; its lower triangle is used. Pass std::move(A) to avoid a copy.
     * @return The factorization, dimension_mismatch if A is not square, or
     *         backend_failure if A is not positive definite.
     */
    [[nodiscard]] static std::expected<CholeskyFactorization, Error>
    factorize(matrix::DenseMatrix<T> A) {
        if (A.rows() != A.cols()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        if (bA->n != 0) {
            const lapack_int info = detail::lapacke_potrf(bA->n, bA->data, bA->lda);
            if (info != 0) {
                return std::unexpected(Error::backend_failure);
            }
        }
        CholeskyFactorization f;
        f.l_ = std::move(A);
        return f;
    }

    /**
     * @brief Solves A X = B in place: on return B holds X.
     * @param B Right-hand sides, n x nrhs. Overwritten with the solution.
     * @return Success, dimension_mismatch if B.rows() != n, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> solve(matrix::DenseMatrix<T>& B) const {
        if (B.rows() != l_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        if (l_.rows() == 0 || B.cols() == 0) {
            return {};
        }
        auto bL = l_.to_blas();
        auto bB = B.to_blas();
        if (!bL || !bB) {
            return std::unexpected(!bL ? bL.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_potrs(bL->n, bB->n, bL->data, bL->lda,
                                                      bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    /// Order of the factored matrix.
    [[nodiscard]] std::size_t size() const noexcept { return l_.rows(); }

private:
    /// @brief Default constructor is private: the object is created only by its factory function.
    CholeskyFactorization() = default;

    matrix::DenseMatrix<T> l_; ///< Lower triangle holds L; upper triangle is the original input.
};

/**
 * @brief Eigen-decomposition of a symmetric matrix, A = V diag(values) Vᵀ.
 * @tparam T float or double.
 */
template <typename T>
struct SymmetricEigen {
    std::vector<T> values;  ///< Eigenvalues in ascending order.
    matrix::DenseMatrix<T> vectors; ///< Orthonormal eigenvectors, one per column, same order as values.
};

/**
 * @brief Symmetric eigensolver used by symmetric_eigen and symmetric_eigenvalues.
 *
 * - divide_and_conquer: LAPACK syevd. The default, and the fastest for large n.
 * - qr_iteration: LAPACK syev, implicit QL/QR iteration. Slower for large n;
 *   kept as a second, independent backend for cross-checking.
 */
enum class EigenDriver { divide_and_conquer, qr_iteration };

namespace detail {

/// Dispatches to the selected LAPACKE driver. jobz is 'V' or 'N'.
template <typename T>
lapack_int lapacke_symmetric_eigen(EigenDriver driver, char jobz, lapack_int n, T* a,
                                   lapack_int lda, T* w) {
    return driver == EigenDriver::qr_iteration ? lapacke_syev(jobz, n, a, lda, w)
                                               : lapacke_syevd(jobz, n, a, lda, w);
}

} // namespace detail

/**
 * @brief Computes the eigenvalues of a symmetric matrix, without the eigenvectors.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten
 * by the solver and must not be used afterwards. It is cheaper than
 * symmetric_eigen when the vectors are not needed.
 *
 * The driver is accepted for symmetry with symmetric_eigen, and it selects the
 * LAPACK routine called. The computation is not different, though: without
 * eigenvectors, both syevd and syev compute the eigenvalues with the same
 * tridiagonal solver (dsterf), so the two drivers return the same values.
 * The choice therefore changes no result and no cost, only the routine named
 * in the call. The driver changes the algorithm only in symmetric_eigen.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param driver Driver to call. The default is divide-and-conquer.
 * @return The eigenvalues in ascending order, dimension_mismatch if A is not
 *         square, or backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error>
symmetric_eigenvalues(matrix::DenseMatrix<T> A, EigenDriver driver = EigenDriver::divide_and_conquer) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return std::vector<T>{};
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> w(n);
    const lapack_int info =
        detail::lapacke_symmetric_eigen<T>(driver, 'N', bA->n, bA->data, bA->lda, w.data());
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    return w;
}

/**
 * @brief Computes all eigenvalues and eigenvectors of a symmetric matrix.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer holds the
 * eigenvectors on return.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param driver Eigensolver to use. The default is divide-and-conquer.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<SymmetricEigen<T>, Error>
symmetric_eigen(matrix::DenseMatrix<T> A, EigenDriver driver = EigenDriver::divide_and_conquer) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        return SymmetricEigen<T>{{}, std::move(A)};
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> w(n);
    const lapack_int info =
        detail::lapacke_symmetric_eigen<T>(driver, 'V', bA->n, bA->data, bA->lda, w.data());
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    return SymmetricEigen<T>{std::move(w), std::move(A)};
}

namespace detail {

/**
 * @brief Shared body of symmetric_eigenvalues_by_index and symmetric_eigen_by_index.
 *
 * Validates the shape and the index range, then calls syevr on [first, last].
 * When jobz is 'V', Z is resized to n by (last - first + 1) and receives the
 * eigenvectors. When jobz is 'N', Z is not touched.
 *
 * @param jobz 'V' for values and vectors, 'N' for values only.
 * @param A Square symmetric matrix, overwritten by the solver.
 * @param Z Receives the eigenvectors when jobz is 'V'.
 * @param first Index of the smallest selected eigenvalue, 0-based.
 * @param last Index of the largest selected eigenvalue, 0-based and inclusive.
 * @return The selected eigenvalues in ascending order, or the failure.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error>
symmetric_index_range(char jobz, matrix::DenseMatrix<T>& A, matrix::DenseMatrix<T>& Z,
                      std::size_t first, std::size_t last) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    if (first > last || last >= n) {
        return std::unexpected(Error::invalid_option);
    }
    const std::size_t count = last - first + 1;

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    // LAPACK expects 1-based, inclusive indices. n fits in lapack_int, so these do too.
    const auto il = static_cast<lapack_int>(first + 1);
    const auto iu = static_cast<lapack_int>(last + 1);

    std::vector<T> w(n);
    std::vector<lapack_int> isuppz(2 * count);
    lapack_int m = 0;
    lapack_int info = 0;
    if (jobz == 'V') {
        if (auto r = Z.resize(n, count); !r) {
            return std::unexpected(r.error());
        }
        auto bZ = Z.to_blas();
        if (!bZ) {
            return std::unexpected(bZ.error());
        }
        info = lapacke_syevr_index(jobz, bA->n, bA->data, bA->lda, il, iu, &m, w.data(),
                                   bZ->data, bZ->lda, isuppz.data());
    } else {
        info = lapacke_syevr_index(jobz, bA->n, bA->data, bA->lda, il, iu, &m, w.data(),
                                   nullptr, 1, isuppz.data());
    }
    if (info != 0 || m != static_cast<lapack_int>(count)) {
        return std::unexpected(Error::backend_failure);
    }
    w.resize(count);
    return w;
}

/**
 * @brief Shared body of symmetric_eigenvalues_in_interval and symmetric_eigen_in_interval.
 *
 * Validates the shape and the bounds, then calls syevr with range 'V'. The number of
 * eigenvalues is known only after the call, so when jobz is 'V' the solver writes into
 * a temporary n by n matrix and the first m columns are copied into Z.
 *
 * @param jobz 'V' for values and vectors, 'N' for values only.
 * @param A Square symmetric matrix, overwritten by the solver.
 * @param Z Receives the eigenvectors when jobz is 'V'; n by m on return.
 * @param vl Lower bound, excluded.
 * @param vu Upper bound, included. Must be greater than vl.
 * @return The eigenvalues in the interval in ascending order, or the failure.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error>
symmetric_value_range(char jobz, matrix::DenseMatrix<T>& A, matrix::DenseMatrix<T>& Z,
                      T vl, T vu) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    // The negated comparison also rejects NaN bounds.
    if (!(vl < vu)) {
        return std::unexpected(Error::invalid_option);
    }
    const std::size_t n = A.rows();
    if (n == 0) {
        if (jobz == 'V') {
            if (auto r = Z.resize(0, 0); !r) {
                return std::unexpected(r.error());
            }
        }
        return std::vector<T>{};
    }

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> w(n);
    std::vector<lapack_int> isuppz(2 * n);
    lapack_int m = 0;
    lapack_int info = 0;
    if (jobz == 'V') {
        matrix::DenseMatrix<T> full;
        if (auto r = full.resize(n, n); !r) {
            return std::unexpected(r.error());
        }
        auto bFull = full.to_blas();
        if (!bFull) {
            return std::unexpected(bFull.error());
        }
        info = lapacke_syevr_value(jobz, bA->n, bA->data, bA->lda, vl, vu, &m, w.data(),
                                   bFull->data, bFull->lda, isuppz.data());
        if (info != 0 || m < 0 || static_cast<std::size_t>(m) > n) {
            return std::unexpected(Error::backend_failure);
        }
        const auto count = static_cast<std::size_t>(m);
        if (auto r = Z.resize(n, count); !r) {
            return std::unexpected(r.error());
        }
        for (std::size_t c = 0; c < count; ++c) {
            for (std::size_t i = 0; i < n; ++i) {
                Z(i, c) = full(i, c);
            }
        }
    } else {
        info = lapacke_syevr_value(jobz, bA->n, bA->data, bA->lda, vl, vu, &m, w.data(),
                                   nullptr, 1, isuppz.data());
        if (info != 0 || m < 0 || static_cast<std::size_t>(m) > n) {
            return std::unexpected(Error::backend_failure);
        }
    }
    w.resize(static_cast<std::size_t>(m));
    return w;
}

} // namespace detail

/**
 * @brief Computes a range of the eigenvalues of a symmetric matrix, selected by index.
 *
 * The eigenvalues are sorted in ascending order and numbered from 0. The range
 * [first, last], both ends inclusive, selects positions in that order: the k largest
 * eigenvalues are the range [n - k, n - 1], the k smallest are [0, k - 1]. The range
 * [0, n - 1] returns the same values as symmetric_eigenvalues.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten by
 * the solver and must not be used afterwards.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param first Index of the smallest selected eigenvalue, 0-based.
 * @param last Index of the largest selected eigenvalue, 0-based and inclusive. Must be below n.
 * @return The selected eigenvalues in ascending order. dimension_mismatch if A is not
 *         square, invalid_option if first > last or last >= n, backend_failure if the
 *         solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error>
symmetric_eigenvalues_by_index(matrix::DenseMatrix<T> A, std::size_t first, std::size_t last) {
    matrix::DenseMatrix<T> unused;
    return detail::symmetric_index_range<T>('N', A, unused, first, last);
}

/**
 * @brief Computes a range of the eigenvalues and eigenvectors of a symmetric matrix,
 *        selected by index.
 *
 * Same selection rule as symmetric_eigenvalues_by_index. Column j of the returned
 * vectors is the eigenvector of values[j]. The vectors matrix has n rows and
 * last - first + 1 columns, and its columns are orthonormal.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten by
 * the solver and must not be used afterwards.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param first Index of the smallest selected eigenvalue, 0-based.
 * @param last Index of the largest selected eigenvalue, 0-based and inclusive. Must be below n.
 * @return The selected eigenvalues and their eigenvectors. dimension_mismatch if A is
 *         not square, invalid_option if first > last or last >= n, backend_failure if
 *         the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<SymmetricEigen<T>, Error>
symmetric_eigen_by_index(matrix::DenseMatrix<T> A, std::size_t first, std::size_t last) {
    matrix::DenseMatrix<T> Z;
    auto values = detail::symmetric_index_range<T>('V', A, Z, first, last);
    if (!values) {
        return std::unexpected(values.error());
    }
    return SymmetricEigen<T>{std::move(*values), std::move(Z)};
}

/**
 * @brief Computes the eigenvalues of a symmetric matrix that lie in an interval.
 *
 * Selects the eigenvalues lambda with vl < lambda <= vu: the lower bound is excluded,
 * the upper bound is included, as in LAPACK syevr. The number of eigenvalues is not
 * known in advance: the result holds as many values as the interval contains, which
 * can be none. The values are in ascending order.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten by
 * the solver and must not be used afterwards.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param vl Lower bound of the interval, excluded.
 * @param vu Upper bound of the interval, included. Must be greater than vl.
 * @return The eigenvalues in the interval in ascending order. dimension_mismatch if A is
 *         not square, invalid_option if vl >= vu or a bound is NaN, backend_failure if
 *         the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error>
symmetric_eigenvalues_in_interval(matrix::DenseMatrix<T> A, T vl, T vu) {
    matrix::DenseMatrix<T> unused;
    return detail::symmetric_value_range<T>('N', A, unused, vl, vu);
}

/**
 * @brief Computes the eigenvalues and eigenvectors of a symmetric matrix that lie in an
 *        interval.
 *
 * Same selection rule as symmetric_eigenvalues_in_interval. Column j of the returned
 * vectors is the eigenvector of values[j]; the vectors matrix has n rows and as many
 * columns as there are values, and its columns are orthonormal.
 *
 * The eigenvectors are computed in a temporary n by n matrix, so the peak memory is
 * n * n elements even when the interval holds few eigenvalues.
 *
 * Only the lower triangle of A is read. A is consumed: its buffer is overwritten by
 * the solver and must not be used afterwards.
 *
 * @tparam T float or double.
 * @param A Square symmetric matrix. Pass std::move(A) to avoid a copy.
 * @param vl Lower bound of the interval, excluded.
 * @param vu Upper bound of the interval, included. Must be greater than vl.
 * @return The eigenvalues in the interval and their eigenvectors. dimension_mismatch if A
 *         is not square, invalid_option if vl >= vu or a bound is NaN, backend_failure if
 *         the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<SymmetricEigen<T>, Error>
symmetric_eigen_in_interval(matrix::DenseMatrix<T> A, T vl, T vu) {
    matrix::DenseMatrix<T> Z;
    auto values = detail::symmetric_value_range<T>('V', A, Z, vl, vu);
    if (!values) {
        return std::unexpected(values.error());
    }
    return SymmetricEigen<T>{std::move(*values), std::move(Z)};
}

// ---------------------------------------------------------------------------
// General (nonsymmetric) eigenproblem.
// ---------------------------------------------------------------------------

/// Which eigenvectors general_eigen computes.
enum class Vectors { none, right, left, both };

/**
 * @brief Order of the eigenvalues returned by general_eigen and general_eigenvalues.
 *
 * The eigenvectors are permuted together with their eigenvalues, so column k
 * always belongs to values[k]. Ties keep the order LAPACK returns.
 */
enum class EigenOrder {
    lapack,            ///< The order LAPACK returns. Not sorted.
    real_ascending,    ///< By real part, smallest first; then by imaginary part.
    real_descending,   ///< By real part, largest first; then by imaginary part.
    modulus_ascending, ///< By modulus, smallest first.
    modulus_descending ///< By modulus, largest first.
};

/**
 * @brief Options of general_eigen.
 *
 * @details The defaults compute the right eigenvectors and return the eigenvalues
 * in the order LAPACK produces. general_eigenvalues takes only the order and
 * computes no vectors.
 *
 * @see Vectors, EigenOrder, general_eigen
 */
struct GeneralEigenOptions {
    /// Which eigenvectors to compute. The default is the right eigenvectors.
    Vectors vectors = Vectors::right;
    /// Order of the returned eigenvalues. The default is the order LAPACK produces.
    EigenOrder order = EigenOrder::lapack;
};

/**
 * @brief Eigen-decomposition of a general square matrix, real or complex.
 *
 * @details For each eigenvalue \f$\lambda\f$ the decomposition holds the right
 * eigenvector \f$v\f$ and, on request, the left eigenvector \f$u\f$:
 * \f[ A v = \lambda v, \qquad u^{H} A = \lambda u^{H}. \f]
 * The left vector is therefore a right eigenvector of \f$A^{H}\f$. Each vector has
 * unit Euclidean norm, \f$\lVert v \rVert_2 = 1\f$, and its entry of largest
 * modulus is real, which fixes the arbitrary phase (LAPACK convention).
 *
 * For a real matrix, complex eigenvalues come in conjugate pairs and their
 * eigenvectors are complex even when \f$A\f$ is real. LAPACK stores each pair in
 * packed real form, and the decomposition unpacks it into complex columns. For a
 * complex matrix no pairing occurs.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @see general_eigen, general_eigenvalues, GeneralEigenOptions
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T>
struct GeneralEigen {
    std::vector<std::complex<T>> values; ///< Eigenvalues, in the requested order.
    matrix::DenseMatrix<std::complex<T>> right;  ///< Right eigenvectors, one per column. 0x0 unless requested.
    matrix::DenseMatrix<std::complex<T>> left;   ///< Left eigenvectors, one per column. 0x0 unless requested.
};

namespace detail {

/// Unpacks the LAPACK real layout of eigenvectors: a complex pair sits in two
/// adjacent columns (real part, then imaginary part) and the second is conjugated.
template <typename T>
std::expected<matrix::DenseMatrix<std::complex<T>>, Error>
unpack_eigenvectors(const std::vector<T>& packed, const std::vector<T>& wi, std::size_t n) {
    matrix::DenseMatrix<std::complex<T>> out;
    if (auto r = out.resize(n, n); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (wi[j] == T(0)) {
            for (std::size_t i = 0; i < n; ++i) {
                out(i, j) = {packed[i + j * n], T(0)};
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                const T re = packed[i + j * n];
                const T im = packed[i + (j + 1) * n];
                out(i, j) = {re, im};
                out(i, j + 1) = {re, -im};
            }
            ++j; // the conjugate column has been filled as well
        }
    }
    return out;
}

/// matrix::Permutation that sorts the eigenvalues by order. The identity for EigenOrder::lapack.
template <typename T>
std::vector<std::size_t> eigen_permutation(const std::vector<std::complex<T>>& v,
                                           EigenOrder order) {
    std::vector<std::size_t> p(v.size());
    std::iota(p.begin(), p.end(), std::size_t{0});
    switch (order) {
    case EigenOrder::lapack:
        break;
    case EigenOrder::real_ascending:
        std::stable_sort(p.begin(), p.end(), [&](std::size_t i, std::size_t j) {
            return v[i].real() != v[j].real() ? v[i].real() < v[j].real()
                                              : v[i].imag() < v[j].imag();
        });
        break;
    case EigenOrder::real_descending:
        std::stable_sort(p.begin(), p.end(), [&](std::size_t i, std::size_t j) {
            return v[i].real() != v[j].real() ? v[i].real() > v[j].real()
                                              : v[i].imag() > v[j].imag();
        });
        break;
    case EigenOrder::modulus_ascending:
        std::stable_sort(p.begin(), p.end(), [&](std::size_t i, std::size_t j) {
            return std::abs(v[i]) < std::abs(v[j]);
        });
        break;
    case EigenOrder::modulus_descending:
        std::stable_sort(p.begin(), p.end(), [&](std::size_t i, std::size_t j) {
            return std::abs(v[i]) > std::abs(v[j]);
        });
        break;
    }
    return p;
}

/// Copies the columns of M in the order given by p: column k of the result is column p[k].
template <typename C>
std::expected<matrix::DenseMatrix<C>, Error> permute_columns(const matrix::DenseMatrix<C>& M,
                                                     const std::vector<std::size_t>& p) {
    matrix::DenseMatrix<C> out;
    if (auto r = out.resize(M.rows(), M.cols()); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t k = 0; k < p.size(); ++k) {
        for (std::size_t i = 0; i < M.rows(); ++i) {
            out(i, k) = M(i, p[k]);
        }
    }
    return out;
}

/// Runs geev on a validated BLAS view. The vector arrays are used only when requested.
template <typename T>
lapack_int run_geev(const matrix::BlasMatrix<T>& bA, bool right, bool left, std::vector<T>& wr,
                    std::vector<T>& wi, std::vector<T>& vl, std::vector<T>& vr) {
    return lapacke_geev(left ? 'V' : 'N', right ? 'V' : 'N', bA.n, bA.data, bA.lda,
                        wr.data(), wi.data(), left ? vl.data() : nullptr, left ? bA.n : 1,
                        right ? vr.data() : nullptr, right ? bA.n : 1);
}

/// Runs zgeev or cgeev on a complex BLAS view. The vector arrays are used only when requested.
template <typename R>
lapack_int run_geev_complex(const matrix::BlasMatrix<std::complex<R>>& bA, bool right, bool left,
                            std::vector<std::complex<R>>& w, std::vector<std::complex<R>>& vl,
                            std::vector<std::complex<R>>& vr) {
    return lapacke_geev(left ? 'V' : 'N', right ? 'V' : 'N', bA.n, bA.data, bA.lda, w.data(),
                        left ? vl.data() : nullptr, left ? bA.n : 1,
                        right ? vr.data() : nullptr, right ? bA.n : 1);
}

/// Sorts a decomposition in place: the eigenvalues, and the columns of the vectors that were computed.
/// The vectors are detected as computed by their size, which is 0x0 unless requested.
template <typename T>
std::expected<void, Error> sort_general_eigen(GeneralEigen<T>& out, EigenOrder order) {
    if (order == EigenOrder::lapack) {
        return {};
    }
    const auto perm = eigen_permutation(out.values, order);
    std::vector<std::complex<T>> sorted(out.values.size());
    for (std::size_t k = 0; k < perm.size(); ++k) {
        sorted[k] = out.values[perm[k]];
    }
    out.values = std::move(sorted);
    if (out.right.cols() != 0) {
        auto p = permute_columns(out.right, perm);
        if (!p) {
            return std::unexpected(p.error());
        }
        out.right = std::move(*p);
    }
    if (out.left.cols() != 0) {
        auto p = permute_columns(out.left, perm);
        if (!p) {
            return std::unexpected(p.error());
        }
        out.left = std::move(*p);
    }
    return {};
}

/// Wraps an n x n column-major buffer, as returned by LAPACK, in a DenseMatrix.
template <typename C>
std::expected<matrix::DenseMatrix<C>, Error> from_column_major(const std::vector<C>& packed,
                                                               std::size_t n) {
    matrix::DenseMatrix<C> out;
    if (auto r = out.resize(n, n); !r) {
        return std::unexpected(r.error());
    }
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            out(i, j) = packed[i + j * n];
        }
    }
    return out;
}

} // namespace detail

/**
 * @brief Eigenvalues and, on request, left and right eigenvectors of a general square matrix.
 *
 * A is consumed: its buffer is overwritten by the solver. Eigenvectors are only
 * computed when requested, and the requested order is applied to the eigenvalues
 * and to the eigenvector columns together.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @param opts Which eigenvectors to compute, and the order of the output.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<GeneralEigen<T>, Error> general_eigen(matrix::DenseMatrix<T> A,
                                                                  GeneralEigenOptions opts = {}) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    GeneralEigen<T> out;
    if (n == 0) {
        return out;
    }
    const bool want_right = opts.vectors == Vectors::right || opts.vectors == Vectors::both;
    const bool want_left = opts.vectors == Vectors::left || opts.vectors == Vectors::both;

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> wr(n), wi(n), vl(want_left ? n * n : 0), vr(want_right ? n * n : 0);
    if (detail::run_geev(*bA, want_right, want_left, wr, wi, vl, vr) != 0) {
        return std::unexpected(Error::backend_failure);
    }

    std::vector<std::complex<T>> values(n);
    for (std::size_t j = 0; j < n; ++j) {
        values[j] = {wr[j], wi[j]};
    }
    matrix::DenseMatrix<std::complex<T>> right, left;
    if (want_right) {
        auto u = detail::unpack_eigenvectors(vr, wi, n);
        if (!u) {
            return std::unexpected(u.error());
        }
        right = std::move(*u);
    }
    if (want_left) {
        auto u = detail::unpack_eigenvectors(vl, wi, n);
        if (!u) {
            return std::unexpected(u.error());
        }
        left = std::move(*u);
    }

    out.values = std::move(values);
    out.right = std::move(right);
    out.left = std::move(left);
    if (auto s = detail::sort_general_eigen(out, opts.order); !s) {
        return std::unexpected(s.error());
    }
    return out;
}

/**
 * @brief Computes the eigenvalues of a general square matrix, without eigenvectors.
 *
 * A is consumed: its buffer is overwritten by the solver. It is cheaper than
 * general_eigen when the vectors are not needed.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @param order Order of the returned eigenvalues.
 * @return The eigenvalues, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<std::complex<T>>, Error>
general_eigenvalues(matrix::DenseMatrix<T> A, EigenOrder order = EigenOrder::lapack) {
    GeneralEigenOptions opts;
    opts.vectors = Vectors::none;
    opts.order = order;
    auto r = general_eigen(std::move(A), opts);
    if (!r) {
        return std::unexpected(r.error());
    }
    return std::move(r->values);
}

/**
 * @brief Eigen-decomposition of a general complex square matrix (zgeev, cgeev).
 *
 * @details There are no conjugate pairs to unpack: the eigenvalues and eigenvectors
 * come out complex from LAPACK, and column k of each vector matrix belongs to
 * values[k]. The problem solved is
 * \f[ A v = \lambda v, \qquad u^{H} A = \lambda u^{H}, \qquad \lVert v \rVert_2 = 1, \f]
 * with the entry of largest modulus of each vector real.
 *
 * Applications: spectral analysis of non-Hermitian operators; stability of linear
 * systems, read from the sign of \f$\operatorname{Re}\lambda\f$; diagonalization
 * \f$A = V \Lambda V^{-1}\f$ when the right eigenvectors are independent, with
 * \f$V\f$ the matrix of right vectors and \f$\Lambda = \operatorname{diag}(\lambda)\f$.
 * Cost is of order \f$n^3\f$ flops. When the vectors are not needed, use
 * general_eigenvalues.
 *
 * @par Usage
 * The template argument is the real precision: write general_eigen<double>(A) for
 * a DenseMatrix<std::complex<double>>. A is consumed.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @param A Square complex matrix. Pass std::move(A) to avoid a copy.
 * @param opts Which eigenvectors to compute, and the order of the output.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 * @see GeneralEigen, general_eigenvalues (complex overload)
 * @see https://netlib.org/lapack/explore-html/dd/dba/zgeev_8f_source.html
 */
template <typename T>
[[nodiscard]] std::expected<GeneralEigen<T>, Error> general_eigen(matrix::DenseMatrix<std::complex<T>> A,
                                                                  GeneralEigenOptions opts = {}) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    GeneralEigen<T> out;
    if (n == 0) {
        return out;
    }
    const bool want_right = opts.vectors == Vectors::right || opts.vectors == Vectors::both;
    const bool want_left = opts.vectors == Vectors::left || opts.vectors == Vectors::both;

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<std::complex<T>> w(n), vl(want_left ? n * n : 0), vr(want_right ? n * n : 0);
    if (detail::run_geev_complex(*bA, want_right, want_left, w, vl, vr) != 0) {
        return std::unexpected(Error::backend_failure);
    }

    out.values = std::move(w);
    if (want_right) {
        auto m = detail::from_column_major(vr, n);
        if (!m) {
            return std::unexpected(m.error());
        }
        out.right = std::move(*m);
    }
    if (want_left) {
        auto m = detail::from_column_major(vl, n);
        if (!m) {
            return std::unexpected(m.error());
        }
        out.left = std::move(*m);
    }
    if (auto s = detail::sort_general_eigen(out, opts.order); !s) {
        return std::unexpected(s.error());
    }
    return out;
}

/**
 * @brief Computes the eigenvalues of a general complex square matrix, without eigenvectors.
 *
 * @details Cheaper than general_eigen when the vectors are not needed. Typical uses:
 * the spectral radius \f$\rho(A) = \max_k |\lambda_k|\f$, which by Gelfand's formula
 * satisfies \f$\rho(A) = \lim_{k \to \infty} \lVert A^k \rVert^{1/k}\f$, so
 * \f$\rho(A) < 1\f$ means the powers of A decay; and stability tests on the sign of
 * \f$\operatorname{Re}\lambda_k\f$. As a check, the eigenvalues sum to the trace,
 * \f$\sum_k \lambda_k = \operatorname{tr} A\f$.
 *
 * @par Usage
 * Call with the real precision as the template argument, as for general_eigen.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @param A Square complex matrix. Pass std::move(A) to avoid a copy.
 * @param order Order of the returned eigenvalues.
 * @return The eigenvalues, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 * @see general_eigen
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<std::complex<T>>, Error>
general_eigenvalues(matrix::DenseMatrix<std::complex<T>> A, EigenOrder order = EigenOrder::lapack) {
    GeneralEigenOptions opts;
    opts.vectors = Vectors::none;
    opts.order = order;
    auto r = general_eigen<T>(std::move(A), opts);
    if (!r) {
        return std::unexpected(r.error());
    }
    return std::move(r->values);
}

// ---------------------------------------------------------------------------
// Generalized eigenproblem A x = λ B x.
// ---------------------------------------------------------------------------

/**
 * @brief Eigenvalues and eigenvectors of a generalized eigenproblem \f$A x = \lambda B x\f$.
 *
 * @details LAPACK returns each eigenvalue as the pair (alpha, beta) with
 * \f$\lambda_k = \alpha_k / \beta_k\f$. The decomposition stores the pair and the
 * quotient. Where \f$\beta_k = 0\f$ the eigenvalue is infinite: it is flagged in
 * `infinite`, and its `values` entry is set to \f$(\infty, 0)\f$. The vectors satisfy
 * \f[ A v = \lambda B v, \qquad u^{H} A = \lambda u^{H} B, \f]
 * and are scaled as LAPACK does: the largest component of each vector satisfies
 * \f$|\operatorname{Re} v_i| + |\operatorname{Im} v_i| = 1\f$.
 *
 * Applications: the mass/stiffness problem \f$K x = \lambda M x\f$ of structural
 * and finite-element analysis, where \f$M\f$ is the mass matrix. An infinite
 * eigenvalue corresponds to a constrained degree of freedom, the usual reason for
 * a singular \f$B\f$.
 *
 * The eigenvalues come in the order LAPACK returns; there is no ordering option.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @see generalized_eigen
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T>
struct GeneralizedEigen {
    std::vector<std::complex<T>> alpha; ///< Numerators, one per eigenvalue.
    std::vector<std::complex<T>> beta;  ///< Denominators. Zero for an infinite eigenvalue.
    std::vector<std::complex<T>> values; ///< alpha / beta, or (infinity, 0) where beta is zero.
    std::vector<bool> infinite;         ///< True where beta is zero.
    matrix::DenseMatrix<std::complex<T>> right; ///< A v = λ B v, one per column. 0x0 unless requested.
    matrix::DenseMatrix<std::complex<T>> left;  ///< uᴴ A = λ uᴴ B, one per column. 0x0 unless requested.
};

namespace detail {

/// Fills values and infinite from alpha and beta.
template <typename T>
void finish_generalized(GeneralizedEigen<T>& out) {
    const std::size_t n = out.alpha.size();
    out.values.resize(n);
    out.infinite.assign(n, false);
    for (std::size_t k = 0; k < n; ++k) {
        if (out.beta[k] == std::complex<T>(T(0), T(0))) {
            out.infinite[k] = true;
            out.values[k] = {std::numeric_limits<T>::infinity(), T(0)};
        } else {
            out.values[k] = out.alpha[k] / out.beta[k];
        }
    }
}

} // namespace detail

/**
 * @brief Generalized eigenproblem \f$A x = \lambda B x\f$ of real square matrices.
 *
 * @details Solved by the QZ algorithm (LAPACK ggev). \f$A\f$ and \f$B\f$ are reduced
 * to Hessenberg-triangular form and the QZ iteration produces the generalized Schur
 * form. Computing \f$\lambda\f$ as \f$\alpha / \beta\f$ avoids a division by \f$B\f$,
 * so a singular \f$B\f$ gives infinite eigenvalues rather than an error. When
 * \f$B = I\f$ the problem reduces to the standard eigenproblem of general_eigen.
 *
 * The pencil \f$A - \lambda B\f$ must be regular, that is \f$\det(A - \lambda B)\f$
 * not identically zero. The wrapper does not test for singularity of the pencil,
 * and the eigenpairs of a singular pencil have no defined meaning. Cost is of order
 * \f$n^3\f$ flops.
 *
 * A and B are both consumed: their buffers are overwritten.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @param B Square matrix of the same size, the right-hand side of the pencil.
 *          Pass std::move(B) to avoid a copy.
 * @param vectors Which eigenvectors to compute.
 * @return The decomposition, dimension_mismatch if the shapes differ, or
 *         backend_failure if the QZ algorithm does not converge.
 * @see GeneralizedEigen, generalized_eigen (complex overload)
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T>
[[nodiscard]] std::expected<GeneralizedEigen<T>, Error> generalized_eigen(matrix::DenseMatrix<T> A,
                                                                          matrix::DenseMatrix<T> B,
                                                                          Vectors vectors = Vectors::right) {
    if (A.rows() != A.cols() || B.rows() != B.cols() || A.rows() != B.rows()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    GeneralizedEigen<T> out;
    if (n == 0) {
        return out;
    }
    const bool want_right = vectors == Vectors::right || vectors == Vectors::both;
    const bool want_left = vectors == Vectors::left || vectors == Vectors::both;

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    auto bB = B.to_blas();
    if (!bB) {
        return std::unexpected(bB.error());
    }
    std::vector<T> ar(n), ai(n), be(n), vl(want_left ? n * n : 0), vr(want_right ? n * n : 0);
    if (detail::lapacke_ggev(want_left ? 'V' : 'N', want_right ? 'V' : 'N', bA->n, bA->data,
                             bA->lda, bB->data, bB->lda, ar.data(), ai.data(), be.data(),
                             want_left ? vl.data() : nullptr, want_left ? n : 1,
                             want_right ? vr.data() : nullptr, want_right ? n : 1) != 0) {
        return std::unexpected(Error::backend_failure);
    }

    out.alpha.resize(n);
    out.beta.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        out.alpha[k] = {ar[k], ai[k]};
        out.beta[k] = {be[k], T(0)};
    }
    if (want_right) {
        auto u = detail::unpack_eigenvectors(vr, ai, n);
        if (!u) {
            return std::unexpected(u.error());
        }
        out.right = std::move(*u);
    }
    if (want_left) {
        auto u = detail::unpack_eigenvectors(vl, ai, n);
        if (!u) {
            return std::unexpected(u.error());
        }
        out.left = std::move(*u);
    }
    detail::finish_generalized(out);
    return out;
}

/**
 * @brief Generalized eigenproblem \f$A x = \lambda B x\f$ of complex square matrices.
 *
 * @details Same contract and same QZ algorithm as the real overload, with the
 * complex routine zggev (cggev in single precision). Call with the real precision as
 * the template argument: generalized_eigen<double>(A, B) for
 * DenseMatrix<std::complex<double>>. A and B are consumed.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @see GeneralizedEigen, generalized_eigen (real overload)
 * @see https://netlib.org/lapack/explore-html/dd/dba/zgeev_8f_source.html
 */
template <typename T>
[[nodiscard]] std::expected<GeneralizedEigen<T>, Error>
generalized_eigen(matrix::DenseMatrix<std::complex<T>> A, matrix::DenseMatrix<std::complex<T>> B,
                  Vectors vectors = Vectors::right) {
    if (A.rows() != A.cols() || B.rows() != B.cols() || A.rows() != B.rows()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    GeneralizedEigen<T> out;
    if (n == 0) {
        return out;
    }
    const bool want_right = vectors == Vectors::right || vectors == Vectors::both;
    const bool want_left = vectors == Vectors::left || vectors == Vectors::both;

    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    auto bB = B.to_blas();
    if (!bB) {
        return std::unexpected(bB.error());
    }
    std::vector<std::complex<T>> vl(want_left ? n * n : 0), vr(want_right ? n * n : 0);
    out.alpha.resize(n);
    out.beta.resize(n);
    if (detail::lapacke_ggev(want_left ? 'V' : 'N', want_right ? 'V' : 'N', bA->n, bA->data,
                             bA->lda, bB->data, bB->lda, out.alpha.data(), out.beta.data(),
                             want_left ? vl.data() : nullptr, want_left ? n : 1,
                             want_right ? vr.data() : nullptr, want_right ? n : 1) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    if (want_right) {
        auto m = detail::from_column_major(vr, n);
        if (!m) {
            return std::unexpected(m.error());
        }
        out.right = std::move(*m);
    }
    if (want_left) {
        auto m = detail::from_column_major(vl, n);
        if (!m) {
            return std::unexpected(m.error());
        }
        out.left = std::move(*m);
    }
    detail::finish_generalized(out);
    return out;
}

// ---------------------------------------------------------------------------
// Singular value decomposition.
// ---------------------------------------------------------------------------

/// What svd computes. k = min(m, n) for an m x n matrix.
enum class SvdJob {
    values_only, ///< Singular values only.
    economy,     ///< U is m x k and Vt is k x n.
    full         ///< U is m x m and Vt is n x n.
};

/**
 * @brief LAPACK driver of the singular value decomposition.
 *
 * @details divide_and_conquer (LAPACK gesdd) is the default and is usually the
 * fastest for large matrices: it reduces A to bidiagonal form and solves the
 * bidiagonal problem by divide and conquer. qr_iteration (LAPACK gesvd) uses the
 * implicit bidiagonal QR iteration, the classic reference method, and is slower
 * for large sizes. Both compute
 * \f[ A = U \Sigma V^{T}, \qquad \Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_k), \qquad \sigma_1 \ge \dots \ge \sigma_k \ge 0, \f]
 * with \f$k = \min(m, n)\f$, up to rounding. Running both and comparing the
 * singular values checks one driver against the other.
 *
 * @see svd, Svd
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
enum class SvdDriver {
    divide_and_conquer, ///< gesdd.
    qr_iteration        ///< gesvd.
};

/**
 * @brief Singular value decomposition \f$A = U \Sigma V^{T}\f$ of a real matrix.
 *
 * @details The singular values are nonnegative and in descending order. The columns
 * of U and the rows of Vt are orthonormal, and \f$U\,\operatorname{diag}(s)\,V^{T}\f$
 * recovers A up to rounding. Vt is the transpose \f$V^{T}\f$ of the right singular
 * vectors. U and Vt are empty for SvdJob::values_only.
 *
 * @tparam T float or double.
 * @see svd, SvdDriver
 */
template <typename T>
struct Svd {
    std::vector<T> s;  ///< Singular values, descending. Length min(m, n).
    matrix::DenseMatrix<T> U;  ///< Left singular vectors, one per column. Empty for values_only.
    matrix::DenseMatrix<T> Vt; ///< Right singular vectors, one per row. Empty for values_only.
};

/**
 * @brief Computes the singular value decomposition of a real matrix of any shape.
 *
 * @details For \f$A \in \mathbb{R}^{m \times n}\f$ and \f$k = \min(m, n)\f$,
 * \f[ A = U \,\Sigma\, V^{T}, \qquad \Sigma = \operatorname{diag}(s_1, \dots, s_k), \qquad s_1 \ge \dots \ge s_k \ge 0. \f]
 * The factors computed depend on job:
 * - values_only: only \f$s\f$;
 * - economy: \f$U \in \mathbb{R}^{m \times k}\f$ and \f$V^{T} \in \mathbb{R}^{k \times n}\f$;
 * - full: \f$U \in \mathbb{R}^{m \times m}\f$ and \f$V^{T} \in \mathbb{R}^{n \times n}\f$,
 *   whose leading k columns (rows) are the economy factors up to sign and rounding.
 *
 * Applications: the numerical rank, taken as the number of \f$s_i\f$ above a
 * tolerance such as \f$\max(m, n)\, \varepsilon\, s_1\f$; the 2-norm condition
 * number \f$\kappa_2(A) = s_1 / s_k\f$ for square full-rank A; the pseudo-inverse
 * \f$A^{+} = V \Sigma^{+} U^{T}\f$, with \f$\Sigma^{+}\f$ inverting the nonzero
 * singular values; and the best rank-r approximation \f$\sum_{i \le r} s_i u_i v_i^{T}\f$
 * (Eckart-Young theorem).
 *
 * A is consumed: its buffer is overwritten by the solver. An empty matrix (zero
 * rows or zero columns) gives empty results. Cost is of order \f$m n \min(m, n)\f$ flops.
 *
 * @tparam T float or double.
 * @param A Matrix of any shape. Pass std::move(A) to avoid a copy.
 * @param job Which singular vectors to compute.
 * @param driver LAPACK driver: gesdd by default, or gesvd. See SvdDriver.
 * @return The decomposition, or backend_failure if the solver does not converge.
 * @see Svd, SvdJob, SvdDriver
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T>
[[nodiscard]] std::expected<Svd<T>, Error> svd(matrix::DenseMatrix<T> A, SvdJob job = SvdJob::economy,
                                              SvdDriver driver = SvdDriver::divide_and_conquer) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    const std::size_t k = std::min(m, n);
    Svd<T> out;
    if (k == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    const bool values_only = job == SvdJob::values_only;
    const bool full = job == SvdJob::full;
    const std::size_t ucols = full ? m : k;
    const std::size_t vtrows = full ? n : k;
    const char jobz = values_only ? 'N' : (full ? 'A' : 'S');

    std::vector<T> s(k);
    std::vector<T> u(values_only ? 0 : m * ucols);
    std::vector<T> vt(values_only ? 0 : vtrows * n);
    // gesdd and gesvd take the same job letters. gesvd also needs superb, of length k.
    const bool qr = driver == SvdDriver::qr_iteration;
    std::vector<T> superb(qr ? k : 0);
    const lapack_int info =
        qr ? detail::lapacke_gesvd(jobz, jobz, bA->m, bA->n, bA->data, bA->lda, s.data(),
                                   values_only ? nullptr : u.data(), values_only ? 1 : bA->m,
                                   values_only ? nullptr : vt.data(), values_only ? 1 : vtrows,
                                   superb.data())
           : detail::lapacke_gesdd(jobz, bA->m, bA->n, bA->data, bA->lda, s.data(),
                                   values_only ? nullptr : u.data(), values_only ? 1 : bA->m,
                                   values_only ? nullptr : vt.data(), values_only ? 1 : vtrows);
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.s = std::move(s);
    if (!values_only) {
        if (auto r = out.U.resize(m, ucols); !r) {
            return std::unexpected(r.error());
        }
        for (std::size_t j = 0; j < ucols; ++j)
            for (std::size_t i = 0; i < m; ++i)
                out.U(i, j) = u[i + j * m];
        if (auto r = out.Vt.resize(vtrows, n); !r) {
            return std::unexpected(r.error());
        }
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < vtrows; ++i)
                out.Vt(i, j) = vt[i + j * vtrows];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Real Schur decomposition.
// ---------------------------------------------------------------------------

/**
 * @brief Order of the eigenvalues on the diagonal of a real Schur form.
 *
 * With lhp_first or rhp_first, LAPACK moves the eigenvalues with negative (or
 * positive) real part to the top of the form. This is the only criterion
 * offered: LAPACK's sorting callback takes no user data.
 */
enum class SchurOrder {
    lapack,    ///< The order produced by the QR algorithm. Not sorted.
    lhp_first, ///< Eigenvalues with real part < 0 first.
    rhp_first  ///< Eigenvalues with real part > 0 first.
};

/**
 * @brief Real Schur decomposition A = Z T Zᵀ of a real square matrix.
 *
 * T is quasi upper triangular: real eigenvalues are 1x1 blocks on the diagonal,
 * complex pairs are 2x2 blocks in standard form (equal diagonal entries, and
 * off-diagonal entries of opposite sign). Z is orthogonal.
 *
 * @tparam T float or double.
 */
template <typename T>
struct RealSchur {
    matrix::DenseMatrix<T> form;                 ///< Quasi upper triangular T.
    matrix::DenseMatrix<T> vectors;              ///< Orthogonal Z. Empty unless requested.
    std::vector<std::complex<T>> values; ///< Eigenvalues, in the order of the diagonal of form.
    std::size_t selected = 0;            ///< Eigenvalues that satisfy the order criterion. 0 for SchurOrder::lapack.
};

namespace detail {

/// LAPACK selection callbacks: true for an eigenvalue whose real part is negative or positive.
template <typename T>
lapack_logical select_lhp(const T* re, const T* /*im*/) {
    return *re < T(0) ? 1 : 0;
}
template <typename T>
lapack_logical select_rhp(const T* re, const T* /*im*/) {
    return *re > T(0) ? 1 : 0;
}

/// Runs gees on a validated BLAS view, with the requested ordering.
template <typename T>
lapack_int run_gees(const matrix::BlasMatrix<T>& bA, bool with_vectors, SchurOrder order,
                    std::vector<T>& wr, std::vector<T>& wi, std::vector<T>& vs,
                    lapack_int& sdim) {
    const char jobvs = with_vectors ? 'V' : 'N';
    const char sort = order == SchurOrder::lapack ? 'N' : 'S';
    const lapack_int ldvs = with_vectors ? bA.n : 1;
    T* vsp = with_vectors ? vs.data() : nullptr;
    if constexpr (std::is_same_v<T, double>) {
        LAPACK_D_SELECT2 sel = nullptr;
        if (order == SchurOrder::lhp_first) sel = &select_lhp<double>;
        if (order == SchurOrder::rhp_first) sel = &select_rhp<double>;
        return lapacke_gees(jobvs, sort, sel, bA.n, bA.data, bA.lda, &sdim, wr.data(),
                            wi.data(), vsp, ldvs);
    } else {
        LAPACK_S_SELECT2 sel = nullptr;
        if (order == SchurOrder::lhp_first) sel = &select_lhp<float>;
        if (order == SchurOrder::rhp_first) sel = &select_rhp<float>;
        return lapacke_gees(jobvs, sort, sel, bA.n, bA.data, bA.lda, &sdim, wr.data(),
                            wi.data(), vsp, ldvs);
    }
}

} // namespace detail

/**
 * @brief Real Schur decomposition A = Z T Zᵀ.
 *
 * A is consumed. Its buffer becomes the quasi upper triangular form, so no copy
 * of T is made.
 *
 * @tparam T float or double.
 * @param A Square matrix. Pass std::move(A) to avoid a copy.
 * @param with_vectors Whether to compute the orthogonal factor Z.
 * @param order Ordering of the eigenvalues on the diagonal of T.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 */
template <typename T>
[[nodiscard]] std::expected<RealSchur<T>, Error> real_schur(matrix::DenseMatrix<T> A,
                                                            bool with_vectors = true,
                                                            SchurOrder order = SchurOrder::lapack) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    RealSchur<T> out;
    if (n == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> wr(n), wi(n), vs(with_vectors ? n * n : 0);
    lapack_int sdim = 0;
    if (detail::run_gees(*bA, with_vectors, order, wr, wi, vs, sdim) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.values.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        out.values[j] = {wr[j], wi[j]};
    }
    out.selected = order == SchurOrder::lapack ? 0 : static_cast<std::size_t>(sdim);
    if (with_vectors) {
        if (auto r = out.vectors.resize(n, n); !r) {
            return std::unexpected(r.error());
        }
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i)
                out.vectors(i, j) = vs[i + j * n];
    }
    out.form = std::move(A);
    return out;
}

/**
 * @brief Complex Schur decomposition \f$A = Z T Z^{H}\f$ of a complex square matrix.
 *
 * @details \f$T\f$ is upper triangular, so its diagonal holds the eigenvalues, with
 * no 2x2 blocks as in the real case. \f$Z\f$ is unitary, \f$Z^{H} Z = I\f$. For each
 * k, the first k columns of Z span an invariant subspace for the first k diagonal
 * eigenvalues of T.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @see complex_schur, complex_schur_ordered
 */
template <typename T>
struct ComplexSchur {
    matrix::DenseMatrix<std::complex<T>> form;    ///< Upper triangular T.
    matrix::DenseMatrix<std::complex<T>> vectors; ///< Unitary Z. Empty unless requested.
    std::vector<std::complex<T>> values;          ///< Eigenvalues, the diagonal of form in order.
    std::size_t selected = 0;                     ///< Eigenvalues that satisfy the order criterion. 0 for SchurOrder::lapack.
};

namespace detail {

/// LAPACK selection callbacks for complex eigenvalues: true for a real part < 0 or > 0.
inline lapack_logical select_lhp_z(const std::complex<double>* z) {
    return z->real() < 0.0 ? 1 : 0;
}
inline lapack_logical select_rhp_z(const std::complex<double>* z) {
    return z->real() > 0.0 ? 1 : 0;
}
inline lapack_logical select_lhp_c(const std::complex<float>* z) {
    return z->real() < 0.0f ? 1 : 0;
}
inline lapack_logical select_rhp_c(const std::complex<float>* z) {
    return z->real() > 0.0f ? 1 : 0;
}

/// Runs zgees or cgees on a complex BLAS view, with the requested ordering.
template <typename R>
lapack_int run_gees_complex(const matrix::BlasMatrix<std::complex<R>>& bA, bool with_vectors,
                            SchurOrder order, std::vector<std::complex<R>>& w,
                            std::vector<std::complex<R>>& vs, lapack_int& sdim) {
    const char jobvs = with_vectors ? 'V' : 'N';
    const char sort = order == SchurOrder::lapack ? 'N' : 'S';
    const lapack_int ldvs = with_vectors ? bA.n : 1;
    std::complex<R>* vsp = with_vectors ? vs.data() : nullptr;
    if constexpr (std::is_same_v<R, double>) {
        LAPACK_Z_SELECT1 sel = nullptr;
        if (order == SchurOrder::lhp_first) sel = &select_lhp_z;
        if (order == SchurOrder::rhp_first) sel = &select_rhp_z;
        return lapacke_gees(jobvs, sort, sel, bA.n, bA.data, bA.lda, &sdim, w.data(), vsp, ldvs);
    } else {
        LAPACK_C_SELECT1 sel = nullptr;
        if (order == SchurOrder::lhp_first) sel = &select_lhp_c;
        if (order == SchurOrder::rhp_first) sel = &select_rhp_c;
        return lapacke_gees(jobvs, sort, sel, bA.n, bA.data, bA.lda, &sdim, w.data(), vsp, ldvs);
    }
}

} // namespace detail

/**
 * @brief Complex Schur decomposition \f$A = Z T Z^{H}\f$ of a complex square matrix (zgees, cgees).
 *
 * @details Every square complex matrix has this factorization, with \f$Z\f$ unitary
 * and \f$T\f$ upper triangular. It uses only unitary transformations, so it is a
 * stable alternative to diagonalization when the eigenvectors are nearly dependent.
 * Applications include matrix functions \f$f(A) = Z\, f(T)\, Z^{H}\f$.
 *
 * The order argument selects a fixed criterion on the sign of the real part, as
 * LAPACK's gees allows: SchurOrder::lhp_first moves the eigenvalues with
 * \f$\operatorname{Re}\lambda < 0\f$ to the top of T, SchurOrder::rhp_first those
 * with \f$\operatorname{Re}\lambda > 0\f$, and `selected` counts them. For an
 * arbitrary criterion use complex_schur_ordered.
 *
 * A is consumed: its buffer becomes T, so no copy is made.
 *
 * @par Usage
 * The template argument is the real precision: write complex_schur<double>(A) for a
 * DenseMatrix<std::complex<double>>.
 *
 * @tparam T float or double, the precision of the real and imaginary parts.
 * @param A Square complex matrix. Pass std::move(A) to avoid a copy.
 * @param with_vectors Whether to compute the unitary factor Z.
 * @param order SchurOrder::lapack (no sorting), lhp_first or rhp_first.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver does not converge.
 * @see ComplexSchur, complex_schur_ordered, real_schur
 * @see https://netlib.org/lapack/explore-html/dd/dba/zgeev_8f_source.html
 */
template <typename T>
[[nodiscard]] std::expected<ComplexSchur<T>, Error> complex_schur(matrix::DenseMatrix<std::complex<T>> A,
                                                                  bool with_vectors = true,
                                                                  SchurOrder order = SchurOrder::lapack) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    ComplexSchur<T> out;
    if (n == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<std::complex<T>> w(n), vs(with_vectors ? n * n : 0);
    lapack_int sdim = 0;
    if (detail::run_gees_complex(*bA, with_vectors, order, w, vs, sdim) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.values = std::move(w);
    out.selected = order == SchurOrder::lapack ? 0 : static_cast<std::size_t>(sdim);
    if (with_vectors) {
        auto z = detail::from_column_major(vs, n);
        if (!z) {
            return std::unexpected(z.error());
        }
        out.vectors = std::move(*z);
    }
    out.form = std::move(A);
    return out;
}

namespace detail {

/// Selection array for trsen from a predicate on the eigenvalues. A complex pair is
/// selected or not as a whole, by the predicate on its eigenvalue with positive
/// imaginary part: LAPACK stores the two members as adjacent entries.
template <typename T, typename Pred>
std::vector<lapack_logical> selection_from_predicate(const std::vector<T>& wr,
                                                     const std::vector<T>& wi, Pred& pred) {
    const std::size_t n = wr.size();
    std::vector<lapack_logical> sel(n, 0);
    std::size_t i = 0;
    while (i < n) {
        if (wi[i] == T(0)) {
            sel[i] = pred(std::complex<T>(wr[i], T(0))) ? 1 : 0;
            i += 1;
        } else {
            const lapack_logical v = pred(std::complex<T>(wr[i], std::abs(wi[i]))) ? 1 : 0;
            sel[i] = v;
            if (i + 1 < n) {
                sel[i + 1] = v;
            }
            i += 2;
        }
    }
    return sel;
}

/// Selection array for trsen of a complex form: one entry per eigenvalue.
template <typename T, typename Pred>
std::vector<lapack_logical> selection_from_predicate(const std::vector<std::complex<T>>& w,
                                                     Pred& pred) {
    std::vector<lapack_logical> sel(w.size(), 0);
    for (std::size_t i = 0; i < w.size(); ++i) {
        sel[i] = pred(w[i]) ? 1 : 0;
    }
    return sel;
}

} // namespace detail

/**
 * @brief Real Schur decomposition with an arbitrary ordering criterion.
 *
 * @details The factorization is \f$A = Z T Z^{T}\f$ as in real_schur, but the order
 * of the eigenvalues on the diagonal of \f$T\f$ is set by pred instead of by the
 * fixed criteria of LAPACK. The matrix is first decomposed with gees in its natural
 * order, and then trsen swaps the diagonal blocks with orthogonal transformations
 * until the selected eigenvalues come first. Each swap updates \f$Z\f$ and keeps
 * \f$A Z = Z T\f$ and \f$Z^{T} Z = I\f$.
 *
 * Applications: the invariant subspace of the eigenvalues in a chosen region, spanned
 * by the first `selected` columns of Z. For example \f$\operatorname{Re}\lambda < 0\f$
 * gives the stable invariant subspace used by Lyapunov and Riccati solvers, and
 * \f$|\lambda| < 1\f$ gives the stable part of a discrete-time system.
 *
 * @par Complex pairs
 * A complex pair is 2x2 block and cannot be split. For each pair pred is called once,
 * on the eigenvalue with positive imaginary part, and both members are selected or
 * not together.
 *
 * @par Failure
 * trsen reports failure when two eigenvalues are too close to be swapped stably;
 * that is mapped to backend_failure.
 *
 * @tparam T float or double.
 * @tparam Pred callable taking std::complex<T> and returning bool.
 * @param A Square matrix. Pass std::move(A) to avoid a copy: it becomes T.
 * @param pred The ordering criterion: true moves the eigenvalue to the top.
 * @param with_vectors Whether to compute the orthogonal factor Z.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver or the reordering does not converge.
 * @see RealSchur, real_schur, complex_schur_ordered
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T, typename Pred>
[[nodiscard]] std::expected<RealSchur<T>, Error> real_schur_ordered(matrix::DenseMatrix<T> A, Pred pred,
                                                                    bool with_vectors = true) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    RealSchur<T> out;
    if (n == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<T> wr(n), wi(n), vs(with_vectors ? n * n : 0);
    lapack_int sdim = 0;
    if (detail::run_gees(*bA, with_vectors, SchurOrder::lapack, wr, wi, vs, sdim) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    const std::vector<lapack_logical> sel = detail::selection_from_predicate(wr, wi, pred);
    lapack_int m = 0;
    if (detail::lapacke_trsen('N', with_vectors ? 'V' : 'N', sel.data(), bA->n, bA->data,
                              bA->lda, with_vectors ? vs.data() : nullptr,
                              with_vectors ? bA->n : 1, wr.data(), wi.data(), &m) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.values.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        out.values[j] = {wr[j], wi[j]};
    }
    out.selected = static_cast<std::size_t>(m);
    if (with_vectors) {
        if (auto r = out.vectors.resize(n, n); !r) {
            return std::unexpected(r.error());
        }
        for (std::size_t j = 0; j < n; ++j)
            for (std::size_t i = 0; i < n; ++i)
                out.vectors(i, j) = vs[i + j * n];
    }
    out.form = std::move(A);
    return out;
}

/**
 * @brief Complex Schur decomposition with an arbitrary ordering criterion.
 *
 * @details As real_schur_ordered, for complex matrices. The reordering uses ztrsen,
 * which swaps single eigenvalues with unitary transformations. There are no 2x2
 * blocks, so pred is called on each eigenvalue alone, and the result satisfies
 * \f$A Z = Z T\f$ with \f$Z^{H} Z = I\f$ and \f$T\f$ upper triangular.
 *
 * Applications: invariant subspaces for any region of the complex plane, for example
 * the unit disc for discrete-time stability.
 *
 * @tparam T float or double.
 * @tparam Pred callable taking std::complex<T> and returning bool.
 * @param A Square complex matrix. Pass std::move(A) to avoid a copy: it becomes T.
 * @param pred The ordering criterion: true moves the eigenvalue to the top.
 * @param with_vectors Whether to compute the unitary factor Z.
 * @return The decomposition, dimension_mismatch if A is not square, or
 *         backend_failure if the solver or the reordering does not converge.
 * @see ComplexSchur, complex_schur, real_schur_ordered
 * @see https://netlib.org/lapack/explore-html/topics.html
 */
template <typename T, typename Pred>
[[nodiscard]] std::expected<ComplexSchur<T>, Error> complex_schur_ordered(matrix::DenseMatrix<std::complex<T>> A,
                                                                          Pred pred,
                                                                          bool with_vectors = true) {
    if (A.rows() != A.cols()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    const std::size_t n = A.rows();
    ComplexSchur<T> out;
    if (n == 0) {
        return out;
    }
    auto bA = A.to_blas();
    if (!bA) {
        return std::unexpected(bA.error());
    }
    std::vector<std::complex<T>> w(n), vs(with_vectors ? n * n : 0);
    lapack_int sdim = 0;
    if (detail::run_gees_complex(*bA, with_vectors, SchurOrder::lapack, w, vs, sdim) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    const std::vector<lapack_logical> sel = detail::selection_from_predicate(w, pred);
    lapack_int m = 0;
    if (detail::lapacke_trsen('N', with_vectors ? 'V' : 'N', sel.data(), bA->n, bA->data,
                              bA->lda, with_vectors ? vs.data() : nullptr,
                              with_vectors ? bA->n : 1, w.data(), &m) != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.values = std::move(w);
    out.selected = static_cast<std::size_t>(m);
    if (with_vectors) {
        auto z = detail::from_column_major(vs, n);
        if (!z) {
            return std::unexpected(z.error());
        }
        out.vectors = std::move(*z);
    }
    out.form = std::move(A);
    return out;
}

/**
 * @brief QR factorization A = Q R of a dense matrix of any shape, by Householder reflections.
 *
 * Built from geqrf, ormqr and trtrs. The matrix buffer is factored in place:
 * R sits on and above the diagonal, and the Householder reflectors below it.
 * Q is not formed by default: apply_q and apply_qt apply it to a matrix. q()
 * forms the thin Q explicitly when it is needed. Move-only.
 *
 * Least squares is provided for m >= n with full column rank. The rank test
 * compares each |R_ii| with a threshold relative to the largest diagonal entry.
 * It is a heuristic, not a rank-revealing factorization: a matrix that is
 * numerically rank deficient but has a large diagonal entry can pass it. For
 * rank deficiency, m < n, or rank decided explicitly, use least_squares_pivoted.
 *
 * Allocations: factorize allocates tau and the LAPACK workspace, which is kept
 * for later calls. apply_qt and apply_q allocate only when the workspace has to
 * grow, so repeated calls on the same factorization do not allocate. least_squares
 * allocates its result, and q() allocates Q.
 *
 * Not thread-safe: the workspace is shared by the const methods.
 *
 * @tparam T float or double.
 */
template <typename T>
class QRFactorization {
public:
    /**
     * @brief Factorizes a matrix of any shape, consuming it.
     * @param A Matrix, m x n. Pass std::move(A) to avoid a copy.
     * @return The factorization, or backend_failure if LAPACK reports an error.
     */
    [[nodiscard]] static std::expected<QRFactorization, Error> factorize(matrix::DenseMatrix<T> A) {
        QRFactorization f;
        f.tau_.assign(std::min(A.rows(), A.cols()), T(0));
        if (A.rows() == 0 || A.cols() == 0) {
            f.qr_ = std::move(A);
            return f;
        }
        auto bA = A.to_blas();
        if (!bA) {
            return std::unexpected(bA.error());
        }
        T query{};
        lapack_int info = detail::lapacke_geqrf(bA->m, bA->n, bA->data, bA->lda,
                                                f.tau_.data(), &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        f.scratch_.resize(detail::lwork_from_query(query));
        info = detail::lapacke_geqrf(bA->m, bA->n, bA->data, bA->lda, f.tau_.data(),
                                     f.scratch_.data(),
                                     static_cast<lapack_int>(f.scratch_.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        f.qr_ = std::move(A);
        return f;
    }

    /**
     * @brief Overwrites B (m x k) with Qᵀ B.
     * @return Success, dimension_mismatch if B.rows() != m, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> apply_qt(matrix::DenseMatrix<T>& B) const {
        return apply(B, 'T');
    }

    /**
     * @brief Overwrites B (m x k) with Q B.
     * @return Success, dimension_mismatch if B.rows() != m, or backend_failure.
     */
    [[nodiscard]] std::expected<void, Error> apply_q(matrix::DenseMatrix<T>& B) const {
        return apply(B, 'N');
    }

    /**
     * @brief Least squares solution X = argmin ||A X - B||_F, for m >= n and full column rank.
     *
     * B is taken by value because it is overwritten by Qᵀ B along the way.
     * The result is a new n x k matrix holding the leading rows of Qᵀ B after
     * the triangular solve, so the cost of the copy is n k, not m k.
     *
     * @param B Right-hand sides, m x k. Consumed.
     * @return The solution, dimension_mismatch if B.rows() != m or m < n,
     *         rank_deficient if R is numerically rank deficient, or backend_failure.
     */
    [[nodiscard]] std::expected<matrix::DenseMatrix<T>, Error> least_squares(matrix::DenseMatrix<T> B) const {
        const std::size_t m = qr_.rows();
        const std::size_t n = qr_.cols();
        if (B.rows() != m || m < n) {
            return std::unexpected(Error::dimension_mismatch);
        }
        matrix::DenseMatrix<T> X;
        if (auto s = X.resize(n, B.cols()); !s) {
            return std::unexpected(s.error());
        }
        if (n == 0 || B.cols() == 0) {
            return X;
        }

        T diag_max = T(0);
        for (std::size_t i = 0; i < n; ++i) {
            diag_max = std::max(diag_max, std::abs(qr_(i, i)));
        }
        const T tol = std::numeric_limits<T>::epsilon() *
                      static_cast<T>(std::max(m, n)) * diag_max;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::abs(qr_(i, i)) <= tol) {
                return std::unexpected(Error::rank_deficient);
            }
        }

        if (auto s = apply_qt(B); !s) {
            return std::unexpected(s.error());
        }
        auto bR = qr_.to_blas();
        auto bB = B.to_blas();
        if (!bR || !bB) {
            return std::unexpected(!bR ? bR.error() : bB.error());
        }
        const lapack_int info = detail::lapacke_trtrs(static_cast<lapack_int>(n), bB->n,
                                                      bR->data, bR->lda, bB->data, bB->lda);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        for (std::size_t j = 0; j < B.cols(); ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                X(i, j) = B(i, j);
            }
        }
        return X;
    }

    /**
     * @brief Returns R as a new k x n matrix, k = min(m, n), zero below the diagonal.
     * @return The matrix, or backend_failure if the allocation cannot be made.
     */
    [[nodiscard]] std::expected<matrix::DenseMatrix<T>, Error> r() const {
        const std::size_t k = std::min(qr_.rows(), qr_.cols());
        const std::size_t n = qr_.cols();
        matrix::DenseMatrix<T> R;
        if (auto s = R.resize(k, n); !s) {
            return std::unexpected(s.error());
        }
        // resize leaves the contents undefined, so every entry is written.
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t i = 0; i < k; ++i) {
                R(i, j) = (i <= j) ? qr_(i, j) : T(0);
            }
        }
        return R;
    }

    /**
     * @brief Returns the thin factor Q (m x k, k = min(m, n)) with orthonormal columns.
     *
     * Forms Q explicitly, which costs an m x k allocation and extra flops. Prefer
     * apply_q and apply_qt when Q is only applied to a matrix.
     *
     * @return The matrix, or backend_failure.
     */
    [[nodiscard]] std::expected<matrix::DenseMatrix<T>, Error> q() const {
        const std::size_t m = qr_.rows();
        const std::size_t k = tau_.size();
        matrix::DenseMatrix<T> Q;
        if (auto s = Q.resize(m, k); !s) {
            return std::unexpected(s.error());
        }
        if (m == 0 || k == 0) {
            return Q;
        }
        // The first k columns of the factored matrix hold the reflectors.
        for (std::size_t j = 0; j < k; ++j) {
            for (std::size_t i = 0; i < m; ++i) {
                Q(i, j) = qr_(i, j);
            }
        }
        auto bQ = Q.to_blas();
        if (!bQ) {
            return std::unexpected(bQ.error());
        }
        T query{};
        lapack_int info = detail::lapacke_orgqr(bQ->m, static_cast<lapack_int>(k), bQ->data,
                                                bQ->lda, tau_.data(), &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        scratch_.resize(detail::lwork_from_query(query));
        info = detail::lapacke_orgqr(bQ->m, static_cast<lapack_int>(k), bQ->data, bQ->lda,
                                     tau_.data(), scratch_.data(),
                                     static_cast<lapack_int>(scratch_.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return Q;
    }

    /// Number of rows of the factored matrix.
    [[nodiscard]] std::size_t rows() const noexcept { return qr_.rows(); }
    /// Number of columns of the factored matrix.
    [[nodiscard]] std::size_t cols() const noexcept { return qr_.cols(); }

private:
    /// @brief Default constructor is private: the object is created only by its factory function.
    QRFactorization() = default;

    // trans = 'T' applies Qᵀ, trans = 'N' applies Q.
    /// @brief Applies Q or its transpose to the matrix B in place, depending on trans.
    [[nodiscard]] std::expected<void, Error> apply(matrix::DenseMatrix<T>& B, char trans) const {
        if (B.rows() != qr_.rows()) {
            return std::unexpected(Error::dimension_mismatch);
        }
        const std::size_t k = tau_.size();
        if (k == 0 || B.cols() == 0) {
            return {}; // Q is the identity when there are no reflectors.
        }
        auto bA = qr_.to_blas();
        auto bB = B.to_blas();
        if (!bA || !bB) {
            return std::unexpected(!bA ? bA.error() : bB.error());
        }
        T query{};
        lapack_int info = detail::lapacke_ormqr(trans, bB->m, bB->n,
                                                static_cast<lapack_int>(k), bA->data,
                                                bA->lda, tau_.data(), bB->data, bB->lda,
                                                &query, -1);
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        // The scratch only grows: after the first call that needs the largest size,
        // applying Q does not allocate.
        const std::size_t need = detail::lwork_from_query(query);
        if (scratch_.size() < need) {
            scratch_.resize(need);
        }
        info = detail::lapacke_ormqr(trans, bB->m, bB->n, static_cast<lapack_int>(k),
                                     bA->data, bA->lda, tau_.data(), bB->data, bB->lda,
                                     scratch_.data(), static_cast<lapack_int>(scratch_.size()));
        if (info != 0) {
            return std::unexpected(Error::backend_failure);
        }
        return {};
    }

    matrix::DenseMatrix<T> qr_;  ///< R on and above the diagonal, reflectors below.
    std::vector<T> tau_; ///< Scalar factors of the reflectors, min(m, n) of them.
    /// LAPACK workspace, kept between calls. Mutable because the apply and q
    /// methods are const. Not safe to use one factorization from several threads.
    mutable std::vector<T> scratch_;
};

/// Result of least_squares_pivoted: the minimum-norm solution and the rank found.
template <typename T>
struct PivotedLeastSquares {
    matrix::DenseMatrix<T> x;  ///< Solution, n x k.
    std::size_t rank = 0; ///< Effective rank of A, as decided with rcond.
};

/**
 * @brief Minimum-norm least squares by QR with column pivoting (LAPACK xGELSY).
 *
 * Unlike QRFactorization, this accepts any shape and any rank. When A is rank
 * deficient, or m < n, the solution returned is the minimum-norm one. The rank
 * is decided by rcond: columns whose pivoted R entries fall below rcond times
 * the largest one are treated as zero. xGELSY uses a relative threshold, so the
 * result is not a rank-revealing SVD, but it is exact in exact arithmetic for
 * the rank it reports.
 *
 * A is consumed. B is copied internally into a buffer of max(m, n) rows, so a
 * copy of the right-hand sides is made even when the matrix is square.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n. Consumed.
 * @param B Right-hand sides, m x k. Not modified.
 * @param rcond Relative threshold. A negative value selects ε · max(m, n), the
 *        convention of MATLAB's rank. Plain machine precision is too strict: a
 *        column that is an exact copy of another leaves a residual of a few ε in
 *        R, which would not be detected as dependent.
 * @return The solution and the rank, dimension_mismatch if B.rows() != m, or
 *         backend_failure.
 */
template <typename T>
[[nodiscard]] std::expected<PivotedLeastSquares<T>, Error>
least_squares_pivoted(matrix::DenseMatrix<T> A, const matrix::DenseMatrix<T>& B, T rcond = T(-1)) {
    const std::size_t m = A.rows();
    const std::size_t n = A.cols();
    const std::size_t nrhs = B.cols();
    if (B.rows() != m) {
        return std::unexpected(Error::dimension_mismatch);
    }
    PivotedLeastSquares<T> out;
    if (auto s = out.x.resize(n, nrhs); !s) {
        return std::unexpected(s.error());
    }
    if (m == 0 || n == 0 || nrhs == 0) {
        // No equations or no unknowns: the minimum-norm solution is zero.
        for (std::size_t j = 0; j < nrhs; ++j) {
            for (std::size_t i = 0; i < n; ++i) {
                out.x(i, j) = T(0);
            }
        }
        return out;
    }

    const std::size_t rows_w = std::max(m, n);
    matrix::DenseMatrix<T> W;
    if (auto s = W.resize(rows_w, nrhs); !s) {
        return std::unexpected(s.error());
    }
    // resize leaves the contents undefined, so every entry is written.
    for (std::size_t j = 0; j < nrhs; ++j) {
        for (std::size_t i = 0; i < rows_w; ++i) {
            W(i, j) = (i < m) ? B(i, j) : T(0);
        }
    }

    auto bA = A.to_blas();
    auto bW = W.to_blas();
    if (!bA || !bW) {
        return std::unexpected(!bA ? bA.error() : bW.error());
    }
    if (rcond < T(0)) {
        rcond = std::numeric_limits<T>::epsilon() * static_cast<T>(std::max(m, n));
    }
    std::vector<lapack_int> jpvt(n, 0); // 0: the column is free to be pivoted
    lapack_int rank = 0;
    T query{};
    lapack_int info = detail::lapacke_gelsy(bA->m, bA->n, bW->n, bA->data, bA->lda,
                                            bW->data, bW->lda, jpvt.data(), rcond, &rank,
                                            &query, -1);
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    std::vector<T> work(detail::lwork_from_query(query));
    info = detail::lapacke_gelsy(bA->m, bA->n, bW->n, bA->data, bA->lda, bW->data, bW->lda,
                                 jpvt.data(), rcond, &rank, work.data(),
                                 static_cast<lapack_int>(work.size()));
    if (info != 0) {
        return std::unexpected(Error::backend_failure);
    }
    out.rank = static_cast<std::size_t>(rank);
    for (std::size_t j = 0; j < nrhs; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            out.x(i, j) = W(i, j);
        }
    }
    return out;
}

/**
 * @brief Calling form of QRFactorization::factorize: factors A, consuming it.
 * @tparam T float or double.
 * @param A Matrix of any shape. Pass std::move(A) to avoid a copy.
 * @return The factorization, or backend_failure.
 */
template <typename T>
[[nodiscard]] std::expected<QRFactorization<T>, Error> qr_factorize(matrix::DenseMatrix<T> A) {
    return QRFactorization<T>::factorize(std::move(A));
}

/**
 * @brief Least squares min ||A X - B||_F with a matrix of right-hand sides.
 *
 * Factors A and solves in one call. Use QRFactorization directly to solve
 * several systems with the same A, which avoids factoring it again.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n with m >= n and full column rank. Consumed.
 * @param B Right-hand sides, m x k. Consumed.
 * @return The solution, n x k. See QRFactorization::least_squares for the errors.
 */
template <typename T>
[[nodiscard]] std::expected<matrix::DenseMatrix<T>, Error> least_squares(matrix::DenseMatrix<T> A,
                                                                 matrix::DenseMatrix<T> B) {
    auto f = QRFactorization<T>::factorize(std::move(A));
    if (!f) {
        return std::unexpected(f.error());
    }
    return f->least_squares(std::move(B));
}

/**
 * @brief Least squares min ||A x - b||_2 with a single right-hand side.
 *
 * @tparam T float or double.
 * @param A Matrix, m x n with m >= n and full column rank. Consumed.
 * @param b Right-hand side of length m. Copied into a matrix internally.
 * @return The solution vector of length n. dimension_mismatch if b.size() != m.
 */
template <typename T>
[[nodiscard]] std::expected<std::vector<T>, Error> least_squares(matrix::DenseMatrix<T> A,
                                                                 std::span<const T> b) {
    if (b.size() != A.rows()) {
        return std::unexpected(Error::dimension_mismatch);
    }
    matrix::DenseMatrix<T> B;
    if (auto s = B.resize(b.size(), 1); !s) {
        return std::unexpected(s.error());
    }
    for (std::size_t i = 0; i < b.size(); ++i) {
        B(i, 0) = b[i];
    }
    auto f = QRFactorization<T>::factorize(std::move(A));
    if (!f) {
        return std::unexpected(f.error());
    }
    auto x = f->least_squares(std::move(B));
    if (!x) {
        return std::unexpected(x.error());
    }
    std::vector<T> out(x->rows());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = (*x)(i, 0);
    }
    return out;
}

} // namespace numina::linalg

#endif // NUMINA_BACKEND_LAPACK_HPP
