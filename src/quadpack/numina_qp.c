/**
 * @file numina_qp.c
 * @brief C layer between Numina and QUADPACK.
 *
 * QUADPACK takes its integrand as a Fortran procedure with no user-data
 * argument. This layer keeps the caller's callback and data in a thread-local
 * context, so integrals nest and run concurrently on different threads without
 * shared mutable state. The Fortran trampoline calls numina_qp_eval, which is
 * defined here, in the same library: consumers never see an unresolved symbol.
 *
 * Workspace is allocated here with calloc and released before returning, so no
 * large stack arrays are used and allocation and release happen in one runtime.
 *
 * Return values follow QUADPACK's ier convention, plus -1 when allocation fails.
 */
#include <limits.h>
#include <math.h>
#include <stdlib.h>

/** @brief Integrand callback: value of f at x, with the caller's data pointer. */
typedef double (*numina_qp_fn)(double x, void* data);

/** @brief Integrand callback together with the caller's data pointer, kept in a thread-local context. */
typedef struct {
    numina_qp_fn fn; ///< Integrand callback.
    void* data; ///< Caller's data pointer, passed unchanged to the callback.
} numina_qp_ctx;

/* Thread-local: each thread (and each nesting level, via save/restore below)
 * sees its own callback. */
/// @brief Current integrand context of this thread; saved and restored around nested calls.
static _Thread_local numina_qp_ctx* numina_qp_current = 0;

/**
 * @brief Evaluates the current integrand. Called from the Fortran trampoline.
 *
 * Without a context the result is NaN, which QUADPACK reports as bad behaviour
 * instead of computing a meaningless value.
 */
double numina_qp_eval(double x) {
    if (numina_qp_current == 0) {
        return NAN;
    }
    return numina_qp_current->fn(x, numina_qp_current->data);
}

/// @brief Fortran entry point for QAGS: integral over the finite interval [a, b].
void numina_qags_fortran(double a, double b, double epsabs, double epsrel, int limit, int lenw,
                         double* result, double* abserr, int* neval, int* ier, int* last,
                         int* iwork, double* work);
/// @brief Fortran entry point for QAGI: integral over an infinite interval, with the transformation bound and inf.
void numina_qagi_fortran(double bound, int inf, double epsabs, double epsrel, int limit, int lenw,
                         double* result, double* abserr, int* neval, int* ier, int* last,
                         int* iwork, double* work);

/** @brief Largest limit whose workspace (4*limit doubles) fits an int length. */
#define NUMINA_QP_MAX_LIMIT (INT_MAX / 4)

/**
 * @brief Finite interval [a, b] with the 21-point Kronrod rule (QUADPACK dqags).
 * @return ier from QUADPACK (0 on success), 6 for invalid limit, -1 if out of memory.
 */
int numina_qags(numina_qp_fn fn, void* data, double a, double b, double epsabs, double epsrel,
                int limit, double* result, double* abserr, int* neval, int* last) {
    numina_qp_ctx ctx = {fn, data};
    numina_qp_ctx* saved = numina_qp_current;
    int ier = 0;
    int* iwork = 0;
    double* work = 0;
    if (limit < 1 || limit > NUMINA_QP_MAX_LIMIT) {
        return 6;
    }
    iwork = (int*)calloc((size_t)limit, sizeof(int));
    work = (double*)calloc((size_t)limit * 4u, sizeof(double));
    if (iwork == 0 || work == 0) {
        free(iwork);
        free(work);
        return -1;
    }
    numina_qp_current = &ctx;
    numina_qags_fortran(a, b, epsabs, epsrel, limit, 4 * limit, result, abserr, neval, &ier, last,
                        iwork, work);
    numina_qp_current = saved;
    free(iwork);
    free(work);
    return ier;
}

/**
 * @brief Infinite interval (QUADPACK dqagi), with the 15-point transformed rule.
 * @param fn Integrand callback.
 * @param data Caller's data pointer, passed unchanged to fn.
 * @param bound Finite end of the interval; ignored when inf is 2.
 * @param inf 1 for (bound, +inf), -1 for (-inf, bound], 2 for the whole line.
 * @param epsabs Absolute error tolerance.
 * @param epsrel Relative error tolerance.
 * @param limit Maximum number of subintervals.
 * @param result Receives the integral estimate.
 * @param abserr Receives the absolute error estimate.
 * @param neval Receives the number of integrand evaluations.
 * @param last Receives the number of subintervals used.
 * @return As numina_qags().
 */
int numina_qagi(numina_qp_fn fn, void* data, double bound, int inf, double epsabs, double epsrel,
                int limit, double* result, double* abserr, int* neval, int* last) {
    numina_qp_ctx ctx = {fn, data};
    numina_qp_ctx* saved = numina_qp_current;
    int ier = 0;
    int* iwork = 0;
    double* work = 0;
    if (limit < 1 || limit > NUMINA_QP_MAX_LIMIT) {
        return 6;
    }
    iwork = (int*)calloc((size_t)limit, sizeof(int));
    work = (double*)calloc((size_t)limit * 4u, sizeof(double));
    if (iwork == 0 || work == 0) {
        free(iwork);
        free(work);
        return -1;
    }
    numina_qp_current = &ctx;
    numina_qagi_fortran(bound, inf, epsabs, epsrel, limit, 4 * limit, result, abserr, neval, &ier,
                        last, iwork, work);
    numina_qp_current = saved;
    free(iwork);
    free(work);
    return ier;
}
