!> @file numina_qp_shim.F90
!! @brief Fortran side of the QUADPACK backend: C-callable entry points.
!!
!! The integrand trampoline forwards each evaluation to numina_qp_eval (C layer),
!! which owns the callback context. Workspace arrays come from the C layer.
module numina_qp_shim
    use iso_fortran_env, only: wp => real64
    use iso_c_binding, only: c_double, c_int
    use quadpack_double, only: dqags, dqagi
    implicit none
    private

    !> @brief C-callable integrand evaluation, implemented in the C layer.
    interface
        real(c_double) function numina_qp_eval(x) bind(C, name="numina_qp_eval")
            import :: c_double
            real(c_double), value :: x
        end function numina_qp_eval
    end interface

contains

    !> Integrand trampoline with the signature QUADPACK expects.
    real(wp) function trampoline(x)
        real(wp), intent(in) :: x
        trampoline = real(numina_qp_eval(real(x, c_double)), wp)
    end function trampoline

    !> Finite interval, 21-point rule (dqags).
    subroutine numina_qags_fortran(a, b, epsabs, epsrel, limit, lenw, result, abserr, neval, ier, &
                                   last, iwork, work) bind(C, name="numina_qags_fortran")
        real(c_double), value :: a, b, epsabs, epsrel
        integer(c_int), value :: limit, lenw
        real(c_double), intent(out) :: result, abserr
        integer(c_int), intent(out) :: neval, ier, last
        integer(c_int), intent(inout) :: iwork(limit)
        real(c_double), intent(inout) :: work(lenw)
        integer :: n_eval, n_ier, n_last
        real(wp) :: r, e
        call dqags(trampoline, real(a, wp), real(b, wp), real(epsabs, wp), real(epsrel, wp), &
                   r, e, n_eval, n_ier, limit, lenw, n_last, iwork, work)
        result = real(r, c_double)
        abserr = real(e, c_double)
        neval = n_eval
        ier = n_ier
        last = n_last
    end subroutine numina_qags_fortran

    !> Infinite interval, transformed 15-point rule (dqagi).
    subroutine numina_qagi_fortran(bound, inf, epsabs, epsrel, limit, lenw, result, abserr, neval, &
                                   ier, last, iwork, work) bind(C, name="numina_qagi_fortran")
        real(c_double), value :: bound, epsabs, epsrel
        integer(c_int), value :: inf, limit, lenw
        real(c_double), intent(out) :: result, abserr
        integer(c_int), intent(out) :: neval, ier, last
        integer(c_int), intent(inout) :: iwork(limit)
        real(c_double), intent(inout) :: work(lenw)
        integer :: n_eval, n_ier, n_last
        real(wp) :: r, e
        call dqagi(trampoline, real(bound, wp), inf, real(epsabs, wp), real(epsrel, wp), &
                   r, e, n_eval, n_ier, limit, lenw, n_last, iwork, work)
        result = real(r, c_double)
        abserr = real(e, c_double)
        neval = n_eval
        ier = n_ier
        last = n_last
    end subroutine numina_qagi_fortran

end module numina_qp_shim
