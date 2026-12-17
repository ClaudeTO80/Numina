/**
 * @file instantiations.cpp
 * @brief Explicit instantiations of the common double-precision interpolators.
 *
 * Compiling these once into the library gives consumers precompiled code for the
 * most common type combination. Other combinations are still instantiated
 * implicitly from the headers.
 */
#include <approxima/approxima.hpp>

namespace numina::approxima {

template class APPROXIMA_EXPORT SampleSet<double, double>;
template class APPROXIMA_EXPORT LinearInterpolator<double, double>;
template class APPROXIMA_EXPORT BarycentricLagrange<double, double>;
template class APPROXIMA_EXPORT NewtonInterpolator<double, double>;
template class APPROXIMA_EXPORT CubicSpline<double, double>;
template class APPROXIMA_EXPORT PchipInterpolator<double, double>;
template class APPROXIMA_EXPORT AkimaInterpolator<double, double>;
template class APPROXIMA_EXPORT MultilinearInterpolator<double, 2, double>;
template class APPROXIMA_EXPORT MultilinearInterpolator<double, 3, double>;

} // namespace numina::approxima
