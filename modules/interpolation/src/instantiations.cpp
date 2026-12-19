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

/// @brief Explicit instantiation of SampleSet<double, double> for the shared library.
template class APPROXIMA_EXPORT SampleSet<double, double>;
/// @brief Explicit instantiation of LinearInterpolator<double, double>.
template class APPROXIMA_EXPORT LinearInterpolator<double, double>;
/// @brief Explicit instantiation of BarycentricLagrange<double, double>.
template class APPROXIMA_EXPORT BarycentricLagrange<double, double>;
/// @brief Explicit instantiation of NewtonInterpolator<double, double>.
template class APPROXIMA_EXPORT NewtonInterpolator<double, double>;
/// @brief Explicit instantiation of CubicSpline<double, double>.
template class APPROXIMA_EXPORT CubicSpline<double, double>;
/// @brief Explicit instantiation of PchipInterpolator<double, double>.
template class APPROXIMA_EXPORT PchipInterpolator<double, double>;
/// @brief Explicit instantiation of AkimaInterpolator<double, double>.
template class APPROXIMA_EXPORT AkimaInterpolator<double, double>;
/// @brief Explicit instantiation of the bilinear MultilinearInterpolator<double, 2, double>.
template class APPROXIMA_EXPORT MultilinearInterpolator<double, 2, double>;
/// @brief Explicit instantiation of the trilinear MultilinearInterpolator<double, 3, double>.
template class APPROXIMA_EXPORT MultilinearInterpolator<double, 3, double>;

} // namespace numina::approxima
