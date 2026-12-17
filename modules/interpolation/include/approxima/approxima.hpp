/**
 * @file approxima.hpp
 * @brief Umbrella header: includes the complete public API of Approxima.
 */
#pragma once

#include "core/result.hpp"
#include "core/concepts.hpp"
#include "core/policies.hpp"
#include "data/sample_set.hpp"
#include "data/grid_nd.hpp"
#include "interpolation/interface.hpp"
#include "interpolation/linear.hpp"
#include "interpolation/lagrange.hpp"
#include "interpolation/newton.hpp"
#include "interpolation/spline.hpp"
#include "interpolation/pchip.hpp"
#include "interpolation/akima.hpp"
#include "multidimensional/multilinear.hpp"
#include "approximation/least_squares.hpp"
#include "approximation/minimax.hpp"
#include "approximation/orthogonal.hpp"
#include "approximation/rational.hpp"
#include "batch.hpp"
