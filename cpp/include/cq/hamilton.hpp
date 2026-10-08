// Hamilton (1989) filter for Markov regime-switching models.
#pragma once

#include <cstddef>

namespace cq {

// P[i * K + j] = P(s_t = j | s_{t-1} = i); pi0: distribution of the first regime;
// logeta (T, K): log density of observation t given regime j. Works on
// densities scaled by their per-step maximum, so it cannot underflow.
// Writes filtered regime probabilities (T, K) and returns the log-likelihood.
//
// tests/reference/hamilton.py is the line-for-line oracle.
double hamilton_filter(const double *logeta, const double *P, const double *pi0, std::size_t T, std::size_t K,
                       double *filtered);

}  // namespace cq
