// Kalman filter for linear Gaussian state space models (univariate treatment).
#pragma once

#include <cstddef>

namespace cq {

// State:        x_t  = A_t x_{t-1} + c_t + eta_t,   eta_t ~ N(0, Q_t)   (t >= 1)
// Observation:  y_ti = d_ti + Z_ti . x_t + eps_ti,  eps_ti ~ N(0, h_i)
//
// Observations are processed one at a time, which needs diagonal measurement
// noise and avoids any matrix inversion; NaN observations are skipped.
// Arrays are row-major: y, d (T, m); Z (T, m, k); A, Q (T, k, k); c (T, k);
// h (m); x0 (k); P0 (k, k). Writes filtered states to `filtered` (T, k) and
// returns the log-likelihood.
//
// tests/reference/kalman.py is the line-for-line oracle: keep the operation
// order identical so the two agree bit for bit.
double kalman_filter(const double *y, const double *Z, const double *d, const double *A, const double *c,
                     const double *Q, const double *h, const double *x0, const double *P0, std::size_t T,
                     std::size_t m, std::size_t k, double *filtered);

}  // namespace cq
