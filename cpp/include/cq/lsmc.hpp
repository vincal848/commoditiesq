// Least-squares Monte Carlo backward induction for inventory-type assets (storage, swing).
#pragma once

#include <cstddef>
#include <cstdint>

namespace cq {

// S (n, T): price paths on decision days; F0 (T): normalizer (x = S / F0 - 1);
// df (T): discount from day t + 1 to day t; v (L): inventory grid; up/down (T, L):
// max grid steps on day t from level i (ratchets); lo/hi (T + 1): allowed level range before each day
// (index T: after the last day); i0: starting level. Continuation values come
// from ridge-stabilized least squares on 1, x, ..., x^degree (Cholesky).
// Moving between levels pays -(dv) (trade S + cost) and ending the day in level
// j earns pay[j] S: storage is trade = 1, pay = 0; a plant that earns while
// running and pays to switch is trade = 0, pay = (0, MWh), cost_in = start cost.
// Injecting dv buys dv * buy at S (buy = 1 / (1 - fuel) when fuel is retained).
// Writes V_0 at level i0 for each path to `out` (n).
//
// tests/reference/lsmc.py is the line-for-line oracle.
void lsmc_inventory(const double *S, const double *F0, const double *df, const double *v, const std::int64_t *up,
                    const std::int64_t *down, const std::int64_t *lo, const std::int64_t *hi, std::size_t n,
                    std::size_t T, std::size_t L, std::int64_t i0, double cost_in, double cost_out, int degree,
                    double ridge, double trade, double buy, const double *pay, double *out);

}  // namespace cq
