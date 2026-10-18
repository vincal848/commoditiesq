#include "cq/lsmc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cq {

// Loops run path-major (p outer) so the n x L value arrays are read contiguously;
// a level-major order streams them once per level and was bandwidth-bound.
// Every accumulator still adds its terms in the same order as the oracle
// (tests/reference/lsmc.py), so results are bit-identical to it.
void lsmc_inventory(const double *S, const double *F0, const double *df, const double *v, const std::int64_t *up,
                    const std::int64_t *down, const std::int64_t *lo, const std::int64_t *hi, std::size_t n,
                    std::size_t T, std::size_t L, std::int64_t i0, double cost_in, double cost_out, int degree,
                    double ridge, double trade, double buy, const double *pay, double *out) {
    const std::size_t d1 = static_cast<std::size_t>(degree) + 1;
    std::vector<double> nxt(n * L, 0.0), cur(n * L, 0.0), chat(n * L, 0.0);
    std::vector<double> B(n * d1), A(d1 * d1), G(d1 * d1), y(d1);
    std::vector<double> rhs(L * d1), coef(L * d1);
    std::vector<double> St(T * n);  // prices day-major, so a day's prices are contiguous
    for (std::size_t p = 0; p < n; p++)
        for (std::size_t t = 0; t < T; t++) St[t * n + p] = S[p * T + t];

    for (std::size_t tt = T; tt-- > 0;) {
        const double *price_t = &St[tt * n];
        for (std::size_t p = 0; p < n; p++) {
            const double x = price_t[p] / F0[tt] - 1.0;
            B[p * d1] = 1.0;
            for (std::size_t k = 1; k < d1; k++) B[p * d1 + k] = B[p * d1 + k - 1] * x;
        }
        for (std::size_t a = 0; a < d1; a++) {
            for (std::size_t b = 0; b < d1; b++) {
                double s = 0.0;
                for (std::size_t p = 0; p < n; p++) s += B[p * d1 + a] * B[p * d1 + b];
                A[a * d1 + b] = s;
            }
            A[a * d1 + a] += ridge;
        }
        std::fill(G.begin(), G.end(), 0.0);
        for (std::size_t a = 0; a < d1; a++)
            for (std::size_t b = 0; b <= a; b++) {
                double s = A[a * d1 + b];
                for (std::size_t k = 0; k < b; k++) s -= G[a * d1 + k] * G[b * d1 + k];
                G[a * d1 + b] = a == b ? std::sqrt(s) : s / G[b * d1 + b];
            }
        const double dft = df[tt];
        const std::int64_t jlo = lo[tt + 1], jhi = hi[tt + 1];

        // Right-hand sides for every level in one pass over the paths.
        std::fill(rhs.begin(), rhs.end(), 0.0);
        for (std::size_t p = 0; p < n; p++)
            for (std::int64_t j = jlo; j <= jhi; j++) {
                const double target = dft * nxt[p * L + j];
                for (std::size_t a = 0; a < d1; a++) rhs[j * d1 + a] += B[p * d1 + a] * target;
            }
        for (std::int64_t j = jlo; j <= jhi; j++) {
            for (std::size_t a = 0; a < d1; a++) {
                double s = rhs[j * d1 + a];
                for (std::size_t k = 0; k < a; k++) s -= G[a * d1 + k] * y[k];
                y[a] = s / G[a * d1 + a];
            }
            for (std::size_t a = d1; a-- > 0;) {
                double s = y[a];
                for (std::size_t k = a + 1; k < d1; k++) s -= G[k * d1 + a] * coef[j * d1 + k];
                coef[j * d1 + a] = s / G[a * d1 + a];
            }
        }
        for (std::size_t p = 0; p < n; p++)
            for (std::int64_t j = jlo; j <= jhi; j++) {
                double s = 0.0;
                for (std::size_t a = 0; a < d1; a++) s += B[p * d1 + a] * coef[j * d1 + a];
                chat[p * L + j] = s;
            }

        std::fill(cur.begin(), cur.end(), 0.0);
        for (std::size_t p = 0; p < n; p++) {
            const double price = price_t[p];
            for (std::int64_t i = lo[tt]; i <= hi[tt]; i++) {
                const std::int64_t jmin = std::max(jlo, i - down[tt * L + i]);
                const std::int64_t jmax = std::min(jhi, i + up[tt * L + i]);
                double best = -std::numeric_limits<double>::infinity();
                std::int64_t best_j = jmin;
                double best_cash = 0.0;
                for (std::int64_t j = jmin; j <= jmax; j++) {
                    const double dv = v[j] - v[i];
                    double cash;
                    if (dv > 0)
                        cash = -dv * (price * trade * buy + cost_in);
                    else if (dv < 0)
                        cash = -dv * (price * trade - cost_out);
                    else
                        cash = 0.0;
                    cash = cash + pay[j] * price;
                    const double value = cash + chat[p * L + j];
                    if (value > best) {
                        best = value;
                        best_j = j;
                        best_cash = cash;
                    }
                }
                cur[p * L + i] = best_cash + dft * nxt[p * L + best_j];
            }
        }
        nxt.swap(cur);
    }
    for (std::size_t p = 0; p < n; p++) out[p] = nxt[p * L + i0];
}

}  // namespace cq
