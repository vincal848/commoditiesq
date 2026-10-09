#include "cq/lsmc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace cq {

void lsmc_inventory(const double *S, const double *F0, const double *df, const double *v, const std::int64_t *up,
                    const std::int64_t *down, const std::int64_t *lo, const std::int64_t *hi, std::size_t n,
                    std::size_t T, std::size_t L, std::int64_t i0, double cost_in, double cost_out, int degree,
                    double ridge, double trade, const double *pay, double *out) {
    const std::size_t d1 = static_cast<std::size_t>(degree) + 1;
    std::vector<double> nxt(n * L, 0.0), cur(n * L, 0.0), chat(n * L, 0.0);
    std::vector<double> B(n * d1), A(d1 * d1), G(d1 * d1), rhs(d1), y(d1), coef(d1);

    for (std::size_t tt = T; tt-- > 0;) {
        for (std::size_t p = 0; p < n; p++) {
            const double x = S[p * T + tt] / F0[tt] - 1.0;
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
        for (std::int64_t j = lo[tt + 1]; j <= hi[tt + 1]; j++) {
            for (std::size_t a = 0; a < d1; a++) {
                double s = 0.0;
                for (std::size_t p = 0; p < n; p++) s += B[p * d1 + a] * (dft * nxt[p * L + j]);
                rhs[a] = s;
            }
            for (std::size_t a = 0; a < d1; a++) {
                double s = rhs[a];
                for (std::size_t k = 0; k < a; k++) s -= G[a * d1 + k] * y[k];
                y[a] = s / G[a * d1 + a];
            }
            for (std::size_t a = d1; a-- > 0;) {
                double s = y[a];
                for (std::size_t k = a + 1; k < d1; k++) s -= G[k * d1 + a] * coef[k];
                coef[a] = s / G[a * d1 + a];
            }
            for (std::size_t p = 0; p < n; p++) {
                double s = 0.0;
                for (std::size_t a = 0; a < d1; a++) s += B[p * d1 + a] * coef[a];
                chat[p * L + j] = s;
            }
        }
        std::fill(cur.begin(), cur.end(), 0.0);
        for (std::int64_t i = lo[tt]; i <= hi[tt]; i++) {
            const std::int64_t jmin = std::max(lo[tt + 1], i - down[tt]);
            const std::int64_t jmax = std::min(hi[tt + 1], i + up[tt]);
            for (std::size_t p = 0; p < n; p++) {
                const double price = S[p * T + tt];
                double best = -std::numeric_limits<double>::infinity();
                std::int64_t best_j = jmin;
                double best_cash = 0.0;
                for (std::int64_t j = jmin; j <= jmax; j++) {
                    const double dv = v[j] - v[i];
                    double cash;
                    if (dv > 0)
                        cash = -dv * (price * trade + cost_in);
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
