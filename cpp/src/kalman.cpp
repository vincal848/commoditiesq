#include "cq/kalman.hpp"

#include <cmath>
#include <vector>

namespace cq {

double kalman_filter(const double *y, const double *Z, const double *d, const double *A, const double *c,
                     const double *Q, const double *h, const double *x0, const double *P0, std::size_t T,
                     std::size_t m, std::size_t k, double *filtered) {
    const double log_2pi = std::log(2.0 * 3.141592653589793);
    std::vector<double> x(x0, x0 + k), P(P0, P0 + k * k);
    std::vector<double> xn(k), AP(k * k), Pn(k * k), PZ(k);
    double ll = 0.0;

    for (std::size_t t = 0; t < T; t++) {
        if (t > 0) {
            const double *At = A + t * k * k;
            const double *Qt = Q + t * k * k;
            const double *ct = c + t * k;
            for (std::size_t i = 0; i < k; i++) {
                double s = ct[i];
                for (std::size_t j = 0; j < k; j++) s += At[i * k + j] * x[j];
                xn[i] = s;
            }
            for (std::size_t i = 0; i < k; i++)
                for (std::size_t j = 0; j < k; j++) {
                    double s = 0.0;
                    for (std::size_t l = 0; l < k; l++) s += At[i * k + l] * P[l * k + j];
                    AP[i * k + j] = s;
                }
            for (std::size_t i = 0; i < k; i++)
                for (std::size_t j = 0; j < k; j++) {
                    double s = Qt[i * k + j];
                    for (std::size_t l = 0; l < k; l++) s += AP[i * k + l] * At[j * k + l];
                    Pn[i * k + j] = s;
                }
            x.swap(xn);
            P.swap(Pn);
        }
        for (std::size_t i = 0; i < m; i++) {
            const double yi = y[t * m + i];
            if (std::isnan(yi)) continue;
            const double *z = Z + (t * m + i) * k;
            double s = d[t * m + i];
            for (std::size_t j = 0; j < k; j++) s += z[j] * x[j];
            const double v = yi - s;
            for (std::size_t j = 0; j < k; j++) {
                double acc = 0.0;
                for (std::size_t l = 0; l < k; l++) acc += P[j * k + l] * z[l];
                PZ[j] = acc;
            }
            double F = h[i];
            for (std::size_t j = 0; j < k; j++) F += z[j] * PZ[j];
            for (std::size_t j = 0; j < k; j++) {
                const double Kj = PZ[j] / F;
                x[j] += Kj * v;
                for (std::size_t l = 0; l < k; l++) P[j * k + l] -= Kj * PZ[l];
            }
            ll += -0.5 * (log_2pi + std::log(F) + v * v / F);
        }
        for (std::size_t j = 0; j < k; j++) filtered[t * k + j] = x[j];
    }
    return ll;
}

}  // namespace cq
