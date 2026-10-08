#include "cq/hamilton.hpp"

#include <cmath>
#include <vector>

namespace cq {

double hamilton_filter(const double *logeta, const double *P, const double *pi0, std::size_t T, std::size_t K,
                       double *filtered) {
    std::vector<double> prob(pi0, pi0 + K), pred(K);
    double ll = 0.0;
    for (std::size_t t = 0; t < T; t++) {
        const double *le = logeta + t * K;
        if (t == 0) {
            for (std::size_t j = 0; j < K; j++) pred[j] = prob[j];
        } else {
            for (std::size_t j = 0; j < K; j++) {
                double s = 0.0;
                for (std::size_t i = 0; i < K; i++) s += prob[i] * P[i * K + j];
                pred[j] = s;
            }
        }
        double m = le[0];
        for (std::size_t j = 1; j < K; j++)
            if (le[j] > m) m = le[j];
        double f = 0.0;
        for (std::size_t j = 0; j < K; j++) {
            pred[j] = pred[j] * std::exp(le[j] - m);
            f += pred[j];
        }
        for (std::size_t j = 0; j < K; j++) prob[j] = pred[j] / f;
        ll += m + std::log(f);
        for (std::size_t j = 0; j < K; j++) filtered[t * K + j] = prob[j];
    }
    return ll;
}

}  // namespace cq
