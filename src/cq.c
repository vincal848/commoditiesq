#include "cq.h"

/* Same recursion and operation order as _paths_numpy in schwartz_smith.py,
   so the two agree to rounding; tests/test_schwartz_smith.py holds them to it. */
void cq_ss_log_paths(const double *z1, const double *z2,
                     long long n_paths, long long n_steps,
                     double chi0, double xi0,
                     double phi, double m_chi, double m_xi,
                     double l11, double l21, double l22,
                     double *out)
{
    for (long long p = 0; p < n_paths; p++) {
        const double *a = z1 + p * n_steps;
        const double *b = z2 + p * n_steps;
        double *o = out + p * (n_steps + 1);
        double chi = chi0, xi = xi0;
        o[0] = chi + xi;
        for (long long t = 0; t < n_steps; t++) {
            chi = phi * chi + m_chi + l11 * a[t];
            xi = xi + m_xi + l21 * a[t] + l22 * b[t];
            o[t + 1] = chi + xi;
        }
    }
}
